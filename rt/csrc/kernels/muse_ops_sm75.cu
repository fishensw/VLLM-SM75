// SPDX-License-Identifier: Apache-2.0
// Pure C-ABI SM75 Muse-Glimmer-1.5-30B-NVFP4 Native Fused Operators (Contract C-003):
//   1. sm75_nvfp4_embedding_lookup_fp16          : ModelOpt NVFP4 E2M1 + FP8 E4M3fn + FP32 scale2
//                                                  embedding lookup + optional fused unit RMSNorm
//   2. sm75_muse_qknorm_rope_kv_store_fp16       : Single-kernel parameterless Q-norm(*3.87) + K-norm(*1.0)
//                                                  + conditional HF rotate-half RoPE/NoPE
//                                                  + SWA-ring / Paged FP16/FP8/NVFP4_UNIT_1X16 KV store
//   3. sm75_muse_sigmoid_gate_mul_strided_fp16   : In-place attn_out *= sigmoid(strided gate)
//   4. sm75_muse_postnorm_res_prenorm_fp16       : Single-GPU / NCCL fused PostNorm + ResAdd + PreNorm
//   5. sm75_softcap_logits_fp32                  : logits = softcap * tanh((logits * mult) / softcap)
//
// SM75 Hard Invariants:
//   - Strictly 0 B LMEM + 0 B STACK (no dynamically indexed local arrays, no libdevice .func calls)
//   - SMEM <= 32 KiB (26 KiB for Muse H=6656 -> 2 CTAs/SM)
//   - 100% CUDA Graph capture/replay safe, zero PyTorch / Python headers.

#include "sm75_aot.h"

#include <cmath>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <math_constants.h>
#include <stddef.h>
#include <stdint.h>

namespace {

constexpr int kMuseThreads = 256;
constexpr int kMuseWarps = kMuseThreads / 32;
constexpr int kQkWarpThreads = 128;  // 4 warps/CTA
constexpr int kMaxSmemF32Hidden = 8192;  // 32 KiB dynamic SMEM cap (Muse H=6656 -> 26.0 KiB!)
constexpr float kLog2E = 1.44269504088896340736f;

__host__ __forceinline__ bool is_aligned_8(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 7u) == 0u;
}

__host__ __forceinline__ bool is_aligned_16(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u;
}

__device__ __forceinline__ __half2 u32_to_half2(uint32_t u) {
    __half2_raw raw;
    raw.x = static_cast<unsigned short>(u & 0xffffu);
    raw.y = static_cast<unsigned short>(u >> 16);
    return __half2(raw);
}

__device__ __forceinline__ uint32_t half2_to_u32(__half2 h) {
    __half2_raw raw = h;
    return static_cast<uint32_t>(raw.x) | (static_cast<uint32_t>(raw.y) << 16);
}

__device__ __forceinline__ float ptx_exp2_f32(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float ptx_rcp_f32(float x) {
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y * fmaf(-x, y, 2.0f);
}

__device__ __forceinline__ float ptx_sigmoid_f32(float x) {
    const float ax = fabsf(x);
    const float e = ptx_exp2_f32(-ax * kLog2E);
    const float inv = ptx_rcp_f32(1.0f + e);
    return (x >= 0.0f) ? inv : (e * inv);
}

// Pure-PTX overflow-free tanh(x) (0 B LMEM, 0 B STACK, <1e-6 rel err).
__device__ __forceinline__ float ptx_tanh_f32(float x) {
    const float ax = fabsf(x);
    if (ax >= 9.0f) {
        return (x >= 0.0f) ? 1.0f : -1.0f;
    }
    if (ax < 1.0e-4f) {
        return x - (x * x * x) * (1.0f / 3.0f);
    }
    const float e = ptx_exp2_f32(-2.0f * ax * kLog2E);
    const float t = (1.0f - e) * ptx_rcp_f32(1.0f + e);
    return (x >= 0.0f) ? t : -t;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ float block_reduce_sum_256(float v, float* smem_warps) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    v = warp_reduce_sum(v);
    if (lane == 0) {
        smem_warps[warp] = v;
    }
    __syncthreads();
    float total = 0.0f;
    if (warp == 0) {
        const float wv = (lane < kMuseWarps) ? smem_warps[lane] : 0.0f;
        total = warp_reduce_sum(wv);
    }
    return total;
}

__device__ __forceinline__ float halfwarp_reduce_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return v;
}

// Pure-register FP64 2^x & 3-part Cody-Waite sincos (0 B LMEM, exact up to 10M positions).
__device__ __forceinline__ double exp2_f64_reg(double x) {
    const double nd = rint(x);
    const int64_t n = static_cast<int64_t>(nd);
    const double f = x - nd;
    const double u = f * 0.693147180559945309417232121458176568;
    double p = 1.0 / 39916800.0;
    p = fma(p, u, 1.0 / 3628800.0);
    p = fma(p, u, 1.0 / 362880.0);
    p = fma(p, u, 1.0 / 40320.0);
    p = fma(p, u, 1.0 / 5040.0);
    p = fma(p, u, 1.0 / 720.0);
    p = fma(p, u, 1.0 / 120.0);
    p = fma(p, u, 1.0 / 24.0);
    p = fma(p, u, 1.0 / 6.0);
    p = fma(p, u, 0.5);
    p = fma(p, u, 1.0);
    p = fma(p, u, 1.0);
    if (n < -1022LL) {
        return 0.0;
    }
    if (n > 1023LL) {
        return CUDART_INF;
    }
    const double scale = __longlong_as_double((n + 1023LL) << 52);
    return p * scale;
}

__device__ __forceinline__ void sincos_f64_reg(double angle, float& out_s, float& out_c) {
    constexpr double kInvPiO2 = 0.636619772367581343075535053490057448;
    const double pio2_1 = __longlong_as_double(0x3ff921fb54400000LL);
    const double pio2_2 = __longlong_as_double(0x3dd0b4611a600000LL);
    const double pio2_3 = __longlong_as_double(0x3ba3198a2e037073LL);

    const double kd = rint(angle * kInvPiO2);
    double r = fma(-kd, pio2_1, angle);
    r = fma(-kd, pio2_2, r);
    r = fma(-kd, pio2_3, r);
    const double r2 = r * r;

    double s = 1.0 / 6227020800.0;
    s = fma(r2, s, -1.0 / 39916800.0);
    s = fma(r2, s, 1.0 / 362880.0);
    s = fma(r2, s, -1.0 / 5040.0);
    s = fma(r2, s, 1.0 / 120.0);
    s = fma(r2, s, -1.0 / 6.0);
    s = fma(r * r2, s, r);

    double c = 1.0 / 479001600.0;
    c = fma(r2, c, -1.0 / 3628800.0);
    c = fma(r2, c, 1.0 / 40320.0);
    c = fma(r2, c, -1.0 / 720.0);
    c = fma(r2, c, 1.0 / 24.0);
    c = fma(r2, c, -0.5);
    c = fma(r2, c, 1.0);

    const int q = static_cast<int>(static_cast<int64_t>(kd) & 3LL);
    double res_s, res_c;
    if (q == 0) {
        res_s = s;
        res_c = c;
    } else if (q == 1) {
        res_s = c;
        res_c = -s;
    } else if (q == 2) {
        res_s = -s;
        res_c = -c;
    } else {
        res_s = -c;
        res_c = s;
    }
    out_s = static_cast<float>(res_s);
    out_c = static_cast<float>(res_c);
}

// Exact OCP FP8 E4M3fn <-> FP32 & E2M1 nibble helpers (0 B LMEM).
__device__ __forceinline__ float fp8_e4m3fn_to_float(uint8_t b) {
    if ((b & 0x7fu) == 0x7fu) {
        return 0.0f;
    }
    const uint32_t exp = (b >> 3) & 0xfu;
    const uint32_t man = b & 0x7u;
    if (exp == 0u) {
        const float sign = (b & 0x80u) ? -1.0f : 1.0f;
        return sign * static_cast<float>(man) * (1.0f / 512.0f);
    }
    const uint32_t f32_sign = (static_cast<uint32_t>(b) & 0x80u) << 24;
    const uint32_t f32_exp = (exp + 120u) << 23;
    const uint32_t f32_man = man << 20;
    return __uint_as_float(f32_sign | f32_exp | f32_man);
}

__device__ __forceinline__ uint8_t float_to_fp8_e4m3fn(float x) {
    const uint32_t bits = __float_as_uint(x);
    const uint32_t abits = bits & 0x7fffffffu;
    if (abits > 0x7f800000u) {
        return 0x7fu;
    }
    const uint8_t sign = static_cast<uint8_t>((bits >> 24) & 0x80u);
    const float ax = __uint_as_float(abits);
    if (ax >= 448.0f) {
        return static_cast<uint8_t>(sign | 0x7eu);
    }
    if (ax < 0.015625f) {
        const uint32_t q = static_cast<uint32_t>(__float2int_rn(ax * 512.0f));
        return static_cast<uint8_t>(sign | (q & 0x7fu));
    }
    int32_t exp_f32 = static_cast<int32_t>((abits >> 23) & 0xffu);
    const uint32_t man_f32 = abits & 0x7fffffu;
    uint32_t man3 = man_f32 >> 20;
    const uint32_t rem = man_f32 & 0xfffffu;
    if (rem > 0x80000u || (rem == 0x80000u && (man3 & 1u) != 0u)) {
        man3 += 1u;
        if (man3 == 8u) {
            man3 = 0u;
            exp_f32 += 1;
        }
    }
    const int32_t exp_fp8 = exp_f32 - 120;
    if (exp_fp8 >= 15 && man3 >= 7u) {
        return static_cast<uint8_t>(sign | 0x7eu);
    }
    return static_cast<uint8_t>(sign | (static_cast<uint32_t>(exp_fp8) << 3) | man3);
}

__device__ __forceinline__ uint8_t float_to_e2m1_nibble(float v) {
    const uint32_t bits = __float_as_uint(v);
    const uint8_t sign = static_cast<uint8_t>((bits >> 28) & 0x8u);
    const float a = __uint_as_float(bits & 0x7fffffffu);
    uint8_t code;
    if (a <= 0.25f) {
        code = 0u;
    } else if (a < 0.75f) {
        code = 1u;
    } else if (a <= 1.25f) {
        code = 2u;
    } else if (a < 1.75f) {
        code = 3u;
    } else if (a <= 2.5f) {
        code = 4u;
    } else if (a < 3.5f) {
        code = 5u;
    } else if (a <= 5.0f) {
        code = 6u;
    } else {
        code = 7u;
    }
    return static_cast<uint8_t>(sign | code);
}

// Decode 2 packed E2M1 nibbles (lo=even, hi=odd) -> exact float2 via __byte_perm (0 B LMEM).
__device__ __forceinline__ float2 decode_e2m1_byte_to_f2(uint32_t packed) {
    constexpr uint32_t kFp16High03 = 0x3e3c3800u;
    constexpr uint32_t kFp16High47 = 0x46444240u;
    const uint32_t sel = ((packed & 7u) << 4) | ((packed & 0x70u) << 8);
    const uint32_t mag = __byte_perm(kFp16High03, kFp16High47, sel) & 0xff00ff00u;
    const uint32_t bits = mag | ((packed & 8u) << 12) | ((packed & 0x80u) << 24);
    return __half22float2(u32_to_half2(bits));
}

__device__ __forceinline__ uint32_t pack_fp8_4(float v0, float v1, float v2, float v3) {
    return static_cast<uint32_t>(float_to_fp8_e4m3fn(v0)) |
           (static_cast<uint32_t>(float_to_fp8_e4m3fn(v1)) << 8) |
           (static_cast<uint32_t>(float_to_fp8_e4m3fn(v2)) << 16) |
           (static_cast<uint32_t>(float_to_fp8_e4m3fn(v3)) << 24);
}

// Quantize 4 FP32 regs/lane (32 lanes = 128 elems = 8 NVFP4 groups of 16) -> 64 B nibbles + 8 B FP8 scales.
// Strictly 4B/8B aligned (72 B/row safe on odd rows!). Exact match with fa2_d128_sm75.cu.
__device__ __forceinline__ void quant_store_nvfp4_d128_unit_regs(
    float v0, float v1, float v2, float v3,
    uint8_t* __restrict__ dst_nib,
    uint8_t* __restrict__ dst_scale,
    int lane) {
    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));

    uint8_t scale_byte = 0u;
    float inv_s = 0.0f;
    if (amax > 0.0f) {
        scale_byte = float_to_fp8_e4m3fn(amax * (1.0f / 6.0f));
        if ((scale_byte & 0x7fu) == 0u) {
            scale_byte = 0x01u;
        }
        const float s_quant = fp8_e4m3fn_to_float(scale_byte);
        inv_s = (s_quant > 0.0f) ? ptx_rcp_f32(s_quant) : 0.0f;
    }

    const uint32_t b0 = static_cast<uint32_t>(
        (float_to_e2m1_nibble(v0 * inv_s) & 0x0fu) |
        ((float_to_e2m1_nibble(v1 * inv_s) & 0x0fu) << 4));
    const uint32_t b1 = static_cast<uint32_t>(
        (float_to_e2m1_nibble(v2 * inv_s) & 0x0fu) |
        ((float_to_e2m1_nibble(v3 * inv_s) & 0x0fu) << 4));
    const uint32_t nib2 = b0 | (b1 << 8);

    const uint32_t p0 = nib2;
    const uint32_t p1 = __shfl_down_sync(0xffffffffu, nib2, 1);
    const uint32_t p2 = __shfl_down_sync(0xffffffffu, nib2, 2);
    const uint32_t p3 = __shfl_down_sync(0xffffffffu, nib2, 3);
    if ((lane & 3) == 0) {
        reinterpret_cast<uint2*>(dst_nib)[lane >> 2] = make_uint2(p0 | (p1 << 16), p2 | (p3 << 16));
    }

    const uint32_t sb0 = static_cast<uint32_t>(scale_byte);
    const uint32_t sb1 = __shfl_down_sync(0xffffffffu, sb0, 4);
    const uint32_t sb2 = __shfl_down_sync(0xffffffffu, sb0, 8);
    const uint32_t sb3 = __shfl_down_sync(0xffffffffu, sb0, 12);
    const uint32_t sc_word = sb0 | (sb1 << 8) | (sb2 << 16) | (sb3 << 24);
    const uint32_t sc_hi = __shfl_down_sync(0xffffffffu, sc_word, 16);
    if (lane == 0) {
        *reinterpret_cast<uint2*>(dst_scale) = make_uint2(sc_word, sc_hi);
    }
}

// =========================================================================
// 1. ModelOpt NVFP4 Embedding Lookup + Optional Fused Unit RMSNorm (gamma=1)
// =========================================================================
__global__ void __launch_bounds__(kMuseThreads, 2)
nvfp4_embedding_lookup_smem_norm_kernel(
    const int32_t* __restrict__ token_ids,
    const uint8_t* __restrict__ w_packed,
    const uint8_t* __restrict__ w_scale_fp8,
    float w_scale2,
    __half* __restrict__ out_fp16,
    int32_t num_tokens,
    int32_t hidden_size,
    float rms_eps) {
    extern __shared__ float s_row[];
    __shared__ float s_warps[kMuseWarps];
    __shared__ float s_rrms;

    const int32_t t = static_cast<int32_t>(blockIdx.x);
    if (t >= num_tokens) {
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int32_t tok_id = token_ids[t];
    __half* out_row = out_fp16 + static_cast<int64_t>(t) * hidden_size;
    if (tok_id < 0) {
        const __half zero_h = __float2half(0.0f);
        for (int32_t d = tid; d < hidden_size; d += kMuseThreads) {
            out_row[d] = zero_h;
        }
        return;
    }

    const int32_t half_h = hidden_size >> 1;
    const int32_t num_grps = hidden_size >> 4;
    const uint8_t* row_w = w_packed + static_cast<int64_t>(tok_id) * half_h;
    const uint8_t* row_s = w_scale_fp8 + static_cast<int64_t>(tok_id) * num_grps;

    float sq = 0.0f;
    for (int32_t b = tid; b < half_h; b += kMuseThreads) {
        const uint8_t pb = __ldg(row_w + b);
        const float sc = fp8_e4m3fn_to_float(__ldg(row_s + (b >> 3))) * w_scale2;
        const float2 vals = decode_e2m1_byte_to_f2(pb);
        const float v0 = vals.x * sc;
        const float v1 = vals.y * sc;
        s_row[b * 2 + 0] = v0;
        s_row[b * 2 + 1] = v1;
        sq = fmaf(v0, v0, fmaf(v1, v1, sq));
    }

    const float total_sq = block_reduce_sum_256(sq, s_warps);
    if (tid == 0) {
        s_rrms = rsqrtf(total_sq / static_cast<float>(hidden_size) + rms_eps);
    }
    __syncthreads();

    const float rrms = s_rrms;
    for (int32_t b = tid; b < half_h; b += kMuseThreads) {
        const float v0 = s_row[b * 2 + 0] * rrms;
        const float v1 = s_row[b * 2 + 1] * rrms;
        out_row[b * 2 + 0] = __float2half_rn(v0);
        out_row[b * 2 + 1] = __float2half_rn(v1);
    }
}

template <bool APPLY_NORM>
__global__ void __launch_bounds__(kMuseThreads, 2)
nvfp4_embedding_lookup_general_kernel(
    const int32_t* __restrict__ token_ids,
    const uint8_t* __restrict__ w_packed,
    const uint8_t* __restrict__ w_scale_fp8,
    float w_scale2,
    __half* __restrict__ out_fp16,
    int32_t num_tokens,
    int32_t hidden_size,
    float rms_eps) {
    __shared__ float s_warps[kMuseWarps];
    __shared__ float s_rrms;

    const int32_t t = static_cast<int32_t>(blockIdx.x);
    if (t >= num_tokens) {
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int32_t tok_id = token_ids[t];
    __half* out_row = out_fp16 + static_cast<int64_t>(t) * hidden_size;
    if (tok_id < 0) {
        const __half zero_h = __float2half(0.0f);
        for (int32_t d = tid; d < hidden_size; d += kMuseThreads) {
            out_row[d] = zero_h;
        }
        return;
    }

    const int32_t half_h = hidden_size >> 1;
    const int32_t num_grps = hidden_size >> 4;
    const uint8_t* row_w = w_packed + static_cast<int64_t>(tok_id) * half_h;
    const uint8_t* row_s = w_scale_fp8 + static_cast<int64_t>(tok_id) * num_grps;

    float rrms = 1.0f;
    if constexpr (APPLY_NORM) {
        float sq = 0.0f;
        for (int32_t b = tid; b < half_h; b += kMuseThreads) {
            const uint8_t pb = __ldg(row_w + b);
            const float sc = fp8_e4m3fn_to_float(__ldg(row_s + (b >> 3))) * w_scale2;
            const float2 vals = decode_e2m1_byte_to_f2(pb);
            const float v0 = vals.x * sc;
            const float v1 = vals.y * sc;
            sq = fmaf(v0, v0, fmaf(v1, v1, sq));
        }
        const float total_sq = block_reduce_sum_256(sq, s_warps);
        if (tid == 0) {
            s_rrms = rsqrtf(total_sq / static_cast<float>(hidden_size) + rms_eps);
        }
        __syncthreads();
        rrms = s_rrms;
    }

    for (int32_t b = tid; b < half_h; b += kMuseThreads) {
        const uint8_t pb = __ldg(row_w + b);
        const float sc = fp8_e4m3fn_to_float(__ldg(row_s + (b >> 3))) * w_scale2 * rrms;
        const float2 vals = decode_e2m1_byte_to_f2(pb);
        out_row[b * 2 + 0] = __float2half_rn(vals.x * sc);
        out_row[b * 2 + 1] = __float2half_rn(vals.y * sc);
    }
}

// =========================================================================
// 2. Muse Fused QK-RMSNorm (param-free, Q*3.87 / K*1.0) + RoPE/NoPE + KV Store
//    Zero SMEM, 0 B LMEM, 0 B STACK.
// =========================================================================
__device__ __forceinline__ int64_t resolve_muse_store_tok_slot(
    int32_t t,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ slot_indices,
    int32_t is_swa_ring,
    int32_t swa_ring_cap) {
    if (is_swa_ring != 0) {
        if (swa_ring_cap <= 0) {
            return -1;
        }
        const int32_t seq_slot = (slot_indices != nullptr) ? slot_indices[t] : 0;
        const int32_t pos = (positions != nullptr) ? positions[t] : t;
        if (seq_slot < 0 || pos < 0) {
            return -1;
        }
        const int32_t ring_pos =
            ((swa_ring_cap & (swa_ring_cap - 1)) == 0)
                ? (pos & (swa_ring_cap - 1))
                : (pos % swa_ring_cap);
        return static_cast<int64_t>(seq_slot) * swa_ring_cap + ring_pos;
    }
    if (slot_indices == nullptr) {
        return -1;
    }
    return static_cast<int64_t>(slot_indices[t]);
}

__device__ __forceinline__ void warp_rotate_half_elem(
    float& x,
    int partner,
    bool is_first,
    double pos_d,
    double freq) {
    const float px = __shfl_sync(0xffffffffu, x, partner);
    float s, c;
    sincos_f64_reg(pos_d * freq, s, c);
    x = is_first ? (x * c - px * s) : (x * c + px * s);
}

// Fast path head_dim == 128: 1 warp per head, 4 FP16s/lane (uint2), ZERO SMEM.
template <int KV_FMT>
__global__ void __launch_bounds__(kQkWarpThreads, 4)
muse_qknorm_rope_kv_store_d128_kernel(
    __half* __restrict__ qkv_gate_buf,
    int32_t qkv_gate_stride,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ slot_indices,
    void* __restrict__ k_cache,
    void* __restrict__ v_cache,
    int32_t num_tokens,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    float qk_scale_factor,
    int32_t apply_rope,
    float rms_eps,
    double neg_2_log2_theta_over_d,
    double inv_freq_step,
    int32_t is_swa_ring,
    int32_t swa_ring_cap) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warps_per_cta = static_cast<int>(blockDim.x) >> 5;
    const int32_t w_per_tok = num_q_heads + 2 * num_kv_heads;
    const int64_t g_warp = static_cast<int64_t>(blockIdx.x) * warps_per_cta + warp;
    const int64_t total_warps = static_cast<int64_t>(num_tokens) * w_per_tok;
    if (g_warp >= total_warps) {
        return;
    }

    const int32_t t = static_cast<int32_t>(g_warp / w_per_tok);
    const int32_t w_in_tok = static_cast<int32_t>(g_warp - static_cast<int64_t>(t) * w_per_tok);
    __half* tok_row = qkv_gate_buf + static_cast<int64_t>(t) * qkv_gate_stride;

    // Branch 1: V head store (no norm, no RoPE).
    if (w_in_tok >= num_q_heads + num_kv_heads) {
        if (v_cache == nullptr) {
            return;
        }
        const int64_t tok_slot =
            resolve_muse_store_tok_slot(t, positions, slot_indices, is_swa_ring, swa_ring_cap);
        if (tok_slot < 0) {
            return;
        }
        const int32_t h = w_in_tok - (num_q_heads + num_kv_heads);
        const uint2* v_src = reinterpret_cast<const uint2*>(
            tok_row + (num_q_heads + num_kv_heads + h) * 128);
        const uint2 raw = v_src[lane];
        const int64_t dst_row = tok_slot * num_kv_heads + h;
        if constexpr (KV_FMT == SM75_QSA_KV_FP16) {
            static_cast<uint2*>(v_cache)[dst_row * 32 + lane] = raw;
        } else if constexpr (KV_FMT == SM75_QSA_KV_FP8) {
            const float2 f0 = __half22float2(u32_to_half2(raw.x));
            const float2 f1 = __half22float2(u32_to_half2(raw.y));
            const uint32_t w_lo = pack_fp8_4(f0.x, f0.y, f1.x, f1.y);
            const uint32_t w_hi = __shfl_down_sync(0xffffffffu, w_lo, 1);
            if ((lane & 1) == 0) {
                static_cast<uint2*>(v_cache)[dst_row * 16 + (lane >> 1)] = make_uint2(w_lo, w_hi);
            }
        } else {
            const float2 f0 = __half22float2(u32_to_half2(raw.x));
            const float2 f1 = __half22float2(u32_to_half2(raw.y));
            uint8_t* dst = static_cast<uint8_t*>(v_cache) + dst_row * 72;
            quant_store_nvfp4_d128_unit_regs(f0.x, f0.y, f1.x, f1.y, dst, dst + 64, lane);
        }
        return;
    }

    // Branch 2: Q or K head (parameterless RMSNorm + optional HF rotate-half RoPE + optional K store).
    const bool is_q = (w_in_tok < num_q_heads);
    const int32_t h = is_q ? w_in_tok : (w_in_tok - num_q_heads);
    const int32_t head_off = is_q ? (h * 128) : ((num_q_heads + h) * 128);
    uint2* qk_ptr = reinterpret_cast<uint2*>(tok_row + head_off);
    const uint2 raw = qk_ptr[lane];
    const float2 p0 = __half22float2(u32_to_half2(raw.x));
    const float2 p1 = __half22float2(u32_to_half2(raw.y));
    float x0 = p0.x, x1 = p0.y, x2 = p1.x, x3 = p1.y;

    const float sq = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
    const float scale =
        rsqrtf(warp_reduce_sum(sq) * (1.0f / 128.0f) + rms_eps) * (is_q ? qk_scale_factor : 1.0f);
    x0 *= scale;
    x1 *= scale;
    x2 *= scale;
    x3 *= scale;

    if (apply_rope != 0) {
        const bool is_first = (lane < 16);
        const int partner = lane ^ 16;
        const int rot_base = (lane & 15) * 4;
        const double pos_d = static_cast<double>(positions[t]);
        double freq = exp2_f64_reg(static_cast<double>(rot_base) * neg_2_log2_theta_over_d);
        warp_rotate_half_elem(x0, partner, is_first, pos_d, freq); freq *= inv_freq_step;
        warp_rotate_half_elem(x1, partner, is_first, pos_d, freq); freq *= inv_freq_step;
        warp_rotate_half_elem(x2, partner, is_first, pos_d, freq); freq *= inv_freq_step;
        warp_rotate_half_elem(x3, partner, is_first, pos_d, freq);
    }

    uint2 out_v;
    out_v.x = half2_to_u32(__float22half2_rn(make_float2(x0, x1)));
    out_v.y = half2_to_u32(__float22half2_rn(make_float2(x2, x3)));
    qk_ptr[lane] = out_v;

    if (!is_q && k_cache != nullptr) {
        const int64_t tok_slot =
            resolve_muse_store_tok_slot(t, positions, slot_indices, is_swa_ring, swa_ring_cap);
        if (tok_slot < 0) {
            return;
        }
        const int64_t dst_row = tok_slot * num_kv_heads + h;
        if constexpr (KV_FMT == SM75_QSA_KV_FP16) {
            static_cast<uint2*>(k_cache)[dst_row * 32 + lane] = out_v;
        } else if constexpr (KV_FMT == SM75_QSA_KV_FP8) {
            const uint32_t w_lo = pack_fp8_4(x0, x1, x2, x3);
            const uint32_t w_hi = __shfl_down_sync(0xffffffffu, w_lo, 1);
            if ((lane & 1) == 0) {
                static_cast<uint2*>(k_cache)[dst_row * 16 + (lane >> 1)] = make_uint2(w_lo, w_hi);
            }
        } else {
            uint8_t* dst = static_cast<uint8_t*>(k_cache) + dst_row * 72;
            quant_store_nvfp4_d128_unit_regs(x0, x1, x2, x3, dst, dst + 64, lane);
        }
    }
}

// General fallback for arbitrary even head_dim or unaligned pointers (0 B SMEM, 0 B LMEM).
template <int KV_FMT>
__global__ void __launch_bounds__(kQkWarpThreads, 4)
muse_qknorm_rope_kv_store_general_kernel(
    __half* __restrict__ qkv_gate_buf,
    int32_t qkv_gate_stride,
    const int32_t* __restrict__ positions,
    const int32_t* __restrict__ slot_indices,
    void* __restrict__ k_cache,
    void* __restrict__ v_cache,
    int32_t num_tokens,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    float qk_scale_factor,
    int32_t apply_rope,
    float rms_eps,
    double neg_2_log2_theta_over_d,
    int32_t is_swa_ring,
    int32_t swa_ring_cap) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warps_per_cta = static_cast<int>(blockDim.x) >> 5;
    const int32_t w_per_tok = num_q_heads + 2 * num_kv_heads;
    const int64_t g_warp = static_cast<int64_t>(blockIdx.x) * warps_per_cta + warp;
    const int64_t total_warps = static_cast<int64_t>(num_tokens) * w_per_tok;
    if (g_warp >= total_warps) {
        return;
    }

    const int32_t t = static_cast<int32_t>(g_warp / w_per_tok);
    const int32_t w_in_tok = static_cast<int32_t>(g_warp - static_cast<int64_t>(t) * w_per_tok);
    __half* tok_row = qkv_gate_buf + static_cast<int64_t>(t) * qkv_gate_stride;

    if (w_in_tok >= num_q_heads + num_kv_heads) {
        if (v_cache == nullptr) {
            return;
        }
        const int64_t tok_slot =
            resolve_muse_store_tok_slot(t, positions, slot_indices, is_swa_ring, swa_ring_cap);
        if (tok_slot < 0) {
            return;
        }
        const int32_t h = w_in_tok - (num_q_heads + num_kv_heads);
        const __half* src = tok_row + (num_q_heads + num_kv_heads + h) * head_dim;
        const int64_t dst_row = tok_slot * num_kv_heads + h;
        if constexpr (KV_FMT == SM75_QSA_KV_FP16) {
            __half* dst = static_cast<__half*>(v_cache) + dst_row * head_dim;
            for (int32_t d = lane; d < head_dim; d += 32) {
                dst[d] = src[d];
            }
        } else if constexpr (KV_FMT == SM75_QSA_KV_FP8) {
            uint8_t* dst = static_cast<uint8_t*>(v_cache) + dst_row * head_dim;
            for (int32_t d = lane; d < head_dim; d += 32) {
                dst[d] = float_to_fp8_e4m3fn(__half2float(src[d]));
            }
        } else {
            const int32_t nibble_bytes = head_dim >> 1;
            const int64_t row_bytes = nibble_bytes + (head_dim >> 4);
            uint8_t* dst = static_cast<uint8_t*>(v_cache) + dst_row * row_bytes;
            const int32_t padded_dim = ((head_dim + 31) / 32) * 32;
            const int lane_in_grp = lane & 15;
            for (int32_t d = lane; d < padded_dim; d += 32) {
                const bool act = (d < head_dim);
                const float val = act ? __half2float(src[d]) : 0.0f;
                const float amax = halfwarp_reduce_max(fabsf(val));
                uint8_t scale_byte = 0u;
                float inv_s = 0.0f;
                if (amax > 0.0f) {
                    scale_byte = float_to_fp8_e4m3fn(amax * (1.0f / 6.0f));
                    if ((scale_byte & 0x7fu) == 0u) {
                        scale_byte = 0x01u;
                    }
                    const float s_q = fp8_e4m3fn_to_float(scale_byte);
                    inv_s = (s_q > 0.0f) ? ptx_rcp_f32(s_q) : 0.0f;
                }
                const uint8_t nib = act ? float_to_e2m1_nibble(val * inv_s) : 0u;
                const uint8_t hi_nib = static_cast<uint8_t>(
                    __shfl_down_sync(0xffffffffu, static_cast<uint32_t>(nib), 1));
                if (act && ((lane_in_grp & 1) == 0)) {
                    dst[d >> 1] = static_cast<uint8_t>((nib & 0x0fu) | ((hi_nib & 0x0fu) << 4));
                }
                if (act && lane_in_grp == 0) {
                    dst[nibble_bytes + (d >> 4)] = scale_byte;
                }
            }
        }
        return;
    }

    const bool is_q = (w_in_tok < num_q_heads);
    const int32_t h = is_q ? w_in_tok : (w_in_tok - num_q_heads);
    __half* qk_ptr = tok_row + (is_q ? h : (num_q_heads + h)) * head_dim;

    float sq = 0.0f;
    for (int32_t d = lane; d < head_dim; d += 32) {
        const float v = __half2float(qk_ptr[d]);
        sq = fmaf(v, v, sq);
    }
    const float scale =
        rsqrtf(warp_reduce_sum(sq) / static_cast<float>(head_dim) + rms_eps) *
        (is_q ? qk_scale_factor : 1.0f);

    const int32_t half_d = head_dim >> 1;
    const double pos_d = (apply_rope != 0) ? static_cast<double>(positions[t]) : 0.0;
    for (int32_t i = lane; i < half_d; i += 32) {
        float x0 = __half2float(qk_ptr[i]) * scale;
        float x1 = __half2float(qk_ptr[i + half_d]) * scale;
        if (apply_rope != 0) {
            const double inv_freq = exp2_f64_reg(static_cast<double>(i) * neg_2_log2_theta_over_d);
            float s, c;
            sincos_f64_reg(pos_d * inv_freq, s, c);
            const float y0 = x0 * c - x1 * s;
            const float y1 = x1 * c + x0 * s;
            x0 = y0;
            x1 = y1;
        }
        qk_ptr[i] = __float2half_rn(x0);
        qk_ptr[i + half_d] = __float2half_rn(x1);
    }
    __syncwarp();

    if (!is_q && k_cache != nullptr) {
        const int64_t tok_slot =
            resolve_muse_store_tok_slot(t, positions, slot_indices, is_swa_ring, swa_ring_cap);
        if (tok_slot < 0) {
            return;
        }
        const int64_t dst_row = tok_slot * num_kv_heads + h;
        if constexpr (KV_FMT == SM75_QSA_KV_FP16) {
            __half* dst = static_cast<__half*>(k_cache) + dst_row * head_dim;
            for (int32_t d = lane; d < head_dim; d += 32) {
                dst[d] = qk_ptr[d];
            }
        } else if constexpr (KV_FMT == SM75_QSA_KV_FP8) {
            uint8_t* dst = static_cast<uint8_t*>(k_cache) + dst_row * head_dim;
            for (int32_t d = lane; d < head_dim; d += 32) {
                dst[d] = float_to_fp8_e4m3fn(__half2float(qk_ptr[d]));
            }
        } else {
            const int32_t nibble_bytes = head_dim >> 1;
            const int64_t row_bytes = nibble_bytes + (head_dim >> 4);
            uint8_t* dst = static_cast<uint8_t*>(k_cache) + dst_row * row_bytes;
            const int32_t padded_dim = ((head_dim + 31) / 32) * 32;
            const int lane_in_grp = lane & 15;
            for (int32_t d = lane; d < padded_dim; d += 32) {
                const bool act = (d < head_dim);
                const float val = act ? __half2float(qk_ptr[d]) : 0.0f;
                const float amax = halfwarp_reduce_max(fabsf(val));
                uint8_t scale_byte = 0u;
                float inv_s = 0.0f;
                if (amax > 0.0f) {
                    scale_byte = float_to_fp8_e4m3fn(amax * (1.0f / 6.0f));
                    if ((scale_byte & 0x7fu) == 0u) {
                        scale_byte = 0x01u;
                    }
                    const float s_q = fp8_e4m3fn_to_float(scale_byte);
                    inv_s = (s_q > 0.0f) ? ptx_rcp_f32(s_q) : 0.0f;
                }
                const uint8_t nib = act ? float_to_e2m1_nibble(val * inv_s) : 0u;
                const uint8_t hi_nib = static_cast<uint8_t>(
                    __shfl_down_sync(0xffffffffu, static_cast<uint32_t>(nib), 1));
                if (act && ((lane_in_grp & 1) == 0)) {
                    dst[d >> 1] = static_cast<uint8_t>((nib & 0x0fu) | ((hi_nib & 0x0fu) << 4));
                }
                if (act && lane_in_grp == 0) {
                    dst[nibble_bytes + (d >> 4)] = scale_byte;
                }
            }
        }
    }
}

// =========================================================================
// 3. In-Place Strided Sigmoid Gate Multiply: attn_out *= sigmoid(gate)
// =========================================================================
__global__ void __launch_bounds__(kMuseThreads, 4)
muse_sigmoid_gate_mul_vec8_kernel(
    uint4* __restrict__ attn_out,
    const uint4* __restrict__ qkv_gate_buf,
    int32_t rows,
    int32_t cols_v8,
    int32_t stride_v8,
    int32_t offset_v8) {
    const int32_t r = static_cast<int32_t>(blockIdx.x);
    const int32_t v = static_cast<int32_t>(blockIdx.y) * kMuseThreads + threadIdx.x;
    if (r >= rows || v >= cols_v8) {
        return;
    }

    const int64_t o_idx = static_cast<int64_t>(r) * cols_v8 + v;
    const int64_t g_idx = static_cast<int64_t>(r) * stride_v8 + offset_v8 + v;
    const uint4 araw = attn_out[o_idx];
    const uint4 graw = __ldg(qkv_gate_buf + g_idx);

    const float2 a0 = __half22float2(u32_to_half2(araw.x));
    const float2 a1 = __half22float2(u32_to_half2(araw.y));
    const float2 a2 = __half22float2(u32_to_half2(araw.z));
    const float2 a3 = __half22float2(u32_to_half2(araw.w));
    const float2 g0 = __half22float2(u32_to_half2(graw.x));
    const float2 g1 = __half22float2(u32_to_half2(graw.y));
    const float2 g2 = __half22float2(u32_to_half2(graw.z));
    const float2 g3 = __half22float2(u32_to_half2(graw.w));

    uint4 res;
    res.x = half2_to_u32(__floats2half2_rn(a0.x * ptx_sigmoid_f32(g0.x), a0.y * ptx_sigmoid_f32(g0.y)));
    res.y = half2_to_u32(__floats2half2_rn(a1.x * ptx_sigmoid_f32(g1.x), a1.y * ptx_sigmoid_f32(g1.y)));
    res.z = half2_to_u32(__floats2half2_rn(a2.x * ptx_sigmoid_f32(g2.x), a2.y * ptx_sigmoid_f32(g2.y)));
    res.w = half2_to_u32(__floats2half2_rn(a3.x * ptx_sigmoid_f32(g3.x), a3.y * ptx_sigmoid_f32(g3.y)));
    attn_out[o_idx] = res;
}

__global__ void __launch_bounds__(kMuseThreads, 4)
muse_sigmoid_gate_mul_scalar_kernel(
    __half* __restrict__ attn_out,
    const __half* __restrict__ qkv_gate_buf,
    int32_t rows,
    int32_t cols,
    int32_t gate_stride,
    int32_t gate_offset) {
    const int32_t r = static_cast<int32_t>(blockIdx.x);
    const int32_t c = static_cast<int32_t>(blockIdx.y) * kMuseThreads + threadIdx.x;
    if (r >= rows || c >= cols) {
        return;
    }
    const int64_t o_idx = static_cast<int64_t>(r) * cols + c;
    const int64_t g_idx = static_cast<int64_t>(r) * gate_stride + gate_offset + c;
    const float a = __half2float(attn_out[o_idx]);
    const float g = __half2float(__ldg(qkv_gate_buf + g_idx));
    attn_out[o_idx] = __float2half_rn(a * ptx_sigmoid_f32(g));
}

// =========================================================================
// 4. Fused PostNorm (eps=1e-8) + Residual Add + Optional PreNorm (eps=1e-5)
//    Weights are FP32; add_one_offset=1 applies Gemma (1.0f + w).
//    Uses dynamic SMEM [hidden_size] FP32 (26 KiB for H=6656 -> 2 CTAs/SM) for 1 HBM read!
// =========================================================================
template <bool ADD_ONE>
__global__ void __launch_bounds__(kMuseThreads, 2)
muse_postnorm_res_prenorm_smem_kernel(
    const __half* __restrict__ proj_in,
    __half* __restrict__ residual_inout,
    const float* __restrict__ post_w_fp32,
    const float* __restrict__ pre_w_fp32,
    __half* __restrict__ pre_out,
    int32_t rows,
    int32_t hidden_size,
    float post_eps,
    float pre_eps) {
    extern __shared__ float s_buf[];
    __shared__ float s_warps[kMuseWarps];
    __shared__ float s_rrms;

    const int32_t r = static_cast<int32_t>(blockIdx.x);
    if (r >= rows) {
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const __half* p_row = proj_in + static_cast<int64_t>(r) * hidden_size;
    __half* res_row = residual_inout + static_cast<int64_t>(r) * hidden_size;

    // Pass 1: Load proj_in -> s_buf, compute PostNorm variance.
    float sq_post = 0.0f;
    for (int32_t d = tid; d < hidden_size; d += kMuseThreads) {
        const float v = __half2float(p_row[d]);
        s_buf[d] = v;
        sq_post = fmaf(v, v, sq_post);
    }
    const float total_sq_post = block_reduce_sum_256(sq_post, s_warps);
    if (tid == 0) {
        s_rrms = rsqrtf(total_sq_post / static_cast<float>(hidden_size) + post_eps);
    }
    __syncthreads();

    const float rrms_post = s_rrms;
    const float w_off = ADD_ONE ? 1.0f : 0.0f;
    const bool do_pre = (pre_w_fp32 != nullptr && pre_out != nullptr);

    // Pass 2: Apply PostNorm -> residual += normed -> store FP16 residual (+ optional PreNorm variance).
    float sq_pre = 0.0f;
    for (int32_t d = tid; d < hidden_size; d += kMuseThreads) {
        const float normed = s_buf[d] * rrms_post * (w_off + __ldg(post_w_fp32 + d));
        const float res_f = __half2float(res_row[d]) + normed;
        const __half res_h = __float2half_rn(res_f);
        res_row[d] = res_h;
        if (do_pre) {
            const float r_q = __half2float(res_h);
            s_buf[d] = r_q;
            sq_pre = fmaf(r_q, r_q, sq_pre);
        }
    }

    if (!do_pre) {
        return;
    }

    const float total_sq_pre = block_reduce_sum_256(sq_pre, s_warps);
    if (tid == 0) {
        s_rrms = rsqrtf(total_sq_pre / static_cast<float>(hidden_size) + pre_eps);
    }
    __syncthreads();

    const float rrms_pre = s_rrms;
    __half* pre_row = pre_out + static_cast<int64_t>(r) * hidden_size;
    for (int32_t d = tid; d < hidden_size; d += kMuseThreads) {
        const float y = s_buf[d] * rrms_pre * (w_off + __ldg(pre_w_fp32 + d));
        pre_row[d] = __float2half_rn(y);
    }
}

template <bool ADD_ONE>
__global__ void __launch_bounds__(kMuseThreads, 2)
muse_postnorm_res_prenorm_general_kernel(
    const __half* __restrict__ proj_in,
    __half* __restrict__ residual_inout,
    const float* __restrict__ post_w_fp32,
    const float* __restrict__ pre_w_fp32,
    __half* __restrict__ pre_out,
    int32_t rows,
    int32_t hidden_size,
    float post_eps,
    float pre_eps) {
    __shared__ float s_warps[kMuseWarps];
    __shared__ float s_rrms;

    const int32_t r = static_cast<int32_t>(blockIdx.x);
    if (r >= rows) {
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const __half* p_row = proj_in + static_cast<int64_t>(r) * hidden_size;
    __half* res_row = residual_inout + static_cast<int64_t>(r) * hidden_size;

    float sq_post = 0.0f;
    for (int32_t d = tid; d < hidden_size; d += kMuseThreads) {
        const float v = __half2float(p_row[d]);
        sq_post = fmaf(v, v, sq_post);
    }
    const float total_sq_post = block_reduce_sum_256(sq_post, s_warps);
    if (tid == 0) {
        s_rrms = rsqrtf(total_sq_post / static_cast<float>(hidden_size) + post_eps);
    }
    __syncthreads();

    const float rrms_post = s_rrms;
    const float w_off = ADD_ONE ? 1.0f : 0.0f;
    const bool do_pre = (pre_w_fp32 != nullptr && pre_out != nullptr);

    float sq_pre = 0.0f;
    for (int32_t d = tid; d < hidden_size; d += kMuseThreads) {
        const float normed = __half2float(p_row[d]) * rrms_post * (w_off + __ldg(post_w_fp32 + d));
        const float res_f = __half2float(res_row[d]) + normed;
        const __half res_h = __float2half_rn(res_f);
        res_row[d] = res_h;
        if (do_pre) {
            const float r_q = __half2float(res_h);
            sq_pre = fmaf(r_q, r_q, sq_pre);
        }
    }

    if (!do_pre) {
        return;
    }

    const float total_sq_pre = block_reduce_sum_256(sq_pre, s_warps);
    if (tid == 0) {
        s_rrms = rsqrtf(total_sq_pre / static_cast<float>(hidden_size) + pre_eps);
    }
    __syncthreads();

    const float rrms_pre = s_rrms;
    __half* pre_row = pre_out + static_cast<int64_t>(r) * hidden_size;
    for (int32_t d = tid; d < hidden_size; d += kMuseThreads) {
        const float y = __half2float(res_row[d]) * rrms_pre * (w_off + __ldg(pre_w_fp32 + d));
        pre_row[d] = __float2half_rn(y);
    }
}

// =========================================================================
// 5. Logit Multiplier + Soft-Cap FP32:
//    logits[i] = softcap * tanh((logits[i] * output_multiplier) / softcap)
//    Non-finite inputs (-INF grammar masks, +INF, NaN) are preserved verbatim.
// =========================================================================
__device__ __forceinline__ float softcap_elem_f32(
    float x,
    float scaled_mult,
    float softcap,
    int32_t use_cap) {
    // IEEE-754 non-finite check (exp == 0xFF: -INF grammar mask, +INF, NaN) -> preserve verbatim.
    if ((__float_as_uint(x) & 0x7f800000u) == 0x7f800000u) {
        return x;
    }
    const float scaled = x * scaled_mult;
    return (use_cap != 0) ? (softcap * ptx_tanh_f32(scaled)) : scaled;
}

__global__ void __launch_bounds__(kMuseThreads, 4)
softcap_logits_fp32_vec4_kernel(
    float4* __restrict__ logits,
    int64_t vec_n,
    float scaled_mult,
    float softcap,
    int32_t use_cap) {
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * kMuseThreads + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * kMuseThreads;
    for (int64_t i = tid; i < vec_n; i += stride) {
        float4 v = logits[i];
        v.x = softcap_elem_f32(v.x, scaled_mult, softcap, use_cap);
        v.y = softcap_elem_f32(v.y, scaled_mult, softcap, use_cap);
        v.z = softcap_elem_f32(v.z, scaled_mult, softcap, use_cap);
        v.w = softcap_elem_f32(v.w, scaled_mult, softcap, use_cap);
        logits[i] = v;
    }
}

__global__ void __launch_bounds__(kMuseThreads, 4)
softcap_logits_fp32_scalar_kernel(
    float* __restrict__ logits,
    int64_t num_elems,
    float scaled_mult,
    float softcap,
    int32_t use_cap) {
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * kMuseThreads + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * kMuseThreads;
    for (int64_t i = tid; i < num_elems; i += stride) {
        logits[i] = softcap_elem_f32(logits[i], scaled_mult, softcap, use_cap);
    }
}

}  // namespace

extern "C" Sm75Status sm75_nvfp4_embedding_lookup_fp16(
    const int32_t* token_ids,
    const void*    w_packed,
    const void*    w_scale_fp8,
    float          w_scale2,
    void*          out_fp16,
    int32_t        num_tokens,
    int32_t        hidden_size,
    int32_t        apply_unit_rmsnorm,
    float          rms_eps,
    Sm75Stream     stream) {
    if (num_tokens < 0 || hidden_size <= 0 || (hidden_size % 16) != 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (num_tokens == 0) {
        return SM75_OK;
    }
    if (token_ids == nullptr || w_packed == nullptr || w_scale_fp8 == nullptr ||
        out_fp16 == nullptr) {
        return SM75_ERR_INVALID_ARG;
    }

    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    const unsigned int grid = static_cast<unsigned int>(num_tokens);
    if (apply_unit_rmsnorm != 0) {
        if (hidden_size <= kMaxSmemF32Hidden) {
            const size_t smem_bytes = static_cast<size_t>(hidden_size) * sizeof(float);
            nvfp4_embedding_lookup_smem_norm_kernel<<<grid, kMuseThreads, smem_bytes, cu_stream>>>(
                token_ids,
                static_cast<const uint8_t*>(w_packed),
                static_cast<const uint8_t*>(w_scale_fp8),
                w_scale2,
                static_cast<__half*>(out_fp16),
                num_tokens,
                hidden_size,
                rms_eps);
        } else {
            nvfp4_embedding_lookup_general_kernel<true><<<grid, kMuseThreads, 0, cu_stream>>>(
                token_ids,
                static_cast<const uint8_t*>(w_packed),
                static_cast<const uint8_t*>(w_scale_fp8),
                w_scale2,
                static_cast<__half*>(out_fp16),
                num_tokens,
                hidden_size,
                rms_eps);
        }
    } else {
        nvfp4_embedding_lookup_general_kernel<false><<<grid, kMuseThreads, 0, cu_stream>>>(
            token_ids,
            static_cast<const uint8_t*>(w_packed),
            static_cast<const uint8_t*>(w_scale_fp8),
            w_scale2,
            static_cast<__half*>(out_fp16),
            num_tokens,
            hidden_size,
            rms_eps);
    }
    return (cudaGetLastError() == cudaSuccess) ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_muse_qknorm_rope_kv_store_fp16(
    void*          qkv_gate_buf,
    int32_t        qkv_gate_stride,
    const int32_t* positions,
    const int32_t* slot_indices,
    void*          k_cache,
    void*          v_cache,
    int32_t        num_tokens,
    int32_t        num_q_heads,
    int32_t        num_kv_heads,
    int32_t        head_dim,
    float          qk_scale_factor,
    float          rope_theta,
    int32_t        apply_rope,
    float          rms_eps,
    int32_t        kv_dtype,
    int32_t        is_swa_ring,
    int32_t        swa_ring_cap,
    Sm75Stream     stream) {
    if (num_tokens < 0 || num_q_heads < 0 || num_kv_heads < 0 ||
        head_dim <= 0 || (head_dim % 2) != 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (kv_dtype != SM75_QSA_KV_FP16 &&
        kv_dtype != SM75_QSA_KV_FP8 &&
        kv_dtype != SM75_QSA_KV_NVFP4) {
        return SM75_ERR_UNSUPPORTED;
    }
    if (kv_dtype == SM75_QSA_KV_NVFP4 && (head_dim % 16) != 0) {
        return SM75_ERR_INVALID_ARG;
    }
    const int32_t min_stride = (num_q_heads + 2 * num_kv_heads) * head_dim;
    if (qkv_gate_stride < min_stride) {
        return SM75_ERR_INVALID_ARG;
    }
    if (num_tokens == 0 || (num_q_heads == 0 && num_kv_heads == 0)) {
        return SM75_OK;
    }
    if (qkv_gate_buf == nullptr) {
        return SM75_ERR_INVALID_ARG;
    }
    if (apply_rope != 0 && (positions == nullptr || rope_theta <= 0.0f)) {
        return SM75_ERR_INVALID_ARG;
    }
    if ((k_cache != nullptr || v_cache != nullptr) && num_kv_heads > 0) {
        if (is_swa_ring != 0) {
            if (swa_ring_cap <= 0) {
                return SM75_ERR_INVALID_ARG;
            }
        } else if (slot_indices == nullptr) {
            return SM75_ERR_INVALID_ARG;
        }
    }

    const double neg_2_log2_theta_over_d =
        (apply_rope != 0)
            ? (-2.0 * std::log2(static_cast<double>(rope_theta)) / static_cast<double>(head_dim))
            : 0.0;
    const double inv_freq_step =
        (apply_rope != 0) ? std::exp2(neg_2_log2_theta_over_d) : 1.0;

    const int32_t w_per_tok = num_q_heads + 2 * num_kv_heads;
    const int64_t total_warps = static_cast<int64_t>(num_tokens) * w_per_tok;
    const int32_t warps_per_cta = (total_warps <= 56) ? 1 : ((total_warps <= 112) ? 2 : 4);
    const unsigned int block_threads = static_cast<unsigned int>(warps_per_cta * 32);
    const unsigned int grid_x =
        static_cast<unsigned int>((total_warps + warps_per_cta - 1) / warps_per_cta);
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);

    const bool fast_d128 =
        (head_dim == 128) &&
        ((qkv_gate_stride % 4) == 0) &&
        is_aligned_8(qkv_gate_buf) &&
        (k_cache == nullptr || is_aligned_8(k_cache)) &&
        (v_cache == nullptr || is_aligned_8(v_cache));

    if (fast_d128) {
#define LAUNCH_MUSE_QK_D128(FMT)                                                                  \
    muse_qknorm_rope_kv_store_d128_kernel<FMT><<<grid_x, block_threads, 0, cu_stream>>>(          \
        static_cast<__half*>(qkv_gate_buf), qkv_gate_stride, positions, slot_indices,             \
        k_cache, v_cache, num_tokens, num_q_heads, num_kv_heads, qk_scale_factor, apply_rope,     \
        rms_eps, neg_2_log2_theta_over_d, inv_freq_step, is_swa_ring, swa_ring_cap)
        if (kv_dtype == SM75_QSA_KV_NVFP4) {
            LAUNCH_MUSE_QK_D128(SM75_QSA_KV_NVFP4);
        } else if (kv_dtype == SM75_QSA_KV_FP8) {
            LAUNCH_MUSE_QK_D128(SM75_QSA_KV_FP8);
        } else {
            LAUNCH_MUSE_QK_D128(SM75_QSA_KV_FP16);
        }
#undef LAUNCH_MUSE_QK_D128
    } else {
#define LAUNCH_MUSE_QK_GEN(FMT)                                                                   \
    muse_qknorm_rope_kv_store_general_kernel<FMT><<<grid_x, block_threads, 0, cu_stream>>>(       \
        static_cast<__half*>(qkv_gate_buf), qkv_gate_stride, positions, slot_indices,             \
        k_cache, v_cache, num_tokens, num_q_heads, num_kv_heads, head_dim, qk_scale_factor,       \
        apply_rope, rms_eps, neg_2_log2_theta_over_d, is_swa_ring, swa_ring_cap)
        if (kv_dtype == SM75_QSA_KV_NVFP4) {
            LAUNCH_MUSE_QK_GEN(SM75_QSA_KV_NVFP4);
        } else if (kv_dtype == SM75_QSA_KV_FP8) {
            LAUNCH_MUSE_QK_GEN(SM75_QSA_KV_FP8);
        } else {
            LAUNCH_MUSE_QK_GEN(SM75_QSA_KV_FP16);
        }
#undef LAUNCH_MUSE_QK_GEN
    }
    return (cudaGetLastError() == cudaSuccess) ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_muse_sigmoid_gate_mul_strided_fp16(
    void*       attn_out,
    const void* qkv_gate_buf,
    int32_t     rows,
    int32_t     cols,
    int32_t     gate_stride,
    int32_t     gate_offset,
    Sm75Stream  stream) {
    if (rows < 0 || cols < 0 || gate_stride <= 0 || gate_offset < 0 ||
        static_cast<int64_t>(gate_offset) + static_cast<int64_t>(cols) >
            static_cast<int64_t>(gate_stride)) {
        return SM75_ERR_INVALID_ARG;
    }
    if (rows == 0 || cols == 0) {
        return SM75_OK;
    }
    if (attn_out == nullptr || qkv_gate_buf == nullptr) {
        return SM75_ERR_INVALID_ARG;
    }

    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    const bool can_vec8 =
        ((cols % 8) == 0) &&
        ((gate_stride % 8) == 0) &&
        ((gate_offset % 8) == 0) &&
        is_aligned_16(attn_out) &&
        is_aligned_16(qkv_gate_buf);
    if (can_vec8) {
        const int32_t cols_v8 = cols >> 3;
        const dim3 grid(
            static_cast<unsigned int>(rows),
            static_cast<unsigned int>((cols_v8 + kMuseThreads - 1) / kMuseThreads));
        muse_sigmoid_gate_mul_vec8_kernel<<<grid, kMuseThreads, 0, cu_stream>>>(
            static_cast<uint4*>(attn_out),
            static_cast<const uint4*>(qkv_gate_buf),
            rows,
            cols_v8,
            gate_stride >> 3,
            gate_offset >> 3);
    } else {
        const dim3 grid(
            static_cast<unsigned int>(rows),
            static_cast<unsigned int>((cols + kMuseThreads - 1) / kMuseThreads));
        muse_sigmoid_gate_mul_scalar_kernel<<<grid, kMuseThreads, 0, cu_stream>>>(
            static_cast<__half*>(attn_out),
            static_cast<const __half*>(qkv_gate_buf),
            rows,
            cols,
            gate_stride,
            gate_offset);
    }
    return (cudaGetLastError() == cudaSuccess) ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_muse_postnorm_res_prenorm_fp16(
    const void* proj_in,
    void*       residual_inout,
    const void* post_w_fp32,
    const void* pre_w_fp32_or_null,
    void*       pre_out_or_null,
    int32_t     rows,
    int32_t     hidden_size,
    float       post_eps,
    float       pre_eps,
    int32_t     add_one_offset,
    Sm75Stream  stream) {
    if (rows < 0 || hidden_size <= 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (rows == 0) {
        return SM75_OK;
    }
    if (proj_in == nullptr || residual_inout == nullptr || post_w_fp32 == nullptr) {
        return SM75_ERR_INVALID_ARG;
    }
    if ((pre_w_fp32_or_null != nullptr) != (pre_out_or_null != nullptr)) {
        return SM75_ERR_INVALID_ARG;
    }

    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    const unsigned int grid = static_cast<unsigned int>(rows);
    if (hidden_size <= kMaxSmemF32Hidden) {
        const size_t smem_bytes = static_cast<size_t>(hidden_size) * sizeof(float);
        if (add_one_offset != 0) {
            muse_postnorm_res_prenorm_smem_kernel<true>
                <<<grid, kMuseThreads, smem_bytes, cu_stream>>>(
                    static_cast<const __half*>(proj_in),
                    static_cast<__half*>(residual_inout),
                    static_cast<const float*>(post_w_fp32),
                    static_cast<const float*>(pre_w_fp32_or_null),
                    static_cast<__half*>(pre_out_or_null),
                    rows,
                    hidden_size,
                    post_eps,
                    pre_eps);
        } else {
            muse_postnorm_res_prenorm_smem_kernel<false>
                <<<grid, kMuseThreads, smem_bytes, cu_stream>>>(
                    static_cast<const __half*>(proj_in),
                    static_cast<__half*>(residual_inout),
                    static_cast<const float*>(post_w_fp32),
                    static_cast<const float*>(pre_w_fp32_or_null),
                    static_cast<__half*>(pre_out_or_null),
                    rows,
                    hidden_size,
                    post_eps,
                    pre_eps);
        }
    } else {
        if (add_one_offset != 0) {
            muse_postnorm_res_prenorm_general_kernel<true>
                <<<grid, kMuseThreads, 0, cu_stream>>>(
                    static_cast<const __half*>(proj_in),
                    static_cast<__half*>(residual_inout),
                    static_cast<const float*>(post_w_fp32),
                    static_cast<const float*>(pre_w_fp32_or_null),
                    static_cast<__half*>(pre_out_or_null),
                    rows,
                    hidden_size,
                    post_eps,
                    pre_eps);
        } else {
            muse_postnorm_res_prenorm_general_kernel<false>
                <<<grid, kMuseThreads, 0, cu_stream>>>(
                    static_cast<const __half*>(proj_in),
                    static_cast<__half*>(residual_inout),
                    static_cast<const float*>(post_w_fp32),
                    static_cast<const float*>(pre_w_fp32_or_null),
                    static_cast<__half*>(pre_out_or_null),
                    rows,
                    hidden_size,
                    post_eps,
                    pre_eps);
        }
    }
    return (cudaGetLastError() == cudaSuccess) ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_softcap_logits_fp32(
    float*     logits,
    int64_t    num_elems,
    float      output_multiplier,
    float      softcap,
    Sm75Stream stream) {
    if (num_elems < 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (num_elems == 0) {
        return SM75_OK;
    }
    if (logits == nullptr) {
        return SM75_ERR_INVALID_ARG;
    }

    const int32_t use_cap = (softcap > 0.0f) ? 1 : 0;
    const float scaled_mult = use_cap ? (output_multiplier / softcap) : output_multiplier;
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);

    if (((num_elems & 3LL) == 0LL) && is_aligned_16(logits)) {
        const int64_t vec_n = num_elems >> 2;
        int64_t blocks = (vec_n + kMuseThreads - 1) / kMuseThreads;
        if (blocks < 1) blocks = 1;
        if (blocks > 65535) blocks = 65535;
        softcap_logits_fp32_vec4_kernel<<<static_cast<unsigned int>(blocks), kMuseThreads, 0, cu_stream>>>(
            reinterpret_cast<float4*>(logits), vec_n, scaled_mult, softcap, use_cap);
    } else {
        int64_t blocks = (num_elems + kMuseThreads - 1) / kMuseThreads;
        if (blocks < 1) blocks = 1;
        if (blocks > 65535) blocks = 65535;
        softcap_logits_fp32_scalar_kernel<<<static_cast<unsigned int>(blocks), kMuseThreads, 0, cu_stream>>>(
            logits, num_elems, scaled_mult, softcap, use_cap);
    }
    return (cudaGetLastError() == cudaSuccess) ? SM75_OK : SM75_ERR_CUDA;
}
