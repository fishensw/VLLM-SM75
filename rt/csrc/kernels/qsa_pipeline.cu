// SPDX-License-Identifier: Apache-2.0
// Pure C-ABI SM75 QSA Pipeline kernels (ZERO PyTorch / Python deps):
//   1. sm75_qsa_kv_quant_store        (FP16 / software FP8 E4M3fn / NVFP4 144B exact match with qsa_sm75_paged.cu)
//   2. sm75_qsa_mqa_indexer_fp16      (legacy multi-head K FP16 -> FP32 paged indexer scoring with ReLU)
//   3. sm75_qsa_persistent_topk       (exact 32-bit MSB Radix Select in SMEM, outputs [num_tokens, top_k + 1])
//   4. sm75_qsa_compress_store_fp16   (R1A-02: compress_ratio=4 raw-K ring + mean-pool + GemmaRMSNorm + NeoX RoPE -> FP16)
//   5. sm75_qsa_mqa_paged_decode_fp16 (R1A-03: single-kernel GPU-driven visible_blocks 1-head MQA FP16 decode)
//   6. sm75_qsa_expand_block_indices  (R1A-02: expand top-512 compressed blocks + open tail + trailing valid count)
//   7. sm75_qsa_topk_fast             (R1A-3: multi-CTA 11-bit MSB histogram + 3-pass tie radix exact Top-K)
// Guaranteed LOCAL == 0 B and 100% CUDA Graph capture safe.

#include "sm75_aot.h"

#include <cmath>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <math_constants.h>
#include <stdint.h>

namespace {

constexpr int kKvThreads = 256;
constexpr int kIdxThreads = 128;  // 4 warps
constexpr int kIdxWarps = kIdxThreads / 32;
constexpr int kIdxTilePos = 64;
constexpr int kIdxMaxSmemQ = 2048;  // 4 KiB FP16 Q cache (Qwen4: 4 * 128 = 512)
constexpr int kTopkThreads = 256;   // 8 warps = 256 radix buckets
constexpr int kTopkWarps = kTopkThreads / 32;
constexpr int kTopkFastBuckets = 2048;   // 11-bit MSB (key >> 21)
constexpr int kTopkFastCtas = 32;        // 32 CTAs per token for parallel hist & scatter
constexpr int kTopkFastMaxTies = 8192;   // max ties in threshold 11-bit bucket before exact fallback
constexpr int kTopkFastWsPerToken = SM75_QSA_TOPK_FAST_WS_PER_TOKEN;  // 73,856 B (128B aligned)
constexpr int kTopkFastOffHist = 0;      // uint32_t[2048]  =  8,192 B
constexpr int kTopkFastOffMeta = 8192;   // uint32_t[16]    =     64 B
constexpr int kTopkFastOffTieKeys = 8256;   // uint32_t[8192] = 32,768 B
constexpr int kTopkFastOffTiePos = 41024;   // int32_t[8192]  = 32,768 B
static_assert(
    kTopkFastOffTiePos + kTopkFastMaxTies * static_cast<int>(sizeof(int32_t)) <= kTopkFastWsPerToken,
    "SM75_QSA_TOPK_FAST_WS_PER_TOKEN must hold hist + meta + tie_keys + tie_pos");
static_assert((kTopkFastWsPerToken % 16) == 0, "SM75_QSA_TOPK_FAST_WS_PER_TOKEN must be 16B aligned");
constexpr int kCompressThreads = 128;       // 4 warps
constexpr int kCompressWarps = kCompressThreads / 32;
constexpr int kCompressMaxSmemDim = 1024;   // 4 KiB FP32 staging (Qwen4 idx_dim = 128)
constexpr int kDecodeThreads = 128;         // 4 warps = 8 half-warps
constexpr int kDecodeHalfWarps = kDecodeThreads / 16;
constexpr int kDecodeTilePos = 64;

__host__ __forceinline__ bool is_aligned_8(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 7u) == 0u;
}

__host__ __forceinline__ bool is_aligned_16(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return v;
}

__device__ __forceinline__ float block_reduce_max_256(float v, float* smem_warps) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    v = warp_reduce_max(v);
    if (lane == 0) {
        smem_warps[warp] = v;
    }
    __syncthreads();
    float out = -CUDART_INF_F;
    if (warp == 0) {
        const float wv = (lane < 8) ? smem_warps[lane] : -CUDART_INF_F;
        out = warp_reduce_max(wv);
    }
    return out;
}

__device__ __forceinline__ float block_reduce_sum_256(float v, float* smem_warps) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    v = warp_reduce_sum(v);
    if (lane == 0) {
        smem_warps[warp] = v;
    }
    __syncthreads();
    float out = 0.0f;
    if (warp == 0) {
        const float wv = (lane < 8) ? smem_warps[lane] : 0.0f;
        out = warp_reduce_sum(wv);
    }
    return out;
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

// Half-warp (16-lane) sum reduction with explicit half-warp mask (SM75 ITS-safe).
__device__ __forceinline__ float halfwarp_reduce_sum_masked(float v, uint32_t hw_mask) {
    v += __shfl_xor_sync(hw_mask, v, 8);
    v += __shfl_xor_sync(hw_mask, v, 4);
    v += __shfl_xor_sync(hw_mask, v, 2);
    v += __shfl_xor_sync(hw_mask, v, 1);
    return v;
}

// Pure-register FP64 2^x (zero libdevice calls, strictly LOCAL == 0 B, <1e-14 rel err).
// Bit-for-bit identical to qwen4_full_ops.cu::exp2_f64_reg.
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

// Pure-register FP64 3-part Cody-Waite + degree-12/13 Taylor sincos.
// Avoids libdevice Payne-Hanek local spills (strictly LOCAL == 0 B) and matches
// qwen4_full_ops.cu::sincos_f64_reg bit-for-bit up to pos = 10,000,000.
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

__device__ __forceinline__ uint32_t decode_nvfp4_byte_to_h2_u32(uint32_t packed, __half2 scale) {
    constexpr uint32_t fp16_high_bytes_0_3 = 0x3e3c3800u;
    constexpr uint32_t fp16_high_bytes_4_7 = 0x46444240u;
    const uint32_t selector = ((packed & 7u) << 4) | ((packed & 0x70u) << 8);
    const uint32_t magnitude =
        __byte_perm(fp16_high_bytes_0_3, fp16_high_bytes_4_7, selector) & 0xff00ff00u;
    const uint32_t bits = magnitude | ((packed & 8u) << 12) | ((packed & 0x80u) << 24);
    const __half2_raw unpacked{
        static_cast<unsigned short>(bits),
        static_cast<unsigned short>(bits >> 16)};
    return half2_to_u32(__hmul2(scale, __half2(unpacked)));
}

__device__ __forceinline__ uint4 decode_nvfp4_word_to_u4(uint32_t word, __half2 scale) {
    uint4 res;
    res.x = decode_nvfp4_byte_to_h2_u32((word >> 0) & 0xffu, scale);
    res.y = decode_nvfp4_byte_to_h2_u32((word >> 8) & 0xffu, scale);
    res.z = decode_nvfp4_byte_to_h2_u32((word >> 16) & 0xffu, scale);
    res.w = decode_nvfp4_byte_to_h2_u32((word >> 24) & 0xffu, scale);
    return res;
}

// Half-warp (16-lane) max reduction for NVFP4 group-of-16 scaling.
__device__ __forceinline__ float halfwarp_reduce_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return v;
}

// Exact software IEEE-754 FP32 -> FP8 E4M3fn round-to-nearest-even (SM75 has no native FP8 cvt).
// Clamps finite/inf inputs to [-448.0f, 448.0f] (0x7e / 0xfe); NaN maps to 0x7f.
// Uses pure bitwise NaN check so it remains exact even under --use_fast_math.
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
        // Subnormal range [0, 2^-6): step is 2^-9 (= 1/512).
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
    const int32_t exp_fp8 = exp_f32 - 120;  // 127 - 7
    if (exp_fp8 >= 15 && man3 >= 7u) {
        return static_cast<uint8_t>(sign | 0x7eu);
    }
    return static_cast<uint8_t>(sign | (static_cast<uint32_t>(exp_fp8) << 3) | man3);
}

// Exact software FP8 E4M3fn -> FP32 decode (for finite positive scale bytes).
__device__ __forceinline__ float fp8_e4m3fn_to_float(uint8_t b) {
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

// Exact round-to-nearest-even FP32 -> 4-bit E2M1 nibble:
// magnitudes {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}, bit 3 = sign.
// Matches qsa_sm75_paged.cu::decode_nvfp4_word_to_dst bit-for-bit.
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

// =========================================================================
// 1. QSA KV Quant Store (FP16 / FP8 E4M3fn / NVFP4 144B; supports K-only)
// =========================================================================
template <bool HAS_V>
__global__ __launch_bounds__(kKvThreads)
void qsa_kv_store_fp16_vec8_kernel(
    const uint4* __restrict__ k_in,
    const uint4* __restrict__ v_in,
    const int64_t* __restrict__ slot_mapping,
    uint4* __restrict__ k_cache,
    uint4* __restrict__ v_cache,
    int32_t num_tokens,
    int32_t kv_heads,
    int32_t head_vec8,
    int32_t page_size) {
    const int32_t t = static_cast<int32_t>(blockIdx.x);
    const int32_t h = static_cast<int32_t>(blockIdx.y);
    if (t >= num_tokens || h >= kv_heads) {
        return;
    }
    const int64_t slot = slot_mapping[t];
    if (slot < 0) {
        return;
    }
    const int64_t block_idx = slot / page_size;
    const int64_t page_off = slot - block_idx * page_size;
    const int64_t src_base = (static_cast<int64_t>(t) * kv_heads + h) * head_vec8;
    const int64_t dst_base = ((block_idx * page_size + page_off) * kv_heads + h) * head_vec8;

    for (int32_t i = threadIdx.x; i < head_vec8; i += kKvThreads) {
        k_cache[dst_base + i] = k_in[src_base + i];
        if constexpr (HAS_V) {
            v_cache[dst_base + i] = v_in[src_base + i];
        }
    }
}

template <bool HAS_V>
__global__ __launch_bounds__(kKvThreads)
void qsa_kv_store_fp16_scalar_kernel(
    const __half* __restrict__ k_in,
    const __half* __restrict__ v_in,
    const int64_t* __restrict__ slot_mapping,
    __half* __restrict__ k_cache,
    __half* __restrict__ v_cache,
    int32_t num_tokens,
    int32_t kv_heads,
    int32_t head_dim,
    int32_t page_size) {
    const int32_t t = static_cast<int32_t>(blockIdx.x);
    const int32_t h = static_cast<int32_t>(blockIdx.y);
    if (t >= num_tokens || h >= kv_heads) {
        return;
    }
    const int64_t slot = slot_mapping[t];
    if (slot < 0) {
        return;
    }
    const int64_t block_idx = slot / page_size;
    const int64_t page_off = slot - block_idx * page_size;
    const int64_t src_base = (static_cast<int64_t>(t) * kv_heads + h) * head_dim;
    const int64_t dst_base = ((block_idx * page_size + page_off) * kv_heads + h) * head_dim;

    for (int32_t d = threadIdx.x; d < head_dim; d += kKvThreads) {
        k_cache[dst_base + d] = k_in[src_base + d];
        if constexpr (HAS_V) {
            v_cache[dst_base + d] = v_in[src_base + d];
        }
    }
}

constexpr int kKvWarpThreads = 128;  // 4 warps = 4 (token, head) rows per CTA

__device__ __forceinline__ uint32_t pack_fp8_4(float v0, float v1, float v2, float v3) {
    return static_cast<uint32_t>(float_to_fp8_e4m3fn(v0)) |
           (static_cast<uint32_t>(float_to_fp8_e4m3fn(v1)) << 8) |
           (static_cast<uint32_t>(float_to_fp8_e4m3fn(v2)) << 16) |
           (static_cast<uint32_t>(float_to_fp8_e4m3fn(v3)) << 24);
}

__device__ __forceinline__ uint2 quant_fp16_u4_to_fp8_u2(uint4 raw, float inv_scale) {
    const float2 f0 = __half22float2(u32_to_half2(raw.x));
    const float2 f1 = __half22float2(u32_to_half2(raw.y));
    const float2 f2 = __half22float2(u32_to_half2(raw.z));
    const float2 f3 = __half22float2(u32_to_half2(raw.w));
    uint2 out;
    out.x = pack_fp8_4(f0.x * inv_scale, f0.y * inv_scale, f1.x * inv_scale, f1.y * inv_scale);
    out.y = pack_fp8_4(f2.x * inv_scale, f2.y * inv_scale, f3.x * inv_scale, f3.y * inv_scale);
    return out;
}

// #2019 Vectorized FP8 KV Store: uint4 (8x FP16) loads -> uint2 (8x FP8) coalesced stores.
// 1 warp per (token, head), 4 warps/CTA, 0 B SMEM, 0 B LMEM, 0 B STACK.
template <bool HAS_V>
__global__ __launch_bounds__(kKvWarpThreads)
void qsa_kv_store_fp8_vec8_kernel(
    const uint4* __restrict__ k_in,
    const uint4* __restrict__ v_in,
    const int64_t* __restrict__ slot_mapping,
    uint2* __restrict__ k_cache,
    uint2* __restrict__ v_cache,
    int32_t num_tokens,
    int32_t kv_heads,
    int32_t head_vec8,
    int32_t page_size,
    float inv_k_scale,
    float inv_v_scale) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t row = static_cast<int64_t>(blockIdx.x) * (kKvWarpThreads >> 5) + warp;
    const int64_t total_rows = static_cast<int64_t>(num_tokens) * kv_heads;
    if (row >= total_rows) {
        return;
    }
    const int32_t t = static_cast<int32_t>(row / kv_heads);
    const int32_t h = static_cast<int32_t>(row - static_cast<int64_t>(t) * kv_heads);
    const int64_t slot = slot_mapping[t];
    if (slot < 0) {
        return;
    }
    const int64_t block_idx = slot / page_size;
    const int64_t page_off = slot - block_idx * page_size;
    const int64_t src_base = row * head_vec8;
    const int64_t dst_base = ((block_idx * page_size + page_off) * kv_heads + h) * head_vec8;

    for (int32_t v = lane; v < head_vec8; v += 32) {
        k_cache[dst_base + v] = quant_fp16_u4_to_fp8_u2(k_in[src_base + v], inv_k_scale);
        if constexpr (HAS_V) {
            v_cache[dst_base + v] = quant_fp16_u4_to_fp8_u2(v_in[src_base + v], inv_v_scale);
        }
    }
}

template <bool HAS_V>
__global__ __launch_bounds__(kKvThreads)
void qsa_kv_store_fp8_kernel(
    const __half* __restrict__ k_in,
    const __half* __restrict__ v_in,
    const int64_t* __restrict__ slot_mapping,
    uint8_t* __restrict__ k_cache,
    uint8_t* __restrict__ v_cache,
    int32_t num_tokens,
    int32_t kv_heads,
    int32_t head_dim,
    int32_t page_size,
    float inv_k_scale,
    float inv_v_scale) {
    const int32_t t = static_cast<int32_t>(blockIdx.x);
    const int32_t h = static_cast<int32_t>(blockIdx.y);
    if (t >= num_tokens || h >= kv_heads) {
        return;
    }
    const int64_t slot = slot_mapping[t];
    if (slot < 0) {
        return;
    }
    const int64_t block_idx = slot / page_size;
    const int64_t page_off = slot - block_idx * page_size;
    const int64_t src_base = (static_cast<int64_t>(t) * kv_heads + h) * head_dim;
    const int64_t dst_base = ((block_idx * page_size + page_off) * kv_heads + h) * head_dim;

    for (int32_t d = threadIdx.x; d < head_dim; d += kKvThreads) {
        const float kv = __half2float(k_in[src_base + d]) * inv_k_scale;
        k_cache[dst_base + d] = float_to_fp8_e4m3fn(kv);
        if constexpr (HAS_V) {
            const float vv = __half2float(v_in[src_base + d]) * inv_v_scale;
            v_cache[dst_base + d] = float_to_fp8_e4m3fn(vv);
        }
    }
}

// Quantize 8 register floats (1 lane = half of a 16-element NVFP4 group) -> uint4 nibble + uint4 scale stores.
// All 32 lanes must participate uniformly; writes 128 B nibbles (8x uint4) + 16 B scales (1x uint4).
__device__ __forceinline__ void quant_store_nvfp4_chunk256_regs(
    float v0, float v1, float v2, float v3,
    float v4, float v5, float v6, float v7,
    uint8_t* __restrict__ dst_nib,
    uint8_t* __restrict__ dst_scale,
    float inv_ext_scale,
    int lane) {
    v0 *= inv_ext_scale;
    v1 *= inv_ext_scale;
    v2 *= inv_ext_scale;
    v3 *= inv_ext_scale;
    v4 *= inv_ext_scale;
    v5 *= inv_ext_scale;
    v6 *= inv_ext_scale;
    v7 *= inv_ext_scale;

    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7))));
    // Adjacent lanes (2g, 2g+1) form one exact 16-element NVFP4 group -> 1 single warp shuffle.
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));

    uint8_t scale_byte = 0u;
    float inv_s = 0.0f;
    if (amax > 0.0f) {
        scale_byte = float_to_fp8_e4m3fn(amax * (1.0f / 6.0f));
        if ((scale_byte & 0x7fu) == 0u) {
            scale_byte = 0x01u;
        }
        const float s_quant = fp8_e4m3fn_to_float(scale_byte);
        inv_s = (s_quant > 0.0f) ? (1.0f / s_quant) : 0.0f;
    }

    const uint32_t b0 = static_cast<uint32_t>(
        (float_to_e2m1_nibble(v0 * inv_s) & 0x0fu) |
        ((float_to_e2m1_nibble(v1 * inv_s) & 0x0fu) << 4));
    const uint32_t b1 = static_cast<uint32_t>(
        (float_to_e2m1_nibble(v2 * inv_s) & 0x0fu) |
        ((float_to_e2m1_nibble(v3 * inv_s) & 0x0fu) << 4));
    const uint32_t b2 = static_cast<uint32_t>(
        (float_to_e2m1_nibble(v4 * inv_s) & 0x0fu) |
        ((float_to_e2m1_nibble(v5 * inv_s) & 0x0fu) << 4));
    const uint32_t b3 = static_cast<uint32_t>(
        (float_to_e2m1_nibble(v6 * inv_s) & 0x0fu) |
        ((float_to_e2m1_nibble(v7 * inv_s) & 0x0fu) << 4));
    const uint32_t nib_word = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);

    // Gather 4 lanes (16 bytes) -> 8 coalesced uint4 nibble stores (128 B).
    const uint32_t w0 = nib_word;
    const uint32_t w1 = __shfl_down_sync(0xffffffffu, nib_word, 1);
    const uint32_t w2 = __shfl_down_sync(0xffffffffu, nib_word, 2);
    const uint32_t w3 = __shfl_down_sync(0xffffffffu, nib_word, 3);
    if ((lane & 3) == 0) {
        reinterpret_cast<uint4*>(dst_nib)[lane >> 2] = make_uint4(w0, w1, w2, w3);
    }

    // Gather 16 scale bytes from even lanes 0,2,...,30 -> 1 single uint4 scale store (16 B).
    const uint32_t sb0 = static_cast<uint32_t>(scale_byte);
    const uint32_t sb1 = __shfl_down_sync(0xffffffffu, sb0, 2);
    const uint32_t sb2 = __shfl_down_sync(0xffffffffu, sb0, 4);
    const uint32_t sb3 = __shfl_down_sync(0xffffffffu, sb0, 6);
    const uint32_t sc_word = sb0 | (sb1 << 8) | (sb2 << 16) | (sb3 << 24);
    const uint32_t sc0 = sc_word;
    const uint32_t sc1 = __shfl_down_sync(0xffffffffu, sc_word, 8);
    const uint32_t sc2 = __shfl_down_sync(0xffffffffu, sc_word, 16);
    const uint32_t sc3 = __shfl_down_sync(0xffffffffu, sc_word, 24);
    if (lane == 0) {
        *reinterpret_cast<uint4*>(dst_scale) = make_uint4(sc0, sc1, sc2, sc3);
    }
}

// Quantize 4 register floats per lane (32 lanes = 128 elements = 8 NVFP4 groups) ->
// 8 coalesced uint2 nibble stores (64 B) + 1 uint2 scale store (8 B).
__device__ __forceinline__ void quant_store_nvfp4_chunk128_regs(
    float v0, float v1, float v2, float v3,
    uint8_t* __restrict__ dst_nib,
    uint8_t* __restrict__ dst_scale,
    float inv_ext_scale,
    int lane) {
    v0 *= inv_ext_scale;
    v1 *= inv_ext_scale;
    v2 *= inv_ext_scale;
    v3 *= inv_ext_scale;

    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    // 4 consecutive lanes (4g..4g+3) form one 16-element NVFP4 group -> 2 warp shuffles.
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
        inv_s = (s_quant > 0.0f) ? (1.0f / s_quant) : 0.0f;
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

__device__ __forceinline__ void quant_store_nvfp4_row_u4(
    const uint4* __restrict__ src_u4,
    uint8_t* __restrict__ dst,
    int32_t head_dim,
    float inv_ext_scale,
    int lane) {
    const int32_t nibble_bytes = head_dim >> 1;
    for (int32_t base = 0; base < head_dim; base += 256) {
        const uint4 raw = src_u4[(base >> 3) + lane];
        const float2 f0 = __half22float2(u32_to_half2(raw.x));
        const float2 f1 = __half22float2(u32_to_half2(raw.y));
        const float2 f2 = __half22float2(u32_to_half2(raw.z));
        const float2 f3 = __half22float2(u32_to_half2(raw.w));
        quant_store_nvfp4_chunk256_regs(
            f0.x, f0.y, f1.x, f1.y, f2.x, f2.y, f3.x, f3.y,
            dst + (base >> 1), dst + nibble_bytes + (base >> 4), inv_ext_scale, lane);
    }
}

__device__ __forceinline__ void quant_store_nvfp4_row_u2(
    const uint2* __restrict__ src_u2,
    uint8_t* __restrict__ dst,
    int32_t head_dim,
    float inv_ext_scale,
    int lane) {
    const int32_t nibble_bytes = head_dim >> 1;
    for (int32_t base = 0; base < head_dim; base += 128) {
        const uint2 raw = src_u2[(base >> 2) + lane];
        const float2 f0 = __half22float2(u32_to_half2(raw.x));
        const float2 f1 = __half22float2(u32_to_half2(raw.y));
        quant_store_nvfp4_chunk128_regs(
            f0.x, f0.y, f1.x, f1.y,
            dst + (base >> 1), dst + nibble_bytes + (base >> 4), inv_ext_scale, lane);
    }
}

// #2019 Vectorized NVFP4 KV Store (USE_U4=true: head_dim % 256 == 0, 16B aligned uint4 stores;
// USE_U4=false: head_dim % 128 == 0, 8B aligned uint2 stores). 0 B SMEM, 0 B LMEM, 0 B STACK.
template <bool HAS_V, bool USE_U4>
__global__ __launch_bounds__(kKvWarpThreads)
void qsa_kv_store_nvfp4_vec_kernel(
    const void* __restrict__ k_in,
    const void* __restrict__ v_in,
    const int64_t* __restrict__ slot_mapping,
    uint8_t* __restrict__ k_cache,
    uint8_t* __restrict__ v_cache,
    int32_t num_tokens,
    int32_t kv_heads,
    int32_t head_dim,
    int32_t page_size,
    float inv_k_scale,
    float inv_v_scale) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t row = static_cast<int64_t>(blockIdx.x) * (kKvWarpThreads >> 5) + warp;
    const int64_t total_rows = static_cast<int64_t>(num_tokens) * kv_heads;
    if (row >= total_rows) {
        return;
    }
    const int32_t t = static_cast<int32_t>(row / kv_heads);
    const int32_t h = static_cast<int32_t>(row - static_cast<int64_t>(t) * kv_heads);
    const int64_t slot = slot_mapping[t];
    if (slot < 0) {
        return;
    }
    const int64_t block_idx = slot / page_size;
    const int64_t page_off = slot - block_idx * page_size;
    const int64_t row_bytes = static_cast<int64_t>(head_dim >> 1) + static_cast<int64_t>(head_dim >> 4);
    const int64_t dst_base = ((block_idx * page_size + page_off) * kv_heads + h) * row_bytes;

    if constexpr (USE_U4) {
        const int64_t src_u4_off = row * (head_dim >> 3);
        quant_store_nvfp4_row_u4(
            static_cast<const uint4*>(k_in) + src_u4_off, k_cache + dst_base, head_dim, inv_k_scale, lane);
        if constexpr (HAS_V) {
            quant_store_nvfp4_row_u4(
                static_cast<const uint4*>(v_in) + src_u4_off, v_cache + dst_base, head_dim, inv_v_scale, lane);
        }
    } else {
        const int64_t src_u2_off = row * (head_dim >> 2);
        quant_store_nvfp4_row_u2(
            static_cast<const uint2*>(k_in) + src_u2_off, k_cache + dst_base, head_dim, inv_k_scale, lane);
        if constexpr (HAS_V) {
            quant_store_nvfp4_row_u2(
                static_cast<const uint2*>(v_in) + src_u2_off, v_cache + dst_base, head_dim, inv_v_scale, lane);
        }
    }
}

__device__ __forceinline__ void quant_store_nvfp4_row(
    const __half* __restrict__ src,
    uint8_t* __restrict__ dst,
    int32_t head_dim,
    float inv_ext_scale) {
    const int32_t nibble_bytes = head_dim >> 1;
    const int32_t padded_dim = ((head_dim + 31) / 32) * 32;
    const int lane_in_grp = threadIdx.x & 15;

    for (int32_t d = threadIdx.x; d < padded_dim; d += kKvThreads) {
        const bool active = (d < head_dim);
        const float val = active ? (__half2float(src[d]) * inv_ext_scale) : 0.0f;
        const float amax = halfwarp_reduce_max(fabsf(val));

        uint8_t scale_byte = 0u;
        float inv_s = 0.0f;
        if (amax > 0.0f) {
            scale_byte = float_to_fp8_e4m3fn(amax * (1.0f / 6.0f));
            if ((scale_byte & 0x7fu) == 0u) {
                // Avoid underflowing tiny non-zero groups to scale 0.
                scale_byte = 0x01u;
            }
            const float s_quant = fp8_e4m3fn_to_float(scale_byte);
            inv_s = (s_quant > 0.0f) ? (1.0f / s_quant) : 0.0f;
        }

        const uint8_t nib = active ? float_to_e2m1_nibble(val * inv_s) : 0u;
        const uint8_t hi_nib = static_cast<uint8_t>(
            __shfl_down_sync(0xffffffffu, static_cast<uint32_t>(nib), 1));

        if (active && ((lane_in_grp & 1) == 0)) {
            dst[d >> 1] = static_cast<uint8_t>((nib & 0x0fu) | ((hi_nib & 0x0fu) << 4));
        }
        if (active && lane_in_grp == 0) {
            dst[nibble_bytes + (d >> 4)] = scale_byte;
        }
    }
}

template <bool HAS_V>
__global__ __launch_bounds__(kKvThreads)
void qsa_kv_store_nvfp4_kernel(
    const __half* __restrict__ k_in,
    const __half* __restrict__ v_in,
    const int64_t* __restrict__ slot_mapping,
    uint8_t* __restrict__ k_cache,
    uint8_t* __restrict__ v_cache,
    int32_t num_tokens,
    int32_t kv_heads,
    int32_t head_dim,
    int32_t page_size,
    float inv_k_scale,
    float inv_v_scale) {
    const int32_t t = static_cast<int32_t>(blockIdx.x);
    const int32_t h = static_cast<int32_t>(blockIdx.y);
    if (t >= num_tokens || h >= kv_heads) {
        return;
    }
    const int64_t slot = slot_mapping[t];
    if (slot < 0) {
        return;
    }
    const int64_t block_idx = slot / page_size;
    const int64_t page_off = slot - block_idx * page_size;
    const int64_t row_bytes = static_cast<int64_t>(head_dim >> 1) + static_cast<int64_t>(head_dim >> 4);
    const int64_t src_base = (static_cast<int64_t>(t) * kv_heads + h) * head_dim;
    const int64_t dst_base = ((block_idx * page_size + page_off) * kv_heads + h) * row_bytes;

    quant_store_nvfp4_row(k_in + src_base, k_cache + dst_base, head_dim, inv_k_scale);
    if constexpr (HAS_V) {
        quant_store_nvfp4_row(v_in + src_base, v_cache + dst_base, head_dim, inv_v_scale);
    }
}

// =========================================================================
// 2. QSA FP16 MQA Indexer Scoring
//    scores_out[t, pos] = sum_h relu(q_idx[t, h] . k_idx_cache[page, off, h]) * scale
// =========================================================================
__global__ __launch_bounds__(kIdxThreads)
void qsa_mqa_indexer_fp16_kernel(
    const __half* __restrict__ q_idx,
    const __half* __restrict__ k_idx_cache,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ token_to_req,
    const int32_t* __restrict__ seq_lens,
    float* __restrict__ scores_out,
    int32_t num_tokens,
    int32_t idx_heads,
    int32_t idx_dim,
    int32_t page_size,
    int32_t max_blocks_per_seq,
    int32_t max_seq_len,
    float scale,
    int32_t num_pos_tiles) {
    __shared__ __align__(16) __half s_q[kIdxMaxSmemQ];

    const int32_t t = static_cast<int32_t>(blockIdx.x);
    if (t >= num_tokens) {
        return;
    }

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int32_t req = (token_to_req != nullptr) ? token_to_req[t] : t;
    // seq_lens is per-token causal visible KV length (consistent with sm75_qsa_persistent_topk).
    const int32_t raw_seq_len = (seq_lens != nullptr) ? seq_lens[t] : max_seq_len;
    const int32_t valid_len = (raw_seq_len < 0) ? 0 : (raw_seq_len < max_seq_len ? raw_seq_len : max_seq_len);

    const int32_t q_elems = idx_heads * idx_dim;
    const bool use_smem_q = (q_elems <= kIdxMaxSmemQ);
    const __half* q_row = q_idx + static_cast<int64_t>(t) * q_elems;

    if (use_smem_q) {
        for (int32_t i = tid; i < q_elems; i += kIdxThreads) {
            s_q[i] = q_row[i];
        }
        __syncthreads();
    }

    const __half* q_src = use_smem_q ? s_q : q_row;
    const bool can_half2 = ((idx_dim & 1) == 0) &&
                           ((reinterpret_cast<uintptr_t>(q_src) & 3u) == 0u) &&
                           ((reinterpret_cast<uintptr_t>(k_idx_cache) & 3u) == 0u);
    const int32_t idx_dim2 = idx_dim >> 1;
    const int64_t head_stride = static_cast<int64_t>(idx_dim);
    const int64_t token_cache_stride = static_cast<int64_t>(idx_heads) * head_stride;
    const int64_t block_cache_stride = static_cast<int64_t>(page_size) * token_cache_stride;
    float* out_row = scores_out + static_cast<int64_t>(t) * max_seq_len;

    for (int32_t tile = static_cast<int32_t>(blockIdx.y); tile < num_pos_tiles; tile += static_cast<int32_t>(gridDim.y)) {
        const int32_t tile_start = tile * kIdxTilePos;
        const int32_t tile_end = (tile_start + kIdxTilePos < max_seq_len)
                                     ? (tile_start + kIdxTilePos)
                                     : max_seq_len;

        for (int32_t pos = tile_start + warp; pos < tile_end; pos += kIdxWarps) {
            if (req < 0 || pos >= valid_len) {
                if (lane == 0) {
                    out_row[pos] = -CUDART_INF_F;
                }
                continue;
            }

            const int32_t logical_page = pos / page_size;
            const int32_t page_off = pos - logical_page * page_size;
            int32_t phys_page = -1;
            if (logical_page < max_blocks_per_seq) {
                phys_page = block_table[static_cast<int64_t>(req) * max_blocks_per_seq + logical_page];
            }
            if (phys_page < 0) {
                if (lane == 0) {
                    out_row[pos] = -CUDART_INF_F;
                }
                continue;
            }

            const __half* k_tok = k_idx_cache +
                                  static_cast<int64_t>(phys_page) * block_cache_stride +
                                  static_cast<int64_t>(page_off) * token_cache_stride;

            float score_sum = 0.0f;
            if (can_half2) {
                for (int32_t h = 0; h < idx_heads; ++h) {
                    const __half2* qh2 = reinterpret_cast<const __half2*>(q_src + static_cast<int64_t>(h) * head_stride);
                    const __half2* kh2 = reinterpret_cast<const __half2*>(k_tok + static_cast<int64_t>(h) * head_stride);
                    float dot = 0.0f;
                    for (int32_t d2 = lane; d2 < idx_dim2; d2 += 32) {
                        const float2 qf = __half22float2(qh2[d2]);
                        const float2 kf = __half22float2(kh2[d2]);
                        dot += qf.x * kf.x + qf.y * kf.y;
                    }
                    dot = warp_reduce_sum(dot);
                    score_sum += fmaxf(dot, 0.0f);
                }
            } else {
                for (int32_t h = 0; h < idx_heads; ++h) {
                    const __half* qh = q_src + static_cast<int64_t>(h) * head_stride;
                    const __half* kh = k_tok + static_cast<int64_t>(h) * head_stride;
                    float dot = 0.0f;
                    for (int32_t d = lane; d < idx_dim; d += 32) {
                        dot += __half2float(qh[d]) * __half2float(kh[d]);
                    }
                    dot = warp_reduce_sum(dot);
                    score_sum += fmaxf(dot, 0.0f);
                }
            }

            if (lane == 0) {
                out_row[pos] = score_sum * scale;
            }
        }
    }
}

// =========================================================================
// 3. QSA Persistent Top-K (Exact 32-bit MSB Radix Select in SMEM, 0 B LMEM)
//    indices_out shape: [num_tokens, top_k + 1]
//    indices_out[t, 0..top_k-1]: selected positions (-1 if padded)
//    indices_out[t, top_k]:      valid count (directly consumed by sm75_qsa_paged_wmma)
// =========================================================================
__device__ __forceinline__ uint32_t float_to_ordered_u32(float x) {
    uint32_t bits = __float_as_uint(x);
    if ((bits & 0x7fffffffu) > 0x7f800000u) {
        return 0u;  // NaN maps below -inf
    }
    if (bits == 0x80000000u) {
        bits = 0u;  // canonicalize -0.0f to +0.0f
    }
    const uint32_t mask = (bits & 0x80000000u) ? 0xffffffffu : 0x80000000u;
    return bits ^ mask;
}

__global__ __launch_bounds__(kTopkThreads)
void qsa_persistent_topk_kernel(
    const float* __restrict__ scores_in,
    const int32_t* __restrict__ seq_lens,
    int32_t* __restrict__ indices_out,
    int32_t num_tokens,
    int32_t max_seq_len,
    int32_t top_k) {
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_warp_sums[kTopkWarps];
    __shared__ uint32_t s_warp_prefix[kTopkWarps];
    __shared__ uint32_t s_chosen_bucket;
    __shared__ uint32_t s_next_rem_k;
    __shared__ int32_t s_strict_pos;
    __shared__ int32_t s_tie_pos;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int64_t out_stride = static_cast<int64_t>(top_k) + 1;

    for (int32_t t = static_cast<int32_t>(blockIdx.x); t < num_tokens; t += static_cast<int32_t>(gridDim.x)) {
        const int32_t raw_len = (seq_lens != nullptr) ? seq_lens[t] : max_seq_len;
        const int32_t eff_len = (raw_len < 0) ? 0 : (raw_len < max_seq_len ? raw_len : max_seq_len);
        int32_t* out_row = indices_out + static_cast<int64_t>(t) * out_stride;

        // Fast path: sequence length fits completely within top_k.
        if (eff_len <= top_k) {
            for (int32_t i = tid; i < top_k; i += kTopkThreads) {
                out_row[i] = (i < eff_len) ? i : -1;
            }
            if (tid == 0) {
                out_row[top_k] = eff_len;
            }
            __syncthreads();
            continue;
        }

        const float* row = scores_in + static_cast<int64_t>(t) * max_seq_len;
        uint32_t prefix = 0u;
        uint32_t prefix_mask = 0u;
        uint32_t rem_k = static_cast<uint32_t>(top_k);

        // 4 radix passes (MSB byte 3 down to LSB byte 0) determine exact threshold_key.
        // Uses SM70+ warp-level __match_any_sync pre-aggregation so identical 0.0f ReLU keys
        // emit 1 SMEM atomic per warp instead of 32 serialized collisions.
        const int32_t padded_len_hist = ((eff_len + kTopkThreads - 1) / kTopkThreads) * kTopkThreads;
#pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const uint32_t shift = static_cast<uint32_t>(24 - 8 * pass);
            s_hist[tid] = 0u;
            __syncthreads();

            for (int32_t pos = tid; pos < padded_len_hist; pos += kTopkThreads) {
                bool active = false;
                uint32_t bucket = 0u;
                if (pos < eff_len) {
                    const uint32_t key = float_to_ordered_u32(row[pos]);
                    if ((key & prefix_mask) == prefix) {
                        active = true;
                        bucket = (key >> shift) & 0xffu;
                    }
                }
                const uint32_t active_mask = __ballot_sync(0xffffffffu, active);
                if (active) {
                    const uint32_t peer_mask = __match_any_sync(active_mask, bucket);
                    const int leader = __ffs(static_cast<int>(peer_mask)) - 1;
                    if (lane == leader) {
                        atomicAdd(&s_hist[bucket], static_cast<uint32_t>(__popc(peer_mask)));
                    }
                }
            }
            __syncthreads();

            // Parallel reverse exclusive scan (bucket 255 down to 0) across 256 threads.
            const uint32_t bucket_id = static_cast<uint32_t>(255 - tid);
            const uint32_t cnt = s_hist[bucket_id];
            uint32_t inc = cnt;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const uint32_t n = __shfl_up_sync(0xffffffffu, inc, off);
                if (lane >= off) {
                    inc += n;
                }
            }
            if (lane == 31) {
                s_warp_sums[warp] = inc;
            }
            __syncthreads();

            if (warp == 0) {
                const uint32_t ws = (lane < kTopkWarps) ? s_warp_sums[lane] : 0u;
                uint32_t winc = ws;
#pragma unroll
                for (int off = 1; off < kTopkWarps; off <<= 1) {
                    const uint32_t n = __shfl_up_sync(0xffffffffu, winc, off);
                    if (lane >= off) {
                        winc += n;
                    }
                }
                if (lane < kTopkWarps) {
                    s_warp_prefix[lane] = winc - ws;
                }
            }
            __syncthreads();

            const uint32_t ge_count = s_warp_prefix[warp] + inc;
            const uint32_t gt_count = ge_count - cnt;
            if (gt_count < rem_k && ge_count >= rem_k) {
                s_chosen_bucket = bucket_id;
                s_next_rem_k = rem_k - gt_count;
            }
            __syncthreads();

            prefix |= (s_chosen_bucket << shift);
            prefix_mask |= (0xffu << shift);
            rem_k = s_next_rem_k;
        }

        const uint32_t threshold_key = prefix;
        const int32_t tie_needed = static_cast<int32_t>(rem_k);
        const int32_t strict_count = top_k - tie_needed;

        if (tid == 0) {
            s_strict_pos = 0;
            s_tie_pos = 0;
        }
        __syncthreads();

        // Pass 5: warp-aggregated scatter of all keys > threshold_key and exact tie_needed keys == threshold_key.
        const int32_t padded_len = ((eff_len + kTopkThreads - 1) / kTopkThreads) * kTopkThreads;
        const uint32_t lane_lt_mask = (1u << lane) - 1u;

        for (int32_t pos = tid; pos < padded_len; pos += kTopkThreads) {
            bool is_strict = false;
            bool is_tie = false;
            if (pos < eff_len) {
                const uint32_t key = float_to_ordered_u32(row[pos]);
                is_strict = (key > threshold_key);
                is_tie = (key == threshold_key);
            }

            const uint32_t strict_mask = __ballot_sync(0xffffffffu, is_strict);
            if (strict_mask != 0u) {
                const int32_t cnt = __popc(strict_mask);
                const int32_t rank = __popc(strict_mask & lane_lt_mask);
                int32_t base = 0;
                if (lane == 0) {
                    base = atomicAdd(&s_strict_pos, cnt);
                }
                base = __shfl_sync(0xffffffffu, base, 0);
                if (is_strict && (base + rank) < strict_count) {
                    out_row[base + rank] = pos;
                }
            }

            const uint32_t tie_mask = __ballot_sync(0xffffffffu, is_tie);
            if (tie_mask != 0u) {
                const int32_t cnt = __popc(tie_mask);
                const int32_t rank = __popc(tie_mask & lane_lt_mask);
                int32_t base = tie_needed;
                if (lane == 0) {
                    const int32_t cur = *reinterpret_cast<volatile int32_t*>(&s_tie_pos);
                    if (cur < tie_needed) {
                        base = atomicAdd(&s_tie_pos, cnt);
                    }
                }
                base = __shfl_sync(0xffffffffu, base, 0);
                if (is_tie && (base + rank) < tie_needed) {
                    out_row[strict_count + base + rank] = pos;
                }
            }
        }

        if (tid == 0) {
            out_row[top_k] = top_k;
        }
        __syncthreads();
    }
}

// =========================================================================
// 4. Wave 1: QSA ReLU + 4-Head Sum (Post-cuBLAS MQA Indexer GEMM)
//    raw_scores: FP16 [num_rows, 4, kv_len]
//    out_scores[r, kv_offset + k] = (kv_offset + k < vis_lens[r])
//        ? sum_{h=0..3} relu(raw_scores[r, h, k]) * scale : -INF
// =========================================================================
__global__ __launch_bounds__(256)
void qsa_relu_sum_4heads_half2_kernel(
    const __half2* __restrict__ raw_scores,
    const int32_t* __restrict__ vis_lens,
    float* __restrict__ out_scores,
    int32_t num_rows,
    int32_t kv_len_h2,
    int32_t kv_offset,
    int32_t total_kv_stride,
    float scale) {
    const int32_t r = static_cast<int32_t>(blockIdx.x);
    const int32_t k2 = static_cast<int32_t>(blockIdx.y) * 256 + threadIdx.x;
    if (r >= num_rows || k2 >= kv_len_h2) {
        return;
    }

    const int32_t g0 = kv_offset + (k2 << 1);
    const int32_t g1 = g0 + 1;
    const int32_t vis = (vis_lens != nullptr) ? vis_lens[r] : total_kv_stride;
    const int64_t row_base = static_cast<int64_t>(r) * 4 * kv_len_h2 + k2;

    const float2 h0 = __half22float2(raw_scores[row_base + static_cast<int64_t>(0) * kv_len_h2]);
    const float2 h1 = __half22float2(raw_scores[row_base + static_cast<int64_t>(1) * kv_len_h2]);
    const float2 h2 = __half22float2(raw_scores[row_base + static_cast<int64_t>(2) * kv_len_h2]);
    const float2 h3 = __half22float2(raw_scores[row_base + static_cast<int64_t>(3) * kv_len_h2]);

    const float s0 = (fmaxf(h0.x, 0.0f) + fmaxf(h1.x, 0.0f) +
                      fmaxf(h2.x, 0.0f) + fmaxf(h3.x, 0.0f)) * scale;
    const float s1 = (fmaxf(h0.y, 0.0f) + fmaxf(h1.y, 0.0f) +
                      fmaxf(h2.y, 0.0f) + fmaxf(h3.y, 0.0f)) * scale;

    float* out_row = out_scores + static_cast<int64_t>(r) * total_kv_stride;
    if (g0 < total_kv_stride) {
        out_row[g0] = (g0 < vis) ? s0 : -CUDART_INF_F;
    }
    if (g1 < total_kv_stride) {
        out_row[g1] = (g1 < vis) ? s1 : -CUDART_INF_F;
    }
}

__global__ __launch_bounds__(256)
void qsa_relu_sum_4heads_scalar_kernel(
    const __half* __restrict__ raw_scores,
    const int32_t* __restrict__ vis_lens,
    float* __restrict__ out_scores,
    int32_t num_rows,
    int32_t kv_len,
    int32_t kv_offset,
    int32_t total_kv_stride,
    float scale) {
    const int32_t r = static_cast<int32_t>(blockIdx.x);
    const int32_t k = static_cast<int32_t>(blockIdx.y) * 256 + threadIdx.x;
    if (r >= num_rows || k >= kv_len) {
        return;
    }
    const int32_t gpos = kv_offset + k;
    if (gpos >= total_kv_stride) {
        return;
    }
    const int32_t vis = (vis_lens != nullptr) ? vis_lens[r] : total_kv_stride;
    float* out_row = out_scores + static_cast<int64_t>(r) * total_kv_stride;
    if (gpos >= vis) {
        out_row[gpos] = -CUDART_INF_F;
        return;
    }
    const int64_t row_base = static_cast<int64_t>(r) * 4 * kv_len + k;
    const float s = (fmaxf(__half2float(raw_scores[row_base + static_cast<int64_t>(0) * kv_len]), 0.0f) +
                     fmaxf(__half2float(raw_scores[row_base + static_cast<int64_t>(1) * kv_len]), 0.0f) +
                     fmaxf(__half2float(raw_scores[row_base + static_cast<int64_t>(2) * kv_len]), 0.0f) +
                     fmaxf(__half2float(raw_scores[row_base + static_cast<int64_t>(3) * kv_len]), 0.0f)) *
                    scale;
    out_row[gpos] = s;
}

// =========================================================================
// 5. Wave 1: QSA Paged KV Dequant / Gather into Contiguous FP16 Tile
//    Supports FP16, FP8 (LUT or SW), NVFP4 144B (exact qsa_sm75_paged.cu decode),
//    optional V (K-only for indexer K gather), and optional sparse token_indices.
// =========================================================================
template <int KV_FORMAT, bool HAS_V>
__global__ __launch_bounds__(256)
void qsa_dequant_kv_range_vec8_kernel(
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    const int32_t* __restrict__ block_table_row,
    const int32_t* __restrict__ token_indices,
    const __half* __restrict__ lut,
    uint4* __restrict__ k_out,
    uint4* __restrict__ v_out,
    int32_t kv_start,
    int32_t kv_tile,
    int32_t num_blocks,
    int32_t page_size,
    int32_t table_width,
    int32_t kv_heads,
    int32_t kv_head_idx,
    int32_t head_dim) {
    __shared__ __half s_lut[KV_FORMAT != 0 ? 256 : 1];

    const int tid = threadIdx.x;
    if constexpr (KV_FORMAT != 0) {
        if (lut != nullptr) {
            s_lut[tid] = lut[tid];
        } else {
            s_lut[tid] = __float2half_rn(fp8_e4m3fn_to_float(static_cast<uint8_t>(tid)));
        }
        __syncthreads();
    }

    const int32_t vec8_per_row = head_dim >> 3;  // 32 for D=256, 16 for D=128
    const int32_t rows_per_block = 256 / vec8_per_row;  // 8 for D=256, 16 for D=128
    const int32_t local_row = tid / vec8_per_row;
    const int32_t v8 = tid - local_row * vec8_per_row;
    const int32_t row = static_cast<int32_t>(blockIdx.x) * rows_per_block + local_row;
    if (row >= kv_tile) {
        return;
    }

    const int32_t logical_pos = (token_indices != nullptr) ? token_indices[row] : (kv_start + row);
    int32_t phys_page = -1;
    int32_t page_off = 0;
    if (logical_pos >= 0) {
        const int32_t logical_page = logical_pos / page_size;
        page_off = logical_pos - logical_page * page_size;
        if (logical_page < table_width) {
            phys_page = block_table_row[logical_page];
        }
    }
    const bool valid = (phys_page >= 0 && phys_page < num_blocks);
    const int64_t out_idx = static_cast<int64_t>(row) * vec8_per_row + v8;

    if (!valid) {
        const uint4 zeros = make_uint4(0u, 0u, 0u, 0u);
        k_out[out_idx] = zeros;
        if constexpr (HAS_V) {
            v_out[out_idx] = zeros;
        }
        return;
    }

    const int64_t tok_head_slot =
        (static_cast<int64_t>(phys_page) * page_size + page_off) * kv_heads + kv_head_idx;

    if constexpr (KV_FORMAT == 0) {
        const int64_t src_idx = tok_head_slot * vec8_per_row + v8;
        k_out[out_idx] = static_cast<const uint4*>(k_cache)[src_idx];
        if constexpr (HAS_V) {
            v_out[out_idx] = static_cast<const uint4*>(v_cache)[src_idx];
        }
    } else if constexpr (KV_FORMAT == 1) {
        const int64_t row_base = tok_head_slot * head_dim + static_cast<int64_t>(v8) * 8;
        const uint2 kraw = *reinterpret_cast<const uint2*>(static_cast<const uint8_t*>(k_cache) + row_base);
        uint4 kdec;
        kdec.x = half2_to_u32(__halves2half2(s_lut[(kraw.x >> 0) & 0xffu], s_lut[(kraw.x >> 8) & 0xffu]));
        kdec.y = half2_to_u32(__halves2half2(s_lut[(kraw.x >> 16) & 0xffu], s_lut[(kraw.x >> 24) & 0xffu]));
        kdec.z = half2_to_u32(__halves2half2(s_lut[(kraw.y >> 0) & 0xffu], s_lut[(kraw.y >> 8) & 0xffu]));
        kdec.w = half2_to_u32(__halves2half2(s_lut[(kraw.y >> 16) & 0xffu], s_lut[(kraw.y >> 24) & 0xffu]));
        k_out[out_idx] = kdec;
        if constexpr (HAS_V) {
            const uint2 vraw = *reinterpret_cast<const uint2*>(static_cast<const uint8_t*>(v_cache) + row_base);
            uint4 vdec;
            vdec.x = half2_to_u32(__halves2half2(s_lut[(vraw.x >> 0) & 0xffu], s_lut[(vraw.x >> 8) & 0xffu]));
            vdec.y = half2_to_u32(__halves2half2(s_lut[(vraw.x >> 16) & 0xffu], s_lut[(vraw.x >> 24) & 0xffu]));
            vdec.z = half2_to_u32(__halves2half2(s_lut[(vraw.y >> 0) & 0xffu], s_lut[(vraw.y >> 8) & 0xffu]));
            vdec.w = half2_to_u32(__halves2half2(s_lut[(vraw.y >> 16) & 0xffu], s_lut[(vraw.y >> 24) & 0xffu]));
            v_out[out_idx] = vdec;
        }
    } else {
        const int64_t nibble_bytes = head_dim >> 1;
        const int64_t row_bytes = nibble_bytes + (head_dim >> 4);
        const int32_t scale_grp = v8 >> 1;  // 8 elems/thread, 16 elems/scale group
        const uint8_t* k_row = static_cast<const uint8_t*>(k_cache) + tok_head_slot * row_bytes;
        const uint32_t kword = *reinterpret_cast<const uint32_t*>(k_row + static_cast<int64_t>(v8) * 4);
        const __half2 kscale = __half2half2(s_lut[k_row[nibble_bytes + scale_grp]]);
        k_out[out_idx] = decode_nvfp4_word_to_u4(kword, kscale);
        if constexpr (HAS_V) {
            const uint8_t* v_row = static_cast<const uint8_t*>(v_cache) + tok_head_slot * row_bytes;
            const uint32_t vword = *reinterpret_cast<const uint32_t*>(v_row + static_cast<int64_t>(v8) * 4);
            const __half2 vscale = __half2half2(s_lut[v_row[nibble_bytes + scale_grp]]);
            v_out[out_idx] = decode_nvfp4_word_to_u4(vword, vscale);
        }
    }
}

template <int KV_FORMAT, bool HAS_V>
__global__ __launch_bounds__(256)
void qsa_dequant_kv_range_scalar_kernel(
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    const int32_t* __restrict__ block_table_row,
    const int32_t* __restrict__ token_indices,
    const __half* __restrict__ lut,
    __half* __restrict__ k_out,
    __half* __restrict__ v_out,
    int32_t kv_start,
    int32_t kv_tile,
    int32_t num_blocks,
    int32_t page_size,
    int32_t table_width,
    int32_t kv_heads,
    int32_t kv_head_idx,
    int32_t head_dim) {
    __shared__ __half s_lut[KV_FORMAT != 0 ? 256 : 1];
    const int tid = threadIdx.x;
    if constexpr (KV_FORMAT != 0) {
        if (lut != nullptr) {
            s_lut[tid] = lut[tid];
        } else {
            s_lut[tid] = __float2half_rn(fp8_e4m3fn_to_float(static_cast<uint8_t>(tid)));
        }
        __syncthreads();
    }

    const int32_t row = static_cast<int32_t>(blockIdx.x);
    if (row >= kv_tile) {
        return;
    }

    const int32_t logical_pos = (token_indices != nullptr) ? token_indices[row] : (kv_start + row);
    int32_t phys_page = -1;
    int32_t page_off = 0;
    if (logical_pos >= 0) {
        const int32_t logical_page = logical_pos / page_size;
        page_off = logical_pos - logical_page * page_size;
        if (logical_page < table_width) {
            phys_page = block_table_row[logical_page];
        }
    }
    const bool valid = (phys_page >= 0 && phys_page < num_blocks);
    __half* kd = k_out + static_cast<int64_t>(row) * head_dim;
    __half* vd = HAS_V ? (v_out + static_cast<int64_t>(row) * head_dim) : nullptr;
    const int64_t tok_head_slot =
        (static_cast<int64_t>(phys_page) * page_size + page_off) * kv_heads + kv_head_idx;

    for (int32_t d = tid; d < head_dim; d += 256) {
        if (!valid) {
            kd[d] = __float2half(0.0f);
            if constexpr (HAS_V) {
                vd[d] = __float2half(0.0f);
            }
            continue;
        }
        if constexpr (KV_FORMAT == 0) {
            const int64_t off = tok_head_slot * head_dim + d;
            kd[d] = static_cast<const __half*>(k_cache)[off];
            if constexpr (HAS_V) {
                vd[d] = static_cast<const __half*>(v_cache)[off];
            }
        } else if constexpr (KV_FORMAT == 1) {
            const int64_t off = tok_head_slot * head_dim + d;
            kd[d] = s_lut[static_cast<const uint8_t*>(k_cache)[off]];
            if constexpr (HAS_V) {
                vd[d] = s_lut[static_cast<const uint8_t*>(v_cache)[off]];
            }
        } else {
            const int64_t nibble_bytes = head_dim >> 1;
            const int64_t row_bytes = nibble_bytes + (head_dim >> 4);
            const uint8_t* kr = static_cast<const uint8_t*>(k_cache) + tok_head_slot * row_bytes;
            const uint8_t pb = kr[d >> 1];
            const uint32_t nib = ((d & 1) == 0) ? (pb & 0xfu) : ((pb >> 4) & 0xfu);
            const uint32_t mag = nib & 7u;
            const uint16_t hbits = static_cast<uint16_t>(
                (mag < 2u ? (mag * 0x3800u) : ((14u << 10) + (mag << 9))) | ((nib & 8u) << 12));
            kd[d] = __hmul(s_lut[kr[nibble_bytes + (d >> 4)]], __ushort_as_half(hbits));
            if constexpr (HAS_V) {
                const uint8_t* vr = static_cast<const uint8_t*>(v_cache) + tok_head_slot * row_bytes;
                const uint8_t vpb = vr[d >> 1];
                const uint32_t vnib = ((d & 1) == 0) ? (vpb & 0xfu) : ((vpb >> 4) & 0xfu);
                const uint32_t vmag = vnib & 7u;
                const uint16_t vhbits = static_cast<uint16_t>(
                    (vmag < 2u ? (vmag * 0x3800u) : ((14u << 10) + (vmag << 9))) | ((vnib & 8u) << 12));
                vd[d] = __hmul(s_lut[vr[nibble_bytes + (d >> 4)]], __ushort_as_half(vhbits));
            }
        }
    }
}

// =========================================================================
// 6. Wave 1: QSA Prefill Online Softmax + Causal Mask + O_acc Rescale
// =========================================================================
template <bool SCORES_FP32>
__global__ __launch_bounds__(256)
void qsa_prefill_softmax_mask_kernel(
    const void* __restrict__ scores_in,
    const int32_t* __restrict__ q_positions,
    const int32_t* __restrict__ kv_positions,
    float* __restrict__ row_max,
    float* __restrict__ row_sum,
    __half* __restrict__ p_out_f16,
    float* __restrict__ o_acc_f32,
    int32_t q_tile,
    int32_t num_heads,
    int32_t kv_tile,
    int32_t head_dim,
    int32_t q_start_pos,
    int32_t kv_start_pos,
    int32_t causal,
    int32_t is_first_tile,
    float score_scale) {
    __shared__ float s_warps[8];
    __shared__ float s_new_max;
    __shared__ float s_alpha;
    __shared__ float s_tile_valid;

    const int32_t row = static_cast<int32_t>(blockIdx.x);
    const int32_t total_rows = q_tile * num_heads;
    if (row >= total_rows) {
        return;
    }

    const int tid = threadIdx.x;
    const int32_t q_idx = row / num_heads;
    const int32_t q_pos = (q_positions != nullptr) ? q_positions[q_idx] : (q_start_pos + q_idx);
    const int64_t row_off = static_cast<int64_t>(row) * kv_tile;

    // Pass 1: find masked tile maximum (in log2 scale, matching qsa_sm75_paged.cu)
    float local_max = -1.0e20f;
    for (int32_t j = tid; j < kv_tile; j += 256) {
        const int32_t kv_pos = (kv_positions != nullptr) ? kv_positions[j] : (kv_start_pos + j);
        const bool valid = (kv_pos >= 0) && ((causal == 0) || (kv_pos <= q_pos));
        if (valid) {
            float raw;
            if constexpr (SCORES_FP32) {
                raw = static_cast<const float*>(scores_in)[row_off + j];
            } else {
                raw = __half2float(static_cast<const __half*>(scores_in)[row_off + j]);
            }
            local_max = fmaxf(local_max, raw * score_scale);
        }
    }
    const float tile_max = block_reduce_max_256(local_max, s_warps);
    if (tid == 0) {
        const float m_old = (is_first_tile != 0) ? -1.0e20f : row_max[row];
        const bool has_valid = (tile_max > -1.0e19f);
        s_tile_valid = has_valid ? 1.0f : 0.0f;
        if (!has_valid) {
            s_new_max = m_old;
            s_alpha = (is_first_tile != 0) ? 0.0f : 1.0f;
            if (is_first_tile != 0) {
                row_max[row] = -1.0e20f;
                row_sum[row] = 0.0f;
            }
        } else {
            const float m_new = fmaxf(m_old, tile_max);
            const float alpha = (is_first_tile != 0 || m_old <= -1.0e19f) ? 0.0f : exp2f(m_old - m_new);
            s_new_max = m_new;
            s_alpha = alpha;
            row_max[row] = m_new;
        }
    }
    __syncthreads();

    const float m_new = s_new_max;
    const float alpha = s_alpha;
    const bool tile_has_valid = (s_tile_valid > 0.5f);
    __half* p_row = p_out_f16 + row_off;

    // Pass 2: compute exp2 probabilities + sum
    float local_sum = 0.0f;
    if (tile_has_valid) {
        for (int32_t j = tid; j < kv_tile; j += 256) {
            const int32_t kv_pos = (kv_positions != nullptr) ? kv_positions[j] : (kv_start_pos + j);
            const bool valid = (kv_pos >= 0) && ((causal == 0) || (kv_pos <= q_pos));
            float p = 0.0f;
            if (valid) {
                float raw;
                if constexpr (SCORES_FP32) {
                    raw = static_cast<const float*>(scores_in)[row_off + j];
                } else {
                    raw = __half2float(static_cast<const __half*>(scores_in)[row_off + j]);
                }
                p = exp2f(raw * score_scale - m_new);
            }
            p_row[j] = __float2half(p);
            local_sum += p;
        }
    } else {
        const __half hzero = __float2half(0.0f);
        for (int32_t j = tid; j < kv_tile; j += 256) {
            p_row[j] = hzero;
        }
    }

    const float psum = block_reduce_sum_256(local_sum, s_warps);
    if (tid == 0 && tile_has_valid) {
        const float l_old = (is_first_tile != 0) ? 0.0f : row_sum[row];
        row_sum[row] = l_old * alpha + psum;
    }

    // Rescale (or zero on first tile) running FP32 O_acc so cuBLAS can accumulate with beta=1.0
    if (o_acc_f32 != nullptr && head_dim > 0) {
        float* o_row = o_acc_f32 + static_cast<int64_t>(row) * head_dim;
        if (alpha == 0.0f) {
            for (int32_t d = tid; d < head_dim; d += 256) {
                o_row[d] = 0.0f;
            }
        } else if (alpha != 1.0f) {
            for (int32_t d = tid; d < head_dim; d += 256) {
                o_row[d] *= alpha;
            }
        }
    }
}

template <bool RETURN_LSE>
__global__ __launch_bounds__(256)
void qsa_prefill_finalize_gate_kernel(
    const float* __restrict__ o_acc_f32,
    const float* __restrict__ row_max,
    const float* __restrict__ row_sum,
    const __half* __restrict__ output_gate,
    void* __restrict__ output,
    float* __restrict__ out_lse,
    int32_t num_rows,
    int32_t head_dim,
    float output_scale) {
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    if (row >= num_rows) {
        return;
    }
    const float l = row_sum[row];
    const float m = row_max[row];
    const bool has = (l > 0.0f);
    const float inv = output_scale / fmaxf(l, 1.0e-20f);
    const int64_t row_off = static_cast<int64_t>(row) * head_dim;

    for (int32_t d = threadIdx.x; d < head_dim; d += 256) {
        const float val = has ? (o_acc_f32[row_off + d] * inv) : 0.0f;
        if constexpr (RETURN_LSE) {
            static_cast<float*>(output)[row_off + d] = val;
        } else {
            if (output_gate != nullptr) {
                const float rounded = __half2float(__float2half(val));
                const float g = __half2float(output_gate[row_off + d]);
                const float sig = 1.0f / (1.0f + expf(-g));
                static_cast<__half*>(output)[row_off + d] = __float2half(rounded * sig);
            } else {
                static_cast<__half*>(output)[row_off + d] = __float2half(val);
            }
        }
    }
    if constexpr (RETURN_LSE) {
        if (threadIdx.x == 0 && out_lse != nullptr) {
            out_lse[row] = has ? (m + log2f(fmaxf(l, 1.0e-20f))) : -CUDART_INF_F;
        }
    }
}

// =========================================================================
// 7. Wave 2: QSA DCP2/4 Packed Index Localization & FP32->FP16 Output Gate
// =========================================================================
__global__ __launch_bounds__(256)
void qsa_dcp_localize_packed_i32_kernel(
    const int32_t* __restrict__ src_indices,
    int32_t* __restrict__ dst_indices,
    int32_t* __restrict__ dst_counts,
    int64_t stride_src_row,
    int64_t stride_dst_row,
    int32_t num_rows,
    int32_t sel_width,
    int32_t dcp_world_size,
    int32_t dcp_rank,
    int32_t interleave_size) {
    __shared__ int32_t s_warp_cnt[8];
    __shared__ int32_t s_warp_off[8];
    __shared__ int32_t s_kept_total;

    const int32_t row = static_cast<int32_t>(blockIdx.x);
    if (row >= num_rows) {
        return;
    }

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const uint32_t lane_lt_mask = (1u << lane) - 1u;

    const int32_t* src = src_indices + static_cast<int64_t>(row) * stride_src_row;
    int32_t* dst = dst_indices + static_cast<int64_t>(row) * stride_dst_row;
    const int32_t raw_valid = src[sel_width];
    const int32_t valid_count = (raw_valid < 0) ? 0 : (raw_valid < sel_width ? raw_valid : sel_width);
    const int32_t cycle = dcp_world_size * interleave_size;

    if (tid == 0) {
        s_kept_total = 0;
    }
    __syncthreads();

    for (int32_t base = 0; base < valid_count; base += 256) {
        const int32_t col = base + tid;
        int32_t local_idx = -1;
        bool owned = false;
        if (col < valid_count) {
            const int32_t g = src[col];
            if (g >= 0 && (((g / interleave_size) % dcp_world_size) == dcp_rank)) {
                owned = true;
                local_idx = (g / cycle) * interleave_size + (g % interleave_size);
            }
        }

        const uint32_t mask = __ballot_sync(0xffffffffu, owned);
        const int32_t w_cnt = __popc(mask);
        const int32_t w_rank = __popc(mask & lane_lt_mask);
        if (lane == 0) {
            s_warp_cnt[warp] = w_cnt;
        }
        __syncthreads();

        const int32_t tile_base = s_kept_total;
        if (warp == 0) {
            int32_t v = (lane < 8) ? s_warp_cnt[lane] : 0;
            int32_t inc = v;
#pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                const int32_t n = __shfl_up_sync(0xffffffffu, inc, off);
                if (lane >= off) {
                    inc += n;
                }
            }
            if (lane < 8) {
                s_warp_off[lane] = inc - v;
            }
            if (lane == 7) {
                s_kept_total = tile_base + inc;
            }
        }
        __syncthreads();

        if (owned) {
            dst[tile_base + s_warp_off[warp] + w_rank] = local_idx;
        }
        __syncthreads();
    }

    const int32_t kept = s_kept_total;
    for (int32_t col = kept + tid; col < sel_width; col += 256) {
        dst[col] = -1;
    }
    if (tid == 0) {
        dst[sel_width] = kept;
        if (dst_counts != nullptr) {
            dst_counts[row] = kept;
        }
    }
}

template <bool GATE_IS_FP32>
__global__ __launch_bounds__(256)
void qsa_dcp_gate_f32_to_f16_kernel(
    const float* __restrict__ merged_f32,
    const void* __restrict__ output_gate,
    __half* __restrict__ out_f16,
    int64_t total_elems) {
    const int64_t stride = static_cast<int64_t>(gridDim.x) * 256;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
         idx < total_elems;
         idx += stride) {
        const float rounded = __half2float(__float2half(merged_f32[idx]));
        float g;
        if constexpr (GATE_IS_FP32) {
            g = static_cast<const float*>(output_gate)[idx];
        } else {
            g = __half2float(static_cast<const __half*>(output_gate)[idx]);
        }
        const float sig = 1.0f / (1.0f + expf(-g));
        out_f16[idx] = __float2half(rounded * sig);
    }
}

// =========================================================================
// 8. R1A-02: QSA Compress4 Store (2-Step Race-Free Prefill / Decode / Spec)
//    Step 1: Completing groups ((pos + 1) % R == 0) -> FP32 mean over R raw K
//            vectors (from raw_k_in or prior-step raw_k_ring) -> GemmaRMSNorm
//            -> NeoX partial RoPE at first_pos -> lossless FP16 compressed_k_cache
//    Step 2: Commit only the last <= ring_cap tokens per request into raw_k_ring
//            (strictly race-free for arbitrary prefill lengths & spec verify).
// =========================================================================
__global__ __launch_bounds__(kCompressThreads)
void qsa_compress_store_step1_kernel(
    const __half* __restrict__ raw_k_in,
    const int64_t* __restrict__ positions,
    const int64_t* __restrict__ rope_positions,
    const int32_t* __restrict__ token_to_req,
    const __half* __restrict__ raw_k_ring,
    const __half* __restrict__ k_ln_weight,
    const int32_t* __restrict__ comp_block_table,
    __half* __restrict__ compressed_k_cache,
    int32_t num_tokens,
    int32_t idx_dim,
    int32_t compress_ratio,
    int32_t ring_cap,
    int32_t page_size,
    int32_t comp_table_width,
    int32_t rotary_dim,
    double neg_2_log2_theta_over_rot,
    float rms_eps,
    int32_t gemma_mode) {
    __shared__ float s_vec[kCompressMaxSmemDim];
    __shared__ float s_warps[kCompressWarps];
    __shared__ float s_rrms;

    const int32_t t = static_cast<int32_t>(blockIdx.x);
    if (t >= num_tokens) {
        return;
    }

    const int64_t pos = positions[t];
    const int32_t req = (token_to_req != nullptr) ? token_to_req[t] : t;
    if (pos < 0 || req < 0) {
        return;
    }

    const int64_t r64 = static_cast<int64_t>(compress_ratio);
    if (((pos + 1) % r64) != 0) {
        return;
    }

    const int64_t comp_pos = pos / r64;
    const int64_t first_pos = comp_pos * r64;
    const int64_t page_size64 = static_cast<int64_t>(page_size);
    const int64_t comp_page = comp_pos / page_size64;
    const int64_t comp_off = comp_pos - comp_page * page_size64;
    if (comp_page < 0 || comp_page >= static_cast<int64_t>(comp_table_width)) {
        return;
    }

    const int32_t phys_blk =
        comp_block_table[static_cast<int64_t>(req) * comp_table_width + comp_page];
    if (phys_blk < 0) {
        return;
    }

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float inv_r = 1.0f / static_cast<float>(compress_ratio);
    const int64_t ring_cap64 = static_cast<int64_t>(ring_cap);
    const int64_t req_ring_base = static_cast<int64_t>(req) * ring_cap64 * idx_dim;

    // 1. FP32 mean-pool over the compress_ratio raw K vectors of this group.
    float sq = 0.0f;
    for (int32_t d = tid; d < idx_dim; d += kCompressThreads) {
        float acc = 0.0f;
        for (int32_t j = 0; j < compress_ratio; ++j) {
            const int32_t back = (compress_ratio - 1) - j;
            const int64_t target_pos = first_pos + static_cast<int64_t>(j);
            const __half* src_row = nullptr;
            if (t >= back) {
                const int32_t t_src = t - back;
                const int32_t req_src = (token_to_req != nullptr) ? token_to_req[t_src] : t_src;
                if (req_src == req && positions[t_src] == target_pos) {
                    src_row = raw_k_in + static_cast<int64_t>(t_src) * idx_dim;
                }
            }
            if (src_row == nullptr) {
                const int64_t ring_slot = target_pos % ring_cap64;
                src_row = raw_k_ring + req_ring_base + ring_slot * idx_dim;
            }
            acc += __half2float(src_row[d]);
        }
        const float mean_val = acc * inv_r;
        s_vec[d] = mean_val;
        sq += mean_val * mean_val;
    }

    // 2. Optional GemmaRMSNorm / plain RMSNorm (exact match with common_ops.cu::qk_rmsnorm_fp16).
    if (k_ln_weight != nullptr) {
        const float wsum = warp_reduce_sum(sq);
        if (lane == 0) {
            s_warps[warp] = wsum;
        }
        __syncthreads();
        if (warp == 0) {
            const float v = (lane < kCompressWarps) ? s_warps[lane] : 0.0f;
            const float total_sq = warp_reduce_sum(v);
            if (lane == 0) {
                s_rrms = rsqrtf(total_sq / static_cast<float>(idx_dim) + rms_eps);
            }
        }
        __syncthreads();

        const float rrms = s_rrms;
        const float off = (gemma_mode != 0) ? 1.0f : 0.0f;
        for (int32_t d = tid; d < idx_dim; d += kCompressThreads) {
            const float w = off + __half2float(k_ln_weight[d]);
            s_vec[d] = s_vec[d] * rrms * w;
        }
        __syncthreads();
    } else {
        __syncthreads();
    }

    // 3. NeoX partial RoPE on [0, rotary_dim) at group's first_pos (or rope_positions[first]).
    int64_t rope_pos = first_pos;
    if (rope_positions != nullptr) {
        const int32_t back = compress_ratio - 1;
        if (t >= back) {
            const int32_t t0 = t - back;
            const int32_t req0 = (token_to_req != nullptr) ? token_to_req[t0] : t0;
            if (req0 == req && positions[t0] == first_pos) {
                rope_pos = rope_positions[t0];
            } else {
                rope_pos = rope_positions[t] - static_cast<int64_t>(back);
            }
        } else {
            rope_pos = rope_positions[t] - static_cast<int64_t>(back);
        }
    }

    __half* dst = compressed_k_cache +
                  (static_cast<int64_t>(phys_blk) * page_size64 + comp_off) * idx_dim;
    const int32_t half_r = rotary_dim >> 1;
    const double pos_d = static_cast<double>(rope_pos);

    for (int32_t i = tid; i < half_r; i += kCompressThreads) {
        const double inv_freq =
            exp2_f64_reg(static_cast<double>(i) * neg_2_log2_theta_over_rot);
        float sv, cv;
        sincos_f64_reg(pos_d * inv_freq, sv, cv);
        const float x0 = s_vec[i];
        const float x1 = s_vec[i + half_r];
        dst[i] = __float2half_rn(x0 * cv - x1 * sv);
        dst[i + half_r] = __float2half_rn(x1 * cv + x0 * sv);
    }

    // 4. Pass-through copy of non-rotary tail [rotary_dim, idx_dim) into lossless FP16 cache.
    for (int32_t d = tid; d < idx_dim; d += kCompressThreads) {
        if (d >= rotary_dim) {
            dst[d] = __float2half_rn(s_vec[d]);
        }
    }
}

__global__ __launch_bounds__(kCompressThreads)
void qsa_compress_store_step2_ring_vec8_kernel(
    const uint4* __restrict__ raw_k_in,
    const int64_t* __restrict__ positions,
    const int32_t* __restrict__ token_to_req,
    uint4* __restrict__ raw_k_ring,
    int32_t num_tokens,
    int32_t dim_vec8,
    int32_t ring_cap) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int32_t t = static_cast<int32_t>(blockIdx.x) * kCompressWarps + warp;
    if (t >= num_tokens) {
        return;
    }

    const int64_t pos = positions[t];
    const int32_t req = (token_to_req != nullptr) ? token_to_req[t] : t;
    if (pos < 0 || req < 0) {
        return;
    }

    // Only the latest <= ring_cap tokens per request write to raw_k_ring; guarantees
    // every ring slot [0..ring_cap-1] has at most one writer with zero data races.
    if (token_to_req != nullptr) {
        const int32_t next_t = t + ring_cap;
        if (next_t < num_tokens &&
            token_to_req[next_t] == req &&
            positions[next_t] == (pos + static_cast<int64_t>(ring_cap))) {
            return;
        }
    }

    const int64_t ring_cap64 = static_cast<int64_t>(ring_cap);
    const int64_t ring_slot = pos % ring_cap64;
    const uint4* src = raw_k_in + static_cast<int64_t>(t) * dim_vec8;
    uint4* dst = raw_k_ring + (static_cast<int64_t>(req) * ring_cap64 + ring_slot) * dim_vec8;

    for (int32_t v = lane; v < dim_vec8; v += 32) {
        dst[v] = src[v];
    }
}

__global__ __launch_bounds__(kCompressThreads)
void qsa_compress_store_step2_ring_scalar_kernel(
    const __half* __restrict__ raw_k_in,
    const int64_t* __restrict__ positions,
    const int32_t* __restrict__ token_to_req,
    __half* __restrict__ raw_k_ring,
    int32_t num_tokens,
    int32_t idx_dim,
    int32_t ring_cap) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int32_t t = static_cast<int32_t>(blockIdx.x) * kCompressWarps + warp;
    if (t >= num_tokens) {
        return;
    }

    const int64_t pos = positions[t];
    const int32_t req = (token_to_req != nullptr) ? token_to_req[t] : t;
    if (pos < 0 || req < 0) {
        return;
    }

    if (token_to_req != nullptr) {
        const int32_t next_t = t + ring_cap;
        if (next_t < num_tokens &&
            token_to_req[next_t] == req &&
            positions[next_t] == (pos + static_cast<int64_t>(ring_cap))) {
            return;
        }
    }

    const int64_t ring_cap64 = static_cast<int64_t>(ring_cap);
    const int64_t ring_slot = pos % ring_cap64;
    const __half* src = raw_k_in + static_cast<int64_t>(t) * idx_dim;
    __half* dst = raw_k_ring + (static_cast<int64_t>(req) * ring_cap64 + ring_slot) * idx_dim;

    for (int32_t d = lane; d < idx_dim; d += 32) {
        dst[d] = src[d];
    }
}

// =========================================================================
// 9. R1A-03: Single-Kernel GPU-Driven Paged MQA Indexer Decode (1 KV Head)
//    - 100% CUDA Graph safe from 1 token to max_model_len (zero ctx_bucket).
//    - Early-exits inactive CTAs (tile_start >= max_vis) BEFORE loading Q.
//    - Fast path (idx_heads=4, idx_dim=128): half-warp (16 lanes/key) LDG.E.128
//      sharing 1 compressed K load across all 4 Q heads AND up to 8 decode/spec
//      query tokens per request!
//    - Writes only positions < visible_blocks[t] (matched by qsa_persistent_topk).
// =========================================================================
template <int MAX_Q>
__global__ __launch_bounds__(kDecodeThreads, 8)
void qsa_mqa_paged_decode_h4_d128_vec8_kernel(
    const uint4* __restrict__ q_idx,
    const uint4* __restrict__ compressed_k_cache,
    const int32_t* __restrict__ comp_block_table,
    const int32_t* __restrict__ token_to_req,
    const int32_t* __restrict__ visible_blocks,
    float* __restrict__ scores_out,
    int32_t num_groups,
    int32_t group_q,
    int32_t page_size,
    int32_t comp_table_width,
    int32_t max_comp_blocks,
    float scale,
    int32_t num_pos_tiles) {
    __shared__ __align__(16) uint4 s_q[MAX_Q * 64];  // 1 KiB (MAX_Q=1) or 8 KiB (MAX_Q=8)
    __shared__ int32_t s_vis[MAX_Q > 1 ? MAX_Q : 1];

    const int32_t group = static_cast<int32_t>(blockIdx.x);
    if (group >= num_groups) {
        return;
    }

    const int32_t q_len = (MAX_Q == 1) ? 1 : group_q;
    const int32_t t_base = group * q_len;
    const int32_t first_tile_start = static_cast<int32_t>(blockIdx.y) * kDecodeTilePos;

    // GPU-driven visible_blocks check BEFORE loading Q or syncing.
    int32_t req = -1;
    int32_t max_vis = 0;
    if constexpr (MAX_Q == 1) {
        req = (token_to_req != nullptr) ? token_to_req[t_base] : group;
        const int32_t v = (visible_blocks != nullptr) ? visible_blocks[t_base] : max_comp_blocks;
        if (req >= 0 && v > 0) {
            max_vis = (v < max_comp_blocks) ? v : max_comp_blocks;
        }
    } else {
        for (int32_t q = 0; q < q_len; ++q) {
            const int32_t t = t_base + q;
            const int32_t rq = (token_to_req != nullptr) ? token_to_req[t] : group;
            int32_t v = (visible_blocks != nullptr) ? visible_blocks[t] : max_comp_blocks;
            if (rq >= 0 && v > 0) {
                if (v > max_comp_blocks) {
                    v = max_comp_blocks;
                }
                if (req < 0) {
                    req = rq;
                }
                if (rq == req && v > max_vis) {
                    max_vis = v;
                }
            }
        }
    }

    if (req < 0 || max_vis <= 0 || first_tile_start >= max_vis) {
        return;
    }

    const int tid = threadIdx.x;
    const int32_t q_u4_total = q_len * 64;
    const uint4* q_src = q_idx + static_cast<int64_t>(t_base) * 64;
    for (int32_t i = tid; i < q_u4_total; i += kDecodeThreads) {
        s_q[i] = q_src[i];
    }
    if constexpr (MAX_Q > 1) {
        if (tid < q_len) {
            const int32_t t = t_base + tid;
            const int32_t rq = (token_to_req != nullptr) ? token_to_req[t] : group;
            const int32_t v = (visible_blocks != nullptr) ? visible_blocks[t] : max_comp_blocks;
            if (rq == req && v > 0) {
                s_vis[tid] = (v < max_comp_blocks) ? v : max_comp_blocks;
            } else {
                s_vis[tid] = 0;
            }
        }
    }
    __syncthreads();

    const int hw = tid >> 4;   // 0..7 half-warp id (1 key per half-warp)
    const int l16 = tid & 15;  // 0..15 lane within half-warp (8 halfs/lane = 128 halfs)
    const uint32_t hw_mask = ((tid & 31) < 16) ? 0x0000ffffu : 0xffff0000u;
    const int32_t* bt_row = comp_block_table + static_cast<int64_t>(req) * comp_table_width;
    const int64_t page_size64 = static_cast<int64_t>(page_size);

    for (int32_t tile = static_cast<int32_t>(blockIdx.y);
         tile < num_pos_tiles;
         tile += static_cast<int32_t>(gridDim.y)) {
        const int32_t tile_start = tile * kDecodeTilePos;
        if (tile_start >= max_vis) {
            break;
        }
        const int32_t tile_end = (tile_start + kDecodeTilePos < max_vis)
                                     ? (tile_start + kDecodeTilePos)
                                     : max_vis;

        for (int32_t pos = tile_start + hw; pos < tile_end; pos += kDecodeHalfWarps) {
            const int32_t logical_page = pos / page_size;
            const int32_t page_off = pos - logical_page * page_size;
            int32_t phys_page = -1;
            if (logical_page < comp_table_width) {
                phys_page = bt_row[logical_page];
            }
            if (phys_page < 0) {
                if (l16 == 0) {
                    if constexpr (MAX_Q == 1) {
                        scores_out[static_cast<int64_t>(t_base) * max_comp_blocks + pos] = -CUDART_INF_F;
                    } else {
                        for (int32_t q = 0; q < q_len; ++q) {
                            if (pos < s_vis[q]) {
                                scores_out[static_cast<int64_t>(t_base + q) * max_comp_blocks + pos] = -CUDART_INF_F;
                            }
                        }
                    }
                }
                continue;
            }

            // Single coalesced 128-bit load of compressed K row (shared across 4 Q heads & q_len tokens).
            const uint4 kraw = compressed_k_cache[
                (static_cast<int64_t>(phys_page) * page_size64 + page_off) * 16 + l16];
            const float2 k0 = __half22float2(u32_to_half2(kraw.x));
            const float2 k1 = __half22float2(u32_to_half2(kraw.y));
            const float2 k2 = __half22float2(u32_to_half2(kraw.z));
            const float2 k3 = __half22float2(u32_to_half2(kraw.w));

            if constexpr (MAX_Q == 1) {
                float score_sum = 0.0f;
#pragma unroll
                for (int h = 0; h < 4; ++h) {
                    const uint4 qraw = s_q[h * 16 + l16];
                    const float2 q0 = __half22float2(u32_to_half2(qraw.x));
                    const float2 q1 = __half22float2(u32_to_half2(qraw.y));
                    const float2 q2 = __half22float2(u32_to_half2(qraw.z));
                    const float2 q3 = __half22float2(u32_to_half2(qraw.w));
                    float dot = q0.x * k0.x + q0.y * k0.y +
                                q1.x * k1.x + q1.y * k1.y +
                                q2.x * k2.x + q2.y * k2.y +
                                q3.x * k3.x + q3.y * k3.y;
                    dot = halfwarp_reduce_sum_masked(dot, hw_mask);
                    score_sum += fmaxf(dot, 0.0f);
                }
                if (l16 == 0) {
                    scores_out[static_cast<int64_t>(t_base) * max_comp_blocks + pos] = score_sum * scale;
                }
            } else {
                for (int32_t q = 0; q < q_len; ++q) {
                    if (pos >= s_vis[q]) {
                        continue;
                    }
                    float score_sum = 0.0f;
                    const uint4* sq_tok = s_q + q * 64;
#pragma unroll
                    for (int h = 0; h < 4; ++h) {
                        const uint4 qraw = sq_tok[h * 16 + l16];
                        const float2 q0 = __half22float2(u32_to_half2(qraw.x));
                        const float2 q1 = __half22float2(u32_to_half2(qraw.y));
                        const float2 q2 = __half22float2(u32_to_half2(qraw.z));
                        const float2 q3 = __half22float2(u32_to_half2(qraw.w));
                        float dot = q0.x * k0.x + q0.y * k0.y +
                                    q1.x * k1.x + q1.y * k1.y +
                                    q2.x * k2.x + q2.y * k2.y +
                                    q3.x * k3.x + q3.y * k3.y;
                        dot = halfwarp_reduce_sum_masked(dot, hw_mask);
                        score_sum += fmaxf(dot, 0.0f);
                    }
                    if (l16 == 0) {
                        scores_out[static_cast<int64_t>(t_base + q) * max_comp_blocks + pos] = score_sum * scale;
                    }
                }
            }
        }
    }
}

__global__ __launch_bounds__(kIdxThreads)
void qsa_mqa_paged_decode_general_kernel(
    const __half* __restrict__ q_idx,
    const __half* __restrict__ compressed_k_cache,
    const int32_t* __restrict__ comp_block_table,
    const int32_t* __restrict__ token_to_req,
    const int32_t* __restrict__ visible_blocks,
    float* __restrict__ scores_out,
    int32_t num_tokens,
    int32_t idx_heads,
    int32_t idx_dim,
    int32_t page_size,
    int32_t comp_table_width,
    int32_t max_comp_blocks,
    float scale,
    int32_t num_pos_tiles) {
    __shared__ __align__(16) __half s_q[kIdxMaxSmemQ];

    const int32_t t = static_cast<int32_t>(blockIdx.x);
    if (t >= num_tokens) {
        return;
    }

    const int32_t req = (token_to_req != nullptr) ? token_to_req[t] : t;
    const int32_t raw_vis = (visible_blocks != nullptr) ? visible_blocks[t] : max_comp_blocks;
    const int32_t valid_vis = (req < 0 || raw_vis <= 0)
                                  ? 0
                                  : (raw_vis < max_comp_blocks ? raw_vis : max_comp_blocks);
    const int32_t first_tile_start = static_cast<int32_t>(blockIdx.y) * kDecodeTilePos;
    if (valid_vis <= 0 || first_tile_start >= valid_vis) {
        return;
    }

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int32_t q_elems = idx_heads * idx_dim;
    const bool use_smem_q = (q_elems <= kIdxMaxSmemQ);
    const __half* q_row = q_idx + static_cast<int64_t>(t) * q_elems;

    if (use_smem_q) {
        for (int32_t i = tid; i < q_elems; i += kIdxThreads) {
            s_q[i] = q_row[i];
        }
        __syncthreads();
    }

    const __half* q_src = use_smem_q ? s_q : q_row;
    const bool can_half2 = ((idx_dim & 1) == 0) &&
                           ((reinterpret_cast<uintptr_t>(q_src) & 3u) == 0u) &&
                           ((reinterpret_cast<uintptr_t>(compressed_k_cache) & 3u) == 0u);
    const int32_t idx_dim2 = idx_dim >> 1;
    const int64_t head_stride = static_cast<int64_t>(idx_dim);
    // True 1-KV-head MQA stride: 1 vector of length idx_dim per compressed token.
    const int64_t token_cache_stride = head_stride;
    const int64_t block_cache_stride = static_cast<int64_t>(page_size) * token_cache_stride;
    const int32_t* bt_row = comp_block_table + static_cast<int64_t>(req) * comp_table_width;
    float* out_row = scores_out + static_cast<int64_t>(t) * max_comp_blocks;

    for (int32_t tile = static_cast<int32_t>(blockIdx.y);
         tile < num_pos_tiles;
         tile += static_cast<int32_t>(gridDim.y)) {
        const int32_t tile_start = tile * kDecodeTilePos;
        if (tile_start >= valid_vis) {
            break;
        }
        const int32_t tile_end = (tile_start + kDecodeTilePos < valid_vis)
                                     ? (tile_start + kDecodeTilePos)
                                     : valid_vis;

        for (int32_t pos = tile_start + warp; pos < tile_end; pos += kIdxWarps) {
            const int32_t logical_page = pos / page_size;
            const int32_t page_off = pos - logical_page * page_size;
            int32_t phys_page = -1;
            if (logical_page < comp_table_width) {
                phys_page = bt_row[logical_page];
            }
            if (phys_page < 0) {
                if (lane == 0) {
                    out_row[pos] = -CUDART_INF_F;
                }
                continue;
            }

            const __half* k_tok = compressed_k_cache +
                                  static_cast<int64_t>(phys_page) * block_cache_stride +
                                  static_cast<int64_t>(page_off) * token_cache_stride;

            float score_sum = 0.0f;
            if (can_half2) {
                const __half2* kh2 = reinterpret_cast<const __half2*>(k_tok);
                for (int32_t h = 0; h < idx_heads; ++h) {
                    const __half2* qh2 =
                        reinterpret_cast<const __half2*>(q_src + static_cast<int64_t>(h) * head_stride);
                    float dot = 0.0f;
                    for (int32_t d2 = lane; d2 < idx_dim2; d2 += 32) {
                        const float2 qf = __half22float2(qh2[d2]);
                        const float2 kf = __half22float2(kh2[d2]);
                        dot += qf.x * kf.x + qf.y * kf.y;
                    }
                    dot = warp_reduce_sum(dot);
                    score_sum += fmaxf(dot, 0.0f);
                }
            } else {
                for (int32_t h = 0; h < idx_heads; ++h) {
                    const __half* qh = q_src + static_cast<int64_t>(h) * head_stride;
                    float dot = 0.0f;
                    for (int32_t d = lane; d < idx_dim; d += 32) {
                        dot += __half2float(qh[d]) * __half2float(k_tok[d]);
                    }
                    dot = warp_reduce_sum(dot);
                    score_sum += fmaxf(dot, 0.0f);
                }
            }

            if (lane == 0) {
                out_row[pos] = score_sum * scale;
            }
        }
    }
}

// =========================================================================
// 10. R1A-02: Expand Compressed Block Top-K Indices + Open Tail + Valid Count
//     Exact match with vllm-sm75 qsa_indexer.py::_expand_qsa_indices_kernel.
//     out_indices layout: [num_tokens, output_width + 1]
//       where output_width = block_topk * compress_ratio + compress_ratio - 1
//       (2051 for block_topk=512, compress_ratio=4; column 2051 = valid count).
// =========================================================================
template <bool R_IS_4>
__global__ __launch_bounds__(256)
void qsa_expand_block_indices_kernel(
    const int32_t* __restrict__ block_indices,
    const int64_t* __restrict__ query_positions,
    const int32_t* __restrict__ visible_blocks,
    int32_t* __restrict__ out_indices,
    int32_t num_tokens,
    int32_t block_topk,
    int32_t block_indices_stride,
    int32_t compress_ratio,
    int32_t output_width) {
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    if (row >= num_tokens) {
        return;
    }

    const int tid = threadIdx.x;
    const int64_t pos = query_positions[row];
    const int64_t out_stride = static_cast<int64_t>(output_width) + 1;
    int32_t* out_row = out_indices + static_cast<int64_t>(row) * out_stride;

    if (pos < 0) {
        for (int32_t col = tid; col < output_width; col += 256) {
            out_row[col] = -1;
        }
        if (tid == 0) {
            out_row[output_width] = 0;
        }
        return;
    }

    const int32_t r = R_IS_4 ? 4 : compress_ratio;
    const int64_t r64 = R_IS_4 ? 4LL : static_cast<int64_t>(compress_ratio);
    const int64_t pos_plus_1 = pos + 1;
    const int64_t full_blocks_from_pos = R_IS_4 ? (pos_plus_1 >> 2) : (pos_plus_1 / r64);
    const int64_t tail_start = R_IS_4 ? (full_blocks_from_pos << 2) : (full_blocks_from_pos * r64);
    const int32_t tail_count = static_cast<int32_t>(pos_plus_1 - tail_start);

    int32_t vis_blk;
    if (visible_blocks != nullptr) {
        vis_blk = visible_blocks[row];
        if (vis_blk < 0) {
            vis_blk = 0;
        }
    } else {
        vis_blk = static_cast<int32_t>(full_blocks_from_pos);
    }

    const int32_t complete_blocks = (vis_blk < block_topk) ? vis_blk : block_topk;
    const int32_t expanded_count = R_IS_4 ? (complete_blocks << 2) : (complete_blocks * r);
    const int32_t total_valid = expanded_count + tail_count;
    const int32_t* blk_row = block_indices + static_cast<int64_t>(row) * block_indices_stride;

    for (int32_t col = tid; col < output_width; col += 256) {
        int32_t tok = -1;
        if (col < expanded_count) {
            const int32_t b_idx = R_IS_4 ? (col >> 2) : (col / r);
            const int32_t b_off = R_IS_4 ? (col & 3) : (col - b_idx * r);
            const int32_t blk = blk_row[b_idx];
            if (blk >= 0) {
                tok = R_IS_4 ? ((blk << 2) + b_off) : (blk * r + b_off);
            }
        } else if (col < total_valid) {
            tok = static_cast<int32_t>(tail_start) + (col - expanded_count);
        }
        out_row[col] = tok;
    }

    if (tid == 0) {
        out_row[output_width] = total_valid;
    }
}

// =========================================================================
// 11. R1-A.3: Fast Multi-CTA Exact Top-K (11-bit MSB Hist + 3-Pass Tie Radix)
//     5 Graph-safe launches, 0 B LMEM, zero __match_any_sync:
//       K0: init workspace + fast path (eff_len <= top_k) + small-len flag
//       K1: 32-CTA 11-bit MSB histogram (8 KiB SMEM, float4 coalesced loads)
//       K2: 1-CTA descending 2048-bucket prefix scan -> b_thr, strict_cnt, tie_needed
//       K3: 32-CTA warp-aggregated scatter of strict > b_thr & tie == b_thr
//       K4: 1-CTA 3-pass tie radix select (or exact 1-CTA 4-pass fallback)
//     Per-token meta[16] layout:
//       [0] = b_thr, [1] = strict_cnt, [2] = tie_needed,
//       [3] = strict_write_pos, [4] = tie_write_pos, [5] = fallback_flag,
//       [6] = eff_len, [7] = fast_mode (0=done, 1=multi-CTA, 2=1-CTA fallback)
// =========================================================================
__device__ __forceinline__ void topk_scan_256_desc(
    int tid,
    int warp,
    int lane,
    uint32_t rem_k,
    const uint32_t* s_hist,
    uint32_t* s_warp_sums,
    uint32_t* s_warp_prefix,
    uint32_t& s_chosen_bucket,
    uint32_t& s_next_rem_k) {
    const uint32_t bucket_id = static_cast<uint32_t>(255 - tid);
    const uint32_t cnt = s_hist[bucket_id];
    uint32_t inc = cnt;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t n = __shfl_up_sync(0xffffffffu, inc, off);
        if (lane >= off) {
            inc += n;
        }
    }
    if (lane == 31) {
        s_warp_sums[warp] = inc;
    }
    __syncthreads();

    if (warp == 0) {
        const uint32_t ws = (lane < kTopkWarps) ? s_warp_sums[lane] : 0u;
        uint32_t winc = ws;
#pragma unroll
        for (int off = 1; off < kTopkWarps; off <<= 1) {
            const uint32_t n = __shfl_up_sync(0xffffffffu, winc, off);
            if (lane >= off) {
                winc += n;
            }
        }
        if (lane < kTopkWarps) {
            s_warp_prefix[lane] = winc - ws;
        }
    }
    __syncthreads();

    const uint32_t ge_count = s_warp_prefix[warp] + inc;
    const uint32_t gt_count = ge_count - cnt;
    if (gt_count < rem_k && ge_count >= rem_k) {
        s_chosen_bucket = bucket_id;
        s_next_rem_k = rem_k - gt_count;
    }
    __syncthreads();
}

__global__ __launch_bounds__(kTopkThreads)
void qsa_topk_fast_init_kernel(
    const int32_t* __restrict__ seq_lens,
    int32_t* __restrict__ indices_out,
    void* __restrict__ workspace,
    int32_t num_tokens,
    int32_t max_seq_len,
    int32_t top_k) {
    const int32_t t = static_cast<int32_t>(blockIdx.x);
    if (t >= num_tokens) {
        return;
    }
    const int tid = threadIdx.x;
    uint8_t* ws = static_cast<uint8_t*>(workspace) + static_cast<int64_t>(t) * kTopkFastWsPerToken;
    uint32_t* g_hist = reinterpret_cast<uint32_t*>(ws + kTopkFastOffHist);
    uint32_t* meta = reinterpret_cast<uint32_t*>(ws + kTopkFastOffMeta);

    const int32_t raw_len = (seq_lens != nullptr) ? seq_lens[t] : max_seq_len;
    const int32_t eff_len = (raw_len < 0) ? 0 : (raw_len < max_seq_len ? raw_len : max_seq_len);

    if (eff_len <= top_k) {
        int32_t* out_row =
            indices_out + static_cast<int64_t>(t) * (static_cast<int64_t>(top_k) + 1);
        for (int32_t i = tid; i < top_k; i += kTopkThreads) {
            out_row[i] = (i < eff_len) ? i : -1;
        }
        if (tid == 0) {
            out_row[top_k] = eff_len;
            meta[6] = static_cast<uint32_t>(eff_len);
            meta[7] = 0u;
        }
        return;
    }

    if (eff_len <= 2048) {
        if (tid == 0) {
            meta[6] = static_cast<uint32_t>(eff_len);
            meta[7] = 2u;
        }
        return;
    }

    // Zero hist[2048] (512 uint4 stores = 2 per thread) and initialize meta[0..15].
    uint4* g_hist_u4 = reinterpret_cast<uint4*>(g_hist);
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    g_hist_u4[tid] = zero4;
    g_hist_u4[tid + kTopkThreads] = zero4;

    if (tid < 16) {
        uint32_t val = 0u;
        if (tid == 6) {
            val = static_cast<uint32_t>(eff_len);
        } else if (tid == 7) {
            val = 1u;
        }
        meta[tid] = val;
    }
}

__global__ __launch_bounds__(kTopkThreads)
void qsa_topk_fast_hist_kernel(
    const float* __restrict__ scores_in,
    void* __restrict__ workspace,
    int32_t num_tokens,
    int32_t max_seq_len) {
    __shared__ uint32_t s_hist[kTopkFastBuckets];

    const int32_t t = static_cast<int32_t>(blockIdx.x);
    const int32_t cta = static_cast<int32_t>(blockIdx.y);
    if (t >= num_tokens || cta >= kTopkFastCtas) {
        return;
    }

    uint8_t* ws = static_cast<uint8_t*>(workspace) + static_cast<int64_t>(t) * kTopkFastWsPerToken;
    const uint32_t* meta = reinterpret_cast<const uint32_t*>(ws + kTopkFastOffMeta);
    if (meta[7] != 1u) {
        return;
    }

    const int32_t eff_len = static_cast<int32_t>(meta[6]);
    const int32_t chunk = (eff_len - 1) / kTopkFastCtas + 1;
    const int64_t chunk_start64 = static_cast<int64_t>(cta) * chunk;
    if (chunk_start64 >= eff_len) {
        return;
    }
    const int32_t chunk_start = static_cast<int32_t>(chunk_start64);
    const int64_t chunk_end64 = chunk_start64 + chunk;
    const int32_t chunk_end = (chunk_end64 < eff_len) ? static_cast<int32_t>(chunk_end64) : eff_len;

    const int tid = threadIdx.x;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        s_hist[tid + i * kTopkThreads] = 0u;
    }
    __syncthreads();

    const float* row = scores_in + static_cast<int64_t>(t) * max_seq_len;
    const bool row_aligned16 = (reinterpret_cast<uintptr_t>(row) & 15u) == 0u;

    if (row_aligned16) {
        const int32_t vec_start = (chunk_start + 3) & ~3;
        const int32_t vec_end = chunk_end & ~3;
        if (vec_start <= vec_end) {
            if (chunk_start + tid < vec_start) {
                const uint32_t b = float_to_ordered_u32(row[chunk_start + tid]) >> 21;
                atomicAdd(&s_hist[b], 1u);
            }
            const float4* row4 = reinterpret_cast<const float4*>(row);
            const int32_t v0 = vec_start >> 2;
            const int32_t v1 = vec_end >> 2;
            for (int32_t v = v0 + tid; v < v1; v += kTopkThreads) {
                const float4 f = row4[v];
                atomicAdd(&s_hist[float_to_ordered_u32(f.x) >> 21], 1u);
                atomicAdd(&s_hist[float_to_ordered_u32(f.y) >> 21], 1u);
                atomicAdd(&s_hist[float_to_ordered_u32(f.z) >> 21], 1u);
                atomicAdd(&s_hist[float_to_ordered_u32(f.w) >> 21], 1u);
            }
            if (vec_end + tid < chunk_end) {
                const uint32_t b = float_to_ordered_u32(row[vec_end + tid]) >> 21;
                atomicAdd(&s_hist[b], 1u);
            }
        } else {
            if (chunk_start + tid < chunk_end) {
                const uint32_t b = float_to_ordered_u32(row[chunk_start + tid]) >> 21;
                atomicAdd(&s_hist[b], 1u);
            }
        }
    } else {
        for (int32_t pos = chunk_start + tid; pos < chunk_end; pos += kTopkThreads) {
            const uint32_t b = float_to_ordered_u32(row[pos]) >> 21;
            atomicAdd(&s_hist[b], 1u);
        }
    }
    __syncthreads();

    uint32_t* g_hist = reinterpret_cast<uint32_t*>(ws + kTopkFastOffHist);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int b = tid + i * kTopkThreads;
        const uint32_t c = s_hist[b];
        if (c != 0u) {
            atomicAdd(&g_hist[b], c);
        }
    }
}

__global__ __launch_bounds__(kTopkThreads)
void qsa_topk_fast_scan_kernel(
    void* __restrict__ workspace,
    int32_t num_tokens,
    int32_t top_k) {
    __shared__ uint32_t s_warp_sums[kTopkWarps];
    __shared__ uint32_t s_warp_prefix[kTopkWarps];

    const int32_t t = static_cast<int32_t>(blockIdx.x);
    if (t >= num_tokens) {
        return;
    }

    uint8_t* ws = static_cast<uint8_t*>(workspace) + static_cast<int64_t>(t) * kTopkFastWsPerToken;
    uint32_t* meta = reinterpret_cast<uint32_t*>(ws + kTopkFastOffMeta);
    if (meta[7] != 1u) {
        return;
    }

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    // Thread tid handles 8 descending buckets [lo_bucket + 7 .. lo_bucket + 0],
    // where tid=0 owns 2047..2040 and tid=255 owns 7..0.
    const int32_t lo_bucket = (255 - tid) * 8;
    const uint4* g_hist_u4 = reinterpret_cast<const uint4*>(ws + kTopkFastOffHist);
    const uint4 u_lo = g_hist_u4[(lo_bucket >> 2) + 0];
    const uint4 u_hi = g_hist_u4[(lo_bucket >> 2) + 1];

    const uint32_t c0 = u_hi.w;  // lo_bucket + 7
    const uint32_t c1 = u_hi.z;  // lo_bucket + 6
    const uint32_t c2 = u_hi.y;  // lo_bucket + 5
    const uint32_t c3 = u_hi.x;  // lo_bucket + 4
    const uint32_t c4 = u_lo.w;  // lo_bucket + 3
    const uint32_t c5 = u_lo.z;  // lo_bucket + 2
    const uint32_t c6 = u_lo.y;  // lo_bucket + 1
    const uint32_t c7 = u_lo.x;  // lo_bucket + 0

    const uint32_t thread_sum = c0 + c1 + c2 + c3 + c4 + c5 + c6 + c7;

    uint32_t inc = thread_sum;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t n = __shfl_up_sync(0xffffffffu, inc, off);
        if (lane >= off) {
            inc += n;
        }
    }
    if (lane == 31) {
        s_warp_sums[warp] = inc;
    }
    __syncthreads();

    if (warp == 0) {
        const uint32_t ws_val = (lane < kTopkWarps) ? s_warp_sums[lane] : 0u;
        uint32_t winc = ws_val;
#pragma unroll
        for (int off = 1; off < kTopkWarps; off <<= 1) {
            const uint32_t n = __shfl_up_sync(0xffffffffu, winc, off);
            if (lane >= off) {
                winc += n;
            }
        }
        if (lane < kTopkWarps) {
            s_warp_prefix[lane] = winc - ws_val;
        }
    }
    __syncthreads();

    const uint32_t thread_ge = s_warp_prefix[warp] + inc;
    const uint32_t thread_gt = thread_ge - thread_sum;
    const uint32_t k_u = static_cast<uint32_t>(top_k);

    if (thread_gt < k_u && thread_ge >= k_u) {
        uint32_t running = thread_gt;
        uint32_t b_thr = static_cast<uint32_t>(lo_bucket);
        uint32_t strict_cnt = running;
        uint32_t bucket_cnt = c7;

        if (running + c0 >= k_u) {
            b_thr = static_cast<uint32_t>(lo_bucket + 7);
            strict_cnt = running;
            bucket_cnt = c0;
        } else if ((running += c0) + c1 >= k_u) {
            b_thr = static_cast<uint32_t>(lo_bucket + 6);
            strict_cnt = running;
            bucket_cnt = c1;
        } else if ((running += c1) + c2 >= k_u) {
            b_thr = static_cast<uint32_t>(lo_bucket + 5);
            strict_cnt = running;
            bucket_cnt = c2;
        } else if ((running += c2) + c3 >= k_u) {
            b_thr = static_cast<uint32_t>(lo_bucket + 4);
            strict_cnt = running;
            bucket_cnt = c3;
        } else if ((running += c3) + c4 >= k_u) {
            b_thr = static_cast<uint32_t>(lo_bucket + 3);
            strict_cnt = running;
            bucket_cnt = c4;
        } else if ((running += c4) + c5 >= k_u) {
            b_thr = static_cast<uint32_t>(lo_bucket + 2);
            strict_cnt = running;
            bucket_cnt = c5;
        } else if ((running += c5) + c6 >= k_u) {
            b_thr = static_cast<uint32_t>(lo_bucket + 1);
            strict_cnt = running;
            bucket_cnt = c6;
        } else {
            running += c6;
            b_thr = static_cast<uint32_t>(lo_bucket + 0);
            strict_cnt = running;
            bucket_cnt = c7;
        }

        meta[0] = b_thr;
        meta[1] = strict_cnt;
        meta[2] = k_u - strict_cnt;
        meta[3] = 0u;
        meta[4] = 0u;
        meta[5] = (bucket_cnt > static_cast<uint32_t>(kTopkFastMaxTies)) ? 1u : 0u;
    }
}

__global__ __launch_bounds__(kTopkThreads)
void qsa_topk_fast_scatter_kernel(
    const float* __restrict__ scores_in,
    int32_t* __restrict__ indices_out,
    void* __restrict__ workspace,
    int32_t num_tokens,
    int32_t max_seq_len,
    int32_t top_k) {
    const int32_t t = static_cast<int32_t>(blockIdx.x);
    const int32_t cta = static_cast<int32_t>(blockIdx.y);
    if (t >= num_tokens || cta >= kTopkFastCtas) {
        return;
    }

    uint8_t* ws = static_cast<uint8_t*>(workspace) + static_cast<int64_t>(t) * kTopkFastWsPerToken;
    uint32_t* meta = reinterpret_cast<uint32_t*>(ws + kTopkFastOffMeta);
    if (meta[7] != 1u || meta[5] != 0u) {
        return;
    }

    const uint32_t b_thr = meta[0];
    const uint32_t strict_cnt = meta[1];
    const int32_t eff_len = static_cast<int32_t>(meta[6]);

    const int32_t chunk = (eff_len - 1) / kTopkFastCtas + 1;
    const int64_t chunk_start64 = static_cast<int64_t>(cta) * chunk;
    if (chunk_start64 >= eff_len) {
        return;
    }
    const int32_t chunk_start = static_cast<int32_t>(chunk_start64);
    const int64_t chunk_end64 = chunk_start64 + chunk;
    const int32_t chunk_end = (chunk_end64 < eff_len) ? static_cast<int32_t>(chunk_end64) : eff_len;
    const int32_t chunk_len = chunk_end - chunk_start;
    const int32_t padded_chunk_len =
        ((chunk_len + kTopkThreads - 1) / kTopkThreads) * kTopkThreads;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const uint32_t lane_lt_mask = (1u << lane) - 1u;

    const float* row = scores_in + static_cast<int64_t>(t) * max_seq_len;
    int32_t* out_row =
        indices_out + static_cast<int64_t>(t) * (static_cast<int64_t>(top_k) + 1);
    uint32_t* tie_keys = reinterpret_cast<uint32_t*>(ws + kTopkFastOffTieKeys);
    int32_t* tie_pos = reinterpret_cast<int32_t*>(ws + kTopkFastOffTiePos);

    for (int32_t off = tid; off < padded_chunk_len; off += kTopkThreads) {
        const int32_t pos = chunk_start + off;
        uint32_t key = 0u;
        bool is_strict = false;
        bool is_tie = false;
        if (pos < chunk_end) {
            key = float_to_ordered_u32(row[pos]);
            const uint32_t b = key >> 21;
            is_strict = (b > b_thr);
            is_tie = (b == b_thr);
        }

        const uint32_t strict_mask = __ballot_sync(0xffffffffu, is_strict);
        if (strict_mask != 0u) {
            const uint32_t cnt = static_cast<uint32_t>(__popc(strict_mask));
            const uint32_t rank = static_cast<uint32_t>(__popc(strict_mask & lane_lt_mask));
            uint32_t base = 0u;
            if (lane == 0) {
                base = atomicAdd(&meta[3], cnt);
            }
            base = __shfl_sync(0xffffffffu, base, 0);
            const uint32_t idx = base + rank;
            if (is_strict && idx < strict_cnt) {
                out_row[idx] = pos;
            }
        }

        const uint32_t tie_mask = __ballot_sync(0xffffffffu, is_tie);
        if (tie_mask != 0u) {
            const uint32_t cnt = static_cast<uint32_t>(__popc(tie_mask));
            const uint32_t rank = static_cast<uint32_t>(__popc(tie_mask & lane_lt_mask));
            uint32_t base = 0u;
            if (lane == 0) {
                base = atomicAdd(&meta[4], cnt);
            }
            base = __shfl_sync(0xffffffffu, base, 0);
            const uint32_t idx = base + rank;
            if (is_tie && idx < static_cast<uint32_t>(kTopkFastMaxTies)) {
                tie_keys[idx] = key;
                tie_pos[idx] = pos;
            }
        }
    }
}

__global__ __launch_bounds__(kTopkThreads)
void qsa_topk_fast_finish_kernel(
    const float* __restrict__ scores_in,
    int32_t* __restrict__ indices_out,
    const void* __restrict__ workspace,
    int32_t num_tokens,
    int32_t max_seq_len,
    int32_t top_k) {
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_warp_sums[kTopkWarps];
    __shared__ uint32_t s_warp_prefix[kTopkWarps];
    __shared__ uint32_t s_chosen_bucket;
    __shared__ uint32_t s_next_rem_k;
    __shared__ int32_t s_strict_pos;
    __shared__ int32_t s_tie_pos;

    const int32_t t = static_cast<int32_t>(blockIdx.x);
    if (t >= num_tokens) {
        return;
    }

    const uint8_t* ws =
        static_cast<const uint8_t*>(workspace) + static_cast<int64_t>(t) * kTopkFastWsPerToken;
    const uint32_t* meta = reinterpret_cast<const uint32_t*>(ws + kTopkFastOffMeta);
    const uint32_t fast_mode = meta[7];
    if (fast_mode == 0u) {
        return;
    }

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const uint32_t lane_lt_mask = (1u << lane) - 1u;
    const int32_t eff_len = static_cast<int32_t>(meta[6]);
    int32_t* out_row =
        indices_out + static_cast<int64_t>(t) * (static_cast<int64_t>(top_k) + 1);

    const bool use_fallback =
        (fast_mode != 1u) ||
        (meta[5] != 0u) ||
        (meta[4] > static_cast<uint32_t>(kTopkFastMaxTies)) ||
        (meta[4] < meta[2]);

    if (use_fallback) {
        // Exact 1-CTA 4-pass MSB radix select (zero __match_any_sync).
        const float* row = scores_in + static_cast<int64_t>(t) * max_seq_len;
        uint32_t prefix = 0u;
        uint32_t prefix_mask = 0u;
        uint32_t rem_k = static_cast<uint32_t>(top_k);

#pragma unroll 1
        for (int pass = 0; pass < 4; ++pass) {
            const uint32_t shift = static_cast<uint32_t>(24 - 8 * pass);
            s_hist[tid] = 0u;
            __syncthreads();

            for (int32_t pos = tid; pos < eff_len; pos += kTopkThreads) {
                const uint32_t key = float_to_ordered_u32(row[pos]);
                if ((key & prefix_mask) == prefix) {
                    atomicAdd(&s_hist[(key >> shift) & 0xffu], 1u);
                }
            }
            __syncthreads();

            topk_scan_256_desc(
                tid, warp, lane, rem_k,
                s_hist, s_warp_sums, s_warp_prefix,
                s_chosen_bucket, s_next_rem_k);

            prefix |= (s_chosen_bucket << shift);
            prefix_mask |= (0xffu << shift);
            rem_k = s_next_rem_k;
        }

        const uint32_t threshold_key = prefix;
        const int32_t tie_needed = static_cast<int32_t>(rem_k);
        const int32_t strict_count = top_k - tie_needed;

        if (tid == 0) {
            s_strict_pos = 0;
            s_tie_pos = 0;
        }
        __syncthreads();

        const int32_t padded_len = ((eff_len + kTopkThreads - 1) / kTopkThreads) * kTopkThreads;
        for (int32_t pos = tid; pos < padded_len; pos += kTopkThreads) {
            bool is_strict = false;
            bool is_tie = false;
            if (pos < eff_len) {
                const uint32_t key = float_to_ordered_u32(row[pos]);
                is_strict = (key > threshold_key);
                is_tie = (key == threshold_key);
            }

            const uint32_t strict_mask = __ballot_sync(0xffffffffu, is_strict);
            if (strict_mask != 0u) {
                const int32_t cnt = __popc(strict_mask);
                const int32_t rank = __popc(strict_mask & lane_lt_mask);
                int32_t base = 0;
                if (lane == 0) {
                    base = atomicAdd(&s_strict_pos, cnt);
                }
                base = __shfl_sync(0xffffffffu, base, 0);
                if (is_strict && (base + rank) < strict_count) {
                    out_row[base + rank] = pos;
                }
            }

            const uint32_t tie_mask = __ballot_sync(0xffffffffu, is_tie);
            if (tie_mask != 0u) {
                const int32_t cnt = __popc(tie_mask);
                const int32_t rank = __popc(tie_mask & lane_lt_mask);
                int32_t base = tie_needed;
                if (lane == 0) {
                    const int32_t cur = *reinterpret_cast<volatile int32_t*>(&s_tie_pos);
                    if (cur < tie_needed) {
                        base = atomicAdd(&s_tie_pos, cnt);
                    }
                }
                base = __shfl_sync(0xffffffffu, base, 0);
                if (is_tie && (base + rank) < tie_needed) {
                    out_row[strict_count + base + rank] = pos;
                }
            }
        }

        if (tid == 0) {
            out_row[top_k] = top_k;
        }
        return;
    }

    // Fast 3-pass tie resolution over compact tie_keys[0..tie_cnt-1] (bits 20..0).
    const uint32_t b_thr = meta[0];
    const int32_t strict_cnt = static_cast<int32_t>(meta[1]);
    const int32_t tie_needed = static_cast<int32_t>(meta[2]);
    const int32_t tie_cnt = static_cast<int32_t>(meta[4]);
    const uint32_t* tie_keys = reinterpret_cast<const uint32_t*>(ws + kTopkFastOffTieKeys);
    const int32_t* tie_pos = reinterpret_cast<const int32_t*>(ws + kTopkFastOffTiePos);

    if (tie_cnt == tie_needed) {
        for (int32_t i = tid; i < tie_cnt; i += kTopkThreads) {
            out_row[strict_cnt + i] = tie_pos[i];
        }
        if (tid == 0) {
            out_row[top_k] = top_k;
        }
        return;
    }

    uint32_t prefix = b_thr << 21;
    uint32_t prefix_mask = 0xffe00000u;
    uint32_t rem_k = static_cast<uint32_t>(tie_needed);

#pragma unroll 1
    for (int pass = 0; pass < 3; ++pass) {
        const uint32_t shift = static_cast<uint32_t>(16 - 8 * pass);
        s_hist[tid] = 0u;
        __syncthreads();

        for (int32_t i = tid; i < tie_cnt; i += kTopkThreads) {
            const uint32_t key = tie_keys[i];
            if ((key & prefix_mask) == prefix) {
                atomicAdd(&s_hist[(key >> shift) & 0xffu], 1u);
            }
        }
        __syncthreads();

        topk_scan_256_desc(
            tid, warp, lane, rem_k,
            s_hist, s_warp_sums, s_warp_prefix,
            s_chosen_bucket, s_next_rem_k);

        prefix |= (s_chosen_bucket << shift);
        prefix_mask |= (0xffu << shift);
        rem_k = s_next_rem_k;
    }

    const uint32_t threshold_key = prefix;
    const int32_t exact_tie_needed = static_cast<int32_t>(rem_k);
    const int32_t tie_strict_cnt = tie_needed - exact_tie_needed;

    if (tid == 0) {
        s_strict_pos = 0;
        s_tie_pos = 0;
    }
    __syncthreads();

    const int32_t padded_tie_cnt = ((tie_cnt + kTopkThreads - 1) / kTopkThreads) * kTopkThreads;
    for (int32_t i = tid; i < padded_tie_cnt; i += kTopkThreads) {
        bool is_strict = false;
        bool is_tie = false;
        int32_t pos = -1;
        if (i < tie_cnt) {
            const uint32_t key = tie_keys[i];
            pos = tie_pos[i];
            is_strict = (key > threshold_key);
            is_tie = (key == threshold_key);
        }

        const uint32_t strict_mask = __ballot_sync(0xffffffffu, is_strict);
        if (strict_mask != 0u) {
            const int32_t cnt = __popc(strict_mask);
            const int32_t rank = __popc(strict_mask & lane_lt_mask);
            int32_t base = 0;
            if (lane == 0) {
                base = atomicAdd(&s_strict_pos, cnt);
            }
            base = __shfl_sync(0xffffffffu, base, 0);
            if (is_strict && (base + rank) < tie_strict_cnt) {
                out_row[strict_cnt + base + rank] = pos;
            }
        }

        const uint32_t tie_mask = __ballot_sync(0xffffffffu, is_tie);
        if (tie_mask != 0u) {
            const int32_t cnt = __popc(tie_mask);
            const int32_t rank = __popc(tie_mask & lane_lt_mask);
            int32_t base = exact_tie_needed;
            if (lane == 0) {
                const int32_t cur = *reinterpret_cast<volatile int32_t*>(&s_tie_pos);
                if (cur < exact_tie_needed) {
                    base = atomicAdd(&s_tie_pos, cnt);
                }
            }
            base = __shfl_sync(0xffffffffu, base, 0);
            if (is_tie && (base + rank) < exact_tie_needed) {
                out_row[strict_cnt + tie_strict_cnt + base + rank] = pos;
            }
        }
    }

    if (tid == 0) {
        out_row[top_k] = top_k;
    }
}

// =========================================================================
// 11. #2019 Zero-SMEM Vectorized Fused QK-RMSNorm + Warp-Shuffle NeoX RoPE + KV Store
//     Fuses 4 launches (qk_rmsnorm Q/K + neox_partial_rope + kv_quant_store) into 1 launch.
//     Supports FP16, FP8 (E4M3fn), and NVFP4 (144 B / 72 B) with 0 B SMEM, 0 B LMEM, 0 B STACK.
// =========================================================================
__device__ __forceinline__ void warp_neox_rope_elem(
    float& x,
    int partner,
    bool is_first,
    bool is_second,
    double pos_d,
    double freq) {
    const float px = __shfl_sync(0xffffffffu, x, partner);
    if (is_first || is_second) {
        float s, c;
        sincos_f64_reg(pos_d * freq, s, c);
        x = is_first ? (x * c - px * s) : (x * c + px * s);
    }
}

// Fast path D=256 (Qwen4 & Qwen3.8): 1 warp per head, 8 FP16s/lane (uint4), ZERO SMEM.
// Requires rotary_dim % 16 == 0, 16B aligned FP16/NVFP4 or 8B aligned FP8 cache.
template <int KV_FMT>
__global__ __launch_bounds__(kKvWarpThreads)
void fused_qknorm_rope_kv_store_d256_kernel(
    uint4* __restrict__ q_inout,
    const uint4* __restrict__ k_in,
    const uint4* __restrict__ v_in,
    const uint4* __restrict__ q_norm_w,
    const uint4* __restrict__ k_norm_w,
    const int32_t* __restrict__ positions,
    const int64_t* __restrict__ slot_mapping,
    void* __restrict__ k_cache,
    void* __restrict__ v_cache,
    int32_t num_tokens,
    int32_t q_warps,
    int32_t k_warps,
    int32_t v_warps,
    int32_t kv_heads,
    int32_t half_r,
    int32_t page_size,
    float norm_offset,
    float rms_eps,
    double neg_2_log2_theta_over_rot,
    double inv_freq_step,
    float inv_k_scale,
    float inv_v_scale) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int warps_per_block = blockDim.x >> 5;
    const int32_t w_per_tok = q_warps + k_warps + v_warps;
    const int64_t g_warp = static_cast<int64_t>(blockIdx.x) * warps_per_block + warp;
    const int64_t total_warps = static_cast<int64_t>(num_tokens) * w_per_tok;
    if (g_warp >= total_warps) {
        return;
    }

    const int32_t t = static_cast<int32_t>(g_warp / w_per_tok);
    const int32_t w_in_tok = static_cast<int32_t>(g_warp - static_cast<int64_t>(t) * w_per_tok);

    // Branch 1: V-head quant store warp (no RMSNorm, no RoPE).
    if (w_in_tok >= q_warps + k_warps) {
        const int64_t slot = slot_mapping[t];
        if (slot < 0) {
            return;
        }
        const int32_t h = w_in_tok - (q_warps + k_warps);
        const int64_t block_idx = slot / page_size;
        const int64_t page_off = slot - block_idx * page_size;
        const int64_t src_row = static_cast<int64_t>(t) * kv_heads + h;
        const int64_t dst_row = (block_idx * page_size + page_off) * kv_heads + h;
        const uint4 raw = v_in[src_row * 32 + lane];
        if constexpr (KV_FMT == SM75_QSA_KV_FP16) {
            static_cast<uint4*>(v_cache)[dst_row * 32 + lane] = raw;
        } else if constexpr (KV_FMT == SM75_QSA_KV_FP8) {
            static_cast<uint2*>(v_cache)[dst_row * 32 + lane] = quant_fp16_u4_to_fp8_u2(raw, inv_v_scale);
        } else {
            const float2 f0 = __half22float2(u32_to_half2(raw.x));
            const float2 f1 = __half22float2(u32_to_half2(raw.y));
            const float2 f2 = __half22float2(u32_to_half2(raw.z));
            const float2 f3 = __half22float2(u32_to_half2(raw.w));
            uint8_t* dst = static_cast<uint8_t*>(v_cache) + dst_row * 144;
            quant_store_nvfp4_chunk256_regs(
                f0.x, f0.y, f1.x, f1.y, f2.x, f2.y, f3.x, f3.y,
                dst, dst + 128, inv_v_scale, lane);
        }
        return;
    }

    const bool is_q = (w_in_tok < q_warps);
    int64_t slot = -1;
    if (!is_q) {
        slot = slot_mapping[t];
        if (slot < 0) {
            return;
        }
    }

    const int32_t h = is_q ? w_in_tok : (w_in_tok - q_warps);
    const int64_t head_row = is_q ? (static_cast<int64_t>(t) * q_warps + h)
                                  : (static_cast<int64_t>(t) * kv_heads + h);
    const uint4 raw = is_q ? q_inout[head_row * 32 + lane] : k_in[head_row * 32 + lane];
    const float2 p0 = __half22float2(u32_to_half2(raw.x));
    const float2 p1 = __half22float2(u32_to_half2(raw.y));
    const float2 p2 = __half22float2(u32_to_half2(raw.z));
    const float2 p3 = __half22float2(u32_to_half2(raw.w));

    float x0 = p0.x, x1 = p0.y, x2 = p1.x, x3 = p1.y;
    float x4 = p2.x, x5 = p2.y, x6 = p3.x, x7 = p3.y;

    // Step 1: Optional per-head QK RMSNorm in registers (0 B SMEM).
    const uint4* nw = is_q ? q_norm_w : k_norm_w;
    if (nw != nullptr) {
        const float sq = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3 +
                         x4 * x4 + x5 * x5 + x6 * x6 + x7 * x7;
        const float rrms = rsqrtf(warp_reduce_sum(sq) * (1.0f / 256.0f) + rms_eps);
        const uint4 wraw = nw[lane];
        const float2 w0 = __half22float2(u32_to_half2(wraw.x));
        const float2 w1 = __half22float2(u32_to_half2(wraw.y));
        const float2 w2 = __half22float2(u32_to_half2(wraw.z));
        const float2 w3 = __half22float2(u32_to_half2(wraw.w));
        x0 = x0 * rrms * (norm_offset + w0.x);
        x1 = x1 * rrms * (norm_offset + w0.y);
        x2 = x2 * rrms * (norm_offset + w1.x);
        x3 = x3 * rrms * (norm_offset + w1.y);
        x4 = x4 * rrms * (norm_offset + w2.x);
        x5 = x5 * rrms * (norm_offset + w2.y);
        x6 = x6 * rrms * (norm_offset + w3.x);
        x7 = x7 * rrms * (norm_offset + w3.y);
    }

    // Step 2: Optional Zero-SMEM Warp-Shuffle NeoX Partial RoPE (half_r % 8 == 0).
    if (half_r > 0) {
        const int half_lanes = half_r >> 3;
        const bool is_first = (lane < half_lanes);
        const bool is_second = (lane >= half_lanes) && (lane < (half_lanes << 1));
        const int partner = is_first ? (lane + half_lanes) : (is_second ? (lane - half_lanes) : lane);
        const double pos_d = static_cast<double>(positions[t]);
        const int rot_base = (is_second ? (lane - half_lanes) : lane) << 3;
        double freq = (is_first || is_second)
                          ? exp2_f64_reg(static_cast<double>(rot_base) * neg_2_log2_theta_over_rot)
                          : 0.0;
        warp_neox_rope_elem(x0, partner, is_first, is_second, pos_d, freq); freq *= inv_freq_step;
        warp_neox_rope_elem(x1, partner, is_first, is_second, pos_d, freq); freq *= inv_freq_step;
        warp_neox_rope_elem(x2, partner, is_first, is_second, pos_d, freq); freq *= inv_freq_step;
        warp_neox_rope_elem(x3, partner, is_first, is_second, pos_d, freq); freq *= inv_freq_step;
        warp_neox_rope_elem(x4, partner, is_first, is_second, pos_d, freq); freq *= inv_freq_step;
        warp_neox_rope_elem(x5, partner, is_first, is_second, pos_d, freq); freq *= inv_freq_step;
        warp_neox_rope_elem(x6, partner, is_first, is_second, pos_d, freq); freq *= inv_freq_step;
        warp_neox_rope_elem(x7, partner, is_first, is_second, pos_d, freq);
    }

    // Step 3: Vectorized store (Q in-place FP16 uint4, or K directly quantized into k_cache).
    if (is_q) {
        uint4 out;
        out.x = half2_to_u32(__float22half2_rn(make_float2(x0, x1)));
        out.y = half2_to_u32(__float22half2_rn(make_float2(x2, x3)));
        out.z = half2_to_u32(__float22half2_rn(make_float2(x4, x5)));
        out.w = half2_to_u32(__float22half2_rn(make_float2(x6, x7)));
        q_inout[head_row * 32 + lane] = out;
    } else {
        const int64_t block_idx = slot / page_size;
        const int64_t page_off = slot - block_idx * page_size;
        const int64_t dst_row = (block_idx * page_size + page_off) * kv_heads + h;
        if constexpr (KV_FMT == SM75_QSA_KV_FP16) {
            uint4 out;
            out.x = half2_to_u32(__float22half2_rn(make_float2(x0, x1)));
            out.y = half2_to_u32(__float22half2_rn(make_float2(x2, x3)));
            out.z = half2_to_u32(__float22half2_rn(make_float2(x4, x5)));
            out.w = half2_to_u32(__float22half2_rn(make_float2(x6, x7)));
            static_cast<uint4*>(k_cache)[dst_row * 32 + lane] = out;
        } else if constexpr (KV_FMT == SM75_QSA_KV_FP8) {
            uint2 out;
            out.x = pack_fp8_4(x0 * inv_k_scale, x1 * inv_k_scale, x2 * inv_k_scale, x3 * inv_k_scale);
            out.y = pack_fp8_4(x4 * inv_k_scale, x5 * inv_k_scale, x6 * inv_k_scale, x7 * inv_k_scale);
            static_cast<uint2*>(k_cache)[dst_row * 32 + lane] = out;
        } else {
            uint8_t* dst = static_cast<uint8_t*>(k_cache) + dst_row * 144;
            quant_store_nvfp4_chunk256_regs(
                x0, x1, x2, x3, x4, x5, x6, x7,
                dst, dst + 128, inv_k_scale, lane);
        }
    }
}

// Fast path D=128: 1 warp per head, 4 FP16s/lane (uint2), ZERO SMEM.
// Requires rotary_dim % 8 == 0, 8B aligned pointers.
template <int KV_FMT>
__global__ __launch_bounds__(kKvWarpThreads)
void fused_qknorm_rope_kv_store_d128_kernel(
    uint2* __restrict__ q_inout,
    const uint2* __restrict__ k_in,
    const uint2* __restrict__ v_in,
    const uint2* __restrict__ q_norm_w,
    const uint2* __restrict__ k_norm_w,
    const int32_t* __restrict__ positions,
    const int64_t* __restrict__ slot_mapping,
    void* __restrict__ k_cache,
    void* __restrict__ v_cache,
    int32_t num_tokens,
    int32_t q_warps,
    int32_t k_warps,
    int32_t v_warps,
    int32_t kv_heads,
    int32_t half_r,
    int32_t page_size,
    float norm_offset,
    float rms_eps,
    double neg_2_log2_theta_over_rot,
    double inv_freq_step,
    float inv_k_scale,
    float inv_v_scale) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int warps_per_block = blockDim.x >> 5;
    const int32_t w_per_tok = q_warps + k_warps + v_warps;
    const int64_t g_warp = static_cast<int64_t>(blockIdx.x) * warps_per_block + warp;
    const int64_t total_warps = static_cast<int64_t>(num_tokens) * w_per_tok;
    if (g_warp >= total_warps) {
        return;
    }

    const int32_t t = static_cast<int32_t>(g_warp / w_per_tok);
    const int32_t w_in_tok = static_cast<int32_t>(g_warp - static_cast<int64_t>(t) * w_per_tok);

    if (w_in_tok >= q_warps + k_warps) {
        const int64_t slot = slot_mapping[t];
        if (slot < 0) {
            return;
        }
        const int32_t h = w_in_tok - (q_warps + k_warps);
        const int64_t block_idx = slot / page_size;
        const int64_t page_off = slot - block_idx * page_size;
        const int64_t src_row = static_cast<int64_t>(t) * kv_heads + h;
        const int64_t dst_row = (block_idx * page_size + page_off) * kv_heads + h;
        const uint2 raw = v_in[src_row * 32 + lane];
        if constexpr (KV_FMT == SM75_QSA_KV_FP16) {
            static_cast<uint2*>(v_cache)[dst_row * 32 + lane] = raw;
        } else if constexpr (KV_FMT == SM75_QSA_KV_FP8) {
            const float2 f0 = __half22float2(u32_to_half2(raw.x));
            const float2 f1 = __half22float2(u32_to_half2(raw.y));
            const uint32_t w_lo = pack_fp8_4(
                f0.x * inv_v_scale, f0.y * inv_v_scale, f1.x * inv_v_scale, f1.y * inv_v_scale);
            const uint32_t w_hi = __shfl_down_sync(0xffffffffu, w_lo, 1);
            if ((lane & 1) == 0) {
                static_cast<uint2*>(v_cache)[dst_row * 16 + (lane >> 1)] = make_uint2(w_lo, w_hi);
            }
        } else {
            const float2 f0 = __half22float2(u32_to_half2(raw.x));
            const float2 f1 = __half22float2(u32_to_half2(raw.y));
            uint8_t* dst = static_cast<uint8_t*>(v_cache) + dst_row * 72;
            quant_store_nvfp4_chunk128_regs(
                f0.x, f0.y, f1.x, f1.y, dst, dst + 64, inv_v_scale, lane);
        }
        return;
    }

    const bool is_q = (w_in_tok < q_warps);
    int64_t slot = -1;
    if (!is_q) {
        slot = slot_mapping[t];
        if (slot < 0) {
            return;
        }
    }

    const int32_t h = is_q ? w_in_tok : (w_in_tok - q_warps);
    const int64_t head_row = is_q ? (static_cast<int64_t>(t) * q_warps + h)
                                  : (static_cast<int64_t>(t) * kv_heads + h);
    const uint2 raw = is_q ? q_inout[head_row * 32 + lane] : k_in[head_row * 32 + lane];
    const float2 p0 = __half22float2(u32_to_half2(raw.x));
    const float2 p1 = __half22float2(u32_to_half2(raw.y));
    float x0 = p0.x, x1 = p0.y, x2 = p1.x, x3 = p1.y;

    const uint2* nw = is_q ? q_norm_w : k_norm_w;
    if (nw != nullptr) {
        const float sq = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
        const float rrms = rsqrtf(warp_reduce_sum(sq) * (1.0f / 128.0f) + rms_eps);
        const uint2 wraw = nw[lane];
        const float2 w0 = __half22float2(u32_to_half2(wraw.x));
        const float2 w1 = __half22float2(u32_to_half2(wraw.y));
        x0 = x0 * rrms * (norm_offset + w0.x);
        x1 = x1 * rrms * (norm_offset + w0.y);
        x2 = x2 * rrms * (norm_offset + w1.x);
        x3 = x3 * rrms * (norm_offset + w1.y);
    }

    if (half_r > 0) {
        const int half_lanes = half_r >> 2;
        const bool is_first = (lane < half_lanes);
        const bool is_second = (lane >= half_lanes) && (lane < (half_lanes << 1));
        const int partner = is_first ? (lane + half_lanes) : (is_second ? (lane - half_lanes) : lane);
        const double pos_d = static_cast<double>(positions[t]);
        const int rot_base = (is_second ? (lane - half_lanes) : lane) << 2;
        double freq = (is_first || is_second)
                          ? exp2_f64_reg(static_cast<double>(rot_base) * neg_2_log2_theta_over_rot)
                          : 0.0;
        warp_neox_rope_elem(x0, partner, is_first, is_second, pos_d, freq); freq *= inv_freq_step;
        warp_neox_rope_elem(x1, partner, is_first, is_second, pos_d, freq); freq *= inv_freq_step;
        warp_neox_rope_elem(x2, partner, is_first, is_second, pos_d, freq); freq *= inv_freq_step;
        warp_neox_rope_elem(x3, partner, is_first, is_second, pos_d, freq);
    }

    if (is_q) {
        uint2 out;
        out.x = half2_to_u32(__float22half2_rn(make_float2(x0, x1)));
        out.y = half2_to_u32(__float22half2_rn(make_float2(x2, x3)));
        q_inout[head_row * 32 + lane] = out;
    } else {
        const int64_t block_idx = slot / page_size;
        const int64_t page_off = slot - block_idx * page_size;
        const int64_t dst_row = (block_idx * page_size + page_off) * kv_heads + h;
        if constexpr (KV_FMT == SM75_QSA_KV_FP16) {
            uint2 out;
            out.x = half2_to_u32(__float22half2_rn(make_float2(x0, x1)));
            out.y = half2_to_u32(__float22half2_rn(make_float2(x2, x3)));
            static_cast<uint2*>(k_cache)[dst_row * 32 + lane] = out;
        } else if constexpr (KV_FMT == SM75_QSA_KV_FP8) {
            const uint32_t w_lo = pack_fp8_4(
                x0 * inv_k_scale, x1 * inv_k_scale, x2 * inv_k_scale, x3 * inv_k_scale);
            const uint32_t w_hi = __shfl_down_sync(0xffffffffu, w_lo, 1);
            if ((lane & 1) == 0) {
                static_cast<uint2*>(k_cache)[dst_row * 16 + (lane >> 1)] = make_uint2(w_lo, w_hi);
            }
        } else {
            uint8_t* dst = static_cast<uint8_t*>(k_cache) + dst_row * 72;
            quant_store_nvfp4_chunk128_regs(x0, x1, x2, x3, dst, dst + 64, inv_k_scale, lane);
        }
    }
}

__device__ __forceinline__ float eval_normed_rope_scalar(
    const __half* __restrict__ src,
    const __half* __restrict__ norm_w,
    float rrms,
    float norm_offset,
    int32_t d,
    int32_t half_r,
    int32_t rotary_dim,
    double pos_d,
    double neg_2_log2_theta_over_rot) {
    if (d < rotary_dim) {
        const bool is_first = (d < half_r);
        const int32_t i = is_first ? d : (d - half_r);
        float x0 = __half2float(src[i]);
        float x1 = __half2float(src[i + half_r]);
        if (norm_w != nullptr) {
            x0 = x0 * rrms * (norm_offset + __half2float(norm_w[i]));
            x1 = x1 * rrms * (norm_offset + __half2float(norm_w[i + half_r]));
        }
        const double inv_freq = exp2_f64_reg(static_cast<double>(i) * neg_2_log2_theta_over_rot);
        float s, c;
        sincos_f64_reg(pos_d * inv_freq, s, c);
        return is_first ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
    }
    float x = __half2float(src[d]);
    if (norm_w != nullptr) {
        x = x * rrms * (norm_offset + __half2float(norm_w[d]));
    }
    return x;
}

// General Zero-SMEM fallback for arbitrary head_dim / rotary_dim / unaligned pointers.
template <int KV_FMT>
__global__ __launch_bounds__(kKvWarpThreads)
void fused_qknorm_rope_kv_store_general_kernel(
    __half* __restrict__ q_inout,
    const __half* __restrict__ k_in,
    const __half* __restrict__ v_in,
    const __half* __restrict__ q_norm_w,
    const __half* __restrict__ k_norm_w,
    const int32_t* __restrict__ positions,
    const int64_t* __restrict__ slot_mapping,
    void* __restrict__ k_cache,
    void* __restrict__ v_cache,
    int32_t num_tokens,
    int32_t q_warps,
    int32_t k_warps,
    int32_t v_warps,
    int32_t kv_heads,
    int32_t head_dim,
    int32_t half_r,
    int32_t page_size,
    float norm_offset,
    float rms_eps,
    double neg_2_log2_theta_over_rot,
    float inv_k_scale,
    float inv_v_scale) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int warps_per_block = blockDim.x >> 5;
    const int32_t w_per_tok = q_warps + k_warps + v_warps;
    const int64_t g_warp = static_cast<int64_t>(blockIdx.x) * warps_per_block + warp;
    const int64_t total_warps = static_cast<int64_t>(num_tokens) * w_per_tok;
    if (g_warp >= total_warps) {
        return;
    }

    const int32_t t = static_cast<int32_t>(g_warp / w_per_tok);
    const int32_t w_in_tok = static_cast<int32_t>(g_warp - static_cast<int64_t>(t) * w_per_tok);
    const int32_t rotary_dim = half_r << 1;

    if (w_in_tok >= q_warps + k_warps) {
        const int64_t slot = slot_mapping[t];
        if (slot < 0) {
            return;
        }
        const int32_t h = w_in_tok - (q_warps + k_warps);
        const int64_t block_idx = slot / page_size;
        const int64_t page_off = slot - block_idx * page_size;
        const __half* src = v_in + (static_cast<int64_t>(t) * kv_heads + h) * head_dim;
        const int64_t dst_row = (block_idx * page_size + page_off) * kv_heads + h;
        if constexpr (KV_FMT == SM75_QSA_KV_FP16) {
            __half* dst = static_cast<__half*>(v_cache) + dst_row * head_dim;
            for (int32_t d = lane; d < head_dim; d += 32) {
                dst[d] = src[d];
            }
        } else if constexpr (KV_FMT == SM75_QSA_KV_FP8) {
            uint8_t* dst = static_cast<uint8_t*>(v_cache) + dst_row * head_dim;
            for (int32_t d = lane; d < head_dim; d += 32) {
                dst[d] = float_to_fp8_e4m3fn(__half2float(src[d]) * inv_v_scale);
            }
        } else {
            const int64_t row_bytes = static_cast<int64_t>(head_dim >> 1) + static_cast<int64_t>(head_dim >> 4);
            uint8_t* dst = static_cast<uint8_t*>(v_cache) + dst_row * row_bytes;
            const int32_t nibble_bytes = head_dim >> 1;
            const int32_t padded_dim = ((head_dim + 31) / 32) * 32;
            const int lane_in_grp = lane & 15;
            for (int32_t d = lane; d < padded_dim; d += 32) {
                const bool active = (d < head_dim);
                const float val = active ? (__half2float(src[d]) * inv_v_scale) : 0.0f;
                const float amax = halfwarp_reduce_max(fabsf(val));
                uint8_t scale_byte = 0u;
                float inv_s = 0.0f;
                if (amax > 0.0f) {
                    scale_byte = float_to_fp8_e4m3fn(amax * (1.0f / 6.0f));
                    if ((scale_byte & 0x7fu) == 0u) {
                        scale_byte = 0x01u;
                    }
                    const float s_quant = fp8_e4m3fn_to_float(scale_byte);
                    inv_s = (s_quant > 0.0f) ? (1.0f / s_quant) : 0.0f;
                }
                const uint8_t nib = active ? float_to_e2m1_nibble(val * inv_s) : 0u;
                const uint8_t hi_nib = static_cast<uint8_t>(
                    __shfl_down_sync(0xffffffffu, static_cast<uint32_t>(nib), 1));
                if (active && ((lane_in_grp & 1) == 0)) {
                    dst[d >> 1] = static_cast<uint8_t>((nib & 0x0fu) | ((hi_nib & 0x0fu) << 4));
                }
                if (active && lane_in_grp == 0) {
                    dst[nibble_bytes + (d >> 4)] = scale_byte;
                }
            }
        }
        return;
    }

    const bool is_q = (w_in_tok < q_warps);
    int64_t slot = -1;
    if (!is_q) {
        slot = slot_mapping[t];
        if (slot < 0) {
            return;
        }
    }

    const int32_t h = is_q ? w_in_tok : (w_in_tok - q_warps);
    const __half* src = is_q ? (q_inout + (static_cast<int64_t>(t) * q_warps + h) * head_dim)
                             : (k_in + (static_cast<int64_t>(t) * kv_heads + h) * head_dim);
    const __half* nw = is_q ? q_norm_w : k_norm_w;

    float rrms = 1.0f;
    if (nw != nullptr) {
        float sq = 0.0f;
        for (int32_t d = lane; d < head_dim; d += 32) {
            const float v = __half2float(src[d]);
            sq += v * v;
        }
        rrms = rsqrtf(warp_reduce_sum(sq) / static_cast<float>(head_dim) + rms_eps);
    }

    const double pos_d = (half_r > 0) ? static_cast<double>(positions[t]) : 0.0;

    if (is_q) {
        __half* q_ptr = q_inout + (static_cast<int64_t>(t) * q_warps + h) * head_dim;
        for (int32_t i = lane; i < half_r; i += 32) {
            float x0 = __half2float(q_ptr[i]);
            float x1 = __half2float(q_ptr[i + half_r]);
            if (nw != nullptr) {
                x0 = x0 * rrms * (norm_offset + __half2float(nw[i]));
                x1 = x1 * rrms * (norm_offset + __half2float(nw[i + half_r]));
            }
            const double inv_freq = exp2_f64_reg(static_cast<double>(i) * neg_2_log2_theta_over_rot);
            float s, c;
            sincos_f64_reg(pos_d * inv_freq, s, c);
            q_ptr[i] = __float2half_rn(x0 * c - x1 * s);
            q_ptr[i + half_r] = __float2half_rn(x1 * c + x0 * s);
        }
        for (int32_t d = rotary_dim + lane; d < head_dim; d += 32) {
            float x = __half2float(q_ptr[d]);
            if (nw != nullptr) {
                x = x * rrms * (norm_offset + __half2float(nw[d]));
            }
            q_ptr[d] = __float2half_rn(x);
        }
        return;
    }

    const int64_t block_idx = slot / page_size;
    const int64_t page_off = slot - block_idx * page_size;
    const int64_t dst_row = (block_idx * page_size + page_off) * kv_heads + h;

    if constexpr (KV_FMT == SM75_QSA_KV_FP16) {
        __half* dst = static_cast<__half*>(k_cache) + dst_row * head_dim;
        for (int32_t i = lane; i < half_r; i += 32) {
            float x0 = __half2float(src[i]);
            float x1 = __half2float(src[i + half_r]);
            if (nw != nullptr) {
                x0 = x0 * rrms * (norm_offset + __half2float(nw[i]));
                x1 = x1 * rrms * (norm_offset + __half2float(nw[i + half_r]));
            }
            const double inv_freq = exp2_f64_reg(static_cast<double>(i) * neg_2_log2_theta_over_rot);
            float s, c;
            sincos_f64_reg(pos_d * inv_freq, s, c);
            dst[i] = __float2half_rn(x0 * c - x1 * s);
            dst[i + half_r] = __float2half_rn(x1 * c + x0 * s);
        }
        for (int32_t d = rotary_dim + lane; d < head_dim; d += 32) {
            float x = __half2float(src[d]);
            if (nw != nullptr) {
                x = x * rrms * (norm_offset + __half2float(nw[d]));
            }
            dst[d] = __float2half_rn(x);
        }
    } else if constexpr (KV_FMT == SM75_QSA_KV_FP8) {
        uint8_t* dst = static_cast<uint8_t*>(k_cache) + dst_row * head_dim;
        for (int32_t i = lane; i < half_r; i += 32) {
            float x0 = __half2float(src[i]);
            float x1 = __half2float(src[i + half_r]);
            if (nw != nullptr) {
                x0 = x0 * rrms * (norm_offset + __half2float(nw[i]));
                x1 = x1 * rrms * (norm_offset + __half2float(nw[i + half_r]));
            }
            const double inv_freq = exp2_f64_reg(static_cast<double>(i) * neg_2_log2_theta_over_rot);
            float s, c;
            sincos_f64_reg(pos_d * inv_freq, s, c);
            dst[i] = float_to_fp8_e4m3fn((x0 * c - x1 * s) * inv_k_scale);
            dst[i + half_r] = float_to_fp8_e4m3fn((x1 * c + x0 * s) * inv_k_scale);
        }
        for (int32_t d = rotary_dim + lane; d < head_dim; d += 32) {
            float x = __half2float(src[d]);
            if (nw != nullptr) {
                x = x * rrms * (norm_offset + __half2float(nw[d]));
            }
            dst[d] = float_to_fp8_e4m3fn(x * inv_k_scale);
        }
    } else {
        const int64_t row_bytes = static_cast<int64_t>(head_dim >> 1) + static_cast<int64_t>(head_dim >> 4);
        uint8_t* dst = static_cast<uint8_t*>(k_cache) + dst_row * row_bytes;
        const int32_t nibble_bytes = head_dim >> 1;
        const int32_t padded_dim = ((head_dim + 31) / 32) * 32;
        const int lane_in_grp = lane & 15;
        for (int32_t d = lane; d < padded_dim; d += 32) {
            const bool active = (d < head_dim);
            const float val = active
                                  ? (eval_normed_rope_scalar(
                                         src, nw, rrms, norm_offset, d, half_r, rotary_dim,
                                         pos_d, neg_2_log2_theta_over_rot) *
                                     inv_k_scale)
                                  : 0.0f;
            const float amax = halfwarp_reduce_max(fabsf(val));
            uint8_t scale_byte = 0u;
            float inv_s = 0.0f;
            if (amax > 0.0f) {
                scale_byte = float_to_fp8_e4m3fn(amax * (1.0f / 6.0f));
                if ((scale_byte & 0x7fu) == 0u) {
                    scale_byte = 0x01u;
                }
                const float s_quant = fp8_e4m3fn_to_float(scale_byte);
                inv_s = (s_quant > 0.0f) ? (1.0f / s_quant) : 0.0f;
            }
            const uint8_t nib = active ? float_to_e2m1_nibble(val * inv_s) : 0u;
            const uint8_t hi_nib = static_cast<uint8_t>(
                __shfl_down_sync(0xffffffffu, static_cast<uint32_t>(nib), 1));
            if (active && ((lane_in_grp & 1) == 0)) {
                dst[d >> 1] = static_cast<uint8_t>((nib & 0x0fu) | ((hi_nib & 0x0fu) << 4));
            }
            if (active && lane_in_grp == 0) {
                dst[nibble_bytes + (d >> 4)] = scale_byte;
            }
        }
    }
}

}  // namespace

extern "C" Sm75Status sm75_qsa_kv_quant_store(
    const void* k_in, const void* v_in, const int64_t* slot_mapping,
    void* k_cache, void* v_cache, int32_t num_tokens, int32_t kv_heads,
    int32_t head_dim, int32_t page_size, int32_t kv_format,
    float k_scale, float v_scale, Sm75Stream stream) {
    if (!k_in || !slot_mapping || !k_cache) {
        return SM75_ERR_INVALID_ARG;
    }
    if (num_tokens < 0 || kv_heads <= 0 || head_dim <= 0 || page_size <= 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (kv_format != SM75_QSA_KV_FP16 &&
        kv_format != SM75_QSA_KV_FP8 &&
        kv_format != SM75_QSA_KV_NVFP4) {
        return SM75_ERR_INVALID_ARG;
    }
    if (kv_format == SM75_QSA_KV_NVFP4 && (head_dim % 16) != 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (num_tokens == 0) {
        return SM75_OK;
    }

    const bool has_v = (v_in != nullptr && v_cache != nullptr);
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    const dim3 grid(static_cast<unsigned int>(num_tokens), static_cast<unsigned int>(kv_heads));

    if (kv_format == SM75_QSA_KV_FP16) {
        const bool can_vec8 =
            ((head_dim % 8) == 0) &&
            is_aligned_16(k_in) && is_aligned_16(k_cache) &&
            (!has_v || (is_aligned_16(v_in) && is_aligned_16(v_cache)));
        if (can_vec8) {
            if (has_v) {
                qsa_kv_store_fp16_vec8_kernel<true><<<grid, kKvThreads, 0, cu_stream>>>(
                    static_cast<const uint4*>(k_in),
                    static_cast<const uint4*>(v_in),
                    slot_mapping,
                    static_cast<uint4*>(k_cache),
                    static_cast<uint4*>(v_cache),
                    num_tokens, kv_heads, head_dim / 8, page_size);
            } else {
                qsa_kv_store_fp16_vec8_kernel<false><<<grid, kKvThreads, 0, cu_stream>>>(
                    static_cast<const uint4*>(k_in),
                    nullptr,
                    slot_mapping,
                    static_cast<uint4*>(k_cache),
                    nullptr,
                    num_tokens, kv_heads, head_dim / 8, page_size);
            }
        } else {
            if (has_v) {
                qsa_kv_store_fp16_scalar_kernel<true><<<grid, kKvThreads, 0, cu_stream>>>(
                    static_cast<const __half*>(k_in),
                    static_cast<const __half*>(v_in),
                    slot_mapping,
                    static_cast<__half*>(k_cache),
                    static_cast<__half*>(v_cache),
                    num_tokens, kv_heads, head_dim, page_size);
            } else {
                qsa_kv_store_fp16_scalar_kernel<false><<<grid, kKvThreads, 0, cu_stream>>>(
                    static_cast<const __half*>(k_in),
                    nullptr,
                    slot_mapping,
                    static_cast<__half*>(k_cache),
                    nullptr,
                    num_tokens, kv_heads, head_dim, page_size);
            }
        }
    } else if (kv_format == SM75_QSA_KV_FP8) {
        const float inv_k_scale = (k_scale > 0.0f) ? (1.0f / k_scale) : 1.0f;
        const float inv_v_scale = (v_scale > 0.0f) ? (1.0f / v_scale) : 1.0f;
        const bool can_vec8 =
            ((head_dim % 8) == 0) &&
            is_aligned_16(k_in) && is_aligned_8(k_cache) &&
            (!has_v || (is_aligned_16(v_in) && is_aligned_8(v_cache)));
        if (can_vec8) {
            const int64_t total_rows = static_cast<int64_t>(num_tokens) * kv_heads;
            const unsigned int blocks =
                static_cast<unsigned int>((total_rows + (kKvWarpThreads >> 5) - 1) / (kKvWarpThreads >> 5));
            if (has_v) {
                qsa_kv_store_fp8_vec8_kernel<true><<<blocks, kKvWarpThreads, 0, cu_stream>>>(
                    static_cast<const uint4*>(k_in),
                    static_cast<const uint4*>(v_in),
                    slot_mapping,
                    static_cast<uint2*>(k_cache),
                    static_cast<uint2*>(v_cache),
                    num_tokens, kv_heads, head_dim >> 3, page_size, inv_k_scale, inv_v_scale);
            } else {
                qsa_kv_store_fp8_vec8_kernel<false><<<blocks, kKvWarpThreads, 0, cu_stream>>>(
                    static_cast<const uint4*>(k_in),
                    nullptr,
                    slot_mapping,
                    static_cast<uint2*>(k_cache),
                    nullptr,
                    num_tokens, kv_heads, head_dim >> 3, page_size, inv_k_scale, inv_v_scale);
            }
        } else if (has_v) {
            qsa_kv_store_fp8_kernel<true><<<grid, kKvThreads, 0, cu_stream>>>(
                static_cast<const __half*>(k_in),
                static_cast<const __half*>(v_in),
                slot_mapping,
                static_cast<uint8_t*>(k_cache),
                static_cast<uint8_t*>(v_cache),
                num_tokens, kv_heads, head_dim, page_size, inv_k_scale, inv_v_scale);
        } else {
            qsa_kv_store_fp8_kernel<false><<<grid, kKvThreads, 0, cu_stream>>>(
                static_cast<const __half*>(k_in),
                nullptr,
                slot_mapping,
                static_cast<uint8_t*>(k_cache),
                nullptr,
                num_tokens, kv_heads, head_dim, page_size, inv_k_scale, inv_v_scale);
        }
    } else {
        const float inv_k_scale = (k_scale > 0.0f) ? (1.0f / k_scale) : 1.0f;
        const float inv_v_scale = (v_scale > 0.0f) ? (1.0f / v_scale) : 1.0f;
        const bool can_u4 =
            ((head_dim % 256) == 0) &&
            is_aligned_16(k_in) && is_aligned_16(k_cache) &&
            (!has_v || (is_aligned_16(v_in) && is_aligned_16(v_cache)));
        const bool can_u2 =
            !can_u4 &&
            ((head_dim % 128) == 0) &&
            is_aligned_8(k_in) && is_aligned_8(k_cache) &&
            (!has_v || (is_aligned_8(v_in) && is_aligned_8(v_cache)));
        if (can_u4 || can_u2) {
            const int64_t total_rows = static_cast<int64_t>(num_tokens) * kv_heads;
            const unsigned int blocks =
                static_cast<unsigned int>((total_rows + (kKvWarpThreads >> 5) - 1) / (kKvWarpThreads >> 5));
            if (can_u4) {
                if (has_v) {
                    qsa_kv_store_nvfp4_vec_kernel<true, true><<<blocks, kKvWarpThreads, 0, cu_stream>>>(
                        k_in, v_in, slot_mapping,
                        static_cast<uint8_t*>(k_cache), static_cast<uint8_t*>(v_cache),
                        num_tokens, kv_heads, head_dim, page_size, inv_k_scale, inv_v_scale);
                } else {
                    qsa_kv_store_nvfp4_vec_kernel<false, true><<<blocks, kKvWarpThreads, 0, cu_stream>>>(
                        k_in, nullptr, slot_mapping,
                        static_cast<uint8_t*>(k_cache), nullptr,
                        num_tokens, kv_heads, head_dim, page_size, inv_k_scale, inv_v_scale);
                }
            } else {
                if (has_v) {
                    qsa_kv_store_nvfp4_vec_kernel<true, false><<<blocks, kKvWarpThreads, 0, cu_stream>>>(
                        k_in, v_in, slot_mapping,
                        static_cast<uint8_t*>(k_cache), static_cast<uint8_t*>(v_cache),
                        num_tokens, kv_heads, head_dim, page_size, inv_k_scale, inv_v_scale);
                } else {
                    qsa_kv_store_nvfp4_vec_kernel<false, false><<<blocks, kKvWarpThreads, 0, cu_stream>>>(
                        k_in, nullptr, slot_mapping,
                        static_cast<uint8_t*>(k_cache), nullptr,
                        num_tokens, kv_heads, head_dim, page_size, inv_k_scale, inv_v_scale);
                }
            }
        } else if (has_v) {
            qsa_kv_store_nvfp4_kernel<true><<<grid, kKvThreads, 0, cu_stream>>>(
                static_cast<const __half*>(k_in),
                static_cast<const __half*>(v_in),
                slot_mapping,
                static_cast<uint8_t*>(k_cache),
                static_cast<uint8_t*>(v_cache),
                num_tokens, kv_heads, head_dim, page_size, inv_k_scale, inv_v_scale);
        } else {
            qsa_kv_store_nvfp4_kernel<false><<<grid, kKvThreads, 0, cu_stream>>>(
                static_cast<const __half*>(k_in),
                nullptr,
                slot_mapping,
                static_cast<uint8_t*>(k_cache),
                nullptr,
                num_tokens, kv_heads, head_dim, page_size, inv_k_scale, inv_v_scale);
        }
    }
    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_qsa_mqa_indexer_fp16(
    const void* q_idx, const void* k_idx_cache, const int32_t* block_table,
    const int32_t* token_to_req, const int32_t* seq_lens, float* scores_out,
    int32_t num_tokens, int32_t idx_heads, int32_t idx_dim, int32_t page_size,
    int32_t max_blocks_per_seq, int32_t max_seq_len, float scale,
    Sm75Stream stream) {
    if (!q_idx || !k_idx_cache || !block_table || !scores_out) {
        return SM75_ERR_INVALID_ARG;
    }
    if (num_tokens < 0 || idx_heads <= 0 || idx_dim <= 0 ||
        page_size <= 0 || max_blocks_per_seq <= 0 || max_seq_len <= 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (num_tokens == 0) {
        return SM75_OK;
    }

    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    const int32_t num_pos_tiles = (max_seq_len + kIdxTilePos - 1) / kIdxTilePos;
    const unsigned int grid_y = static_cast<unsigned int>(num_pos_tiles < 32768 ? num_pos_tiles : 32768);
    const dim3 grid(static_cast<unsigned int>(num_tokens), grid_y);

    qsa_mqa_indexer_fp16_kernel<<<grid, kIdxThreads, 0, cu_stream>>>(
        static_cast<const __half*>(q_idx),
        static_cast<const __half*>(k_idx_cache),
        block_table,
        token_to_req,
        seq_lens,
        scores_out,
        num_tokens,
        idx_heads,
        idx_dim,
        page_size,
        max_blocks_per_seq,
        max_seq_len,
        scale,
        num_pos_tiles);
    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_qsa_persistent_topk(
    const float* scores_in, const int32_t* seq_lens, int32_t* indices_out,
    int32_t num_tokens, int32_t max_seq_len, int32_t top_k, Sm75Stream stream) {
    if (!scores_in || !indices_out || num_tokens < 0 || max_seq_len < 0 || top_k <= 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (num_tokens == 0) {
        return SM75_OK;
    }

    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    const int32_t blocks = (num_tokens < 256) ? num_tokens : 256;
    qsa_persistent_topk_kernel<<<static_cast<unsigned int>(blocks), kTopkThreads, 0, cu_stream>>>(
        scores_in,
        seq_lens,
        indices_out,
        num_tokens,
        max_seq_len,
        top_k);
    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_qsa_relu_sum_4heads_fp16(
    const void* raw_scores,
    const int32_t* vis_lens,
    float* out_scores,
    int32_t num_rows,
    int32_t kv_len,
    int32_t kv_offset,
    int32_t total_kv_stride,
    float scale,
    Sm75Stream stream) {
    if (!raw_scores || !out_scores || num_rows < 0 || kv_len < 0 ||
        kv_offset < 0 || total_kv_stride <= 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (num_rows == 0 || kv_len == 0) {
        return SM75_OK;
    }
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    if ((kv_len % 2) == 0 && ((reinterpret_cast<uintptr_t>(raw_scores) & 3u) == 0u)) {
        const int32_t kv_len_h2 = kv_len >> 1;
        const dim3 grid(static_cast<unsigned int>(num_rows),
                        static_cast<unsigned int>((kv_len_h2 + 255) / 256));
        qsa_relu_sum_4heads_half2_kernel<<<grid, 256, 0, cu_stream>>>(
            static_cast<const __half2*>(raw_scores),
            vis_lens,
            out_scores,
            num_rows,
            kv_len_h2,
            kv_offset,
            total_kv_stride,
            scale);
    } else {
        const dim3 grid(static_cast<unsigned int>(num_rows),
                        static_cast<unsigned int>((kv_len + 255) / 256));
        qsa_relu_sum_4heads_scalar_kernel<<<grid, 256, 0, cu_stream>>>(
            static_cast<const __half*>(raw_scores),
            vis_lens,
            out_scores,
            num_rows,
            kv_len,
            kv_offset,
            total_kv_stride,
            scale);
    }
    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_qsa_dequant_kv_range_fp16(
    const void* k_cache,
    const void* v_cache,
    const int32_t* block_table_row,
    const int32_t* token_indices,
    const void* lut,
    void* k_out,
    void* v_out,
    int32_t kv_start,
    int32_t kv_tile,
    int32_t num_blocks,
    int32_t page_size,
    int32_t table_width,
    int32_t kv_heads,
    int32_t kv_head_idx,
    int32_t head_dim,
    int32_t kv_format,
    Sm75Stream stream) {
    if (!k_cache || !block_table_row || !k_out || kv_tile < 0 || kv_start < 0 ||
        num_blocks <= 0 || page_size <= 0 || table_width <= 0 ||
        kv_heads <= 0 || kv_head_idx < 0 || kv_head_idx >= kv_heads || head_dim <= 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (kv_format != SM75_QSA_KV_FP16 &&
        kv_format != SM75_QSA_KV_FP8 &&
        kv_format != SM75_QSA_KV_NVFP4) {
        return SM75_ERR_INVALID_ARG;
    }
    if (kv_format == SM75_QSA_KV_NVFP4 && (head_dim % 16) != 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (kv_tile == 0) {
        return SM75_OK;
    }

    const bool has_v = (v_cache != nullptr && v_out != nullptr);
    const bool can_vec8 =
        ((head_dim % 8) == 0) &&
        (head_dim <= 2048) &&
        ((256 % (head_dim / 8)) == 0) &&
        is_aligned_16(k_out) &&
        (!has_v || is_aligned_16(v_out)) &&
        (kv_format != SM75_QSA_KV_FP16 || (is_aligned_16(k_cache) && (!has_v || is_aligned_16(v_cache)))) &&
        (kv_format != SM75_QSA_KV_FP8 ||
         (((reinterpret_cast<uintptr_t>(k_cache) & 7u) == 0u) &&
          (!has_v || ((reinterpret_cast<uintptr_t>(v_cache) & 7u) == 0u)))) &&
        (kv_format != SM75_QSA_KV_NVFP4 ||
         (((head_dim % 16) == 0) &&
          (((reinterpret_cast<uintptr_t>(k_cache) & 3u) == 0u) &&
           (!has_v || ((reinterpret_cast<uintptr_t>(v_cache) & 3u) == 0u)))));

    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    if (can_vec8) {
        const int32_t rows_per_block = 256 / (head_dim / 8);
        const unsigned int blocks = static_cast<unsigned int>((kv_tile + rows_per_block - 1) / rows_per_block);
#define LAUNCH_DQ_V8(FMT, HV)                                                                  \
    qsa_dequant_kv_range_vec8_kernel<FMT, HV><<<blocks, 256, 0, cu_stream>>>(                  \
        k_cache, v_cache, block_table_row, token_indices, static_cast<const __half*>(lut),     \
        static_cast<uint4*>(k_out), static_cast<uint4*>(v_out),                                \
        kv_start, kv_tile, num_blocks, page_size, table_width, kv_heads, kv_head_idx, head_dim)
        if (has_v) {
            if (kv_format == SM75_QSA_KV_NVFP4) { LAUNCH_DQ_V8(2, true); }
            else if (kv_format == SM75_QSA_KV_FP8) { LAUNCH_DQ_V8(1, true); }
            else { LAUNCH_DQ_V8(0, true); }
        } else {
            if (kv_format == SM75_QSA_KV_NVFP4) { LAUNCH_DQ_V8(2, false); }
            else if (kv_format == SM75_QSA_KV_FP8) { LAUNCH_DQ_V8(1, false); }
            else { LAUNCH_DQ_V8(0, false); }
        }
#undef LAUNCH_DQ_V8
    } else {
        const unsigned int blocks = static_cast<unsigned int>(kv_tile);
#define LAUNCH_DQ_SC(FMT, HV)                                                                  \
    qsa_dequant_kv_range_scalar_kernel<FMT, HV><<<blocks, 256, 0, cu_stream>>>(                \
        k_cache, v_cache, block_table_row, token_indices, static_cast<const __half*>(lut),     \
        static_cast<__half*>(k_out), static_cast<__half*>(v_out),                              \
        kv_start, kv_tile, num_blocks, page_size, table_width, kv_heads, kv_head_idx, head_dim)
        if (has_v) {
            if (kv_format == SM75_QSA_KV_NVFP4) { LAUNCH_DQ_SC(2, true); }
            else if (kv_format == SM75_QSA_KV_FP8) { LAUNCH_DQ_SC(1, true); }
            else { LAUNCH_DQ_SC(0, true); }
        } else {
            if (kv_format == SM75_QSA_KV_NVFP4) { LAUNCH_DQ_SC(2, false); }
            else if (kv_format == SM75_QSA_KV_FP8) { LAUNCH_DQ_SC(1, false); }
            else { LAUNCH_DQ_SC(0, false); }
        }
#undef LAUNCH_DQ_SC
    }
    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_qsa_prefill_softmax_mask_fp16(
    const void* scores_in,
    const int32_t* q_positions,
    const int32_t* kv_positions,
    float* row_max,
    float* row_sum,
    void* p_out_f16,
    float* o_acc_f32,
    int32_t q_tile,
    int32_t num_heads,
    int32_t kv_tile,
    int32_t head_dim,
    int32_t q_start_pos,
    int32_t kv_start_pos,
    int32_t causal,
    int32_t is_first_tile,
    int32_t scores_is_fp32,
    float softmax_scale,
    Sm75Stream stream) {
    if (!scores_in || !row_max || !row_sum || !p_out_f16 ||
        q_tile < 0 || num_heads <= 0 || kv_tile < 0 || head_dim < 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (q_tile == 0 || kv_tile == 0) {
        return SM75_OK;
    }
    const int32_t total_rows = q_tile * num_heads;
    const float score_scale = softmax_scale * 1.4426950408889634f;
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    if (scores_is_fp32 != 0) {
        qsa_prefill_softmax_mask_kernel<true><<<static_cast<unsigned int>(total_rows), 256, 0, cu_stream>>>(
            scores_in, q_positions, kv_positions, row_max, row_sum,
            static_cast<__half*>(p_out_f16), o_acc_f32,
            q_tile, num_heads, kv_tile, head_dim, q_start_pos, kv_start_pos,
            causal, is_first_tile, score_scale);
    } else {
        qsa_prefill_softmax_mask_kernel<false><<<static_cast<unsigned int>(total_rows), 256, 0, cu_stream>>>(
            scores_in, q_positions, kv_positions, row_max, row_sum,
            static_cast<__half*>(p_out_f16), o_acc_f32,
            q_tile, num_heads, kv_tile, head_dim, q_start_pos, kv_start_pos,
            causal, is_first_tile, score_scale);
    }
    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_qsa_online_softmax_update_fp32(
    const float* scores_f32,
    const int32_t* q_positions,
    const int32_t* kv_positions,
    float* row_max,
    float* row_sum,
    void* p_out_f16,
    float* o_acc_f32,
    int32_t q_tile,
    int32_t num_heads,
    int32_t kv_tile,
    int32_t head_dim,
    int32_t q_start_pos,
    int32_t kv_start_pos,
    int32_t causal,
    int32_t is_first_tile,
    float softmax_scale,
    Sm75Stream stream) {
    return sm75_qsa_prefill_softmax_mask_fp16(
        scores_f32, q_positions, kv_positions, row_max, row_sum, p_out_f16, o_acc_f32,
        q_tile, num_heads, kv_tile, head_dim, q_start_pos, kv_start_pos,
        causal, is_first_tile, 1, softmax_scale, stream);
}

extern "C" Sm75Status sm75_qsa_prefill_finalize_gate_fp16(
    const float* o_acc_f32,
    const float* row_max,
    const float* row_sum,
    const void* output_gate,
    void* output,
    float* out_lse,
    int32_t num_rows,
    int32_t head_dim,
    float output_scale,
    int32_t return_lse,
    Sm75Stream stream) {
    if (!o_acc_f32 || !row_max || !row_sum || !output || num_rows < 0 || head_dim <= 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (num_rows == 0) {
        return SM75_OK;
    }
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    if (return_lse != 0) {
        qsa_prefill_finalize_gate_kernel<true><<<static_cast<unsigned int>(num_rows), 256, 0, cu_stream>>>(
            o_acc_f32, row_max, row_sum, static_cast<const __half*>(output_gate),
            output, out_lse, num_rows, head_dim, output_scale);
    } else {
        qsa_prefill_finalize_gate_kernel<false><<<static_cast<unsigned int>(num_rows), 256, 0, cu_stream>>>(
            o_acc_f32, row_max, row_sum, static_cast<const __half*>(output_gate),
            output, out_lse, num_rows, head_dim, output_scale);
    }
    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_qsa_dcp_localize_packed_i32(
    const int32_t* src_indices,
    int32_t* dst_indices,
    int32_t* dst_counts,
    int64_t stride_src_row,
    int64_t stride_dst_row,
    int32_t num_rows,
    int32_t sel_width,
    int32_t dcp_world_size,
    int32_t dcp_rank,
    int32_t interleave_size,
    Sm75Stream stream) {
    if (!src_indices || !dst_indices || num_rows < 0 || sel_width <= 0 ||
        dcp_world_size <= 0 || dcp_rank < 0 || dcp_rank >= dcp_world_size ||
        interleave_size <= 0 || stride_src_row <= sel_width || stride_dst_row <= sel_width) {
        return SM75_ERR_INVALID_ARG;
    }
    if (num_rows == 0) {
        return SM75_OK;
    }
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    qsa_dcp_localize_packed_i32_kernel<<<static_cast<unsigned int>(num_rows), 256, 0, cu_stream>>>(
        src_indices, dst_indices, dst_counts,
        stride_src_row, stride_dst_row, num_rows, sel_width,
        dcp_world_size, dcp_rank, interleave_size);
    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_qsa_dcp_gate_f32_to_f16(
    const float* merged_f32,
    const void* output_gate,
    void* out_f16,
    int64_t total_elems,
    int32_t gate_is_fp32,
    Sm75Stream stream) {
    if (!merged_f32 || !output_gate || !out_f16 || total_elems < 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (total_elems == 0) {
        return SM75_OK;
    }
    const int64_t raw_blocks = (total_elems + 255) / 256;
    const unsigned int grid_x = static_cast<unsigned int>(raw_blocks > 65535 ? 65535 : raw_blocks);
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    if (gate_is_fp32 != 0) {
        qsa_dcp_gate_f32_to_f16_kernel<true><<<grid_x, 256, 0, cu_stream>>>(
            merged_f32, output_gate, static_cast<__half*>(out_f16), total_elems);
    } else {
        qsa_dcp_gate_f32_to_f16_kernel<false><<<grid_x, 256, 0, cu_stream>>>(
            merged_f32, output_gate, static_cast<__half*>(out_f16), total_elems);
    }
    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_qsa_compress_store_fp16(
    const void* raw_k_in,
    const int64_t* positions,
    const int64_t* rope_positions,
    const int32_t* token_to_req,
    void* raw_k_ring,
    const void* k_ln_weight,
    const int32_t* comp_block_table,
    void* compressed_k_cache,
    int32_t num_tokens,
    int32_t idx_dim,
    int32_t compress_ratio,
    int32_t ring_cap,
    int32_t page_size,
    int32_t comp_table_width,
    int32_t rotary_dim,
    float rope_theta,
    float rms_eps,
    int32_t gemma_mode,
    Sm75Stream stream) {
    if (!raw_k_in || !positions || !comp_block_table || !compressed_k_cache) {
        return SM75_ERR_INVALID_ARG;
    }
    if (num_tokens < 0 || idx_dim <= 0 || compress_ratio <= 0 ||
        page_size <= 0 || comp_table_width <= 0 ||
        rotary_dim < 0 || rotary_dim > idx_dim || (rotary_dim % 2) != 0 ||
        (rotary_dim > 0 && rope_theta <= 0.0f)) {
        return SM75_ERR_INVALID_ARG;
    }
    if (compress_ratio > 1 && (!raw_k_ring || ring_cap < compress_ratio)) {
        return SM75_ERR_INVALID_ARG;
    }
    if (raw_k_ring != nullptr && ring_cap < compress_ratio) {
        return SM75_ERR_INVALID_ARG;
    }
    if (idx_dim > kCompressMaxSmemDim) {
        return SM75_ERR_UNSUPPORTED;
    }
    if (num_tokens == 0) {
        return SM75_OK;
    }

    const double neg_2_log2_theta_over_rot =
        (rotary_dim > 0)
            ? (-2.0 * std::log2(static_cast<double>(rope_theta)) / static_cast<double>(rotary_dim))
            : 0.0;
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);

    // Step 1: Compress all completing groups using raw_k_in + prior-step raw_k_ring.
    qsa_compress_store_step1_kernel<<<
        static_cast<unsigned int>(num_tokens), kCompressThreads, 0, cu_stream>>>(
        static_cast<const __half*>(raw_k_in),
        positions,
        rope_positions,
        token_to_req,
        static_cast<const __half*>(raw_k_ring),
        static_cast<const __half*>(k_ln_weight),
        comp_block_table,
        static_cast<__half*>(compressed_k_cache),
        num_tokens,
        idx_dim,
        compress_ratio,
        ring_cap,
        page_size,
        comp_table_width,
        rotary_dim,
        neg_2_log2_theta_over_rot,
        rms_eps,
        gemma_mode);
    if (cudaGetLastError() != cudaSuccess) {
        return SM75_ERR_CUDA;
    }

    // Step 2: Commit tail raw K vectors (<= ring_cap per request) into raw_k_ring.
    if (raw_k_ring != nullptr && ring_cap > 0) {
        const unsigned int ring_blocks =
            static_cast<unsigned int>((num_tokens + kCompressWarps - 1) / kCompressWarps);
        const bool can_vec8 =
            ((idx_dim % 8) == 0) && is_aligned_16(raw_k_in) && is_aligned_16(raw_k_ring);
        if (can_vec8) {
            qsa_compress_store_step2_ring_vec8_kernel<<<
                ring_blocks, kCompressThreads, 0, cu_stream>>>(
                static_cast<const uint4*>(raw_k_in),
                positions,
                token_to_req,
                static_cast<uint4*>(raw_k_ring),
                num_tokens,
                idx_dim >> 3,
                ring_cap);
        } else {
            qsa_compress_store_step2_ring_scalar_kernel<<<
                ring_blocks, kCompressThreads, 0, cu_stream>>>(
                static_cast<const __half*>(raw_k_in),
                positions,
                token_to_req,
                static_cast<__half*>(raw_k_ring),
                num_tokens,
                idx_dim,
                ring_cap);
        }
        if (cudaGetLastError() != cudaSuccess) {
            return SM75_ERR_CUDA;
        }
    }
    return SM75_OK;
}

extern "C" Sm75Status sm75_qsa_mqa_paged_decode_fp16(
    const void* q_idx,
    const void* compressed_k_cache,
    const int32_t* comp_block_table,
    const int32_t* token_to_req,
    const int32_t* visible_blocks,
    float* scores_out,
    int32_t num_tokens,
    int32_t num_reqs,
    int32_t decode_query_len,
    int32_t idx_heads,
    int32_t idx_dim,
    int32_t page_size,
    int32_t comp_table_width,
    int32_t max_comp_blocks,
    float scale,
    Sm75Stream stream) {
    if (!q_idx || !compressed_k_cache || !comp_block_table || !scores_out) {
        return SM75_ERR_INVALID_ARG;
    }
    if (num_tokens < 0 || idx_heads <= 0 || idx_dim <= 0 ||
        page_size <= 0 || comp_table_width <= 0 || max_comp_blocks <= 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (num_tokens == 0) {
        return SM75_OK;
    }

    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    const int32_t num_pos_tiles = (max_comp_blocks + kDecodeTilePos - 1) / kDecodeTilePos;
    const unsigned int grid_y =
        static_cast<unsigned int>(num_pos_tiles < 65535 ? num_pos_tiles : 65535);

    const bool fast_h4_d128 = (idx_heads == 4) && (idx_dim == 128) &&
                              is_aligned_16(q_idx) && is_aligned_16(compressed_k_cache);
    if (fast_h4_d128) {
        const int32_t q_per_req = (decode_query_len > 0) ? decode_query_len : 1;
        int32_t group_q = 1;
        if (q_per_req > 1 && q_per_req <= 8 &&
            (num_tokens % q_per_req) == 0 &&
            (num_reqs <= 0 || num_reqs * q_per_req == num_tokens)) {
            group_q = q_per_req;
        }
        const int32_t num_groups = num_tokens / group_q;
        const dim3 grid(static_cast<unsigned int>(num_groups), grid_y);
        if (group_q == 1) {
            qsa_mqa_paged_decode_h4_d128_vec8_kernel<1><<<
                grid, kDecodeThreads, 0, cu_stream>>>(
                static_cast<const uint4*>(q_idx),
                static_cast<const uint4*>(compressed_k_cache),
                comp_block_table,
                token_to_req,
                visible_blocks,
                scores_out,
                num_groups,
                1,
                page_size,
                comp_table_width,
                max_comp_blocks,
                scale,
                num_pos_tiles);
        } else {
            qsa_mqa_paged_decode_h4_d128_vec8_kernel<8><<<
                grid, kDecodeThreads, 0, cu_stream>>>(
                static_cast<const uint4*>(q_idx),
                static_cast<const uint4*>(compressed_k_cache),
                comp_block_table,
                token_to_req,
                visible_blocks,
                scores_out,
                num_groups,
                group_q,
                page_size,
                comp_table_width,
                max_comp_blocks,
                scale,
                num_pos_tiles);
        }
    } else {
        const dim3 grid(static_cast<unsigned int>(num_tokens), grid_y);
        qsa_mqa_paged_decode_general_kernel<<<grid, kIdxThreads, 0, cu_stream>>>(
            static_cast<const __half*>(q_idx),
            static_cast<const __half*>(compressed_k_cache),
            comp_block_table,
            token_to_req,
            visible_blocks,
            scores_out,
            num_tokens,
            idx_heads,
            idx_dim,
            page_size,
            comp_table_width,
            max_comp_blocks,
            scale,
            num_pos_tiles);
    }
    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_qsa_expand_block_indices(
    const int32_t* block_indices,
    const int64_t* query_positions,
    const int32_t* visible_blocks,
    int32_t* out_indices,
    int32_t num_tokens,
    int32_t block_topk,
    int32_t block_indices_stride,
    int32_t compress_ratio,
    Sm75Stream stream) {
    if (!block_indices || !query_positions || !out_indices) {
        return SM75_ERR_INVALID_ARG;
    }
    if (num_tokens < 0 || block_topk <= 0 || compress_ratio <= 0) {
        return SM75_ERR_INVALID_ARG;
    }
    const int32_t eff_stride = (block_indices_stride <= 0) ? block_topk : block_indices_stride;
    if (eff_stride < block_topk) {
        return SM75_ERR_INVALID_ARG;
    }
    if (num_tokens == 0) {
        return SM75_OK;
    }

    const int64_t output_width64 =
        static_cast<int64_t>(block_topk) * compress_ratio + (compress_ratio - 1);
    if (output_width64 <= 0 || output_width64 > 2147483646LL) {
        return SM75_ERR_INVALID_ARG;
    }
    const int32_t output_width = static_cast<int32_t>(output_width64);
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);

    if (compress_ratio == 4) {
        qsa_expand_block_indices_kernel<true><<<
            static_cast<unsigned int>(num_tokens), 256, 0, cu_stream>>>(
            block_indices,
            query_positions,
            visible_blocks,
            out_indices,
            num_tokens,
            block_topk,
            eff_stride,
            4,
            output_width);
    } else {
        qsa_expand_block_indices_kernel<false><<<
            static_cast<unsigned int>(num_tokens), 256, 0, cu_stream>>>(
            block_indices,
            query_positions,
            visible_blocks,
            out_indices,
            num_tokens,
            block_topk,
            eff_stride,
            compress_ratio,
            output_width);
    }
    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_qsa_topk_fast(
    const float* scores_in,
    const int32_t* seq_lens,
    int32_t* indices_out,
    void* workspace,
    int32_t workspace_bytes,
    int32_t num_tokens,
    int32_t max_seq_len,
    int32_t top_k,
    Sm75Stream stream) {
    if (!scores_in || !indices_out || num_tokens < 0 || max_seq_len < 0 || top_k <= 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (num_tokens == 0) {
        return SM75_OK;
    }
    if (workspace == nullptr || !is_aligned_16(workspace) ||
        max_seq_len <= 2048 || workspace_bytes < kTopkFastWsPerToken) {
        return sm75_qsa_persistent_topk(
            scores_in, seq_lens, indices_out, num_tokens, max_seq_len, top_k, stream);
    }

    int32_t chunk_cap = workspace_bytes / kTopkFastWsPerToken;
    if (chunk_cap > 64) chunk_cap = 64;
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    const int64_t out_stride = static_cast<int64_t>(top_k) + 1;
    for (int32_t t_off = 0; t_off < num_tokens; t_off += chunk_cap) {
        const int32_t ct = (num_tokens - t_off < chunk_cap) ? (num_tokens - t_off) : chunk_cap;
        const float* sc_sub = scores_in + static_cast<int64_t>(t_off) * max_seq_len;
        const int32_t* len_sub = (seq_lens != nullptr) ? (seq_lens + t_off) : nullptr;
        int32_t* out_sub = indices_out + static_cast<int64_t>(t_off) * out_stride;
        const unsigned int tok_grid = static_cast<unsigned int>(ct);
        const dim3 multi_grid(tok_grid, static_cast<unsigned int>(kTopkFastCtas));
        qsa_topk_fast_init_kernel<<<tok_grid, kTopkThreads, 0, cu_stream>>>(
            len_sub, out_sub, workspace, ct, max_seq_len, top_k);
        if (cudaGetLastError() != cudaSuccess) return SM75_ERR_CUDA;
        qsa_topk_fast_hist_kernel<<<multi_grid, kTopkThreads, 0, cu_stream>>>(
            sc_sub, workspace, ct, max_seq_len);
        if (cudaGetLastError() != cudaSuccess) return SM75_ERR_CUDA;
        qsa_topk_fast_scan_kernel<<<tok_grid, kTopkThreads, 0, cu_stream>>>(
            workspace, ct, top_k);
        if (cudaGetLastError() != cudaSuccess) return SM75_ERR_CUDA;
        qsa_topk_fast_scatter_kernel<<<multi_grid, kTopkThreads, 0, cu_stream>>>(
            sc_sub, out_sub, workspace, ct, max_seq_len, top_k);
        if (cudaGetLastError() != cudaSuccess) return SM75_ERR_CUDA;
        qsa_topk_fast_finish_kernel<<<tok_grid, kTopkThreads, 0, cu_stream>>>(
            sc_sub, out_sub, workspace, ct, max_seq_len, top_k);
        if (cudaGetLastError() != cudaSuccess) return SM75_ERR_CUDA;
    }
    return SM75_OK;
}

extern "C" Sm75Status sm75_fused_qknorm_rope_kv_store(
    void* q_inout,
    const void* k_in,
    const void* v_in,
    const void* q_norm_weight,
    const void* k_norm_weight,
    const int32_t* positions,
    const int64_t* slot_mapping,
    void* k_cache,
    void* v_cache,
    int32_t num_tokens,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t rotary_dim,
    int32_t page_size,
    int32_t kv_format,
    int32_t add_unit_offset,
    float rms_eps,
    float rope_theta,
    float k_scale,
    float v_scale,
    Sm75Stream stream) {
    if (num_tokens < 0 || num_q_heads < 0 || num_kv_heads < 0 ||
        head_dim <= 0 || rotary_dim < 0 || rotary_dim > head_dim ||
        (rotary_dim % 2) != 0 || page_size <= 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (kv_format != SM75_QSA_KV_FP16 &&
        kv_format != SM75_QSA_KV_FP8 &&
        kv_format != SM75_QSA_KV_NVFP4) {
        return SM75_ERR_INVALID_ARG;
    }
    if (kv_format == SM75_QSA_KV_NVFP4 && (head_dim % 16) != 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (rotary_dim > 0 && (!positions || rope_theta <= 0.0f)) {
        return SM75_ERR_INVALID_ARG;
    }

    if ((k_in != nullptr) != (k_cache != nullptr)) {
        return SM75_ERR_INVALID_ARG;
    }
    if ((v_in != nullptr) != (v_cache != nullptr)) {
        return SM75_ERR_INVALID_ARG;
    }
    if ((k_in != nullptr || v_in != nullptr) && num_kv_heads == 0) {
        return SM75_ERR_INVALID_ARG;
    }

    const int32_t q_warps = (q_inout != nullptr && num_q_heads > 0) ? num_q_heads : 0;
    const int32_t k_warps = (k_in != nullptr && k_cache != nullptr && num_kv_heads > 0) ? num_kv_heads : 0;
    const int32_t v_warps = (v_in != nullptr && v_cache != nullptr && num_kv_heads > 0) ? num_kv_heads : 0;
    if ((k_warps > 0 || v_warps > 0) && !slot_mapping) {
        return SM75_ERR_INVALID_ARG;
    }
    const int32_t w_per_tok = q_warps + k_warps + v_warps;
    if (num_tokens == 0 || w_per_tok == 0) {
        return SM75_OK;
    }

    const double neg_2_log2_theta_over_rot =
        (rotary_dim > 0)
            ? (-2.0 * std::log2(static_cast<double>(rope_theta)) / static_cast<double>(rotary_dim))
            : 0.0;
    const double inv_freq_step = (rotary_dim > 0) ? std::exp2(neg_2_log2_theta_over_rot) : 1.0;
    const int32_t half_r = rotary_dim >> 1;
    const float norm_offset = (add_unit_offset != 0) ? 1.0f : 0.0f;
    const float inv_k_scale = (k_scale > 0.0f) ? (1.0f / k_scale) : 1.0f;
    const float inv_v_scale = (v_scale > 0.0f) ? (1.0f / v_scale) : 1.0f;

    const int64_t total_warps = static_cast<int64_t>(num_tokens) * w_per_tok;
    const int32_t warps_per_cta = (total_warps <= 56) ? 1 : ((total_warps <= 112) ? 2 : 4);
    const unsigned int block_threads = static_cast<unsigned int>(warps_per_cta * 32);
    const unsigned int grid_x =
        static_cast<unsigned int>((total_warps + warps_per_cta - 1) / warps_per_cta);
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);

    const bool fast_d256 =
        (head_dim == 256) &&
        ((rotary_dim % 16) == 0) &&
        (q_warps == 0 || is_aligned_16(q_inout)) &&
        (q_norm_weight == nullptr || is_aligned_16(q_norm_weight)) &&
        (k_warps == 0 || is_aligned_16(k_in)) &&
        (k_norm_weight == nullptr || is_aligned_16(k_norm_weight)) &&
        (v_warps == 0 || is_aligned_16(v_in)) &&
        (k_warps == 0 || (kv_format == SM75_QSA_KV_FP8 ? is_aligned_8(k_cache) : is_aligned_16(k_cache))) &&
        (v_warps == 0 || (kv_format == SM75_QSA_KV_FP8 ? is_aligned_8(v_cache) : is_aligned_16(v_cache)));

    const bool fast_d128 =
        !fast_d256 &&
        (head_dim == 128) &&
        ((rotary_dim % 8) == 0) &&
        (q_warps == 0 || is_aligned_8(q_inout)) &&
        (q_norm_weight == nullptr || is_aligned_8(q_norm_weight)) &&
        (k_warps == 0 || is_aligned_8(k_in)) &&
        (k_norm_weight == nullptr || is_aligned_8(k_norm_weight)) &&
        (v_warps == 0 || is_aligned_8(v_in)) &&
        (k_warps == 0 || is_aligned_8(k_cache)) &&
        (v_warps == 0 || is_aligned_8(v_cache));

    if (fast_d256) {
#define LAUNCH_FUSED_D256(FMT)                                                                   \
    fused_qknorm_rope_kv_store_d256_kernel<FMT><<<grid_x, block_threads, 0, cu_stream>>>(        \
        static_cast<uint4*>(q_inout),                                                            \
        static_cast<const uint4*>(k_in),                                                         \
        static_cast<const uint4*>(v_in),                                                         \
        static_cast<const uint4*>(q_norm_weight),                                                \
        static_cast<const uint4*>(k_norm_weight),                                                \
        positions,                                                                               \
        slot_mapping,                                                                            \
        k_cache,                                                                                 \
        v_cache,                                                                                 \
        num_tokens,                                                                              \
        q_warps,                                                                                 \
        k_warps,                                                                                 \
        v_warps,                                                                                 \
        num_kv_heads,                                                                            \
        half_r,                                                                                  \
        page_size,                                                                               \
        norm_offset,                                                                             \
        rms_eps,                                                                                 \
        neg_2_log2_theta_over_rot,                                                               \
        inv_freq_step,                                                                           \
        inv_k_scale,                                                                             \
        inv_v_scale)
        if (kv_format == SM75_QSA_KV_NVFP4) {
            LAUNCH_FUSED_D256(SM75_QSA_KV_NVFP4);
        } else if (kv_format == SM75_QSA_KV_FP8) {
            LAUNCH_FUSED_D256(SM75_QSA_KV_FP8);
        } else {
            LAUNCH_FUSED_D256(SM75_QSA_KV_FP16);
        }
#undef LAUNCH_FUSED_D256
    } else if (fast_d128) {
#define LAUNCH_FUSED_D128(FMT)                                                                   \
    fused_qknorm_rope_kv_store_d128_kernel<FMT><<<grid_x, block_threads, 0, cu_stream>>>(        \
        static_cast<uint2*>(q_inout),                                                            \
        static_cast<const uint2*>(k_in),                                                         \
        static_cast<const uint2*>(v_in),                                                         \
        static_cast<const uint2*>(q_norm_weight),                                                \
        static_cast<const uint2*>(k_norm_weight),                                                \
        positions,                                                                               \
        slot_mapping,                                                                            \
        k_cache,                                                                                 \
        v_cache,                                                                                 \
        num_tokens,                                                                              \
        q_warps,                                                                                 \
        k_warps,                                                                                 \
        v_warps,                                                                                 \
        num_kv_heads,                                                                            \
        half_r,                                                                                  \
        page_size,                                                                               \
        norm_offset,                                                                             \
        rms_eps,                                                                                 \
        neg_2_log2_theta_over_rot,                                                               \
        inv_freq_step,                                                                           \
        inv_k_scale,                                                                             \
        inv_v_scale)
        if (kv_format == SM75_QSA_KV_NVFP4) {
            LAUNCH_FUSED_D128(SM75_QSA_KV_NVFP4);
        } else if (kv_format == SM75_QSA_KV_FP8) {
            LAUNCH_FUSED_D128(SM75_QSA_KV_FP8);
        } else {
            LAUNCH_FUSED_D128(SM75_QSA_KV_FP16);
        }
#undef LAUNCH_FUSED_D128
    } else {
#define LAUNCH_FUSED_GEN(FMT)                                                                    \
    fused_qknorm_rope_kv_store_general_kernel<FMT><<<grid_x, block_threads, 0, cu_stream>>>(     \
        static_cast<__half*>(q_inout),                                                           \
        static_cast<const __half*>(k_in),                                                        \
        static_cast<const __half*>(v_in),                                                        \
        static_cast<const __half*>(q_norm_weight),                                               \
        static_cast<const __half*>(k_norm_weight),                                               \
        positions,                                                                               \
        slot_mapping,                                                                            \
        k_cache,                                                                                 \
        v_cache,                                                                                 \
        num_tokens,                                                                              \
        q_warps,                                                                                 \
        k_warps,                                                                                 \
        v_warps,                                                                                 \
        num_kv_heads,                                                                            \
        head_dim,                                                                                \
        half_r,                                                                                  \
        page_size,                                                                               \
        norm_offset,                                                                             \
        rms_eps,                                                                                 \
        neg_2_log2_theta_over_rot,                                                               \
        inv_k_scale,                                                                             \
        inv_v_scale)
        if (kv_format == SM75_QSA_KV_NVFP4) {
            LAUNCH_FUSED_GEN(SM75_QSA_KV_NVFP4);
        } else if (kv_format == SM75_QSA_KV_FP8) {
            LAUNCH_FUSED_GEN(SM75_QSA_KV_FP8);
        } else {
            LAUNCH_FUSED_GEN(SM75_QSA_KV_FP16);
        }
#undef LAUNCH_FUSED_GEN
    }
    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}
