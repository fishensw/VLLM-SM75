// SPDX-License-Identifier: Apache-2.0
// Pure C-ABI SM75 (Turing / Tesla T10) Turbo 500+ GB/s Native INT8 __dp4a W8A8 &
// Zero-Act-Quant 0x4800-PRMT/HFMA2 W8A16 Skinny-GEMV + Fused DynamicGroup128 Quantization +
// Flat Weight Repack + Fused Qwen4 HyperConnection W8A16/INT8 kernels (Wave R1-B.2).
//
// Zero PyTorch / Python dependencies, strictly LOCAL == 0 B on every kernel,
// 100% CUDA Graph capture/replay safe (zero sync/alloc/blocking queries).
//
// Shared zero-redundancy weight layout with Humming W8A8 (Contract C-R1B):
//   - b_flat:  const int8_t* [K/16, N, 16] (K % 128 == 0), signed two's complement [-127, 127].
//              Each 16-byte int4 at ((kc * N + n) * 16) stores W[n, kc*16 .. kc*16+15].
//              Adjacent lanes in a warp read adjacent n -> 100% coalesced LDG.E.128.
//   - b_scale: const float* [K/128, N].
//              When bs_is_humming_layout != 0 (requires N % 64 == 0), uses Humming's
//              involutive 64-column 8x8 transpose index:
//                n_idx = (n & ~63) | ((n & 7) << 3) | ((n >> 3) & 7).
//              When bs_is_humming_layout == 0, reads b_scale[g * N + n] directly.

#include "sm75_aot.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int kGemvThreads = 128;       // 4 warps/CTA (high CTA/SM occupancy)
constexpr int kGemvWarps = kGemvThreads / 32;
constexpr int kPersistCtasPerSm = 6;    // 6 CTAs/SM wave target on Turing SM75
constexpr int kQuantThreads = 128;      // 4 warps = 4 Group128s per CTA
constexpr int kQuantWarps = kQuantThreads / 32;
constexpr int kNormThreads = 512;       // 16 warps per row/stream (single-pass up to 4096)
constexpr int kNormWarps = kNormThreads / 32;
constexpr int kMaxHcStreams = 32;
constexpr int kRepackTile = 16;         // 16x16 int4 SMEM tile (256 threads/CTA)
constexpr float kMinQuantAmax = 1e-30f;

int32_t g_cached_sm_count[64] = {};

inline int32_t resolve_sm_count_cached(cudaStream_t cu_stream) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) {
        return (g_cached_sm_count[0] > 0) ? g_cached_sm_count[0] : 56;
    }
    const int slot = dev & 63;
    if (g_cached_sm_count[slot] > 0) {
        return g_cached_sm_count[slot];
    }
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(cu_stream, &cap_status) == cudaSuccess &&
        cap_status != cudaStreamCaptureStatusNone) {
        return (g_cached_sm_count[0] > 0) ? g_cached_sm_count[0] : 56;
    }
    int sm_count = 0;
    if (cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess &&
        sm_count > 0) {
        g_cached_sm_count[slot] = sm_count;
        return sm_count;
    }
    return (g_cached_sm_count[0] > 0) ? g_cached_sm_count[0] : 56;
}

inline int32_t resolve_persist_max_ctas(cudaStream_t cu_stream) {
    return resolve_sm_count_cached(cu_stream) * kPersistCtasPerSm;
}

__host__ __device__ constexpr int ctz_pow2(int v) {
    return (v <= 1) ? 0 : (1 + ctz_pow2(v >> 1));
}

__host__ __forceinline__ bool is_aligned_16(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u;
}

__host__ __forceinline__ bool is_aligned_8(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 7u) == 0u;
}

__host__ __forceinline__ bool is_aligned_4(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 3u) == 0u;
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

__device__ __forceinline__ __half ldg_half(const __half* ptr) {
    __half_raw raw;
    raw.x = __ldg(reinterpret_cast<const unsigned short*>(ptr));
    return __half(raw);
}

__device__ __forceinline__ int32_t map_bscale_n(int32_t n, int32_t bs_is_humming_layout) {
    if (bs_is_humming_layout != 0) {
        return (n & ~static_cast<int32_t>(63)) | ((n & 7) << 3) | ((n >> 3) & 7);
    }
    return n;
}

// SM75 zero-I2F signed int8x4 -> 2x __half2 unpack (exact s / 128.0h for all s in [-128, 127]):
//   u = (uint32_t)q ^ 0x80808080u maps signed s in [-128, 127] to unsigned u_i = s_i + 128 in [0, 255].
//   0x4800u has byte4=0x00, byte5=0x48; selectors 0x5150 / 0x5352 place 0x48 in both high bytes,
//   forming IEEE-754 FP16 (8.0 + u_i/128.0) = (9.0 + s_i/128.0). Adding -9.0h (0xC880C880u)
//   yields exact s_i / 128.0h with zero I2F / XU-pipe stalls.
__device__ __forceinline__ void unpack_s8x4_to_h2x2(
    int32_t packed, __half2& w01, __half2& w23) {
    const uint32_t u = static_cast<uint32_t>(packed) ^ 0x80808080u;
    const uint32_t h01 = __byte_perm(u, 0x4800u, 0x5150u);
    const uint32_t h23 = __byte_perm(u, 0x4800u, 0x5352u);
    const __half2 neg9 = u32_to_half2(0xC880C880u);
    w01 = __hadd2(u32_to_half2(h01), neg9);
    w23 = __hadd2(u32_to_half2(h23), neg9);
}

__device__ __forceinline__ int32_t dot_dp4a_v16(int4 av, int4 bv, int32_t acc) {
    acc = __dp4a(av.x, bv.x, acc);
    acc = __dp4a(av.y, bv.y, acc);
    acc = __dp4a(av.z, bv.z, acc);
    acc = __dp4a(av.w, bv.w, acc);
    return acc;
}

__device__ __forceinline__ float dot_f16_u4_f32(uint4 av, uint4 bv, float acc) {
    const float2 a0 = __half22float2(u32_to_half2(av.x));
    const float2 b0 = __half22float2(u32_to_half2(bv.x));
    acc = fmaf(a0.x, b0.x, acc);
    acc = fmaf(a0.y, b0.y, acc);
    const float2 a1 = __half22float2(u32_to_half2(av.y));
    const float2 b1 = __half22float2(u32_to_half2(bv.y));
    acc = fmaf(a1.x, b1.x, acc);
    acc = fmaf(a1.y, b1.y, acc);
    const float2 a2 = __half22float2(u32_to_half2(av.z));
    const float2 b2 = __half22float2(u32_to_half2(bv.z));
    acc = fmaf(a2.x, b2.x, acc);
    acc = fmaf(a2.y, b2.y, acc);
    const float2 a3 = __half22float2(u32_to_half2(av.w));
    const float2 b3 = __half22float2(u32_to_half2(bv.w));
    acc = fmaf(a3.x, b3.x, acc);
    acc = fmaf(a3.y, b3.y, acc);
    return acc;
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

__device__ __forceinline__ float block_reduce_sum_512(float v, float* smem_warps) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    v = warp_reduce_sum(v);
    if (lane == 0) {
        smem_warps[warp] = v;
    }
    __syncthreads();
    float total = 0.0f;
    if (warp == 0) {
        const float wv = (lane < kNormWarps) ? smem_warps[lane] : 0.0f;
        total = warp_reduce_sum(wv);
    }
    return total;
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// Sanitize non-finite FP32 values before DynamicGroup128 quantization:
//   finite -> unchanged; NaN -> 0.0f; +/-Inf -> +/-65504.0f.
__device__ __forceinline__ float sanitize_finite_f32(float v) {
    const uint32_t bits = __float_as_uint(v);
    if ((bits & 0x7f800000u) != 0x7f800000u) {
        return v;
    }
    if ((bits & 0x007fffffu) != 0u) {
        return 0.0f;
    }
    return (bits & 0x80000000u) ? -65504.0f : 65504.0f;
}

__device__ __forceinline__ int8_t quantize_f32_to_s8(float v, float inv_scale) {
    int32_t q = __float2int_rn(v * inv_scale);
    if (q > 127) {
        q = 127;
    } else if (q < -127) {
        q = -127;
    }
    return static_cast<int8_t>(q);
}

__device__ __forceinline__ uint32_t pack_s8x4(int8_t q0, int8_t q1, int8_t q2, int8_t q3) {
    return (static_cast<uint32_t>(static_cast<uint8_t>(q0)) << 0) |
           (static_cast<uint32_t>(static_cast<uint8_t>(q1)) << 8) |
           (static_cast<uint32_t>(static_cast<uint8_t>(q2)) << 16) |
           (static_cast<uint32_t>(static_cast<uint8_t>(q3)) << 24);
}

template <bool ALIGNED>
__device__ __forceinline__ void load_f16x4(
    const __half* base, int64_t idx4, float& v0, float& v1, float& v2, float& v3) {
    if constexpr (ALIGNED) {
        const uint2 raw = reinterpret_cast<const uint2*>(base)[idx4];
        const float2 p0 = __half22float2(u32_to_half2(raw.x));
        const float2 p1 = __half22float2(u32_to_half2(raw.y));
        v0 = p0.x;
        v1 = p0.y;
        v2 = p1.x;
        v3 = p1.y;
    } else {
        const __half* p = base + idx4 * 4;
        v0 = __half2float(p[0]);
        v1 = __half2float(p[1]);
        v2 = __half2float(p[2]);
        v3 = __half2float(p[3]);
    }
}

template <bool ALIGNED>
__device__ __forceinline__ void load_f16x4_ro(
    const __half* base, int64_t idx4, float& v0, float& v1, float& v2, float& v3) {
    if constexpr (ALIGNED) {
        const uint2 raw = __ldg(reinterpret_cast<const uint2*>(base) + idx4);
        const float2 p0 = __half22float2(u32_to_half2(raw.x));
        const float2 p1 = __half22float2(u32_to_half2(raw.y));
        v0 = p0.x;
        v1 = p0.y;
        v2 = p1.x;
        v3 = p1.y;
    } else {
        const __half* p = base + idx4 * 4;
        v0 = __half2float(p[0]);
        v1 = __half2float(p[1]);
        v2 = __half2float(p[2]);
        v3 = __half2float(p[3]);
    }
}

template <bool ALIGNED>
__device__ __forceinline__ void load_f16x4_h2(
    const __half* base, int64_t idx4, __half2& h0, __half2& h1) {
    if constexpr (ALIGNED) {
        const uint2 raw = reinterpret_cast<const uint2*>(base)[idx4];
        h0 = u32_to_half2(raw.x);
        h1 = u32_to_half2(raw.y);
    } else {
        const __half* p = base + idx4 * 4;
        const __half_raw r0 = p[0];
        const __half_raw r1 = p[1];
        const __half_raw r2 = p[2];
        const __half_raw r3 = p[3];
        __half2_raw p0, p1;
        p0.x = r0.x; p0.y = r1.x;
        p1.x = r2.x; p1.y = r3.x;
        h0 = __half2(p0);
        h1 = __half2(p1);
    }
}

template <bool ALIGNED>
__device__ __forceinline__ void store_f16x4_h2(
    __half* base, int64_t idx4, __half2 h0, __half2 h1) {
    if constexpr (ALIGNED) {
        uint2 raw;
        raw.x = half2_to_u32(h0);
        raw.y = half2_to_u32(h1);
        reinterpret_cast<uint2*>(base)[idx4] = raw;
    } else {
        __half* p = base + idx4 * 4;
        const __half2_raw r0 = h0;
        const __half2_raw r1 = h1;
        __half_raw t;
        t.x = r0.x; p[0] = __half(t);
        t.x = r0.y; p[1] = __half(t);
        t.x = r1.x; p[2] = __half(t);
        t.x = r1.y; p[3] = __half(t);
    }
}

template <bool ALIGNED>
__device__ __forceinline__ void store_s8x4(
    int8_t* base, int64_t idx4, int8_t q0, int8_t q1, int8_t q2, int8_t q3) {
    if constexpr (ALIGNED) {
        reinterpret_cast<uint32_t*>(base)[idx4] = pack_s8x4(q0, q1, q2, q3);
    } else {
        int8_t* p = base + idx4 * 4;
        p[0] = q0;
        p[1] = q1;
        p[2] = q2;
        p[3] = q3;
    }
}

// Warp-collective DynamicGroup128 quantization: 32 lanes x 4 FP32 values = 128 elements.
// All 32 lanes in the warp MUST execute this together.
template <bool ALIGNED_OUT>
__device__ __forceinline__ void warp_quantize_group128_store(
    float v0,
    float v1,
    float v2,
    float v3,
    int8_t* q_out,
    float* s_out,
    int64_t group_linear_idx,
    int lane) {
    v0 = sanitize_finite_f32(v0);
    v1 = sanitize_finite_f32(v1);
    v2 = sanitize_finite_f32(v2);
    v3 = sanitize_finite_f32(v3);

    const float local_amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    const float amax = warp_reduce_max(local_amax);
    const bool valid = (amax > kMinQuantAmax) && isfinite(amax);
    const float scale = valid ? (amax / 127.0f) : 1.0f;
    const float inv = valid ? (127.0f / amax) : 0.0f;

    if (lane == 0) {
        s_out[group_linear_idx] = scale;
    }
    store_s8x4<ALIGNED_OUT>(
        q_out,
        group_linear_idx * 32 + static_cast<int64_t>(lane),
        quantize_f32_to_s8(v0, inv),
        quantize_f32_to_s8(v1, inv),
        quantize_f32_to_s8(v2, inv),
        quantize_f32_to_s8(v3, inv));
}

// =========================================================================
// Direct in-scope GEMV accumulation macros (zero array-by-reference -> 0 B LMEM)
// =========================================================================
#define W8A8_ACCUM_V16(SA, KC_LOC, BVEC, GSUM, TILE_M_C, TILE_V16_C)          \
    do {                                                                      \
        const int32_t _kc_loc = (KC_LOC);                                     \
        const int4 _bv = (BVEC);                                              \
        _Pragma("unroll")                                                     \
        for (int _m = 0; _m < (TILE_M_C); ++_m) {                             \
            (GSUM)[_m] = dot_dp4a_v16(                                        \
                (SA)[_m * (TILE_V16_C) + _kc_loc], _bv, (GSUM)[_m]);          \
        }                                                                     \
    } while (0)

// Unpack 16 signed int8 weights in 2 halves (8 weights = 4 __half2 at a time -> 4 regs peak)
// and accumulate via full-speed SM75 __hfma2 against FP16 uint4 SMEM s_a.
#define W8A16_ACCUM_V16_H2(SA, KC_LOC, BVEC, HACC, TILE_M_C, TILE_U4_C)       \
    do {                                                                      \
        const int32_t _u4_base = (KC_LOC) * 2;                                \
        const int4 _bv = (BVEC);                                              \
        {                                                                     \
            __half2 _w0, _w1, _w2, _w3;                                       \
            unpack_s8x4_to_h2x2(_bv.x, _w0, _w1);                             \
            unpack_s8x4_to_h2x2(_bv.y, _w2, _w3);                             \
            _Pragma("unroll")                                                 \
            for (int _m = 0; _m < (TILE_M_C); ++_m) {                         \
                const uint4 _av = (SA)[_m * (TILE_U4_C) + _u4_base + 0];      \
                __half2 _h = (HACC)[_m];                                      \
                _h = __hfma2(u32_to_half2(_av.x), _w0, _h);                   \
                _h = __hfma2(u32_to_half2(_av.y), _w1, _h);                   \
                _h = __hfma2(u32_to_half2(_av.z), _w2, _h);                   \
                _h = __hfma2(u32_to_half2(_av.w), _w3, _h);                   \
                (HACC)[_m] = _h;                                              \
            }                                                                 \
        }                                                                     \
        {                                                                     \
            __half2 _w4, _w5, _w6, _w7;                                       \
            unpack_s8x4_to_h2x2(_bv.z, _w4, _w5);                             \
            unpack_s8x4_to_h2x2(_bv.w, _w6, _w7);                             \
            _Pragma("unroll")                                                 \
            for (int _m = 0; _m < (TILE_M_C); ++_m) {                         \
                const uint4 _av = (SA)[_m * (TILE_U4_C) + _u4_base + 1];      \
                __half2 _h = (HACC)[_m];                                      \
                _h = __hfma2(u32_to_half2(_av.x), _w4, _h);                   \
                _h = __hfma2(u32_to_half2(_av.y), _w5, _h);                   \
                _h = __hfma2(u32_to_half2(_av.z), _w6, _h);                   \
                _h = __hfma2(u32_to_half2(_av.w), _w7, _h);                   \
                (HACC)[_m] = _h;                                              \
            }                                                                 \
        }                                                                     \
    } while (0)

#define W8A16_FLUSH_H2_TO_F32(HACC, GSUM, TILE_M_C, ZERO_H2)                  \
    do {                                                                      \
        _Pragma("unroll")                                                     \
        for (int _m = 0; _m < (TILE_M_C); ++_m) {                             \
            const float2 _f = __half22float2((HACC)[_m]);                     \
            (GSUM)[_m] += _f.x + _f.y;                                        \
            (HACC)[_m] = (ZERO_H2);                                           \
        }                                                                     \
    } while (0)

// =========================================================================
// 1. Turbo SM75 Native INT8 __dp4a W8A8 Group128 Skinny-GEMV (480-530 GB/s)
//    5-tier geometry tuned for Tesla T10 (56 SMs, 64 KB SMEM/SM):
//      - Tier 0 SmallK (K <= 256):       WARPS_K=1 (0 idle warps, 0 SMEM red)
//      - Tier 1 SmallN (N <= 2048):      8 cols/CTA x 8w (N<=1024) or 4w (1024<N<=2048)
//      - Tier 2 MedN16 (2048 < N <= 6144): 16 cols/CTA x 4w split-K (256 CTAs @ N=4096)
//      - Tier 3 Persist32 (6144 < N < 14336): 32 cols/CTA, 4w x 8c x 4kl, WARPS_K=1
//      - Tier 4 Persist64 (N >= 14336):  Persistent 64 cols/CTA (<=336 CTAs),
//                                        4w x 16c x 2kl, WARPS_K=1, 100% coalesced s_bs[64]
// =========================================================================

// 1a. W8A8 SmallK (K <= 256 -> 1..2 groups): WARPS_K=1, zero idle warps, zero SMEM red.
template <int TILE_M, int WARPS_N, int THREADS, int MIN_CTAS>
__global__ __launch_bounds__(THREADS, MIN_CTAS)
void int8_gemv_w8a8_small_k_kernel(
    const int4* a_v4,
    const float* a_scale,
    const int4* b_flat_v4,
    const float* b_scale,
    __half* c_fp16,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t bs_is_humming_layout) {
    constexpr int kThreads = THREADS;
    constexpr int kColsPerCta = WARPS_N * 8;
    constexpr int kMaxGroups = 2;
    constexpr int kMaxV16 = kMaxGroups * 8; // 16 int4 per row (<= 2 KB SMEM)

    __shared__ int4 s_a[TILE_M * kMaxV16];
    __shared__ float s_as[TILE_M * kMaxGroups];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int lane_n = lane & 7;
    const int lane_k = lane >> 3;

    const int64_t N64 = static_cast<int64_t>(N);
    const int32_t k_chunks = K >> 4;
    const int32_t num_groups = K >> 7; // 1 or 2
    const int32_t num_n_tiles = (N + kColsPerCta - 1) / kColsPerCta;
    const int4 zero4 = make_int4(0, 0, 0, 0);

    for (int32_t m_base = static_cast<int32_t>(blockIdx.y) * TILE_M;
         m_base < M;
         m_base += static_cast<int32_t>(gridDim.y) * TILE_M) {
        const int32_t rem = M - m_base;
        const int32_t m_chunk = (rem < TILE_M) ? rem : TILE_M;

        const int32_t total_slots = TILE_M * kMaxV16;
        for (int32_t idx = tid; idx < total_slots; idx += kThreads) {
            const int32_t lm = idx >> 4;
            const int32_t j = idx & 15;
            if (j < k_chunks) {
                const int32_t m_src = (lm < m_chunk) ? (m_base + lm) : m_base;
                s_a[idx] = __ldg(a_v4 + static_cast<int64_t>(m_src) * k_chunks + j);
            }
        }
        for (int32_t idx = tid; idx < TILE_M * kMaxGroups; idx += kThreads) {
            const int32_t lm = idx >> 1;
            const int32_t lg = idx & 1;
            if (lg < num_groups) {
                const int32_t m_src = (lm < m_chunk) ? (m_base + lm) : m_base;
                s_as[idx] = __ldg(a_scale + static_cast<int64_t>(m_src) * num_groups + lg);
            }
        }
        __syncthreads();

        for (int32_t tile_n = static_cast<int32_t>(blockIdx.x);
             tile_n < num_n_tiles;
             tile_n += static_cast<int32_t>(gridDim.x)) {
            const int32_t n = tile_n * kColsPerCta + warp * 8 + lane_n;
            const bool n_valid = (n < N);
            const int32_t n_bs = n_valid ? map_bscale_n(n, bs_is_humming_layout) : 0;

            float acc[TILE_M];
#pragma unroll
            for (int m = 0; m < TILE_M; ++m) {
                acc[m] = 0.0f;
            }

            const int4* b_ptr = b_flat_v4 + static_cast<int64_t>(lane_k) * N64 + n;
            const int64_t stride4 = N64 << 2;

            // Group 0
            int4 b0 = n_valid ? __ldg(b_ptr) : zero4;
            b_ptr += stride4;
            int4 b1 = n_valid ? __ldg(b_ptr) : zero4;
            b_ptr += stride4;
            const float b_sc0 = (lane_k == 0 && n_valid) ? __ldg(b_scale + n_bs) : 0.0f;

            // Prefetch group 1 while computing group 0
            int4 b2 = zero4;
            int4 b3 = zero4;
            float b_sc1 = 0.0f;
            if (num_groups > 1) {
                if (n_valid) {
                    b2 = __ldg(b_ptr);
                    b3 = __ldg(b_ptr + stride4);
                }
                if (lane_k == 0 && n_valid) {
                    b_sc1 = __ldg(b_scale + N64 + n_bs);
                }
            }

            int32_t gsum[TILE_M];
#pragma unroll
            for (int m = 0; m < TILE_M; ++m) {
                gsum[m] = 0;
            }
            W8A8_ACCUM_V16(s_a, lane_k, b0, gsum, TILE_M, kMaxV16);
            W8A8_ACCUM_V16(s_a, lane_k + 4, b1, gsum, TILE_M, kMaxV16);
#pragma unroll
            for (int m = 0; m < TILE_M; ++m) {
                int32_t s = gsum[m];
                s += __shfl_xor_sync(0xffffffffu, s, 16);
                s += __shfl_xor_sync(0xffffffffu, s, 8);
                if (lane_k == 0) {
                    acc[m] = static_cast<float>(s) * (s_as[m * kMaxGroups + 0] * b_sc0);
                }
            }

            if (num_groups > 1) {
#pragma unroll
                for (int m = 0; m < TILE_M; ++m) {
                    gsum[m] = 0;
                }
                W8A8_ACCUM_V16(s_a, 8 + lane_k, b2, gsum, TILE_M, kMaxV16);
                W8A8_ACCUM_V16(s_a, 12 + lane_k, b3, gsum, TILE_M, kMaxV16);
#pragma unroll
                for (int m = 0; m < TILE_M; ++m) {
                    int32_t s = gsum[m];
                    s += __shfl_xor_sync(0xffffffffu, s, 16);
                    s += __shfl_xor_sync(0xffffffffu, s, 8);
                    if (lane_k == 0) {
                        acc[m] = fmaf(
                            static_cast<float>(s),
                            s_as[m * kMaxGroups + 1] * b_sc1,
                            acc[m]);
                    }
                }
            }

            if (lane_k == 0 && n_valid) {
#pragma unroll
                for (int m = 0; m < TILE_M; ++m) {
                    if (m < m_chunk) {
                        c_fp16[static_cast<int64_t>(m_base + m) * N64 + n] = __float2half_rn(acc[m]);
                    }
                }
            }
        }
        if (m_base + static_cast<int32_t>(gridDim.y) * TILE_M < M) {
            __syncthreads();
        }
    }
}

// 1b. W8A8 SmallN (N <= 2048, K > 256): 8 cols/CTA x WARPS_K (8w for N<=1024, 4w for 1024<N<=2048).
// Resident s_a up to K=2048 for TILE_M<=4 (<= 8 KB SMEM -> 6-8 CTAs/SM), cross-group 2-deep prefetch.
template <int TILE_M, int WARPS_K, int THREADS, int MIN_CTAS>
__global__ __launch_bounds__(THREADS, MIN_CTAS)
void int8_gemv_w8a8_small_n_kernel(
    const int4* a_v4,
    const float* a_scale,
    const int4* b_flat_v4,
    const float* b_scale,
    __half* c_fp16,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t bs_is_humming_layout) {
    constexpr int kThreads = THREADS;
    constexpr int kTileGroups = (TILE_M <= 4) ? 16 : 8; // <= 8 KB SMEM for all TILE_M
    constexpr int kTileV16 = kTileGroups * 8;
    constexpr int kV16Shift = ctz_pow2(kTileV16);
    constexpr int kV16Mask = kTileV16 - 1;
    constexpr int kGrpShift = ctz_pow2(kTileGroups);
    constexpr int kGrpMask = kTileGroups - 1;

    __shared__ int4 s_a[TILE_M * kTileV16];
    __shared__ float s_as[TILE_M * kTileGroups];
    static_assert(
        sizeof(s_a) >= static_cast<size_t>(WARPS_K) * TILE_M * 8 * sizeof(float),
        "s_a must fit reduction buffer");

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int lane_n = lane & 7;
    const int lane_k = lane >> 3;

    const int32_t n = static_cast<int32_t>(blockIdx.x) * 8 + lane_n;
    const bool n_valid = (n < N);
    const int32_t n_bs = n_valid ? map_bscale_n(n, bs_is_humming_layout) : 0;
    const int64_t N64 = static_cast<int64_t>(N);
    const int64_t stride4 = N64 << 2;
    const int64_t stride_w = static_cast<int64_t>(WARPS_K * 8) * N64;
    const int32_t k_chunks = K >> 4;
    const int32_t num_groups = K >> 7;
    const int4 zero4 = make_int4(0, 0, 0, 0);

    for (int32_t m_base = static_cast<int32_t>(blockIdx.y) * TILE_M;
         m_base < M;
         m_base += static_cast<int32_t>(gridDim.y) * TILE_M) {
        const int32_t rem = M - m_base;
        const int32_t m_chunk = (rem < TILE_M) ? rem : TILE_M;

        float acc[TILE_M];
#pragma unroll
        for (int m = 0; m < TILE_M; ++m) {
            acc[m] = 0.0f;
        }

        for (int32_t g_tile = 0; g_tile < num_groups; g_tile += kTileGroups) {
            const int32_t g_rem = num_groups - g_tile;
            const int32_t g_tile_cnt = (g_rem < kTileGroups) ? g_rem : kTileGroups;
            const int32_t kc_tile_cnt = g_tile_cnt << 3;

            const int32_t total_slots = TILE_M * kTileV16;
            for (int32_t idx = tid; idx < total_slots; idx += kThreads) {
                const int32_t lm = idx >> kV16Shift;
                const int32_t j = idx & kV16Mask;
                if (j < kc_tile_cnt) {
                    const int32_t m_src = (lm < m_chunk) ? (m_base + lm) : m_base;
                    s_a[idx] = __ldg(
                        a_v4 + static_cast<int64_t>(m_src) * k_chunks + (g_tile * 8 + j));
                }
            }
            for (int32_t idx = tid; idx < TILE_M * kTileGroups; idx += kThreads) {
                const int32_t lm = idx >> kGrpShift;
                const int32_t lg = idx & kGrpMask;
                if (lg < g_tile_cnt) {
                    const int32_t m_src = (lm < m_chunk) ? (m_base + lm) : m_base;
                    s_as[idx] = __ldg(
                        a_scale + static_cast<int64_t>(m_src) * num_groups + (g_tile + lg));
                }
            }
            __syncthreads();

            if (warp < g_tile_cnt) {
                const int4* b_ptr =
                    b_flat_v4 + static_cast<int64_t>((g_tile + warp) * 8 + lane_k) * N64 + n;
                int4 b_lo = n_valid ? __ldg(b_ptr) : zero4;
                int4 b_hi = n_valid ? __ldg(b_ptr + stride4) : zero4;
                float b_sc = (lane_k == 0 && n_valid)
                    ? __ldg(b_scale + static_cast<int64_t>(g_tile + warp) * N64 + n_bs)
                    : 0.0f;

                for (int32_t lg = warp; lg < g_tile_cnt; lg += WARPS_K) {
                    const bool has_next = (lg + WARPS_K < g_tile_cnt);
                    const int4* b_next_ptr = b_ptr + stride_w;

                    int32_t gsum[TILE_M];
#pragma unroll
                    for (int m = 0; m < TILE_M; ++m) {
                        gsum[m] = 0;
                    }
                    W8A8_ACCUM_V16(s_a, lg * 8 + lane_k, b_lo, gsum, TILE_M, kTileV16);
                    if (has_next && n_valid) {
                        b_lo = __ldg(b_next_ptr);
                    }
                    W8A8_ACCUM_V16(s_a, lg * 8 + lane_k + 4, b_hi, gsum, TILE_M, kTileV16);
                    float b_sc_nxt = 0.0f;
                    if (has_next) {
                        if (n_valid) {
                            b_hi = __ldg(b_next_ptr + stride4);
                        }
                        if (lane_k == 0 && n_valid) {
                            b_sc_nxt = __ldg(
                                b_scale + static_cast<int64_t>(g_tile + lg + WARPS_K) * N64 + n_bs);
                        }
                    }

#pragma unroll
                    for (int m = 0; m < TILE_M; ++m) {
                        int32_t s = gsum[m];
                        s += __shfl_xor_sync(0xffffffffu, s, 16);
                        s += __shfl_xor_sync(0xffffffffu, s, 8);
                        if (lane_k == 0) {
                            acc[m] = fmaf(
                                static_cast<float>(s),
                                s_as[m * kTileGroups + lg] * b_sc,
                                acc[m]);
                        }
                    }
                    b_ptr = b_next_ptr;
                    b_sc = b_sc_nxt;
                }
            }
            __syncthreads();
        }

        float* s_red = reinterpret_cast<float*>(s_a);
        if (lane_k == 0) {
#pragma unroll
            for (int m = 0; m < TILE_M; ++m) {
                s_red[(warp * TILE_M + m) * 8 + lane_n] = acc[m];
            }
        }
        __syncthreads();

        if (tid < TILE_M * 8) {
            const int32_t lm = tid >> 3;
            const int32_t ln = tid & 7;
            const int32_t out_n = static_cast<int32_t>(blockIdx.x) * 8 + ln;
            if (lm < m_chunk && out_n < N) {
                const int32_t base = lm * 8 + ln;
                const int32_t ws = TILE_M * 8;
                float sum = (s_red[0 * ws + base] + s_red[1 * ws + base]) +
                            (s_red[2 * ws + base] + s_red[3 * ws + base]);
                if constexpr (WARPS_K == 8) {
                    sum += (s_red[4 * ws + base] + s_red[5 * ws + base]) +
                           (s_red[6 * ws + base] + s_red[7 * ws + base]);
                }
                c_fp16[static_cast<int64_t>(m_base + lm) * N64 + out_n] = __float2half_rn(sum);
            }
        }
        if (m_base + static_cast<int32_t>(gridDim.y) * TILE_M < M) {
            __syncthreads();
        }
    }
}

// 1c. W8A8 MedN16 (2048 < N <= 6144, K > 256): 16 cols/CTA x 4 warps split-K (each warp = 16c x 2kl).
// N=4096 -> 256 CTAs (1 single wave on T10), <= 10.5 KB SMEM (6 CTAs/SM), coalesced LDG.E.128 s_bs[64],
// 1 shuffle/group, 2-deep cross-group prefetch.
template <int TILE_M>
__global__ __launch_bounds__(kGemvThreads, 4)
void int8_gemv_w8a8_med16_kernel(
    const int4* a_v4,
    const float* a_scale,
    const int4* b_flat_v4,
    const float* b_scale,
    __half* c_fp16,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t bs_is_humming_layout,
    int32_t bs_aligned_16) {
    constexpr int kTileGroups = (TILE_M <= 2) ? 16 : 8; // total SMEM <= 10.5 KB -> 6 CTAs/SM
    constexpr int kTileV16 = kTileGroups * 8;
    constexpr int kV16Shift = ctz_pow2(kTileV16);
    constexpr int kV16Mask = kTileV16 - 1;
    constexpr int kGrpShift = ctz_pow2(kTileGroups);
    constexpr int kGrpMask = kTileGroups - 1;

    __shared__ int4 s_a[TILE_M * kTileV16];
    __shared__ float s_as[TILE_M * kTileGroups];
    __shared__ __align__(16) float s_bs[kTileGroups][64];
    static_assert(
        sizeof(s_a) >= static_cast<size_t>(kGemvWarps) * TILE_M * 16 * sizeof(float),
        "s_a must fit reduction buffer");

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int lane_n = lane & 15;
    const int lane_k = lane >> 4; // 0 or 1

    const int32_t n_tile_base = static_cast<int32_t>(blockIdx.x) * 16;
    const int32_t n_block64 = n_tile_base & ~static_cast<int32_t>(63);
    const int32_t local_n = (n_tile_base & 63) + lane_n; // 0..63
    const int32_t local_bs_idx = (bs_is_humming_layout != 0)
        ? (((local_n & 7) << 3) | ((local_n >> 3) & 7))
        : local_n;
    const int32_t n = n_tile_base + lane_n;
    const bool n_valid = (n < N);
    const bool full_bs_tile = (bs_aligned_16 != 0) && (n_block64 + 64 <= N) && ((N & 3) == 0);

    const int64_t N64 = static_cast<int64_t>(N);
    const int64_t stride2 = N64 << 1;
    const int64_t stride_w = static_cast<int64_t>(kGemvWarps * 8) * N64;
    const int32_t k_chunks = K >> 4;
    const int32_t num_groups = K >> 7;
    const int4 zero4 = make_int4(0, 0, 0, 0);

    for (int32_t m_base = static_cast<int32_t>(blockIdx.y) * TILE_M;
         m_base < M;
         m_base += static_cast<int32_t>(gridDim.y) * TILE_M) {
        const int32_t rem = M - m_base;
        const int32_t m_chunk = (rem < TILE_M) ? rem : TILE_M;

        float acc[TILE_M];
#pragma unroll
        for (int m = 0; m < TILE_M; ++m) {
            acc[m] = 0.0f;
        }

        for (int32_t g_tile = 0; g_tile < num_groups; g_tile += kTileGroups) {
            const int32_t g_rem = num_groups - g_tile;
            const int32_t g_tile_cnt = (g_rem < kTileGroups) ? g_rem : kTileGroups;
            const int32_t kc_tile_cnt = g_tile_cnt << 3;

            const int32_t total_slots = TILE_M * kTileV16;
            for (int32_t idx = tid; idx < total_slots; idx += kGemvThreads) {
                const int32_t lm = idx >> kV16Shift;
                const int32_t j = idx & kV16Mask;
                if (j < kc_tile_cnt) {
                    const int32_t m_src = (lm < m_chunk) ? (m_base + lm) : m_base;
                    s_a[idx] = __ldg(
                        a_v4 + static_cast<int64_t>(m_src) * k_chunks + (g_tile * 8 + j));
                }
            }
            for (int32_t idx = tid; idx < TILE_M * kTileGroups; idx += kGemvThreads) {
                const int32_t lm = idx >> kGrpShift;
                const int32_t lg = idx & kGrpMask;
                if (lg < g_tile_cnt) {
                    const int32_t m_src = (lm < m_chunk) ? (m_base + lm) : m_base;
                    s_as[idx] = __ldg(
                        a_scale + static_cast<int64_t>(m_src) * num_groups + (g_tile + lg));
                }
            }
            if (full_bs_tile) {
                const int32_t total_f4 = g_tile_cnt << 4;
                for (int32_t idx = tid; idx < total_f4; idx += kGemvThreads) {
                    const int32_t lg = idx >> 4;
                    const int32_t c4 = idx & 15;
                    reinterpret_cast<float4*>(s_bs[lg])[c4] = __ldg(
                        reinterpret_cast<const float4*>(
                            b_scale + static_cast<int64_t>(g_tile + lg) * N64 + n_block64) + c4);
                }
            } else {
                const int32_t total_f = g_tile_cnt << 6;
                for (int32_t idx = tid; idx < total_f; idx += kGemvThreads) {
                    const int32_t lg = idx >> 6;
                    const int32_t c = idx & 63;
                    const int32_t col = n_block64 + c;
                    s_bs[lg][c] = (col < N)
                        ? __ldg(b_scale + static_cast<int64_t>(g_tile + lg) * N64 + col)
                        : 0.0f;
                }
            }
            __syncthreads();

            if (warp < g_tile_cnt) {
                const int4* b_grp =
                    b_flat_v4 + static_cast<int64_t>((g_tile + warp) * 8 + lane_k) * N64 + n;
                int4 b0 = n_valid ? __ldg(b_grp) : zero4;
                int4 b1 = n_valid ? __ldg(b_grp + stride2) : zero4;

                for (int32_t lg = warp; lg < g_tile_cnt; lg += kGemvWarps) {
                    const bool has_next = (lg + kGemvWarps < g_tile_cnt);
                    const int4* b_next_grp = b_grp + stride_w;
                    const int32_t kc0 = lg * 8 + lane_k;

                    int32_t gsum[TILE_M];
#pragma unroll
                    for (int m = 0; m < TILE_M; ++m) {
                        gsum[m] = 0;
                    }

                    int4 b2 = n_valid ? __ldg(b_grp + 2 * stride2) : zero4;
                    W8A8_ACCUM_V16(s_a, kc0 + 0, b0, gsum, TILE_M, kTileV16);

                    b0 = n_valid ? __ldg(b_grp + 3 * stride2) : zero4;
                    W8A8_ACCUM_V16(s_a, kc0 + 2, b1, gsum, TILE_M, kTileV16);

                    b1 = (has_next && n_valid) ? __ldg(b_next_grp) : zero4;
                    W8A8_ACCUM_V16(s_a, kc0 + 4, b2, gsum, TILE_M, kTileV16);

                    b2 = (has_next && n_valid) ? __ldg(b_next_grp + stride2) : zero4;
                    W8A8_ACCUM_V16(s_a, kc0 + 6, b0, gsum, TILE_M, kTileV16);

                    const float b_sc = (lane_k == 0) ? s_bs[lg][local_bs_idx] : 0.0f;
#pragma unroll
                    for (int m = 0; m < TILE_M; ++m) {
                        int32_t s = gsum[m];
                        s += __shfl_xor_sync(0xffffffffu, s, 16);
                        if (lane_k == 0) {
                            acc[m] = fmaf(
                                static_cast<float>(s),
                                s_as[m * kTileGroups + lg] * b_sc,
                                acc[m]);
                        }
                    }

                    b0 = b1;
                    b1 = b2;
                    b_grp = b_next_grp;
                }
            }
            __syncthreads();
        }

        float* s_red = reinterpret_cast<float*>(s_a);
        if (lane_k == 0) {
#pragma unroll
            for (int m = 0; m < TILE_M; ++m) {
                s_red[(warp * TILE_M + m) * 16 + lane_n] = acc[m];
            }
        }
        __syncthreads();

        const int32_t total_out = TILE_M * 16;
        const int32_t ws = TILE_M * 16;
        for (int32_t idx = tid; idx < total_out; idx += kGemvThreads) {
            const int32_t lm = idx >> 4;
            const int32_t ln = idx & 15;
            const int32_t out_n = static_cast<int32_t>(blockIdx.x) * 16 + ln;
            if (lm < m_chunk && out_n < N) {
                const float sum = (s_red[0 * ws + idx] + s_red[1 * ws + idx]) +
                                  (s_red[2 * ws + idx] + s_red[3 * ws + idx]);
                c_fp16[static_cast<int64_t>(m_base + lm) * N64 + out_n] = __float2half_rn(sum);
            }
        }
        if (m_base + static_cast<int32_t>(gridDim.y) * TILE_M < M) {
            __syncthreads();
        }
    }
}

// 1d. W8A8 Persist32 (6144 < N < 14336, K > 256): Persistent 32 cols/CTA, 4w x 8c x 4kl, WARPS_K=1.
// Zero SMEM reduction, <= 10.5 KB SMEM (6 CTAs/SM), 100% coalesced LDG.E.128 s_bs[64]!
template <int TILE_M>
__global__ __launch_bounds__(kGemvThreads, 4)
void int8_gemv_w8a8_persist32_kernel(
    const int4* a_v4,
    const float* a_scale,
    const int4* b_flat_v4,
    const float* b_scale,
    __half* c_fp16,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t bs_is_humming_layout,
    int32_t bs_aligned_16) {
    constexpr int kTileGroups = (TILE_M <= 2) ? 16 : 8; // total SMEM <= 10.5 KB -> 6 CTAs/SM
    constexpr int kTileV16 = kTileGroups * 8;
    constexpr int kV16Shift = ctz_pow2(kTileV16);
    constexpr int kV16Mask = kTileV16 - 1;
    constexpr int kGrpShift = ctz_pow2(kTileGroups);
    constexpr int kGrpMask = kTileGroups - 1;

    __shared__ int4 s_a[TILE_M * kTileV16];
    __shared__ float s_as[TILE_M * kTileGroups];
    __shared__ __align__(16) float s_bs[kTileGroups][64];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int lane_n = lane & 7;
    const int lane_k = lane >> 3;
    const int32_t lane_in_tile = warp * 8 + lane_n; // 0..31

    const int64_t N64 = static_cast<int64_t>(N);
    const int64_t stride4 = N64 << 2;
    const int32_t k_chunks = K >> 4;
    const int32_t num_groups = K >> 7;
    const int32_t num_n_tiles = (N + 31) / 32;
    const bool a_resident = (num_groups <= kTileGroups);
    const int4 zero4 = make_int4(0, 0, 0, 0);

    for (int32_t m_base = static_cast<int32_t>(blockIdx.y) * TILE_M;
         m_base < M;
         m_base += static_cast<int32_t>(gridDim.y) * TILE_M) {
        const int32_t rem = M - m_base;
        const int32_t m_chunk = (rem < TILE_M) ? rem : TILE_M;

        if (a_resident) {
            const int32_t kc_cnt = num_groups << 3;
            const int32_t total_slots = TILE_M * kTileV16;
            for (int32_t idx = tid; idx < total_slots; idx += kGemvThreads) {
                const int32_t lm = idx >> kV16Shift;
                const int32_t j = idx & kV16Mask;
                if (j < kc_cnt) {
                    const int32_t m_src = (lm < m_chunk) ? (m_base + lm) : m_base;
                    s_a[idx] = __ldg(a_v4 + static_cast<int64_t>(m_src) * k_chunks + j);
                }
            }
            for (int32_t idx = tid; idx < TILE_M * kTileGroups; idx += kGemvThreads) {
                const int32_t lm = idx >> kGrpShift;
                const int32_t lg = idx & kGrpMask;
                if (lg < num_groups) {
                    const int32_t m_src = (lm < m_chunk) ? (m_base + lm) : m_base;
                    s_as[idx] = __ldg(a_scale + static_cast<int64_t>(m_src) * num_groups + lg);
                }
            }
            __syncthreads();
        }

        for (int32_t tile_n = static_cast<int32_t>(blockIdx.x);
             tile_n < num_n_tiles;
             tile_n += static_cast<int32_t>(gridDim.x)) {
            const int32_t n_tile_base = tile_n * 32;
            const int32_t n_block64 = n_tile_base & ~static_cast<int32_t>(63);
            const int32_t local_n = (n_tile_base & 63) + lane_in_tile; // 0..63
            const int32_t local_bs_idx = (bs_is_humming_layout != 0)
                ? (((local_n & 7) << 3) | ((local_n >> 3) & 7))
                : local_n;
            const int32_t n = n_tile_base + lane_in_tile;
            const bool n_valid = (n < N);
            const bool full_bs_tile = (bs_aligned_16 != 0) && (n_block64 + 64 <= N) && ((N & 3) == 0);

            float acc[TILE_M];
#pragma unroll
            for (int m = 0; m < TILE_M; ++m) {
                acc[m] = 0.0f;
            }

            for (int32_t g_tile = 0; g_tile < num_groups; g_tile += kTileGroups) {
                const int32_t g_rem = num_groups - g_tile;
                const int32_t g_tile_cnt = (g_rem < kTileGroups) ? g_rem : kTileGroups;

                if (!a_resident) {
                    const int32_t kc_tile_cnt = g_tile_cnt << 3;
                    const int32_t total_slots = TILE_M * kTileV16;
                    for (int32_t idx = tid; idx < total_slots; idx += kGemvThreads) {
                        const int32_t lm = idx >> kV16Shift;
                        const int32_t j = idx & kV16Mask;
                        if (j < kc_tile_cnt) {
                            const int32_t m_src = (lm < m_chunk) ? (m_base + lm) : m_base;
                            s_a[idx] = __ldg(
                                a_v4 + static_cast<int64_t>(m_src) * k_chunks + (g_tile * 8 + j));
                        }
                    }
                    for (int32_t idx = tid; idx < TILE_M * kTileGroups; idx += kGemvThreads) {
                        const int32_t lm = idx >> kGrpShift;
                        const int32_t lg = idx & kGrpMask;
                        if (lg < g_tile_cnt) {
                            const int32_t m_src = (lm < m_chunk) ? (m_base + lm) : m_base;
                            s_as[idx] = __ldg(
                                a_scale + static_cast<int64_t>(m_src) * num_groups + (g_tile + lg));
                        }
                    }
                }

                if (full_bs_tile) {
                    const int32_t total_f4 = g_tile_cnt << 4;
                    for (int32_t idx = tid; idx < total_f4; idx += kGemvThreads) {
                        const int32_t lg = idx >> 4;
                        const int32_t c4 = idx & 15;
                        reinterpret_cast<float4*>(s_bs[lg])[c4] = __ldg(
                            reinterpret_cast<const float4*>(
                                b_scale + static_cast<int64_t>(g_tile + lg) * N64 + n_block64) + c4);
                    }
                } else {
                    const int32_t total_f = g_tile_cnt << 6;
                    for (int32_t idx = tid; idx < total_f; idx += kGemvThreads) {
                        const int32_t lg = idx >> 6;
                        const int32_t c = idx & 63;
                        const int32_t col = n_block64 + c;
                        s_bs[lg][c] = (col < N)
                            ? __ldg(b_scale + static_cast<int64_t>(g_tile + lg) * N64 + col)
                            : 0.0f;
                    }
                }
                __syncthreads();

                const int4* b_ptr =
                    b_flat_v4 + static_cast<int64_t>(g_tile * 8 + lane_k) * N64 + n;
                int4 b0 = n_valid ? __ldg(b_ptr) : zero4;
                b_ptr += stride4;
                int4 b1 = n_valid ? __ldg(b_ptr) : zero4;
                b_ptr += stride4;

                for (int32_t lg = 0; lg < g_tile_cnt; ++lg) {
                    const bool has_next = (lg + 1 < g_tile_cnt);
                    int32_t gsum[TILE_M];
#pragma unroll
                    for (int m = 0; m < TILE_M; ++m) {
                        gsum[m] = 0;
                    }
                    int4 b2 = (has_next && n_valid) ? __ldg(b_ptr) : zero4;
                    b_ptr += stride4;
                    W8A8_ACCUM_V16(s_a, lg * 8 + lane_k, b0, gsum, TILE_M, kTileV16);

                    b0 = (has_next && n_valid) ? __ldg(b_ptr) : zero4;
                    b_ptr += stride4;
                    W8A8_ACCUM_V16(s_a, lg * 8 + lane_k + 4, b1, gsum, TILE_M, kTileV16);

                    const float b_sc = (lane_k == 0) ? s_bs[lg][local_bs_idx] : 0.0f;
#pragma unroll
                    for (int m = 0; m < TILE_M; ++m) {
                        int32_t s = gsum[m];
                        s += __shfl_xor_sync(0xffffffffu, s, 16);
                        s += __shfl_xor_sync(0xffffffffu, s, 8);
                        if (lane_k == 0) {
                            acc[m] = fmaf(
                                static_cast<float>(s),
                                s_as[m * kTileGroups + lg] * b_sc,
                                acc[m]);
                        }
                    }
                    b1 = b0;
                    b0 = b2;
                }
                __syncthreads();
            }

            if (lane_k == 0 && n_valid) {
#pragma unroll
                for (int m = 0; m < TILE_M; ++m) {
                    if (m < m_chunk) {
                        c_fp16[static_cast<int64_t>(m_base + m) * N64 + n] = __float2half_rn(acc[m]);
                    }
                }
            }
        }
        if (m_base + static_cast<int32_t>(gridDim.y) * TILE_M < M) {
            __syncthreads();
        }
    }
}

// 1e. W8A8 Persist64 (N >= 14336, e.g. lm_head N=62080): Persistent 64 cols/CTA (<= 336 CTAs),
//     4 warps x 16 cols x 2 k-lanes (WARPS_K=1, zero SMEM red), 100% coalesced LDG.E.128 s_bs[64],
//     <= 10.5 KB SMEM (6 CTAs/SM -> all 336 CTAs resident in 1 wave!), 2-deep cross-group prefetch!
template <int TILE_M>
__global__ __launch_bounds__(kGemvThreads, 4)
void int8_gemv_w8a8_persist64_kernel(
    const int4* a_v4,
    const float* a_scale,
    const int4* b_flat_v4,
    const float* b_scale,
    __half* c_fp16,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t bs_is_humming_layout,
    int32_t bs_aligned_16) {
    constexpr int kTileGroups = (TILE_M <= 2) ? 16 : 8; // total SMEM <= 10.5 KB -> 6 CTAs/SM!
    constexpr int kTileV16 = kTileGroups * 8;
    constexpr int kV16Shift = ctz_pow2(kTileV16);
    constexpr int kV16Mask = kTileV16 - 1;
    constexpr int kGrpShift = ctz_pow2(kTileGroups);
    constexpr int kGrpMask = kTileGroups - 1;

    __shared__ int4 s_a[TILE_M * kTileV16];
    __shared__ float s_as[TILE_M * kTileGroups];
    __shared__ __align__(16) float s_bs[kTileGroups][64];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;    // 0..3
    const int lane = tid & 31;    // 0..31
    const int lane_n = lane & 15; // 0..15
    const int lane_k = lane >> 4; // 0..1
    const int32_t local_n = (warp << 4) | lane_n; // 0..63
    const int32_t local_bs_idx = (bs_is_humming_layout != 0)
        ? (((local_n & 7) << 3) | ((local_n >> 3) & 7))
        : local_n;

    const int64_t N64 = static_cast<int64_t>(N);
    const int64_t stride2 = N64 << 1;
    const int32_t k_chunks = K >> 4;
    const int32_t num_groups = K >> 7;
    const int32_t num_n_tiles = (N + 63) / 64;
    const bool a_resident = (num_groups <= kTileGroups);
    const int4 zero4 = make_int4(0, 0, 0, 0);

    for (int32_t m_base = static_cast<int32_t>(blockIdx.y) * TILE_M;
         m_base < M;
         m_base += static_cast<int32_t>(gridDim.y) * TILE_M) {
        const int32_t rem = M - m_base;
        const int32_t m_chunk = (rem < TILE_M) ? rem : TILE_M;

        if (a_resident) {
            const int32_t kc_cnt = num_groups << 3;
            const int32_t total_slots = TILE_M * kTileV16;
            for (int32_t idx = tid; idx < total_slots; idx += kGemvThreads) {
                const int32_t lm = idx >> kV16Shift;
                const int32_t j = idx & kV16Mask;
                if (j < kc_cnt) {
                    const int32_t m_src = (lm < m_chunk) ? (m_base + lm) : m_base;
                    s_a[idx] = __ldg(a_v4 + static_cast<int64_t>(m_src) * k_chunks + j);
                }
            }
            for (int32_t idx = tid; idx < TILE_M * kTileGroups; idx += kGemvThreads) {
                const int32_t lm = idx >> kGrpShift;
                const int32_t lg = idx & kGrpMask;
                if (lg < num_groups) {
                    const int32_t m_src = (lm < m_chunk) ? (m_base + lm) : m_base;
                    s_as[idx] = __ldg(a_scale + static_cast<int64_t>(m_src) * num_groups + lg);
                }
            }
            __syncthreads();
        }

        for (int32_t tile_n = static_cast<int32_t>(blockIdx.x);
             tile_n < num_n_tiles;
             tile_n += static_cast<int32_t>(gridDim.x)) {
            const int32_t n_tile_base = tile_n * 64;
            const int32_t n = n_tile_base + local_n;
            const bool n_valid = (n < N);
            const bool full_bs_tile = (bs_aligned_16 != 0) && (n_tile_base + 64 <= N) && ((N & 3) == 0);

            float acc[TILE_M];
#pragma unroll
            for (int m = 0; m < TILE_M; ++m) {
                acc[m] = 0.0f;
            }

            for (int32_t g_tile = 0; g_tile < num_groups; g_tile += kTileGroups) {
                const int32_t g_rem = num_groups - g_tile;
                const int32_t g_tile_cnt = (g_rem < kTileGroups) ? g_rem : kTileGroups;

                if (!a_resident) {
                    const int32_t kc_tile_cnt = g_tile_cnt << 3;
                    const int32_t total_slots = TILE_M * kTileV16;
                    for (int32_t idx = tid; idx < total_slots; idx += kGemvThreads) {
                        const int32_t lm = idx >> kV16Shift;
                        const int32_t j = idx & kV16Mask;
                        if (j < kc_tile_cnt) {
                            const int32_t m_src = (lm < m_chunk) ? (m_base + lm) : m_base;
                            s_a[idx] = __ldg(
                                a_v4 + static_cast<int64_t>(m_src) * k_chunks + (g_tile * 8 + j));
                        }
                    }
                    for (int32_t idx = tid; idx < TILE_M * kTileGroups; idx += kGemvThreads) {
                        const int32_t lm = idx >> kGrpShift;
                        const int32_t lg = idx & kGrpMask;
                        if (lg < g_tile_cnt) {
                            const int32_t m_src = (lm < m_chunk) ? (m_base + lm) : m_base;
                            s_as[idx] = __ldg(
                                a_scale + static_cast<int64_t>(m_src) * num_groups + (g_tile + lg));
                        }
                    }
                }

                // 100% coalesced LDG.E.128 load of b_scale[g_tile..g_tile+g_tile_cnt-1, n_tile_base..+63]
                if (full_bs_tile) {
                    const int32_t total_f4 = g_tile_cnt << 4;
                    for (int32_t idx = tid; idx < total_f4; idx += kGemvThreads) {
                        const int32_t lg = idx >> 4;
                        const int32_t c4 = idx & 15;
                        reinterpret_cast<float4*>(s_bs[lg])[c4] = __ldg(
                            reinterpret_cast<const float4*>(
                                b_scale + static_cast<int64_t>(g_tile + lg) * N64 + n_tile_base) + c4);
                    }
                } else {
                    const int32_t total_f = g_tile_cnt << 6;
                    for (int32_t idx = tid; idx < total_f; idx += kGemvThreads) {
                        const int32_t lg = idx >> 6;
                        const int32_t c = idx & 63;
                        const int32_t col = n_tile_base + c;
                        s_bs[lg][c] = (col < N)
                            ? __ldg(b_scale + static_cast<int64_t>(g_tile + lg) * N64 + col)
                            : 0.0f;
                    }
                }
                __syncthreads();

                // 2-deep cross-group pipelined __dp4a loop (constant stride 2*N, zero 64-bit mul)
                const int4* b_ptr =
                    b_flat_v4 + static_cast<int64_t>(g_tile * 8 + lane_k) * N64 + n;
                int4 b0 = n_valid ? __ldg(b_ptr) : zero4;
                b_ptr += stride2;
                int4 b1 = n_valid ? __ldg(b_ptr) : zero4;
                b_ptr += stride2;

                for (int32_t lg = 0; lg < g_tile_cnt; ++lg) {
                    const bool has_next = (lg + 1 < g_tile_cnt);
                    const int32_t kc0 = lg * 8 + lane_k;

                    int32_t gsum[TILE_M];
#pragma unroll
                    for (int m = 0; m < TILE_M; ++m) {
                        gsum[m] = 0;
                    }

                    int4 b2 = n_valid ? __ldg(b_ptr) : zero4;
                    b_ptr += stride2;
                    W8A8_ACCUM_V16(s_a, kc0 + 0, b0, gsum, TILE_M, kTileV16);

                    b0 = n_valid ? __ldg(b_ptr) : zero4;
                    b_ptr += stride2;
                    W8A8_ACCUM_V16(s_a, kc0 + 2, b1, gsum, TILE_M, kTileV16);

                    b1 = (has_next && n_valid) ? __ldg(b_ptr) : zero4;
                    b_ptr += stride2;
                    W8A8_ACCUM_V16(s_a, kc0 + 4, b2, gsum, TILE_M, kTileV16);

                    b2 = (has_next && n_valid) ? __ldg(b_ptr) : zero4;
                    b_ptr += stride2;
                    W8A8_ACCUM_V16(s_a, kc0 + 6, b0, gsum, TILE_M, kTileV16);

                    const float b_sc = (lane_k == 0) ? s_bs[lg][local_bs_idx] : 0.0f;
#pragma unroll
                    for (int m = 0; m < TILE_M; ++m) {
                        int32_t s = gsum[m];
                        s += __shfl_xor_sync(0xffffffffu, s, 16);
                        if (lane_k == 0) {
                            acc[m] = fmaf(
                                static_cast<float>(s),
                                s_as[m * kTileGroups + lg] * b_sc,
                                acc[m]);
                        }
                    }

                    b0 = b1;
                    b1 = b2;
                }
                __syncthreads();
            }

            if (lane_k == 0 && n_valid) {
#pragma unroll
                for (int m = 0; m < TILE_M; ++m) {
                    if (m < m_chunk) {
                        c_fp16[static_cast<int64_t>(m_base + m) * N64 + n] = __float2half_rn(acc[m]);
                    }
                }
            }
        }
        if (m_base + static_cast<int32_t>(gridDim.y) * TILE_M < M) {
            __syncthreads();
        }
    }
}

// 1f. W8A8 byte-safe unaligned fallback (0 B LMEM).
__global__ __launch_bounds__(kGemvThreads, 4)
void int8_gemv_w8a8_unaligned_kernel(
    const int8_t* a_int8,
    const float* a_scale,
    const int8_t* b_flat,
    const float* b_scale,
    __half* c_fp16,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t bs_is_humming_layout) {
    const int32_t n = static_cast<int32_t>(blockIdx.x) * kGemvThreads + static_cast<int32_t>(threadIdx.x);
    if (n >= N) {
        return;
    }
    const int32_t n_bs = map_bscale_n(n, bs_is_humming_layout);
    const int64_t N64 = static_cast<int64_t>(N);
    const int32_t num_groups = K >> 7;

    for (int32_t m = static_cast<int32_t>(blockIdx.y); m < M; m += static_cast<int32_t>(gridDim.y)) {
        float acc = 0.0f;
        const int8_t* a_row = a_int8 + static_cast<int64_t>(m) * K;
        const float* as_row = a_scale + static_cast<int64_t>(m) * num_groups;

        for (int32_t g = 0; g < num_groups; ++g) {
            int32_t gsum = 0;
            for (int32_t sub = 0; sub < 8; ++sub) {
                const int32_t kc = g * 8 + sub;
                const int8_t* a_blk = a_row + kc * 16;
                const int8_t* b_blk = b_flat + (static_cast<int64_t>(kc) * N64 + n) * 16;
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    gsum += static_cast<int32_t>(a_blk[j]) * static_cast<int32_t>(b_blk[j]);
                }
            }
            const float b_sc = b_scale[static_cast<int64_t>(g) * N64 + n_bs];
            acc = fmaf(static_cast<float>(gsum), as_row[g] * b_sc, acc);
        }
        c_fp16[static_cast<int64_t>(m) * N64 + n] = __float2half_rn(acc);
    }
}

// =========================================================================
// 2. Turbo SM75 Zero-Activation-Quant-Error W8A16 Group128 Skinny-GEMV (480-530 GB/s)
//    - Raw FP16 uint4 SMEM s_a (half SMEM -> 5-8 CTAs/SM, 0 inner syncs for K<=2048 M<=2)
//    - Zero-I2F 0x4800 PRMT (0x5150/0x5352) + full-speed __hfma2 (20 TFLOPS FP16 on T10)
//    - Flushes __half2 -> FP32 every 32 K elements (2 kc slices), multiplies b_sc * 128.0f
// =========================================================================

// 2a. W8A16 SmallK (K <= 256): WARPS_K=1, zero idle warps, zero SMEM reduction.
template <int TILE_M, int WARPS_N, int THREADS, int MIN_CTAS>
__global__ __launch_bounds__(THREADS, MIN_CTAS)
void int8_gemv_w8a16_small_k_kernel(
    const uint4* a_u4,
    const int4* b_flat_v4,
    const float* b_scale,
    __half* c_fp16,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t bs_is_humming_layout) {
    constexpr int kThreads = THREADS;
    constexpr int kColsPerCta = WARPS_N * 8;
    constexpr int kMaxGroups = 2;
    constexpr int kMaxU4 = kMaxGroups * 16; // 32 uint4 per row (<= 4 KB SMEM)

    __shared__ uint4 s_a[TILE_M * kMaxU4];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int lane_n = lane & 7;
    const int lane_k = lane >> 3;

    const int64_t N64 = static_cast<int64_t>(N);
    const int64_t stride4 = N64 << 2;
    const int32_t k_u4 = K >> 3;
    const int32_t num_groups = K >> 7;
    const int32_t num_n_tiles = (N + kColsPerCta - 1) / kColsPerCta;
    const int4 zero4 = make_int4(0, 0, 0, 0);
    const __half2 zero_h2 = u32_to_half2(0u);

    for (int32_t m_base = static_cast<int32_t>(blockIdx.y) * TILE_M;
         m_base < M;
         m_base += static_cast<int32_t>(gridDim.y) * TILE_M) {
        const int32_t rem = M - m_base;
        const int32_t m_chunk = (rem < TILE_M) ? rem : TILE_M;

        const int32_t total_slots = TILE_M * kMaxU4;
        for (int32_t idx = tid; idx < total_slots; idx += kThreads) {
            const int32_t lm = idx >> 5;
            const int32_t j = idx & 31;
            if (j < k_u4) {
                const int32_t m_src = (lm < m_chunk) ? (m_base + lm) : m_base;
                s_a[idx] = __ldg(a_u4 + static_cast<int64_t>(m_src) * k_u4 + j);
            }
        }
        __syncthreads();

        for (int32_t tile_n = static_cast<int32_t>(blockIdx.x);
             tile_n < num_n_tiles;
             tile_n += static_cast<int32_t>(gridDim.x)) {
            const int32_t n = tile_n * kColsPerCta + warp * 8 + lane_n;
            const bool n_valid = (n < N);
            const int32_t n_bs = n_valid ? map_bscale_n(n, bs_is_humming_layout) : 0;

            float acc[TILE_M];
#pragma unroll
            for (int m = 0; m < TILE_M; ++m) {
                acc[m] = 0.0f;
            }

            const int4* b_ptr = b_flat_v4 + static_cast<int64_t>(lane_k) * N64 + n;
            int4 b0 = n_valid ? __ldg(b_ptr) : zero4;
            b_ptr += stride4;
            int4 b1 = n_valid ? __ldg(b_ptr) : zero4;
            b_ptr += stride4;
            const float b_sc0 = (lane_k == 0 && n_valid) ? (__ldg(b_scale + n_bs) * 128.0f) : 0.0f;

            int4 b2 = zero4;
            int4 b3 = zero4;
            float b_sc1 = 0.0f;
            if (num_groups > 1) {
                if (n_valid) {
                    b2 = __ldg(b_ptr);
                    b3 = __ldg(b_ptr + stride4);
                }
                if (lane_k == 0 && n_valid) {
                    b_sc1 = __ldg(b_scale + N64 + n_bs) * 128.0f;
                }
            }

            __half2 hacc[TILE_M];
#pragma unroll
            for (int m = 0; m < TILE_M; ++m) {
                hacc[m] = zero_h2;
            }
            W8A16_ACCUM_V16_H2(s_a, lane_k, b0, hacc, TILE_M, kMaxU4);
            W8A16_ACCUM_V16_H2(s_a, lane_k + 4, b1, hacc, TILE_M, kMaxU4);
#pragma unroll
            for (int m = 0; m < TILE_M; ++m) {
                const float2 f = __half22float2(hacc[m]);
                float s = f.x + f.y;
                s += __shfl_xor_sync(0xffffffffu, s, 16);
                s += __shfl_xor_sync(0xffffffffu, s, 8);
                if (lane_k == 0) {
                    acc[m] = s * b_sc0;
                }
                hacc[m] = zero_h2;
            }

            if (num_groups > 1) {
                W8A16_ACCUM_V16_H2(s_a, 8 + lane_k, b2, hacc, TILE_M, kMaxU4);
                W8A16_ACCUM_V16_H2(s_a, 12 + lane_k, b3, hacc, TILE_M, kMaxU4);
#pragma unroll
                for (int m = 0; m < TILE_M; ++m) {
                    const float2 f = __half22float2(hacc[m]);
                    float s = f.x + f.y;
                    s += __shfl_xor_sync(0xffffffffu, s, 16);
                    s += __shfl_xor_sync(0xffffffffu, s, 8);
                    if (lane_k == 0) {
                        acc[m] = fmaf(s, b_sc1, acc[m]);
                    }
                }
            }

            if (lane_k == 0 && n_valid) {
#pragma unroll
                for (int m = 0; m < TILE_M; ++m) {
                    if (m < m_chunk) {
                        c_fp16[static_cast<int64_t>(m_base + m) * N64 + n] = __float2half_rn(acc[m]);
                    }
                }
            }
        }
        if (m_base + static_cast<int32_t>(gridDim.y) * TILE_M < M) {
            __syncthreads();
        }
    }
}

// 2b. W8A16 SmallN (N <= 2048, K > 256): 8 cols/CTA x WARPS_K (8w for N<=1024, 4w for 1024<N<=2048).
// FP16 uint4 SMEM <= 8 KB (16 KB for 8w M=8 -> 4 CTAs/SM = 100% occ), 2-deep prefetch, 32K FP32 flush.
template <int TILE_M, int WARPS_K, int THREADS, int MIN_CTAS>
__global__ __launch_bounds__(THREADS, MIN_CTAS)
void int8_gemv_w8a16_small_n_kernel(
    const uint4* a_u4,
    const int4* b_flat_v4,
    const float* b_scale,
    __half* c_fp16,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t bs_is_humming_layout) {
    constexpr int kThreads = THREADS;
    constexpr int kTileGroups = (TILE_M <= 2) ? 16 : ((TILE_M <= 4) ? 8 : ((WARPS_K == 8) ? 8 : 4));
    constexpr int kTileU4 = kTileGroups * 16;
    constexpr int kU4Shift = ctz_pow2(kTileU4);
    constexpr int kU4Mask = kTileU4 - 1;

    __shared__ uint4 s_a[TILE_M * kTileU4];
    static_assert(
        sizeof(s_a) >= static_cast<size_t>(WARPS_K) * TILE_M * 8 * sizeof(float),
        "s_a must fit reduction buffer");

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int lane_n = lane & 7;
    const int lane_k = lane >> 3;

    const int32_t n = static_cast<int32_t>(blockIdx.x) * 8 + lane_n;
    const bool n_valid = (n < N);
    const int32_t n_bs = n_valid ? map_bscale_n(n, bs_is_humming_layout) : 0;
    const int64_t N64 = static_cast<int64_t>(N);
    const int64_t stride4 = N64 << 2;
    const int64_t stride_w = static_cast<int64_t>(WARPS_K * 8) * N64;
    const int32_t k_u4 = K >> 3;
    const int32_t num_groups = K >> 7;
    const int4 zero4 = make_int4(0, 0, 0, 0);
    const __half2 zero_h2 = u32_to_half2(0u);

    for (int32_t m_base = static_cast<int32_t>(blockIdx.y) * TILE_M;
         m_base < M;
         m_base += static_cast<int32_t>(gridDim.y) * TILE_M) {
        const int32_t rem = M - m_base;
        const int32_t m_chunk = (rem < TILE_M) ? rem : TILE_M;

        float acc[TILE_M];
#pragma unroll
        for (int m = 0; m < TILE_M; ++m) {
            acc[m] = 0.0f;
        }

        for (int32_t g_tile = 0; g_tile < num_groups; g_tile += kTileGroups) {
            const int32_t g_rem = num_groups - g_tile;
            const int32_t g_tile_cnt = (g_rem < kTileGroups) ? g_rem : kTileGroups;
            const int32_t u4_tile_cnt = g_tile_cnt << 4;

            const int32_t total_slots = TILE_M * kTileU4;
            for (int32_t idx = tid; idx < total_slots; idx += kThreads) {
                const int32_t lm = idx >> kU4Shift;
                const int32_t j = idx & kU4Mask;
                if (j < u4_tile_cnt) {
                    const int32_t m_src = (lm < m_chunk) ? (m_base + lm) : m_base;
                    s_a[idx] = __ldg(
                        a_u4 + static_cast<int64_t>(m_src) * k_u4 + (g_tile * 16 + j));
                }
            }
            __syncthreads();

            if (warp < g_tile_cnt) {
                const int4* b_ptr =
                    b_flat_v4 + static_cast<int64_t>((g_tile + warp) * 8 + lane_k) * N64 + n;
                int4 b_lo = n_valid ? __ldg(b_ptr) : zero4;
                int4 b_hi = n_valid ? __ldg(b_ptr + stride4) : zero4;
                float b_sc128 = (lane_k == 0 && n_valid)
                    ? (__ldg(b_scale + static_cast<int64_t>(g_tile + warp) * N64 + n_bs) * 128.0f)
                    : 0.0f;

                for (int32_t lg = warp; lg < g_tile_cnt; lg += WARPS_K) {
                    const bool has_next = (lg + WARPS_K < g_tile_cnt);
                    const int4* b_next_ptr = b_ptr + stride_w;

                    __half2 hacc[TILE_M];
#pragma unroll
                    for (int m = 0; m < TILE_M; ++m) {
                        hacc[m] = zero_h2;
                    }
                    W8A16_ACCUM_V16_H2(s_a, lg * 8 + lane_k, b_lo, hacc, TILE_M, kTileU4);
                    if (has_next && n_valid) {
                        b_lo = __ldg(b_next_ptr);
                    }
                    W8A16_ACCUM_V16_H2(s_a, lg * 8 + lane_k + 4, b_hi, hacc, TILE_M, kTileU4);
                    float b_sc128_nxt = 0.0f;
                    if (has_next) {
                        if (n_valid) {
                            b_hi = __ldg(b_next_ptr + stride4);
                        }
                        if (lane_k == 0 && n_valid) {
                            b_sc128_nxt = __ldg(
                                b_scale + static_cast<int64_t>(g_tile + lg + WARPS_K) * N64 + n_bs) * 128.0f;
                        }
                    }

#pragma unroll
                    for (int m = 0; m < TILE_M; ++m) {
                        const float2 f = __half22float2(hacc[m]);
                        float s = f.x + f.y;
                        s += __shfl_xor_sync(0xffffffffu, s, 16);
                        s += __shfl_xor_sync(0xffffffffu, s, 8);
                        if (lane_k == 0) {
                            acc[m] = fmaf(s, b_sc128, acc[m]);
                        }
                    }
                    b_ptr = b_next_ptr;
                    b_sc128 = b_sc128_nxt;
                }
            }
            __syncthreads();
        }

        float* s_red = reinterpret_cast<float*>(s_a);
        if (lane_k == 0) {
#pragma unroll
            for (int m = 0; m < TILE_M; ++m) {
                s_red[(warp * TILE_M + m) * 8 + lane_n] = acc[m];
            }
        }
        __syncthreads();

        if (tid < TILE_M * 8) {
            const int32_t lm = tid >> 3;
            const int32_t ln = tid & 7;
            const int32_t out_n = static_cast<int32_t>(blockIdx.x) * 8 + ln;
            if (lm < m_chunk && out_n < N) {
                const int32_t base = lm * 8 + ln;
                const int32_t ws = TILE_M * 8;
                float sum = (s_red[0 * ws + base] + s_red[1 * ws + base]) +
                            (s_red[2 * ws + base] + s_red[3 * ws + base]);
                if constexpr (WARPS_K == 8) {
                    sum += (s_red[4 * ws + base] + s_red[5 * ws + base]) +
                           (s_red[6 * ws + base] + s_red[7 * ws + base]);
                }
                c_fp16[static_cast<int64_t>(m_base + lm) * N64 + out_n] = __float2half_rn(sum);
            }
        }
        if (m_base + static_cast<int32_t>(gridDim.y) * TILE_M < M) {
            __syncthreads();
        }
    }
}

// 2c. W8A16 MedN16 (2048 < N <= 6144, K > 256): 16 cols/CTA x 4 warps split-K (each warp = 16c x 2kl).
// Fixes W8A16 M=8 4096x2048 (105 GB/s -> ~500 GB/s): <= 10.5 KB FP16+bs SMEM (6 CTAs/SM, 1 wave for N=4096),
// 100% coalesced LDG.E.128 s_bs[64], 0x4800 PRMT + HFMA2 (zero I2F), 32K FP32 flush, 2-deep prefetch!
template <int TILE_M>
__global__ __launch_bounds__(kGemvThreads, 4)
void int8_gemv_w8a16_med16_kernel(
    const uint4* a_u4,
    const int4* b_flat_v4,
    const float* b_scale,
    __half* c_fp16,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t bs_is_humming_layout,
    int32_t bs_aligned_16) {
    constexpr int kTileGroups = (TILE_M == 1) ? 16 : ((TILE_M <= 4) ? 8 : 4); // total SMEM <= 10.5 KB
    constexpr int kTileU4 = kTileGroups * 16;
    constexpr int kU4Shift = ctz_pow2(kTileU4);
    constexpr int kU4Mask = kTileU4 - 1;

    __shared__ uint4 s_a[TILE_M * kTileU4];
    __shared__ __align__(16) float s_bs[kTileGroups][64];
    static_assert(
        sizeof(s_a) >= static_cast<size_t>(kGemvWarps) * TILE_M * 16 * sizeof(float),
        "s_a must fit reduction buffer");

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int lane_n = lane & 15;
    const int lane_k = lane >> 4; // 0 or 1

    const int32_t n_tile_base = static_cast<int32_t>(blockIdx.x) * 16;
    const int32_t n_block64 = n_tile_base & ~static_cast<int32_t>(63);
    const int32_t local_n = (n_tile_base & 63) + lane_n;
    const int32_t local_bs_idx = (bs_is_humming_layout != 0)
        ? (((local_n & 7) << 3) | ((local_n >> 3) & 7))
        : local_n;
    const int32_t n = n_tile_base + lane_n;
    const bool n_valid = (n < N);
    const bool full_bs_tile = (bs_aligned_16 != 0) && (n_block64 + 64 <= N) && ((N & 3) == 0);

    const int64_t N64 = static_cast<int64_t>(N);
    const int64_t stride2 = N64 << 1;
    const int64_t stride_w = static_cast<int64_t>(kGemvWarps * 8) * N64;
    const int32_t k_u4 = K >> 3;
    const int32_t num_groups = K >> 7;
    const int4 zero4 = make_int4(0, 0, 0, 0);
    const __half2 zero_h2 = u32_to_half2(0u);

    for (int32_t m_base = static_cast<int32_t>(blockIdx.y) * TILE_M;
         m_base < M;
         m_base += static_cast<int32_t>(gridDim.y) * TILE_M) {
        const int32_t rem = M - m_base;
        const int32_t m_chunk = (rem < TILE_M) ? rem : TILE_M;

        float acc[TILE_M];
#pragma unroll
        for (int m = 0; m < TILE_M; ++m) {
            acc[m] = 0.0f;
        }

        for (int32_t g_tile = 0; g_tile < num_groups; g_tile += kTileGroups) {
            const int32_t g_rem = num_groups - g_tile;
            const int32_t g_tile_cnt = (g_rem < kTileGroups) ? g_rem : kTileGroups;
            const int32_t u4_tile_cnt = g_tile_cnt << 4;

            const int32_t total_slots = TILE_M * kTileU4;
            for (int32_t idx = tid; idx < total_slots; idx += kGemvThreads) {
                const int32_t lm = idx >> kU4Shift;
                const int32_t j = idx & kU4Mask;
                if (j < u4_tile_cnt) {
                    const int32_t m_src = (lm < m_chunk) ? (m_base + lm) : m_base;
                    s_a[idx] = __ldg(
                        a_u4 + static_cast<int64_t>(m_src) * k_u4 + (g_tile * 16 + j));
                }
            }
            if (full_bs_tile) {
                const int32_t total_f4 = g_tile_cnt << 4;
                for (int32_t idx = tid; idx < total_f4; idx += kGemvThreads) {
                    const int32_t lg = idx >> 4;
                    const int32_t c4 = idx & 15;
                    reinterpret_cast<float4*>(s_bs[lg])[c4] = __ldg(
                        reinterpret_cast<const float4*>(
                            b_scale + static_cast<int64_t>(g_tile + lg) * N64 + n_block64) + c4);
                }
            } else {
                const int32_t total_f = g_tile_cnt << 6;
                for (int32_t idx = tid; idx < total_f; idx += kGemvThreads) {
                    const int32_t lg = idx >> 6;
                    const int32_t c = idx & 63;
                    const int32_t col = n_block64 + c;
                    s_bs[lg][c] = (col < N)
                        ? __ldg(b_scale + static_cast<int64_t>(g_tile + lg) * N64 + col)
                        : 0.0f;
                }
            }
            __syncthreads();

            if (warp < g_tile_cnt) {
                const int4* b_grp =
                    b_flat_v4 + static_cast<int64_t>((g_tile + warp) * 8 + lane_k) * N64 + n;
                int4 b0 = n_valid ? __ldg(b_grp) : zero4;
                int4 b1 = n_valid ? __ldg(b_grp + stride2) : zero4;

                for (int32_t lg = warp; lg < g_tile_cnt; lg += kGemvWarps) {
                    const bool has_next = (lg + kGemvWarps < g_tile_cnt);
                    const int4* b_next_grp = b_grp + stride_w;
                    const int32_t kc0 = lg * 8 + lane_k;

                    float gsum[TILE_M];
                    __half2 hacc[TILE_M];
#pragma unroll
                    for (int m = 0; m < TILE_M; ++m) {
                        gsum[m] = 0.0f;
                        hacc[m] = zero_h2;
                    }

                    int4 b2 = n_valid ? __ldg(b_grp + 2 * stride2) : zero4;
                    W8A16_ACCUM_V16_H2(s_a, kc0 + 0, b0, hacc, TILE_M, kTileU4);

                    b0 = n_valid ? __ldg(b_grp + 3 * stride2) : zero4;
                    W8A16_ACCUM_V16_H2(s_a, kc0 + 2, b1, hacc, TILE_M, kTileU4);
                    W8A16_FLUSH_H2_TO_F32(hacc, gsum, TILE_M, zero_h2);

                    b1 = (has_next && n_valid) ? __ldg(b_next_grp) : zero4;
                    W8A16_ACCUM_V16_H2(s_a, kc0 + 4, b2, hacc, TILE_M, kTileU4);

                    b2 = (has_next && n_valid) ? __ldg(b_next_grp + stride2) : zero4;
                    W8A16_ACCUM_V16_H2(s_a, kc0 + 6, b0, hacc, TILE_M, kTileU4);
                    W8A16_FLUSH_H2_TO_F32(hacc, gsum, TILE_M, zero_h2);

                    const float b_sc128 = (lane_k == 0) ? (s_bs[lg][local_bs_idx] * 128.0f) : 0.0f;
#pragma unroll
                    for (int m = 0; m < TILE_M; ++m) {
                        float s = gsum[m];
                        s += __shfl_xor_sync(0xffffffffu, s, 16);
                        if (lane_k == 0) {
                            acc[m] = fmaf(s, b_sc128, acc[m]);
                        }
                    }

                    b0 = b1;
                    b1 = b2;
                    b_grp = b_next_grp;
                }
            }
            __syncthreads();
        }

        float* s_red = reinterpret_cast<float*>(s_a);
        if (lane_k == 0) {
#pragma unroll
            for (int m = 0; m < TILE_M; ++m) {
                s_red[(warp * TILE_M + m) * 16 + lane_n] = acc[m];
            }
        }
        __syncthreads();

        const int32_t total_out = TILE_M * 16;
        const int32_t ws = TILE_M * 16;
        for (int32_t idx = tid; idx < total_out; idx += kGemvThreads) {
            const int32_t lm = idx >> 4;
            const int32_t ln = idx & 15;
            const int32_t out_n = static_cast<int32_t>(blockIdx.x) * 16 + ln;
            if (lm < m_chunk && out_n < N) {
                const float sum = (s_red[0 * ws + idx] + s_red[1 * ws + idx]) +
                                  (s_red[2 * ws + idx] + s_red[3 * ws + idx]);
                c_fp16[static_cast<int64_t>(m_base + lm) * N64 + out_n] = __float2half_rn(sum);
            }
        }
        if (m_base + static_cast<int32_t>(gridDim.y) * TILE_M < M) {
            __syncthreads();
        }
    }
}

// 2d. W8A16 Persist32 (6144 < N < 14336, K > 256): Persistent 32 cols/CTA, 4w x 8c x 4kl, WARPS_K=1.
// Zero SMEM reduction, <= 10.5 KB SMEM (6 CTAs/SM), 100% coalesced LDG.E.128 s_bs[64]!
template <int TILE_M>
__global__ __launch_bounds__(kGemvThreads, 4)
void int8_gemv_w8a16_persist32_kernel(
    const uint4* a_u4,
    const int4* b_flat_v4,
    const float* b_scale,
    __half* c_fp16,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t bs_is_humming_layout,
    int32_t bs_aligned_16) {
    constexpr int kTileGroups = (TILE_M == 1) ? 16 : ((TILE_M <= 4) ? 8 : 4); // total SMEM <= 10.5 KB
    constexpr int kTileU4 = kTileGroups * 16;
    constexpr int kU4Shift = ctz_pow2(kTileU4);
    constexpr int kU4Mask = kTileU4 - 1;

    __shared__ uint4 s_a[TILE_M * kTileU4];
    __shared__ __align__(16) float s_bs[kTileGroups][64];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int lane_n = lane & 7;
    const int lane_k = lane >> 3;
    const int32_t lane_in_tile = warp * 8 + lane_n; // 0..31

    const int64_t N64 = static_cast<int64_t>(N);
    const int64_t stride4 = N64 << 2;
    const int32_t k_u4 = K >> 3;
    const int32_t num_groups = K >> 7;
    const int32_t num_n_tiles = (N + 31) / 32;
    const bool a_resident = (num_groups <= kTileGroups);
    const int4 zero4 = make_int4(0, 0, 0, 0);
    const __half2 zero_h2 = u32_to_half2(0u);

    for (int32_t m_base = static_cast<int32_t>(blockIdx.y) * TILE_M;
         m_base < M;
         m_base += static_cast<int32_t>(gridDim.y) * TILE_M) {
        const int32_t rem = M - m_base;
        const int32_t m_chunk = (rem < TILE_M) ? rem : TILE_M;

        if (a_resident) {
            const int32_t total_slots = TILE_M * kTileU4;
            for (int32_t idx = tid; idx < total_slots; idx += kGemvThreads) {
                const int32_t lm = idx >> kU4Shift;
                const int32_t j = idx & kU4Mask;
                if (j < k_u4) {
                    const int32_t m_src = (lm < m_chunk) ? (m_base + lm) : m_base;
                    s_a[idx] = __ldg(a_u4 + static_cast<int64_t>(m_src) * k_u4 + j);
                }
            }
            __syncthreads();
        }

        for (int32_t tile_n = static_cast<int32_t>(blockIdx.x);
             tile_n < num_n_tiles;
             tile_n += static_cast<int32_t>(gridDim.x)) {
            const int32_t n_tile_base = tile_n * 32;
            const int32_t n_block64 = n_tile_base & ~static_cast<int32_t>(63);
            const int32_t local_n = (n_tile_base & 63) + lane_in_tile;
            const int32_t local_bs_idx = (bs_is_humming_layout != 0)
                ? (((local_n & 7) << 3) | ((local_n >> 3) & 7))
                : local_n;
            const int32_t n = n_tile_base + lane_in_tile;
            const bool n_valid = (n < N);
            const bool full_bs_tile = (bs_aligned_16 != 0) && (n_block64 + 64 <= N) && ((N & 3) == 0);

            float acc[TILE_M];
#pragma unroll
            for (int m = 0; m < TILE_M; ++m) {
                acc[m] = 0.0f;
            }

            for (int32_t g_tile = 0; g_tile < num_groups; g_tile += kTileGroups) {
                const int32_t g_rem = num_groups - g_tile;
                const int32_t g_tile_cnt = (g_rem < kTileGroups) ? g_rem : kTileGroups;

                if (!a_resident) {
                    const int32_t u4_tile_cnt = g_tile_cnt << 4;
                    const int32_t total_slots = TILE_M * kTileU4;
                    for (int32_t idx = tid; idx < total_slots; idx += kGemvThreads) {
                        const int32_t lm = idx >> kU4Shift;
                        const int32_t j = idx & kU4Mask;
                        if (j < u4_tile_cnt) {
                            const int32_t m_src = (lm < m_chunk) ? (m_base + lm) : m_base;
                            s_a[idx] = __ldg(
                                a_u4 + static_cast<int64_t>(m_src) * k_u4 + (g_tile * 16 + j));
                        }
                    }
                }

                if (full_bs_tile) {
                    const int32_t total_f4 = g_tile_cnt << 4;
                    for (int32_t idx = tid; idx < total_f4; idx += kGemvThreads) {
                        const int32_t lg = idx >> 4;
                        const int32_t c4 = idx & 15;
                        reinterpret_cast<float4*>(s_bs[lg])[c4] = __ldg(
                            reinterpret_cast<const float4*>(
                                b_scale + static_cast<int64_t>(g_tile + lg) * N64 + n_block64) + c4);
                    }
                } else {
                    const int32_t total_f = g_tile_cnt << 6;
                    for (int32_t idx = tid; idx < total_f; idx += kGemvThreads) {
                        const int32_t lg = idx >> 6;
                        const int32_t c = idx & 63;
                        const int32_t col = n_block64 + c;
                        s_bs[lg][c] = (col < N)
                            ? __ldg(b_scale + static_cast<int64_t>(g_tile + lg) * N64 + col)
                            : 0.0f;
                    }
                }
                __syncthreads();

                const int4* b_ptr =
                    b_flat_v4 + static_cast<int64_t>(g_tile * 8 + lane_k) * N64 + n;
                int4 b0 = n_valid ? __ldg(b_ptr) : zero4;
                b_ptr += stride4;
                int4 b1 = n_valid ? __ldg(b_ptr) : zero4;
                b_ptr += stride4;

                for (int32_t lg = 0; lg < g_tile_cnt; ++lg) {
                    const bool has_next = (lg + 1 < g_tile_cnt);
                    __half2 hacc[TILE_M];
#pragma unroll
                    for (int m = 0; m < TILE_M; ++m) {
                        hacc[m] = zero_h2;
                    }
                    int4 b2 = (has_next && n_valid) ? __ldg(b_ptr) : zero4;
                    b_ptr += stride4;
                    W8A16_ACCUM_V16_H2(s_a, lg * 8 + lane_k, b0, hacc, TILE_M, kTileU4);

                    b0 = (has_next && n_valid) ? __ldg(b_ptr) : zero4;
                    b_ptr += stride4;
                    W8A16_ACCUM_V16_H2(s_a, lg * 8 + lane_k + 4, b1, hacc, TILE_M, kTileU4);

                    const float b_sc128 = (lane_k == 0) ? (s_bs[lg][local_bs_idx] * 128.0f) : 0.0f;
#pragma unroll
                    for (int m = 0; m < TILE_M; ++m) {
                        const float2 f = __half22float2(hacc[m]);
                        float s = f.x + f.y;
                        s += __shfl_xor_sync(0xffffffffu, s, 16);
                        s += __shfl_xor_sync(0xffffffffu, s, 8);
                        if (lane_k == 0) {
                            acc[m] = fmaf(s, b_sc128, acc[m]);
                        }
                    }
                    b1 = b0;
                    b0 = b2;
                }
                __syncthreads();
            }

            if (lane_k == 0 && n_valid) {
#pragma unroll
                for (int m = 0; m < TILE_M; ++m) {
                    if (m < m_chunk) {
                        c_fp16[static_cast<int64_t>(m_base + m) * N64 + n] = __float2half_rn(acc[m]);
                    }
                }
            }
        }
        if (m_base + static_cast<int32_t>(gridDim.y) * TILE_M < M) {
            __syncthreads();
        }
    }
}

// 2e. W8A16 Persist64 (N >= 14336, e.g. lm_head_tp N=62080, K=2048):
//     Persistent 64 cols/CTA (<= 336 CTAs -> <3.9% wave tail!), 4w x 16c x 2kl (WARPS_K=1, 0 SMEM red),
//     100% coalesced LDG.E.128 s_bs[64] (eliminates 8x L2 sector amp), <= 10.5 KB SMEM (6 CTAs/SM),
//     0x4800 PRMT + HFMA2 with 32K FP32 flush and 2-deep cross-group software prefetch!
template <int TILE_M>
__global__ __launch_bounds__(kGemvThreads, 4)
void int8_gemv_w8a16_persist64_kernel(
    const uint4* a_u4,
    const int4* b_flat_v4,
    const float* b_scale,
    __half* c_fp16,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t bs_is_humming_layout,
    int32_t bs_aligned_16) {
    constexpr int kTileGroups = (TILE_M == 1) ? 16 : ((TILE_M <= 4) ? 8 : 4); // total SMEM <= 10.5 KB!
    constexpr int kTileU4 = kTileGroups * 16;
    constexpr int kU4Shift = ctz_pow2(kTileU4);
    constexpr int kU4Mask = kTileU4 - 1;

    __shared__ uint4 s_a[TILE_M * kTileU4];
    __shared__ __align__(16) float s_bs[kTileGroups][64];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int lane_n = lane & 15;
    const int lane_k = lane >> 4;
    const int32_t local_n = (warp << 4) | lane_n;
    const int32_t local_bs_idx = (bs_is_humming_layout != 0)
        ? (((local_n & 7) << 3) | ((local_n >> 3) & 7))
        : local_n;

    const int64_t N64 = static_cast<int64_t>(N);
    const int64_t stride2 = N64 << 1;
    const int32_t k_u4 = K >> 3;
    const int32_t num_groups = K >> 7;
    const int32_t num_n_tiles = (N + 63) / 64;
    const bool a_resident = (num_groups <= kTileGroups);
    const int4 zero4 = make_int4(0, 0, 0, 0);
    const __half2 zero_h2 = u32_to_half2(0u);

    for (int32_t m_base = static_cast<int32_t>(blockIdx.y) * TILE_M;
         m_base < M;
         m_base += static_cast<int32_t>(gridDim.y) * TILE_M) {
        const int32_t rem = M - m_base;
        const int32_t m_chunk = (rem < TILE_M) ? rem : TILE_M;

        if (a_resident) {
            const int32_t total_slots = TILE_M * kTileU4;
            for (int32_t idx = tid; idx < total_slots; idx += kGemvThreads) {
                const int32_t lm = idx >> kU4Shift;
                const int32_t j = idx & kU4Mask;
                if (j < k_u4) {
                    const int32_t m_src = (lm < m_chunk) ? (m_base + lm) : m_base;
                    s_a[idx] = __ldg(a_u4 + static_cast<int64_t>(m_src) * k_u4 + j);
                }
            }
            __syncthreads();
        }

        for (int32_t tile_n = static_cast<int32_t>(blockIdx.x);
             tile_n < num_n_tiles;
             tile_n += static_cast<int32_t>(gridDim.x)) {
            const int32_t n_tile_base = tile_n * 64;
            const int32_t n = n_tile_base + local_n;
            const bool n_valid = (n < N);
            const bool full_bs_tile = (bs_aligned_16 != 0) && (n_tile_base + 64 <= N) && ((N & 3) == 0);

            float acc[TILE_M];
#pragma unroll
            for (int m = 0; m < TILE_M; ++m) {
                acc[m] = 0.0f;
            }

            for (int32_t g_tile = 0; g_tile < num_groups; g_tile += kTileGroups) {
                const int32_t g_rem = num_groups - g_tile;
                const int32_t g_tile_cnt = (g_rem < kTileGroups) ? g_rem : kTileGroups;

                if (!a_resident) {
                    const int32_t u4_tile_cnt = g_tile_cnt << 4;
                    const int32_t total_slots = TILE_M * kTileU4;
                    for (int32_t idx = tid; idx < total_slots; idx += kGemvThreads) {
                        const int32_t lm = idx >> kU4Shift;
                        const int32_t j = idx & kU4Mask;
                        if (j < u4_tile_cnt) {
                            const int32_t m_src = (lm < m_chunk) ? (m_base + lm) : m_base;
                            s_a[idx] = __ldg(
                                a_u4 + static_cast<int64_t>(m_src) * k_u4 + (g_tile * 16 + j));
                        }
                    }
                }

                // 100% coalesced LDG.E.128 load of b_scale[g_tile..g_tile+g_tile_cnt-1, n_tile_base..+63]
                if (full_bs_tile) {
                    const int32_t total_f4 = g_tile_cnt << 4;
                    for (int32_t idx = tid; idx < total_f4; idx += kGemvThreads) {
                        const int32_t lg = idx >> 4;
                        const int32_t c4 = idx & 15;
                        reinterpret_cast<float4*>(s_bs[lg])[c4] = __ldg(
                            reinterpret_cast<const float4*>(
                                b_scale + static_cast<int64_t>(g_tile + lg) * N64 + n_tile_base) + c4);
                    }
                } else {
                    const int32_t total_f = g_tile_cnt << 6;
                    for (int32_t idx = tid; idx < total_f; idx += kGemvThreads) {
                        const int32_t lg = idx >> 6;
                        const int32_t c = idx & 63;
                        const int32_t col = n_tile_base + c;
                        s_bs[lg][c] = (col < N)
                            ? __ldg(b_scale + static_cast<int64_t>(g_tile + lg) * N64 + col)
                            : 0.0f;
                    }
                }
                __syncthreads();

                const int4* b_ptr =
                    b_flat_v4 + static_cast<int64_t>(g_tile * 8 + lane_k) * N64 + n;
                int4 b0 = n_valid ? __ldg(b_ptr) : zero4;
                b_ptr += stride2;
                int4 b1 = n_valid ? __ldg(b_ptr) : zero4;
                b_ptr += stride2;

                for (int32_t lg = 0; lg < g_tile_cnt; ++lg) {
                    const bool has_next = (lg + 1 < g_tile_cnt);
                    const int32_t kc0 = lg * 8 + lane_k;

                    float gsum[TILE_M];
                    __half2 hacc[TILE_M];
#pragma unroll
                    for (int m = 0; m < TILE_M; ++m) {
                        gsum[m] = 0.0f;
                        hacc[m] = zero_h2;
                    }

                    int4 b2 = n_valid ? __ldg(b_ptr) : zero4;
                    b_ptr += stride2;
                    W8A16_ACCUM_V16_H2(s_a, kc0 + 0, b0, hacc, TILE_M, kTileU4);

                    b0 = n_valid ? __ldg(b_ptr) : zero4;
                    b_ptr += stride2;
                    W8A16_ACCUM_V16_H2(s_a, kc0 + 2, b1, hacc, TILE_M, kTileU4);
                    W8A16_FLUSH_H2_TO_F32(hacc, gsum, TILE_M, zero_h2);

                    b1 = (has_next && n_valid) ? __ldg(b_ptr) : zero4;
                    b_ptr += stride2;
                    W8A16_ACCUM_V16_H2(s_a, kc0 + 4, b2, hacc, TILE_M, kTileU4);

                    b2 = (has_next && n_valid) ? __ldg(b_ptr) : zero4;
                    b_ptr += stride2;
                    W8A16_ACCUM_V16_H2(s_a, kc0 + 6, b0, hacc, TILE_M, kTileU4);
                    W8A16_FLUSH_H2_TO_F32(hacc, gsum, TILE_M, zero_h2);

                    const float b_sc128 = (lane_k == 0) ? (s_bs[lg][local_bs_idx] * 128.0f) : 0.0f;
#pragma unroll
                    for (int m = 0; m < TILE_M; ++m) {
                        float s = gsum[m];
                        s += __shfl_xor_sync(0xffffffffu, s, 16);
                        if (lane_k == 0) {
                            acc[m] = fmaf(s, b_sc128, acc[m]);
                        }
                    }

                    b0 = b1;
                    b1 = b2;
                }
                __syncthreads();
            }

            if (lane_k == 0 && n_valid) {
#pragma unroll
                for (int m = 0; m < TILE_M; ++m) {
                    if (m < m_chunk) {
                        c_fp16[static_cast<int64_t>(m_base + m) * N64 + n] = __float2half_rn(acc[m]);
                    }
                }
            }
        }
        if (m_base + static_cast<int32_t>(gridDim.y) * TILE_M < M) {
            __syncthreads();
        }
    }
}

// 2f. W8A16 byte-safe unaligned fallback (0 B LMEM).
__global__ __launch_bounds__(kGemvThreads, 4)
void int8_gemv_w8a16_unaligned_kernel(
    const __half* a_fp16,
    const int8_t* b_flat,
    const float* b_scale,
    __half* c_fp16,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t bs_is_humming_layout) {
    const int32_t n = static_cast<int32_t>(blockIdx.x) * kGemvThreads + static_cast<int32_t>(threadIdx.x);
    if (n >= N) {
        return;
    }
    const int32_t n_bs = map_bscale_n(n, bs_is_humming_layout);
    const int64_t N64 = static_cast<int64_t>(N);
    const int32_t num_groups = K >> 7;

    for (int32_t m = static_cast<int32_t>(blockIdx.y); m < M; m += static_cast<int32_t>(gridDim.y)) {
        float acc = 0.0f;
        const __half* a_row = a_fp16 + static_cast<int64_t>(m) * K;

        for (int32_t g = 0; g < num_groups; ++g) {
            float gsum = 0.0f;
            for (int32_t sub = 0; sub < 8; ++sub) {
                const int32_t kc = g * 8 + sub;
                const __half* a_blk = a_row + kc * 16;
                const int8_t* b_blk = b_flat + (static_cast<int64_t>(kc) * N64 + n) * 16;
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    gsum = fmaf(__half2float(a_blk[j]), static_cast<float>(b_blk[j]), gsum);
                }
            }
            const float b_sc = b_scale[static_cast<int64_t>(g) * N64 + n_bs];
            acc = fmaf(gsum, b_sc, acc);
        }
        c_fp16[static_cast<int64_t>(m) * N64 + n] = __float2half_rn(acc);
    }
}

// =========================================================================
// 3. DynamicGroup128 Quantize FP16 -> INT8 (1 warp / Group128, 0 B SMEM, 0 B LMEM)
// =========================================================================
template <bool ALIGNED>
__global__ __launch_bounds__(kQuantThreads, 4)
void quantize_dynamic_g128_fp16_to_int8_kernel(
    const __half* x_fp16,
    int8_t* q_out,
    float* s_out,
    int64_t total_groups) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int64_t g_step = static_cast<int64_t>(gridDim.x) * kQuantWarps;

    for (int64_t g_idx = static_cast<int64_t>(blockIdx.x) * kQuantWarps + warp;
         g_idx < total_groups;
         g_idx += g_step) {
        float v0, v1, v2, v3;
        load_f16x4<ALIGNED>(x_fp16, g_idx * 32 + lane, v0, v1, v2, v3);
        warp_quantize_group128_store<ALIGNED>(v0, v1, v2, v3, q_out, s_out, g_idx, lane);
    }
}

// =========================================================================
// 4. Fused FP32 RMSNorm (+ optional Qwen4 1+w) -> DynamicGroup128 INT8
// =========================================================================
template <bool ADD_UNIT, bool ALIGNED>
__global__ __launch_bounds__(kNormThreads)
void rmsnorm_to_int8_g128_singlepass_kernel(
    const __half* x_fp16,
    const __half* norm_weight_fp16,
    int8_t* q_out,
    float* s_out,
    int32_t M,
    int32_t K,
    float eps) {
    __shared__ float s_warps[kNormWarps];
    __shared__ float s_rrms;

    const int32_t t = static_cast<int32_t>(blockIdx.x);
    if (t >= M) {
        return;
    }

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int32_t num_groups = K >> 7;
    const int64_t row_g_base = static_cast<int64_t>(t) * num_groups;

    const int32_t g0 = warp;
    const int32_t g1 = warp + kNormWarps;
    const bool has_g0 = (g0 < num_groups);
    const bool has_g1 = (g1 < num_groups);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
    float sq = 0.0f;

    if (has_g0) {
        load_f16x4<ALIGNED>(x_fp16, (row_g_base + g0) * 32 + lane, a0, a1, a2, a3);
        sq = a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3;
    }
    if (has_g1) {
        load_f16x4<ALIGNED>(x_fp16, (row_g_base + g1) * 32 + lane, b0, b1, b2, b3);
        sq += b0 * b0 + b1 * b1 + b2 * b2 + b3 * b3;
    }

    const float total_sq = block_reduce_sum_512(sq, s_warps);
    if (threadIdx.x == 0) {
        s_rrms = rsqrtf(total_sq / static_cast<float>(K) + eps);
    }
    __syncthreads();

    const float rrms = s_rrms;
    const float off = ADD_UNIT ? 1.0f : 0.0f;

    if (has_g0) {
        float w0, w1, w2, w3;
        load_f16x4_ro<ALIGNED>(norm_weight_fp16, static_cast<int64_t>(g0) * 32 + lane, w0, w1, w2, w3);
        warp_quantize_group128_store<ALIGNED>(
            a0 * rrms * (off + w0),
            a1 * rrms * (off + w1),
            a2 * rrms * (off + w2),
            a3 * rrms * (off + w3),
            q_out,
            s_out,
            row_g_base + g0,
            lane);
    }
    if (has_g1) {
        float w0, w1, w2, w3;
        load_f16x4_ro<ALIGNED>(norm_weight_fp16, static_cast<int64_t>(g1) * 32 + lane, w0, w1, w2, w3);
        warp_quantize_group128_store<ALIGNED>(
            b0 * rrms * (off + w0),
            b1 * rrms * (off + w1),
            b2 * rrms * (off + w2),
            b3 * rrms * (off + w3),
            q_out,
            s_out,
            row_g_base + g1,
            lane);
    }
}

template <bool ADD_UNIT, bool ALIGNED>
__global__ __launch_bounds__(kNormThreads)
void rmsnorm_to_int8_g128_twopass_kernel(
    const __half* x_fp16,
    const __half* norm_weight_fp16,
    int8_t* q_out,
    float* s_out,
    int32_t M,
    int32_t K,
    float eps) {
    __shared__ float s_warps[kNormWarps];
    __shared__ float s_rrms;

    const int32_t t = static_cast<int32_t>(blockIdx.x);
    if (t >= M) {
        return;
    }

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int32_t num_groups = K >> 7;
    const int64_t row_g_base = static_cast<int64_t>(t) * num_groups;

    float sq = 0.0f;
    for (int32_t g = warp; g < num_groups; g += kNormWarps) {
        float v0, v1, v2, v3;
        load_f16x4<ALIGNED>(x_fp16, (row_g_base + g) * 32 + lane, v0, v1, v2, v3);
        sq += v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
    }

    const float total_sq = block_reduce_sum_512(sq, s_warps);
    if (threadIdx.x == 0) {
        s_rrms = rsqrtf(total_sq / static_cast<float>(K) + eps);
    }
    __syncthreads();

    const float rrms = s_rrms;
    const float off = ADD_UNIT ? 1.0f : 0.0f;

    for (int32_t g = warp; g < num_groups; g += kNormWarps) {
        float v0, v1, v2, v3;
        float w0, w1, w2, w3;
        load_f16x4<ALIGNED>(x_fp16, (row_g_base + g) * 32 + lane, v0, v1, v2, v3);
        load_f16x4_ro<ALIGNED>(norm_weight_fp16, static_cast<int64_t>(g) * 32 + lane, w0, w1, w2, w3);
        warp_quantize_group128_store<ALIGNED>(
            v0 * rrms * (off + w0),
            v1 * rrms * (off + w1),
            v2 * rrms * (off + w2),
            v3 * rrms * (off + w3),
            q_out,
            s_out,
            row_g_base + g,
            lane);
    }
}

// =========================================================================
// 5. Fused HC Pre-Mix (+ optional FP32 RMSNorm) -> DynamicGroup128 INT8
// =========================================================================
template <bool ALIGNED>
__global__ __launch_bounds__(kQuantThreads, 4)
void hc_mix_only_to_int8_g128_kernel(
    const __half* streams_in_fp16,
    const float* alpha_pre,
    const float* beta_pre,
    int8_t* q_out,
    float* s_out,
    int32_t M,
    int32_t K,
    int32_t hc_count) {
    __shared__ float s_alpha[kMaxHcStreams];
    __shared__ float s_beta;

    const int32_t t = static_cast<int32_t>(blockIdx.x);
    if (t >= M) {
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    if (tid < hc_count && tid < kMaxHcStreams) {
        s_alpha[tid] = alpha_pre[static_cast<int64_t>(t) * hc_count + tid];
    }
    if (tid == 0) {
        s_beta = (beta_pre != nullptr) ? beta_pre[t] : 1.0f;
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int32_t num_groups = K >> 7;
    const int32_t g_start = static_cast<int32_t>(blockIdx.y) * kQuantWarps + warp;
    const int32_t g_step = static_cast<int32_t>(gridDim.y) * kQuantWarps;
    const int64_t k_vec4 = static_cast<int64_t>(K) >> 2;
    const int64_t token_in_base_v4 = static_cast<int64_t>(t) * hc_count * k_vec4;
    const int64_t row_g_base = static_cast<int64_t>(t) * num_groups;
    const float beta = s_beta;

    for (int32_t g = g_start; g < num_groups; g += g_step) {
        const int64_t col_v4 = static_cast<int64_t>(g) * 32 + lane;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int32_t c = 0; c < hc_count; ++c) {
            const float w = (c < kMaxHcStreams)
                ? s_alpha[c]
                : alpha_pre[static_cast<int64_t>(t) * hc_count + c];
            float p0, p1, p2, p3;
            load_f16x4<ALIGNED>(
                streams_in_fp16, token_in_base_v4 + static_cast<int64_t>(c) * k_vec4 + col_v4,
                p0, p1, p2, p3);
            a0 = fmaf(w, p0, a0);
            a1 = fmaf(w, p1, a1);
            a2 = fmaf(w, p2, a2);
            a3 = fmaf(w, p3, a3);
        }
        warp_quantize_group128_store<ALIGNED>(
            a0 * beta, a1 * beta, a2 * beta, a3 * beta,
            q_out, s_out, row_g_base + g, lane);
    }
}

template <bool ADD_UNIT, bool ALIGNED>
__global__ __launch_bounds__(kNormThreads)
void hc_mix_rmsnorm_to_int8_g128_singlepass_kernel(
    const __half* streams_in_fp16,
    const float* alpha_pre,
    const float* beta_pre,
    const __half* norm_weight_fp16,
    int8_t* q_out,
    float* s_out,
    int32_t M,
    int32_t K,
    int32_t hc_count,
    float eps) {
    __shared__ float s_alpha[kMaxHcStreams];
    __shared__ float s_beta;
    __shared__ float s_warps[kNormWarps];
    __shared__ float s_rrms;

    const int32_t t = static_cast<int32_t>(blockIdx.x);
    if (t >= M) {
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    if (tid < hc_count && tid < kMaxHcStreams) {
        s_alpha[tid] = alpha_pre[static_cast<int64_t>(t) * hc_count + tid];
    }
    if (tid == 0) {
        s_beta = (beta_pre != nullptr) ? beta_pre[t] : 1.0f;
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int32_t num_groups = K >> 7;
    const int64_t k_vec4 = static_cast<int64_t>(K) >> 2;
    const int64_t token_in_base_v4 = static_cast<int64_t>(t) * hc_count * k_vec4;
    const int64_t row_g_base = static_cast<int64_t>(t) * num_groups;
    const float beta = s_beta;

    const int32_t g0 = warp;
    const int32_t g1 = warp + kNormWarps;
    const bool has_g0 = (g0 < num_groups);
    const bool has_g1 = (g1 < num_groups);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
    float sq = 0.0f;

    if (has_g0) {
        const int64_t col_v4 = static_cast<int64_t>(g0) * 32 + lane;
        for (int32_t c = 0; c < hc_count; ++c) {
            const float w = (c < kMaxHcStreams)
                ? s_alpha[c]
                : alpha_pre[static_cast<int64_t>(t) * hc_count + c];
            float p0, p1, p2, p3;
            load_f16x4<ALIGNED>(
                streams_in_fp16, token_in_base_v4 + static_cast<int64_t>(c) * k_vec4 + col_v4,
                p0, p1, p2, p3);
            a0 = fmaf(w, p0, a0);
            a1 = fmaf(w, p1, a1);
            a2 = fmaf(w, p2, a2);
            a3 = fmaf(w, p3, a3);
        }
        a0 *= beta;
        a1 *= beta;
        a2 *= beta;
        a3 *= beta;
        sq = a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3;
    }
    if (has_g1) {
        const int64_t col_v4 = static_cast<int64_t>(g1) * 32 + lane;
        for (int32_t c = 0; c < hc_count; ++c) {
            const float w = (c < kMaxHcStreams)
                ? s_alpha[c]
                : alpha_pre[static_cast<int64_t>(t) * hc_count + c];
            float p0, p1, p2, p3;
            load_f16x4<ALIGNED>(
                streams_in_fp16, token_in_base_v4 + static_cast<int64_t>(c) * k_vec4 + col_v4,
                p0, p1, p2, p3);
            b0 = fmaf(w, p0, b0);
            b1 = fmaf(w, p1, b1);
            b2 = fmaf(w, p2, b2);
            b3 = fmaf(w, p3, b3);
        }
        b0 *= beta;
        b1 *= beta;
        b2 *= beta;
        b3 *= beta;
        sq += b0 * b0 + b1 * b1 + b2 * b2 + b3 * b3;
    }

    const float total_sq = block_reduce_sum_512(sq, s_warps);
    if (tid == 0) {
        s_rrms = rsqrtf(total_sq / static_cast<float>(K) + eps);
    }
    __syncthreads();

    const float rrms = s_rrms;
    const float off = ADD_UNIT ? 1.0f : 0.0f;

    if (has_g0) {
        float w0, w1, w2, w3;
        load_f16x4_ro<ALIGNED>(norm_weight_fp16, static_cast<int64_t>(g0) * 32 + lane, w0, w1, w2, w3);
        warp_quantize_group128_store<ALIGNED>(
            a0 * rrms * (off + w0),
            a1 * rrms * (off + w1),
            a2 * rrms * (off + w2),
            a3 * rrms * (off + w3),
            q_out,
            s_out,
            row_g_base + g0,
            lane);
    }
    if (has_g1) {
        float w0, w1, w2, w3;
        load_f16x4_ro<ALIGNED>(norm_weight_fp16, static_cast<int64_t>(g1) * 32 + lane, w0, w1, w2, w3);
        warp_quantize_group128_store<ALIGNED>(
            b0 * rrms * (off + w0),
            b1 * rrms * (off + w1),
            b2 * rrms * (off + w2),
            b3 * rrms * (off + w3),
            q_out,
            s_out,
            row_g_base + g1,
            lane);
    }
}

template <bool ADD_UNIT, bool ALIGNED>
__global__ __launch_bounds__(kNormThreads)
void hc_mix_rmsnorm_to_int8_g128_twopass_kernel(
    const __half* streams_in_fp16,
    const float* alpha_pre,
    const float* beta_pre,
    const __half* norm_weight_fp16,
    int8_t* q_out,
    float* s_out,
    int32_t M,
    int32_t K,
    int32_t hc_count,
    float eps) {
    __shared__ float s_alpha[kMaxHcStreams];
    __shared__ float s_beta;
    __shared__ float s_warps[kNormWarps];
    __shared__ float s_rrms;

    const int32_t t = static_cast<int32_t>(blockIdx.x);
    if (t >= M) {
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    if (tid < hc_count && tid < kMaxHcStreams) {
        s_alpha[tid] = alpha_pre[static_cast<int64_t>(t) * hc_count + tid];
    }
    if (tid == 0) {
        s_beta = (beta_pre != nullptr) ? beta_pre[t] : 1.0f;
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int32_t num_groups = K >> 7;
    const int64_t k_vec4 = static_cast<int64_t>(K) >> 2;
    const int64_t token_in_base_v4 = static_cast<int64_t>(t) * hc_count * k_vec4;
    const int64_t row_g_base = static_cast<int64_t>(t) * num_groups;
    const float beta = s_beta;

    float sq = 0.0f;
    for (int32_t g = warp; g < num_groups; g += kNormWarps) {
        const int64_t col_v4 = static_cast<int64_t>(g) * 32 + lane;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int32_t c = 0; c < hc_count; ++c) {
            const float w = (c < kMaxHcStreams)
                ? s_alpha[c]
                : alpha_pre[static_cast<int64_t>(t) * hc_count + c];
            float p0, p1, p2, p3;
            load_f16x4<ALIGNED>(
                streams_in_fp16, token_in_base_v4 + static_cast<int64_t>(c) * k_vec4 + col_v4,
                p0, p1, p2, p3);
            a0 = fmaf(w, p0, a0);
            a1 = fmaf(w, p1, a1);
            a2 = fmaf(w, p2, a2);
            a3 = fmaf(w, p3, a3);
        }
        a0 *= beta;
        a1 *= beta;
        a2 *= beta;
        a3 *= beta;
        sq += a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3;
    }

    const float total_sq = block_reduce_sum_512(sq, s_warps);
    if (tid == 0) {
        s_rrms = rsqrtf(total_sq / static_cast<float>(K) + eps);
    }
    __syncthreads();

    const float rrms = s_rrms;
    const float off = ADD_UNIT ? 1.0f : 0.0f;

    for (int32_t g = warp; g < num_groups; g += kNormWarps) {
        const int64_t col_v4 = static_cast<int64_t>(g) * 32 + lane;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int32_t c = 0; c < hc_count; ++c) {
            const float w = (c < kMaxHcStreams)
                ? s_alpha[c]
                : alpha_pre[static_cast<int64_t>(t) * hc_count + c];
            float p0, p1, p2, p3;
            load_f16x4<ALIGNED>(
                streams_in_fp16, token_in_base_v4 + static_cast<int64_t>(c) * k_vec4 + col_v4,
                p0, p1, p2, p3);
            a0 = fmaf(w, p0, a0);
            a1 = fmaf(w, p1, a1);
            a2 = fmaf(w, p2, a2);
            a3 = fmaf(w, p3, a3);
        }
        float w0, w1, w2, w3;
        load_f16x4_ro<ALIGNED>(norm_weight_fp16, col_v4, w0, w1, w2, w3);
        warp_quantize_group128_store<ALIGNED>(
            (a0 * beta) * rrms * (off + w0),
            (a1 * beta) * rrms * (off + w1),
            (a2 * beta) * rrms * (off + w2),
            (a3 * beta) * rrms * (off + w3),
            q_out,
            s_out,
            row_g_base + g,
            lane);
    }
}

// =========================================================================
// 6. Fused FP32 SiLU(gate) * up -> DynamicGroup128 INT8
// =========================================================================
template <bool ALIGNED>
__global__ __launch_bounds__(kQuantThreads, 4)
void silu_mul_to_int8_g128_kernel(
    const __half* gate_up_fp16,
    int8_t* q_out,
    float* s_out,
    int32_t M,
    int32_t inter_size) {
    const int32_t m = static_cast<int32_t>(blockIdx.x);
    if (m >= M) {
        return;
    }

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int32_t num_groups = inter_size >> 7;
    const int32_t g_start = static_cast<int32_t>(blockIdx.y) * kQuantWarps + warp;
    const int32_t g_step = static_cast<int32_t>(gridDim.y) * kQuantWarps;
    const int64_t inter_v4 = static_cast<int64_t>(inter_size) >> 2;
    const int64_t row_base_v4 = static_cast<int64_t>(m) * 2 * inter_v4;
    const int64_t row_g_base = static_cast<int64_t>(m) * num_groups;

    for (int32_t g = g_start; g < num_groups; g += g_step) {
        const int64_t col_v4 = static_cast<int64_t>(g) * 32 + lane;
        float g0, g1, g2, g3;
        float u0, u1, u2, u3;
        load_f16x4<ALIGNED>(gate_up_fp16, row_base_v4 + col_v4, g0, g1, g2, g3);
        load_f16x4<ALIGNED>(gate_up_fp16, row_base_v4 + inter_v4 + col_v4, u0, u1, u2, u3);

        warp_quantize_group128_store<ALIGNED>(
            silu_f32(g0) * u0,
            silu_f32(g1) * u1,
            silu_f32(g2) * u2,
            silu_f32(g3) * u3,
            q_out,
            s_out,
            row_g_base + g,
            lane);
    }
}

// =========================================================================
// 7. GPU Flat Weight Repack: [E, N, K] -> [E, K/16, N, 16]
// =========================================================================
__global__ __launch_bounds__(256, 2)
void int8_repack_flat_weight_v16_kernel(
    const int4* src_v4,
    int4* dst_v4,
    int32_t num_experts,
    int32_t N,
    int32_t k_chunks) {
    __shared__ int4 s_tile[kRepackTile][kRepackTile + 1];

    const int32_t tx = static_cast<int32_t>(threadIdx.x);
    const int32_t ty = static_cast<int32_t>(threadIdx.y);
    const int32_t kc_base = static_cast<int32_t>(blockIdx.x) * kRepackTile;
    const int64_t N64 = static_cast<int64_t>(N);
    const int64_t kc64 = static_cast<int64_t>(k_chunks);

    for (int32_t e = static_cast<int32_t>(blockIdx.z);
         e < num_experts;
         e += static_cast<int32_t>(gridDim.z)) {
        const int64_t e_base = static_cast<int64_t>(e) * N64 * kc64;
        for (int32_t n_base = static_cast<int32_t>(blockIdx.y) * kRepackTile;
             n_base < N;
             n_base += static_cast<int32_t>(gridDim.y) * kRepackTile) {
            const int32_t n_in = n_base + ty;
            const int32_t kc_in = kc_base + tx;
            if (n_in < N && kc_in < k_chunks) {
                s_tile[ty][tx] = __ldg(src_v4 + e_base + static_cast<int64_t>(n_in) * kc64 + kc_in);
            }
            __syncthreads();

            const int32_t n_out = n_base + tx;
            const int32_t kc_out = kc_base + ty;
            if (n_out < N && kc_out < k_chunks) {
                dst_v4[e_base + static_cast<int64_t>(kc_out) * N64 + n_out] = s_tile[tx][ty];
            }
            __syncthreads();
        }
    }
}

__global__ __launch_bounds__(256, 2)
void int8_repack_flat_weight_byte_kernel(
    const int8_t* src_rowmajor,
    int8_t* dst_flat,
    int32_t num_experts,
    int32_t N,
    int32_t k_chunks) {
    const int64_t total_chunks =
        static_cast<int64_t>(num_experts) * static_cast<int64_t>(N) * static_cast<int64_t>(k_chunks);
    const int64_t stride = static_cast<int64_t>(gridDim.x) * 256;
    const int64_t N64 = static_cast<int64_t>(N);
    const int64_t kc64 = static_cast<int64_t>(k_chunks);
    const int64_t plane = N64 * kc64;

    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
         idx < total_chunks;
         idx += stride) {
        const int64_t e = idx / plane;
        const int64_t rem = idx - e * plane;
        const int64_t n = rem / kc64;
        const int64_t kc = rem - n * kc64;

        const int8_t* s_ptr = src_rowmajor + ((e * N64 + n) * kc64 + kc) * 16;
        int8_t* d_ptr = dst_flat + ((e * kc64 + kc) * N64 + n) * 16;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            d_ptr[j] = s_ptr[j];
        }
    }
}

// =========================================================================
// 8. Wave R1-B.2 New Fused HC Kernel (1): sm75_hc_down_inj_gemv_w8a16
//    - Grid: (ceil(lowrank/8) + (do_inj ? hc_count : 0), min(split_k, 65535), min(ceil(M/TILE_M), 65535))
//    - Blocks [0..n_blocks-1]: Split-K W8A16 GEMV into deterministic down_partial_fp32 [split_k, M, lowrank]
//      (e.g. lowrank=256, split_k=8 -> 256 CTAs saturating all 56 SMs on Tesla T10!)
//    - Blocks [n_blocks..n_blocks+hc_count-1] (at blockIdx.y==0): fused FP16 w_inj GEMV -> out_inj_fp16 [M, hc_count]
// =========================================================================
template <int TILE_M>
__global__ __launch_bounds__(kGemvThreads, 4)
void hc_down_inj_gemv_w8a16_kernel(
    const uint4* x_norm_u4,
    const int4* w_down_flat_v4,
    const float* w_down_scale,
    const uint4* w_inj_u4,
    float* down_partial_fp32,
    __half* out_inj_fp16,
    int32_t M,
    int32_t hc_hidden,
    int32_t lowrank,
    int32_t hc_count,
    int32_t bs_is_humming_layout,
    int32_t split_k,
    int32_t n_blocks) {
    constexpr int kTileGroups = (TILE_M <= 4) ? 8 : 4; // <= 8 KB FP16 SMEM (6-8 CTAs/SM!)
    constexpr int kTileU4 = kTileGroups * 16;
    constexpr int kU4Shift = ctz_pow2(kTileU4);
    constexpr int kU4Mask = kTileU4 - 1;

    __shared__ uint4 s_a[TILE_M * kTileU4];
    static_assert(
        sizeof(s_a) >= static_cast<size_t>(kGemvWarps) * TILE_M * 8 * sizeof(float),
        "s_a must fit reduction buffer");

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int32_t k_u4 = hc_hidden >> 3;
    const int32_t num_groups = hc_hidden >> 7;
    const int32_t bx = static_cast<int32_t>(blockIdx.x);

    // Branch B: Extra hc_count blocks compute out_inj_fp16[m, s] = x_norm[m] @ w_inj[s]^T (exact FP32)
    if (bx >= n_blocks) {
        if (blockIdx.y != 0) {
            return;
        }
        const int32_t s_idx = bx - n_blocks;
        if (s_idx >= hc_count || w_inj_u4 == nullptr || out_inj_fp16 == nullptr) {
            return;
        }
        const uint4* w_row = w_inj_u4 + static_cast<int64_t>(s_idx) * k_u4;
        float* s_inj_red = reinterpret_cast<float*>(s_a);

        for (int32_t m_base = static_cast<int32_t>(blockIdx.z) * TILE_M;
             m_base < M;
             m_base += static_cast<int32_t>(gridDim.z) * TILE_M) {
            const int32_t rem = M - m_base;
            const int32_t m_chunk = (rem < TILE_M) ? rem : TILE_M;

            float acc[TILE_M];
#pragma unroll
            for (int m = 0; m < TILE_M; ++m) {
                acc[m] = 0.0f;
            }

            // 2-stage software-pipelined LDG.E.128 cooperative dot product across 128 threads
            int32_t kv = tid;
            if (kv < k_u4) {
                uint4 w_cur = __ldg(w_row + kv);
                for (; kv + kGemvThreads < k_u4; kv += kGemvThreads) {
                    const uint4 w_nxt = __ldg(w_row + kv + kGemvThreads);
#pragma unroll
                    for (int m = 0; m < TILE_M; ++m) {
                        const int32_t m_src = (m < m_chunk) ? (m_base + m) : m_base;
                        const uint4 a_cur = __ldg(x_norm_u4 + static_cast<int64_t>(m_src) * k_u4 + kv);
                        acc[m] = dot_f16_u4_f32(a_cur, w_cur, acc[m]);
                    }
                    w_cur = w_nxt;
                }
#pragma unroll
                for (int m = 0; m < TILE_M; ++m) {
                    const int32_t m_src = (m < m_chunk) ? (m_base + m) : m_base;
                    const uint4 a_cur = __ldg(x_norm_u4 + static_cast<int64_t>(m_src) * k_u4 + kv);
                    acc[m] = dot_f16_u4_f32(a_cur, w_cur, acc[m]);
                }
            }

#pragma unroll
            for (int m = 0; m < TILE_M; ++m) {
                const float ws = warp_reduce_sum(acc[m]);
                if (lane == 0) {
                    s_inj_red[m * kGemvWarps + warp] = ws;
                }
            }
            __syncthreads();

            if (tid < m_chunk) {
                const float sum = (s_inj_red[tid * kGemvWarps + 0] + s_inj_red[tid * kGemvWarps + 1]) +
                                  (s_inj_red[tid * kGemvWarps + 2] + s_inj_red[tid * kGemvWarps + 3]);
                out_inj_fp16[static_cast<int64_t>(m_base + tid) * hc_count + s_idx] =
                    __float2half_rn(sum);
            }
            if (m_base + static_cast<int32_t>(gridDim.z) * TILE_M < M) {
                __syncthreads();
            }
        }
        return;
    }

    // Branch A: Split-K W8A16 GEMV for w_down_flat [hc_hidden/16, lowrank, 16] -> down_partial_fp32
    const int lane_n = lane & 7;
    const int lane_k = lane >> 3;
    const int32_t n = bx * 8 + lane_n;
    const bool n_valid = (n < lowrank);
    const int32_t n_bs = n_valid ? map_bscale_n(n, bs_is_humming_layout) : 0;
    const int64_t LR64 = static_cast<int64_t>(lowrank);
    const int64_t M64 = static_cast<int64_t>(M);
    const int64_t stride4 = LR64 << 2;
    const int64_t stride_w = static_cast<int64_t>(kGemvWarps * 8) * LR64;
    const int4 zero4 = make_int4(0, 0, 0, 0);
    const __half2 zero_h2 = u32_to_half2(0u);

    for (int32_t m_base = static_cast<int32_t>(blockIdx.z) * TILE_M;
         m_base < M;
         m_base += static_cast<int32_t>(gridDim.z) * TILE_M) {
        const int32_t rem = M - m_base;
        const int32_t m_chunk = (rem < TILE_M) ? rem : TILE_M;

        for (int32_t sk = static_cast<int32_t>(blockIdx.y);
             sk < split_k;
             sk += static_cast<int32_t>(gridDim.y)) {
            const int32_t g_start = static_cast<int32_t>((static_cast<int64_t>(num_groups) * sk) / split_k);
            const int32_t g_end = static_cast<int32_t>((static_cast<int64_t>(num_groups) * (sk + 1)) / split_k);

            float acc[TILE_M];
#pragma unroll
            for (int m = 0; m < TILE_M; ++m) {
                acc[m] = 0.0f;
            }

            for (int32_t g_tile = g_start; g_tile < g_end; g_tile += kTileGroups) {
                const int32_t g_rem = g_end - g_tile;
                const int32_t g_tile_cnt = (g_rem < kTileGroups) ? g_rem : kTileGroups;
                const int32_t u4_tile_cnt = g_tile_cnt << 4;

                const int32_t total_slots = TILE_M * kTileU4;
                for (int32_t idx = tid; idx < total_slots; idx += kGemvThreads) {
                    const int32_t lm = idx >> kU4Shift;
                    const int32_t j = idx & kU4Mask;
                    if (j < u4_tile_cnt) {
                        const int32_t m_src = (lm < m_chunk) ? (m_base + lm) : m_base;
                        s_a[idx] = __ldg(
                            x_norm_u4 + static_cast<int64_t>(m_src) * k_u4 + (g_tile * 16 + j));
                    }
                }
                __syncthreads();

                if (warp < g_tile_cnt) {
                    const int4* b_ptr =
                        w_down_flat_v4 + static_cast<int64_t>((g_tile + warp) * 8 + lane_k) * LR64 + n;
                    int4 b_lo = n_valid ? __ldg(b_ptr) : zero4;
                    int4 b_hi = n_valid ? __ldg(b_ptr + stride4) : zero4;
                    float b_sc128 = (lane_k == 0 && n_valid)
                        ? (__ldg(w_down_scale + static_cast<int64_t>(g_tile + warp) * LR64 + n_bs) * 128.0f)
                        : 0.0f;

                    for (int32_t lg = warp; lg < g_tile_cnt; lg += kGemvWarps) {
                        const bool has_next = (lg + kGemvWarps < g_tile_cnt);
                        const int4* b_next_ptr = b_ptr + stride_w;

                        __half2 hacc[TILE_M];
#pragma unroll
                        for (int m = 0; m < TILE_M; ++m) {
                            hacc[m] = zero_h2;
                        }
                        W8A16_ACCUM_V16_H2(s_a, lg * 8 + lane_k, b_lo, hacc, TILE_M, kTileU4);
                        if (has_next && n_valid) {
                            b_lo = __ldg(b_next_ptr);
                        }
                        W8A16_ACCUM_V16_H2(s_a, lg * 8 + lane_k + 4, b_hi, hacc, TILE_M, kTileU4);
                        float b_sc128_nxt = 0.0f;
                        if (has_next) {
                            if (n_valid) {
                                b_hi = __ldg(b_next_ptr + stride4);
                            }
                            if (lane_k == 0 && n_valid) {
                                b_sc128_nxt = __ldg(
                                    w_down_scale + static_cast<int64_t>(g_tile + lg + kGemvWarps) * LR64 + n_bs) * 128.0f;
                            }
                        }

#pragma unroll
                        for (int m = 0; m < TILE_M; ++m) {
                            const float2 f = __half22float2(hacc[m]);
                            float s = f.x + f.y;
                            s += __shfl_xor_sync(0xffffffffu, s, 16);
                            s += __shfl_xor_sync(0xffffffffu, s, 8);
                            if (lane_k == 0) {
                                acc[m] = fmaf(s, b_sc128, acc[m]);
                            }
                        }
                        b_ptr = b_next_ptr;
                        b_sc128 = b_sc128_nxt;
                    }
                }
                __syncthreads();
            }

            float* s_red = reinterpret_cast<float*>(s_a);
            if (lane_k == 0) {
#pragma unroll
                for (int m = 0; m < TILE_M; ++m) {
                    s_red[(warp * TILE_M + m) * 8 + lane_n] = acc[m];
                }
            }
            __syncthreads();

            if (tid < TILE_M * 8) {
                const int32_t lm = tid >> 3;
                const int32_t ln = tid & 7;
                const int32_t out_n = bx * 8 + ln;
                if (lm < m_chunk && out_n < lowrank) {
                    const int32_t base = lm * 8 + ln;
                    const int32_t ws = TILE_M * 8;
                    const float sum = (s_red[0 * ws + base] + s_red[1 * ws + base]) +
                                      (s_red[2 * ws + base] + s_red[3 * ws + base]);
                    down_partial_fp32[(static_cast<int64_t>(sk) * M64 + (m_base + lm)) * LR64 + out_n] = sum;
                }
            }
            if (sk + static_cast<int32_t>(gridDim.y) < split_k ||
                m_base + static_cast<int32_t>(gridDim.z) * TILE_M < M) {
                __syncthreads();
            }
        }
    }
}

__global__ __launch_bounds__(kGemvThreads, 4)
void hc_down_inj_gemv_w8a16_unaligned_kernel(
    const __half* x_norm_fp16,
    const int8_t* w_down_flat,
    const float* w_down_scale,
    const __half* w_inj_fp16,
    float* down_partial_fp32,
    __half* out_inj_fp16,
    int32_t M,
    int32_t hc_hidden,
    int32_t lowrank,
    int32_t hc_count,
    int32_t bs_is_humming_layout,
    int32_t split_k) {
    const int32_t n = static_cast<int32_t>(blockIdx.x) * kGemvThreads + static_cast<int32_t>(threadIdx.x);
    const int32_t num_groups = hc_hidden >> 7;
    const int64_t LR64 = static_cast<int64_t>(lowrank);
    const int64_t M64 = static_cast<int64_t>(M);

    if (n < lowrank) {
        const int32_t n_bs = map_bscale_n(n, bs_is_humming_layout);
        for (int32_t m = static_cast<int32_t>(blockIdx.z); m < M; m += static_cast<int32_t>(gridDim.z)) {
            const __half* a_row = x_norm_fp16 + static_cast<int64_t>(m) * hc_hidden;
            for (int32_t sk = static_cast<int32_t>(blockIdx.y);
                 sk < split_k;
                 sk += static_cast<int32_t>(gridDim.y)) {
                const int32_t g_start = static_cast<int32_t>((static_cast<int64_t>(num_groups) * sk) / split_k);
                const int32_t g_end = static_cast<int32_t>((static_cast<int64_t>(num_groups) * (sk + 1)) / split_k);
                float acc = 0.0f;
                for (int32_t g = g_start; g < g_end; ++g) {
                    float gsum = 0.0f;
                    for (int32_t sub = 0; sub < 8; ++sub) {
                        const int32_t kc = g * 8 + sub;
                        const __half* a_blk = a_row + kc * 16;
                        const int8_t* b_blk = w_down_flat + (static_cast<int64_t>(kc) * LR64 + n) * 16;
#pragma unroll
                        for (int j = 0; j < 16; ++j) {
                            gsum = fmaf(__half2float(a_blk[j]), static_cast<float>(b_blk[j]), gsum);
                        }
                    }
                    acc = fmaf(gsum, w_down_scale[static_cast<int64_t>(g) * LR64 + n_bs], acc);
                }
                down_partial_fp32[(static_cast<int64_t>(sk) * M64 + m) * LR64 + n] = acc;
            }
        }
    } else if (n < lowrank + hc_count && blockIdx.y == 0 && w_inj_fp16 != nullptr && out_inj_fp16 != nullptr) {
        const int32_t s = n - lowrank;
        const __half* w_row = w_inj_fp16 + static_cast<int64_t>(s) * hc_hidden;
        for (int32_t m = static_cast<int32_t>(blockIdx.z); m < M; m += static_cast<int32_t>(gridDim.z)) {
            const __half* a_row = x_norm_fp16 + static_cast<int64_t>(m) * hc_hidden;
            float acc = 0.0f;
            for (int32_t k = 0; k < hc_hidden; ++k) {
                acc = fmaf(__half2float(a_row[k]), __half2float(w_row[k]), acc);
            }
            out_inj_fp16[static_cast<int64_t>(m) * hc_count + s] = __float2half_rn(acc);
        }
    }
}

// =========================================================================
// 9. Wave R1-B.2 New Fused HC Kernel (2): sm75_hc_up_gate_mix_gemv_w8a16
//    - SMEM prologue: reduces down_partial_fp32[split_k, M, lowrank] -> silu(fp16(sum) / hc_count)
//      into FP16 s_down[TILE_M, 256] (<= 4 KB SMEM) — zero d_down_act / hc_silu_div DRAM traffic!
//    - 256 CTAs (hidden=2048 / 8 cols/CTA), 4 warps/CTA = 1 warp/stream s=0..3:
//      reads w_up_flat[lowrank/16, hc_count*hidden, 16] with 0x4800 PRMT + HFMA2 -> gate,
//      fuses sigmoid(fp16(gate)) * x_norm[m, s, c] and sums 4 streams in exact left-to-right order
//      ((t0 + t1) + t2) + t3 / hc_count -> out_block_in_fp16[M, hidden_size]!
// =========================================================================
template <int TILE_M>
__global__ __launch_bounds__(kGemvThreads, 4)
void hc_up_gate_mix_gemv_w8a16_kernel(
    const float* down_partial_fp32,
    const int4* w_up_flat_v4,
    const float* w_up_scale,
    const __half* x_norm_fp16,
    __half* out_block_in_fp16,
    int32_t M,
    int32_t hidden_size,
    int32_t lowrank,
    int32_t hc_count,
    int32_t bs_is_humming_layout,
    int32_t split_k) {
    constexpr int kTileGroups = 2;             // 256 elements = Qwen4 full lowrank resident!
    constexpr int kTileElems = kTileGroups * 128;
    constexpr int kTileU4 = kTileGroups * 16;  // 32 uint4 per row (<= 4 KB SMEM for TILE_M=8)
    constexpr int kTileH2 = kTileElems / 2;    // 128 __half2 per row

    __shared__ uint4 s_down[TILE_M * kTileU4];
    static_assert(
        sizeof(s_down) >= static_cast<size_t>(kGemvWarps) * TILE_M * 8 * sizeof(float),
        "s_down must fit 4-warp stream reduction buffer");

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int lane_c = lane & 7;
    const int lane_k = lane >> 3;

    const int32_t c = static_cast<int32_t>(blockIdx.x) * 8 + lane_c;
    const bool c_valid = (c < hidden_size);
    const int64_t H64 = static_cast<int64_t>(hidden_size);
    const int64_t N_tot = static_cast<int64_t>(hc_count) * H64;
    const int64_t LR64 = static_cast<int64_t>(lowrank);
    const int64_t M64 = static_cast<int64_t>(M);
    const int64_t stride4 = N_tot << 2;
    const int32_t num_groups = lowrank >> 7;
    const float f_hc = static_cast<float>(hc_count);
    const int4 zero4 = make_int4(0, 0, 0, 0);
    const __half2 zero_h2 = u32_to_half2(0u);
    __half2* s_down_h2 = reinterpret_cast<__half2*>(s_down);

    for (int32_t m_base = static_cast<int32_t>(blockIdx.y) * TILE_M;
         m_base < M;
         m_base += static_cast<int32_t>(gridDim.y) * TILE_M) {
        const int32_t rem = M - m_base;
        const int32_t m_chunk = (rem < TILE_M) ? rem : TILE_M;

        float mix_acc[TILE_M];
#pragma unroll
        for (int m = 0; m < TILE_M; ++m) {
            mix_acc[m] = 0.0f;
        }

        if (num_groups <= kTileGroups) {
            // Fast path (Qwen4 lowrank == 256): reduce down_partial_fp32 ONCE into s_down!
            const int32_t h2_cnt = lowrank >> 1;
            const int32_t total_h2 = TILE_M * kTileH2;
            for (int32_t idx = tid; idx < total_h2; idx += kGemvThreads) {
                const int32_t lm = idx >> 7;
                const int32_t h2i = idx & 127;
                if (h2i < h2_cnt) {
                    const int32_t m_src = (lm < m_chunk) ? (m_base + lm) : m_base;
                    const int32_t r0 = h2i << 1;
                    float sum0 = 0.0f;
                    float sum1 = 0.0f;
                    for (int32_t sk = 0; sk < split_k; ++sk) {
                        const int64_t off = (static_cast<int64_t>(sk) * M64 + m_src) * LR64 + r0;
                        sum0 += __ldg(down_partial_fp32 + off);
                        sum1 += __ldg(down_partial_fp32 + off + 1);
                    }
                    // Bit-exact with hc_ops.cu:752-756 & qwen4_full_ops.cu:465-466
                    const float v0 = __half2float(__float2half_rn(sum0)) / f_hc;
                    const float v1 = __half2float(__float2half_rn(sum1)) / f_hc;
                    s_down_h2[idx] = __float22half2_rn(make_float2(silu_f32(v0), silu_f32(v1)));
                }
            }
            __syncthreads();

            for (int32_t s = warp; s < hc_count; s += kGemvWarps) {
                const int32_t n = s * hidden_size + c;
                const int32_t n_bs = c_valid ? map_bscale_n(n, bs_is_humming_layout) : 0;
                const int4* b_ptr = w_up_flat_v4 + static_cast<int64_t>(lane_k) * N_tot + n;

                int4 b0 = c_valid ? __ldg(b_ptr) : zero4;
                b_ptr += stride4;
                int4 b1 = c_valid ? __ldg(b_ptr) : zero4;
                b_ptr += stride4;
                const float b_sc0 = (lane_k == 0 && c_valid)
                    ? (__ldg(w_up_scale + n_bs) * 128.0f)
                    : 0.0f;

                int4 b2 = zero4;
                int4 b3 = zero4;
                float b_sc1 = 0.0f;
                if (num_groups > 1) {
                    if (c_valid) {
                        b2 = __ldg(b_ptr);
                        b3 = __ldg(b_ptr + stride4);
                    }
                    if (lane_k == 0 && c_valid) {
                        b_sc1 = __ldg(w_up_scale + N_tot + n_bs) * 128.0f;
                    }
                }

                float gate_f[TILE_M];
                __half2 hacc[TILE_M];
#pragma unroll
                for (int m = 0; m < TILE_M; ++m) {
                    gate_f[m] = 0.0f;
                    hacc[m] = zero_h2;
                }
                W8A16_ACCUM_V16_H2(s_down, lane_k, b0, hacc, TILE_M, kTileU4);
                W8A16_ACCUM_V16_H2(s_down, lane_k + 4, b1, hacc, TILE_M, kTileU4);
#pragma unroll
                for (int m = 0; m < TILE_M; ++m) {
                    const float2 f = __half22float2(hacc[m]);
                    float sv = f.x + f.y;
                    sv += __shfl_xor_sync(0xffffffffu, sv, 16);
                    sv += __shfl_xor_sync(0xffffffffu, sv, 8);
                    if (lane_k == 0) {
                        gate_f[m] = sv * b_sc0;
                    }
                    hacc[m] = zero_h2;
                }

                if (num_groups > 1) {
                    W8A16_ACCUM_V16_H2(s_down, 8 + lane_k, b2, hacc, TILE_M, kTileU4);
                    W8A16_ACCUM_V16_H2(s_down, 12 + lane_k, b3, hacc, TILE_M, kTileU4);
#pragma unroll
                    for (int m = 0; m < TILE_M; ++m) {
                        const float2 f = __half22float2(hacc[m]);
                        float sv = f.x + f.y;
                        sv += __shfl_xor_sync(0xffffffffu, sv, 16);
                        sv += __shfl_xor_sync(0xffffffffu, sv, 8);
                        if (lane_k == 0) {
                            gate_f[m] = fmaf(sv, b_sc1, gate_f[m]);
                        }
                    }
                }

                if (lane_k == 0 && c_valid) {
#pragma unroll
                    for (int m = 0; m < TILE_M; ++m) {
                        if (m < m_chunk) {
                            const float gh = __half2float(__float2half_rn(gate_f[m]));
                            const float xv = __half2float(ldg_half(
                                x_norm_fp16 +
                                (static_cast<int64_t>(m_base + m) * hc_count + s) * H64 + c));
                            mix_acc[m] += sigmoid_f32(gh) * xv;
                        }
                    }
                }
            }
            __syncthreads();
        } else {
            // General path (lowrank > 256): stream-batched tiling over lowrank in chunks of 256
            for (int32_t s_base = 0; s_base < hc_count; s_base += kGemvWarps) {
                const int32_t s = s_base + warp;
                const bool s_valid = (s < hc_count) && c_valid;
                const int32_t n = (s < hc_count) ? (s * hidden_size + c) : 0;
                const int32_t n_bs = s_valid ? map_bscale_n(n, bs_is_humming_layout) : 0;

                float gate_f[TILE_M];
#pragma unroll
                for (int m = 0; m < TILE_M; ++m) {
                    gate_f[m] = 0.0f;
                }

                for (int32_t g_tile = 0; g_tile < num_groups; g_tile += kTileGroups) {
                    const int32_t g_rem = num_groups - g_tile;
                    const int32_t g_tile_cnt = (g_rem < kTileGroups) ? g_rem : kTileGroups;
                    const int32_t h2_cnt = g_tile_cnt << 6;
                    const int32_t total_h2 = TILE_M * kTileH2;
                    for (int32_t idx = tid; idx < total_h2; idx += kGemvThreads) {
                        const int32_t lm = idx >> 7;
                        const int32_t h2i = idx & 127;
                        if (h2i < h2_cnt) {
                            const int32_t m_src = (lm < m_chunk) ? (m_base + lm) : m_base;
                            const int32_t r0 = g_tile * 128 + (h2i << 1);
                            float sum0 = 0.0f;
                            float sum1 = 0.0f;
                            for (int32_t sk = 0; sk < split_k; ++sk) {
                                const int64_t off =
                                    (static_cast<int64_t>(sk) * M64 + m_src) * LR64 + r0;
                                sum0 += __ldg(down_partial_fp32 + off);
                                sum1 += __ldg(down_partial_fp32 + off + 1);
                            }
                            const float v0 = __half2float(__float2half_rn(sum0)) / f_hc;
                            const float v1 = __half2float(__float2half_rn(sum1)) / f_hc;
                            s_down_h2[idx] = __float22half2_rn(
                                make_float2(silu_f32(v0), silu_f32(v1)));
                        }
                    }
                    __syncthreads();

                    const int4* b_ptr =
                        w_up_flat_v4 + static_cast<int64_t>(g_tile * 8 + lane_k) * N_tot + n;
                    int4 b0 = s_valid ? __ldg(b_ptr) : zero4;
                    b_ptr += stride4;
                    int4 b1 = s_valid ? __ldg(b_ptr) : zero4;
                    b_ptr += stride4;
                    const float b_sc0 = (lane_k == 0 && s_valid)
                        ? (__ldg(w_up_scale + static_cast<int64_t>(g_tile) * N_tot + n_bs) * 128.0f)
                        : 0.0f;

                    int4 b2 = zero4;
                    int4 b3 = zero4;
                    float b_sc1 = 0.0f;
                    if (g_tile_cnt > 1) {
                        if (s_valid) {
                            b2 = __ldg(b_ptr);
                            b3 = __ldg(b_ptr + stride4);
                        }
                        if (lane_k == 0 && s_valid) {
                            b_sc1 = __ldg(
                                w_up_scale + static_cast<int64_t>(g_tile + 1) * N_tot + n_bs) * 128.0f;
                        }
                    }

                    __half2 hacc[TILE_M];
#pragma unroll
                    for (int m = 0; m < TILE_M; ++m) {
                        hacc[m] = zero_h2;
                    }
                    W8A16_ACCUM_V16_H2(s_down, lane_k, b0, hacc, TILE_M, kTileU4);
                    W8A16_ACCUM_V16_H2(s_down, lane_k + 4, b1, hacc, TILE_M, kTileU4);
#pragma unroll
                    for (int m = 0; m < TILE_M; ++m) {
                        const float2 f = __half22float2(hacc[m]);
                        float sv = f.x + f.y;
                        sv += __shfl_xor_sync(0xffffffffu, sv, 16);
                        sv += __shfl_xor_sync(0xffffffffu, sv, 8);
                        if (lane_k == 0 && s_valid) {
                            gate_f[m] = fmaf(sv, b_sc0, gate_f[m]);
                        }
                        hacc[m] = zero_h2;
                    }

                    if (g_tile_cnt > 1) {
                        W8A16_ACCUM_V16_H2(s_down, 8 + lane_k, b2, hacc, TILE_M, kTileU4);
                        W8A16_ACCUM_V16_H2(s_down, 12 + lane_k, b3, hacc, TILE_M, kTileU4);
#pragma unroll
                        for (int m = 0; m < TILE_M; ++m) {
                            const float2 f = __half22float2(hacc[m]);
                            float sv = f.x + f.y;
                            sv += __shfl_xor_sync(0xffffffffu, sv, 16);
                            sv += __shfl_xor_sync(0xffffffffu, sv, 8);
                            if (lane_k == 0 && s_valid) {
                                gate_f[m] = fmaf(sv, b_sc1, gate_f[m]);
                            }
                        }
                    }
                    __syncthreads();
                }

                if (lane_k == 0 && s_valid) {
#pragma unroll
                    for (int m = 0; m < TILE_M; ++m) {
                        if (m < m_chunk) {
                            const float gh = __half2float(__float2half_rn(gate_f[m]));
                            const float xv = __half2float(ldg_half(
                                x_norm_fp16 +
                                (static_cast<int64_t>(m_base + m) * hc_count + s) * H64 + c));
                            mix_acc[m] += sigmoid_f32(gh) * xv;
                        }
                    }
                }
            }
        }

        // Cross-stream reduction in exact left-to-right order (((t0 + t1) + t2) + t3) / hc_count
        float* s_red = reinterpret_cast<float*>(s_down);
        if (lane_k == 0) {
#pragma unroll
            for (int m = 0; m < TILE_M; ++m) {
                s_red[(warp * TILE_M + m) * 8 + lane_c] = mix_acc[m];
            }
        }
        __syncthreads();

        if (tid < TILE_M * 8) {
            const int32_t lm = tid >> 3;
            const int32_t lc = tid & 7;
            const int32_t out_c = static_cast<int32_t>(blockIdx.x) * 8 + lc;
            if (lm < m_chunk && out_c < hidden_size) {
                const int32_t base = lm * 8 + lc;
                const int32_t ws = TILE_M * 8;
                const float t0 = s_red[0 * ws + base];
                const float t1 = s_red[1 * ws + base];
                const float t2 = s_red[2 * ws + base];
                const float t3 = s_red[3 * ws + base];
                const float sum = ((t0 + t1) + t2) + t3;
                out_block_in_fp16[static_cast<int64_t>(m_base + lm) * H64 + out_c] =
                    __float2half_rn(sum / f_hc);
            }
        }
        if (m_base + static_cast<int32_t>(gridDim.y) * TILE_M < M) {
            __syncthreads();
        }
    }
}

__global__ __launch_bounds__(kGemvThreads, 4)
void hc_up_gate_mix_gemv_w8a16_unaligned_kernel(
    const float* down_partial_fp32,
    const int8_t* w_up_flat,
    const float* w_up_scale,
    const __half* x_norm_fp16,
    __half* out_block_in_fp16,
    int32_t M,
    int32_t hidden_size,
    int32_t lowrank,
    int32_t hc_count,
    int32_t bs_is_humming_layout,
    int32_t split_k) {
    const int32_t c = static_cast<int32_t>(blockIdx.x) * kGemvThreads + static_cast<int32_t>(threadIdx.x);
    if (c >= hidden_size) {
        return;
    }
    const int64_t H64 = static_cast<int64_t>(hidden_size);
    const int64_t N_tot = static_cast<int64_t>(hc_count) * H64;
    const int64_t LR64 = static_cast<int64_t>(lowrank);
    const int64_t M64 = static_cast<int64_t>(M);
    const int32_t num_groups = lowrank >> 7;
    const float f_hc = static_cast<float>(hc_count);

    for (int32_t m = static_cast<int32_t>(blockIdx.y); m < M; m += static_cast<int32_t>(gridDim.y)) {
        float mix_acc = 0.0f;
        for (int32_t s = 0; s < hc_count; ++s) {
            const int32_t n = s * hidden_size + c;
            const int32_t n_bs = map_bscale_n(n, bs_is_humming_layout);
            float gate = 0.0f;
            for (int32_t g = 0; g < num_groups; ++g) {
                float gsum = 0.0f;
                for (int32_t sub = 0; sub < 8; ++sub) {
                    const int32_t kc = g * 8 + sub;
                    const int8_t* b_blk = w_up_flat + (static_cast<int64_t>(kc) * N_tot + n) * 16;
                    for (int32_t j = 0; j < 16; ++j) {
                        const int32_t r = kc * 16 + j;
                        float psum = 0.0f;
                        for (int32_t sk = 0; sk < split_k; ++sk) {
                            psum += down_partial_fp32[(static_cast<int64_t>(sk) * M64 + m) * LR64 + r];
                        }
                        const float v = __half2float(__float2half_rn(psum)) / f_hc;
                        const float act = __half2float(__float2half_rn(silu_f32(v)));
                        gsum = fmaf(act, static_cast<float>(b_blk[j]), gsum);
                    }
                }
                gate = fmaf(gsum, w_up_scale[static_cast<int64_t>(g) * N_tot + n_bs], gate);
            }
            const float gh = __half2float(__float2half_rn(gate));
            const float xv = __half2float(
                x_norm_fp16[(static_cast<int64_t>(m) * hc_count + s) * H64 + c]);
            mix_acc += sigmoid_f32(gh) * xv;
        }
        out_block_in_fp16[static_cast<int64_t>(m) * H64 + c] = __float2half_rn(mix_acc / f_hc);
    }
}

// =========================================================================
// 9b. Final Track I Prefill Closure: SM75 Tensor-Core m16n8k8 Fused
//     hc_silu_div(d_down/4) + w_up(INT8 G128) + hc_gate_mix(sigmoid*x_norm/4)
//     Triggered ONLY by split_k == -1 sentinel in sm75_hc_up_gate_mix_gemv_w8a16.
//     BM=32, BN=64, BK=64, 4 warps (2x2 warp tiling = 16x32/warp), 0 B LMEM, 0 B STACK.
//     SMEM = sA[32][264] (16,896 B) + sB[64][72] (9,216 B) = 26,112 B (25.5 KiB -> 2 CTAs/SM!).
//     When lowrank <= 256 (Qwen4=256), sA is computed ONCE across all 4 HC streams!
// =========================================================================
constexpr int kHcTcBM = 32;
constexpr int kHcTcBN = 64;
constexpr int kHcTcBK = 64;
constexpr int kHcTcMaxResK = 256;
constexpr int kHcTcAStride = kHcTcMaxResK + 8;  // 264 halfs = 528 B (16B-aligned, 0 bank conflicts)
constexpr int kHcTcBStride = kHcTcBK + 8;       // 72 halfs = 144 B (16B-aligned, 0 bank conflicts)
constexpr size_t kHcTcSmemBytes =
    kHcTcBM * kHcTcAStride * sizeof(__half) + kHcTcBN * kHcTcBStride * sizeof(__half);
static_assert(kHcTcSmemBytes == 26112 && kHcTcSmemBytes <= 28 * 1024,
              "HC Prefill TC SMEM must be 26,112 B <= 28 KiB for 2 CTAs/SM on SM75");

__device__ __forceinline__ uint32_t hc_tc_smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void hc_tc_ldsm_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(hc_tc_smem_u32(p)));
}

__device__ __forceinline__ void hc_tc_mma1688_f16(
    float* d, uint32_t a0, uint32_t a1, uint32_t b0) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(b0));
}

__device__ __forceinline__ float hc_tc_sigmoid_ptx(float x) {
    const float nx = fminf(fmaxf(-x * 1.44269504088896340736f, -100.0f), 100.0f);
    float e, r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(nx));
    const float denom = 1.0f + e;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(denom));
    return r * fmaf(-denom, r, 2.0f);
}

__device__ __forceinline__ uint32_t hc_tc_silu_div4_h2_u32(uint32_t u) {
    const float2 f = __half22float2(u32_to_half2(u));
    const float v0 = f.x * 0.25f, v1 = f.y * 0.25f;
    return half2_to_u32(__floats2half2_rn(v0 * hc_tc_sigmoid_ptx(v0), v1 * hc_tc_sigmoid_ptx(v1)));
}

__device__ __forceinline__ void hc_tc_load_sa_slice64(
    const __half* __restrict__ d_down, __half (*sA)[kHcTcAStride],
    int32_t m0, int32_t M, int32_t lowrank, int32_t k0, int32_t dst_k_off, int tid) {
    const int g16 = tid >> 3, k_col = (tid & 7) * 8;
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
    for (int step = 0; step < 2; ++step) {
        const int r = step * 16 + g16;
        uint4 val = zero4;
        if (m0 + r < M) {
            const uint4 raw = __ldg(reinterpret_cast<const uint4*>(
                d_down + static_cast<int64_t>(m0 + r) * lowrank + k0 + k_col));
            val.x = hc_tc_silu_div4_h2_u32(raw.x);
            val.y = hc_tc_silu_div4_h2_u32(raw.y);
            val.z = hc_tc_silu_div4_h2_u32(raw.z);
            val.w = hc_tc_silu_div4_h2_u32(raw.w);
        }
        *reinterpret_cast<uint4*>(&sA[r][dst_k_off + k_col]) = val;
    }
}

__device__ __forceinline__ void hc_tc_load_sb_slice64(
    const int4* __restrict__ w_up_v4, const float* __restrict__ w_up_scale,
    __half (*sB)[kHcTcBStride], int32_t h0, int32_t hidden_size,
    int32_t s, int32_t k0, int32_t bs_is_humming_layout, int tid) {
    const int n_loc = tid & 63, kc_half = tid >> 6;
    const int64_t N_tot = static_cast<int64_t>(hidden_size) * 4;
    const int32_t n = s * hidden_size + h0 + n_loc;
    const int32_t n_bs = map_bscale_n(n, bs_is_humming_layout);
    const __half2 sc_h2 = __float2half2_rn(
        __ldg(w_up_scale + static_cast<int64_t>(k0 >> 7) * N_tot + n_bs) * 128.0f);
#pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
        const int32_t kc_loc = kc_half * 2 + sub;
        const int4 w16 = __ldg(w_up_v4 + static_cast<int64_t>((k0 >> 4) + kc_loc) * N_tot + n);
        __half2 w0, w1, w2, w3, w4, w5, w6, w7;
        unpack_s8x4_to_h2x2(w16.x, w0, w1);
        unpack_s8x4_to_h2x2(w16.y, w2, w3);
        unpack_s8x4_to_h2x2(w16.z, w4, w5);
        unpack_s8x4_to_h2x2(w16.w, w6, w7);
        *reinterpret_cast<uint4*>(&sB[n_loc][kc_loc * 16 + 0]) = make_uint4(
            half2_to_u32(__hmul2(w0, sc_h2)), half2_to_u32(__hmul2(w1, sc_h2)),
            half2_to_u32(__hmul2(w2, sc_h2)), half2_to_u32(__hmul2(w3, sc_h2)));
        *reinterpret_cast<uint4*>(&sB[n_loc][kc_loc * 16 + 8]) = make_uint4(
            half2_to_u32(__hmul2(w4, sc_h2)), half2_to_u32(__hmul2(w5, sc_h2)),
            half2_to_u32(__hmul2(w6, sc_h2)), half2_to_u32(__hmul2(w7, sc_h2)));
    }
}

__device__ __forceinline__ void hc_tc_mma_step64(
    __half (*sA)[kHcTcAStride], __half (*sB)[kHcTcBStride],
    float (&gate_acc)[4][4], int32_t m_base_w, int32_t n_base_w,
    int32_t sa_k_off, int j, int i) {
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        uint32_t a0, a1, a2, a3;
        hc_tc_ldsm_x4(a0, a1, a2, a3,
                      &sA[m_base_w + i + (j & 1) * 8][sa_k_off + ks * 16 + (j >> 1) * 8]);
#pragma unroll
        for (int np = 0; np < 2; ++np) {
            uint32_t b0, b1, b2, b3;
            hc_tc_ldsm_x4(b0, b1, b2, b3,
                          &sB[n_base_w + np * 16 + (j >> 1) * 8 + i][ks * 16 + (j & 1) * 8]);
            hc_tc_mma1688_f16(gate_acc[np * 2 + 0], a0, a1, b0);
            hc_tc_mma1688_f16(gate_acc[np * 2 + 1], a0, a1, b2);
            hc_tc_mma1688_f16(gate_acc[np * 2 + 0], a2, a3, b1);
            hc_tc_mma1688_f16(gate_acc[np * 2 + 1], a2, a3, b3);
        }
    }
}

__device__ __forceinline__ void hc_tc_accum_stream_mix(
    const __half* __restrict__ x_norm_fp16, const float (&gate_acc)[4][4],
    float (&mix_acc)[4][4], int32_t m0, int32_t M, int32_t h0, int32_t hidden_size,
    int32_t s, int32_t m_base_w, int32_t n_base_w, int gq, int tq) {
    const int64_t H64 = static_cast<int64_t>(hidden_size);
    const int32_t r0 = m0 + m_base_w + gq, r1 = r0 + 8;
    const bool v0 = (r0 < M), v1 = (r1 < M);
    const int64_t base0 = (static_cast<int64_t>(r0) * 4 + s) * H64 + h0 + n_base_w + tq * 2;
    const int64_t base1 = (static_cast<int64_t>(r1) * 4 + s) * H64 + h0 + n_base_w + tq * 2;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int32_t col_off = nt * 8;
        if (v0) {
            const float2 xf = __half22float2(
                __ldg(reinterpret_cast<const __half2*>(x_norm_fp16 + base0 + col_off)));
            const float g0 = __half2float(__float2half_rn(gate_acc[nt][0]));
            const float g1 = __half2float(__float2half_rn(gate_acc[nt][1]));
            mix_acc[nt][0] = fmaf(hc_tc_sigmoid_ptx(g0), xf.x, mix_acc[nt][0]);
            mix_acc[nt][1] = fmaf(hc_tc_sigmoid_ptx(g1), xf.y, mix_acc[nt][1]);
        }
        if (v1) {
            const float2 xf = __half22float2(
                __ldg(reinterpret_cast<const __half2*>(x_norm_fp16 + base1 + col_off)));
            const float g2 = __half2float(__float2half_rn(gate_acc[nt][2]));
            const float g3 = __half2float(__float2half_rn(gate_acc[nt][3]));
            mix_acc[nt][2] = fmaf(hc_tc_sigmoid_ptx(g2), xf.x, mix_acc[nt][2]);
            mix_acc[nt][3] = fmaf(hc_tc_sigmoid_ptx(g3), xf.y, mix_acc[nt][3]);
        }
    }
}

__global__ __launch_bounds__(kGemvThreads, 2)
void hc_up_gate_mix_prefill_tc_sm75_kernel(
    const __half* __restrict__ d_down_fp16,
    const int4* __restrict__ w_up_flat_v4,
    const float* __restrict__ w_up_scale,
    const __half* __restrict__ x_norm_fp16,
    __half* __restrict__ out_block_in_fp16,
    int32_t M,
    int32_t hidden_size,
    int32_t lowrank,
    int32_t bs_is_humming_layout) {
    __shared__ __align__(16) __half sA[kHcTcBM][kHcTcAStride];
    __shared__ __align__(16) __half sB[kHcTcBN][kHcTcBStride];

    const int tid = static_cast<int>(threadIdx.x);
    const int wp = tid >> 5, lane = tid & 31;
    const int gq = lane >> 2, tq = lane & 3, j = lane >> 3, i = lane & 7;
    const int32_t m_base_w = (wp >> 1) * 16, n_base_w = (wp & 1) * 32;
    const int32_t h0 = static_cast<int32_t>(blockIdx.x) * kHcTcBN;
    if (h0 >= hidden_size) return;
    const int64_t H64 = static_cast<int64_t>(hidden_size);
    const bool resident_a = (lowrank <= kHcTcMaxResK);

    for (int32_t m0 = static_cast<int32_t>(blockIdx.y) * kHcTcBM;
         m0 < M;
         m0 += static_cast<int32_t>(gridDim.y) * kHcTcBM) {
        float mix_acc[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            mix_acc[nt][0] = mix_acc[nt][1] = mix_acc[nt][2] = mix_acc[nt][3] = 0.0f;
        }

        if (resident_a) {
            for (int32_t k0 = 0; k0 < lowrank; k0 += kHcTcBK) {
                hc_tc_load_sa_slice64(d_down_fp16, sA, m0, M, lowrank, k0, k0, tid);
            }
            __syncthreads();
        }

#pragma unroll
        for (int32_t s = 0; s < 4; ++s) {
            float gate_acc[4][4];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                gate_acc[nt][0] = gate_acc[nt][1] = gate_acc[nt][2] = gate_acc[nt][3] = 0.0f;
            }
            for (int32_t k0 = 0; k0 < lowrank; k0 += kHcTcBK) {
                if (!resident_a) {
                    hc_tc_load_sa_slice64(d_down_fp16, sA, m0, M, lowrank, k0, 0, tid);
                }
                hc_tc_load_sb_slice64(
                    w_up_flat_v4, w_up_scale, sB, h0, hidden_size, s, k0, bs_is_humming_layout, tid);
                __syncthreads();
                hc_tc_mma_step64(sA, sB, gate_acc, m_base_w, n_base_w, resident_a ? k0 : 0, j, i);
                __syncthreads();
            }
            hc_tc_accum_stream_mix(
                x_norm_fp16, gate_acc, mix_acc, m0, M, h0, hidden_size, s, m_base_w, n_base_w, gq, tq);
        }

        const int32_t r0 = m0 + m_base_w + gq, r1 = r0 + 8;
        const int64_t ob0 = static_cast<int64_t>(r0) * H64 + h0 + n_base_w + tq * 2;
        const int64_t ob1 = static_cast<int64_t>(r1) * H64 + h0 + n_base_w + tq * 2;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int32_t col_off = nt * 8;
            if (r0 < M) {
                *reinterpret_cast<__half2*>(out_block_in_fp16 + ob0 + col_off) =
                    __floats2half2_rn(mix_acc[nt][0] * 0.25f, mix_acc[nt][1] * 0.25f);
            }
            if (r1 < M) {
                *reinterpret_cast<__half2*>(out_block_in_fp16 + ob1 + col_off) =
                    __floats2half2_rn(mix_acc[nt][2] * 0.25f, mix_acc[nt][3] * 0.25f);
            }
        }
    }
}

// =========================================================================
// 10. Wave R1-B.2 New Fused HC Kernel (3): sm75_hc_combine_norm_to_int8_g128 (Plan A)
//     Exact parity with qwen4_full_ops.cu:252-336 hc_combine_norm_fp16 (per-stream (1+w) RMSNorm),
//     plus fused DynamicGroup128 (q_out, s_out) quantization in a single pass for hidden_size <= 4096.
//     NO __restrict__ on residual_fp16 / out_res_fp16 (in-place aliasing supported safely!).
// =========================================================================
template <bool ALIGNED>
__global__ __launch_bounds__(kNormThreads)
void hc_combine_norm_to_int8_g128_singlepass_kernel(
    const __half* residual_fp16,
    const __half* block_out_fp16,
    const __half* inj_logits_fp16,
    const __half* norm_weight_fp16,
    __half* out_res_fp16,
    __half* x_norm_fp16_out,
    int8_t* q_out,
    float* s_out,
    int32_t M,
    int32_t hidden_size,
    int32_t hc_count,
    float eps) {
    __shared__ float s_warps[kNormWarps];
    __shared__ float s_inj;
    __shared__ float s_rrms;

    const int32_t t = static_cast<int32_t>(blockIdx.x);
    if (t >= M) {
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int32_t num_groups = hidden_size >> 7;
    const int64_t t_g_base = static_cast<int64_t>(t) * num_groups;
    const bool do_combine = (block_out_fp16 != nullptr);
    const bool write_res_copy = (out_res_fp16 != nullptr && out_res_fp16 != residual_fp16);

    const int32_t g0 = warp;
    const int32_t g1 = warp + kNormWarps;
    const bool has_g0 = (g0 < num_groups);
    const bool has_g1 = (g1 < num_groups);

    for (int32_t s = static_cast<int32_t>(blockIdx.y);
         s < hc_count;
         s += static_cast<int32_t>(gridDim.y)) {
        if (tid == 0) {
            if (do_combine) {
                if (inj_logits_fp16 != nullptr) {
                    const float logit = __half2float(
                        inj_logits_fp16[static_cast<int64_t>(t) * hc_count + s]);
                    s_inj = 2.0f / (1.0f + expf(-logit / static_cast<float>(hc_count)));
                } else {
                    s_inj = 1.0f;
                }
            } else {
                s_inj = 0.0f;
            }
        }
        __syncthreads();

        const float inj = s_inj;
        const int64_t ts_g_base = (static_cast<int64_t>(t) * hc_count + s) * num_groups;

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
        float sq = 0.0f;

        if (has_g0) {
            const int64_t ts_idx4 = (ts_g_base + g0) * 32 + lane;
            __half2 hr0, hr1;
            if (do_combine) {
                float r0, r1, r2, r3;
                float u0, u1, u2, u3;
                load_f16x4<ALIGNED>(residual_fp16, ts_idx4, r0, r1, r2, r3);
                load_f16x4<ALIGNED>(block_out_fp16, (t_g_base + g0) * 32 + lane, u0, u1, u2, u3);
                hr0 = __float22half2_rn(make_float2(r0 + inj * u0, r1 + inj * u1));
                hr1 = __float22half2_rn(make_float2(r2 + inj * u2, r3 + inj * u3));
                if (out_res_fp16 != nullptr) {
                    store_f16x4_h2<ALIGNED>(out_res_fp16, ts_idx4, hr0, hr1);
                }
            } else {
                load_f16x4_h2<ALIGNED>(residual_fp16, ts_idx4, hr0, hr1);
                if (write_res_copy) {
                    store_f16x4_h2<ALIGNED>(out_res_fp16, ts_idx4, hr0, hr1);
                }
            }
            const float2 hf0 = __half22float2(hr0);
            const float2 hf1 = __half22float2(hr1);
            a0 = hf0.x;
            a1 = hf0.y;
            a2 = hf1.x;
            a3 = hf1.y;
            sq = a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3;
        }

        if (has_g1) {
            const int64_t ts_idx4 = (ts_g_base + g1) * 32 + lane;
            __half2 hr0, hr1;
            if (do_combine) {
                float r0, r1, r2, r3;
                float u0, u1, u2, u3;
                load_f16x4<ALIGNED>(residual_fp16, ts_idx4, r0, r1, r2, r3);
                load_f16x4<ALIGNED>(block_out_fp16, (t_g_base + g1) * 32 + lane, u0, u1, u2, u3);
                hr0 = __float22half2_rn(make_float2(r0 + inj * u0, r1 + inj * u1));
                hr1 = __float22half2_rn(make_float2(r2 + inj * u2, r3 + inj * u3));
                if (out_res_fp16 != nullptr) {
                    store_f16x4_h2<ALIGNED>(out_res_fp16, ts_idx4, hr0, hr1);
                }
            } else {
                load_f16x4_h2<ALIGNED>(residual_fp16, ts_idx4, hr0, hr1);
                if (write_res_copy) {
                    store_f16x4_h2<ALIGNED>(out_res_fp16, ts_idx4, hr0, hr1);
                }
            }
            const float2 hf0 = __half22float2(hr0);
            const float2 hf1 = __half22float2(hr1);
            b0 = hf0.x;
            b1 = hf0.y;
            b2 = hf1.x;
            b3 = hf1.y;
            sq += b0 * b0 + b1 * b1 + b2 * b2 + b3 * b3;
        }

        const float total_sq = block_reduce_sum_512(sq, s_warps);
        if (tid == 0) {
            s_rrms = rsqrtf(total_sq / static_cast<float>(hidden_size) + eps);
        }
        __syncthreads();

        const float rrms = s_rrms;
        const int64_t s_g_base = static_cast<int64_t>(s) * num_groups;

        if (has_g0) {
            float w0, w1, w2, w3;
            load_f16x4_ro<ALIGNED>(norm_weight_fp16, (s_g_base + g0) * 32 + lane, w0, w1, w2, w3);
            const __half2 xn0 = __float22half2_rn(
                make_float2(a0 * rrms * (1.0f + w0), a1 * rrms * (1.0f + w1)));
            const __half2 xn1 = __float22half2_rn(
                make_float2(a2 * rrms * (1.0f + w2), a3 * rrms * (1.0f + w3)));
            store_f16x4_h2<ALIGNED>(x_norm_fp16_out, (ts_g_base + g0) * 32 + lane, xn0, xn1);
            const float2 qf0 = __half22float2(xn0);
            const float2 qf1 = __half22float2(xn1);
            warp_quantize_group128_store<ALIGNED>(
                qf0.x, qf0.y, qf1.x, qf1.y, q_out, s_out, ts_g_base + g0, lane);
        }
        if (has_g1) {
            float w0, w1, w2, w3;
            load_f16x4_ro<ALIGNED>(norm_weight_fp16, (s_g_base + g1) * 32 + lane, w0, w1, w2, w3);
            const __half2 xn0 = __float22half2_rn(
                make_float2(b0 * rrms * (1.0f + w0), b1 * rrms * (1.0f + w1)));
            const __half2 xn1 = __float22half2_rn(
                make_float2(b2 * rrms * (1.0f + w2), b3 * rrms * (1.0f + w3)));
            store_f16x4_h2<ALIGNED>(x_norm_fp16_out, (ts_g_base + g1) * 32 + lane, xn0, xn1);
            const float2 qf0 = __half22float2(xn0);
            const float2 qf1 = __half22float2(xn1);
            warp_quantize_group128_store<ALIGNED>(
                qf0.x, qf0.y, qf1.x, qf1.y, q_out, s_out, ts_g_base + g1, lane);
        }

        if (s + static_cast<int32_t>(gridDim.y) < hc_count) {
            __syncthreads();
        }
    }
}

template <bool ALIGNED>
__global__ __launch_bounds__(kNormThreads)
void hc_combine_norm_to_int8_g128_twopass_kernel(
    const __half* residual_fp16,
    const __half* block_out_fp16,
    const __half* inj_logits_fp16,
    const __half* norm_weight_fp16,
    __half* out_res_fp16,
    __half* x_norm_fp16_out,
    int8_t* q_out,
    float* s_out,
    int32_t M,
    int32_t hidden_size,
    int32_t hc_count,
    float eps) {
    __shared__ float s_warps[kNormWarps];
    __shared__ float s_inj;
    __shared__ float s_rrms;

    const int32_t t = static_cast<int32_t>(blockIdx.x);
    if (t >= M) {
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int32_t num_groups = hidden_size >> 7;
    const int64_t t_g_base = static_cast<int64_t>(t) * num_groups;
    const bool do_combine = (block_out_fp16 != nullptr);
    const bool write_res_copy = (out_res_fp16 != nullptr && out_res_fp16 != residual_fp16);

    for (int32_t s = static_cast<int32_t>(blockIdx.y);
         s < hc_count;
         s += static_cast<int32_t>(gridDim.y)) {
        if (tid == 0) {
            if (do_combine) {
                if (inj_logits_fp16 != nullptr) {
                    const float logit = __half2float(
                        inj_logits_fp16[static_cast<int64_t>(t) * hc_count + s]);
                    s_inj = 2.0f / (1.0f + expf(-logit / static_cast<float>(hc_count)));
                } else {
                    s_inj = 1.0f;
                }
            } else {
                s_inj = 0.0f;
            }
        }
        __syncthreads();

        const float inj = s_inj;
        const int64_t ts_g_base = (static_cast<int64_t>(t) * hc_count + s) * num_groups;
        const int64_t s_g_base = static_cast<int64_t>(s) * num_groups;

        float sq = 0.0f;
        for (int32_t g = warp; g < num_groups; g += kNormWarps) {
            const int64_t ts_idx4 = (ts_g_base + g) * 32 + lane;
            __half2 hr0, hr1;
            if (do_combine) {
                float r0, r1, r2, r3;
                float u0, u1, u2, u3;
                load_f16x4<ALIGNED>(residual_fp16, ts_idx4, r0, r1, r2, r3);
                load_f16x4<ALIGNED>(block_out_fp16, (t_g_base + g) * 32 + lane, u0, u1, u2, u3);
                hr0 = __float22half2_rn(make_float2(r0 + inj * u0, r1 + inj * u1));
                hr1 = __float22half2_rn(make_float2(r2 + inj * u2, r3 + inj * u3));
                if (out_res_fp16 != nullptr) {
                    store_f16x4_h2<ALIGNED>(out_res_fp16, ts_idx4, hr0, hr1);
                }
            } else {
                load_f16x4_h2<ALIGNED>(residual_fp16, ts_idx4, hr0, hr1);
                if (write_res_copy) {
                    store_f16x4_h2<ALIGNED>(out_res_fp16, ts_idx4, hr0, hr1);
                }
            }
            const float2 hf0 = __half22float2(hr0);
            const float2 hf1 = __half22float2(hr1);
            sq += hf0.x * hf0.x + hf0.y * hf0.y + hf1.x * hf1.x + hf1.y * hf1.y;
        }

        const float total_sq = block_reduce_sum_512(sq, s_warps);
        if (tid == 0) {
            s_rrms = rsqrtf(total_sq / static_cast<float>(hidden_size) + eps);
        }
        __syncthreads();

        const float rrms = s_rrms;
        for (int32_t g = warp; g < num_groups; g += kNormWarps) {
            const int64_t ts_idx4 = (ts_g_base + g) * 32 + lane;
            __half2 hr0, hr1;
            if (out_res_fp16 != nullptr) {
                load_f16x4_h2<ALIGNED>(out_res_fp16, ts_idx4, hr0, hr1);
            } else if (do_combine) {
                float r0, r1, r2, r3;
                float u0, u1, u2, u3;
                load_f16x4<ALIGNED>(residual_fp16, ts_idx4, r0, r1, r2, r3);
                load_f16x4<ALIGNED>(block_out_fp16, (t_g_base + g) * 32 + lane, u0, u1, u2, u3);
                hr0 = __float22half2_rn(make_float2(r0 + inj * u0, r1 + inj * u1));
                hr1 = __float22half2_rn(make_float2(r2 + inj * u2, r3 + inj * u3));
            } else {
                load_f16x4_h2<ALIGNED>(residual_fp16, ts_idx4, hr0, hr1);
            }
            const float2 hf0 = __half22float2(hr0);
            const float2 hf1 = __half22float2(hr1);
            float w0, w1, w2, w3;
            load_f16x4_ro<ALIGNED>(norm_weight_fp16, (s_g_base + g) * 32 + lane, w0, w1, w2, w3);
            const __half2 xn0 = __float22half2_rn(
                make_float2(hf0.x * rrms * (1.0f + w0), hf0.y * rrms * (1.0f + w1)));
            const __half2 xn1 = __float22half2_rn(
                make_float2(hf1.x * rrms * (1.0f + w2), hf1.y * rrms * (1.0f + w3)));
            store_f16x4_h2<ALIGNED>(x_norm_fp16_out, ts_idx4, xn0, xn1);
            const float2 qf0 = __half22float2(xn0);
            const float2 qf1 = __half22float2(xn1);
            warp_quantize_group128_store<ALIGNED>(
                qf0.x, qf0.y, qf1.x, qf1.y, q_out, s_out, ts_g_base + g, lane);
        }

        if (s + static_cast<int32_t>(gridDim.y) < hc_count) {
            __syncthreads();
        }
    }
}

// =========================================================================
// 11. Wave R1-B.2 New Fused HC Kernel (4): sm75_hc_silu_div_to_int8_g128
//     Single-pass fused silu(down_fp16 / hc_count) -> DynamicGroup128 (q_out, s_out).
//     Aligns with qwen4_full_ops.cu:439-468, 0 B SMEM, 0 B LMEM.
// =========================================================================
template <bool ALIGNED>
__global__ __launch_bounds__(kQuantThreads, 4)
void hc_silu_div_to_int8_g128_kernel(
    const __half* down_fp16,
    int8_t* q_out,
    float* s_out,
    int64_t total_groups,
    float f_hc) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int64_t g_step = static_cast<int64_t>(gridDim.x) * kQuantWarps;

    for (int64_t g_idx = static_cast<int64_t>(blockIdx.x) * kQuantWarps + warp;
         g_idx < total_groups;
         g_idx += g_step) {
        float v0, v1, v2, v3;
        load_f16x4<ALIGNED>(down_fp16, g_idx * 32 + lane, v0, v1, v2, v3);
        warp_quantize_group128_store<ALIGNED>(
            silu_f32(v0 / f_hc),
            silu_f32(v1 / f_hc),
            silu_f32(v2 / f_hc),
            silu_f32(v3 / f_hc),
            q_out,
            s_out,
            g_idx,
            lane);
    }
}

// =========================================================================
// 12. F02 (v0.2.2): Skinny INT8 MoE W8A16 Decode Kernel (0x4800 PRMT + __hfma2)
//     & Fused Weighted Compact Scatter-Add (zero extra VRAM copy, 0 B LMEM, 0 B STACK)
// =========================================================================
__device__ __forceinline__ __half2 w8a16_accum_v16_h2_m1(
    const uint4* s_a, int32_t kc_loc, int4 bv, __half2 hacc) {
    const int32_t u4_base = kc_loc * 2;
    {
        __half2 w0, w1, w2, w3;
        unpack_s8x4_to_h2x2(bv.x, w0, w1);
        unpack_s8x4_to_h2x2(bv.y, w2, w3);
        const uint4 av = s_a[u4_base + 0];
        hacc = __hfma2(u32_to_half2(av.x), w0, hacc);
        hacc = __hfma2(u32_to_half2(av.y), w1, hacc);
        hacc = __hfma2(u32_to_half2(av.z), w2, hacc);
        hacc = __hfma2(u32_to_half2(av.w), w3, hacc);
    }
    {
        __half2 w4, w5, w6, w7;
        unpack_s8x4_to_h2x2(bv.z, w4, w5);
        unpack_s8x4_to_h2x2(bv.w, w6, w7);
        const uint4 av = s_a[u4_base + 1];
        hacc = __hfma2(u32_to_half2(av.x), w4, hacc);
        hacc = __hfma2(u32_to_half2(av.y), w5, hacc);
        hacc = __hfma2(u32_to_half2(av.z), w6, hacc);
        hacc = __hfma2(u32_to_half2(av.w), w7, hacc);
    }
    return hacc;
}

// 12a. Skinny MoE W8A16 SmallK (K <= 256, 1..2 groups): WARPS_K=1, zero idle warps, 512 B SMEM.
template <int WARPS_N, int THREADS, int MIN_CTAS>
__global__ __launch_bounds__(THREADS, MIN_CTAS)
void skinny_moe_int8_g128_w8a16_small_k_kernel(
    const uint4* __restrict__ a_u4,
    const int4* __restrict__ w_flat_v4,
    const float* __restrict__ w_scale,
    const int32_t* __restrict__ expert_ids,
    const float* __restrict__ row_scales,
    __half* __restrict__ out_fp16,
    int32_t m_compact,
    int32_t N,
    int32_t K,
    int32_t num_experts) {
    constexpr int kColsPerCta = WARPS_N * 8;
    constexpr int kMaxGroups = 2;
    constexpr int kMaxU4 = kMaxGroups * 16;  // 32 uint4 = 512 B SMEM

    __shared__ uint4 s_a[kMaxU4];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int lane_n = lane & 7;
    const int lane_k = lane >> 3;

    const int32_t n = static_cast<int32_t>(blockIdx.x) * kColsPerCta + warp * 8 + lane_n;
    const bool n_valid = (n < N);
    const int32_t n_bs = n_valid ? map_bscale_n(n, 1) : 0;
    const int64_t N64 = static_cast<int64_t>(N);
    const int64_t stride4 = N64 << 2;
    const int32_t k_u4 = K >> 3;
    const int32_t k_chunks = K >> 4;
    const int32_t num_groups = K >> 7;
    const int64_t expert_w_stride = static_cast<int64_t>(k_chunks) * N64;
    const int64_t expert_s_stride = static_cast<int64_t>(num_groups) * N64;
    const int4 zero4 = make_int4(0, 0, 0, 0);
    const __half2 zero_h2 = u32_to_half2(0u);

    for (int32_t row = static_cast<int32_t>(blockIdx.y);
         row < m_compact;
         row += static_cast<int32_t>(gridDim.y)) {
        const int32_t e = expert_ids[row];
        if (e < 0 || e >= num_experts) {
            if (lane_k == 0 && n_valid) {
                out_fp16[static_cast<int64_t>(row) * N64 + n] = __float2half_rn(0.0f);
            }
            continue;
        }

        const uint4* a_row = a_u4 + static_cast<int64_t>(row) * k_u4;
        for (int32_t j = tid; j < k_u4; j += THREADS) {
            s_a[j] = __ldg(a_row + j);
        }
        __syncthreads();

        const int4* b_e = w_flat_v4 + static_cast<int64_t>(e) * expert_w_stride;
        const float* bs_e = w_scale + static_cast<int64_t>(e) * expert_s_stride;
        const int4* b_ptr = b_e + static_cast<int64_t>(lane_k) * N64 + n;

        int4 b0 = n_valid ? __ldg(b_ptr) : zero4;
        b_ptr += stride4;
        int4 b1 = n_valid ? __ldg(b_ptr) : zero4;
        b_ptr += stride4;
        const float b_sc0 = (lane_k == 0 && n_valid) ? (__ldg(bs_e + n_bs) * 128.0f) : 0.0f;

        int4 b2 = zero4;
        int4 b3 = zero4;
        float b_sc1 = 0.0f;
        if (num_groups > 1) {
            if (n_valid) {
                b2 = __ldg(b_ptr);
                b3 = __ldg(b_ptr + stride4);
            }
            if (lane_k == 0 && n_valid) {
                b_sc1 = __ldg(bs_e + N64 + n_bs) * 128.0f;
            }
        }

        __half2 hacc = w8a16_accum_v16_h2_m1(s_a, lane_k, b0, zero_h2);
        hacc = w8a16_accum_v16_h2_m1(s_a, lane_k + 4, b1, hacc);
        const float2 f0 = __half22float2(hacc);
        float s0 = f0.x + f0.y;
        s0 += __shfl_xor_sync(0xffffffffu, s0, 16);
        s0 += __shfl_xor_sync(0xffffffffu, s0, 8);
        float acc = (lane_k == 0) ? (s0 * b_sc0) : 0.0f;

        if (num_groups > 1) {
            hacc = w8a16_accum_v16_h2_m1(s_a, 8 + lane_k, b2, zero_h2);
            hacc = w8a16_accum_v16_h2_m1(s_a, 12 + lane_k, b3, hacc);
            const float2 f1 = __half22float2(hacc);
            float s1 = f1.x + f1.y;
            s1 += __shfl_xor_sync(0xffffffffu, s1, 16);
            s1 += __shfl_xor_sync(0xffffffffu, s1, 8);
            if (lane_k == 0) {
                acc = fmaf(s1, b_sc1, acc);
            }
        }

        if (lane_k == 0 && n_valid) {
            const float rscale = (row_scales != nullptr) ? __ldg(row_scales + row) : 1.0f;
            out_fp16[static_cast<int64_t>(row) * N64 + n] = __float2half_rn(acc * rscale);
        }
        if (row + static_cast<int32_t>(gridDim.y) < m_compact) {
            __syncthreads();
        }
    }
}

// 12b. Skinny MoE W8A16 General K (> 256): 8 cols/CTA x WARPS_K split-K, 4 KiB SMEM (<= 48 KiB).
template <int WARPS_K, int THREADS, int MIN_CTAS>
__global__ __launch_bounds__(THREADS, MIN_CTAS)
void skinny_moe_int8_g128_w8a16_kernel(
    const uint4* __restrict__ a_u4,
    const int4* __restrict__ w_flat_v4,
    const float* __restrict__ w_scale,
    const int32_t* __restrict__ expert_ids,
    const float* __restrict__ row_scales,
    __half* __restrict__ out_fp16,
    int32_t m_compact,
    int32_t N,
    int32_t K,
    int32_t num_experts) {
    constexpr int kTileGroups = 16;          // K=2048 fully resident in 1 pass (4,096 B SMEM!)
    constexpr int kTileU4 = kTileGroups * 16;

    __shared__ uint4 s_a[kTileU4];
    static_assert(
        sizeof(s_a) >= static_cast<size_t>(WARPS_K) * 8 * sizeof(float),
        "s_a must fit reduction buffer");

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int lane_n = lane & 7;
    const int lane_k = lane >> 3;

    const int32_t n = static_cast<int32_t>(blockIdx.x) * 8 + lane_n;
    const bool n_valid = (n < N);
    const int32_t n_bs = n_valid ? map_bscale_n(n, 1) : 0;
    const int64_t N64 = static_cast<int64_t>(N);
    const int64_t stride4 = N64 << 2;
    const int64_t stride_w = static_cast<int64_t>(WARPS_K * 8) * N64;
    const int32_t k_u4 = K >> 3;
    const int32_t k_chunks = K >> 4;
    const int32_t num_groups = K >> 7;
    const int64_t expert_w_stride = static_cast<int64_t>(k_chunks) * N64;
    const int64_t expert_s_stride = static_cast<int64_t>(num_groups) * N64;
    const int4 zero4 = make_int4(0, 0, 0, 0);
    const __half2 zero_h2 = u32_to_half2(0u);

    for (int32_t row = static_cast<int32_t>(blockIdx.y);
         row < m_compact;
         row += static_cast<int32_t>(gridDim.y)) {
        const int32_t e = expert_ids[row];
        if (e < 0 || e >= num_experts) {
            if (tid < 8) {
                const int32_t out_n = static_cast<int32_t>(blockIdx.x) * 8 + tid;
                if (out_n < N) {
                    out_fp16[static_cast<int64_t>(row) * N64 + out_n] = __float2half_rn(0.0f);
                }
            }
            continue;
        }

        const uint4* a_row = a_u4 + static_cast<int64_t>(row) * k_u4;
        const int4* b_e = w_flat_v4 + static_cast<int64_t>(e) * expert_w_stride;
        const float* bs_e = w_scale + static_cast<int64_t>(e) * expert_s_stride;
        float acc = 0.0f;

        for (int32_t g_tile = 0; g_tile < num_groups; g_tile += kTileGroups) {
            const int32_t g_rem = num_groups - g_tile;
            const int32_t g_tile_cnt = (g_rem < kTileGroups) ? g_rem : kTileGroups;
            const int32_t u4_tile_cnt = g_tile_cnt << 4;

            for (int32_t j = tid; j < u4_tile_cnt; j += THREADS) {
                s_a[j] = __ldg(a_row + g_tile * 16 + j);
            }
            __syncthreads();

            if (warp < g_tile_cnt) {
                const int4* b_ptr =
                    b_e + static_cast<int64_t>((g_tile + warp) * 8 + lane_k) * N64 + n;
                int4 b_lo = n_valid ? __ldg(b_ptr) : zero4;
                int4 b_hi = n_valid ? __ldg(b_ptr + stride4) : zero4;
                float b_sc128 = (lane_k == 0 && n_valid)
                    ? (__ldg(bs_e + static_cast<int64_t>(g_tile + warp) * N64 + n_bs) * 128.0f)
                    : 0.0f;

                for (int32_t lg = warp; lg < g_tile_cnt; lg += WARPS_K) {
                    const bool has_next = (lg + WARPS_K < g_tile_cnt);
                    const int4* b_next_ptr = b_ptr + stride_w;

                    __half2 hacc = w8a16_accum_v16_h2_m1(s_a, lg * 8 + lane_k, b_lo, zero_h2);
                    if (has_next && n_valid) {
                        b_lo = __ldg(b_next_ptr);
                    }
                    hacc = w8a16_accum_v16_h2_m1(s_a, lg * 8 + lane_k + 4, b_hi, hacc);
                    float b_sc128_nxt = 0.0f;
                    if (has_next) {
                        if (n_valid) {
                            b_hi = __ldg(b_next_ptr + stride4);
                        }
                        if (lane_k == 0 && n_valid) {
                            b_sc128_nxt = __ldg(
                                bs_e + static_cast<int64_t>(g_tile + lg + WARPS_K) * N64 + n_bs) *
                                128.0f;
                        }
                    }

                    const float2 f = __half22float2(hacc);
                    float s = f.x + f.y;
                    s += __shfl_xor_sync(0xffffffffu, s, 16);
                    s += __shfl_xor_sync(0xffffffffu, s, 8);
                    if (lane_k == 0) {
                        acc = fmaf(s, b_sc128, acc);
                    }
                    b_ptr = b_next_ptr;
                    b_sc128 = b_sc128_nxt;
                }
            }
            __syncthreads();
        }

        float* s_red = reinterpret_cast<float*>(s_a);
        if (lane_k == 0) {
            s_red[warp * 8 + lane_n] = acc;
        }
        __syncthreads();

        if (tid < 8) {
            const int32_t out_n = static_cast<int32_t>(blockIdx.x) * 8 + tid;
            if (out_n < N) {
                float sum = (s_red[0 * 8 + tid] + s_red[1 * 8 + tid]) +
                            (s_red[2 * 8 + tid] + s_red[3 * 8 + tid]);
                if constexpr (WARPS_K == 8) {
                    sum += (s_red[4 * 8 + tid] + s_red[5 * 8 + tid]) +
                           (s_red[6 * 8 + tid] + s_red[7 * 8 + tid]);
                }
                const float rscale = (row_scales != nullptr) ? __ldg(row_scales + row) : 1.0f;
                out_fp16[static_cast<int64_t>(row) * N64 + out_n] = __float2half_rn(sum * rscale);
            }
        }
        if (row + static_cast<int32_t>(gridDim.y) < m_compact) {
            __syncthreads();
        }
    }
}

// 12c. Skinny MoE W8A16 byte-safe unaligned fallback (0 B LMEM, 0 B STACK).
__global__ __launch_bounds__(kGemvThreads, 4)
void skinny_moe_int8_g128_w8a16_unaligned_kernel(
    const __half* __restrict__ a_fp16,
    const int8_t* __restrict__ w_flat,
    const float* __restrict__ w_scale,
    const int32_t* __restrict__ expert_ids,
    const float* __restrict__ row_scales,
    __half* __restrict__ out_fp16,
    int32_t m_compact,
    int32_t N,
    int32_t K,
    int32_t num_experts) {
    const int32_t n = static_cast<int32_t>(blockIdx.x) * kGemvThreads + static_cast<int32_t>(threadIdx.x);
    if (n >= N) {
        return;
    }
    const int32_t n_bs = map_bscale_n(n, 1);
    const int64_t N64 = static_cast<int64_t>(N);
    const int32_t k_chunks = K >> 4;
    const int32_t num_groups = K >> 7;
    const int64_t expert_w_bytes = static_cast<int64_t>(k_chunks) * N64 * 16;
    const int64_t expert_s_stride = static_cast<int64_t>(num_groups) * N64;

    for (int32_t row = static_cast<int32_t>(blockIdx.y);
         row < m_compact;
         row += static_cast<int32_t>(gridDim.y)) {
        const int32_t e = expert_ids[row];
        if (e < 0 || e >= num_experts) {
            out_fp16[static_cast<int64_t>(row) * N64 + n] = __float2half_rn(0.0f);
            continue;
        }
        const __half* a_row = a_fp16 + static_cast<int64_t>(row) * K;
        const int8_t* w_e = w_flat + static_cast<int64_t>(e) * expert_w_bytes;
        const float* bs_e = w_scale + static_cast<int64_t>(e) * expert_s_stride;

        float acc = 0.0f;
        for (int32_t g = 0; g < num_groups; ++g) {
            float gsum = 0.0f;
            for (int32_t sub = 0; sub < 8; ++sub) {
                const int32_t kc = g * 8 + sub;
                const __half* a_blk = a_row + kc * 16;
                const int8_t* b_blk = w_e + (static_cast<int64_t>(kc) * N64 + n) * 16;
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    gsum = fmaf(__half2float(a_blk[j]), static_cast<float>(b_blk[j]), gsum);
                }
            }
            acc = fmaf(gsum, bs_e[static_cast<int64_t>(g) * N64 + n_bs], acc);
        }
        const float rscale = (row_scales != nullptr) ? row_scales[row] : 1.0f;
        out_fp16[static_cast<int64_t>(row) * N64 + n] = __float2half_rn(acc * rscale);
    }
}

// 12d. Fused Weighted MoE Compact Scatter-Add:
//      d_out_fp16[tok_idx, :] += d_compact_weights[row] * d_w2_raw_fp16[row, :]
//      Uses native SM75 hardware atomicAdd(__half2*, __half2) / atomicAdd(__half*, __half)
//      so concurrent active experts targeting the same tok_idx accumulate race-free!
__global__ __launch_bounds__(256)
void moe_scatter_add_weighted_compact_vec8_kernel(
    const uint4* __restrict__ w2_raw_v8,
    const float* __restrict__ compact_weights,
    const int32_t* __restrict__ compact_token_idx,
    __half2* __restrict__ out_h2,
    int32_t m_compact,
    int32_t hidden_vec8) {
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    if (row >= m_compact) {
        return;
    }
    const int32_t tok_idx = compact_token_idx[row];
    if (tok_idx < 0) {
        return;
    }
    const float w = (compact_weights != nullptr) ? compact_weights[row] : 1.0f;
    if (w == 0.0f) {
        return;
    }
    const int32_t v = static_cast<int32_t>(blockIdx.y) * 256 + static_cast<int32_t>(threadIdx.x);
    if (v >= hidden_vec8) {
        return;
    }

    const uint4 raw = __ldg(w2_raw_v8 + static_cast<int64_t>(row) * hidden_vec8 + v);
    const float2 f0 = __half22float2(u32_to_half2(raw.x));
    const float2 f1 = __half22float2(u32_to_half2(raw.y));
    const float2 f2 = __half22float2(u32_to_half2(raw.z));
    const float2 f3 = __half22float2(u32_to_half2(raw.w));

    const int64_t dst_h2 = (static_cast<int64_t>(tok_idx) * hidden_vec8 + v) * 4;
    atomicAdd(out_h2 + dst_h2 + 0, __float22half2_rn(make_float2(f0.x * w, f0.y * w)));
    atomicAdd(out_h2 + dst_h2 + 1, __float22half2_rn(make_float2(f1.x * w, f1.y * w)));
    atomicAdd(out_h2 + dst_h2 + 2, __float22half2_rn(make_float2(f2.x * w, f2.y * w)));
    atomicAdd(out_h2 + dst_h2 + 3, __float22half2_rn(make_float2(f3.x * w, f3.y * w)));
}

__global__ __launch_bounds__(256)
void moe_scatter_add_weighted_compact_half2_kernel(
    const __half2* __restrict__ w2_raw_h2,
    const float* __restrict__ compact_weights,
    const int32_t* __restrict__ compact_token_idx,
    __half2* __restrict__ out_h2,
    int32_t m_compact,
    int32_t hidden_h2) {
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    if (row >= m_compact) {
        return;
    }
    const int32_t tok_idx = compact_token_idx[row];
    if (tok_idx < 0) {
        return;
    }
    const float w = (compact_weights != nullptr) ? compact_weights[row] : 1.0f;
    if (w == 0.0f) {
        return;
    }
    const int32_t i = static_cast<int32_t>(blockIdx.y) * 256 + static_cast<int32_t>(threadIdx.x);
    if (i >= hidden_h2) {
        return;
    }

    const float2 fv = __half22float2(w2_raw_h2[static_cast<int64_t>(row) * hidden_h2 + i]);
    atomicAdd(
        out_h2 + static_cast<int64_t>(tok_idx) * hidden_h2 + i,
        __float22half2_rn(make_float2(fv.x * w, fv.y * w)));
}

__global__ __launch_bounds__(256)
void moe_scatter_add_weighted_compact_scalar_kernel(
    const __half* __restrict__ w2_raw_fp16,
    const float* __restrict__ compact_weights,
    const int32_t* __restrict__ compact_token_idx,
    __half* __restrict__ out_fp16,
    int32_t m_compact,
    int32_t hidden_size) {
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    if (row >= m_compact) {
        return;
    }
    const int32_t tok_idx = compact_token_idx[row];
    if (tok_idx < 0) {
        return;
    }
    const float w = (compact_weights != nullptr) ? compact_weights[row] : 1.0f;
    if (w == 0.0f) {
        return;
    }
    const int32_t d = static_cast<int32_t>(blockIdx.y) * 256 + static_cast<int32_t>(threadIdx.x);
    if (d >= hidden_size) {
        return;
    }

    const float v = __half2float(w2_raw_fp16[static_cast<int64_t>(row) * hidden_size + d]);
    atomicAdd(
        out_fp16 + static_cast<int64_t>(tok_idx) * hidden_size + d,
        __float2half_rn(v * w));
}

// =========================================================================
// 13. F08 (v0.2.2): Pure-GPU Per-Row INT8 Activation Quantize & Per-Row/Col
//     INT32 -> FP16 Dequantize for cuBLASLt INT8 Prefill (0 B LMEM, 0 B STACK)
// =========================================================================
__global__ __launch_bounds__(256)
void quantize_per_row_i8_fp16_vec8_kernel(
    const uint4* __restrict__ x_v8,
    uint2* __restrict__ q_v8,
    float* __restrict__ row_scale_f32,
    int32_t m,
    int32_t k_v8) {
    __shared__ float s_warps[8];
    __shared__ float s_inv_scale;

    const int32_t row = static_cast<int32_t>(blockIdx.x);
    if (row >= m) {
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const uint4* x_row = x_v8 + static_cast<int64_t>(row) * k_v8;
    uint2* q_row = q_v8 + static_cast<int64_t>(row) * k_v8;

    float amax = 0.0f;
    for (int32_t i = tid; i < k_v8; i += 256) {
        const uint4 raw = __ldg(x_row + i);
        const float2 p0 = __half22float2(u32_to_half2(raw.x));
        const float2 p1 = __half22float2(u32_to_half2(raw.y));
        const float2 p2 = __half22float2(u32_to_half2(raw.z));
        const float2 p3 = __half22float2(u32_to_half2(raw.w));
        amax = fmaxf(amax, fabsf(sanitize_finite_f32(p0.x)));
        amax = fmaxf(amax, fabsf(sanitize_finite_f32(p0.y)));
        amax = fmaxf(amax, fabsf(sanitize_finite_f32(p1.x)));
        amax = fmaxf(amax, fabsf(sanitize_finite_f32(p1.y)));
        amax = fmaxf(amax, fabsf(sanitize_finite_f32(p2.x)));
        amax = fmaxf(amax, fabsf(sanitize_finite_f32(p2.y)));
        amax = fmaxf(amax, fabsf(sanitize_finite_f32(p3.x)));
        amax = fmaxf(amax, fabsf(sanitize_finite_f32(p3.y)));
    }

    amax = warp_reduce_max(amax);
    if (lane == 0) {
        s_warps[warp] = amax;
    }
    __syncthreads();

    if (warp == 0) {
        float wmax = (lane < 8) ? s_warps[lane] : 0.0f;
        wmax = warp_reduce_max(wmax);
        if (lane == 0) {
            const float scale = fmaxf(wmax * (1.0f / 127.0f), 1e-8f);
            row_scale_f32[row] = scale;
            s_inv_scale = 1.0f / scale;
        }
    }
    __syncthreads();

    const float inv_scale = s_inv_scale;
    for (int32_t i = tid; i < k_v8; i += 256) {
        const uint4 raw = __ldg(x_row + i);
        const float2 p0 = __half22float2(u32_to_half2(raw.x));
        const float2 p1 = __half22float2(u32_to_half2(raw.y));
        const float2 p2 = __half22float2(u32_to_half2(raw.z));
        const float2 p3 = __half22float2(u32_to_half2(raw.w));
        uint2 packed;
        packed.x = pack_s8x4(
            quantize_f32_to_s8(sanitize_finite_f32(p0.x), inv_scale),
            quantize_f32_to_s8(sanitize_finite_f32(p0.y), inv_scale),
            quantize_f32_to_s8(sanitize_finite_f32(p1.x), inv_scale),
            quantize_f32_to_s8(sanitize_finite_f32(p1.y), inv_scale));
        packed.y = pack_s8x4(
            quantize_f32_to_s8(sanitize_finite_f32(p2.x), inv_scale),
            quantize_f32_to_s8(sanitize_finite_f32(p2.y), inv_scale),
            quantize_f32_to_s8(sanitize_finite_f32(p3.x), inv_scale),
            quantize_f32_to_s8(sanitize_finite_f32(p3.y), inv_scale));
        q_row[i] = packed;
    }
}

__global__ __launch_bounds__(256)
void quantize_per_row_i8_fp16_scalar_kernel(
    const __half* __restrict__ x_fp16,
    int8_t* __restrict__ q_i8,
    float* __restrict__ row_scale_f32,
    int32_t m,
    int32_t k) {
    __shared__ float s_warps[8];
    __shared__ float s_inv_scale;

    const int32_t row = static_cast<int32_t>(blockIdx.x);
    if (row >= m) {
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const __half* x_row = x_fp16 + static_cast<int64_t>(row) * k;
    int8_t* q_row = q_i8 + static_cast<int64_t>(row) * k;

    float amax = 0.0f;
    for (int32_t col = tid; col < k; col += 256) {
        const float v = sanitize_finite_f32(__half2float(ldg_half(x_row + col)));
        amax = fmaxf(amax, fabsf(v));
    }

    amax = warp_reduce_max(amax);
    if (lane == 0) {
        s_warps[warp] = amax;
    }
    __syncthreads();

    if (warp == 0) {
        float wmax = (lane < 8) ? s_warps[lane] : 0.0f;
        wmax = warp_reduce_max(wmax);
        if (lane == 0) {
            const float scale = fmaxf(wmax * (1.0f / 127.0f), 1e-8f);
            row_scale_f32[row] = scale;
            s_inv_scale = 1.0f / scale;
        }
    }
    __syncthreads();

    const float inv_scale = s_inv_scale;
    for (int32_t col = tid; col < k; col += 256) {
        const float v = sanitize_finite_f32(__half2float(ldg_half(x_row + col)));
        q_row[col] = quantize_f32_to_s8(v, inv_scale);
    }
}

__global__ __launch_bounds__(256)
void dequant_i32_per_row_col_to_fp16_vec4_kernel(
    const int4* __restrict__ c_i32_v4,
    const float* __restrict__ row_scale_f32,
    const float4* __restrict__ col_scale_v4,
    uint2* __restrict__ out_h2_v2,
    int64_t total_v4,
    int32_t n_v4) {
    const int64_t stride = static_cast<int64_t>(gridDim.x) * 256;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
         idx < total_v4;
         idx += stride) {
        const int64_t r = idx / n_v4;
        const int32_t c4 = static_cast<int32_t>(idx - r * n_v4);
        const float rs = __ldg(row_scale_f32 + r);
        const float4 cs = __ldg(col_scale_v4 + c4);
        const int4 cv = __ldg(c_i32_v4 + idx);
        uint2 out_v;
        out_v.x = half2_to_u32(__float22half2_rn(make_float2(
            static_cast<float>(cv.x) * rs * cs.x,
            static_cast<float>(cv.y) * rs * cs.y)));
        out_v.y = half2_to_u32(__float22half2_rn(make_float2(
            static_cast<float>(cv.z) * rs * cs.z,
            static_cast<float>(cv.w) * rs * cs.w)));
        out_h2_v2[idx] = out_v;
    }
}

__global__ __launch_bounds__(256)
void dequant_i32_per_row_col_to_fp16_scalar_kernel(
    const int32_t* __restrict__ c_i32,
    const float* __restrict__ row_scale_f32,
    const float* __restrict__ col_scale_f32,
    __half* __restrict__ out_fp16,
    int64_t total_elems,
    int32_t n) {
    const int64_t stride = static_cast<int64_t>(gridDim.x) * 256;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
         idx < total_elems;
         idx += stride) {
        const int64_t r = idx / n;
        const int32_t c = static_cast<int32_t>(idx - r * n);
        const float val =
            static_cast<float>(__ldg(c_i32 + idx)) * __ldg(row_scale_f32 + r) * __ldg(col_scale_f32 + c);
        out_fp16[idx] = __float2half_rn(val);
    }
}

#undef W8A8_ACCUM_V16
#undef W8A16_ACCUM_V16_H2
#undef W8A16_FLUSH_H2_TO_F32

// =========================================================================
// Host Launch Helpers
// =========================================================================
template <int TILE_M>
inline void launch_w8a8_gemv_aligned(
    const int4* a_v4,
    const float* a_scale,
    const int4* b_flat_v4,
    const float* b_scale,
    __half* c_fp16,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t bs_is_humming_layout,
    int32_t bs_aligned_16,
    cudaStream_t cu_stream) {
    const int32_t m_blocks = (M + TILE_M - 1) / TILE_M;
    const unsigned int gy = static_cast<unsigned int>(m_blocks <= 65535 ? m_blocks : 65535);
    const int32_t persist_max_ctas = resolve_persist_max_ctas(cu_stream);

    if (K <= 256) {
        // Tier 0: SmallK (WARPS_K=1, 0 idle warps, 0 SMEM red)
        if (N <= 2048) {
            const int32_t n_tiles = (N + 7) / 8;
            const unsigned int gx =
                static_cast<unsigned int>(n_tiles <= persist_max_ctas ? n_tiles : persist_max_ctas);
            int8_gemv_w8a8_small_k_kernel<TILE_M, 1, 32, 8><<<dim3(gx, gy), 32, 0, cu_stream>>>(
                a_v4, a_scale, b_flat_v4, b_scale, c_fp16, M, N, K, bs_is_humming_layout);
        } else {
            const int32_t n_tiles = (N + 31) / 32;
            const unsigned int gx =
                static_cast<unsigned int>(n_tiles <= persist_max_ctas ? n_tiles : persist_max_ctas);
            int8_gemv_w8a8_small_k_kernel<TILE_M, 4, 128, 4><<<dim3(gx, gy), 128, 0, cu_stream>>>(
                a_v4, a_scale, b_flat_v4, b_scale, c_fp16, M, N, K, bs_is_humming_layout);
        }
    } else if (N <= 1024) {
        // Tier 1a: SmallN (8 cols/CTA x 8 warps split-K -> fills all SMs)
        const unsigned int gx = static_cast<unsigned int>((N + 7) / 8);
        int8_gemv_w8a8_small_n_kernel<TILE_M, 8, 256, 2><<<dim3(gx, gy), 256, 0, cu_stream>>>(
            a_v4, a_scale, b_flat_v4, b_scale, c_fp16, M, N, K, bs_is_humming_layout);
    } else if (N <= 2048) {
        // Tier 1b: SmallN (8 cols/CTA x 4 warps split-K -> 256 CTAs @ N=2048)
        const unsigned int gx = static_cast<unsigned int>((N + 7) / 8);
        int8_gemv_w8a8_small_n_kernel<TILE_M, 4, 128, 4><<<dim3(gx, gy), 128, 0, cu_stream>>>(
            a_v4, a_scale, b_flat_v4, b_scale, c_fp16, M, N, K, bs_is_humming_layout);
    } else if (N <= 6144) {
        // Tier 2: MedN16 (16 cols/CTA x 4 warps split-K, coalesced s_bs[64] -> 256 CTAs @ N=4096)
        const unsigned int gx = static_cast<unsigned int>((N + 15) / 16);
        int8_gemv_w8a8_med16_kernel<TILE_M><<<dim3(gx, gy), kGemvThreads, 0, cu_stream>>>(
            a_v4, a_scale, b_flat_v4, b_scale, c_fp16, M, N, K,
            bs_is_humming_layout, bs_aligned_16);
    } else if (N < 14336) {
        // Tier 3: Persist32 (32 cols/CTA, WARPS_K=1, coalesced s_bs[64] -> 256 CTAs @ N=8192)
        const int32_t n_tiles = (N + 31) / 32;
        const unsigned int gx =
            static_cast<unsigned int>(n_tiles <= persist_max_ctas ? n_tiles : persist_max_ctas);
        int8_gemv_w8a8_persist32_kernel<TILE_M><<<dim3(gx, gy), kGemvThreads, 0, cu_stream>>>(
            a_v4, a_scale, b_flat_v4, b_scale, c_fp16, M, N, K,
            bs_is_humming_layout, bs_aligned_16);
    } else {
        // Tier 4: Persist64 (Persistent 64 cols/CTA <= 6*SMs CTAs, coalesced s_bs[64], <3.9% tail)
        const int32_t n_tiles = (N + 63) / 64;
        const unsigned int gx =
            static_cast<unsigned int>(n_tiles <= persist_max_ctas ? n_tiles : persist_max_ctas);
        int8_gemv_w8a8_persist64_kernel<TILE_M><<<dim3(gx, gy), kGemvThreads, 0, cu_stream>>>(
            a_v4, a_scale, b_flat_v4, b_scale, c_fp16, M, N, K,
            bs_is_humming_layout, bs_aligned_16);
    }
}

template <int TILE_M>
inline void launch_w8a16_gemv_aligned(
    const uint4* a_u4,
    const int4* b_flat_v4,
    const float* b_scale,
    __half* c_fp16,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t bs_is_humming_layout,
    int32_t bs_aligned_16,
    cudaStream_t cu_stream) {
    const int32_t m_blocks = (M + TILE_M - 1) / TILE_M;
    const unsigned int gy = static_cast<unsigned int>(m_blocks <= 65535 ? m_blocks : 65535);
    const int32_t persist_max_ctas = resolve_persist_max_ctas(cu_stream);

    if (K <= 256) {
        if (N <= 2048) {
            const int32_t n_tiles = (N + 7) / 8;
            const unsigned int gx =
                static_cast<unsigned int>(n_tiles <= persist_max_ctas ? n_tiles : persist_max_ctas);
            int8_gemv_w8a16_small_k_kernel<TILE_M, 1, 32, 8><<<dim3(gx, gy), 32, 0, cu_stream>>>(
                a_u4, b_flat_v4, b_scale, c_fp16, M, N, K, bs_is_humming_layout);
        } else {
            const int32_t n_tiles = (N + 31) / 32;
            const unsigned int gx =
                static_cast<unsigned int>(n_tiles <= persist_max_ctas ? n_tiles : persist_max_ctas);
            int8_gemv_w8a16_small_k_kernel<TILE_M, 4, 128, 4><<<dim3(gx, gy), 128, 0, cu_stream>>>(
                a_u4, b_flat_v4, b_scale, c_fp16, M, N, K, bs_is_humming_layout);
        }
    } else if (N <= 1024) {
        const unsigned int gx = static_cast<unsigned int>((N + 7) / 8);
        int8_gemv_w8a16_small_n_kernel<TILE_M, 8, 256, 2><<<dim3(gx, gy), 256, 0, cu_stream>>>(
            a_u4, b_flat_v4, b_scale, c_fp16, M, N, K, bs_is_humming_layout);
    } else if (N <= 2048) {
        const unsigned int gx = static_cast<unsigned int>((N + 7) / 8);
        int8_gemv_w8a16_small_n_kernel<TILE_M, 4, 128, 4><<<dim3(gx, gy), 128, 0, cu_stream>>>(
            a_u4, b_flat_v4, b_scale, c_fp16, M, N, K, bs_is_humming_layout);
    } else if (N <= 6144) {
        const unsigned int gx = static_cast<unsigned int>((N + 15) / 16);
        int8_gemv_w8a16_med16_kernel<TILE_M><<<dim3(gx, gy), kGemvThreads, 0, cu_stream>>>(
            a_u4, b_flat_v4, b_scale, c_fp16, M, N, K,
            bs_is_humming_layout, bs_aligned_16);
    } else if (N < 14336) {
        const int32_t n_tiles = (N + 31) / 32;
        const unsigned int gx =
            static_cast<unsigned int>(n_tiles <= persist_max_ctas ? n_tiles : persist_max_ctas);
        int8_gemv_w8a16_persist32_kernel<TILE_M><<<dim3(gx, gy), kGemvThreads, 0, cu_stream>>>(
            a_u4, b_flat_v4, b_scale, c_fp16, M, N, K,
            bs_is_humming_layout, bs_aligned_16);
    } else {
        const int32_t n_tiles = (N + 63) / 64;
        const unsigned int gx =
            static_cast<unsigned int>(n_tiles <= persist_max_ctas ? n_tiles : persist_max_ctas);
        int8_gemv_w8a16_persist64_kernel<TILE_M><<<dim3(gx, gy), kGemvThreads, 0, cu_stream>>>(
            a_u4, b_flat_v4, b_scale, c_fp16, M, N, K,
            bs_is_humming_layout, bs_aligned_16);
    }
}

template <bool ADD_UNIT, bool ALIGNED>
inline void launch_rmsnorm_to_int8_g128(
    const __half* x,
    const __half* nw,
    int8_t* q_out,
    float* s_out,
    int32_t M,
    int32_t K,
    float eps,
    cudaStream_t cu_stream) {
    const dim3 grid(static_cast<unsigned int>(M));
    if (K <= kNormWarps * 2 * 128) {
        rmsnorm_to_int8_g128_singlepass_kernel<ADD_UNIT, ALIGNED><<<grid, kNormThreads, 0, cu_stream>>>(
            x, nw, q_out, s_out, M, K, eps);
    } else {
        rmsnorm_to_int8_g128_twopass_kernel<ADD_UNIT, ALIGNED><<<grid, kNormThreads, 0, cu_stream>>>(
            x, nw, q_out, s_out, M, K, eps);
    }
}

template <bool ADD_UNIT, bool ALIGNED>
inline void launch_hc_mix_rmsnorm_to_int8_g128(
    const __half* streams_in,
    const float* alpha_pre,
    const float* beta_pre,
    const __half* nw,
    int8_t* q_out,
    float* s_out,
    int32_t M,
    int32_t K,
    int32_t hc_count,
    float eps,
    cudaStream_t cu_stream) {
    const dim3 grid(static_cast<unsigned int>(M));
    if (K <= kNormWarps * 2 * 128) {
        hc_mix_rmsnorm_to_int8_g128_singlepass_kernel<ADD_UNIT, ALIGNED><<<grid, kNormThreads, 0, cu_stream>>>(
            streams_in, alpha_pre, beta_pre, nw, q_out, s_out, M, K, hc_count, eps);
    } else {
        hc_mix_rmsnorm_to_int8_g128_twopass_kernel<ADD_UNIT, ALIGNED><<<grid, kNormThreads, 0, cu_stream>>>(
            streams_in, alpha_pre, beta_pre, nw, q_out, s_out, M, K, hc_count, eps);
    }
}

template <int TILE_M>
inline void launch_hc_down_inj_gemv_w8a16_aligned(
    const uint4* x_norm_u4,
    const int4* w_down_flat_v4,
    const float* w_down_scale,
    const uint4* w_inj_u4,
    float* down_partial_fp32,
    __half* out_inj_fp16,
    int32_t M,
    int32_t hc_hidden,
    int32_t lowrank,
    int32_t hc_count,
    int32_t bs_is_humming_layout,
    int32_t split_k,
    cudaStream_t cu_stream) {
    const int32_t n_blocks = (lowrank + 7) / 8;
    const int32_t extra_blocks = (w_inj_u4 != nullptr && out_inj_fp16 != nullptr) ? hc_count : 0;
    const unsigned int gx = static_cast<unsigned int>(n_blocks + extra_blocks);
    const unsigned int gy = static_cast<unsigned int>(split_k <= 65535 ? split_k : 65535);
    const int32_t m_blocks = (M + TILE_M - 1) / TILE_M;
    const unsigned int gz = static_cast<unsigned int>(m_blocks <= 65535 ? m_blocks : 65535);
    hc_down_inj_gemv_w8a16_kernel<TILE_M><<<dim3(gx, gy, gz), kGemvThreads, 0, cu_stream>>>(
        x_norm_u4, w_down_flat_v4, w_down_scale, w_inj_u4, down_partial_fp32, out_inj_fp16,
        M, hc_hidden, lowrank, hc_count, bs_is_humming_layout, split_k, n_blocks);
}

template <int TILE_M>
inline void launch_hc_up_gate_mix_gemv_w8a16_aligned(
    const float* down_partial_fp32,
    const int4* w_up_flat_v4,
    const float* w_up_scale,
    const __half* x_norm_fp16,
    __half* out_block_in_fp16,
    int32_t M,
    int32_t hidden_size,
    int32_t lowrank,
    int32_t hc_count,
    int32_t bs_is_humming_layout,
    int32_t split_k,
    cudaStream_t cu_stream) {
    const unsigned int gx = static_cast<unsigned int>((hidden_size + 7) / 8);
    const int32_t m_blocks = (M + TILE_M - 1) / TILE_M;
    const unsigned int gy = static_cast<unsigned int>(m_blocks <= 65535 ? m_blocks : 65535);
    hc_up_gate_mix_gemv_w8a16_kernel<TILE_M><<<dim3(gx, gy), kGemvThreads, 0, cu_stream>>>(
        down_partial_fp32, w_up_flat_v4, w_up_scale, x_norm_fp16, out_block_in_fp16,
        M, hidden_size, lowrank, hc_count, bs_is_humming_layout, split_k);
}

template <bool ALIGNED>
inline void launch_hc_combine_norm_to_int8_g128(
    const __half* residual,
    const __half* block_out,
    const __half* inj_logits,
    const __half* norm_weight,
    __half* out_res,
    __half* x_norm_out,
    int8_t* q_out,
    float* s_out,
    int32_t M,
    int32_t hidden_size,
    int32_t hc_count,
    float eps,
    cudaStream_t cu_stream) {
    const unsigned int gx = static_cast<unsigned int>(M);
    const unsigned int gy = static_cast<unsigned int>(hc_count <= 65535 ? hc_count : 65535);
    if (hidden_size <= kNormWarps * 2 * 128) {
        hc_combine_norm_to_int8_g128_singlepass_kernel<ALIGNED>
            <<<dim3(gx, gy), kNormThreads, 0, cu_stream>>>(
                residual, block_out, inj_logits, norm_weight,
                out_res, x_norm_out, q_out, s_out,
                M, hidden_size, hc_count, eps);
    } else {
        hc_combine_norm_to_int8_g128_twopass_kernel<ALIGNED>
            <<<dim3(gx, gy), kNormThreads, 0, cu_stream>>>(
                residual, block_out, inj_logits, norm_weight,
                out_res, x_norm_out, q_out, s_out,
                M, hidden_size, hc_count, eps);
    }
}

} // namespace

// =========================================================================
// Exported C-ABI Symbols (Contract C-R1B §11p + Wave R1-B.2 §11q, 11 symbols)
// =========================================================================

extern "C" Sm75Status sm75_int8_gemv_w8a8_group128(
    const int8_t* a_int8, const float* a_scale, const int8_t* b_flat, const float* b_scale,
    void* c_fp16, int32_t M, int32_t N, int32_t K, int32_t bs_is_humming_layout, Sm75Stream stream) {
    if (M < 0 || N <= 0 || K <= 0 || (K & 127) != 0) return SM75_ERR_INVALID_ARG;
    if (bs_is_humming_layout != 0 && (N & 63) != 0) return SM75_ERR_INVALID_ARG;
    if (a_int8 == nullptr || a_scale == nullptr || b_flat == nullptr || b_scale == nullptr || c_fp16 == nullptr)
        return SM75_ERR_INVALID_ARG;
    if (M == 0) return SM75_OK;
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    __half* c_ptr = reinterpret_cast<__half*>(c_fp16);
    if (is_aligned_16(a_int8) && is_aligned_16(b_flat)) {
        const int4* a_v4 = reinterpret_cast<const int4*>(a_int8);
        const int4* b_v4 = reinterpret_cast<const int4*>(b_flat);
        const int32_t bs_aligned_16 = is_aligned_16(b_scale) ? 1 : 0;
        if (M == 1) launch_w8a8_gemv_aligned<1>(a_v4, a_scale, b_v4, b_scale, c_ptr, M, N, K, bs_is_humming_layout, bs_aligned_16, cu_stream);
        else if (M == 2) launch_w8a8_gemv_aligned<2>(a_v4, a_scale, b_v4, b_scale, c_ptr, M, N, K, bs_is_humming_layout, bs_aligned_16, cu_stream);
        else if (M <= 4) launch_w8a8_gemv_aligned<4>(a_v4, a_scale, b_v4, b_scale, c_ptr, M, N, K, bs_is_humming_layout, bs_aligned_16, cu_stream);
        else launch_w8a8_gemv_aligned<8>(a_v4, a_scale, b_v4, b_scale, c_ptr, M, N, K, bs_is_humming_layout, bs_aligned_16, cu_stream);
    } else {
        const unsigned int gx = static_cast<unsigned int>((N + kGemvThreads - 1) / kGemvThreads);
        const unsigned int gy = static_cast<unsigned int>(M <= 65535 ? M : 65535);
        int8_gemv_w8a8_unaligned_kernel<<<dim3(gx, gy), kGemvThreads, 0, cu_stream>>>(
            a_int8, a_scale, b_flat, b_scale, c_ptr, M, N, K, bs_is_humming_layout);
    }
    return (cudaGetLastError() == cudaSuccess) ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_int8_gemv_w8a16_group128(
    const void* a_fp16, const int8_t* b_flat, const float* b_scale, void* c_fp16,
    int32_t M, int32_t N, int32_t K, int32_t bs_is_humming_layout, Sm75Stream stream) {
    if (M < 0 || N <= 0 || K <= 0 || (K & 127) != 0) return SM75_ERR_INVALID_ARG;
    if (bs_is_humming_layout != 0 && (N & 63) != 0) return SM75_ERR_INVALID_ARG;
    if (a_fp16 == nullptr || b_flat == nullptr || b_scale == nullptr || c_fp16 == nullptr) return SM75_ERR_INVALID_ARG;
    if (M == 0) return SM75_OK;
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    __half* c_ptr = reinterpret_cast<__half*>(c_fp16);
    if (is_aligned_16(a_fp16) && is_aligned_16(b_flat)) {
        const uint4* a_u4 = reinterpret_cast<const uint4*>(a_fp16);
        const int4* b_v4 = reinterpret_cast<const int4*>(b_flat);
        const int32_t bs_aligned_16 = is_aligned_16(b_scale) ? 1 : 0;
        if (M == 1) launch_w8a16_gemv_aligned<1>(a_u4, b_v4, b_scale, c_ptr, M, N, K, bs_is_humming_layout, bs_aligned_16, cu_stream);
        else if (M == 2) launch_w8a16_gemv_aligned<2>(a_u4, b_v4, b_scale, c_ptr, M, N, K, bs_is_humming_layout, bs_aligned_16, cu_stream);
        else if (M <= 4) launch_w8a16_gemv_aligned<4>(a_u4, b_v4, b_scale, c_ptr, M, N, K, bs_is_humming_layout, bs_aligned_16, cu_stream);
        else launch_w8a16_gemv_aligned<8>(a_u4, b_v4, b_scale, c_ptr, M, N, K, bs_is_humming_layout, bs_aligned_16, cu_stream);
    } else {
        const unsigned int gx = static_cast<unsigned int>((N + kGemvThreads - 1) / kGemvThreads);
        const unsigned int gy = static_cast<unsigned int>(M <= 65535 ? M : 65535);
        int8_gemv_w8a16_unaligned_kernel<<<dim3(gx, gy), kGemvThreads, 0, cu_stream>>>(
            reinterpret_cast<const __half*>(a_fp16), b_flat, b_scale, c_ptr, M, N, K, bs_is_humming_layout);
    }
    return (cudaGetLastError() == cudaSuccess) ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_quantize_dynamic_group128_fp16_to_int8(
    const void* x_fp16, int8_t* q_out, float* s_out, int32_t M, int32_t K, Sm75Stream stream) {
    if (M < 0 || K <= 0 || (K & 127) != 0) return SM75_ERR_INVALID_ARG;
    if (x_fp16 == nullptr || q_out == nullptr || s_out == nullptr) return SM75_ERR_INVALID_ARG;
    if (M == 0) return SM75_OK;
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    const int64_t total_groups = static_cast<int64_t>(M) * static_cast<int64_t>(K >> 7);
    const int64_t blocks_needed = (total_groups + kQuantWarps - 1) / kQuantWarps;
    const unsigned int gx = static_cast<unsigned int>(blocks_needed <= 65535 ? blocks_needed : 65535);
    const __half* x_ptr = reinterpret_cast<const __half*>(x_fp16);
    if (is_aligned_8(x_fp16) && is_aligned_4(q_out))
        quantize_dynamic_g128_fp16_to_int8_kernel<true><<<gx, kQuantThreads, 0, cu_stream>>>(x_ptr, q_out, s_out, total_groups);
    else
        quantize_dynamic_g128_fp16_to_int8_kernel<false><<<gx, kQuantThreads, 0, cu_stream>>>(x_ptr, q_out, s_out, total_groups);
    return (cudaGetLastError() == cudaSuccess) ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_rmsnorm_to_int8_g128(
    const void* x_fp16, const void* norm_weight_fp16, int8_t* q_out, float* s_out,
    int32_t M, int32_t K, float eps, int32_t add_unit_offset, Sm75Stream stream) {
    if (M < 0 || K <= 0 || (K & 127) != 0) return SM75_ERR_INVALID_ARG;
    if (x_fp16 == nullptr || norm_weight_fp16 == nullptr || q_out == nullptr || s_out == nullptr) return SM75_ERR_INVALID_ARG;
    if (M == 0) return SM75_OK;
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    const __half* x_ptr = reinterpret_cast<const __half*>(x_fp16);
    const __half* nw_ptr = reinterpret_cast<const __half*>(norm_weight_fp16);
    const bool aligned = is_aligned_8(x_fp16) && is_aligned_8(norm_weight_fp16) && is_aligned_4(q_out);
    if (add_unit_offset != 0) {
        if (aligned) launch_rmsnorm_to_int8_g128<true, true>(x_ptr, nw_ptr, q_out, s_out, M, K, eps, cu_stream);
        else launch_rmsnorm_to_int8_g128<true, false>(x_ptr, nw_ptr, q_out, s_out, M, K, eps, cu_stream);
    } else {
        if (aligned) launch_rmsnorm_to_int8_g128<false, true>(x_ptr, nw_ptr, q_out, s_out, M, K, eps, cu_stream);
        else launch_rmsnorm_to_int8_g128<false, false>(x_ptr, nw_ptr, q_out, s_out, M, K, eps, cu_stream);
    }
    return (cudaGetLastError() == cudaSuccess) ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_hc_mix_to_int8_g128(
    const void* streams_in_fp16, const float* alpha_pre, const float* beta_pre,
    const void* norm_weight_fp16, int8_t* q_out, float* s_out,
    int32_t M, int32_t K, int32_t hc_count, float eps, int32_t add_unit_offset, Sm75Stream stream) {
    if (M < 0 || K <= 0 || (K & 127) != 0 || hc_count <= 0) return SM75_ERR_INVALID_ARG;
    if (streams_in_fp16 == nullptr || alpha_pre == nullptr || q_out == nullptr || s_out == nullptr) return SM75_ERR_INVALID_ARG;
    if (M == 0) return SM75_OK;
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    const __half* in_ptr = reinterpret_cast<const __half*>(streams_in_fp16);
    const bool base_aligned = is_aligned_8(streams_in_fp16) && is_aligned_4(q_out);
    if (norm_weight_fp16 == nullptr) {
        const int32_t g_blocks = ((K >> 7) + kQuantWarps - 1) / kQuantWarps;
        const unsigned int gx = static_cast<unsigned int>(M);
        const unsigned int gy = static_cast<unsigned int>(g_blocks <= 65535 ? g_blocks : 65535);
        if (base_aligned)
            hc_mix_only_to_int8_g128_kernel<true><<<dim3(gx, gy), kQuantThreads, 0, cu_stream>>>(in_ptr, alpha_pre, beta_pre, q_out, s_out, M, K, hc_count);
        else
            hc_mix_only_to_int8_g128_kernel<false><<<dim3(gx, gy), kQuantThreads, 0, cu_stream>>>(in_ptr, alpha_pre, beta_pre, q_out, s_out, M, K, hc_count);
    } else {
        const __half* nw_ptr = reinterpret_cast<const __half*>(norm_weight_fp16);
        const bool aligned = base_aligned && is_aligned_8(norm_weight_fp16);
        if (add_unit_offset != 0) {
            if (aligned) launch_hc_mix_rmsnorm_to_int8_g128<true, true>(in_ptr, alpha_pre, beta_pre, nw_ptr, q_out, s_out, M, K, hc_count, eps, cu_stream);
            else launch_hc_mix_rmsnorm_to_int8_g128<true, false>(in_ptr, alpha_pre, beta_pre, nw_ptr, q_out, s_out, M, K, hc_count, eps, cu_stream);
        } else {
            if (aligned) launch_hc_mix_rmsnorm_to_int8_g128<false, true>(in_ptr, alpha_pre, beta_pre, nw_ptr, q_out, s_out, M, K, hc_count, eps, cu_stream);
            else launch_hc_mix_rmsnorm_to_int8_g128<false, false>(in_ptr, alpha_pre, beta_pre, nw_ptr, q_out, s_out, M, K, hc_count, eps, cu_stream);
        }
    }
    return (cudaGetLastError() == cudaSuccess) ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_silu_mul_to_int8_g128(
    const void* gate_up_fp16, int8_t* q_out, float* s_out,
    int32_t M, int32_t inter_size, Sm75Stream stream) {
    if (M < 0 || inter_size <= 0 || (inter_size & 127) != 0) return SM75_ERR_INVALID_ARG;
    if (gate_up_fp16 == nullptr || q_out == nullptr || s_out == nullptr) return SM75_ERR_INVALID_ARG;
    if (M == 0) return SM75_OK;
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    const __half* gu_ptr = reinterpret_cast<const __half*>(gate_up_fp16);
    const int32_t g_blocks = ((inter_size >> 7) + kQuantWarps - 1) / kQuantWarps;
    const unsigned int gx = static_cast<unsigned int>(M);
    const unsigned int gy = static_cast<unsigned int>(g_blocks <= 65535 ? g_blocks : 65535);
    if (is_aligned_8(gate_up_fp16) && is_aligned_4(q_out))
        silu_mul_to_int8_g128_kernel<true><<<dim3(gx, gy), kQuantThreads, 0, cu_stream>>>(gu_ptr, q_out, s_out, M, inter_size);
    else
        silu_mul_to_int8_g128_kernel<false><<<dim3(gx, gy), kQuantThreads, 0, cu_stream>>>(gu_ptr, q_out, s_out, M, inter_size);
    return (cudaGetLastError() == cudaSuccess) ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_int8_repack_flat_weight(
    const int8_t* src_rowmajor, int8_t* dst_flat,
    int32_t num_experts, int32_t N, int32_t K, Sm75Stream stream) {
    if (num_experts <= 0 || N <= 0 || K <= 0 || (K & 15) != 0) return SM75_ERR_INVALID_ARG;
    if (src_rowmajor == nullptr || dst_flat == nullptr || src_rowmajor == dst_flat) return SM75_ERR_INVALID_ARG;
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    const int32_t k_chunks = K >> 4;
    if (is_aligned_16(src_rowmajor) && is_aligned_16(dst_flat)) {
        const unsigned int gx = static_cast<unsigned int>((k_chunks + kRepackTile - 1) / kRepackTile);
        const int32_t n_tiles = (N + kRepackTile - 1) / kRepackTile;
        const unsigned int gy = static_cast<unsigned int>(n_tiles <= 65535 ? n_tiles : 65535);
        const unsigned int gz = static_cast<unsigned int>(num_experts <= 65535 ? num_experts : 65535);
        int8_repack_flat_weight_v16_kernel<<<dim3(gx, gy, gz), dim3(kRepackTile, kRepackTile), 0, cu_stream>>>(
            reinterpret_cast<const int4*>(src_rowmajor), reinterpret_cast<int4*>(dst_flat), num_experts, N, k_chunks);
    } else {
        const int64_t total_chunks = static_cast<int64_t>(num_experts) * static_cast<int64_t>(N) * static_cast<int64_t>(k_chunks);
        const int64_t blocks = (total_chunks + 255) / 256;
        const unsigned int gx = static_cast<unsigned int>(blocks <= 65535 ? blocks : 65535);
        int8_repack_flat_weight_byte_kernel<<<gx, 256, 0, cu_stream>>>(src_rowmajor, dst_flat, num_experts, N, k_chunks);
    }
    return (cudaGetLastError() == cudaSuccess) ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_hc_down_inj_gemv_w8a16(
    const void* x_norm_fp16, const int8_t* w_down_flat, const float* w_down_scale,
    const void* w_inj_fp16, float* down_partial_fp32, void* out_inj_fp16,
    int32_t M, int32_t hc_hidden, int32_t lowrank, int32_t hc_count,
    int32_t bs_is_humming_layout, int32_t split_k, Sm75Stream stream) {
    if (M < 0 || hc_hidden <= 0 || (hc_hidden & 127) != 0 || lowrank <= 0 || hc_count <= 0 || split_k <= 0)
        return SM75_ERR_INVALID_ARG;
    if (bs_is_humming_layout != 0 && (lowrank & 63) != 0) return SM75_ERR_INVALID_ARG;
    if (x_norm_fp16 == nullptr || w_down_flat == nullptr || w_down_scale == nullptr || down_partial_fp32 == nullptr)
        return SM75_ERR_INVALID_ARG;
    if (w_inj_fp16 != nullptr && out_inj_fp16 == nullptr) return SM75_ERR_INVALID_ARG;
    if (M == 0) return SM75_OK;
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    const bool do_inj = (w_inj_fp16 != nullptr && out_inj_fp16 != nullptr);
    const bool aligned = is_aligned_16(x_norm_fp16) && is_aligned_16(w_down_flat) && (!do_inj || is_aligned_16(w_inj_fp16));
    if (aligned) {
        const uint4* x_u4 = reinterpret_cast<const uint4*>(x_norm_fp16);
        const int4* wd_v4 = reinterpret_cast<const int4*>(w_down_flat);
        const uint4* wi_u4 = do_inj ? reinterpret_cast<const uint4*>(w_inj_fp16) : nullptr;
        __half* inj_out = do_inj ? reinterpret_cast<__half*>(out_inj_fp16) : nullptr;
        if (M == 1) launch_hc_down_inj_gemv_w8a16_aligned<1>(x_u4, wd_v4, w_down_scale, wi_u4, down_partial_fp32, inj_out, M, hc_hidden, lowrank, hc_count, bs_is_humming_layout, split_k, cu_stream);
        else if (M == 2) launch_hc_down_inj_gemv_w8a16_aligned<2>(x_u4, wd_v4, w_down_scale, wi_u4, down_partial_fp32, inj_out, M, hc_hidden, lowrank, hc_count, bs_is_humming_layout, split_k, cu_stream);
        else if (M <= 4) launch_hc_down_inj_gemv_w8a16_aligned<4>(x_u4, wd_v4, w_down_scale, wi_u4, down_partial_fp32, inj_out, M, hc_hidden, lowrank, hc_count, bs_is_humming_layout, split_k, cu_stream);
        else launch_hc_down_inj_gemv_w8a16_aligned<8>(x_u4, wd_v4, w_down_scale, wi_u4, down_partial_fp32, inj_out, M, hc_hidden, lowrank, hc_count, bs_is_humming_layout, split_k, cu_stream);
    } else {
        const int32_t total_cols = lowrank + (do_inj ? hc_count : 0);
        const unsigned int gx = static_cast<unsigned int>((total_cols + kGemvThreads - 1) / kGemvThreads);
        const unsigned int gy = static_cast<unsigned int>(split_k <= 65535 ? split_k : 65535);
        const unsigned int gz = static_cast<unsigned int>(M <= 65535 ? M : 65535);
        hc_down_inj_gemv_w8a16_unaligned_kernel<<<dim3(gx, gy, gz), kGemvThreads, 0, cu_stream>>>(
            reinterpret_cast<const __half*>(x_norm_fp16), w_down_flat, w_down_scale,
            do_inj ? reinterpret_cast<const __half*>(w_inj_fp16) : nullptr,
            down_partial_fp32, do_inj ? reinterpret_cast<__half*>(out_inj_fp16) : nullptr,
            M, hc_hidden, lowrank, hc_count, bs_is_humming_layout, split_k);
    }
    return (cudaGetLastError() == cudaSuccess) ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_hc_up_gate_mix_gemv_w8a16(
    const float* down_partial_fp32, const int8_t* w_up_flat, const float* w_up_scale,
    const void* x_norm_fp16, void* out_block_in_fp16, int32_t M, int32_t hidden_size,
    int32_t lowrank, int32_t hc_count, int32_t bs_is_humming_layout, int32_t split_k, Sm75Stream stream) {
    if (split_k == -1) {
        if (M < 0 || hidden_size <= 0 || lowrank <= 0 || (lowrank & 127) != 0 || hc_count <= 0)
            return SM75_ERR_INVALID_ARG;
        const int64_t total_n = static_cast<int64_t>(hc_count) * static_cast<int64_t>(hidden_size);
        if (total_n > 2147483647LL) return SM75_ERR_INVALID_ARG;
        if (down_partial_fp32 == nullptr || w_up_flat == nullptr || w_up_scale == nullptr ||
            x_norm_fp16 == nullptr || out_block_in_fp16 == nullptr)
            return SM75_ERR_INVALID_ARG;
        if (hc_count != 4 || (hidden_size & 63) != 0 || !is_aligned_16(w_up_flat) ||
            !is_aligned_16(down_partial_fp32) || !is_aligned_4(x_norm_fp16) || !is_aligned_4(out_block_in_fp16))
            return SM75_ERR_UNSUPPORTED;
        if (M == 0) return SM75_OK;
        cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
        const unsigned int gx = static_cast<unsigned int>(hidden_size / kHcTcBN);
        const int32_t m_blocks = (M + kHcTcBM - 1) / kHcTcBM;
        const unsigned int gy = static_cast<unsigned int>(m_blocks <= 65535 ? m_blocks : 65535);
        hc_up_gate_mix_prefill_tc_sm75_kernel<<<dim3(gx, gy), kGemvThreads, 0, cu_stream>>>(
            reinterpret_cast<const __half*>(down_partial_fp32), reinterpret_cast<const int4*>(w_up_flat),
            w_up_scale, reinterpret_cast<const __half*>(x_norm_fp16),
            reinterpret_cast<__half*>(out_block_in_fp16), M, hidden_size, lowrank, bs_is_humming_layout);
        return (cudaGetLastError() == cudaSuccess) ? SM75_OK : SM75_ERR_CUDA;
    }
    if (M < 0 || hidden_size <= 0 || lowrank <= 0 || (lowrank & 127) != 0 || hc_count <= 0 || split_k <= 0)
        return SM75_ERR_INVALID_ARG;
    const int64_t total_n = static_cast<int64_t>(hc_count) * static_cast<int64_t>(hidden_size);
    if (total_n > 2147483647LL) return SM75_ERR_INVALID_ARG;
    if (bs_is_humming_layout != 0 && (total_n & 63) != 0) return SM75_ERR_INVALID_ARG;
    if (down_partial_fp32 == nullptr || w_up_flat == nullptr || w_up_scale == nullptr ||
        x_norm_fp16 == nullptr || out_block_in_fp16 == nullptr)
        return SM75_ERR_INVALID_ARG;
    if (M == 0) return SM75_OK;
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    const __half* xn_ptr = reinterpret_cast<const __half*>(x_norm_fp16);
    __half* out_ptr = reinterpret_cast<__half*>(out_block_in_fp16);
    if (is_aligned_16(w_up_flat)) {
        const int4* wu_v4 = reinterpret_cast<const int4*>(w_up_flat);
        if (M == 1) launch_hc_up_gate_mix_gemv_w8a16_aligned<1>(down_partial_fp32, wu_v4, w_up_scale, xn_ptr, out_ptr, M, hidden_size, lowrank, hc_count, bs_is_humming_layout, split_k, cu_stream);
        else if (M == 2) launch_hc_up_gate_mix_gemv_w8a16_aligned<2>(down_partial_fp32, wu_v4, w_up_scale, xn_ptr, out_ptr, M, hidden_size, lowrank, hc_count, bs_is_humming_layout, split_k, cu_stream);
        else if (M <= 4) launch_hc_up_gate_mix_gemv_w8a16_aligned<4>(down_partial_fp32, wu_v4, w_up_scale, xn_ptr, out_ptr, M, hidden_size, lowrank, hc_count, bs_is_humming_layout, split_k, cu_stream);
        else launch_hc_up_gate_mix_gemv_w8a16_aligned<8>(down_partial_fp32, wu_v4, w_up_scale, xn_ptr, out_ptr, M, hidden_size, lowrank, hc_count, bs_is_humming_layout, split_k, cu_stream);
    } else {
        const unsigned int gx = static_cast<unsigned int>((hidden_size + kGemvThreads - 1) / kGemvThreads);
        const unsigned int gy = static_cast<unsigned int>(M <= 65535 ? M : 65535);
        hc_up_gate_mix_gemv_w8a16_unaligned_kernel<<<dim3(gx, gy), kGemvThreads, 0, cu_stream>>>(
            down_partial_fp32, w_up_flat, w_up_scale, xn_ptr, out_ptr, M, hidden_size, lowrank, hc_count, bs_is_humming_layout, split_k);
    }
    return (cudaGetLastError() == cudaSuccess) ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_hc_combine_norm_to_int8_g128(
    const void* residual_fp16, const void* block_out_fp16, const void* inj_logits_fp16,
    const void* norm_weight_fp16, void* out_res_fp16, void* x_norm_fp16_out,
    int8_t* q_out, float* s_out, int32_t M, int32_t hidden_size, int32_t hc_count, float eps, Sm75Stream stream) {
    if (M < 0 || hidden_size <= 0 || (hidden_size & 127) != 0 || hc_count <= 0) return SM75_ERR_INVALID_ARG;
    if (residual_fp16 == nullptr || norm_weight_fp16 == nullptr || x_norm_fp16_out == nullptr || q_out == nullptr || s_out == nullptr)
        return SM75_ERR_INVALID_ARG;
    if (M == 0) return SM75_OK;
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    const __half* res_ptr = reinterpret_cast<const __half*>(residual_fp16);
    const __half* blk_ptr = reinterpret_cast<const __half*>(block_out_fp16);
    const __half* inj_ptr = reinterpret_cast<const __half*>(inj_logits_fp16);
    const __half* nw_ptr = reinterpret_cast<const __half*>(norm_weight_fp16);
    __half* out_res_ptr = reinterpret_cast<__half*>(out_res_fp16);
    __half* xn_out_ptr = reinterpret_cast<__half*>(x_norm_fp16_out);
    const bool aligned = is_aligned_8(residual_fp16) && is_aligned_8(norm_weight_fp16) &&
        is_aligned_8(x_norm_fp16_out) && is_aligned_4(q_out) &&
        (block_out_fp16 == nullptr || is_aligned_8(block_out_fp16)) &&
        (out_res_fp16 == nullptr || is_aligned_8(out_res_fp16));
    if (aligned) launch_hc_combine_norm_to_int8_g128<true>(res_ptr, blk_ptr, inj_ptr, nw_ptr, out_res_ptr, xn_out_ptr, q_out, s_out, M, hidden_size, hc_count, eps, cu_stream);
    else launch_hc_combine_norm_to_int8_g128<false>(res_ptr, blk_ptr, inj_ptr, nw_ptr, out_res_ptr, xn_out_ptr, q_out, s_out, M, hidden_size, hc_count, eps, cu_stream);
    return (cudaGetLastError() == cudaSuccess) ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_hc_silu_div_to_int8_g128(
    const void* down_fp16, int8_t* q_out, float* s_out,
    int32_t M, int32_t lowrank, int32_t hc_count, Sm75Stream stream) {
    if (M < 0 || lowrank <= 0 || (lowrank & 127) != 0 || hc_count <= 0) return SM75_ERR_INVALID_ARG;
    if (down_fp16 == nullptr || q_out == nullptr || s_out == nullptr) return SM75_ERR_INVALID_ARG;
    if (M == 0) return SM75_OK;
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    const int64_t total_groups = static_cast<int64_t>(M) * static_cast<int64_t>(lowrank >> 7);
    const int64_t blocks_needed = (total_groups + kQuantWarps - 1) / kQuantWarps;
    const unsigned int gx = static_cast<unsigned int>(blocks_needed <= 65535 ? blocks_needed : 65535);
    const __half* down_ptr = reinterpret_cast<const __half*>(down_fp16);
    const float f_hc = static_cast<float>(hc_count);
    if (is_aligned_8(down_fp16) && is_aligned_4(q_out))
        hc_silu_div_to_int8_g128_kernel<true><<<gx, kQuantThreads, 0, cu_stream>>>(down_ptr, q_out, s_out, total_groups, f_hc);
    else
        hc_silu_div_to_int8_g128_kernel<false><<<gx, kQuantThreads, 0, cu_stream>>>(down_ptr, q_out, s_out, total_groups, f_hc);
    return (cudaGetLastError() == cudaSuccess) ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" int sm75_skinny_moe_int8_g128_w8a16(
    const void* d_x_fp16, const void* d_w_i8, const void* d_w_scale,
    const int32_t* d_expert_ids, const float* d_row_scales, void* d_out_fp16,
    int m_compact, int n, int k, int num_experts, cudaStream_t stream) {
    if (m_compact < 0 || n <= 0 || k <= 0 || (k & 127) != 0 || (n & 63) != 0 || num_experts <= 0)
        return SM75_ERR_INVALID_ARG;
    if (d_x_fp16 == nullptr || d_w_i8 == nullptr || d_w_scale == nullptr || d_expert_ids == nullptr || d_out_fp16 == nullptr)
        return SM75_ERR_INVALID_ARG;
    if (m_compact == 0) return SM75_OK;
    __half* out_ptr = reinterpret_cast<__half*>(d_out_fp16);
    const float* ws_ptr = reinterpret_cast<const float*>(d_w_scale);
    const unsigned int gy = static_cast<unsigned int>(m_compact <= 65535 ? m_compact : 65535);
    if (is_aligned_16(d_x_fp16) && is_aligned_16(d_w_i8)) {
        const uint4* a_u4 = reinterpret_cast<const uint4*>(d_x_fp16);
        const int4* w_v4 = reinterpret_cast<const int4*>(d_w_i8);
        if (k <= 256) {
            if (n >= 1024) {
                const unsigned int gx = static_cast<unsigned int>((n + 31) / 32);
                skinny_moe_int8_g128_w8a16_small_k_kernel<4, 128, 4><<<dim3(gx, gy), 128, 0, stream>>>(
                    a_u4, w_v4, ws_ptr, d_expert_ids, d_row_scales, out_ptr, m_compact, n, k, num_experts);
            } else {
                const unsigned int gx = static_cast<unsigned int>((n + 7) / 8);
                skinny_moe_int8_g128_w8a16_small_k_kernel<1, 32, 8><<<dim3(gx, gy), 32, 0, stream>>>(
                    a_u4, w_v4, ws_ptr, d_expert_ids, d_row_scales, out_ptr, m_compact, n, k, num_experts);
            }
        } else {
            const int32_t n_tiles = (n + 7) / 8;
            const unsigned int gx = static_cast<unsigned int>(n_tiles);
            const int32_t sm_count = resolve_sm_count_cached(stream);
            const int64_t total_ctas = static_cast<int64_t>(m_compact) * static_cast<int64_t>(n_tiles);
            if (k >= 1024 && total_ctas < static_cast<int64_t>(sm_count) * 4)
                skinny_moe_int8_g128_w8a16_kernel<8, 256, 2><<<dim3(gx, gy), 256, 0, stream>>>(
                    a_u4, w_v4, ws_ptr, d_expert_ids, d_row_scales, out_ptr, m_compact, n, k, num_experts);
            else
                skinny_moe_int8_g128_w8a16_kernel<4, 128, 4><<<dim3(gx, gy), 128, 0, stream>>>(
                    a_u4, w_v4, ws_ptr, d_expert_ids, d_row_scales, out_ptr, m_compact, n, k, num_experts);
        }
    } else {
        const unsigned int gx = static_cast<unsigned int>((n + kGemvThreads - 1) / kGemvThreads);
        skinny_moe_int8_g128_w8a16_unaligned_kernel<<<dim3(gx, gy), kGemvThreads, 0, stream>>>(
            reinterpret_cast<const __half*>(d_x_fp16), reinterpret_cast<const int8_t*>(d_w_i8),
            ws_ptr, d_expert_ids, d_row_scales, out_ptr, m_compact, n, k, num_experts);
    }
    return (cudaGetLastError() == cudaSuccess) ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" int sm75_moe_scatter_add_weighted_compact_fp16(
    const void* d_w2_raw_fp16, const float* d_compact_weights, const int32_t* d_compact_token_idx,
    void* d_out_fp16, int m_compact, int hidden_size, cudaStream_t stream) {
    if (m_compact < 0 || hidden_size <= 0) return SM75_ERR_INVALID_ARG;
    if (d_w2_raw_fp16 == nullptr || d_compact_token_idx == nullptr || d_out_fp16 == nullptr) return SM75_ERR_INVALID_ARG;
    if (m_compact == 0) return SM75_OK;
    const unsigned int gx = static_cast<unsigned int>(m_compact);
    if ((hidden_size & 7) == 0 && is_aligned_16(d_w2_raw_fp16) && is_aligned_16(d_out_fp16)) {
        const int32_t hidden_vec8 = hidden_size >> 3;
        const unsigned int gy = static_cast<unsigned int>((hidden_vec8 + 255) / 256);
        moe_scatter_add_weighted_compact_vec8_kernel<<<dim3(gx, gy), 256, 0, stream>>>(
            reinterpret_cast<const uint4*>(d_w2_raw_fp16), d_compact_weights, d_compact_token_idx,
            reinterpret_cast<__half2*>(d_out_fp16), m_compact, hidden_vec8);
    } else if ((hidden_size & 1) == 0 && is_aligned_4(d_w2_raw_fp16) && is_aligned_4(d_out_fp16)) {
        const int32_t hidden_h2 = hidden_size >> 1;
        const unsigned int gy = static_cast<unsigned int>((hidden_h2 + 255) / 256);
        moe_scatter_add_weighted_compact_half2_kernel<<<dim3(gx, gy), 256, 0, stream>>>(
            reinterpret_cast<const __half2*>(d_w2_raw_fp16), d_compact_weights, d_compact_token_idx,
            reinterpret_cast<__half2*>(d_out_fp16), m_compact, hidden_h2);
    } else {
        const unsigned int gy = static_cast<unsigned int>((hidden_size + 255) / 256);
        moe_scatter_add_weighted_compact_scalar_kernel<<<dim3(gx, gy), 256, 0, stream>>>(
            reinterpret_cast<const __half*>(d_w2_raw_fp16), d_compact_weights, d_compact_token_idx,
            reinterpret_cast<__half*>(d_out_fp16), m_compact, hidden_size);
    }
    return (cudaGetLastError() == cudaSuccess) ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_quantize_per_row_i8_fp16(
    const void* d_x_fp16, int8_t* d_x_i8, float* d_row_scale_f32, int32_t m, int32_t k, Sm75Stream stream) {
    if (m < 0 || k <= 0) return SM75_ERR_INVALID_ARG;
    if (d_x_fp16 == nullptr || d_x_i8 == nullptr || d_row_scale_f32 == nullptr) return SM75_ERR_INVALID_ARG;
    if (m == 0) return SM75_OK;
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    const unsigned int gx = static_cast<unsigned int>(m);
    if ((k & 7) == 0 && is_aligned_16(d_x_fp16) && is_aligned_8(d_x_i8))
        quantize_per_row_i8_fp16_vec8_kernel<<<gx, 256, 0, cu_stream>>>(
            reinterpret_cast<const uint4*>(d_x_fp16), reinterpret_cast<uint2*>(d_x_i8), d_row_scale_f32, m, k >> 3);
    else
        quantize_per_row_i8_fp16_scalar_kernel<<<gx, 256, 0, cu_stream>>>(
            reinterpret_cast<const __half*>(d_x_fp16), d_x_i8, d_row_scale_f32, m, k);
    return (cudaGetLastError() == cudaSuccess) ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_dequant_i32_per_row_col_to_fp16(
    const int32_t* d_c_i32, const float* d_row_scale_f32, const float* d_col_scale_f32,
    void* d_out_fp16, int32_t m, int32_t n, Sm75Stream stream) {
    if (m < 0 || n <= 0) return SM75_ERR_INVALID_ARG;
    if (d_c_i32 == nullptr || d_row_scale_f32 == nullptr || d_col_scale_f32 == nullptr || d_out_fp16 == nullptr)
        return SM75_ERR_INVALID_ARG;
    if (m == 0) return SM75_OK;
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    if ((n & 3) == 0 && is_aligned_16(d_c_i32) && is_aligned_16(d_col_scale_f32) && is_aligned_8(d_out_fp16)) {
        const int32_t n_v4 = n >> 2;
        const int64_t blocks = (static_cast<int64_t>(m) * static_cast<int64_t>(n_v4) + 255) / 256;
        const unsigned int gx = static_cast<unsigned int>(blocks <= 65535 ? blocks : 65535);
        dequant_i32_per_row_col_to_fp16_vec4_kernel<<<gx, 256, 0, cu_stream>>>(
            reinterpret_cast<const int4*>(d_c_i32), d_row_scale_f32, reinterpret_cast<const float4*>(d_col_scale_f32),
            reinterpret_cast<uint2*>(d_out_fp16), static_cast<int64_t>(m) * static_cast<int64_t>(n_v4), n_v4);
    } else {
        const int64_t total_elems = static_cast<int64_t>(m) * static_cast<int64_t>(n);
        const int64_t blocks = (total_elems + 255) / 256;
        const unsigned int gx = static_cast<unsigned int>(blocks <= 65535 ? blocks : 65535);
        dequant_i32_per_row_col_to_fp16_scalar_kernel<<<gx, 256, 0, cu_stream>>>(
            d_c_i32, d_row_scale_f32, d_col_scale_f32, reinterpret_cast<__half*>(d_out_fp16), total_elems, n);
    }
    return (cudaGetLastError() == cudaSuccess) ? SM75_OK : SM75_ERR_CUDA;
}

