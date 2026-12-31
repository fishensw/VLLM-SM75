// SPDX-License-Identifier: Apache-2.0
// Pure C-ABI SM75 (Turing / Tesla T10) Fused Prefill HyperConnection Kernels (Contract C-102):
//   1. sm75_hc_stage1_norm_int8_inj_sm75 :
//        Fuses residual combine (hc_streams += inj_prev * block_out) + per-stream (1+w) RMSNorm
//        + DynamicGroup128 INT8 quantization (out_q_int8, out_s_fp32) + factored out_rrms_fp32
//        + w_inj 4 dot products ([rows, 8192] @ [8192, 4] -> out_inj_fp16) directly from live
//        registers (eliminates 80 MB d_xn FP16 write + w_inj cuBLAS re-read).
//   2. sm75_hc_stage2a_down_imma_silu_sm75 :
//        256T (2M x 4N warps), BM=32, BN=128 (exact 1 output Group128), BK=64 double-buffered
//        SM75 130-TOPS INT8 IMMA (mma.sync.aligned.m8n8k16.row.col.satfinite.s32.s8.s8.s32) with
//        XOR-swizzled 0-bank-conflict SMEM (21,760 B <= 28 KiB, 2 CTAs/SM @ Carveout=100),
//        CTA M-swizzle for L2 weight reuse, and union epilogue sEpi[32][128] fusing
//        silu(x / hc_count) + warp-collective DynamicGroup128 quantization directly into
//        (out_down_q_int8, out_down_s_fp32) (zero d_down_fp16 bounce, zero extra launch).
//   3. sm75_hc_stage2_up_imma_gate_mix_sm75 :
//        256T (4M x 2N warps), BM=64, BN=64, BK=64 double-buffered sB[2] SM75 130-TOPS INT8 IMMA
//        with XOR-swizzled 0-bank-conflict SMEM (26,112 B <= 28 KiB, 2 CTAs/SM @ Carveout=100),
//        CTA M-swizzle, resident sA/sAs for bottleneck_dim <= 256, and coalesced 16B LDG.128 /
//        STG.128 factored hc_gate_mix epilogue aliased over sB (zero d_gate write+read).
//
// SM75 Hard Invariants:
//   - Strictly sm_75 PTX (mma.m8n8k16.s8, ex2.approx.ftz.f32, rcp.approx.ftz.f32)
//   - Strictly 0 B LMEM + 0 B STACK (zero dynamically indexed local arrays, zero libdevice calls)
//   - Stage 1 SMEM <= 512 B; Stage 2a SMEM = 21,760 B; Stage 2b SMEM = 26,112 B (<= 28 KiB)
//   - Graph-safe per-device PreferredSharedMemoryCarveout=100, pure LF, zero PyTorch/Python headers.

#include "sm75_aot.h"

#include <atomic>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int kHcCount = 4;
constexpr int kStage1Threads = 512;          // 16 warps -> exact 1 warp/group128 for H=2048
constexpr int kStage1Warps = kStage1Threads / 32;
constexpr int kStage2Threads = 256;          // 8 warps/CTA -> 16 warps/SM (50% occ @ 2 CTAs/SM)
constexpr int kCtaSwizzleM = 8;              // 8 M-tiles grouped per N-tile for L2 weight reuse

constexpr int kS2aBM = 32;
constexpr int kS2aBN = 128;                  // Exact 1 output DynamicGroup128
constexpr int kS2aBK = 64;                   // 16 u32 / row (4 uint4 chunks)
constexpr int kS2aBKU32 = kS2aBK / 4;

constexpr int kS2bBM = 64;
constexpr int kS2bBN = 64;
constexpr int kS2bBK = 64;                   // 16 u32 / row (4 uint4 chunks)
constexpr int kS2bBKU32 = kS2bBK / 4;
constexpr int kS2bMaxResK = 256;             // Full Qwen4 bottleneck_dim=256 resident in sA
constexpr int kS2bAU32 = kS2bMaxResK / 4;    // 64 u32 / row (16 uint4 chunks; 2x8 for !resident_a)

constexpr float kLog2E = 1.44269504088896340736f;
constexpr float kMinQuantAmax = 1e-30f;

struct Stage2aPipeSmem {
    uint32_t sA[2][kS2aBM][kS2aBKU32];       //  4,096 B
    uint32_t sB[2][kS2aBN][kS2aBKU32];       // 16,384 B
    float sAs[2][kS2aBM];                    //    256 B
    float sBs[2][kS2aBN];                    //  1,024 B
};

union Stage2aSmem {
    Stage2aPipeSmem p;
    float sEpi[kS2aBM][kS2aBN];              // 16,384 B <= 21,760 B
};

union Stage2bBOrEpiSmem {
    uint32_t sB[2][kS2bBN][kS2bBKU32];       //  8,192 B
    __half sEpi[kS2bBM][kS2bBN];             //  8,192 B
};

struct Stage2bSmem {
    uint32_t sA[kS2bBM][kS2bAU32];           // 16,384 B
    Stage2bBOrEpiSmem u;                     //  8,192 B
    float sAs[2][kS2bBM];                    //    512 B
    float sBs[2][kS2bBN];                    //    512 B
    float sNw[kS2bBN];                       //    256 B
    float sRrms[kS2bBM];                     //    256 B
};

static_assert(sizeof(Stage2aSmem) == 21760 && sizeof(Stage2aSmem) <= 28 * 1024,
              "HC Stage 2a IMMA SMEM must be 21,760 B <= 28 KiB for 2 CTAs/SM on SM75");
static_assert(sizeof(Stage2bSmem) == 26112 && sizeof(Stage2bSmem) <= 28 * 1024,
              "HC Stage 2b IMMA SMEM must be 26,112 B <= 28 KiB for 2 CTAs/SM on SM75");

__host__ __forceinline__ bool is_aligned_16(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u; }
__host__ __forceinline__ bool is_aligned_8(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 7u) == 0u; }
__host__ __forceinline__ bool is_aligned_4(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 3u) == 0u; }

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

__device__ __forceinline__ uint32_t scale_xn_h2_u32(uint32_t raw, float rrms, float nw0, float nw1) {
    const float2 hf = __half22float2(u32_to_half2(raw));
    return half2_to_u32(__floats2half2_rn(hf.x * rrms * nw0, hf.y * rrms * nw1));
}

// Pure SM75 PTX sigmoid (0 B LMEM, 0 B STACK, max error < 1e-6).
__device__ __forceinline__ float ptx_sigmoid_f32(float x) {
    const float ax = fabsf(x);
    const float arg = fmaxf(-ax * kLog2E, -120.0f);
    float e, r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(arg));
    const float denom = 1.0f + e;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(denom));
    const float inv = r * fmaf(-denom, r, 2.0f);
    return (x >= 0.0f) ? inv : (e * inv);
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
        const float wv = (lane < kStage1Warps) ? smem_warps[lane] : 0.0f;
        total = warp_reduce_sum(wv);
    }
    return total;
}

__device__ __forceinline__ float sanitize_finite_f32(float v) {
    const uint32_t bits = __float_as_uint(v);
    if ((bits & 0x7f800000u) != 0x7f800000u) return v;
    if ((bits & 0x007fffffu) != 0u) return 0.0f;
    return (bits & 0x80000000u) ? -65504.0f : 65504.0f;
}

__device__ __forceinline__ int8_t quantize_f32_to_s8(float v, float inv_scale) {
    int32_t q = __float2int_rn(v * inv_scale);
    return static_cast<int8_t>(q > 127 ? 127 : (q < -127 ? -127 : q));
}

__device__ __forceinline__ uint32_t pack_s8x4(int8_t q0, int8_t q1, int8_t q2, int8_t q3) {
    return (static_cast<uint32_t>(static_cast<uint8_t>(q0)) << 0) |
           (static_cast<uint32_t>(static_cast<uint8_t>(q1)) << 8) |
           (static_cast<uint32_t>(static_cast<uint8_t>(q2)) << 16) |
           (static_cast<uint32_t>(static_cast<uint8_t>(q3)) << 24);
}

template <bool ALIGNED>
__device__ __forceinline__ uint4 load_i8x16_u4_ro(const int8_t* ptr) {
    if constexpr (ALIGNED) {
        return __ldg(reinterpret_cast<const uint4*>(ptr));
    } else {
        uint4 v;
        v.x = pack_s8x4(__ldg(ptr + 0), __ldg(ptr + 1), __ldg(ptr + 2), __ldg(ptr + 3));
        v.y = pack_s8x4(__ldg(ptr + 4), __ldg(ptr + 5), __ldg(ptr + 6), __ldg(ptr + 7));
        v.z = pack_s8x4(__ldg(ptr + 8), __ldg(ptr + 9), __ldg(ptr + 10), __ldg(ptr + 11));
        v.w = pack_s8x4(__ldg(ptr + 12), __ldg(ptr + 13), __ldg(ptr + 14), __ldg(ptr + 15));
        return v;
    }
}

template <bool ALIGNED>
__device__ __forceinline__ void load_f16x4_ro(
    const __half* base, int64_t idx4, float& v0, float& v1, float& v2, float& v3) {
    if constexpr (ALIGNED) {
        const uint2 raw = __ldg(reinterpret_cast<const uint2*>(base) + idx4);
        const float2 p0 = __half22float2(u32_to_half2(raw.x));
        const float2 p1 = __half22float2(u32_to_half2(raw.y));
        v0 = p0.x; v1 = p0.y; v2 = p1.x; v3 = p1.y;
    } else {
        const __half* p = base + idx4 * 4;
        v0 = __half2float(ldg_half(p + 0)); v1 = __half2float(ldg_half(p + 1));
        v2 = __half2float(ldg_half(p + 2)); v3 = __half2float(ldg_half(p + 3));
    }
}

template <bool ALIGNED>
__device__ __forceinline__ void load_f16x4_h2(
    const __half* base, int64_t idx4, __half2& h0, __half2& h1) {
    if constexpr (ALIGNED) {
        const uint2 raw = reinterpret_cast<const uint2*>(base)[idx4];
        h0 = u32_to_half2(raw.x); h1 = u32_to_half2(raw.y);
    } else {
        const __half* p = base + idx4 * 4;
        const __half_raw r0 = p[0], r1 = p[1], r2 = p[2], r3 = p[3];
        __half2_raw p0, p1;
        p0.x = r0.x; p0.y = r1.x; p1.x = r2.x; p1.y = r3.x;
        h0 = __half2(p0); h1 = __half2(p1);
    }
}

template <bool ALIGNED>
__device__ __forceinline__ void store_f16x4_h2(
    __half* base, int64_t idx4, __half2 h0, __half2 h1) {
    if constexpr (ALIGNED) {
        reinterpret_cast<uint2*>(base)[idx4] = make_uint2(half2_to_u32(h0), half2_to_u32(h1));
    } else {
        __half* p = base + idx4 * 4;
        const __half2_raw r0 = h0, r1 = h1;
        __half_raw t;
        t.x = r0.x; p[0] = __half(t); t.x = r0.y; p[1] = __half(t);
        t.x = r1.x; p[2] = __half(t); t.x = r1.y; p[3] = __half(t);
    }
}

template <bool ALIGNED16>
__device__ __forceinline__ uint4 load_f16x8_ro(const __half* ptr) {
    if constexpr (ALIGNED16) {
        return __ldg(reinterpret_cast<const uint4*>(ptr));
    } else {
        const __half_raw r0 = ldg_half(ptr + 0), r1 = ldg_half(ptr + 1);
        const __half_raw r2 = ldg_half(ptr + 2), r3 = ldg_half(ptr + 3);
        const __half_raw r4 = ldg_half(ptr + 4), r5 = ldg_half(ptr + 5);
        const __half_raw r6 = ldg_half(ptr + 6), r7 = ldg_half(ptr + 7);
        return make_uint4(
            static_cast<uint32_t>(r0.x) | (static_cast<uint32_t>(r1.x) << 16),
            static_cast<uint32_t>(r2.x) | (static_cast<uint32_t>(r3.x) << 16),
            static_cast<uint32_t>(r4.x) | (static_cast<uint32_t>(r5.x) << 16),
            static_cast<uint32_t>(r6.x) | (static_cast<uint32_t>(r7.x) << 16));
    }
}

template <bool ALIGNED16>
__device__ __forceinline__ void store_f16x8(__half* ptr, uint4 v) {
    if constexpr (ALIGNED16) {
        *reinterpret_cast<uint4*>(ptr) = v;
    } else {
        __half_raw t;
        t.x = static_cast<unsigned short>(v.x & 0xffffu); ptr[0] = __half(t);
        t.x = static_cast<unsigned short>(v.x >> 16);     ptr[1] = __half(t);
        t.x = static_cast<unsigned short>(v.y & 0xffffu); ptr[2] = __half(t);
        t.x = static_cast<unsigned short>(v.y >> 16);     ptr[3] = __half(t);
        t.x = static_cast<unsigned short>(v.z & 0xffffu); ptr[4] = __half(t);
        t.x = static_cast<unsigned short>(v.z >> 16);     ptr[5] = __half(t);
        t.x = static_cast<unsigned short>(v.w & 0xffffu); ptr[6] = __half(t);
        t.x = static_cast<unsigned short>(v.w >> 16);     ptr[7] = __half(t);
    }
}

template <bool ALIGNED>
__device__ __forceinline__ void store_s8x4(
    int8_t* base, int64_t idx4, int8_t q0, int8_t q1, int8_t q2, int8_t q3) {
    if constexpr (ALIGNED) {
        reinterpret_cast<uint32_t*>(base)[idx4] = pack_s8x4(q0, q1, q2, q3);
    } else {
        int8_t* p = base + idx4 * 4;
        p[0] = q0; p[1] = q1; p[2] = q2; p[3] = q3;
    }
}

// Warp-collective DynamicGroup128 quantization matching int8_gemv_sm75.cu bit-for-bit.
template <bool ALIGNED_OUT>
__device__ __forceinline__ void warp_quantize_group128_store(
    float v0, float v1, float v2, float v3,
    int8_t* q_out, float* s_out,
    int64_t group_linear_idx, int lane) {
    v0 = sanitize_finite_f32(v0);
    v1 = sanitize_finite_f32(v1);
    v2 = sanitize_finite_f32(v2);
    v3 = sanitize_finite_f32(v3);

    const float local_amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    const float amax = warp_reduce_max(local_amax);
    const bool valid = (amax > kMinQuantAmax) && isfinite(amax);
    const float scale = valid ? (amax * (1.0f / 127.0f)) : 1.0f;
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

// Humming involutive 64-column 8x8 scale permutation index (exact match with int8_gemv_sm75.cu).
__device__ __forceinline__ int32_t map_humming_bscale_n(int32_t n) {
    return (n & ~static_cast<int32_t>(63)) | ((n & 7) << 3) | ((n >> 3) & 7);
}

__device__ __forceinline__ int32_t map_bscale_n(int32_t n, int32_t bs_is_humming) {
    return (bs_is_humming != 0) ? map_humming_bscale_n(n) : n;
}

__device__ __forceinline__ void swizzle_cta_mn(int32_t& n_tile, int32_t& m_tile) {
    const int32_t n_tiles = static_cast<int32_t>(gridDim.x);
    const int32_t m_tiles_total = static_cast<int32_t>(gridDim.y);
    const int32_t flat = static_cast<int32_t>(blockIdx.y) * n_tiles +
                         static_cast<int32_t>(blockIdx.x);
    const int32_t group_tiles = n_tiles * kCtaSwizzleM;
    const int32_t m_group = flat / group_tiles;
    const int32_t rem = flat - m_group * group_tiles;
    const int32_t m_group_start = m_group * kCtaSwizzleM;
    const int32_t cur_m_width =
        (m_tiles_total - m_group_start < kCtaSwizzleM) ? (m_tiles_total - m_group_start) : kCtaSwizzleM;
    n_tile = rem / cur_m_width;
    m_tile = m_group_start + (rem - n_tile * cur_m_width);
}

// SM75-exclusive 130 TOPS INT8 IMMA: D[8,8] += A[8,16] * B[16,8] (s8 x s8 -> s32).
__device__ __forceinline__ void mma_m8n8k16_s8_s32(
    int32_t& d0, int32_t& d1, uint32_t a0, uint32_t b0) {
    asm volatile(
        "mma.sync.aligned.m8n8k16.row.col.satfinite.s32.s8.s8.s32 "
        "{%0, %1}, {%2}, {%3}, {%0, %1};\n"
        : "+r"(d0), "+r"(d1)
        : "r"(a0), "r"(b0));
}

// =========================================================================
// 1. Stage 1: Fused Residual Combine + (1+w) RMSNorm + DynamicGroup128 INT8
//             + Factored rrms[rows, 4] + w_inj [4, 4*H] Dot Products
// =========================================================================
template <bool ALIGNED, bool SINGLE_PASS>
__global__ __launch_bounds__(kStage1Threads, 2)
void hc_stage1_norm_int8_inj_kernel(
    __half* hc_streams_fp16,
    const __half* __restrict__ block_out_fp16,
    const __half* __restrict__ norm_w_fp16,
    const __half* __restrict__ w_inj_fp16,
    int8_t* __restrict__ out_q_int8,
    float* __restrict__ out_s_fp32,
    float* __restrict__ out_rrms_fp32,
    __half* out_inj_fp16,
    int32_t rows,
    int32_t hidden_dim,
    float eps) {
    __shared__ float s_warps[kStage1Warps];
    __shared__ float s_prev_inj[kHcCount];
    __shared__ float s_inj_red[kHcCount][kStage1Warps];
    __shared__ float s_rrms;

    const int32_t t = static_cast<int32_t>(blockIdx.x);
    if (t >= rows) {
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int32_t num_groups = hidden_dim >> 7;
    const int32_t total_groups = num_groups * kHcCount;
    const bool active_grp = (warp < num_groups);
    const bool do_combine = (block_out_fp16 != nullptr);
    const bool do_inj = (w_inj_fp16 != nullptr && out_inj_fp16 != nullptr);

    if (tid < kHcCount) {
        if (do_combine) {
            if (out_inj_fp16 != nullptr) {
                const float logit = __half2float(
                    out_inj_fp16[static_cast<int64_t>(t) * kHcCount + tid]);
                s_prev_inj[tid] = 2.0f * ptx_sigmoid_f32(logit * 0.25f);
            } else {
                s_prev_inj[tid] = 1.0f;
            }
        } else {
            s_prev_inj[tid] = 0.0f;
        }
    }
    __syncthreads();

    float bo0 = 0.0f, bo1 = 0.0f, bo2 = 0.0f, bo3 = 0.0f;
    if constexpr (SINGLE_PASS) {
        if (do_combine && active_grp) {
            const int64_t bo_idx4 = (static_cast<int64_t>(t) * num_groups + warp) * 32 + lane;
            load_f16x4_ro<ALIGNED>(block_out_fp16, bo_idx4, bo0, bo1, bo2, bo3);
        }
    }

    float inj0 = 0.0f, inj1 = 0.0f, inj2 = 0.0f, inj3 = 0.0f;
    const int64_t winj_row_idx4 = static_cast<int64_t>(total_groups) * 32;

#pragma unroll
    for (int32_t s = 0; s < kHcCount; ++s) {
        const float pinj = s_prev_inj[s];
        const int64_t ts_g_base = (static_cast<int64_t>(t) * kHcCount + s) * num_groups;
        const int64_t s_g_base = static_cast<int64_t>(s) * num_groups;

        float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
        float sq = 0.0f;
        if constexpr (SINGLE_PASS) {
            if (active_grp) {
                const int64_t ts_idx4 = (ts_g_base + warp) * 32 + lane;
                __half2 hr0, hr1;
                load_f16x4_h2<ALIGNED>(hc_streams_fp16, ts_idx4, hr0, hr1);
                if (do_combine) {
                    const float2 rf0 = __half22float2(hr0);
                    const float2 rf1 = __half22float2(hr1);
                    hr0 = __floats2half2_rn(fmaf(pinj, bo0, rf0.x), fmaf(pinj, bo1, rf0.y));
                    hr1 = __floats2half2_rn(fmaf(pinj, bo2, rf1.x), fmaf(pinj, bo3, rf1.y));
                    store_f16x4_h2<ALIGNED>(hc_streams_fp16, ts_idx4, hr0, hr1);
                }
                const float2 hf0 = __half22float2(hr0);
                const float2 hf1 = __half22float2(hr1);
                r0 = hf0.x; r1 = hf0.y; r2 = hf1.x; r3 = hf1.y;
                sq = fmaf(r0, r0, fmaf(r1, r1, fmaf(r2, r2, r3 * r3)));
            }
        } else {
            for (int32_t g = warp; g < num_groups; g += kStage1Warps) {
                const int64_t ts_idx4 = (ts_g_base + g) * 32 + lane;
                __half2 hr0, hr1;
                load_f16x4_h2<ALIGNED>(hc_streams_fp16, ts_idx4, hr0, hr1);
                if (do_combine) {
                    float u0, u1, u2, u3;
                    const int64_t bo_idx4 = (static_cast<int64_t>(t) * num_groups + g) * 32 + lane;
                    load_f16x4_ro<ALIGNED>(block_out_fp16, bo_idx4, u0, u1, u2, u3);
                    const float2 rf0 = __half22float2(hr0);
                    const float2 rf1 = __half22float2(hr1);
                    hr0 = __floats2half2_rn(fmaf(pinj, u0, rf0.x), fmaf(pinj, u1, rf0.y));
                    hr1 = __floats2half2_rn(fmaf(pinj, u2, rf1.x), fmaf(pinj, u3, rf1.y));
                    store_f16x4_h2<ALIGNED>(hc_streams_fp16, ts_idx4, hr0, hr1);
                }
                const float2 hf0 = __half22float2(hr0);
                const float2 hf1 = __half22float2(hr1);
                sq = fmaf(hf0.x, hf0.x, fmaf(hf0.y, hf0.y, fmaf(hf1.x, hf1.x, fmaf(hf1.y, hf1.y, sq))));
            }
        }

        const float total_sq = block_reduce_sum_512(sq, s_warps);
        if (tid == 0) {
            const float rrms = rsqrtf(total_sq / static_cast<float>(hidden_dim) + eps);
            s_rrms = rrms;
            if (out_rrms_fp32 != nullptr) {
                out_rrms_fp32[static_cast<int64_t>(t) * kHcCount + s] = rrms;
            }
        }
        __syncthreads();

        const float rrms = s_rrms;
        const int32_t g_end = SINGLE_PASS ? (active_grp ? (warp + 1) : 0) : num_groups;
        const int32_t g_step = SINGLE_PASS ? (num_groups + 1) : kStage1Warps;
        for (int32_t g = warp; g < g_end; g += g_step) {
            const int64_t ts_idx4 = (ts_g_base + g) * 32 + lane;
            const int64_t s_idx4 = (s_g_base + g) * 32 + lane;
            float x0 = r0, x1 = r1, x2 = r2, x3 = r3;
            if constexpr (!SINGLE_PASS) {
                __half2 hr0, hr1;
                load_f16x4_h2<ALIGNED>(hc_streams_fp16, ts_idx4, hr0, hr1);
                const float2 hf0 = __half22float2(hr0);
                const float2 hf1 = __half22float2(hr1);
                x0 = hf0.x; x1 = hf0.y; x2 = hf1.x; x3 = hf1.y;
            }
            float w0, w1, w2, w3;
            load_f16x4_ro<ALIGNED>(norm_w_fp16, s_idx4, w0, w1, w2, w3);
            const __half2 xn0 = __floats2half2_rn(x0 * rrms * (1.0f + w0), x1 * rrms * (1.0f + w1));
            const __half2 xn1 = __floats2half2_rn(x2 * rrms * (1.0f + w2), x3 * rrms * (1.0f + w3));
            const float2 qf0 = __half22float2(xn0);
            const float2 qf1 = __half22float2(xn1);

            warp_quantize_group128_store<ALIGNED>(
                qf0.x, qf0.y, qf1.x, qf1.y, out_q_int8, out_s_fp32, ts_g_base + g, lane);

            if (do_inj) {
                float wi0, wi1, wi2, wi3;
                load_f16x4_ro<ALIGNED>(w_inj_fp16, 0 * winj_row_idx4 + s_idx4, wi0, wi1, wi2, wi3);
                inj0 = fmaf(qf0.x, wi0, fmaf(qf0.y, wi1, fmaf(qf1.x, wi2, fmaf(qf1.y, wi3, inj0))));
                load_f16x4_ro<ALIGNED>(w_inj_fp16, 1 * winj_row_idx4 + s_idx4, wi0, wi1, wi2, wi3);
                inj1 = fmaf(qf0.x, wi0, fmaf(qf0.y, wi1, fmaf(qf1.x, wi2, fmaf(qf1.y, wi3, inj1))));
                load_f16x4_ro<ALIGNED>(w_inj_fp16, 2 * winj_row_idx4 + s_idx4, wi0, wi1, wi2, wi3);
                inj2 = fmaf(qf0.x, wi0, fmaf(qf0.y, wi1, fmaf(qf1.x, wi2, fmaf(qf1.y, wi3, inj2))));
                load_f16x4_ro<ALIGNED>(w_inj_fp16, 3 * winj_row_idx4 + s_idx4, wi0, wi1, wi2, wi3);
                inj3 = fmaf(qf0.x, wi0, fmaf(qf0.y, wi1, fmaf(qf1.x, wi2, fmaf(qf1.y, wi3, inj3))));
            }
        }
        __syncthreads();
    }

    if (do_inj) {
        inj0 = warp_reduce_sum(inj0);
        inj1 = warp_reduce_sum(inj1);
        inj2 = warp_reduce_sum(inj2);
        inj3 = warp_reduce_sum(inj3);
        if (lane == 0) {
            s_inj_red[0][warp] = inj0;
            s_inj_red[1][warp] = inj1;
            s_inj_red[2][warp] = inj2;
            s_inj_red[3][warp] = inj3;
        }
        __syncthreads();
        if (warp < kHcCount) {
            float v = (lane < kStage1Warps) ? s_inj_red[warp][lane] : 0.0f;
            v = warp_reduce_sum(v);
            if (lane == 0) {
                out_inj_fp16[static_cast<int64_t>(t) * kHcCount + warp] = __float2half_rn(v);
            }
        }
    }
}

// =========================================================================
// 2. Stage 2a: 256T Double-Buffered 130-TOPS INT8 IMMA (BM=32, BN=128, BK=64)
//              Fused w_down + silu(x / hc_count) + DynamicGroup128 Quant
//    SMEM = 21,760 B (21.25 KiB <= 28 KiB -> 2 CTAs/SM @ Carveout=100), 0 B LMEM/STACK.
//    XOR swizzle on 16-u32 rows: sc_u4 = k4 ^ ((r >> 1) & 3) -> 0 bank conflicts on LDS.32.
// =========================================================================
template <bool ALIGNED_IO>
__global__ __launch_bounds__(kStage2Threads, 2)
void hc_stage2a_down_imma_silu_kernel(
    const int8_t* __restrict__ x_q_int8,
    const float* __restrict__ x_s_fp32,
    const uint4* __restrict__ w_down_u4,
    const float* __restrict__ w_down_s_fp32,
    int8_t* __restrict__ out_down_q_int8,
    float* __restrict__ out_down_s_fp32,
    int32_t rows,
    int32_t bottleneck_dim,
    int32_t k_dim,
    float inv_hc,
    int32_t bs_is_humming) {
    __shared__ __align__(16) Stage2aSmem smem;

    const int tid = static_cast<int>(threadIdx.x);
    const int wp = tid >> 5;
    const int lane = tid & 31;
    const int q = lane >> 2;             // 0..7
    const int t = lane & 3;              // 0..3
    const int wp_m = wp >> 2;            // 0..1 (2 warps along M = 32 rows)
    const int wp_n = wp & 3;             // 0..3 (4 warps along N = 128 cols)
    const int m_base_w = wp_m * 16;
    const int n_base_w = wp_n * 32;

    int32_t n_tile = 0, m_tile = 0;
    swizzle_cta_mn(n_tile, m_tile);
    const int32_t n0 = n_tile * kS2aBN;
    if (n0 >= bottleneck_dim) {
        return;
    }

    const int64_t N64 = static_cast<int64_t>(bottleneck_dim);
    const int64_t K64 = static_cast<int64_t>(k_dim);
    const int32_t num_groups = k_dim >> 7;
    const int32_t total_k64 = num_groups << 1;
    const int32_t out_num_groups = bottleneck_dim >> 7;
    const int32_t m_stride = static_cast<int32_t>(gridDim.y) * kS2aBM;

    // Cooperative loader coordinates: A uses tid < 128 (32x4 u4), B uses all 256 (128x4 u4).
    const int a_r = tid >> 2;            // 0..31 when tid < 128
    const int a_k4 = tid & 3;            // 0..3
    const int a_sc4 = a_k4 ^ ((a_r >> 1) & 3);
    const int b_n = tid & 127;           // 0..127
    const int b_kh = tid >> 7;           // 0 or 1
    const int b_k4_0 = b_kh * 2;         // 0 or 2
    const int b_k4_1 = b_k4_0 + 1;       // 1 or 3
    const int b_sc4_0 = b_k4_0 ^ ((b_n >> 1) & 3);
    const int b_sc4_1 = b_k4_1 ^ ((b_n >> 1) & 3);
    const int32_t b_col = n0 + b_n;
    const int32_t b_col_bs = map_bscale_n(b_col, bs_is_humming);
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

    for (int32_t m0 = m_tile * kS2aBM; m0 < rows; m0 += m_stride) {
        float totF[2][4][2];
        int32_t i_acc[2][4][2];
#pragma unroll
        for (int wm = 0; wm < 2; ++wm) {
#pragma unroll
            for (int wn = 0; wn < 4; ++wn) {
                totF[wm][wn][0] = 0.0f; totF[wm][wn][1] = 0.0f;
                i_acc[wm][wn][0] = 0;   i_acc[wm][wn][1] = 0;
            }
        }

        const bool a_row_valid = (tid < 128) && (m0 + a_r < rows);
        const int8_t* a_row_ptr =
            a_row_valid ? (x_q_int8 + static_cast<int64_t>(m0 + a_r) * K64 + a_k4 * 16) : nullptr;
        const float* as_row_ptr =
            (tid < kS2aBM && m0 + tid < rows)
                ? (x_s_fp32 + static_cast<int64_t>(m0 + tid) * num_groups)
                : nullptr;

        // Prologue: stage k64 = 0 and group 0 scales into buffer 0.
        if (tid < 128) {
            const uint4 av = a_row_valid ? load_i8x16_u4_ro<ALIGNED_IO>(a_row_ptr) : zero4;
            *reinterpret_cast<uint4*>(&smem.p.sA[0][a_r][a_sc4 << 2]) = av;
        }
        {
            const uint4 bv0 = __ldg(w_down_u4 + static_cast<int64_t>(b_k4_0) * N64 + b_col);
            const uint4 bv1 = __ldg(w_down_u4 + static_cast<int64_t>(b_k4_1) * N64 + b_col);
            *reinterpret_cast<uint4*>(&smem.p.sB[0][b_n][b_sc4_0 << 2]) = bv0;
            *reinterpret_cast<uint4*>(&smem.p.sB[0][b_n][b_sc4_1 << 2]) = bv1;
        }
        if (tid < kS2aBM) {
            smem.p.sAs[0][tid] = (as_row_ptr != nullptr) ? __ldg(as_row_ptr) : 0.0f;
        }
        if (tid < kS2aBN) {
            smem.p.sBs[0][tid] = __ldg(w_down_s_fp32 + b_col_bs);
        }
        __syncthreads();

        int stage = 0;
        for (int32_t k64 = 0; k64 < total_k64; ++k64) {
            const bool has_next = (k64 + 1 < total_k64);
            const bool is_grp_end = ((k64 & 1) != 0);
            const bool need_next_scale = has_next && is_grp_end;
            const int nxt = stage ^ 1;

            uint4 pA = zero4, pB0 = zero4, pB1 = zero4;
            float pAs = 0.0f, pBs = 0.0f;
            if (has_next) {
                const int32_t nxt_k = (k64 + 1) << 6;
                const int64_t nxt_kc = static_cast<int64_t>(k64 + 1) << 2;
                if (a_row_valid) {
                    pA = load_i8x16_u4_ro<ALIGNED_IO>(a_row_ptr + nxt_k);
                }
                pB0 = __ldg(w_down_u4 + (nxt_kc + b_k4_0) * N64 + b_col);
                pB1 = __ldg(w_down_u4 + (nxt_kc + b_k4_1) * N64 + b_col);
                if (need_next_scale) {
                    const int32_t nxt_g = (k64 + 1) >> 1;
                    if (tid < kS2aBM) {
                        pAs = (as_row_ptr != nullptr) ? __ldg(as_row_ptr + nxt_g) : 0.0f;
                    }
                    if (tid < kS2aBN) {
                        pBs = __ldg(w_down_s_fp32 + static_cast<int64_t>(nxt_g) * N64 + b_col_bs);
                    }
                }
            }

            // 4 x k16 steps = 64 K elements; zero-bank-conflict XOR LDS.32.
            const int q_sw = (q >> 1) & 3;
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int col_u32 = ((ks ^ q_sw) << 2) | t;
                const uint32_t a0 = smem.p.sA[stage][m_base_w + 0 + q][col_u32];
                const uint32_t a1 = smem.p.sA[stage][m_base_w + 8 + q][col_u32];
#pragma unroll
                for (int wn = 0; wn < 4; ++wn) {
                    const uint32_t b = smem.p.sB[stage][n_base_w + wn * 8 + q][col_u32];
                    mma_m8n8k16_s8_s32(i_acc[0][wn][0], i_acc[0][wn][1], a0, b);
                    mma_m8n8k16_s8_s32(i_acc[1][wn][0], i_acc[1][wn][1], a1, b);
                }
            }

            // Flush Group128 accumulator into FP32 totF at end of every 2nd BK=64 slice.
            if (is_grp_end) {
                const int sc_buf = (k64 >> 1) & 1;
#pragma unroll
                for (int wm = 0; wm < 2; ++wm) {
                    const float as_v = smem.p.sAs[sc_buf][m_base_w + wm * 8 + q];
#pragma unroll
                    for (int wn = 0; wn < 4; ++wn) {
                        const int c0 = n_base_w + wn * 8 + t * 2;
                        totF[wm][wn][0] = fmaf(
                            static_cast<float>(i_acc[wm][wn][0]), as_v * smem.p.sBs[sc_buf][c0],
                            totF[wm][wn][0]);
                        totF[wm][wn][1] = fmaf(
                            static_cast<float>(i_acc[wm][wn][1]), as_v * smem.p.sBs[sc_buf][c0 + 1],
                            totF[wm][wn][1]);
                        i_acc[wm][wn][0] = 0;
                        i_acc[wm][wn][1] = 0;
                    }
                }
            }

            if (has_next) {
                if (tid < 128) {
                    *reinterpret_cast<uint4*>(&smem.p.sA[nxt][a_r][a_sc4 << 2]) = pA;
                }
                *reinterpret_cast<uint4*>(&smem.p.sB[nxt][b_n][b_sc4_0 << 2]) = pB0;
                *reinterpret_cast<uint4*>(&smem.p.sB[nxt][b_n][b_sc4_1 << 2]) = pB1;
                if (need_next_scale) {
                    const int nxt_sc = ((k64 + 1) >> 1) & 1;
                    if (tid < kS2aBM) smem.p.sAs[nxt_sc][tid] = pAs;
                    if (tid < kS2aBN) smem.p.sBs[nxt_sc][tid] = pBs;
                }
                __syncthreads();
                stage = nxt;
            }
        }

        // Union epilogue: silu(totF / hc_count) -> sEpi[32][128] -> warp DynamicGroup128 quant.
        __syncthreads();
#pragma unroll
        for (int wm = 0; wm < 2; ++wm) {
            const int r_loc = m_base_w + wm * 8 + q;
#pragma unroll
            for (int wn = 0; wn < 4; ++wn) {
                const int c0 = n_base_w + wn * 8 + t * 2;
                const float v0 = totF[wm][wn][0] * inv_hc;
                const float v1 = totF[wm][wn][1] * inv_hc;
                smem.sEpi[r_loc][c0 + 0] = v0 * ptx_sigmoid_f32(v0);
                smem.sEpi[r_loc][c0 + 1] = v1 * ptx_sigmoid_f32(v1);
            }
        }
        __syncthreads();

        // 8 warps quantize 32 rows (4 rows/warp; each warp handles 1 exact Group128 = 128 elems).
#pragma unroll
        for (int r_sub = 0; r_sub < 4; ++r_sub) {
            const int r_loc = wp * 4 + r_sub;
            const int32_t r_g = m0 + r_loc;
            if (r_g < rows) {
                const float4 fv = reinterpret_cast<const float4*>(smem.sEpi[r_loc])[lane];
                const int64_t g_idx = static_cast<int64_t>(r_g) * out_num_groups + n_tile;
                warp_quantize_group128_store<ALIGNED_IO>(
                    fv.x, fv.y, fv.z, fv.w, out_down_q_int8, out_down_s_fp32, g_idx, lane);
            }
        }

        if (m0 + m_stride < rows) {
            __syncthreads();
        }
    }
}

// =========================================================================
// 3. Stage 2b: 256T Double-Buffered 130-TOPS INT8 IMMA (BM=64, BN=64, BK=64)
//              Fused w_up + Factored 16B LDG.128/STG.128 hc_gate_mix
//    SMEM = 26,112 B (25.50 KiB <= 28 KiB -> 2 CTAs/SM @ Carveout=100), 0 B LMEM/STACK.
//    - sA[64][64] u32: resident full bottleneck_dim<=256 (0-conflict swizzle (k16&8)|((k16&7)^(r&7)))
//                      or double-buffered 2x8 u4 slots for bottleneck_dim>256.
//    - sB[2][64][16] u32: 0-conflict swizzle k4 ^ ((r >> 1) & 3); aliased with sEpi[64][64] __half.
// =========================================================================
template <bool ALIGNED_A, bool ALIGNED_IO16>
__global__ __launch_bounds__(kStage2Threads, 2)
void hc_stage2_up_imma_gate_mix_kernel(
    const int8_t* __restrict__ down_q_int8,
    const float* __restrict__ down_s_fp32,
    const uint4* __restrict__ w_up_u4,
    const float* __restrict__ w_up_s_fp32,
    const __half* __restrict__ hc_streams_fp16,
    const float* __restrict__ rrms_fp32,
    const __half* __restrict__ norm_w_fp16,
    __half* __restrict__ out_block_in_fp16,
    int32_t rows,
    int32_t hidden_dim,
    int32_t bottleneck_dim) {
    __shared__ __align__(16) Stage2bSmem smem;

    const int tid = static_cast<int>(threadIdx.x);
    int32_t h_tile = 0, m_tile = 0;
    swizzle_cta_mn(h_tile, m_tile);
    const int32_t h0 = h_tile * kS2bBN;
    if (h0 >= hidden_dim) {
        return;
    }

    const int32_t num_groups = bottleneck_dim >> 7;
    const int32_t total_k64 = num_groups << 1;
    const bool resident_a = (bottleneck_dim <= kS2bMaxResK);
    const int32_t m_stride = static_cast<int32_t>(gridDim.y) * kS2bBM;

    for (int32_t m0 = m_tile * kS2bBM; m0 < rows; m0 += m_stride) {
        float mix_acc[2][4][2];
#pragma unroll
        for (int wm = 0; wm < 2; ++wm) {
#pragma unroll
            for (int wn = 0; wn < 4; ++wn) {
                mix_acc[wm][wn][0] = 0.0f;
                mix_acc[wm][wn][1] = 0.0f;
            }
        }

        // When bottleneck_dim <= 256, load ALL down_q_int8 & down_s_fp32 ONCE across all 4 streams!
        if (resident_a) {
            const int a_r = tid >> 2;
            const int a_k4 = tid & 3;
            const bool a_valid = (m0 + a_r < rows);
            const int8_t* a_ptr =
                a_valid ? (down_q_int8 + static_cast<int64_t>(m0 + a_r) * bottleneck_dim + a_k4 * 16)
                        : nullptr;
#pragma unroll 1
            for (int32_t k64 = 0; k64 < total_k64; ++k64) {
                const int k16 = (k64 << 2) + a_k4;
                const int sc_u4 = (k16 & 8) | ((k16 & 7) ^ (a_r & 7));
                const uint4 av = a_valid ? load_i8x16_u4_ro<ALIGNED_A>(a_ptr + (k64 << 6))
                                         : make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&smem.sA[a_r][sc_u4 << 2]) = av;
            }
            if (tid < kS2bBM) {
                const bool r_ok = (m0 + tid < rows);
                const float* as_p = r_ok ? (down_s_fp32 + static_cast<int64_t>(m0 + tid) * num_groups)
                                         : nullptr;
                smem.sAs[0][tid] = r_ok ? __ldg(as_p + 0) : 0.0f;
                if (num_groups > 1) {
                    smem.sAs[1][tid] = r_ok ? __ldg(as_p + 1) : 0.0f;
                }
            }
            __syncthreads();
        }

#pragma unroll 1
        for (int32_t s = 0; s < kHcCount; ++s) {
            const int64_t H64 = static_cast<int64_t>(hidden_dim);
            const int64_t N_tot = H64 * kHcCount;
            const int b_n = tid & 63;
            const int b_k4 = tid >> 6;
            const int b_sc4 = b_k4 ^ ((b_n >> 1) & 3);
            const int32_t b_col = s * hidden_dim + h0 + b_n;
            const int32_t b_col_bs = (tid < kS2bBN) ? map_humming_bscale_n(s * hidden_dim + h0 + tid) : 0;

            float gate_acc[2][4][2];
            int32_t i_acc[2][4][2];
#pragma unroll
            for (int wm = 0; wm < 2; ++wm) {
#pragma unroll
                for (int wn = 0; wn < 4; ++wn) {
                    gate_acc[wm][wn][0] = 0.0f; gate_acc[wm][wn][1] = 0.0f;
                    i_acc[wm][wn][0] = 0;       i_acc[wm][wn][1] = 0;
                }
            }

            // Prologue: stage k64=0 into buffer 0 (+ sNw/sRrms for this stream).
            if (tid < kS2bBN) {
                smem.sNw[tid] = 1.0f + __half2float(ldg_half(norm_w_fp16 + s * H64 + h0 + tid));
                smem.sBs[0][tid] = __ldg(w_up_s_fp32 + b_col_bs);
            }
            if (tid < kS2bBM) {
                const int32_t r_g = m0 + tid;
                smem.sRrms[tid] = (r_g < rows)
                                      ? __ldg(rrms_fp32 + static_cast<int64_t>(r_g) * kHcCount + s)
                                      : 0.0f;
                if (!resident_a) {
                    smem.sAs[0][tid] =
                        (r_g < rows) ? __ldg(down_s_fp32 + static_cast<int64_t>(r_g) * num_groups)
                                     : 0.0f;
                }
            }
            if (!resident_a) {
                const int a_r = tid >> 2;
                const int a_k4 = tid & 3;
                const int sc_u4 = a_k4 ^ (a_r & 7);
                const uint4 av = (m0 + a_r < rows)
                                     ? load_i8x16_u4_ro<ALIGNED_A>(
                                           down_q_int8 + static_cast<int64_t>(m0 + a_r) * bottleneck_dim +
                                           a_k4 * 16)
                                     : make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&smem.sA[a_r][sc_u4 << 2]) = av;
            }
            {
                const uint4 bv = __ldg(w_up_u4 + static_cast<int64_t>(b_k4) * N_tot + b_col);
                *reinterpret_cast<uint4*>(&smem.u.sB[0][b_n][b_sc4 << 2]) = bv;
            }
            __syncthreads();

            const int wp = tid >> 5;
            const int lane = tid & 31;
            const int q = lane >> 2;
            const int t = lane & 3;
            const int m_base_w = (wp >> 1) * 16;
            const int n_base_w = (wp & 1) * 32;

            int stage = 0;
#pragma unroll 1
            for (int32_t k64 = 0; k64 < total_k64; ++k64) {
                const bool has_next = (k64 + 1 < total_k64);
                const bool is_grp_end = ((k64 & 1) != 0);
                const bool need_next_scale = has_next && is_grp_end;
                const int nxt = stage ^ 1;

                uint4 pB = make_uint4(0u, 0u, 0u, 0u);
                float pBs = 0.0f;
                if (has_next) {
                    const int64_t nxt_kc = static_cast<int64_t>(k64 + 1) << 2;
                    pB = __ldg(w_up_u4 + (nxt_kc + b_k4) * N_tot + b_col);
                    if (need_next_scale && tid < kS2bBN) {
                        const int32_t nxt_g = (k64 + 1) >> 1;
                        pBs = __ldg(w_up_s_fp32 + static_cast<int64_t>(nxt_g) * N_tot + b_col_bs);
                    }
                }

                // 4 x k16 IMMA steps with 0-bank-conflict XOR LDS.32.
                const int q_b_sw = (q >> 1) & 3;
                const int k16_base = (k64 << 2);
                const int sa_hi_slot = resident_a ? (k16_base & 8) : (stage << 3);
                const int sa_lo_base = resident_a ? (k16_base & 4) : 0;
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const int sa_sc = sa_hi_slot | ((sa_lo_base + ks) ^ q);
                    const int sa_col = (sa_sc << 2) | t;
                    const int sb_col = ((ks ^ q_b_sw) << 2) | t;
                    const uint32_t a0 = smem.sA[m_base_w + 0 + q][sa_col];
                    const uint32_t a1 = smem.sA[m_base_w + 8 + q][sa_col];
#pragma unroll
                    for (int wn = 0; wn < 4; ++wn) {
                        const uint32_t b = smem.u.sB[stage][n_base_w + wn * 8 + q][sb_col];
                        mma_m8n8k16_s8_s32(i_acc[0][wn][0], i_acc[0][wn][1], a0, b);
                        mma_m8n8k16_s8_s32(i_acc[1][wn][0], i_acc[1][wn][1], a1, b);
                    }
                }

                if (is_grp_end) {
                    const int sc_buf = (k64 >> 1) & 1;
#pragma unroll
                    for (int wm = 0; wm < 2; ++wm) {
                        const float as_v = smem.sAs[sc_buf][m_base_w + wm * 8 + q];
#pragma unroll
                        for (int wn = 0; wn < 4; ++wn) {
                            const int c0 = n_base_w + wn * 8 + t * 2;
                            gate_acc[wm][wn][0] = fmaf(
                                static_cast<float>(i_acc[wm][wn][0]), as_v * smem.sBs[sc_buf][c0],
                                gate_acc[wm][wn][0]);
                            gate_acc[wm][wn][1] = fmaf(
                                static_cast<float>(i_acc[wm][wn][1]), as_v * smem.sBs[sc_buf][c0 + 1],
                                gate_acc[wm][wn][1]);
                            i_acc[wm][wn][0] = 0;
                            i_acc[wm][wn][1] = 0;
                        }
                    }
                }

                if (has_next) {
                    *reinterpret_cast<uint4*>(&smem.u.sB[nxt][b_n][b_sc4 << 2]) = pB;
                    if (need_next_scale && tid < kS2bBN) {
                        smem.sBs[((k64 + 1) >> 1) & 1][tid] = pBs;
                    }
                    if (!resident_a) {
                        const int a_r = tid >> 2;
                        const int a_k4 = tid & 3;
                        const int sc_u4 = (nxt << 3) | (a_k4 ^ (a_r & 7));
                        const uint4 av = (m0 + a_r < rows)
                                             ? load_i8x16_u4_ro<ALIGNED_A>(
                                                   down_q_int8 +
                                                   static_cast<int64_t>(m0 + a_r) * bottleneck_dim +
                                                   ((k64 + 1) << 6) + a_k4 * 16)
                                             : make_uint4(0u, 0u, 0u, 0u);
                        *reinterpret_cast<uint4*>(&smem.sA[a_r][sc_u4 << 2]) = av;
                        if (need_next_scale && tid < kS2bBM) {
                            const int32_t nxt_g = (k64 + 1) >> 1;
                            smem.sAs[nxt_g & 1][tid] =
                                (m0 + tid < rows)
                                    ? __ldg(down_s_fp32 +
                                            static_cast<int64_t>(m0 + tid) * num_groups + nxt_g)
                                    : 0.0f;
                        }
                    }
                    __syncthreads();
                    stage = nxt;
                }
            }

            // Stream epilogue: coalesced 16B LDG.128 of hc_streams_fp16 -> rounded xn in sEpi
            // (aliased over dead sB[2]) -> 0-bank-conflict half2 read into mix_acc.
            __syncthreads();
            {
                const int epi_r0 = tid >> 3;
                const int epi_c8 = tid & 7;
                const int epi_sc8 = epi_c8 ^ (epi_r0 & 7);
                const int c_epi0 = epi_c8 << 3;
#pragma unroll 1
                for (int step = 0; step < 2; ++step) {
                    const int r_loc = step * 32 + epi_r0;
                    const int32_t r_g = m0 + r_loc;
                    uint4 v = make_uint4(0u, 0u, 0u, 0u);
                    if (r_g < rows) {
                        const int64_t row_off =
                            (static_cast<int64_t>(r_g) * kHcCount + s) * H64 + h0 + c_epi0;
                        v = load_f16x8_ro<ALIGNED_IO16>(hc_streams_fp16 + row_off);
                        const float rrms = smem.sRrms[r_loc];
                        v.x = scale_xn_h2_u32(v.x, rrms, smem.sNw[c_epi0 + 0], smem.sNw[c_epi0 + 1]);
                        v.y = scale_xn_h2_u32(v.y, rrms, smem.sNw[c_epi0 + 2], smem.sNw[c_epi0 + 3]);
                        v.z = scale_xn_h2_u32(v.z, rrms, smem.sNw[c_epi0 + 4], smem.sNw[c_epi0 + 5]);
                        v.w = scale_xn_h2_u32(v.w, rrms, smem.sNw[c_epi0 + 6], smem.sNw[c_epi0 + 7]);
                    }
                    *reinterpret_cast<uint4*>(&smem.u.sEpi[r_loc][epi_sc8 << 3]) = v;
                }
            }
            __syncthreads();

#pragma unroll
            for (int wm = 0; wm < 2; ++wm) {
                const int r_loc = m_base_w + wm * 8 + q;
#pragma unroll
                for (int wn = 0; wn < 4; ++wn) {
                    const int c_loc = n_base_w + wn * 8 + t * 2;
                    const int sc8 = (c_loc >> 3) ^ q;
                    const int c_off = c_loc & 7;
                    const float2 xn = __half22float2(
                        *reinterpret_cast<const __half2*>(&smem.u.sEpi[r_loc][(sc8 << 3) + c_off]));
                    const float g0 = __half2float(__float2half_rn(gate_acc[wm][wn][0]));
                    const float g1 = __half2float(__float2half_rn(gate_acc[wm][wn][1]));
                    mix_acc[wm][wn][0] = fmaf(ptx_sigmoid_f32(g0), xn.x, mix_acc[wm][wn][0]);
                    mix_acc[wm][wn][1] = fmaf(ptx_sigmoid_f32(g1), xn.y, mix_acc[wm][wn][1]);
                }
            }
            __syncthreads();
        }

        // Final coalesced 16B STG.128 epilogue: block_in = 0.25f * sum_s sigmoid(gate_s) * xn_s.
        {
            const int wp = tid >> 5;
            const int lane = tid & 31;
            const int q = lane >> 2;
            const int t = lane & 3;
            const int m_base_w = (wp >> 1) * 16;
            const int n_base_w = (wp & 1) * 32;
#pragma unroll
            for (int wm = 0; wm < 2; ++wm) {
                const int r_loc = m_base_w + wm * 8 + q;
#pragma unroll
                for (int wn = 0; wn < 4; ++wn) {
                    const int c_loc = n_base_w + wn * 8 + t * 2;
                    const int sc8 = (c_loc >> 3) ^ q;
                    const int c_off = c_loc & 7;
                    *reinterpret_cast<__half2*>(&smem.u.sEpi[r_loc][(sc8 << 3) + c_off]) =
                        __floats2half2_rn(mix_acc[wm][wn][0] * 0.25f, mix_acc[wm][wn][1] * 0.25f);
                }
            }
        }
        __syncthreads();

        {
            const int epi_r0 = tid >> 3;
            const int epi_c8 = tid & 7;
            const int epi_sc8 = epi_c8 ^ (epi_r0 & 7);
            const int64_t H64 = static_cast<int64_t>(hidden_dim);
#pragma unroll 1
            for (int step = 0; step < 2; ++step) {
                const int r_loc = step * 32 + epi_r0;
                const int32_t r_g = m0 + r_loc;
                if (r_g < rows) {
                    const uint4 out_u4 =
                        *reinterpret_cast<const uint4*>(&smem.u.sEpi[r_loc][epi_sc8 << 3]);
                    store_f16x8<ALIGNED_IO16>(
                        out_block_in_fp16 + static_cast<int64_t>(r_g) * H64 + h0 + (epi_c8 << 3),
                        out_u4);
                }
            }
        }
        if (m0 + m_stride < rows) {
            __syncthreads();
        }
    }
}

// Per-device SM75 64 KiB SMEM carveout guard (atomic, skipped during CUDA Graph capture)
// so 256T double-buffered Stage 2a (21,760 B) and Stage 2b (26,112 B) achieve 2 CTAs/SM.
static std::atomic<uint8_t> g_hc_imma_carveout_set[64] = {};

void ensure_hc_imma_carveout_once(cudaStream_t cu_stream) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) return;
    const int slot = dev & 63;
    if (g_hc_imma_carveout_set[slot].load(std::memory_order_acquire) != 0u) return;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(cu_stream, &cap) == cudaSuccess &&
        cap != cudaStreamCaptureStatusNone) {
        return;
    }
    (void)cudaFuncSetAttribute(hc_stage2a_down_imma_silu_kernel<true>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaFuncSetAttribute(hc_stage2a_down_imma_silu_kernel<false>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaFuncSetAttribute(hc_stage2_up_imma_gate_mix_kernel<true, true>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaFuncSetAttribute(hc_stage2_up_imma_gate_mix_kernel<true, false>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaFuncSetAttribute(hc_stage2_up_imma_gate_mix_kernel<false, true>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaFuncSetAttribute(hc_stage2_up_imma_gate_mix_kernel<false, false>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaGetLastError();
    g_hc_imma_carveout_set[slot].store(1u, std::memory_order_release);
}

}  // namespace

// =========================================================================
// Exported C-ABI Entry Points (Contract C-102.1 + v0.2.2-beta11 W1-HC)
// =========================================================================

extern "C" Sm75Status sm75_hc_stage1_norm_int8_inj_sm75(
    void* hc_streams_fp16,
    const void* block_out_fp16,
    const void* norm_w_fp16,
    const void* w_inj_fp16,
    int8_t* out_q_int8,
    float* out_s_fp32,
    float* out_rrms_fp32,
    void* out_inj_fp16,
    int32_t rows,
    int32_t hidden_dim,
    float eps,
    Sm75Stream stream) {
    if (rows < 0 || hidden_dim <= 0 || (hidden_dim & 127) != 0) return SM75_ERR_INVALID_ARG;
    if (!hc_streams_fp16 || !norm_w_fp16 || !out_q_int8 || !out_s_fp32 || !out_rrms_fp32) {
        return SM75_ERR_INVALID_ARG;
    }
    if (w_inj_fp16 && !out_inj_fp16) return SM75_ERR_INVALID_ARG;
    if (rows == 0) return SM75_OK;

    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    __half* hc_ptr = static_cast<__half*>(hc_streams_fp16);
    const __half* blk_ptr = static_cast<const __half*>(block_out_fp16);
    const __half* nw_ptr = static_cast<const __half*>(norm_w_fp16);
    const __half* winj_ptr = static_cast<const __half*>(w_inj_fp16);
    __half* inj_out_ptr = static_cast<__half*>(out_inj_fp16);

    const bool aligned =
        is_aligned_8(hc_streams_fp16) && is_aligned_8(norm_w_fp16) && is_aligned_4(out_q_int8) &&
        (!block_out_fp16 || is_aligned_8(block_out_fp16)) &&
        (!w_inj_fp16 || is_aligned_8(w_inj_fp16));
    const unsigned int gx = static_cast<unsigned int>(rows);

#define LAUNCH_HC_S1(AL, SP)                                                                     \
    hc_stage1_norm_int8_inj_kernel<AL, SP><<<gx, kStage1Threads, 0, cu_stream>>>(                \
        hc_ptr, blk_ptr, nw_ptr, winj_ptr, out_q_int8, out_s_fp32, out_rrms_fp32,                \
        inj_out_ptr, rows, hidden_dim, eps)
    if (hidden_dim <= kStage1Warps * 128) {
        if (aligned) { LAUNCH_HC_S1(true, true); } else { LAUNCH_HC_S1(false, true); }
    } else {
        if (aligned) { LAUNCH_HC_S1(true, false); } else { LAUNCH_HC_S1(false, false); }
    }
#undef LAUNCH_HC_S1
    return (cudaGetLastError() == cudaSuccess) ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_hc_stage2a_down_imma_silu_sm75(
    const int8_t* x_q_int8,
    const float* x_s_fp32,
    const int8_t* w_down_int8,
    const float* w_down_s_fp32,
    int8_t* out_down_q_int8,
    float* out_down_s_fp32,
    int32_t rows,
    int32_t bottleneck_dim,
    int32_t k_dim,
    int32_t hc_count,
    int32_t bs_is_humming_layout,
    Sm75Stream stream) {
    if (rows < 0 || bottleneck_dim <= 0 || k_dim <= 0 || hc_count <= 0 ||
        (bottleneck_dim & 127) != 0 || (k_dim & 127) != 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (!x_q_int8 || !x_s_fp32 || !w_down_int8 || !w_down_s_fp32 ||
        !out_down_q_int8 || !out_down_s_fp32) {
        return SM75_ERR_INVALID_ARG;
    }
    if (!is_aligned_16(w_down_int8)) return SM75_ERR_UNSUPPORTED;
    if (rows == 0) return SM75_OK;

    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    ensure_hc_imma_carveout_once(cu_stream);
    const unsigned int gx = static_cast<unsigned int>(bottleneck_dim / kS2aBN);
    const int32_t m_blocks = (rows + kS2aBM - 1) / kS2aBM;
    const unsigned int gy = static_cast<unsigned int>(m_blocks <= 65535 ? m_blocks : 65535);
    const dim3 grid(gx, gy);
    const float inv_hc = 1.0f / static_cast<float>(hc_count);
    const uint4* wd_u4 = reinterpret_cast<const uint4*>(w_down_int8);

    if (is_aligned_16(x_q_int8) && is_aligned_4(out_down_q_int8)) {
        hc_stage2a_down_imma_silu_kernel<true><<<grid, kStage2Threads, 0, cu_stream>>>(
            x_q_int8, x_s_fp32, wd_u4, w_down_s_fp32, out_down_q_int8, out_down_s_fp32,
            rows, bottleneck_dim, k_dim, inv_hc, bs_is_humming_layout);
    } else {
        hc_stage2a_down_imma_silu_kernel<false><<<grid, kStage2Threads, 0, cu_stream>>>(
            x_q_int8, x_s_fp32, wd_u4, w_down_s_fp32, out_down_q_int8, out_down_s_fp32,
            rows, bottleneck_dim, k_dim, inv_hc, bs_is_humming_layout);
    }
    return (cudaGetLastError() == cudaSuccess) ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_hc_stage2_up_imma_gate_mix_sm75(
    const int8_t* down_q_int8,
    const float* down_s_fp32,
    const int8_t* w_up_int8,
    const float* w_up_s_fp32,
    const void* hc_streams_fp16,
    const float* rrms_fp32,
    const void* norm_w_fp16,
    const void* inj_fp16,
    void* out_block_in_fp16,
    int32_t rows,
    int32_t hidden_dim,
    int32_t bottleneck_dim,
    Sm75Stream stream) {
    (void)inj_fp16;
    if (rows < 0 || hidden_dim <= 0 || bottleneck_dim <= 0 ||
        (hidden_dim & 63) != 0 || (bottleneck_dim & 127) != 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (!down_q_int8 || !down_s_fp32 || !w_up_int8 || !w_up_s_fp32 ||
        !hc_streams_fp16 || !rrms_fp32 || !norm_w_fp16 || !out_block_in_fp16) {
        return SM75_ERR_INVALID_ARG;
    }
    if (!is_aligned_16(w_up_int8) || !is_aligned_4(hc_streams_fp16) ||
        !is_aligned_4(out_block_in_fp16)) {
        return SM75_ERR_UNSUPPORTED;
    }
    if (rows == 0) return SM75_OK;

    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    ensure_hc_imma_carveout_once(cu_stream);
    const unsigned int gx = static_cast<unsigned int>(hidden_dim / kS2bBN);
    const int32_t m_blocks = (rows + kS2bBM - 1) / kS2bBM;
    const unsigned int gy = static_cast<unsigned int>(m_blocks <= 65535 ? m_blocks : 65535);
    const dim3 grid(gx, gy);
    const bool aligned_a = is_aligned_16(down_q_int8);
    const bool aligned_io16 = is_aligned_16(hc_streams_fp16) && is_aligned_16(out_block_in_fp16);

    const uint4* w_up_u4 = reinterpret_cast<const uint4*>(w_up_int8);
    const __half* hc_ptr = static_cast<const __half*>(hc_streams_fp16);
    const __half* nw_ptr = static_cast<const __half*>(norm_w_fp16);
    __half* out_ptr = static_cast<__half*>(out_block_in_fp16);

#define LAUNCH_HC_S2B(AA, AIO)                                                                   \
    hc_stage2_up_imma_gate_mix_kernel<AA, AIO><<<grid, kStage2Threads, 0, cu_stream>>>(          \
        down_q_int8, down_s_fp32, w_up_u4, w_up_s_fp32, hc_ptr, rrms_fp32, nw_ptr, out_ptr,      \
        rows, hidden_dim, bottleneck_dim)
    if (aligned_a && aligned_io16) { LAUNCH_HC_S2B(true, true); }
    else if (aligned_a)            { LAUNCH_HC_S2B(true, false); }
    else if (aligned_io16)         { LAUNCH_HC_S2B(false, true); }
    else                           { LAUNCH_HC_S2B(false, false); }
#undef LAUNCH_HC_S2B
    return (cudaGetLastError() == cudaSuccess) ? SM75_OK : SM75_ERR_CUDA;
}
