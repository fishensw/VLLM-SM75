// SPDX-License-Identifier: Apache-2.0
// Pure C-ABI SM75 (Turing / Tesla T10) Fused FP16 Prefill HyperConnection Kernels:
//   1. sm75_hc_stage1_combine_norm_inj_fp16 :
//        Single-pass register-resident residual combine (hc_streams += 2*sigmoid(prev_inj/4)*block_out)
//        + per-stream (1+w) RMSNorm -> out_rrms_fp32 + optional out_xn_fp16_opt
//        + fused w_inj [4, 4*H] dot products -> out_inj_fp16 (WAR-safe when prev_inj == out_inj).
//   2. sm75_hc_stage2a_down_hmma_fp16 :
//        Zero-d_xn 256T (8 warps, 2 CTAs/SM) double-buffered SM75 HMMA (BM=64, BN=128/64, BK=32)
//        fusing on-the-fly 16B LDG.128 rounded FP16 xn = fp16(h * rrms * (1+w)) with w_down
//        [rank_dim, 4*H], CTA M-swizzle for L2 reuse, split_k=4/1 support, SMEM <= 24,832 B.
//   3. sm75_hc_stage2_up_hmma_gate_mix_fp16 :
//        256T (8 warps, 2 CTAs/SM), BM=64, BN=32, BK=64, double-buffered sB[2][32][64]
//        (SMEM = 16,768 B <= 28 KiB): fuses silu(fp16(d_down)*0.25f) ONCE per k0 slice into
//        XOR-swizzled sA[64][64] across all 4 streams, overlaps LDG.128 w_up loads with HMMA,
//        CTA M-swizzle for w_up L2 reuse, and 16B vectorized LDG.128/STG.128 coalesced epilogue.
//
// SM75 Hard Invariants:
//   - Strictly sm_75 PTX (mma.m16n8k8.f16, ldmatrix.m8n8.x4, ex2.approx.ftz.f32, rcp.approx.ftz.f32)
//   - Strictly 0 B LMEM + 0 B STACK (zero dynamically indexed local arrays, zero libdevice math calls)
//   - Stage 1 SMEM ~352 B; Stage 2a SMEM <= 24,832 B; Stage 2b SMEM = 16,768 B (2 CTAs/SM @ Carveout=100)
//   - 100% CUDA Graph capture/replay safe, pure LF, zero PyTorch / Python headers.

#include "sm75_aot.h"

#include <atomic>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int kHcCount = 4;
constexpr int kStage1Threads = 512;
constexpr int kStage1Warps = kStage1Threads / 32;
constexpr int kHmmaThreads256 = 256;       // 8 warps/CTA -> 16 warps/SM (50% occupancy @ 2 CTAs/SM)
constexpr int kStage2aBK = 32;             // Double-buffered XOR-swizzled BK=32 (0 bank conflicts)
constexpr int kStage2bBM = 64;
constexpr int kStage2bBN = 32;
constexpr int kStage2bBK = 64;             // XOR-swizzled BK=64 (0 bank conflicts)
constexpr int kCtaSwizzleM = 8;            // 8 M-tiles grouped per N-tile for L2 weight reuse
constexpr int kReduceThreads = 256;
constexpr float kLog2E = 1.44269504088896340736f;

constexpr size_t kStage2aSmem32x64 =
    2u * 32u * kStage2aBK * sizeof(__half) +
    2u * 64u * kStage2aBK * sizeof(__half) +
    32u * sizeof(float);
constexpr size_t kStage2aSmem64x64 =
    2u * 64u * kStage2aBK * sizeof(__half) +
    2u * 64u * kStage2aBK * sizeof(__half) +
    64u * sizeof(float);
constexpr size_t kStage2aSmem64x128 =
    2u * 64u * kStage2aBK * sizeof(__half) +
    2u * 128u * kStage2aBK * sizeof(__half) +
    64u * sizeof(float);
constexpr size_t kStage2bSmemBytes =
    kStage2bBM * kStage2bBK * sizeof(__half) +
    2u * kStage2bBN * kStage2bBK * sizeof(__half) +
    kStage2bBM * sizeof(float) +
    kStage2bBN * sizeof(float);

static_assert(kStage2aSmem32x64 == 12416 && kStage2aSmem32x64 <= 28 * 1024,
              "HC Stage 2a 32x64 DB SMEM must be 12,416 B <= 28 KiB");
static_assert(kStage2aSmem64x64 == 16640 && kStage2aSmem64x64 <= 28 * 1024,
              "HC Stage 2a 64x64 DB SMEM must be 16,640 B <= 28 KiB");
static_assert(kStage2aSmem64x128 == 24832 && kStage2aSmem64x128 <= 28 * 1024,
              "HC Stage 2a 64x128 DB SMEM must be 24,832 B <= 28 KiB (2 CTAs/SM)");
static_assert(kStage2bSmemBytes == 16768 && kStage2bSmemBytes <= 28 * 1024,
              "HC Stage 2b 64x32x64 DB SMEM must be 16,768 B <= 28 KiB (2 CTAs/SM)");
static_assert(kStage2bBM * kStage2bBN <= kStage2bBN * kStage2bBK,
              "HC Stage 2b epilogue tile sEpi[64][32] must fit inside sB[0][32][64]");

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

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void ldsm_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_u32(p)));
}

__device__ __forceinline__ void mma_m16n8k8_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t b0) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(b0));
}

// Pure SM75 PTX sigmoid (0 B LMEM, 0 B STACK, overflow-safe, max error < 1e-6).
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

__device__ __forceinline__ uint32_t silu_div4_h2_u32(uint32_t u) {
    const float2 f = __half22float2(u32_to_half2(u));
    const float v0 = f.x * 0.25f;
    const float v1 = f.y * 0.25f;
    return half2_to_u32(
        __floats2half2_rn(v0 * ptx_sigmoid_f32(v0), v1 * ptx_sigmoid_f32(v1)));
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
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
        v0 = __half2float(ldg_half(p + 0));
        v1 = __half2float(ldg_half(p + 1));
        v2 = __half2float(ldg_half(p + 2));
        v3 = __half2float(ldg_half(p + 3));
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
        const __half_raw r0 = p[0], r1 = p[1], r2 = p[2], r3 = p[3];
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
        const __half2_raw r0 = h0, r1 = h1;
        __half_raw t;
        t.x = r0.x; p[0] = __half(t);
        t.x = r0.y; p[1] = __half(t);
        t.x = r1.x; p[2] = __half(t);
        t.x = r1.y; p[3] = __half(t);
    }
}

template <bool ALIGNED16>
__device__ __forceinline__ uint4 load_f16x8_ro(const __half* ptr) {
    if constexpr (ALIGNED16) {
        return __ldg(reinterpret_cast<const uint4*>(ptr));
    } else {
        uint4 v;
        const __half_raw r0 = ldg_half(ptr + 0), r1 = ldg_half(ptr + 1);
        const __half_raw r2 = ldg_half(ptr + 2), r3 = ldg_half(ptr + 3);
        const __half_raw r4 = ldg_half(ptr + 4), r5 = ldg_half(ptr + 5);
        const __half_raw r6 = ldg_half(ptr + 6), r7 = ldg_half(ptr + 7);
        v.x = static_cast<uint32_t>(r0.x) | (static_cast<uint32_t>(r1.x) << 16);
        v.y = static_cast<uint32_t>(r2.x) | (static_cast<uint32_t>(r3.x) << 16);
        v.z = static_cast<uint32_t>(r4.x) | (static_cast<uint32_t>(r5.x) << 16);
        v.w = static_cast<uint32_t>(r6.x) | (static_cast<uint32_t>(r7.x) << 16);
        return v;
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

__device__ __forceinline__ uint4 make_xn_f16x8_u4(uint4 raw_h, uint4 raw_nw, float rrms) {
    const float2 p0 = __half22float2(u32_to_half2(raw_nw.x));
    const float2 p1 = __half22float2(u32_to_half2(raw_nw.y));
    const float2 p2 = __half22float2(u32_to_half2(raw_nw.z));
    const float2 p3 = __half22float2(u32_to_half2(raw_nw.w));
    const float2 h0 = __half22float2(u32_to_half2(raw_h.x));
    const float2 h1 = __half22float2(u32_to_half2(raw_h.y));
    const float2 h2 = __half22float2(u32_to_half2(raw_h.z));
    const float2 h3 = __half22float2(u32_to_half2(raw_h.w));
    uint4 val;
    val.x = half2_to_u32(__floats2half2_rn(h0.x * rrms * (1.0f + p0.x), h0.y * rrms * (1.0f + p0.y)));
    val.y = half2_to_u32(__floats2half2_rn(h1.x * rrms * (1.0f + p1.x), h1.y * rrms * (1.0f + p1.y)));
    val.z = half2_to_u32(__floats2half2_rn(h2.x * rrms * (1.0f + p2.x), h2.y * rrms * (1.0f + p2.y)));
    val.w = half2_to_u32(__floats2half2_rn(h3.x * rrms * (1.0f + p3.x), h3.y * rrms * (1.0f + p3.y)));
    return val;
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

template <bool ALIGNED4>
__device__ __forceinline__ void store_f16x2(__half* ptr, __half2 val) {
    if constexpr (ALIGNED4) {
        *reinterpret_cast<__half2*>(ptr) = val;
    } else {
        const __half2_raw raw = val;
        __half_raw t;
        t.x = raw.x; ptr[0] = __half(t);
        t.x = raw.y; ptr[1] = __half(t);
    }
}

template <bool ALIGNED8>
__device__ __forceinline__ void store_f32x2(float* ptr, float v0, float v1) {
    if constexpr (ALIGNED8) {
        *reinterpret_cast<float2*>(ptr) = make_float2(v0, v1);
    } else {
        ptr[0] = v0;
        ptr[1] = v1;
    }
}

// =========================================================================
// 1. Stage 1: Fused Residual Combine + (1+w) RMSNorm + Factored rrms[M, 4]
//             + Optional out_xn_fp16_opt + w_inj [4, 4*H] Dot Products
//    1 CTA = 1 token (512 threads = 16 warps):
//      - SINGLE_PASS (hidden_size <= 2048): loads block_out ONCE into live regs,
//        keeps updated hc_streams in live regs across RMSNorm & w_inj.
//      - General 2-pass path for hidden_size > 2048 (any multiple of 4).
//    SMEM: 340 B (~352 B padded), 0 B LMEM, 0 B STACK.
//    WAR-safe when prev_inj_fp16 == out_inj_fp16 (reads s_prev_inj[0..3] before sync).
// =========================================================================
template <bool ALIGNED, bool SINGLE_PASS>
__global__ __launch_bounds__(kStage1Threads, 2)
void hc_stage1_combine_norm_inj_fp16_kernel(
    __half* hc_streams_fp16,
    const __half* __restrict__ block_out_fp16,
    const __half* prev_inj_fp16,
    const __half* __restrict__ norm_w_fp16,
    const __half* __restrict__ w_inj_fp16,
    float* __restrict__ out_rrms_fp32,
    __half* out_inj_fp16,
    __half* __restrict__ out_xn_fp16_opt,
    int32_t num_tokens,
    int32_t hidden_size,
    float eps) {
    __shared__ float s_warps[kStage1Warps];
    __shared__ float s_prev_inj[kHcCount];
    __shared__ float s_inj_red[kHcCount][kStage1Warps];
    __shared__ float s_rrms;

    const int32_t t = static_cast<int32_t>(blockIdx.x);
    if (t >= num_tokens) {
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int32_t n4 = hidden_size >> 2;
    const bool active = (tid < n4);
    const bool do_combine = (block_out_fp16 != nullptr);
    const bool do_inj = (w_inj_fp16 != nullptr && out_inj_fp16 != nullptr);
    const bool write_xn = (out_xn_fp16_opt != nullptr);

    // Read previous-block injection logits BEFORE any thread can touch out_inj_fp16.
    if (tid < kHcCount) {
        if (do_combine) {
            if (prev_inj_fp16 != nullptr) {
                const float logit = __half2float(
                    prev_inj_fp16[static_cast<int64_t>(t) * kHcCount + tid]);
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
        if (do_combine && active) {
            const int64_t bo_idx4 = static_cast<int64_t>(t) * n4 + tid;
            load_f16x4_ro<ALIGNED>(block_out_fp16, bo_idx4, bo0, bo1, bo2, bo3);
        }
    }

    float inj0 = 0.0f, inj1 = 0.0f, inj2 = 0.0f, inj3 = 0.0f;
    const int64_t winj_row_idx4 = static_cast<int64_t>(kHcCount) * n4;

#pragma unroll
    for (int32_t s = 0; s < kHcCount; ++s) {
        const float pinj = s_prev_inj[s];
        const int64_t ts_base4 = (static_cast<int64_t>(t) * kHcCount + s) * n4;
        const int64_t s_base4 = static_cast<int64_t>(s) * n4;

        float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
        float sq = 0.0f;
        if constexpr (SINGLE_PASS) {
            if (active) {
                const int64_t ts_idx4 = ts_base4 + tid;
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
            for (int32_t i4 = tid; i4 < n4; i4 += kStage1Threads) {
                const int64_t ts_idx4 = ts_base4 + i4;
                __half2 hr0, hr1;
                load_f16x4_h2<ALIGNED>(hc_streams_fp16, ts_idx4, hr0, hr1);
                if (do_combine) {
                    float u0, u1, u2, u3;
                    const int64_t bo_idx4 = static_cast<int64_t>(t) * n4 + i4;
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
            const float rrms = rsqrtf(total_sq / static_cast<float>(hidden_size) + eps);
            s_rrms = rrms;
            if (out_rrms_fp32 != nullptr) {
                out_rrms_fp32[static_cast<int64_t>(t) * kHcCount + s] = rrms;
            }
        }
        __syncthreads();

        if (write_xn || do_inj) {
            const float rrms = s_rrms;
            if constexpr (SINGLE_PASS) {
                if (active) {
                    const int64_t ts_idx4 = ts_base4 + tid;
                    const int64_t s_idx4 = s_base4 + tid;
                    float w0, w1, w2, w3;
                    load_f16x4_ro<ALIGNED>(norm_w_fp16, s_idx4, w0, w1, w2, w3);
                    const __half2 xn0 = __floats2half2_rn(
                        r0 * rrms * (1.0f + w0), r1 * rrms * (1.0f + w1));
                    const __half2 xn1 = __floats2half2_rn(
                        r2 * rrms * (1.0f + w2), r3 * rrms * (1.0f + w3));
                    if (write_xn) {
                        store_f16x4_h2<ALIGNED>(out_xn_fp16_opt, ts_idx4, xn0, xn1);
                    }
                    if (do_inj) {
                        const float2 qf0 = __half22float2(xn0);
                        const float2 qf1 = __half22float2(xn1);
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
            } else {
                for (int32_t i4 = tid; i4 < n4; i4 += kStage1Threads) {
                    const int64_t ts_idx4 = ts_base4 + i4;
                    const int64_t s_idx4 = s_base4 + i4;
                    __half2 hr0, hr1;
                    load_f16x4_h2<ALIGNED>(hc_streams_fp16, ts_idx4, hr0, hr1);
                    const float2 hf0 = __half22float2(hr0);
                    const float2 hf1 = __half22float2(hr1);
                    float w0, w1, w2, w3;
                    load_f16x4_ro<ALIGNED>(norm_w_fp16, s_idx4, w0, w1, w2, w3);
                    const __half2 xn0 = __floats2half2_rn(
                        hf0.x * rrms * (1.0f + w0), hf0.y * rrms * (1.0f + w1));
                    const __half2 xn1 = __floats2half2_rn(
                        hf1.x * rrms * (1.0f + w2), hf1.y * rrms * (1.0f + w3));
                    if (write_xn) {
                        store_f16x4_h2<ALIGNED>(out_xn_fp16_opt, ts_idx4, xn0, xn1);
                    }
                    if (do_inj) {
                        const float2 qf0 = __half22float2(xn0);
                        const float2 qf1 = __half22float2(xn1);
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
// 2. Stage 2a: Zero-d_xn 256T Double-Buffered SM75 HMMA Fused w_down [rank_dim, 4*H]
//    Reconstructs exact FP16-rounded xn = fp16(h * rrms * (1+w)) on the fly via 16B LDG.128.
//    - (BM=64, BN=128, BK=32): 8 warps (2M x 4N, 32M x 32N/warp), SMEM = 24,832 B (2 CTAs/SM)
//    - (BM=64, BN=64,  BK=32): 8 warps (4M x 2N, 16M x 32N/warp), SMEM = 16,640 B (2 CTAs/SM)
//    - (BM=32, BN=64,  BK=32): 8 warps (2M x 4N, 16M x 16N/warp), SMEM = 12,416 B (2 CTAs/SM)
//    Double-buffered sA[2] + sB[2] with XOR swizzle (c8 ^ ((r>>1)&3)) overlaps LDG.128 with HMMA.
//    Strictly 0 B LMEM, 0 B STACK, 100% FP32 accumulation.
// =========================================================================
template <int BM, int BN, int kWmTiles, int kWnPairs, int kWnTiles>
__device__ __forceinline__ void stage2a_run_hmma_ks(
    const __half (*sA)[BM][kStage2aBK],
    const __half (*sB)[BN][kStage2aBK],
    int stg, int ks, int m_base_w, int n_base_w, int i, int j,
    float (&acc)[kWmTiles][kWnTiles][4]) {
    uint32_t a0_0, a1_0, a2_0, a3_0;
    {
        const int ra = m_base_w + i + (j & 1) * 8;
        const int ca = (ks * 2 + (j >> 1)) ^ ((ra >> 1) & 3);
        ldsm_x4(a0_0, a1_0, a2_0, a3_0, &sA[stg][ra][ca << 3]);
    }
    uint32_t a0_1 = 0u, a1_1 = 0u, a2_1 = 0u, a3_1 = 0u;
    if constexpr (kWmTiles == 2) {
        const int ra = m_base_w + 16 + i + (j & 1) * 8;
        const int ca = (ks * 2 + (j >> 1)) ^ ((ra >> 1) & 3);
        ldsm_x4(a0_1, a1_1, a2_1, a3_1, &sA[stg][ra][ca << 3]);
    }
#pragma unroll
    for (int np = 0; np < kWnPairs; ++np) {
        uint32_t b0, b1, b2, b3;
        const int rb = n_base_w + np * 16 + (j >> 1) * 8 + i;
        const int cb = (ks * 2 + (j & 1)) ^ ((rb >> 1) & 3);
        ldsm_x4(b0, b1, b2, b3, &sB[stg][rb][cb << 3]);
        mma_m16n8k8_f16(acc[0][np * 2 + 0][0], acc[0][np * 2 + 0][1],
                        acc[0][np * 2 + 0][2], acc[0][np * 2 + 0][3], a0_0, a1_0, b0);
        mma_m16n8k8_f16(acc[0][np * 2 + 1][0], acc[0][np * 2 + 1][1],
                        acc[0][np * 2 + 1][2], acc[0][np * 2 + 1][3], a0_0, a1_0, b2);
        mma_m16n8k8_f16(acc[0][np * 2 + 0][0], acc[0][np * 2 + 0][1],
                        acc[0][np * 2 + 0][2], acc[0][np * 2 + 0][3], a2_0, a3_0, b1);
        mma_m16n8k8_f16(acc[0][np * 2 + 1][0], acc[0][np * 2 + 1][1],
                        acc[0][np * 2 + 1][2], acc[0][np * 2 + 1][3], a2_0, a3_0, b3);
        if constexpr (kWmTiles == 2) {
            constexpr int kWm1 = kWmTiles - 1;
            mma_m16n8k8_f16(acc[kWm1][np * 2 + 0][0], acc[kWm1][np * 2 + 0][1],
                            acc[kWm1][np * 2 + 0][2], acc[kWm1][np * 2 + 0][3], a0_1, a1_1, b0);
            mma_m16n8k8_f16(acc[kWm1][np * 2 + 1][0], acc[kWm1][np * 2 + 1][1],
                            acc[kWm1][np * 2 + 1][2], acc[kWm1][np * 2 + 1][3], a0_1, a1_1, b2);
            mma_m16n8k8_f16(acc[kWm1][np * 2 + 0][0], acc[kWm1][np * 2 + 0][1],
                            acc[kWm1][np * 2 + 0][2], acc[kWm1][np * 2 + 0][3], a2_1, a3_1, b1);
            mma_m16n8k8_f16(acc[kWm1][np * 2 + 1][0], acc[kWm1][np * 2 + 1][1],
                            acc[kWm1][np * 2 + 1][2], acc[kWm1][np * 2 + 1][3], a2_1, a3_1, b3);
        }
    }
}

template <int BM, int BN, bool SPLIT_K4, bool ALIGNED>
__global__ __launch_bounds__(kHmmaThreads256, 2)
void hc_stage2a_down_hmma_fp16_kernel(
    const __half* __restrict__ hc_streams_fp16,
    const float* __restrict__ rrms_fp32,
    const __half* __restrict__ norm_w_fp16,
    const __half* __restrict__ w_down_fp16,
    __half* __restrict__ out_down_fp16,
    float* __restrict__ workspace_fp32_opt,
    int32_t num_tokens,
    int32_t hidden_size,
    int32_t rank_dim) {
    static_assert((BM == 64 && BN == 128) || (BM == 64 && BN == 64) || (BM == 32 && BN == 64),
                  "Stage 2a supports (64,128), (64,64), or (32,64)");
    constexpr int kWarpN = (BM == 64 && BN == 64) ? 2 : 4;
    constexpr int kWarpM = 8 / kWarpN;
    constexpr int kWmTiles = (BM / kWarpM) / 16;  // 2 for (64,128), 1 otherwise
    constexpr int kWnPairs = (BN / kWarpN) / 16;  // 2 for BN=128 or (64,64), 1 for (32,64)
    constexpr int kWnTiles = kWnPairs * 2;

    __shared__ __align__(16) __half sA[2][BM][kStage2aBK];
    __shared__ __align__(16) __half sB[2][BN][kStage2aBK];
    __shared__ float sRrms[BM];

    const int tid = static_cast<int>(threadIdx.x);
    const int wp = tid >> 5;
    const int lane = tid & 31;
    const int gq = lane >> 2;
    const int tq = lane & 3;
    const int j = lane >> 3;
    const int i = lane & 7;
    const int ld_r = tid >> 2;    // 0..63
    const int ld_c8 = tid & 3;    // 0..3
    const int ld_sc8 = ld_c8 ^ ((ld_r >> 1) & 3);
    const int m_base_w = (wp / kWarpN) * (BM / kWarpM);
    const int n_base_w = (wp % kWarpN) * (BN / kWarpN);

    int32_t n_tile = 0, m_tile = 0;
    swizzle_cta_mn(n_tile, m_tile);
    const int32_t n0 = n_tile * BN;
    if (n0 >= rank_dim) {
        return;
    }

    const int32_t s_begin = SPLIT_K4 ? static_cast<int32_t>(blockIdx.z) : 0;
    const int32_t s_end = SPLIT_K4 ? (s_begin + 1) : kHcCount;
    const int64_t H64 = static_cast<int64_t>(hidden_size);
    const int64_t Ktot64 = H64 * kHcCount;
    const int64_t R64 = static_cast<int64_t>(rank_dim);
    const int64_t M64 = static_cast<int64_t>(num_tokens);
    const int32_t m_stride = static_cast<int32_t>(gridDim.y) * BM;
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    const bool b0_row_ok = (n0 + ld_r < rank_dim);
    const bool b1_row_ok = (BN == 128) && (n0 + ld_r + 64 < rank_dim);

    for (int32_t m0 = m_tile * BM; m0 < num_tokens; m0 += m_stride) {
        float acc[kWmTiles][kWnTiles][4];
#pragma unroll
        for (int wm = 0; wm < kWmTiles; ++wm) {
#pragma unroll
            for (int nt = 0; nt < kWnTiles; ++nt) {
                acc[wm][nt][0] = 0.0f; acc[wm][nt][1] = 0.0f;
                acc[wm][nt][2] = 0.0f; acc[wm][nt][3] = 0.0f;
            }
        }

        const bool my_a_row_ok = (ld_r < BM) && (m0 + ld_r < num_tokens);
        for (int32_t s = s_begin; s < s_end; ++s) {
            if (tid < BM) {
                const int32_t r_g = m0 + tid;
                sRrms[tid] = (r_g < num_tokens)
                                 ? __ldg(rrms_fp32 + static_cast<int64_t>(r_g) * kHcCount + s)
                                 : 0.0f;
            }
            __syncthreads();

            const float my_rrms = (ld_r < BM) ? sRrms[ld_r] : 0.0f;
            const __half* a_base =
                my_a_row_ok ? (hc_streams_fp16 +
                               (static_cast<int64_t>(m0 + ld_r) * kHcCount + s) * H64 + ld_c8 * 8)
                            : nullptr;
            const __half* nw_base = norm_w_fp16 + static_cast<int64_t>(s) * H64 + ld_c8 * 8;
            const __half* b0_base =
                b0_row_ok ? (w_down_fp16 + static_cast<int64_t>(n0 + ld_r) * Ktot64 +
                             static_cast<int64_t>(s) * H64 + ld_c8 * 8)
                          : nullptr;
            const __half* b1_base =
                b1_row_ok ? (w_down_fp16 + static_cast<int64_t>(n0 + ld_r + 64) * Ktot64 +
                             static_cast<int64_t>(s) * H64 + ld_c8 * 8)
                          : nullptr;

            // Prologue: stage k0 = 0 into buffer 0.
            {
                const bool kv = (ld_c8 * 8 < hidden_size);
                if (ld_r < BM) {
                    uint4 aval = zero4;
                    if (kv && a_base != nullptr) {
                        aval = make_xn_f16x8_u4(
                            load_f16x8_ro<ALIGNED>(a_base),
                            load_f16x8_ro<ALIGNED>(nw_base), my_rrms);
                    }
                    *reinterpret_cast<uint4*>(&sA[0][ld_r][ld_sc8 << 3]) = aval;
                }
                *reinterpret_cast<uint4*>(&sB[0][ld_r][ld_sc8 << 3]) =
                    (kv && b0_base != nullptr) ? load_f16x8_ro<ALIGNED>(b0_base) : zero4;
                if constexpr (BN == 128) {
                    *reinterpret_cast<uint4*>(&sB[0][ld_r + 64][ld_sc8 << 3]) =
                        (kv && b1_base != nullptr) ? load_f16x8_ro<ALIGNED>(b1_base) : zero4;
                }
            }
            __syncthreads();

            int stage = 0;
            for (int32_t k0 = 0; k0 < hidden_size; k0 += kStage2aBK) {
                const int32_t kn = k0 + kStage2aBK;
                const bool has_next = (kn < hidden_size);
                const bool kn_valid = has_next && (kn + ld_c8 * 8 < hidden_size);
                const int nxt = stage ^ 1;

                uint4 pH = zero4, pNw = zero4, pB = zero4;
                if (kn_valid) {
                    if (a_base != nullptr) {
                        pH = load_f16x8_ro<ALIGNED>(a_base + kn);
                        pNw = load_f16x8_ro<ALIGNED>(nw_base + kn);
                    }
                    if (b0_base != nullptr) {
                        pB = load_f16x8_ro<ALIGNED>(b0_base + kn);
                    }
                }

                stage2a_run_hmma_ks<BM, BN, kWmTiles, kWnPairs, kWnTiles>(
                    sA, sB, stage, 0, m_base_w, n_base_w, i, j, acc);

                if (has_next) {
                    if (ld_r < BM) {
                        *reinterpret_cast<uint4*>(&sA[nxt][ld_r][ld_sc8 << 3]) =
                            (kn_valid && a_base != nullptr)
                                ? make_xn_f16x8_u4(pH, pNw, my_rrms)
                                : zero4;
                    }
                    *reinterpret_cast<uint4*>(&sB[nxt][ld_r][ld_sc8 << 3]) = pB;
                    if constexpr (BN == 128) {
                        pB = (kn_valid && b1_base != nullptr)
                                 ? load_f16x8_ro<ALIGNED>(b1_base + kn)
                                 : zero4;
                    }
                }

                stage2a_run_hmma_ks<BM, BN, kWmTiles, kWnPairs, kWnTiles>(
                    sA, sB, stage, 1, m_base_w, n_base_w, i, j, acc);

                if (has_next) {
                    if constexpr (BN == 128) {
                        *reinterpret_cast<uint4*>(&sB[nxt][ld_r + 64][ld_sc8 << 3]) = pB;
                    }
                    __syncthreads();
                    stage = nxt;
                }
            }
            if (s + 1 < s_end) {
                __syncthreads();
            }
        }

        // Epilogue: FP32 partial write (split_k=4) or direct FP16 write (split_k=1).
#pragma unroll
        for (int wm = 0; wm < kWmTiles; ++wm) {
            const int32_t r0 = m0 + m_base_w + wm * 16 + gq;
            const int32_t r1 = r0 + 8;
            const bool v0 = (r0 < num_tokens);
            const bool v1 = (r1 < num_tokens);
#pragma unroll
            for (int nt = 0; nt < kWnTiles; ++nt) {
                const int32_t c0 = n0 + n_base_w + nt * 8 + tq * 2;
                if (c0 < rank_dim) {
                    if constexpr (SPLIT_K4) {
                        const int64_t split_base = static_cast<int64_t>(s_begin) * M64 * R64;
                        if (v0) {
                            store_f32x2<ALIGNED>(
                                workspace_fp32_opt + split_base + static_cast<int64_t>(r0) * R64 + c0,
                                acc[wm][nt][0], acc[wm][nt][1]);
                        }
                        if (v1) {
                            store_f32x2<ALIGNED>(
                                workspace_fp32_opt + split_base + static_cast<int64_t>(r1) * R64 + c0,
                                acc[wm][nt][2], acc[wm][nt][3]);
                        }
                    } else {
                        if (v0) {
                            store_f16x2<ALIGNED>(
                                out_down_fp16 + static_cast<int64_t>(r0) * R64 + c0,
                                __floats2half2_rn(acc[wm][nt][0], acc[wm][nt][1]));
                        }
                        if (v1) {
                            store_f16x2<ALIGNED>(
                                out_down_fp16 + static_cast<int64_t>(r1) * R64 + c0,
                                __floats2half2_rn(acc[wm][nt][2], acc[wm][nt][3]));
                        }
                    }
                }
            }
        }
        if (m0 + m_stride < num_tokens) {
            __syncthreads();
        }
    }
}

template <bool ALIGNED>
__global__ __launch_bounds__(kReduceThreads, 4)
void hc_stage2a_reduce_splitk4_kernel(
    const float* __restrict__ workspace_fp32,
    __half* __restrict__ out_down_fp16,
    int64_t total_pairs) {
    const int64_t stride = static_cast<int64_t>(gridDim.x) * kReduceThreads;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * kReduceThreads + threadIdx.x;
         idx < total_pairs;
         idx += stride) {
        if constexpr (ALIGNED) {
            const float2* ws2 = reinterpret_cast<const float2*>(workspace_fp32);
            const float2 p0 = __ldg(ws2 + 0 * total_pairs + idx);
            const float2 p1 = __ldg(ws2 + 1 * total_pairs + idx);
            const float2 p2 = __ldg(ws2 + 2 * total_pairs + idx);
            const float2 p3 = __ldg(ws2 + 3 * total_pairs + idx);
            reinterpret_cast<__half2*>(out_down_fp16)[idx] = __floats2half2_rn(
                (p0.x + p1.x) + (p2.x + p3.x),
                (p0.y + p1.y) + (p2.y + p3.y));
        } else {
            const int64_t total_elems = total_pairs * 2;
            const int64_t e0 = idx * 2;
            const int64_t e1 = e0 + 1;
            const float s0 = (__ldg(workspace_fp32 + 0 * total_elems + e0) +
                              __ldg(workspace_fp32 + 1 * total_elems + e0)) +
                             (__ldg(workspace_fp32 + 2 * total_elems + e0) +
                              __ldg(workspace_fp32 + 3 * total_elems + e0));
            const float s1 = (__ldg(workspace_fp32 + 0 * total_elems + e1) +
                              __ldg(workspace_fp32 + 1 * total_elems + e1)) +
                             (__ldg(workspace_fp32 + 2 * total_elems + e1) +
                              __ldg(workspace_fp32 + 3 * total_elems + e1));
            out_down_fp16[e0] = __float2half_rn(s0);
            out_down_fp16[e1] = __float2half_rn(s1);
        }
    }
}

// =========================================================================
// 3. Stage 2b: 256T Double-Buffered SM75 HMMA Fused silu(d_down/4) + w_up(FP16)
//              + 16B LDG.128 Coalesced hc_gate_mix -> out_block_in_fp16
//    BM=64, BN=32, BK=64, 8 warps (4M x 2N = 16M x 16N / warp), __launch_bounds__(256, 2).
//    32 FP32 accum regs/thd (4 streams x 2 N-tiles x 4 regs) -> 0 B LMEM, 0 B STACK.
//    SMEM = sA[64][64] (8,192 B) + sB[2][32][64] (8,192 B; sB[0] reused as sEpi[64][32])
//         + sRrms[64] (256 B) + sNw[32] (128 B) = 16,768 B <= 28 KiB (2 CTAs/SM @ Carveout=100),
//         100% FP32 accumulation.
// =========================================================================
template <bool ALIGNED>
__device__ __forceinline__ void stage2b_load_sa64(
    const __half* __restrict__ down_fp16,
    __half (*sA)[kStage2bBK],
    int32_t m0, int32_t num_tokens, int32_t rank_dim, int32_t k0,
    int ld_r0, int ld_c8, int ld_sc8) {
    const bool k_valid = (k0 + ld_c8 * 8 < rank_dim);
    const int64_t R64 = static_cast<int64_t>(rank_dim);
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
    for (int step = 0; step < 2; ++step) {
        const int r = step * 32 + ld_r0;
        uint4 val = zero4;
        if (m0 + r < num_tokens && k_valid) {
            const uint4 raw = load_f16x8_ro<ALIGNED>(
                down_fp16 + static_cast<int64_t>(m0 + r) * R64 + k0 + ld_c8 * 8);
            val.x = silu_div4_h2_u32(raw.x);
            val.y = silu_div4_h2_u32(raw.y);
            val.z = silu_div4_h2_u32(raw.z);
            val.w = silu_div4_h2_u32(raw.w);
        }
        *reinterpret_cast<uint4*>(&sA[r][ld_sc8 << 3]) = val;
    }
}

template <bool ALIGNED>
__device__ __forceinline__ void stage2b_load_sb32(
    const __half* __restrict__ w_up_fp16,
    __half (*sB_dst)[kStage2bBK],
    int32_t h0, int32_t hidden_size, int32_t rank_dim, int32_t s, int32_t k0,
    int ld_r0, int ld_c8, int ld_sc8) {
    const int64_t H64 = static_cast<int64_t>(hidden_size);
    const int64_t R64 = static_cast<int64_t>(rank_dim);
    uint4 val = make_uint4(0u, 0u, 0u, 0u);
    if (h0 + ld_r0 < hidden_size && k0 + ld_c8 * 8 < rank_dim) {
        const int64_t n_row = static_cast<int64_t>(s) * H64 + h0 + ld_r0;
        val = load_f16x8_ro<ALIGNED>(w_up_fp16 + n_row * R64 + k0 + ld_c8 * 8);
    }
    *reinterpret_cast<uint4*>(&sB_dst[ld_r0][ld_sc8 << 3]) = val;
}

template <int CUR_SB, bool ALIGNED>
__device__ __forceinline__ void stage2b_stream_mma_db(
    float (&acc)[2][4],
    const __half (*sA)[kStage2bBK],
    __half (*sB)[kStage2bBN][kStage2bBK],
    const __half* __restrict__ wup_col_base,
    int64_t wup_stream_stride,
    bool do_pref, int32_t pref_s, int32_t pref_k0,
    bool h_valid, int32_t rank_dim,
    int ld_r0, int ld_c8, int ld_sc8,
    int m_base_w, int n_base_w, int i, int j) {
    constexpr int NXT_SB = CUR_SB ^ 1;
    uint4 pb = make_uint4(0u, 0u, 0u, 0u);
    if (do_pref && h_valid && pref_k0 + ld_c8 * 8 < rank_dim) {
        pb = load_f16x8_ro<ALIGNED>(
            wup_col_base + static_cast<int64_t>(pref_s) * wup_stream_stride + pref_k0);
    }

    const int ra = m_base_w + i + (j & 1) * 8;
    const int rb = n_base_w + (j >> 1) * 8 + i;
    const int ra_sw = ra & 7;
    const int rb_sw = rb & 7;
    const int ca_base = j >> 1;
    const int cb_base = j & 1;

#pragma unroll 1
    for (int ks = 0; ks < 4; ++ks) {
        uint32_t a0, a1, a2, a3;
        const int ca = (ks * 2 + ca_base) ^ ra_sw;
        ldsm_x4(a0, a1, a2, a3, &sA[ra][ca << 3]);

        uint32_t b0, b1, b2, b3;
        const int cb = (ks * 2 + cb_base) ^ rb_sw;
        ldsm_x4(b0, b1, b2, b3, &sB[CUR_SB][rb][cb << 3]);

        mma_m16n8k8_f16(acc[0][0], acc[0][1], acc[0][2], acc[0][3], a0, a1, b0);
        mma_m16n8k8_f16(acc[1][0], acc[1][1], acc[1][2], acc[1][3], a0, a1, b2);
        mma_m16n8k8_f16(acc[0][0], acc[0][1], acc[0][2], acc[0][3], a2, a3, b1);
        mma_m16n8k8_f16(acc[1][0], acc[1][1], acc[1][2], acc[1][3], a2, a3, b3);
    }
    if (do_pref) {
        *reinterpret_cast<uint4*>(&sB[NXT_SB][ld_r0][ld_sc8 << 3]) = pb;
    }
    __syncthreads();
}

template <bool FIRST_STREAM, bool USE_XN_OPT, bool ALIGNED>
__device__ __forceinline__ void stage2b_epilogue_stream(
    float (&mix_acc)[2][4],
    const float (&gate_s)[2][4],
    __half (*sEpi)[kStage2bBN],
    float* sRrms, float* sNw,
    const __half* __restrict__ hc_streams_fp16,
    const float* __restrict__ rrms_fp32,
    const __half* __restrict__ norm_w_fp16,
    const __half* __restrict__ xn_fp16_opt,
    int32_t s, int32_t m0, int32_t h0, int32_t num_tokens, int32_t hidden_size,
    int tid, int epi_r, int epi_c8, int epi_sc8,
    int m_base_w, int n_base_w, int gq, int tq) {
    const int64_t H64 = static_cast<int64_t>(hidden_size);
    if constexpr (!USE_XN_OPT) {
        if (tid < kStage2bBM) {
            const int32_t rg = m0 + tid;
            sRrms[tid] = (rg < num_tokens)
                             ? __ldg(rrms_fp32 + static_cast<int64_t>(rg) * kHcCount + s)
                             : 0.0f;
        }
        if (tid < kStage2bBN) {
            const int32_t h = h0 + tid;
            sNw[tid] = (h < hidden_size)
                           ? (1.0f + __half2float(ldg_half(norm_w_fp16 + s * H64 + h)))
                           : 0.0f;
        }
        __syncthreads();
    }

    // Coalesced 16B LDG.128 (uint4) staging of [64, 32] xn / hc_streams into XOR-swizzled sEpi.
    uint4 val = make_uint4(0u, 0u, 0u, 0u);
    if (m0 + epi_r < num_tokens && h0 + epi_c8 * 8 < hidden_size) {
        const int64_t row_off =
            (static_cast<int64_t>(m0 + epi_r) * kHcCount + s) * H64 + h0 + epi_c8 * 8;
        if constexpr (USE_XN_OPT) {
            val = load_f16x8_ro<ALIGNED>(xn_fp16_opt + row_off);
        } else {
            const uint4 raw_h = load_f16x8_ro<ALIGNED>(hc_streams_fp16 + row_off);
            const float rrms = sRrms[epi_r];
            const int c0 = epi_c8 * 8;
            {
                const float2 hf = __half22float2(u32_to_half2(raw_h.x));
                val.x = half2_to_u32(__floats2half2_rn(hf.x * rrms * sNw[c0 + 0], hf.y * rrms * sNw[c0 + 1]));
            }
            {
                const float2 hf = __half22float2(u32_to_half2(raw_h.y));
                val.y = half2_to_u32(__floats2half2_rn(hf.x * rrms * sNw[c0 + 2], hf.y * rrms * sNw[c0 + 3]));
            }
            {
                const float2 hf = __half22float2(u32_to_half2(raw_h.z));
                val.z = half2_to_u32(__floats2half2_rn(hf.x * rrms * sNw[c0 + 4], hf.y * rrms * sNw[c0 + 5]));
            }
            {
                const float2 hf = __half22float2(u32_to_half2(raw_h.w));
                val.w = half2_to_u32(__floats2half2_rn(hf.x * rrms * sNw[c0 + 6], hf.y * rrms * sNw[c0 + 7]));
            }
        }
    }
    *reinterpret_cast<uint4*>(&sEpi[epi_r][epi_sc8 << 3]) = val;
    __syncthreads();

    const int r0_loc = m_base_w + gq;
    const int r1_loc = r0_loc + 8;
    const int sw0 = (r0_loc >> 1) & 3;
    const int sw1 = (r1_loc >> 1) & 3;
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        const int c_loc = n_base_w + nt * 8 + tq * 2;
        const int c_off = c_loc & 7;
        const int c8 = c_loc >> 3;
        {
            const float2 xf0 = __half22float2(
                *reinterpret_cast<const __half2*>(&sEpi[r0_loc][((c8 ^ sw0) << 3) + c_off]));
            const float p0 = ptx_sigmoid_f32(__half2float(__float2half_rn(gate_s[nt][0]))) * xf0.x;
            const float p1 = ptx_sigmoid_f32(__half2float(__float2half_rn(gate_s[nt][1]))) * xf0.y;
            if constexpr (FIRST_STREAM) { mix_acc[nt][0] = p0; mix_acc[nt][1] = p1; }
            else { mix_acc[nt][0] += p0; mix_acc[nt][1] += p1; }
        }
        {
            const float2 xf1 = __half22float2(
                *reinterpret_cast<const __half2*>(&sEpi[r1_loc][((c8 ^ sw1) << 3) + c_off]));
            const float p2 = ptx_sigmoid_f32(__half2float(__float2half_rn(gate_s[nt][2]))) * xf1.x;
            const float p3 = ptx_sigmoid_f32(__half2float(__float2half_rn(gate_s[nt][3]))) * xf1.y;
            if constexpr (FIRST_STREAM) { mix_acc[nt][2] = p2; mix_acc[nt][3] = p3; }
            else { mix_acc[nt][2] += p2; mix_acc[nt][3] += p3; }
        }
    }
    __syncthreads();
}

template <bool USE_XN_OPT, bool ALIGNED>
__global__ __launch_bounds__(kHmmaThreads256, 2)
void hc_stage2_up_hmma_gate_mix_fp16_kernel(
    const __half* __restrict__ down_fp16,
    const __half* __restrict__ w_up_fp16,
    const __half* __restrict__ hc_streams_fp16,
    const float* __restrict__ rrms_fp32,
    const __half* __restrict__ norm_w_fp16,
    const __half* __restrict__ xn_fp16_opt,
    __half* __restrict__ out_block_in_fp16,
    int32_t num_tokens,
    int32_t hidden_size,
    int32_t rank_dim) {
    __shared__ __align__(16) __half sA[kStage2bBM][kStage2bBK];
    __shared__ __align__(16) __half sB[2][kStage2bBN][kStage2bBK];
    __shared__ float sRrms[kStage2bBM];
    __shared__ float sNw[kStage2bBN];

    const int tid = static_cast<int>(threadIdx.x);
    const int wp = tid >> 5;
    const int lane = tid & 31;
    const int j = lane >> 3;
    const int i = lane & 7;
    const int m_base_w = (wp >> 1) * 16;  // 4 warps along M (0, 16, 32, 48)
    const int n_base_w = (wp & 1) * 16;   // 2 warps along N (0, 16)
    const int ld_r0 = tid >> 3;           // 0..31
    const int ld_c8 = tid & 7;            // 0..7
    const int ld_sc8 = ld_c8 ^ (ld_r0 & 7);

    int32_t h_tile = 0, m_tile = 0;
    swizzle_cta_mn(h_tile, m_tile);
    const int32_t h0 = h_tile * kStage2bBN;
    if (h0 >= hidden_size) {
        return;
    }
    const int64_t H64 = static_cast<int64_t>(hidden_size);
    const int64_t R64 = static_cast<int64_t>(rank_dim);
    const int64_t wup_stream_stride = H64 * R64;
    const bool h_valid = (h0 + ld_r0 < hidden_size);
    const __half* const wup_col_base =
        h_valid ? (w_up_fp16 + static_cast<int64_t>(h0 + ld_r0) * R64 + ld_c8 * 8) : w_up_fp16;
    const int32_t m_stride = static_cast<int32_t>(gridDim.y) * kStage2bBM;

    for (int32_t m0 = m_tile * kStage2bBM; m0 < num_tokens; m0 += m_stride) {
        float ga0[2][4], ga1[2][4], ga2[2][4], ga3[2][4];
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            ga0[nt][0] = 0.0f; ga0[nt][1] = 0.0f; ga0[nt][2] = 0.0f; ga0[nt][3] = 0.0f;
            ga1[nt][0] = 0.0f; ga1[nt][1] = 0.0f; ga1[nt][2] = 0.0f; ga1[nt][3] = 0.0f;
            ga2[nt][0] = 0.0f; ga2[nt][1] = 0.0f; ga2[nt][2] = 0.0f; ga2[nt][3] = 0.0f;
            ga3[nt][0] = 0.0f; ga3[nt][1] = 0.0f; ga3[nt][2] = 0.0f; ga3[nt][3] = 0.0f;
        }

        // Prologue: stage sA (k0=0) with fused silu(d_down/4) ONCE across all 4 streams + sB[0] (s=0).
        stage2b_load_sa64<ALIGNED>(down_fp16, sA, m0, num_tokens, rank_dim, 0, ld_r0, ld_c8, ld_sc8);
        stage2b_load_sb32<ALIGNED>(w_up_fp16, sB[0], h0, hidden_size, rank_dim, 0, 0, ld_r0, ld_c8, ld_sc8);
        __syncthreads();

#pragma unroll 1
        for (int32_t k0 = 0; k0 < rank_dim; k0 += kStage2bBK) {
            const bool has_next_k = (k0 + kStage2bBK < rank_dim);
            stage2b_stream_mma_db<0, ALIGNED>(
                ga0, sA, sB, wup_col_base, wup_stream_stride, true, 1, k0,
                h_valid, rank_dim, ld_r0, ld_c8, ld_sc8, m_base_w, n_base_w, i, j);
            stage2b_stream_mma_db<1, ALIGNED>(
                ga1, sA, sB, wup_col_base, wup_stream_stride, true, 2, k0,
                h_valid, rank_dim, ld_r0, ld_c8, ld_sc8, m_base_w, n_base_w, i, j);
            stage2b_stream_mma_db<0, ALIGNED>(
                ga2, sA, sB, wup_col_base, wup_stream_stride, true, 3, k0,
                h_valid, rank_dim, ld_r0, ld_c8, ld_sc8, m_base_w, n_base_w, i, j);
            stage2b_stream_mma_db<1, ALIGNED>(
                ga3, sA, sB, wup_col_base, wup_stream_stride, has_next_k, 0, k0 + kStage2bBK,
                h_valid, rank_dim, ld_r0, ld_c8, ld_sc8, m_base_w, n_base_w, i, j);
            if (has_next_k) {
                stage2b_load_sa64<ALIGNED>(
                    down_fp16, sA, m0, num_tokens, rank_dim, k0 + kStage2bBK, ld_r0, ld_c8, ld_sc8);
                __syncthreads();
            }
        }

        // Epilogue: overwrite ga0 in-place as mix_acc (0 extra accum regs!), reusing sB[0] as sEpi[64][32].
        const int gq = lane >> 2;
        const int tq = lane & 3;
        const int epi_r = tid >> 2;                       // 0..63
        const int epi_c8 = tid & 3;                       // 0..3
        const int epi_sc8 = epi_c8 ^ ((epi_r >> 1) & 3);  // 0 bank conflicts on both LDG.128 and half2
        __half (*const sEpi)[kStage2bBN] = reinterpret_cast<__half (*)[kStage2bBN]>(&sB[0][0][0]);

        stage2b_epilogue_stream<true, USE_XN_OPT, ALIGNED>(
            ga0, ga0, sEpi, sRrms, sNw, hc_streams_fp16, rrms_fp32, norm_w_fp16, xn_fp16_opt,
            0, m0, h0, num_tokens, hidden_size, tid, epi_r, epi_c8, epi_sc8, m_base_w, n_base_w, gq, tq);
        stage2b_epilogue_stream<false, USE_XN_OPT, ALIGNED>(
            ga0, ga1, sEpi, sRrms, sNw, hc_streams_fp16, rrms_fp32, norm_w_fp16, xn_fp16_opt,
            1, m0, h0, num_tokens, hidden_size, tid, epi_r, epi_c8, epi_sc8, m_base_w, n_base_w, gq, tq);
        stage2b_epilogue_stream<false, USE_XN_OPT, ALIGNED>(
            ga0, ga2, sEpi, sRrms, sNw, hc_streams_fp16, rrms_fp32, norm_w_fp16, xn_fp16_opt,
            2, m0, h0, num_tokens, hidden_size, tid, epi_r, epi_c8, epi_sc8, m_base_w, n_base_w, gq, tq);
        stage2b_epilogue_stream<false, USE_XN_OPT, ALIGNED>(
            ga0, ga3, sEpi, sRrms, sNw, hc_streams_fp16, rrms_fp32, norm_w_fp16, xn_fp16_opt,
            3, m0, h0, num_tokens, hidden_size, tid, epi_r, epi_c8, epi_sc8, m_base_w, n_base_w, gq, tq);

        // Stage final block_in = 0.25f * mix_acc into sEpi[64][32] and write via coalesced 16B STG.128.
        const int r0_loc = m_base_w + gq;
        const int r1_loc = r0_loc + 8;
        const int sw0 = (r0_loc >> 1) & 3;
        const int sw1 = (r1_loc >> 1) & 3;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int c_loc = n_base_w + nt * 8 + tq * 2;
            const int c_off = c_loc & 7;
            const int c8 = c_loc >> 3;
            *reinterpret_cast<__half2*>(&sEpi[r0_loc][((c8 ^ sw0) << 3) + c_off]) =
                __floats2half2_rn(ga0[nt][0] * 0.25f, ga0[nt][1] * 0.25f);
            *reinterpret_cast<__half2*>(&sEpi[r1_loc][((c8 ^ sw1) << 3) + c_off]) =
                __floats2half2_rn(ga0[nt][2] * 0.25f, ga0[nt][3] * 0.25f);
        }
        __syncthreads();

        if (m0 + epi_r < num_tokens && h0 + epi_c8 * 8 < hidden_size) {
            const uint4 out_u4 = *reinterpret_cast<const uint4*>(&sEpi[epi_r][epi_sc8 << 3]);
            store_f16x8<ALIGNED>(
                out_block_in_fp16 + static_cast<int64_t>(m0 + epi_r) * H64 + h0 + epi_c8 * 8,
                out_u4);
        }
        if (m0 + m_stride < num_tokens) {
            __syncthreads();
        }
    }
}

// Per-device SM75 64 KiB SMEM carveout guard (atomic, never invoked during CUDA Graph capture)
// so 256T double-buffered Stage 2a (<=24,832 B) and Stage 2b (16,768 B) achieve 2 CTAs/SM on Turing.
static std::atomic<uint8_t> g_hc_fp16_carveout_set[64] = {};

void ensure_hc_fp16_carveout_once(cudaStream_t cu_stream) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) return;
    const int slot = dev & 63;
    if (g_hc_fp16_carveout_set[slot].load(std::memory_order_acquire) != 0u) return;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(cu_stream, &cap) == cudaSuccess &&
        cap != cudaStreamCaptureStatusNone) {
        return;
    }
    (void)cudaFuncSetAttribute(hc_stage2a_down_hmma_fp16_kernel<64, 128, false, true>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaFuncSetAttribute(hc_stage2a_down_hmma_fp16_kernel<64, 128, false, false>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaFuncSetAttribute(hc_stage2a_down_hmma_fp16_kernel<64, 64, false, true>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaFuncSetAttribute(hc_stage2a_down_hmma_fp16_kernel<64, 64, false, false>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaFuncSetAttribute(hc_stage2a_down_hmma_fp16_kernel<32, 64, false, true>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaFuncSetAttribute(hc_stage2a_down_hmma_fp16_kernel<32, 64, false, false>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaFuncSetAttribute(hc_stage2a_down_hmma_fp16_kernel<32, 64, true, true>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaFuncSetAttribute(hc_stage2a_down_hmma_fp16_kernel<32, 64, true, false>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaFuncSetAttribute(hc_stage2_up_hmma_gate_mix_fp16_kernel<true, true>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaFuncSetAttribute(hc_stage2_up_hmma_gate_mix_fp16_kernel<true, false>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaFuncSetAttribute(hc_stage2_up_hmma_gate_mix_fp16_kernel<false, true>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaFuncSetAttribute(hc_stage2_up_hmma_gate_mix_fp16_kernel<false, false>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaGetLastError();
    g_hc_fp16_carveout_set[slot].store(1u, std::memory_order_release);
}

}  // namespace

// =========================================================================
// Exported C-ABI Entry Points (sm75_aot.h Section 16)
// =========================================================================

extern "C" Sm75Status sm75_hc_stage1_combine_norm_inj_fp16(
    void* hc_streams_fp16,
    const void* block_out_fp16,
    const void* prev_inj_fp16,
    const void* norm_w_fp16,
    const void* w_inj_fp16,
    void* out_rrms_fp32,
    void* out_inj_fp16,
    void* out_xn_fp16_opt,
    int32_t num_tokens,
    int32_t hidden_size,
    float eps,
    void* stream) {
    if (num_tokens < 0 || hidden_size <= 0 || (hidden_size & 3) != 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (hc_streams_fp16 == nullptr || norm_w_fp16 == nullptr) {
        return SM75_ERR_INVALID_ARG;
    }
    if (out_rrms_fp32 == nullptr && out_xn_fp16_opt == nullptr) {
        return SM75_ERR_INVALID_ARG;
    }
    if (w_inj_fp16 != nullptr && out_inj_fp16 == nullptr) {
        return SM75_ERR_INVALID_ARG;
    }
    if (num_tokens == 0) {
        return SM75_OK;
    }

    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    __half* hc_ptr = static_cast<__half*>(hc_streams_fp16);
    const __half* blk_ptr = static_cast<const __half*>(block_out_fp16);
    const __half* pinj_ptr = static_cast<const __half*>(prev_inj_fp16);
    const __half* nw_ptr = static_cast<const __half*>(norm_w_fp16);
    const __half* winj_ptr = static_cast<const __half*>(w_inj_fp16);
    float* rrms_ptr = static_cast<float*>(out_rrms_fp32);
    __half* inj_out_ptr = static_cast<__half*>(out_inj_fp16);
    __half* xn_out_ptr = static_cast<__half*>(out_xn_fp16_opt);

    const bool aligned =
        is_aligned_8(hc_streams_fp16) && is_aligned_8(norm_w_fp16) &&
        (block_out_fp16 == nullptr || is_aligned_8(block_out_fp16)) &&
        (w_inj_fp16 == nullptr || is_aligned_8(w_inj_fp16)) &&
        (out_xn_fp16_opt == nullptr || is_aligned_8(out_xn_fp16_opt));
    const unsigned int gx = static_cast<unsigned int>(num_tokens);

    if (hidden_size <= kStage1Threads * 4) {
        if (aligned) {
            hc_stage1_combine_norm_inj_fp16_kernel<true, true><<<gx, kStage1Threads, 0, cu_stream>>>(
                hc_ptr, blk_ptr, pinj_ptr, nw_ptr, winj_ptr, rrms_ptr, inj_out_ptr, xn_out_ptr,
                num_tokens, hidden_size, eps);
        } else {
            hc_stage1_combine_norm_inj_fp16_kernel<false, true><<<gx, kStage1Threads, 0, cu_stream>>>(
                hc_ptr, blk_ptr, pinj_ptr, nw_ptr, winj_ptr, rrms_ptr, inj_out_ptr, xn_out_ptr,
                num_tokens, hidden_size, eps);
        }
    } else {
        if (aligned) {
            hc_stage1_combine_norm_inj_fp16_kernel<true, false><<<gx, kStage1Threads, 0, cu_stream>>>(
                hc_ptr, blk_ptr, pinj_ptr, nw_ptr, winj_ptr, rrms_ptr, inj_out_ptr, xn_out_ptr,
                num_tokens, hidden_size, eps);
        } else {
            hc_stage1_combine_norm_inj_fp16_kernel<false, false><<<gx, kStage1Threads, 0, cu_stream>>>(
                hc_ptr, blk_ptr, pinj_ptr, nw_ptr, winj_ptr, rrms_ptr, inj_out_ptr, xn_out_ptr,
                num_tokens, hidden_size, eps);
        }
    }
    return (cudaGetLastError() == cudaSuccess) ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_hc_stage2a_down_hmma_fp16(
    const void* hc_streams_fp16,
    const void* rrms_fp32,
    const void* norm_w_fp16,
    const void* w_down_fp16,
    void* out_down_fp16,
    void* workspace_fp32_opt,
    int32_t num_tokens,
    int32_t hidden_size,
    int32_t rank_dim,
    int32_t split_k,
    void* stream) {
    if (num_tokens < 0 || hidden_size <= 0 || rank_dim <= 0 ||
        (hidden_size & 7) != 0 || (rank_dim & 7) != 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (split_k != 1 && split_k != 4) {
        return SM75_ERR_INVALID_ARG;
    }
    if (hc_streams_fp16 == nullptr || rrms_fp32 == nullptr ||
        norm_w_fp16 == nullptr || w_down_fp16 == nullptr || out_down_fp16 == nullptr) {
        return SM75_ERR_INVALID_ARG;
    }
    if (split_k == 4 && workspace_fp32_opt == nullptr) {
        return SM75_ERR_INVALID_ARG;
    }
    if (num_tokens == 0) {
        return SM75_OK;
    }

    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    ensure_hc_fp16_carveout_once(cu_stream);
    const __half* hc_ptr = static_cast<const __half*>(hc_streams_fp16);
    const float* rrms_ptr = static_cast<const float*>(rrms_fp32);
    const __half* nw_ptr = static_cast<const __half*>(norm_w_fp16);
    const __half* wd_ptr = static_cast<const __half*>(w_down_fp16);
    __half* out_ptr = static_cast<__half*>(out_down_fp16);
    float* ws_ptr = static_cast<float*>(workspace_fp32_opt);

    const bool aligned =
        is_aligned_16(hc_streams_fp16) && is_aligned_16(norm_w_fp16) &&
        is_aligned_16(w_down_fp16) && is_aligned_4(out_down_fp16) &&
        (split_k != 4 || is_aligned_8(workspace_fp32_opt));

    if (split_k == 4) {
        const unsigned int gx = static_cast<unsigned int>((rank_dim + 63) / 64);
        const int32_t m_blocks = (num_tokens + 31) / 32;
        const unsigned int gy = static_cast<unsigned int>(m_blocks <= 65535 ? m_blocks : 65535);
        const dim3 grid(gx, gy, static_cast<unsigned int>(kHcCount));
        if (aligned) {
            hc_stage2a_down_hmma_fp16_kernel<32, 64, true, true>
                <<<grid, kHmmaThreads256, 0, cu_stream>>>(
                    hc_ptr, rrms_ptr, nw_ptr, wd_ptr, out_ptr, ws_ptr,
                    num_tokens, hidden_size, rank_dim);
        } else {
            hc_stage2a_down_hmma_fp16_kernel<32, 64, true, false>
                <<<grid, kHmmaThreads256, 0, cu_stream>>>(
                    hc_ptr, rrms_ptr, nw_ptr, wd_ptr, out_ptr, ws_ptr,
                    num_tokens, hidden_size, rank_dim);
        }
        if (cudaGetLastError() != cudaSuccess) {
            return SM75_ERR_CUDA;
        }

        const int64_t total_pairs = (static_cast<int64_t>(num_tokens) * rank_dim) >> 1;
        const int64_t red_blocks = (total_pairs + kReduceThreads - 1) / kReduceThreads;
        const unsigned int rgx =
            static_cast<unsigned int>(red_blocks <= 65535 ? red_blocks : 65535);
        if (is_aligned_8(workspace_fp32_opt) && is_aligned_4(out_down_fp16)) {
            hc_stage2a_reduce_splitk4_kernel<true><<<rgx, kReduceThreads, 0, cu_stream>>>(
                ws_ptr, out_ptr, total_pairs);
        } else {
            hc_stage2a_reduce_splitk4_kernel<false><<<rgx, kReduceThreads, 0, cu_stream>>>(
                ws_ptr, out_ptr, total_pairs);
        }
    } else if (rank_dim >= 128 && num_tokens >= 128) {
        const unsigned int gx = static_cast<unsigned int>((rank_dim + 127) / 128);
        const int32_t m_blocks = (num_tokens + 63) / 64;
        const unsigned int gy = static_cast<unsigned int>(m_blocks <= 65535 ? m_blocks : 65535);
        const dim3 grid(gx, gy, 1u);
        if (aligned) {
            hc_stage2a_down_hmma_fp16_kernel<64, 128, false, true>
                <<<grid, kHmmaThreads256, 0, cu_stream>>>(
                    hc_ptr, rrms_ptr, nw_ptr, wd_ptr, out_ptr, ws_ptr,
                    num_tokens, hidden_size, rank_dim);
        } else {
            hc_stage2a_down_hmma_fp16_kernel<64, 128, false, false>
                <<<grid, kHmmaThreads256, 0, cu_stream>>>(
                    hc_ptr, rrms_ptr, nw_ptr, wd_ptr, out_ptr, ws_ptr,
                    num_tokens, hidden_size, rank_dim);
        }
    } else if (num_tokens >= 128) {
        const unsigned int gx = static_cast<unsigned int>((rank_dim + 63) / 64);
        const int32_t m_blocks = (num_tokens + 63) / 64;
        const unsigned int gy = static_cast<unsigned int>(m_blocks <= 65535 ? m_blocks : 65535);
        const dim3 grid(gx, gy, 1u);
        if (aligned) {
            hc_stage2a_down_hmma_fp16_kernel<64, 64, false, true>
                <<<grid, kHmmaThreads256, 0, cu_stream>>>(
                    hc_ptr, rrms_ptr, nw_ptr, wd_ptr, out_ptr, ws_ptr,
                    num_tokens, hidden_size, rank_dim);
        } else {
            hc_stage2a_down_hmma_fp16_kernel<64, 64, false, false>
                <<<grid, kHmmaThreads256, 0, cu_stream>>>(
                    hc_ptr, rrms_ptr, nw_ptr, wd_ptr, out_ptr, ws_ptr,
                    num_tokens, hidden_size, rank_dim);
        }
    } else {
        const unsigned int gx = static_cast<unsigned int>((rank_dim + 63) / 64);
        const int32_t m_blocks = (num_tokens + 31) / 32;
        const unsigned int gy = static_cast<unsigned int>(m_blocks <= 65535 ? m_blocks : 65535);
        const dim3 grid(gx, gy, 1u);
        if (aligned) {
            hc_stage2a_down_hmma_fp16_kernel<32, 64, false, true>
                <<<grid, kHmmaThreads256, 0, cu_stream>>>(
                    hc_ptr, rrms_ptr, nw_ptr, wd_ptr, out_ptr, ws_ptr,
                    num_tokens, hidden_size, rank_dim);
        } else {
            hc_stage2a_down_hmma_fp16_kernel<32, 64, false, false>
                <<<grid, kHmmaThreads256, 0, cu_stream>>>(
                    hc_ptr, rrms_ptr, nw_ptr, wd_ptr, out_ptr, ws_ptr,
                    num_tokens, hidden_size, rank_dim);
        }
    }
    return (cudaGetLastError() == cudaSuccess) ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_hc_stage2_up_hmma_gate_mix_fp16(
    const void* down_fp16,
    const void* w_up_fp16,
    const void* hc_streams_fp16,
    const void* rrms_fp32,
    const void* norm_w_fp16,
    const void* xn_fp16_opt,
    void* out_block_in_fp16,
    int32_t num_tokens,
    int32_t hidden_size,
    int32_t rank_dim,
    void* stream) {
    if (num_tokens < 0 || hidden_size <= 0 || rank_dim <= 0 ||
        (hidden_size & 7) != 0 || (rank_dim & 7) != 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (down_fp16 == nullptr || w_up_fp16 == nullptr || out_block_in_fp16 == nullptr) {
        return SM75_ERR_INVALID_ARG;
    }
    if (xn_fp16_opt == nullptr &&
        (hc_streams_fp16 == nullptr || rrms_fp32 == nullptr || norm_w_fp16 == nullptr)) {
        return SM75_ERR_INVALID_ARG;
    }
    if (num_tokens == 0) {
        return SM75_OK;
    }

    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    ensure_hc_fp16_carveout_once(cu_stream);
    const __half* down_ptr = static_cast<const __half*>(down_fp16);
    const __half* wup_ptr = static_cast<const __half*>(w_up_fp16);
    const __half* hc_ptr = static_cast<const __half*>(hc_streams_fp16);
    const float* rrms_ptr = static_cast<const float*>(rrms_fp32);
    const __half* nw_ptr = static_cast<const __half*>(norm_w_fp16);
    const __half* xn_ptr = static_cast<const __half*>(xn_fp16_opt);
    __half* out_ptr = static_cast<__half*>(out_block_in_fp16);

    const unsigned int gx = static_cast<unsigned int>((hidden_size + kStage2bBN - 1) / kStage2bBN);
    const int32_t m_blocks = (num_tokens + kStage2bBM - 1) / kStage2bBM;
    const unsigned int gy = static_cast<unsigned int>(m_blocks <= 65535 ? m_blocks : 65535);
    const dim3 grid(gx, gy);

    if (xn_fp16_opt != nullptr) {
        const bool aligned =
            is_aligned_16(down_fp16) && is_aligned_16(w_up_fp16) &&
            is_aligned_16(xn_fp16_opt) && is_aligned_16(out_block_in_fp16);
        if (aligned) {
            hc_stage2_up_hmma_gate_mix_fp16_kernel<true, true>
                <<<grid, kHmmaThreads256, 0, cu_stream>>>(
                    down_ptr, wup_ptr, hc_ptr, rrms_ptr, nw_ptr, xn_ptr, out_ptr,
                    num_tokens, hidden_size, rank_dim);
        } else {
            hc_stage2_up_hmma_gate_mix_fp16_kernel<true, false>
                <<<grid, kHmmaThreads256, 0, cu_stream>>>(
                    down_ptr, wup_ptr, hc_ptr, rrms_ptr, nw_ptr, xn_ptr, out_ptr,
                    num_tokens, hidden_size, rank_dim);
        }
    } else {
        const bool aligned =
            is_aligned_16(down_fp16) && is_aligned_16(w_up_fp16) &&
            is_aligned_16(hc_streams_fp16) && is_aligned_16(out_block_in_fp16);
        if (aligned) {
            hc_stage2_up_hmma_gate_mix_fp16_kernel<false, true>
                <<<grid, kHmmaThreads256, 0, cu_stream>>>(
                    down_ptr, wup_ptr, hc_ptr, rrms_ptr, nw_ptr, xn_ptr, out_ptr,
                    num_tokens, hidden_size, rank_dim);
        } else {
            hc_stage2_up_hmma_gate_mix_fp16_kernel<false, false>
                <<<grid, kHmmaThreads256, 0, cu_stream>>>(
                    down_ptr, wup_ptr, hc_ptr, rrms_ptr, nw_ptr, xn_ptr, out_ptr,
                    num_tokens, hidden_size, rank_dim);
        }
    }
    return (cudaGetLastError() == cudaSuccess) ? SM75_OK : SM75_ERR_CUDA;
}
