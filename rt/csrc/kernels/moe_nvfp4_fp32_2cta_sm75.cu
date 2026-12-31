// SPDX-License-Identifier: Apache-2.0
// Pure C-ABI SM75 (Turing / Tesla T10) 2-CTA/SM Lossless FP32_EXACT NVFP4 Prefill MoE
// (Contract C-403):
//   1. sm75_moe_nvfp4_gateup_bm64_fp32_2cta:
//        256T (8 warps), BM=64 x BN=64G+64U, __launch_bounds__(256, 2),
//        32 FP32 accum regs/thd (accGf[2][2][4] + accUf[2][2][4]), ~88 regs/thd (<< 128),
//        SMEM = 12,820 B (12.52 KiB <= 32 KiB -> 2 CTAs/SM = 16 warps/SM even at 32 KiB carveout),
//        pure FP32 Gate & Up directly into ptx_swiglu_f32 (0 ULP drift vs FP32_EXACT bm128,
//        eliminates tail64_32 FP16 sUp truncation and separate tail kernel launch).
//   2. sm75_moe_nvfp4_prefill_2cta_fp32_sm75:
//        Drop-in 3-stage NVFP4 FP32_EXACT prefill MoE:
//          Stage 1: 0-host-sync SMEM count + bucketed BM=128 (>=96) / BM=64 (<96) tile build
//                   (encoded inside unified all-BM=64 workspace layout -> 0 extra workspace bytes!)
//          Stage 2: FP32_EXACT NVFP4 GateUp + SwiGLU BM=128 main bucket (21,012 B SMEM, 2x weight
//                   reuse) + 2-CTA/SM BM=64 tail bucket (12,820 B SMEM, 0 FP16 sUp truncation)
//          Stage 3: 2-CTA/SM FP32_EXACT NVFP4 Down BM=64 x BN=128 (L2-banded, SMEM = 26,116 B,
//                   coalesced red.global.add.noftz.f16x2 directly into out_with_shared_fp16).
//
// Strictly sm_75 PTX, 0 B LMEM + 0 B STACK, SMEM <= 32 KiB, 100% lossless FP32_EXACT, zero host sync.

#include "sm75_aot.h"

#include <atomic>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

namespace {

constexpr int kMaxLocalExperts = 256;
constexpr int kThreads256 = 256;
constexpr float kLog2E = 1.44269504088896340736f;

constexpr size_t kGateUpBm128SmemBytes =
    2u * 128u * 32u * sizeof(__half) + 2u * 2u * 2u * 32u * sizeof(uint4) +
    2u * 2u * 2u * 8u * sizeof(uint2) + 4u * sizeof(int32_t) + sizeof(float);
static_assert(kGateUpBm128SmemBytes == 21012 && kGateUpBm128SmemBytes <= 28 * 1024,
              "NVFP4 GateUp BM=128 FP32 SMEM must be 21,012 B <= 28 KiB");

constexpr size_t kGateUpBm64SmemBytes =
    2u * 64u * 32u * sizeof(__half) + 2u * 2u * 2u * 32u * sizeof(uint4) +
    2u * 2u * 2u * 8u * sizeof(uint2) + 4u * sizeof(int32_t) + sizeof(float);
static_assert(kGateUpBm64SmemBytes == 12820 && kGateUpBm64SmemBytes <= 32 * 1024,
              "NVFP4 GateUp BM=64 2-CTA SMEM must be 12,820 B <= 32 KiB");

constexpr size_t kDownBm64SmemBytes =
    64u * 128u * sizeof(__half) +
    (2u * 4u * 2u * 32u * sizeof(uint4) + 2u * 4u * 2u * 8u * sizeof(uint2)) +
    64u * sizeof(float) + 64u * sizeof(int32_t) + sizeof(int32_t);
static_assert(kDownBm64SmemBytes == 26116 && kDownBm64SmemBytes <= 32 * 1024,
              "NVFP4 Down BM=64 2-CTA SMEM must be 26,116 B <= 32 KiB");

int32_t g_nvfp4_2cta_sm_count[64] = {};
std::atomic<uint8_t> g_nvfp4_2cta_carveout_set[64] = {};

__host__ __forceinline__ bool is_aligned_16(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u; }
__host__ __forceinline__ bool is_aligned_8(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 7u) == 0u; }
__host__ __forceinline__ bool is_aligned_4(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 3u) == 0u; }
__host__ __forceinline__ size_t align_up_256(size_t n) { return (n + 255u) & ~static_cast<size_t>(255u); }

inline int32_t resolve_sm_count_cached(cudaStream_t cu_stream, int* out_dev) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) {
        if (out_dev) *out_dev = 0;
        return (g_nvfp4_2cta_sm_count[0] > 0) ? g_nvfp4_2cta_sm_count[0] : 56;
    }
    if (out_dev) *out_dev = dev;
    const int slot = dev & 63;
    if (g_nvfp4_2cta_sm_count[slot] > 0) return g_nvfp4_2cta_sm_count[slot];
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(cu_stream, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
        return (g_nvfp4_2cta_sm_count[0] > 0) ? g_nvfp4_2cta_sm_count[0] : 56;
    }
    int sms = 0;
    if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sms > 0) {
        return (g_nvfp4_2cta_sm_count[slot] = sms);
    }
    return (g_nvfp4_2cta_sm_count[0] > 0) ? g_nvfp4_2cta_sm_count[0] : 56;
}

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ __half2 u32_to_half2(uint32_t u) {
    __half2_raw raw; raw.x = static_cast<unsigned short>(u & 0xffffu); raw.y = static_cast<unsigned short>(u >> 16); return __half2(raw);
}
__device__ __forceinline__ uint32_t half2_to_u32(__half2 h) {
    __half2_raw raw = h; return static_cast<uint32_t>(raw.x) | (static_cast<uint32_t>(raw.y) << 16);
}
__device__ __forceinline__ uint4 ldcs_u4(const void* p) {
    uint4 r; asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p)); return r;
}
__device__ __forceinline__ uint2 ldcs_u2(const void* p) {
    uint2 r; asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];" : "=r"(r.x), "=r"(r.y) : "l"(p)); return r;
}
__device__ __forceinline__ void red_add_half2(__half* ptr, __half2 val) {
    const uint32_t bits = half2_to_u32(val);
    asm volatile("red.global.add.noftz.f16x2 [%0], %1;" :: "l"(ptr), "r"(bits) : "memory");
}
__device__ __forceinline__ void ldsm_x4(uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, const void* ptr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_u32(ptr)));
}
__device__ __forceinline__ void mma1688_f32(float& d0, float& d1, float& d2, float& d3, uint32_t a0, uint32_t a1, uint32_t b0) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3) : "r"(a0), "r"(a1), "r"(b0));
}

// Pure SM75 PTX SwiGLU(g, u) = (g * sigmoid(g)) * u (exact match to moe_prefill_fused_sm75.cu).
__device__ __forceinline__ float ptx_swiglu_f32(float g, float u) {
    if (g < -88.0f) return 0.0f;
    const float arg = fmaxf(-fabsf(g) * kLog2E, -120.0f);
    float e, r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(arg));
    const float denom = 1.0f + e;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(denom));
    const float inv = r * fmaf(-denom, r, 2.0f);
    return (g * ((g >= 0.0f) ? inv : (e * inv))) * u;
}

// Normal-range SM75 FP4 E2M1 -> FP16x2 ({0, 0.5, 1, 1.5, 2, 3, 4, 6}, zero subnormals)
// paired with NaN-clamped OCP FP8 E4M3FN scale at exact 256.0h (0x5C005C00u).
__device__ __forceinline__ uint32_t fp4_pair_to_f16x2_x1(uint32_t q) {
    constexpr uint32_t kE2m1Lo03 = 0x3e3c3800u, kE2m1Hi47 = 0x46444240u;
    const uint32_t sel = ((q >> 8) & 0x0070u) | ((q >> 16) & 0x7000u);
    return __byte_perm(kE2m1Lo03, kE2m1Hi47, sel) | (q & 0x80008000u);
}

__device__ __forceinline__ void nvfp4_decode_16cols_fp32_exact(
    uint32_t q, uint32_t pair_lo16_hi16,
    uint32_t& b0_lo, uint32_t& b0_hi, uint32_t& b1_lo, uint32_t& b1_hi) {
    const uint32_t b0 = pair_lo16_hi16 & 0xFFu, b1 = (pair_lo16_hi16 >> 16) & 0xFFu;
    const uint32_t f0 = ((b0 & 0x7Fu) == 0x7Fu) ? 0u : (((b0 & 0x80u) << 8) | ((b0 & 0x7Fu) << 7));
    const uint32_t f1 = ((b1 & 0x7Fu) == 0x7Fu) ? 0u : (((b1 & 0x80u) << 8) | ((b1 & 0x7Fu) << 7));
    const uint32_t sc_eff = half2_to_u32(__hmul2(u32_to_half2(f0 | (f1 << 16)), u32_to_half2(0x5C005C00u)));
    uint32_t s0, s1;
    asm("prmt.b32 %0, %1, 0, 0x1010;\n" : "=r"(s0) : "r"(sc_eff));
    asm("prmt.b32 %0, %1, 0, 0x3232;\n" : "=r"(s1) : "r"(sc_eff));
    const __half2 hs0 = u32_to_half2(s0), hs1 = u32_to_half2(s1);
    b0_lo = half2_to_u32(__hmul2(u32_to_half2(fp4_pair_to_f16x2_x1(q << 12)), hs0));
    b0_hi = half2_to_u32(__hmul2(u32_to_half2(fp4_pair_to_f16x2_x1(q << 8)), hs0));
    b1_lo = half2_to_u32(__hmul2(u32_to_half2(fp4_pair_to_f16x2_x1(q << 4)), hs1));
    b1_hi = half2_to_u32(__hmul2(u32_to_half2(fp4_pair_to_f16x2_x1(q)), hs1));
}

template <typename T, int A, int B, int C>
__device__ __forceinline__ void zero_arr3(T (&arr)[A][B][C]) {
#pragma unroll
    for (int i = 0; i < A; ++i)
#pragma unroll
        for (int j = 0; j < B; ++j)
#pragma unroll
            for (int k = 0; k < C; ++k) arr[i][j][k] = static_cast<T>(0);
}

template <int WIDTH>
__device__ __forceinline__ int32_t warp_scan_inc_i32(int32_t v, int lane) {
#pragma unroll
    for (int off = 1; off < WIDTH; off <<= 1) {
        const int32_t t = __shfl_up_sync(0xffffffffu, v, off);
        if (lane >= off) v += t;
    }
    return v;
}

template <int WM_TILES>
__device__ __forceinline__ void mma_wm_2wn_f32(
    float (&acc)[WM_TILES][2][4], const uint32_t (&aF)[WM_TILES][4],
    const uint4 (&sB_kh_gu)[32], const uint2 (&sS_kh_gu)[8], int lane, int warpN4, int tcCol) {
    const uint32_t qW = reinterpret_cast<const uint32_t*>(&sB_kh_gu[lane])[warpN4];
    const uint32_t scW = reinterpret_cast<const uint32_t*>(&sS_kh_gu[tcCol])[warpN4 >> 1];
    const uint32_t pW = ((warpN4 & 1) == 0) ? __byte_perm(scW, 0u, 0x4140u) : __byte_perm(scW, 0u, 0x4342u);
    uint32_t b0_lo, b0_hi, b1_lo, b1_hi;
    nvfp4_decode_16cols_fp32_exact(qW, pW, b0_lo, b0_hi, b1_lo, b1_hi);
#pragma unroll
    for (int wm = 0; wm < WM_TILES; ++wm) {
        mma1688_f32(acc[wm][0][0], acc[wm][0][1], acc[wm][0][2], acc[wm][0][3], aF[wm][0], aF[wm][1], b0_lo);
        mma1688_f32(acc[wm][0][0], acc[wm][0][1], acc[wm][0][2], acc[wm][0][3], aF[wm][2], aF[wm][3], b0_hi);
        mma1688_f32(acc[wm][1][0], acc[wm][1][1], acc[wm][1][2], acc[wm][1][3], aF[wm][0], aF[wm][1], b1_lo);
        mma1688_f32(acc[wm][1][0], acc[wm][1][1], acc[wm][1][2], acc[wm][1][3], aF[wm][2], aF[wm][3], b1_hi);
    }
}

__device__ __forceinline__ void mma_2wm_pair_down_f32(
    float (&totF)[2][4][4], const uint32_t (&aF)[2][4], int n0, uint32_t qW, uint32_t pW) {
    uint32_t b0_lo, b0_hi, b1_lo, b1_hi;
    nvfp4_decode_16cols_fp32_exact(qW, pW, b0_lo, b0_hi, b1_lo, b1_hi);
#pragma unroll
    for (int wm = 0; wm < 2; ++wm) {
        mma1688_f32(totF[wm][n0][0], totF[wm][n0][1], totF[wm][n0][2], totF[wm][n0][3], aF[wm][0], aF[wm][1], b0_lo);
        mma1688_f32(totF[wm][n0][0], totF[wm][n0][1], totF[wm][n0][2], totF[wm][n0][3], aF[wm][2], aF[wm][3], b0_hi);
        mma1688_f32(totF[wm][n0 + 1][0], totF[wm][n0 + 1][1], totF[wm][n0 + 1][2], totF[wm][n0 + 1][3], aF[wm][0], aF[wm][1], b1_lo);
        mma1688_f32(totF[wm][n0 + 1][0], totF[wm][n0 + 1][1], totF[wm][n0 + 1][2], totF[wm][n0 + 1][3], aF[wm][2], aF[wm][3], b1_hi);
    }
}

__device__ __forceinline__ void load_sa_down128(
    const __half* act_sorted, __half (*sA)[128],
    int32_t curBase, int32_t curM, int32_t inter_size, int32_t k_off, int tid) {
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int i = tid + s * 256, r = i >> 4, c8 = i & 15;
        const int cSwiz = (c8 & 8) | ((c8 & 7) ^ (r & 7));
        *reinterpret_cast<uint4*>(&sA[r][cSwiz * 8]) =
            (r < curM) ? ldcs_u4(act_sorted + static_cast<size_t>(curBase + r) * inter_size + k_off + c8 * 8)
                       : make_uint4(0u, 0u, 0u, 0u);
    }
}

__device__ __forceinline__ void down_epilogue_red_add_f16x2_fp32(
    const float (&totF)[2][4][4], uint32_t (*sEpi)[8][64],
    const float* sScore, const int32_t* sTokRow, __half* out_with_shared,
    int32_t hidden_size, int32_t nBase, int32_t curM,
    int warpM, int warpN, int lane, int gRow, int gCol2) {
    const int barId = warpM + 1;
#pragma unroll
    for (int wm = 0; wm < 2; ++wm) {
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int rBase8 = warpM * 32 + wm * 16 + sub * 8;
            const int r = rBase8 + gRow;
            if (r < curM) {
                const float sc = sScore[r];
#pragma unroll
                for (int wn = 0; wn < 4; ++wn) {
                    const __half2 hv = __floats2half2_rn(totF[wm][wn][sub * 2 + 0] * sc,
                                                         totF[wm][wn][sub * 2 + 1] * sc);
                    const int col2 = warpN * 16 + wn * 4 + gCol2;
                    sEpi[warpM][gRow][col2 ^ ((gRow & 7) << 2)] = half2_to_u32(hv);
                }
            }
            asm volatile("bar.sync %0, 128;" :: "r"(barId) : "memory");
#pragma unroll
            for (int gh = 0; gh < 2; ++gh) {
                const int outLocalR = gh * 4 + warpN, outR = rBase8 + outLocalR;
                if (outR < curM) {
                    __half* outRow = out_with_shared + static_cast<size_t>(sTokRow[outR]) * hidden_size + nBase;
                    const int sw = (outLocalR & 7) << 2;
                    red_add_half2(outRow + lane * 2, u32_to_half2(sEpi[warpM][outLocalR][lane ^ sw]));
                    red_add_half2(outRow + 64 + lane * 2, u32_to_half2(sEpi[warpM][outLocalR][(32 + lane) ^ sw]));
                }
            }
            if (!(wm == 1 && sub == 1)) asm volatile("bar.sync %0, 128;" :: "r"(barId) : "memory");
        }
    }
}

// =========================================================================
// Stage 1: 0-Host-Sync SMEM Count + Unified All-BM=64 Tile Build + Scatter
// =========================================================================
__global__ __launch_bounds__(kThreads256, 4)
void moe_nvfp4_count_smem_2cta_kernel(
    const int32_t* __restrict__ topk_ids, int32_t* __restrict__ expert_counts,
    int32_t total_tasks, int32_t num_experts_local, int32_t expert_offset) {
    __shared__ int32_t s_cnt[kMaxLocalExperts];
    const int tid = static_cast<int>(threadIdx.x);
    s_cnt[tid] = 0;
    __syncthreads();
    const int32_t stride = static_cast<int32_t>(gridDim.x) * kThreads256;
    for (int32_t t = static_cast<int32_t>(blockIdx.x) * kThreads256 + tid; t < total_tasks; t += stride) {
        const int32_t le = __ldg(&topk_ids[t]) - expert_offset;
        if (static_cast<uint32_t>(le) < static_cast<uint32_t>(num_experts_local)) atomicAdd(&s_cnt[le], 1);
    }
    __syncthreads();
    if (tid < num_experts_local && s_cnt[tid] > 0) atomicAdd(&expert_counts[tid], s_cnt[tid]);
}

__global__ __launch_bounds__(kThreads256, 1)
void moe_nvfp4_build_tiles_all64_kernel(
    const int32_t* __restrict__ expert_counts, int32_t* __restrict__ expert_task_starts,
    int32_t* __restrict__ expert_cursors, int32_t* __restrict__ te_64,
    int32_t* __restrict__ ts_64, int32_t* __restrict__ tl_64,
    int32_t* __restrict__ num_tiles_64, int32_t* __restrict__ work_counters,
    int32_t num_experts_local, int32_t max_64, int32_t n_wc) {
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int32_t c = (tid < num_experts_local) ? expert_counts[tid] : 0;
    // Bucket experts/chunks with count >= 96 into BM=128 (Segment 0: pairs of 64-tiles)
    // and < 96 into BM=64 (Segment 1). Identity: 2 * n128 + n64_rem == (c + 63) >> 6 == na64.
    const int32_t full128 = c >> 7;
    const int32_t rem128 = c & 127;
    const int32_t n128 = full128 + ((rem128 >= 96) ? 1 : 0);
    const int32_t n64_rem = (rem128 > 0 && rem128 < 96) ? ((rem128 + 63) >> 6) : 0;

    const int32_t sc = warp_scan_inc_i32<32>(c, lane);
    const int32_t s128 = warp_scan_inc_i32<32>(n128, lane);
    const int32_t s64 = warp_scan_inc_i32<32>(n64_rem, lane);
    __shared__ int32_t swc[8], sw128[8], sw64[8];
    if (lane == 31) { swc[warp] = sc; sw128[warp] = s128; sw64[warp] = s64; }
    __syncthreads();
    if (warp == 0) {
        const int32_t wc = warp_scan_inc_i32<8>((lane < 8) ? swc[lane] : 0, lane);
        const int32_t w128 = warp_scan_inc_i32<8>((lane < 8) ? sw128[lane] : 0, lane);
        const int32_t w64 = warp_scan_inc_i32<8>((lane < 8) ? sw64[lane] : 0, lane);
        if (lane < 8) { swc[lane] = wc; sw128[lane] = w128; sw64[lane] = w64; }
    }
    __syncthreads();

    const int32_t tot128 = sw128[7];
    const int32_t tot64_rem = sw64[7];
    const int32_t seg1_off = tot128 * 2;
    const int32_t task_start = ((warp > 0) ? swc[warp - 1] : 0) + sc - c;
    const int32_t st128 = ((warp > 0) ? sw128[warp - 1] : 0) + s128 - n128;
    const int32_t st64 = ((warp > 0) ? sw64[warp - 1] : 0) + s64 - n64_rem;
    if (tid < num_experts_local) {
        expert_task_starts[tid] = task_start;
        expert_cursors[tid] = 0;
        for (int32_t b = 0; b < n128; ++b) {
            const int32_t idx0 = (st128 + b) * 2;
            const int32_t base = task_start + b * 128;
            const int32_t len = min(128, c - b * 128);
            if (idx0 + 1 < max_64) {
                te_64[idx0] = tid;     ts_64[idx0] = base;      tl_64[idx0] = 64;
                te_64[idx0 + 1] = tid; ts_64[idx0 + 1] = base + 64; tl_64[idx0 + 1] = len - 64;
            }
        }
        const int32_t rem_base = task_start + full128 * 128;
        for (int32_t b = 0; b < n64_rem; ++b) {
            const int32_t idx = seg1_off + st64 + b;
            if (idx < max_64) {
                te_64[idx] = tid;
                ts_64[idx] = rem_base + b * 64;
                tl_64[idx] = min(64, rem128 - b * 64);
            }
        }
    }
    if (tid == 0) {
        num_tiles_64[0] = seg1_off + tot64_rem;  // total all-BM=64 tiles for Down
        num_tiles_64[1] = tot128;                // BM=128 main bucket tiles for GateUp
        num_tiles_64[2] = tot64_rem;             // BM=64 tail bucket tiles for GateUp
        num_tiles_64[3] = seg1_off;              // tile offset in te_64/ts_64/tl_64 for BM=64 tail
    }
    if (tid < n_wc) work_counters[tid] = 0;
}

__global__ __launch_bounds__(kThreads256, 4)
void moe_nvfp4_scatter_tasks_2cta_kernel(
    const int32_t* __restrict__ topk_ids, const int32_t* __restrict__ expert_task_starts,
    int32_t* __restrict__ expert_cursors, int32_t* __restrict__ sorted_tasks,
    int32_t total_tasks, int32_t num_experts_local, int32_t expert_offset) {
    const int32_t t = static_cast<int32_t>(blockIdx.x) * kThreads256 + threadIdx.x;
    if (t >= total_tasks) return;
    const int32_t le = __ldg(&topk_ids[t]) - expert_offset;
    if (static_cast<uint32_t>(le) >= static_cast<uint32_t>(num_experts_local)) return;
    const unsigned peer = __match_any_sync(__activemask(), le);
    const int leader = __ffs(peer) - 1, lane = static_cast<int>(threadIdx.x) & 31;
    const int rank = __popc(peer & ((1u << lane) - 1u));
    int32_t base = (lane == leader) ? atomicAdd(&expert_cursors[le], __popc(peer)) : 0;
    base = __shfl_sync(peer, base, leader);
    sorted_tasks[__ldg(&expert_task_starts[le]) + base + rank] = t;
}

// =========================================================================
// Stage 2a: Lossless FP32_EXACT NVFP4 GateUp + SwiGLU BM=128 Main Bucket (>=96 tokens)
//   SMEM = 21,012 B (20.52 KiB <= 28 KiB), 64 FP32 accum regs, 2x w13 weight reuse vs BM=64,
//   strictly 0 B LMEM + 0 B STACK, 100% bit-exact FP32 SwiGLU.
// =========================================================================
__global__ __launch_bounds__(kThreads256, 1)
void moe_nvfp4_gateup_bm128_fp32_kernel(
    const __half* __restrict__ x_fp16, const uint4* __restrict__ w13_u4,
    const uint2* __restrict__ s13_u2, const float* __restrict__ gscales,
    __half* __restrict__ out_act_sorted, const int32_t* __restrict__ sorted_tasks,
    const int32_t* __restrict__ te_64, const int32_t* __restrict__ ts_64,
    const int32_t* __restrict__ tl_64, const int32_t* __restrict__ num_tiles_128_ptr,
    int32_t* __restrict__ work_counter, int32_t hidden_size, int32_t inter_size, int32_t top_k) {
    const int32_t total_tiles = num_tiles_128_ptr[0], n_stripes_half = inter_size >> 6;
    if (total_tiles <= 0 || n_stripes_half <= 0) return;

    __shared__ __align__(16) __half sA[2][128][32];
    __shared__ __align__(16) uint4 sB[2][2][2][32];
    __shared__ __align__(16) uint2 sS[2][2][2][8];
    __shared__ int32_t sMeta[4];
    __shared__ float sPostScale;

    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int warpM2 = warp >> 2, warpN4 = warp & 3;
    const int ldRowA0 = tid >> 2, ldRowA1 = ldRowA0 + 64, ldColC = tid & 3;
    const int ldSwizA = ldColC ^ ((ldRowA0 >> 1) & 3);
    const int bKh = tid >> 6, bGu = (tid >> 5) & 1, bLane = tid & 31;
    const int sKh = tid >> 4, sGu = (tid >> 3) & 1, sCol = tid & 7;
    const bool loadB = (tid < 128), loadS = (tid < 32);
    const int rA = lane & 15, cABit = lane >> 4, tcCol = lane >> 2;
    const int gRow = lane >> 2, gPair = 2 * (lane & 3);

    const int32_t num_k32 = hidden_size >> 5, num_k16 = hidden_size >> 4;
    const int32_t n_stripes_tot = n_stripes_half * 2;
    const size_t exp_w_u4 = static_cast<size_t>(num_k16) * n_stripes_tot * 32;
    const size_t exp_s_u2 = static_cast<size_t>(num_k16) * n_stripes_tot * 8;
    const size_t wStep = static_cast<size_t>(n_stripes_tot) * 64;
    const size_t sStep = static_cast<size_t>(n_stripes_tot) * 16;
    const int32_t total_work = total_tiles * n_stripes_half;

    while (true) {
        if (tid == 0) {
            const int32_t wi = atomicAdd(work_counter, 1);
            sMeta[0] = wi;
            if (wi < total_work) {
                const int32_t ti2 = (wi / n_stripes_half) * 2;
                const int32_t exp_i = te_64[ti2];
                sMeta[1] = ts_64[ti2];
                sMeta[2] = 64 + tl_64[ti2 + 1];
                sMeta[3] = exp_i;
                sPostScale = (gscales != nullptr) ? __ldg(&gscales[exp_i]) : 1.0f;
            }
        }
        __syncthreads();
        const int32_t wi = sMeta[0];
        if (wi >= total_work) break;

        const uint4* wCur = nullptr;
        const uint2* sCur = nullptr;
        const __half* aPtr0 = nullptr;
        const __half* aPtr1 = nullptr;
        {
            const int32_t ti = wi / n_stripes_half, chk = wi - ti * n_stripes_half;
            const int32_t mBaseInit = sMeta[1], mLenInit = sMeta[2], expert = sMeta[3];
            if (loadB) {
                const uint4* wExp = w13_u4 + static_cast<size_t>(expert) * exp_w_u4;
                const int32_t bGlobSt = (bGu == 0) ? chk : (n_stripes_half + chk);
                wCur = wExp + (static_cast<size_t>(bKh) * n_stripes_tot + bGlobSt) * 32 + bLane;
            }
            if (loadS) {
                const uint2* sExp = s13_u2 + static_cast<size_t>(expert) * exp_s_u2;
                const int32_t sGlobSt = (sGu == 0) ? chk : (n_stripes_half + chk);
                sCur = sExp + (static_cast<size_t>(sKh) * n_stripes_tot + sGlobSt) * 8 + sCol;
            }
            const int32_t aRow0 = (ldRowA0 < mLenInit) ? (__ldg(&sorted_tasks[mBaseInit + ldRowA0]) / top_k) : -1;
            const int32_t aRow1 = (ldRowA1 < mLenInit) ? (__ldg(&sorted_tasks[mBaseInit + ldRowA1]) / top_k) : -1;
            aPtr0 = (aRow0 >= 0) ? (x_fp16 + static_cast<size_t>(aRow0) * hidden_size + ldColC * 8) : nullptr;
            aPtr1 = (aRow1 >= 0) ? (x_fp16 + static_cast<size_t>(aRow1) * hidden_size + ldColC * 8) : nullptr;
        }

        *reinterpret_cast<uint4*>(&sA[0][ldRowA0][ldSwizA * 8]) =
            aPtr0 ? __ldg(reinterpret_cast<const uint4*>(aPtr0)) : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&sA[0][ldRowA1][ldSwizA * 8]) =
            aPtr1 ? __ldg(reinterpret_cast<const uint4*>(aPtr1)) : make_uint4(0u, 0u, 0u, 0u);
        if (loadB) sB[0][bKh][bGu][bLane] = ldcs_u4(wCur);
        if (loadS) sS[0][sKh][sGu][sCol] = ldcs_u2(sCur);
        __syncthreads();

        float accGf[4][2][4], accUf[4][2][4];
        zero_arr3(accGf);
        zero_arr3(accUf);

        int stage = 0;
#pragma unroll 1
        for (int32_t k32 = 0; k32 < num_k32; ++k32) {
            const bool hasNext = (k32 + 1 < num_k32);
            const int nxt = stage ^ 1;
            uint4 pA = make_uint4(0u, 0u, 0u, 0u), pB = pA;
            uint2 pS = make_uint2(0u, 0u);
            if (hasNext) {
                if (loadB) { wCur += wStep; pB = ldcs_u4(wCur); }
                if (loadS) { sCur += sStep; pS = ldcs_u2(sCur); }
                if (aPtr0) { aPtr0 += 32; pA = __ldg(reinterpret_cast<const uint4*>(aPtr0)); }
                if (aPtr1) aPtr1 += 32;
            }

#pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                uint32_t aF[4][4];
#pragma unroll
                for (int wm = 0; wm < 4; ++wm) {
                    const int row = warpM2 * 64 + wm * 16 + rA;
                    const int chunk = (kh * 2 + cABit) ^ ((row >> 1) & 3);
                    ldsm_x4(aF[wm][0], aF[wm][1], aF[wm][2], aF[wm][3], &sA[stage][row][chunk * 8]);
                }
                mma_wm_2wn_f32<4>(accGf, aF, sB[stage][kh][0], sS[stage][kh][0], lane, warpN4, tcCol);
                if (kh == 0 && hasNext) {
                    *reinterpret_cast<uint4*>(&sA[nxt][ldRowA0][ldSwizA * 8]) = pA;
                    pA = aPtr1 ? __ldg(reinterpret_cast<const uint4*>(aPtr1)) : make_uint4(0u, 0u, 0u, 0u);
                }
                mma_wm_2wn_f32<4>(accUf, aF, sB[stage][kh][1], sS[stage][kh][1], lane, warpN4, tcCol);
            }

            if (hasNext) {
                if (loadB) sB[nxt][bKh][bGu][bLane] = pB;
                if (loadS) sS[nxt][sKh][sGu][sCol] = pS;
                *reinterpret_cast<uint4*>(&sA[nxt][ldRowA1][ldSwizA * 8]) = pA;
                __syncthreads();
                stage = nxt;
            }
        }

        const int32_t wi_e = sMeta[0], chk = wi_e - (wi_e / n_stripes_half) * n_stripes_half;
        const int32_t mBase = sMeta[1], mLen = sMeta[2];
        const float postScale = sPostScale;
        const int32_t colBase = chk * 64 + warpN4 * 16;
#pragma unroll
        for (int wm = 0; wm < 4; ++wm) {
            const int32_t r0 = warpM2 * 64 + wm * 16 + gRow, r1 = r0 + 8;
#pragma unroll
            for (int wn = 0; wn < 2; ++wn) {
                const int32_t col = colBase + wn * 8 + gPair;
                if (r0 < mLen) {
                    *reinterpret_cast<__half2*>(&out_act_sorted[static_cast<size_t>(mBase + r0) * inter_size + col]) =
                        __floats2half2_rn(ptx_swiglu_f32(accGf[wm][wn][0] * postScale, accUf[wm][wn][0] * postScale),
                                          ptx_swiglu_f32(accGf[wm][wn][1] * postScale, accUf[wm][wn][1] * postScale));
                }
                if (r1 < mLen) {
                    *reinterpret_cast<__half2*>(&out_act_sorted[static_cast<size_t>(mBase + r1) * inter_size + col]) =
                        __floats2half2_rn(ptx_swiglu_f32(accGf[wm][wn][2] * postScale, accUf[wm][wn][2] * postScale),
                                          ptx_swiglu_f32(accGf[wm][wn][3] * postScale, accUf[wm][wn][3] * postScale));
                }
            }
        }
        __syncthreads();
    }
}

// =========================================================================
// Stage 2b: 2-CTA/SM Lossless FP32_EXACT NVFP4 GateUp + SwiGLU (BM=64, BN=64G+64U)
//   SMEM = 12,820 B (12.52 KiB <= 32 KiB -> 2 CTAs/SM = 16 warps/SM), ~88 regs << 128.
// =========================================================================
__global__ __launch_bounds__(kThreads256, 2)
void moe_nvfp4_gateup_bm64_fp32_2cta_kernel(
    const __half* __restrict__ x_fp16, const uint4* __restrict__ w13_u4,
    const uint2* __restrict__ s13_u2, const float* __restrict__ gscales,
    __half* __restrict__ out_act_sorted, const int32_t* __restrict__ sorted_tasks,
    const int32_t* __restrict__ tile_experts_64, const int32_t* __restrict__ tile_starts_64,
    const int32_t* __restrict__ tile_lens_64, const int32_t* __restrict__ num_tiles_64_ptr,
    const int32_t* __restrict__ tile_offset_ptr, int32_t* __restrict__ work_counter,
    int32_t hidden_size, int32_t inter_size, int32_t top_k) {
    const int32_t total_tiles = num_tiles_64_ptr[0], n_stripes_half = inter_size >> 6;
    if (total_tiles <= 0 || n_stripes_half <= 0) return;
    const int32_t tile_off = (tile_offset_ptr != nullptr) ? tile_offset_ptr[0] : 0;

    __shared__ __align__(16) __half sA[2][64][32];
    __shared__ __align__(16) uint4 sB[2][2][2][32];
    __shared__ __align__(16) uint2 sS[2][2][2][8];
    __shared__ int32_t sMeta[4];
    __shared__ float sPostScale;

    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int warpM2 = warp >> 2, warpN4 = warp & 3;
    const int ldRowA = tid >> 2, ldColC = tid & 3, ldSwizA = ldColC ^ ((ldRowA >> 1) & 3);
    const int bKh = tid >> 6, bGu = (tid >> 5) & 1, bLane = tid & 31;
    const int sKh = tid >> 4, sGu = (tid >> 3) & 1, sCol = tid & 7;
    const bool loadB = (tid < 128), loadS = (tid < 32);
    const int rA = lane & 15, cABit = lane >> 4, tcCol = lane >> 2;
    const int gRow = lane >> 2, gPair = 2 * (lane & 3);

    const int32_t num_k32 = hidden_size >> 5, num_k16 = hidden_size >> 4;
    const int32_t n_stripes_tot = n_stripes_half * 2;
    const size_t exp_w_u4 = static_cast<size_t>(num_k16) * n_stripes_tot * 32;
    const size_t exp_s_u2 = static_cast<size_t>(num_k16) * n_stripes_tot * 8;
    const size_t wStep = static_cast<size_t>(n_stripes_tot) * 64;
    const size_t sStep = static_cast<size_t>(n_stripes_tot) * 16;
    const int32_t total_work = total_tiles * n_stripes_half;

    while (true) {
        if (tid == 0) {
            const int32_t wi = atomicAdd(work_counter, 1);
            sMeta[0] = wi;
            if (wi < total_work) {
                const int32_t ti = tile_off + (wi / n_stripes_half);
                const int32_t exp_i = tile_experts_64[ti];
                sMeta[1] = tile_starts_64[ti]; sMeta[2] = tile_lens_64[ti]; sMeta[3] = exp_i;
                sPostScale = (gscales != nullptr) ? __ldg(&gscales[exp_i]) : 1.0f;
            }
        }
        __syncthreads();
        const int32_t wi = sMeta[0];
        if (wi >= total_work) break;

        const uint4* wCur = nullptr;
        const uint2* sCur = nullptr;
        const __half* aPtr = nullptr;
        bool active_m = true;
        {
            const int32_t ti = wi / n_stripes_half, chk = wi - ti * n_stripes_half;
            const int32_t mBaseInit = sMeta[1], mLenInit = sMeta[2], expert = sMeta[3];
            active_m = (warpM2 == 0) || (mLenInit > 32);
            if (loadB) {
                const uint4* wExp = w13_u4 + static_cast<size_t>(expert) * exp_w_u4;
                const int32_t bGlobSt = (bGu == 0) ? chk : (n_stripes_half + chk);
                wCur = wExp + (static_cast<size_t>(bKh) * n_stripes_tot + bGlobSt) * 32 + bLane;
            }
            if (loadS) {
                const uint2* sExp = s13_u2 + static_cast<size_t>(expert) * exp_s_u2;
                const int32_t sGlobSt = (sGu == 0) ? chk : (n_stripes_half + chk);
                sCur = sExp + (static_cast<size_t>(sKh) * n_stripes_tot + sGlobSt) * 8 + sCol;
            }
            const int32_t aRow = (ldRowA < mLenInit) ? (__ldg(&sorted_tasks[mBaseInit + ldRowA]) / top_k) : -1;
            aPtr = (aRow >= 0) ? (x_fp16 + static_cast<size_t>(aRow) * hidden_size + ldColC * 8) : nullptr;
        }

        *reinterpret_cast<uint4*>(&sA[0][ldRowA][ldSwizA * 8]) =
            aPtr ? __ldg(reinterpret_cast<const uint4*>(aPtr)) : make_uint4(0u, 0u, 0u, 0u);
        if (loadB) sB[0][bKh][bGu][bLane] = ldcs_u4(wCur);
        if (loadS) sS[0][sKh][sGu][sCol] = ldcs_u2(sCur);
        __syncthreads();

        float accGf[2][2][4], accUf[2][2][4];
        zero_arr3(accGf);
        zero_arr3(accUf);

        int stage = 0;
#pragma unroll 1
        for (int32_t k32 = 0; k32 < num_k32; ++k32) {
            const bool hasNext = (k32 + 1 < num_k32);
            const int nxt = stage ^ 1;
            uint4 pA = make_uint4(0u, 0u, 0u, 0u), pB = pA;
            uint2 pS = make_uint2(0u, 0u);
            if (hasNext) {
                if (loadB) { wCur += wStep; pB = ldcs_u4(wCur); }
                if (loadS) { sCur += sStep; pS = ldcs_u2(sCur); }
                if (aPtr) { aPtr += 32; pA = __ldg(reinterpret_cast<const uint4*>(aPtr)); }
            }

            if (active_m) {
#pragma unroll
                for (int kh = 0; kh < 2; ++kh) {
                    uint32_t aF[2][4];
#pragma unroll
                    for (int wm = 0; wm < 2; ++wm) {
                        const int row = warpM2 * 32 + wm * 16 + rA;
                        const int chunk = (kh * 2 + cABit) ^ ((row >> 1) & 3);
                        ldsm_x4(aF[wm][0], aF[wm][1], aF[wm][2], aF[wm][3], &sA[stage][row][chunk * 8]);
                    }
                    mma_wm_2wn_f32<2>(accGf, aF, sB[stage][kh][0], sS[stage][kh][0], lane, warpN4, tcCol);
                    mma_wm_2wn_f32<2>(accUf, aF, sB[stage][kh][1], sS[stage][kh][1], lane, warpN4, tcCol);
                }
            }

            if (hasNext) {
                *reinterpret_cast<uint4*>(&sA[nxt][ldRowA][ldSwizA * 8]) = pA;
                if (loadB) sB[nxt][bKh][bGu][bLane] = pB;
                if (loadS) sS[nxt][sKh][sGu][sCol] = pS;
                __syncthreads();
                stage = nxt;
            }
        }

        if (active_m) {
            const int32_t wi_e = sMeta[0], chk = wi_e - (wi_e / n_stripes_half) * n_stripes_half;
            const int32_t mBase = sMeta[1], mLen = sMeta[2];
            const float postScale = sPostScale;
            const int32_t colBase = chk * 64 + warpN4 * 16;
#pragma unroll
            for (int wm = 0; wm < 2; ++wm) {
                const int32_t r0 = warpM2 * 32 + wm * 16 + gRow, r1 = r0 + 8;
#pragma unroll
                for (int wn = 0; wn < 2; ++wn) {
                    const int32_t col = colBase + wn * 8 + gPair;
                    if (r0 < mLen) {
                        *reinterpret_cast<__half2*>(&out_act_sorted[static_cast<size_t>(mBase + r0) * inter_size + col]) =
                            __floats2half2_rn(ptx_swiglu_f32(accGf[wm][wn][0] * postScale, accUf[wm][wn][0] * postScale),
                                              ptx_swiglu_f32(accGf[wm][wn][1] * postScale, accUf[wm][wn][1] * postScale));
                    }
                    if (r1 < mLen) {
                        *reinterpret_cast<__half2*>(&out_act_sorted[static_cast<size_t>(mBase + r1) * inter_size + col]) =
                            __floats2half2_rn(ptx_swiglu_f32(accGf[wm][wn][2] * postScale, accUf[wm][wn][2] * postScale),
                                              ptx_swiglu_f32(accGf[wm][wn][3] * postScale, accUf[wm][wn][3] * postScale));
                    }
                }
            }
        }
        __syncthreads();
    }
}

// =========================================================================
// Stage 3: 2-CTA/SM Lossless FP32_EXACT NVFP4 Down BM=64 x BN=128 (L2-banded)
//   SMEM = 26,116 B (25.50 KiB <= 32 KiB -> 2 CTAs/SM), coalesced red.add.f16x2.
// =========================================================================
__global__ __launch_bounds__(kThreads256, 2)
void moe_nvfp4_down_bm64_fp32_2cta_kernel(
    const __half* __restrict__ act_sorted, const uint4* __restrict__ w2_u4,
    const uint2* __restrict__ s2_u2, const float* __restrict__ gscales,
    __half* __restrict__ out_with_shared, const int32_t* __restrict__ sorted_tasks,
    const int32_t* __restrict__ te_64, const int32_t* __restrict__ ts_64,
    const int32_t* __restrict__ tl_64, const int32_t* __restrict__ num_tiles_64_ptr,
    int32_t* __restrict__ work_counter, const float* __restrict__ topk_weights,
    int32_t hidden_size, int32_t inter_size, int32_t top_k, int32_t band_width) {
    const int32_t total_tiles = num_tiles_64_ptr[0], num_n_tiles = hidden_size >> 7;
    if (total_tiles <= 0 || num_n_tiles <= 0) return;
    const int32_t eff_band = (band_width > 0 && band_width < num_n_tiles) ? band_width : num_n_tiles;
    const int32_t num_bands = (num_n_tiles + eff_band - 1) / eff_band;
    const int32_t total_work = num_bands * total_tiles;

    __shared__ __align__(16) __half sA[64][128];
    __shared__ __align__(16) union {
        struct { uint4 sB[2][4][2][32]; uint2 sS[2][4][2][8]; } bs;
        uint32_t sEpi[2][8][64];
    } smem;
    __shared__ float sScore[64];
    __shared__ int32_t sTokRow[64];
    __shared__ int32_t sWorkIdx;

    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int warpM = warp >> 2, warpN = warp & 3, st = warpN >> 1, halfSt = warpN & 1;
    const int bKh = tid >> 6, bSt = (tid >> 5) & 1, bLane = tid & 31;
    const bool loadS = (tid < 64);
    const int sKh = tid >> 4, sSt = (tid >> 3) & 1, sCol = tid & 7;
    const int rA = lane & 15, cABit = lane >> 4, tcCol = lane >> 2;
    const int gRow = lane >> 2, gCol2 = lane & 3;

    const int32_t n_stripes = hidden_size >> 6, num_k16 = inter_size >> 4;
    const size_t exp_w_u4 = static_cast<size_t>(num_k16) * n_stripes * 32;
    const size_t exp_s_u2 = static_cast<size_t>(num_k16) * n_stripes * 8;

    while (true) {
        if (tid == 0) sWorkIdx = atomicAdd(work_counter, 1);
        __syncthreads();
        const int32_t wi = sWorkIdx;
        if (wi >= total_work) break;
        const int32_t band = wi / total_tiles, tile_idx = wi - band * total_tiles;
        const int32_t nBegin = band * eff_band, nStop = min(num_n_tiles, nBegin + eff_band);
        const int32_t expert = te_64[tile_idx], curBase = ts_64[tile_idx], curM = tl_64[tile_idx];
        const uint4* wExp = w2_u4 + static_cast<size_t>(expert) * exp_w_u4;
        const uint2* sExp = s2_u2 + static_cast<size_t>(expert) * exp_s_u2;
        const float gsc = (gscales != nullptr) ? __ldg(&gscales[expert]) : 1.0f;

        if (tid < 64) {
            if (tid < curM) {
                const int32_t task_id = sorted_tasks[curBase + tid];
                sTokRow[tid] = task_id / top_k;
                sScore[tid] = __ldg(&topk_weights[task_id]) * gsc;
            } else {
                sTokRow[tid] = -1; sScore[tid] = 0.0f;
            }
        }
        const bool resident_k = (inter_size == 128);
        if (resident_k) load_sa_down128(act_sorted, sA, curBase, curM, inter_size, 0, tid);

        for (int32_t nTile = nBegin; nTile < nStop; ++nTile) {
            float totF[2][4][4];
            zero_arr3(totF);

            for (int32_t k_blk = 0; k_blk < inter_size; k_blk += 128) {
                if (!resident_k) load_sa_down128(act_sorted, sA, curBase, curM, inter_size, k_blk, tid);
                const int32_t kg_base = k_blk >> 4;
                smem.bs.sB[0][bKh][bSt][bLane] = ldcs_u4(
                    wExp + (static_cast<size_t>(kg_base + bKh) * n_stripes + nTile * 2 + bSt) * 32 + bLane);
                if (loadS) {
                    smem.bs.sS[0][sKh][sSt][sCol] = ldcs_u2(
                        sExp + (static_cast<size_t>(kg_base + sKh) * n_stripes + nTile * 2 + sSt) * 8 + sCol);
                }
                __syncthreads();

                int stage = 0;
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    if (ks == 0) {
                        const uint4 pB = ldcs_u4(
                            wExp + (static_cast<size_t>(kg_base + 4 + bKh) * n_stripes + nTile * 2 + bSt) * 32 + bLane);
                        uint2 pS = make_uint2(0u, 0u);
                        if (loadS) {
                            pS = ldcs_u2(sExp + (static_cast<size_t>(kg_base + 4 + sKh) * n_stripes + nTile * 2 + sSt) * 8 + sCol);
                        }
                        smem.bs.sB[1][bKh][bSt][bLane] = pB;
                        if (loadS) smem.bs.sS[1][sKh][sSt][sCol] = pS;
                    }
#pragma unroll
                    for (int kh = 0; kh < 4; ++kh) {
                        uint32_t aF[2][4];
#pragma unroll
                        for (int wm = 0; wm < 2; ++wm) {
                            const int row = warpM * 32 + wm * 16 + rA;
                            const int cRaw = ks * 8 + kh * 2 + cABit;
                            const int cChunk = (cRaw & 8) | ((cRaw & 7) ^ (row & 7));
                            ldsm_x4(aF[wm][0], aF[wm][1], aF[wm][2], aF[wm][3], &sA[row][cChunk * 8]);
                        }
                        const uint2 vB = reinterpret_cast<const uint2*>(&smem.bs.sB[stage][kh][st][lane])[halfSt];
                        const uint32_t scW = reinterpret_cast<const uint32_t*>(&smem.bs.sS[stage][kh][st][tcCol])[halfSt];
                        mma_2wm_pair_down_f32(totF, aF, 0, vB.x, __byte_perm(scW, 0u, 0x4140u));
                        mma_2wm_pair_down_f32(totF, aF, 2, vB.y, __byte_perm(scW, 0u, 0x4342u));
                    }
                    if (ks == 0) { __syncthreads(); stage = 1; }
                }
                if (!resident_k) __syncthreads();
            }

            if (resident_k) __syncthreads();
            down_epilogue_red_add_f16x2_fp32(
                totF, smem.sEpi, sScore, sTokRow, out_with_shared,
                hidden_size, nTile * 128, curM, warpM, warpN, lane, gRow, gCol2);
            __syncthreads();
        }
        __syncthreads();
    }
}

void ensure_nvfp4_2cta_carveout_once(int dev, cudaStream_t cu_stream) {
    const int slot = dev & 63;
    if (g_nvfp4_2cta_carveout_set[slot].load(std::memory_order_acquire) != 0u) return;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(cu_stream, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) return;
    (void)cudaFuncSetAttribute(moe_nvfp4_gateup_bm128_fp32_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaFuncSetAttribute(moe_nvfp4_gateup_bm64_fp32_2cta_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 0);
    (void)cudaFuncSetAttribute(moe_nvfp4_down_bm64_fp32_2cta_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaGetLastError();
    g_nvfp4_2cta_carveout_set[slot].store(1u, std::memory_order_release);
}

struct Nvfp42CtaWs {
    int32_t *counts, *starts, *cursors, *te_64, *ts_64, *tl_64, *sorted, *ntiles, *work;
    __half* act;
    int32_t total_tasks, max_64;
    size_t sz_e;
};

Sm75Status parse_nvfp4_2cta_ws(
    void* workspace, size_t ws_bytes, int32_t num_tokens, int32_t inter_size,
    int32_t num_experts_local, int32_t top_k, Nvfp42CtaWs& out) {
    const int64_t total_tasks_64 = static_cast<int64_t>(num_tokens) * top_k;
    if (total_tasks_64 > 2147483647LL) return SM75_ERR_UNSUPPORTED;
    out.total_tasks = static_cast<int32_t>(total_tasks_64);
    out.max_64 = (out.total_tasks + 63) / 64 + num_experts_local + 64;
    uint8_t* ws = static_cast<uint8_t*>(workspace);
    size_t off = 0;
    auto bump = [&](size_t bytes) -> void* { void* p = ws + off; off += align_up_256(bytes); return p; };
    out.sz_e = static_cast<size_t>(num_experts_local) * sizeof(int32_t);
    const size_t sz_64 = static_cast<size_t>(out.max_64) * sizeof(int32_t);
    out.counts  = static_cast<int32_t*>(bump(out.sz_e));
    out.starts  = static_cast<int32_t*>(bump(out.sz_e));
    out.cursors = static_cast<int32_t*>(bump(out.sz_e));
    out.te_64   = static_cast<int32_t*>(bump(sz_64));
    out.ts_64   = static_cast<int32_t*>(bump(sz_64));
    out.tl_64   = static_cast<int32_t*>(bump(sz_64));
    out.sorted  = static_cast<int32_t*>(bump(static_cast<size_t>(out.total_tasks) * sizeof(int32_t)));
    out.ntiles  = static_cast<int32_t*>(bump(32u));
    out.work    = static_cast<int32_t*>(bump(256u));
    out.act     = static_cast<__half*>(bump(static_cast<size_t>(out.total_tasks) * inter_size * sizeof(__half)));
    return (ws_bytes < off) ? SM75_ERR_INVALID_ARG : SM75_OK;
}

}  // namespace

extern "C" Sm75Status sm75_moe_nvfp4_gateup_bm64_fp32_2cta(
    const void* x_fp16, const void* w13_packed, const void* w13_scales, const float* w13_gscales,
    void* out_act_sorted_fp16, const int32_t* sorted_tasks, const int32_t* tile_experts_64,
    const int32_t* tile_starts_64, const int32_t* tile_lens_64, const int32_t* num_tiles_64_ptr,
    int32_t* work_counter, int32_t hidden_size, int32_t inter_size, int32_t top_k, Sm75Stream stream) {
    if (hidden_size <= 0 || inter_size <= 0 || top_k <= 0 || top_k > 32) return SM75_ERR_INVALID_ARG;
    if ((hidden_size & 31) != 0 || (inter_size & 63) != 0) return SM75_ERR_UNSUPPORTED;
    if (!x_fp16 || !w13_packed || !w13_scales || !out_act_sorted_fp16 || !sorted_tasks ||
        !tile_experts_64 || !tile_starts_64 || !tile_lens_64 || !num_tiles_64_ptr || !work_counter) {
        return SM75_ERR_INVALID_ARG;
    }
    if (!is_aligned_16(x_fp16) || !is_aligned_16(w13_packed) ||
        !is_aligned_8(w13_scales) || !is_aligned_4(out_act_sorted_fp16)) {
        return SM75_ERR_INVALID_ARG;
    }
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    int dev = 0;
    const int32_t sm_count = resolve_sm_count_cached(cu_stream, &dev);
    ensure_nvfp4_2cta_carveout_once(dev, cu_stream);
    if (cudaMemsetAsync(work_counter, 0, sizeof(int32_t), cu_stream) != cudaSuccess) return SM75_ERR_CUDA;
    const unsigned int persist_grid = static_cast<unsigned int>(sm_count * 2);
    moe_nvfp4_gateup_bm64_fp32_2cta_kernel<<<persist_grid, kThreads256, 0, cu_stream>>>(
        static_cast<const __half*>(x_fp16), static_cast<const uint4*>(w13_packed),
        static_cast<const uint2*>(w13_scales), w13_gscales, static_cast<__half*>(out_act_sorted_fp16),
        sorted_tasks, tile_experts_64, tile_starts_64, tile_lens_64, num_tiles_64_ptr,
        nullptr, work_counter, hidden_size, inter_size, top_k);
    return (cudaGetLastError() == cudaSuccess) ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_moe_nvfp4_prefill_2cta_fp32_gateup_sm75(
    const void* x_fp16, const int32_t* topk_ids,
    const void* w13_packed, const void* w13_scales, const float* w13_gscales,
    void* workspace, size_t ws_bytes,
    int32_t num_tokens, int32_t hidden_size, int32_t inter_size,
    int32_t num_experts_local, int32_t expert_offset, int32_t top_k, Sm75Stream stream) {
    if (num_tokens < 0 || hidden_size <= 0 || inter_size <= 0 ||
        num_experts_local <= 0 || expert_offset < 0 || top_k <= 0 || top_k > 32) {
        return SM75_ERR_INVALID_ARG;
    }
    if (num_experts_local > kMaxLocalExperts || (hidden_size & 127) != 0 || (inter_size & 127) != 0) {
        return SM75_ERR_UNSUPPORTED;
    }
    if (num_tokens == 0) return SM75_OK;
    if (!x_fp16 || !topk_ids || !w13_packed || !w13_scales || !workspace) return SM75_ERR_INVALID_ARG;
    if (!is_aligned_16(x_fp16) || !is_aligned_16(w13_packed) || !is_aligned_8(w13_scales)) {
        return SM75_ERR_INVALID_ARG;
    }
    Nvfp42CtaWs w{};
    const Sm75Status ws_rc = parse_nvfp4_2cta_ws(
        workspace, ws_bytes, num_tokens, inter_size, num_experts_local, top_k, w);
    if (ws_rc != SM75_OK) return ws_rc;

    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    int dev = 0;
    const int32_t sm_count = resolve_sm_count_cached(cu_stream, &dev);
    ensure_nvfp4_2cta_carveout_once(dev, cu_stream);
    const unsigned int persist_grid = static_cast<unsigned int>(sm_count * 2);

    if (cudaMemsetAsync(w.counts, 0, w.sz_e, cu_stream) != cudaSuccess) return SM75_ERR_CUDA;
    const int32_t cnt_blocks = (w.total_tasks + kThreads256 - 1) / kThreads256;
    const unsigned int cnt_grid = static_cast<unsigned int>((cnt_blocks < 32) ? cnt_blocks : 32);
    moe_nvfp4_count_smem_2cta_kernel<<<cnt_grid, kThreads256, 0, cu_stream>>>(
        topk_ids, w.counts, w.total_tasks, num_experts_local, expert_offset);
    moe_nvfp4_build_tiles_all64_kernel<<<1, kThreads256, 0, cu_stream>>>(
        w.counts, w.starts, w.cursors, w.te_64, w.ts_64, w.tl_64, w.ntiles, w.work,
        num_experts_local, w.max_64, 4);
    const unsigned int scat_grid = static_cast<unsigned int>((w.total_tasks + kThreads256 - 1) / kThreads256);
    moe_nvfp4_scatter_tasks_2cta_kernel<<<scat_grid, kThreads256, 0, cu_stream>>>(
        topk_ids, w.starts, w.cursors, w.sorted, w.total_tasks, num_experts_local, expert_offset);
    // Bucketed FP32_EXACT GateUp: BM=128 main bucket (>=96 tokens) + 2-CTA/SM BM=64 tail (<96).
    moe_nvfp4_gateup_bm128_fp32_kernel<<<persist_grid, kThreads256, 0, cu_stream>>>(
        static_cast<const __half*>(x_fp16), static_cast<const uint4*>(w13_packed),
        static_cast<const uint2*>(w13_scales), w13_gscales, w.act, w.sorted,
        w.te_64, w.ts_64, w.tl_64, w.ntiles + 1, w.work + 0, hidden_size, inter_size, top_k);
    moe_nvfp4_gateup_bm64_fp32_2cta_kernel<<<persist_grid, kThreads256, 0, cu_stream>>>(
        static_cast<const __half*>(x_fp16), static_cast<const uint4*>(w13_packed),
        static_cast<const uint2*>(w13_scales), w13_gscales, w.act, w.sorted,
        w.te_64, w.ts_64, w.tl_64, w.ntiles + 2, w.ntiles + 3, w.work + 2, hidden_size, inter_size, top_k);
    return (cudaGetLastError() == cudaSuccess) ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_moe_nvfp4_prefill_2cta_fp32_down_sm75(
    const float* topk_weights, const void* w2_packed, const void* w2_scales,
    const float* w2_gscales, void* out_with_shared_fp16, void* workspace, size_t ws_bytes,
    int32_t num_tokens, int32_t hidden_size, int32_t inter_size,
    int32_t num_experts_local, int32_t top_k, int32_t down_band_n_tiles, Sm75Stream stream) {
    if (num_tokens < 0 || hidden_size <= 0 || inter_size <= 0 ||
        num_experts_local <= 0 || top_k <= 0 || top_k > 32) {
        return SM75_ERR_INVALID_ARG;
    }
    if (num_experts_local > kMaxLocalExperts || (hidden_size & 127) != 0 || (inter_size & 127) != 0) {
        return SM75_ERR_UNSUPPORTED;
    }
    if (num_tokens == 0) return SM75_OK;
    if (!topk_weights || !w2_packed || !w2_scales || !out_with_shared_fp16 || !workspace) {
        return SM75_ERR_INVALID_ARG;
    }
    if (!is_aligned_16(w2_packed) || !is_aligned_8(w2_scales) || !is_aligned_4(out_with_shared_fp16)) {
        return SM75_ERR_INVALID_ARG;
    }
    Nvfp42CtaWs w{};
    const Sm75Status ws_rc = parse_nvfp4_2cta_ws(
        workspace, ws_bytes, num_tokens, inter_size, num_experts_local, top_k, w);
    if (ws_rc != SM75_OK) return ws_rc;

    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    int dev = 0;
    const int32_t sm_count = resolve_sm_count_cached(cu_stream, &dev);
    ensure_nvfp4_2cta_carveout_once(dev, cu_stream);
    const unsigned int persist_grid = static_cast<unsigned int>(sm_count * 2);
    const int32_t num_down_n_tiles = hidden_size >> 7;
    int32_t eff_band = (down_band_n_tiles > 0) ? down_band_n_tiles : 2;
    if (eff_band > num_down_n_tiles) eff_band = num_down_n_tiles;

    moe_nvfp4_down_bm64_fp32_2cta_kernel<<<persist_grid, kThreads256, 0, cu_stream>>>(
        w.act, static_cast<const uint4*>(w2_packed), static_cast<const uint2*>(w2_scales),
        w2_gscales, static_cast<__half*>(out_with_shared_fp16), w.sorted,
        w.te_64, w.ts_64, w.tl_64, w.ntiles, w.work + 1, topk_weights,
        hidden_size, inter_size, top_k, eff_band);
    return (cudaGetLastError() == cudaSuccess) ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_moe_nvfp4_prefill_2cta_fp32_sm75(
    const void* x_fp16, const int32_t* topk_ids, const float* topk_weights,
    const void* w13_packed, const void* w13_scales, const float* w13_gscales,
    const void* w2_packed, const void* w2_scales, const float* w2_gscales,
    void* out_with_shared_fp16, void* workspace, size_t ws_bytes,
    int32_t num_tokens, int32_t hidden_size, int32_t inter_size,
    int32_t num_experts_local, int32_t expert_offset, int32_t top_k,
    int32_t down_band_n_tiles, Sm75Stream stream) {
    if (num_tokens > 0 && num_experts_local > 0 && num_experts_local <= kMaxLocalExperts &&
        (hidden_size & 127) == 0 && (inter_size & 127) == 0 &&
        (!topk_weights || !w2_packed || !w2_scales || !out_with_shared_fp16 ||
         !is_aligned_16(w2_packed) || !is_aligned_8(w2_scales) || !is_aligned_4(out_with_shared_fp16))) {
        return SM75_ERR_INVALID_ARG;
    }
    const Sm75Status rc = sm75_moe_nvfp4_prefill_2cta_fp32_gateup_sm75(
        x_fp16, topk_ids, w13_packed, w13_scales, w13_gscales, workspace, ws_bytes,
        num_tokens, hidden_size, inter_size, num_experts_local, expert_offset, top_k, stream);
    if (rc != SM75_OK) return rc;
    return sm75_moe_nvfp4_prefill_2cta_fp32_down_sm75(
        topk_weights, w2_packed, w2_scales, w2_gscales, out_with_shared_fp16, workspace, ws_bytes,
        num_tokens, hidden_size, inter_size, num_experts_local, top_k, down_band_n_tiles, stream);
}
