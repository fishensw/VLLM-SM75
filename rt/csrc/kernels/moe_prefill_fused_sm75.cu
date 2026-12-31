// SPDX-License-Identifier: Apache-2.0
// Pure C-ABI SM75 (Turing / Tesla T10) 3-Stage Fused Prefill MoE (Contract C-102.2):
//   sm75_moe_prefill_fused_sm75:
//     Stage 1: 0-host-sync SMEM count + triple-bucket tile build (128/64/32 + all-64) + warp scatter
//     Stage 2: Fused GateUp + SwiGLU (NVFP4 BM=128 main + 64/32 tail; FP8 BM=64; SMEM <= 28 KiB)
//     Stage 3: Fused Down (BM=64, L2-banded down_band_n_tiles=2, coalesced red.global.add.noftz.f16x2
//              directly into pre-filled out_with_shared_fp16 -> eliminates d_w2_out & scatter_add!)
//
// Supports quant_kind in {0=NVFP4_HUMMING_1x16, 1=FP8_E4M3_BLOCK_128} and
// accum_mode in {0=FP32_EXACT (default), 1=FP16_PRESCALED (1/128 prescaled 2x HMMA)}.
// Strictly sm_75 PTX, 0 B LMEM + 0 B STACK, SMEM <= 31 KiB (<< 56 KiB), zero host sync.

#include "sm75_aot.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

namespace {

constexpr int kMaxLocalExperts = 256;
constexpr int kThreads256 = 256;
constexpr float kLog2E = 1.44269504088896340736f;

int32_t g_cached_sm_count[64] = {};
uint8_t g_carveout_set[64] = {};

__host__ __forceinline__ bool is_aligned_16(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u; }
__host__ __forceinline__ bool is_aligned_8(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 7u) == 0u; }
__host__ __forceinline__ bool is_aligned_4(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 3u) == 0u; }
__host__ __forceinline__ size_t align_up_256(size_t n) { return (n + 255u) & ~static_cast<size_t>(255u); }

inline int32_t resolve_sm_count_cached(cudaStream_t cu_stream, int* out_dev) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) {
        if (out_dev) *out_dev = 0;
        return (g_cached_sm_count[0] > 0) ? g_cached_sm_count[0] : 56;
    }
    if (out_dev) *out_dev = dev;
    const int slot = dev & 63;
    if (g_cached_sm_count[slot] > 0) return g_cached_sm_count[slot];
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(cu_stream, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
        return (g_cached_sm_count[0] > 0) ? g_cached_sm_count[0] : 56;
    }
    int sms = 0;
    if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sms > 0) {
        return (g_cached_sm_count[slot] = sms);
    }
    return (g_cached_sm_count[0] > 0) ? g_cached_sm_count[0] : 56;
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
    const uint32_t bits = half2_to_u32(val); asm volatile("red.global.add.noftz.f16x2 [%0], %1;" :: "l"(ptr), "r"(bits) : "memory");
}
__device__ __forceinline__ void ldsm_x4(uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, const void* ptr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_u32(ptr)));
}
__device__ __forceinline__ void mma1688_f32(float& d0, float& d1, float& d2, float& d3, uint32_t a0, uint32_t a1, uint32_t b0) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3) : "r"(a0), "r"(a1), "r"(b0));
}
__device__ __forceinline__ void mma1688_f16(uint32_t& d0, uint32_t& d1, uint32_t a0, uint32_t a1, uint32_t b0) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3}, {%4}, {%0,%1};\n"
                 : "+r"(d0), "+r"(d1) : "r"(a0), "r"(a1), "r"(b0));
}

// Pure SM75 PTX SwiGLU(g, u) = (g * sigmoid(g)) * u (0 B LMEM, 0 B STACK).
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

// Normal-range SM75 FP4 E2M1 -> FP16x2 ({0, 0.5, 1, 1.5, 2, 3, 4, 6}, zero subnormals!)
// from Humming packed bits [31:28], [15:12], paired with NaN-clamped OCP FP8 E4M3FN scale.
//   FP32_EXACT    : scale_mul_h2 = 0x5C005C00u (256.0h) -> exact (e2m1 * fp8_scale), 0 ULP, 0 subnormals!
//   FP16_PRESCALED: scale_mul_h2 = power-of-two in [0.0625, 16.0] (~gscale*64*256) -> 0 ULP scale & 0 saturation!
__device__ __forceinline__ uint32_t fp4_pair_to_f16x2_x1(uint32_t q) {
    constexpr uint32_t kE2m1Lo03 = 0x3e3c3800u;
    constexpr uint32_t kE2m1Hi47 = 0x46444240u;
    const uint32_t sel = ((q >> 8) & 0x0070u) | ((q >> 16) & 0x7000u);
    const uint32_t mag = __byte_perm(kE2m1Lo03, kE2m1Hi47, sel);
    return mag | (q & 0x80008000u);
}
__device__ __forceinline__ void compute_nvfp4_prescale(
    float gscale, uint32_t& scale_mul_h2, float& post_scale) {
    if (!(gscale > 0.0f)) {
        scale_mul_h2 = 0u;
        post_scale = 0.0f;
        return;
    }
    const float target = fminf(fmaxf(gscale * 16384.0f, 0.0625f), 16.0f);
    const float p2 = __uint_as_float((__float_as_uint(target) + 0x004B0000u) & 0x7F800000u);
    const float clamped_p2 = fminf(fmaxf(p2, 0.0625f), 16.0f);
    scale_mul_h2 = half2_to_u32(__float2half2_rn(clamped_p2));
    // Exact 256.0f / clamped_p2 for power-of-two clamped_p2 in [2^-4, 2^+4] (zero div.f32 / zero extra regs).
    post_scale = gscale * __uint_as_float(0x83000000u - __float_as_uint(clamped_p2));
}
__device__ __forceinline__ void nvfp4_decode_16cols(
    uint32_t q, uint32_t pair_lo16_hi16, uint32_t scale_mul_h2,
    uint32_t& b0_lo, uint32_t& b0_hi, uint32_t& b1_lo, uint32_t& b1_hi) {
    const uint32_t b0 = pair_lo16_hi16 & 0xFFu;
    const uint32_t b1 = (pair_lo16_hi16 >> 16) & 0xFFu;
    const uint32_t f0 = ((b0 & 0x7Fu) == 0x7Fu) ? 0u : (((b0 & 0x80u) << 8) | ((b0 & 0x7Fu) << 7));
    const uint32_t f1 = ((b1 & 0x7Fu) == 0x7Fu) ? 0u : (((b1 & 0x80u) << 8) | ((b1 & 0x7Fu) << 7));
    const uint32_t sc_eff = half2_to_u32(__hmul2(u32_to_half2(f0 | (f1 << 16)), u32_to_half2(scale_mul_h2)));
    uint32_t s0, s1;
    asm("prmt.b32 %0, %1, 0, 0x1010;\n" : "=r"(s0) : "r"(sc_eff));
    asm("prmt.b32 %0, %1, 0, 0x3232;\n" : "=r"(s1) : "r"(sc_eff));
    const __half2 hs0 = u32_to_half2(s0), hs1 = u32_to_half2(s1);
    b0_lo = half2_to_u32(__hmul2(u32_to_half2(fp4_pair_to_f16x2_x1(q << 12)), hs0));
    b0_hi = half2_to_u32(__hmul2(u32_to_half2(fp4_pair_to_f16x2_x1(q << 8)), hs0));
    b1_lo = half2_to_u32(__hmul2(u32_to_half2(fp4_pair_to_f16x2_x1(q << 4)), hs1));
    b1_hi = half2_to_u32(__hmul2(u32_to_half2(fp4_pair_to_f16x2_x1(q)), hs1));
}

// Decode 2 OCP FP8 E4M3FN bytes -> FP16x2 representing (fp8_val / 128.0), 0 ULP exact.
__device__ __forceinline__ uint32_t decode_fp8_pair_div128(uint16_t b01) {
    const uint32_t b0 = static_cast<uint32_t>(b01 & 0xFFu);
    const uint32_t b1 = static_cast<uint32_t>(b01 >> 8);
    const uint32_t f0 = ((b0 & 0x7Fu) == 0x7Fu) ? 0u : (((b0 & 0x80u) << 8) | ((b0 & 0x7Fu) << 7));
    const uint32_t f1 = ((b1 & 0x7Fu) == 0x7Fu) ? 0u : (((b1 & 0x80u) << 8) | ((b1 & 0x7Fu) << 7));
    uint32_t out;
    asm("mul.f16x2 %0, %1, %2;\n" : "=r"(out) : "r"(f0 | (f1 << 16)), "r"(0x40004000u));
    return out;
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

__device__ __forceinline__ void mma_col8_nvfp4_f16(
    uint32_t (&acc)[4][4][2], const uint32_t (&aF)[4][4], int wn, uint32_t b_lo, uint32_t b_hi) {
#pragma unroll
    for (int wm = 0; wm < 4; ++wm) {
        mma1688_f16(acc[wm][wn][0], acc[wm][wn][1], aF[wm][0], aF[wm][1], b_lo);
        mma1688_f16(acc[wm][wn][0], acc[wm][wn][1], aF[wm][2], aF[wm][3], b_hi);
    }
}

__device__ __forceinline__ void nvfp4_decode_scale_pair(
    uint32_t pair_lo16_hi16, uint32_t scale_mul_h2, __half2& hs0, __half2& hs1) {
    const uint32_t b0 = pair_lo16_hi16 & 0xFFu;
    const uint32_t b1 = (pair_lo16_hi16 >> 16) & 0xFFu;
    const uint32_t f0 = ((b0 & 0x7Fu) == 0x7Fu) ? 0u : (((b0 & 0x80u) << 8) | ((b0 & 0x7Fu) << 7));
    const uint32_t f1 = ((b1 & 0x7Fu) == 0x7Fu) ? 0u : (((b1 & 0x80u) << 8) | ((b1 & 0x7Fu) << 7));
    const uint32_t sc_eff = half2_to_u32(__hmul2(u32_to_half2(f0 | (f1 << 16)), u32_to_half2(scale_mul_h2)));
    uint32_t s0, s1;
    asm("prmt.b32 %0, %1, 0, 0x1010;\n" : "=r"(s0) : "r"(sc_eff));
    asm("prmt.b32 %0, %1, 0, 0x3232;\n" : "=r"(s1) : "r"(sc_eff));
    hs0 = u32_to_half2(s0);
    hs1 = u32_to_half2(s1);
}

__device__ __forceinline__ void mma_tile_nvfp4_f32(
    float (&acc)[4][2][4], const uint32_t (&aF)[4][4], int wn0,
    uint32_t b0_lo, uint32_t b0_hi, uint32_t b1_lo, uint32_t b1_hi) {
#pragma unroll
    for (int wm = 0; wm < 4; ++wm) {
        mma1688_f32(acc[wm][wn0][0], acc[wm][wn0][1], acc[wm][wn0][2], acc[wm][wn0][3], aF[wm][0], aF[wm][1], b0_lo);
        mma1688_f32(acc[wm][wn0][0], acc[wm][wn0][1], acc[wm][wn0][2], acc[wm][wn0][3], aF[wm][2], aF[wm][3], b0_hi);
        mma1688_f32(acc[wm][wn0 + 1][0], acc[wm][wn0 + 1][1], acc[wm][wn0 + 1][2], acc[wm][wn0 + 1][3], aF[wm][0], aF[wm][1], b1_lo);
        mma1688_f32(acc[wm][wn0 + 1][0], acc[wm][wn0 + 1][1], acc[wm][wn0 + 1][2], acc[wm][wn0 + 1][3], aF[wm][2], aF[wm][3], b1_hi);
    }
}

__device__ __forceinline__ void mma_tile_nvfp4_f16(
    uint32_t (&acc)[4][4][2], const uint32_t (&aF)[4][4], int wn0,
    uint32_t b0_lo, uint32_t b0_hi, uint32_t b1_lo, uint32_t b1_hi) {
#pragma unroll
    for (int wm = 0; wm < 4; ++wm) {
        mma1688_f16(acc[wm][wn0][0], acc[wm][wn0][1], aF[wm][0], aF[wm][1], b0_lo);
        mma1688_f16(acc[wm][wn0][0], acc[wm][wn0][1], aF[wm][2], aF[wm][3], b0_hi);
        mma1688_f16(acc[wm][wn0 + 1][0], acc[wm][wn0 + 1][1], aF[wm][0], aF[wm][1], b1_lo);
        mma1688_f16(acc[wm][wn0 + 1][0], acc[wm][wn0 + 1][1], aF[wm][2], aF[wm][3], b1_hi);
    }
}

template <bool FP16_ACC, int WM_N, int WN_N>
__device__ __forceinline__ void flush_fp8_blk_to_tot(
    float (&totF)[WM_N][WN_N][4],
    const float (&blkF)[FP16_ACC ? 1 : WM_N][WN_N][4],
    const uint32_t (&blkH)[FP16_ACC ? WM_N : 1][WN_N][2],
    float blkScale, int active_wm) {
#pragma unroll
    for (int wm = 0; wm < WM_N; ++wm) {
        if (wm < active_wm) {
#pragma unroll
            for (int wn = 0; wn < WN_N; ++wn) {
                if constexpr (FP16_ACC) {
                    const float2 f0 = __half22float2(u32_to_half2(blkH[wm][wn][0]));
                    const float2 f1 = __half22float2(u32_to_half2(blkH[wm][wn][1]));
                    totF[wm][wn][0] = fmaf(f0.x, blkScale, totF[wm][wn][0]);
                    totF[wm][wn][1] = fmaf(f0.y, blkScale, totF[wm][wn][1]);
                    totF[wm][wn][2] = fmaf(f1.x, blkScale, totF[wm][wn][2]);
                    totF[wm][wn][3] = fmaf(f1.y, blkScale, totF[wm][wn][3]);
                } else {
                    totF[wm][wn][0] = fmaf(blkF[wm][wn][0], blkScale, totF[wm][wn][0]);
                    totF[wm][wn][1] = fmaf(blkF[wm][wn][1], blkScale, totF[wm][wn][1]);
                    totF[wm][wn][2] = fmaf(blkF[wm][wn][2], blkScale, totF[wm][wn][2]);
                    totF[wm][wn][3] = fmaf(blkF[wm][wn][3], blkScale, totF[wm][wn][3]);
                }
            }
        }
    }
}

__device__ __forceinline__ void load_sa_down128(
    const __half* act_sorted, __half (*sA)[128],
    int32_t curBase, int32_t curM, int32_t inter_size, int32_t k_off, int tid) {
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int i = tid + s * 256;
        const int r = i >> 4;
        const int c8 = i & 15;
        const int cSwiz = (c8 & 8) | ((c8 & 7) ^ (r & 7));
        *reinterpret_cast<uint4*>(&sA[r][cSwiz * 8]) =
            (r < curM) ? ldcs_u4(act_sorted + static_cast<size_t>(curBase + r) * inter_size + k_off + c8 * 8)
                       : make_uint4(0u, 0u, 0u, 0u);
    }
}

template <bool FROM_F16>
__device__ __forceinline__ void down_epilogue_red_add_f16x2(
    const float (&totF)[2][4][4],
    const uint32_t (&totH)[2][4][2],
    uint32_t (*sEpi)[8][64],
    const float* sScore,
    const int32_t* sTokRow,
    __half* out_with_shared,
    int32_t hidden_size,
    int32_t nBase,
    int32_t curM,
    int warpM,
    int warpN,
    int lane,
    int gRow,
    int gCol2) {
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
                    __half2 hv;
                    if constexpr (FROM_F16) {
                        const float2 f = __half22float2(u32_to_half2(totH[wm][wn][sub]));
                        hv = __floats2half2_rn(f.x * sc, f.y * sc);
                    } else {
                        hv = __floats2half2_rn(
                            totF[wm][wn][sub * 2 + 0] * sc,
                            totF[wm][wn][sub * 2 + 1] * sc);
                    }
                    const int col2 = warpN * 16 + wn * 4 + gCol2;
                    sEpi[warpM][gRow][col2 ^ ((gRow & 7) << 2)] = half2_to_u32(hv);
                }
            }
            asm volatile("bar.sync %0, 128;" :: "r"(barId) : "memory");
#pragma unroll
            for (int gh = 0; gh < 2; ++gh) {
                const int outLocalR = gh * 4 + warpN;
                const int outR = rBase8 + outLocalR;
                if (outR < curM) {
                    __half* outRow = out_with_shared + static_cast<size_t>(sTokRow[outR]) * hidden_size + nBase;
                    const int sw = (outLocalR & 7) << 2;
                    red_add_half2(outRow + lane * 2, u32_to_half2(sEpi[warpM][outLocalR][lane ^ sw]));
                    red_add_half2(outRow + 64 + lane * 2, u32_to_half2(sEpi[warpM][outLocalR][(32 + lane) ^ sw]));
                }
            }
            if (!(wm == 1 && sub == 1)) {
                asm volatile("bar.sync %0, 128;" :: "r"(barId) : "memory");
            }
        }
    }
}

// =========================================================================
// Stage 1: 0-Host-Sync Count + Triple-Bucket Tile Build (128/64/32) + Scatter
// =========================================================================
__global__ __launch_bounds__(kThreads256, 4)
void moe_prefill_count_smem_kernel(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ expert_counts,
    int32_t total_tasks,
    int32_t num_experts_local,
    int32_t expert_offset) {
    __shared__ int32_t s_cnt[kMaxLocalExperts];
    const int tid = static_cast<int>(threadIdx.x);
    s_cnt[tid] = 0;
    __syncthreads();
    const int32_t stride = static_cast<int32_t>(gridDim.x) * kThreads256;
    for (int32_t t = static_cast<int32_t>(blockIdx.x) * kThreads256 + tid; t < total_tasks; t += stride) {
        const int32_t le = __ldg(&topk_ids[t]) - expert_offset;
        if (static_cast<uint32_t>(le) < static_cast<uint32_t>(num_experts_local)) {
            atomicAdd(&s_cnt[le], 1);
        }
    }
    __syncthreads();
    if (tid < num_experts_local && s_cnt[tid] > 0) {
        atomicAdd(&expert_counts[tid], s_cnt[tid]);
    }
}

__global__ __launch_bounds__(kThreads256, 1)
void moe_prefill_build_tiles_triple_kernel(
    const int32_t* __restrict__ expert_counts,
    int32_t* __restrict__ expert_task_starts,
    int32_t* __restrict__ expert_cursors,
    int32_t* __restrict__ te_big, int32_t* __restrict__ ts_big, int32_t* __restrict__ tl_big,
    int32_t* __restrict__ te_32,  int32_t* __restrict__ ts_32,  int32_t* __restrict__ tl_32,
    int32_t* __restrict__ te_64,  int32_t* __restrict__ ts_64,  int32_t* __restrict__ tl_64,
    int32_t* __restrict__ num_blocks_quad,
    int32_t* __restrict__ work_counters,
    int32_t num_experts_local, int32_t max_big, int32_t max_32, int32_t max_64, int32_t n_wc) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31;
    const int32_t c = (tid < num_experts_local) ? expert_counts[tid] : 0;
    const int32_t full128 = c >> 7, rem = c & 127;
    const int32_t n128 = full128 + (rem > 64 ? 1 : 0);
    const int32_t n64 = (rem > 32 && rem <= 64) ? 1 : 0;
    const int32_t n32 = (rem > 0 && rem <= 32) ? 1 : 0;
    const int32_t na64 = (c + 63) >> 6;

    const int32_t sc = warp_scan_inc_i32<32>(c, lane);
    const int32_t s128 = warp_scan_inc_i32<32>(n128, lane);
    const int32_t s64 = warp_scan_inc_i32<32>(n64, lane);
    const int32_t s32 = warp_scan_inc_i32<32>(n32, lane);
    const int32_t sa64 = warp_scan_inc_i32<32>(na64, lane);
    __shared__ int32_t swc[8], sw128[8], sw64[8], sw32[8], swa64[8];
    if (lane == 31) {
        swc[warp] = sc; sw128[warp] = s128; sw64[warp] = s64; sw32[warp] = s32; swa64[warp] = sa64;
    }
    __syncthreads();
    if (warp == 0) {
        const int32_t wc = warp_scan_inc_i32<8>((lane < 8) ? swc[lane] : 0, lane);
        const int32_t w128 = warp_scan_inc_i32<8>((lane < 8) ? sw128[lane] : 0, lane);
        const int32_t w64 = warp_scan_inc_i32<8>((lane < 8) ? sw64[lane] : 0, lane);
        const int32_t w32 = warp_scan_inc_i32<8>((lane < 8) ? sw32[lane] : 0, lane);
        const int32_t wa64 = warp_scan_inc_i32<8>((lane < 8) ? swa64[lane] : 0, lane);
        if (lane < 8) {
            swc[lane] = wc; sw128[lane] = w128; sw64[lane] = w64; sw32[lane] = w32; swa64[lane] = wa64;
        }
    }
    __syncthreads();

    const int32_t tot128 = sw128[7];
    const int32_t task_start = ((warp > 0) ? swc[warp - 1] : 0) + sc - c;
    const int32_t st128 = ((warp > 0) ? sw128[warp - 1] : 0) + s128 - n128;
    const int32_t st64 = tot128 + ((warp > 0) ? sw64[warp - 1] : 0) + s64 - n64;
    const int32_t st32 = ((warp > 0) ? sw32[warp - 1] : 0) + s32 - n32;
    const int32_t st_a64 = ((warp > 0) ? swa64[warp - 1] : 0) + sa64 - na64;

    if (tid < num_experts_local) {
        expert_task_starts[tid] = task_start;
        expert_cursors[tid] = 0;
        for (int32_t b = 0; b < n128; ++b) {
            const int32_t idx = st128 + b;
            if (idx < max_big) {
                te_big[idx] = tid; ts_big[idx] = task_start + b * 128; tl_big[idx] = min(128, c - b * 128);
            }
        }
        if (n64 > 0 && st64 < max_big) {
            te_big[st64] = tid; ts_big[st64] = task_start + full128 * 128; tl_big[st64] = rem;
        }
        if (n32 > 0 && st32 < max_32) {
            te_32[st32] = tid; ts_32[st32] = task_start + full128 * 128; tl_32[st32] = rem;
        }
        for (int32_t b = 0; b < na64; ++b) {
            const int32_t idx = st_a64 + b;
            if (idx < max_64) {
                te_64[idx] = tid; ts_64[idx] = task_start + b * 64; tl_64[idx] = min(64, c - b * 64);
            }
        }
    }
    if (tid == 0) {
        num_blocks_quad[0] = tot128; num_blocks_quad[1] = sw64[7];
        num_blocks_quad[2] = sw32[7]; num_blocks_quad[3] = tot128 + sw64[7];
        num_blocks_quad[4] = swa64[7];
    }
    if (tid < n_wc) work_counters[tid] = 0;
}

__global__ __launch_bounds__(kThreads256, 4)
void moe_prefill_scatter_tasks_kernel(
    const int32_t* __restrict__ topk_ids,
    const int32_t* __restrict__ expert_task_starts,
    int32_t* __restrict__ expert_cursors,
    int32_t* __restrict__ sorted_tasks,
    int32_t total_tasks, int32_t num_experts_local, int32_t expert_offset) {
    const int32_t t = static_cast<int32_t>(blockIdx.x) * kThreads256 + threadIdx.x;
    if (t >= total_tasks) return;
    const int32_t le = __ldg(&topk_ids[t]) - expert_offset;
    if (static_cast<uint32_t>(le) >= static_cast<uint32_t>(num_experts_local)) return;
    const unsigned peer = __match_any_sync(__activemask(), le);
    const int leader = __ffs(peer) - 1;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int rank = __popc(peer & ((1u << lane) - 1u));
    int32_t base = (lane == leader) ? atomicAdd(&expert_cursors[le], __popc(peer)) : 0;
    base = __shfl_sync(peer, base, leader);
    sorted_tasks[__ldg(&expert_task_starts[le]) + base + rank] = t;
}

// =========================================================================
// Stage 2A (quant_kind == 0, NVFP4): BM=128 Main + BM=64/32 Tail
//   FP32_EXACT : 64G+64U/pass -> 64 FP32 accum regs, 20.5 KiB SMEM -> 1 CTA/SM, 0 spill
//   FP16_PRESC : 128G+128U/pass -> 64 u32 accum regs, 25.0 KiB SMEM -> 2 CTAs/SM, 0 spill
// =========================================================================
template <bool FP16_ACC>
__global__ __launch_bounds__(kThreads256, FP16_ACC ? 2 : 1)
void moe_nvfp4_gateup_bm128_kernel(
    const __half* __restrict__ x_fp16,
    const uint4* __restrict__ w13_u4, const uint2* __restrict__ s13_u2,
    const float* __restrict__ gscales,
    __half* __restrict__ out_act_sorted,
    const int32_t* __restrict__ sorted_tasks,
    const int32_t* __restrict__ tile_experts_big,
    const int32_t* __restrict__ tile_starts_big,
    const int32_t* __restrict__ tile_lens_big,
    const int32_t* __restrict__ num_blocks_quad,
    int32_t* __restrict__ work_counter,
    int32_t hidden_size, int32_t inter_size, int32_t top_k) {
    const int32_t n128 = num_blocks_quad[0];
    if (n128 <= 0) return;

    constexpr int kBStripes = FP16_ACC ? 4 : 2;
    __shared__ __align__(16) __half sA[2][128][32];
    __shared__ __align__(16) uint4 sB[2][2][kBStripes][32];
    __shared__ __align__(16) uint2 sS[2][2][kBStripes][8];
    __shared__ int32_t sMeta[4];
    __shared__ uint32_t sScaleMulH2;
    __shared__ float sPostScale;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31;
    const int warpM2 = warp >> 2, warpN4 = warp & 3;
    const int stLoc = warpN4 >> 1, halfSt = warpN4 & 1;
    const int ldRowA0 = tid >> 2, ldRowA1 = ldRowA0 + 64, ldColC = tid & 3;
    const int ldSwizA = ldColC ^ ((ldRowA0 >> 1) & 3);
    const int bKh = FP16_ACC ? (tid >> 7) : (tid >> 6);
    const int bSt = FP16_ACC ? ((tid >> 5) & 3) : ((tid >> 5) & 1);
    const int bLane = tid & 31;
    const int sKh = FP16_ACC ? (tid >> 5) : (tid >> 4);
    const int sSt = FP16_ACC ? ((tid >> 3) & 3) : ((tid >> 3) & 1);
    const int sCol = tid & 7;
    const bool loadB = FP16_ACC || (tid < 128);
    const bool loadS = FP16_ACC ? (tid < 64) : (tid < 32);
    const int rA = lane & 15, cABit = lane >> 4, tcCol = lane >> 2;
    const int gRow = lane >> 2, gPair = 2 * (lane & 3);

    const int32_t num_k32 = hidden_size >> 5, num_k16 = hidden_size >> 4;
    const int32_t n_stripes_half = inter_size >> 6, n_stripes_tot = n_stripes_half * 2;
    const int32_t n_chunks = FP16_ACC ? (inter_size >> 7) : n_stripes_half;
    const size_t exp_w_u4 = static_cast<size_t>(num_k16) * n_stripes_tot * 32;
    const size_t exp_s_u2 = static_cast<size_t>(num_k16) * n_stripes_tot * 8;
    const int32_t total_work = n128 * n_chunks;

    while (true) {
        if (tid == 0) {
            const int32_t wi = atomicAdd(work_counter, 1);
            sMeta[0] = wi;
            if (wi < total_work) {
                const int32_t ti = wi / n_chunks;
                const int32_t exp_i = tile_experts_big[ti];
                sMeta[1] = tile_starts_big[ti];
                sMeta[2] = tile_lens_big[ti];
                sMeta[3] = exp_i;
                const float gsc = (gscales != nullptr) ? __ldg(&gscales[exp_i]) : 1.0f;
                if constexpr (FP16_ACC) {
                    uint32_t smh = 0u; float psc = 0.0f;
                    compute_nvfp4_prescale(gsc, smh, psc);
                    sScaleMulH2 = smh; sPostScale = psc;
                } else {
                    sScaleMulH2 = 0x5C005C00u; sPostScale = gsc;
                }
            }
        }
        __syncthreads();
        const int32_t wi = sMeta[0];
        if (wi >= total_work) break;
        const uint4* wCur;
        const uint2* sCur;
        const __half* aPtr0;
        const __half* aPtr1;
        {
            const int32_t ti = wi / n_chunks, chk = wi - ti * n_chunks;
            const int32_t mBaseInit = sMeta[1], mLenInit = sMeta[2], expert = sMeta[3];
            const uint4* wExp = w13_u4 + static_cast<size_t>(expert) * exp_w_u4;
            const uint2* sExp = s13_u2 + static_cast<size_t>(expert) * exp_s_u2;
            const int32_t bGlobSt = FP16_ACC
                ? ((bSt < 2) ? (chk * 2 + bSt) : (n_stripes_half + chk * 2 + (bSt - 2)))
                : ((bSt == 0) ? chk : (n_stripes_half + chk));
            const int32_t sGlobSt = FP16_ACC
                ? ((sSt < 2) ? (chk * 2 + sSt) : (n_stripes_half + chk * 2 + (sSt - 2)))
                : ((sSt == 0) ? chk : (n_stripes_half + chk));
            wCur = wExp + (static_cast<size_t>(bKh) * n_stripes_tot + bGlobSt) * 32 + bLane;
            sCur = sExp + (static_cast<size_t>(sKh) * n_stripes_tot + sGlobSt) * 8 + sCol;
            const int32_t aRow0 = (ldRowA0 < mLenInit) ? (__ldg(&sorted_tasks[mBaseInit + ldRowA0]) / top_k) : -1;
            const int32_t aRow1 = (ldRowA1 < mLenInit) ? (__ldg(&sorted_tasks[mBaseInit + ldRowA1]) / top_k) : -1;
            aPtr0 = (aRow0 >= 0) ? (x_fp16 + static_cast<size_t>(aRow0) * hidden_size + ldColC * 8) : nullptr;
            aPtr1 = (aRow1 >= 0) ? (x_fp16 + static_cast<size_t>(aRow1) * hidden_size + ldColC * 8) : nullptr;
        }
        const size_t wStep = static_cast<size_t>(n_stripes_tot) * 64;
        const size_t sStep = static_cast<size_t>(n_stripes_tot) * 16;

        *reinterpret_cast<uint4*>(&sA[0][ldRowA0][ldSwizA * 8]) =
            aPtr0 ? __ldg(reinterpret_cast<const uint4*>(aPtr0)) : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&sA[0][ldRowA1][ldSwizA * 8]) =
            aPtr1 ? __ldg(reinterpret_cast<const uint4*>(aPtr1)) : make_uint4(0u, 0u, 0u, 0u);
        if (loadB) sB[0][bKh][bSt][bLane] = ldcs_u4(wCur);
        if (loadS) sS[0][sKh][sSt][sCol] = ldcs_u2(sCur);
        __syncthreads();

        float accGf[FP16_ACC ? 1 : 4][2][4];
        float accUf[FP16_ACC ? 1 : 4][2][4];
        uint32_t accGh[FP16_ACC ? 4 : 1][4][2];
        uint32_t accUh[FP16_ACC ? 4 : 1][4][2];
        if constexpr (FP16_ACC) { zero_arr3(accGh); zero_arr3(accUh); }
        else { zero_arr3(accGf); zero_arr3(accUf); }

        int stage = 0;
#pragma unroll 1
        for (int32_t k32 = 0; k32 < num_k32; ++k32) {
            const bool hasNext = (k32 + 1 < num_k32);
            const int nxt = stage ^ 1;
            uint4 pB = make_uint4(0u, 0u, 0u, 0u), pA = pB;
            uint2 pS = make_uint2(0u, 0u);
            if (hasNext) {
                wCur += wStep;
                sCur += sStep;
                if (aPtr0) aPtr0 += 32;
                if (aPtr1) aPtr1 += 32;
                if (loadB) pB = ldcs_u4(wCur);
                if (loadS) pS = ldcs_u2(sCur);
                if (aPtr0) pA = __ldg(reinterpret_cast<const uint4*>(aPtr0));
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

#pragma unroll
                for (int gu = 0; gu < 2; ++gu) {
                    if constexpr (FP16_ACC) {
                        const int st = gu * 2 + stLoc;
                        const uint2 vW = reinterpret_cast<const uint2*>(&sB[stage][kh][st][lane])[halfSt];
                        const uint32_t scW = reinterpret_cast<const uint32_t*>(&sS[stage][kh][st][tcCol])[halfSt];
                        const uint32_t qArr[2] = {vW.x, vW.y};
                        const uint32_t pArr[2] = {__byte_perm(scW, 0u, 0x4140u), __byte_perm(scW, 0u, 0x4342u)};
#pragma unroll
                        for (int j = 0; j < 2; ++j) {
                            __half2 hs0, hs1;
                            nvfp4_decode_scale_pair(pArr[j], sScaleMulH2, hs0, hs1);
                            {
                                const uint32_t b_lo = half2_to_u32(__hmul2(u32_to_half2(fp4_pair_to_f16x2_x1(qArr[j] << 12)), hs0));
                                const uint32_t b_hi = half2_to_u32(__hmul2(u32_to_half2(fp4_pair_to_f16x2_x1(qArr[j] << 8)), hs0));
                                if (gu == 0) mma_col8_nvfp4_f16(accGh, aF, j * 2, b_lo, b_hi);
                                else mma_col8_nvfp4_f16(accUh, aF, j * 2, b_lo, b_hi);
                            }
                            {
                                const uint32_t b_lo = half2_to_u32(__hmul2(u32_to_half2(fp4_pair_to_f16x2_x1(qArr[j] << 4)), hs1));
                                const uint32_t b_hi = half2_to_u32(__hmul2(u32_to_half2(fp4_pair_to_f16x2_x1(qArr[j])), hs1));
                                if (gu == 0) mma_col8_nvfp4_f16(accGh, aF, j * 2 + 1, b_lo, b_hi);
                                else mma_col8_nvfp4_f16(accUh, aF, j * 2 + 1, b_lo, b_hi);
                            }
                        }
                    } else {
                        const uint32_t qW = reinterpret_cast<const uint32_t*>(&sB[stage][kh][gu][lane])[warpN4];
                        const uint32_t scW = reinterpret_cast<const uint32_t*>(&sS[stage][kh][gu][tcCol])[warpN4 >> 1];
                        const uint32_t pW = ((warpN4 & 1) == 0) ? __byte_perm(scW, 0u, 0x4140u) : __byte_perm(scW, 0u, 0x4342u);
                        uint32_t b0_lo, b0_hi, b1_lo, b1_hi;
                        nvfp4_decode_16cols(qW, pW, 0x5C005C00u, b0_lo, b0_hi, b1_lo, b1_hi);
                        if (gu == 0) mma_tile_nvfp4_f32(accGf, aF, 0, b0_lo, b0_hi, b1_lo, b1_hi);
                        else mma_tile_nvfp4_f32(accUf, aF, 0, b0_lo, b0_hi, b1_lo, b1_hi);
                    }
                    if (gu == 0 && kh == 0 && hasNext) {
                        *reinterpret_cast<uint4*>(&sA[nxt][ldRowA0][ldSwizA * 8]) = pA;
                        pA = aPtr1 ? __ldg(reinterpret_cast<const uint4*>(aPtr1)) : make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            }

            if (hasNext) {
                if (loadB) sB[nxt][bKh][bSt][bLane] = pB;
                if (loadS) sS[nxt][sKh][sSt][sCol] = pS;
                *reinterpret_cast<uint4*>(&sA[nxt][ldRowA1][ldSwizA * 8]) = pA;
                __syncthreads();
                stage = nxt;
            }
        }

        const int32_t wi_e = sMeta[0], chk = wi_e - (wi_e / n_chunks) * n_chunks;
        const int32_t mBase = sMeta[1], mLen = sMeta[2];
        const float postScale = sPostScale;
        const int32_t colBase = FP16_ACC ? (chk * 128 + warpN4 * 32) : (chk * 64 + warpN4 * 16);
        constexpr int kWN = FP16_ACC ? 4 : 2;
#pragma unroll
        for (int wm = 0; wm < 4; ++wm) {
            const int32_t r0 = warpM2 * 64 + wm * 16 + gRow, r1 = r0 + 8;
#pragma unroll
            for (int wn = 0; wn < kWN; ++wn) {
                const int32_t col = colBase + wn * 8 + gPair;
                float gx0, gy0, gx1, gy1, ux0, uy0, ux1, uy1;
                if constexpr (FP16_ACC) {
                    const float2 g0 = __half22float2(u32_to_half2(accGh[wm][wn][0]));
                    const float2 g1 = __half22float2(u32_to_half2(accGh[wm][wn][1]));
                    const float2 u0 = __half22float2(u32_to_half2(accUh[wm][wn][0]));
                    const float2 u1 = __half22float2(u32_to_half2(accUh[wm][wn][1]));
                    gx0 = g0.x; gy0 = g0.y; gx1 = g1.x; gy1 = g1.y;
                    ux0 = u0.x; uy0 = u0.y; ux1 = u1.x; uy1 = u1.y;
                } else {
                    gx0 = accGf[wm][wn][0]; gy0 = accGf[wm][wn][1]; gx1 = accGf[wm][wn][2]; gy1 = accGf[wm][wn][3];
                    ux0 = accUf[wm][wn][0]; uy0 = accUf[wm][wn][1]; ux1 = accUf[wm][wn][2]; uy1 = accUf[wm][wn][3];
                }
                if (r0 < mLen) {
                    *reinterpret_cast<__half2*>(&out_act_sorted[static_cast<size_t>(mBase + r0) * inter_size + col]) =
                        __floats2half2_rn(ptx_swiglu_f32(gx0 * postScale, ux0 * postScale),
                                          ptx_swiglu_f32(gy0 * postScale, uy0 * postScale));
                }
                if (r1 < mLen) {
                    *reinterpret_cast<__half2*>(&out_act_sorted[static_cast<size_t>(mBase + r1) * inter_size + col]) =
                        __floats2half2_rn(ptx_swiglu_f32(gx1 * postScale, ux1 * postScale),
                                          ptx_swiglu_f32(gy1 * postScale, uy1 * postScale));
                }
            }
        }
        __syncthreads();
    }
}

template <bool FP16_ACC>
__global__ __launch_bounds__(kThreads256, 2)
void moe_nvfp4_gateup_tail64_32_kernel(
    const __half* __restrict__ x_fp16,
    const uint4* __restrict__ w13_u4, const uint2* __restrict__ s13_u2,
    const float* __restrict__ gscales,
    __half* __restrict__ out_act_sorted,
    const int32_t* __restrict__ sorted_tasks,
    const int32_t* __restrict__ te_big, const int32_t* __restrict__ ts_big, const int32_t* __restrict__ tl_big,
    const int32_t* __restrict__ te_32,  const int32_t* __restrict__ ts_32,  const int32_t* __restrict__ tl_32,
    const int32_t* __restrict__ num_blocks_quad,
    int32_t* __restrict__ work_counter,
    int32_t hidden_size, int32_t inter_size, int32_t top_k) {
    const int32_t n128 = num_blocks_quad[0], n64 = num_blocks_quad[1], n32 = num_blocks_quad[2];
    const int32_t total_tail = n64 + n32;
    if (total_tail <= 0) return;

    __shared__ __align__(16) union {
        struct { __half sA[2][64][32]; uint4 sB[2][2][4][32]; uint2 sS[2][2][4][8]; } p;
        __half sUp[64][128];
    } smem;
    __shared__ int32_t sMeta[4];
    __shared__ uint32_t sScaleMulH2;
    __shared__ float sPostScale;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31;
    const int warpM2 = warp >> 2, warpN4 = warp & 3;
    const int st = warpM2 * 2 + (warpN4 >> 1), halfSt = warpN4 & 1;
    const int ldRowA0 = tid >> 2, ldColC = tid & 3, ldSwizA = ldColC ^ ((ldRowA0 >> 1) & 3);
    const int bKh = tid >> 7, bStripe = (tid >> 5) & 3, bLane = tid & 31;
    const int sKh = tid >> 5, sStripe = (tid >> 3) & 3, sCol = tid & 7;
    const int rA = lane & 15, cABit = lane >> 4, tcCol = lane >> 2;
    const int gRow = lane >> 2, gPair = 2 * (lane & 3);

    const int32_t num_k32 = hidden_size >> 5, num_k16 = hidden_size >> 4;
    const int32_t n_stripes_half = inter_size >> 6, n_stripes_tot = n_stripes_half * 2;
    const int32_t n_chunks128 = inter_size >> 7;
    const size_t exp_w_u4 = static_cast<size_t>(num_k16) * n_stripes_tot * 32;
    const size_t exp_s_u2 = static_cast<size_t>(num_k16) * n_stripes_tot * 8;
    const int32_t total_work = total_tail * n_chunks128;

    while (true) {
        if (tid == 0) {
            const int32_t wi = atomicAdd(work_counter, 1);
            sMeta[0] = wi;
            if (wi < total_work) {
                const int32_t ti = wi / n_chunks128;
                if (ti < n64) {
                    const int32_t bi = n128 + ti;
                    sMeta[1] = ts_big[bi]; sMeta[2] = tl_big[bi]; sMeta[3] = te_big[bi];
                } else {
                    const int32_t i32 = ti - n64;
                    sMeta[1] = ts_32[i32]; sMeta[2] = tl_32[i32]; sMeta[3] = te_32[i32];
                }
                const float gsc = (gscales != nullptr) ? __ldg(&gscales[sMeta[3]]) : 1.0f;
                if constexpr (FP16_ACC) {
                    uint32_t smh = 0u; float psc = 0.0f;
                    compute_nvfp4_prescale(gsc, smh, psc);
                    sScaleMulH2 = smh; sPostScale = psc;
                } else {
                    sScaleMulH2 = 0x5C005C00u; sPostScale = gsc;
                }
            }
        }
        __syncthreads();
        const int32_t wi = sMeta[0];
        if (wi >= total_work) break;
        const int32_t ti = wi / n_chunks128, c128 = wi - ti * n_chunks128;
        const int32_t mBase = sMeta[1], mLen = sMeta[2], expert = sMeta[3];
        const uint4* wExp = w13_u4 + static_cast<size_t>(expert) * exp_w_u4;
        const uint2* sExp = s13_u2 + static_cast<size_t>(expert) * exp_s_u2;
        const int32_t bGlobSt = (bStripe < 2) ? (c128 * 2 + bStripe) : (n_stripes_half + c128 * 2 + (bStripe - 2));
        const int32_t sGlobSt = (sStripe < 2) ? (c128 * 2 + sStripe) : (n_stripes_half + c128 * 2 + (sStripe - 2));
        const int32_t aRow0 = (ldRowA0 < mLen) ? (__ldg(&sorted_tasks[mBase + ldRowA0]) / top_k) : -1;
        const __half* aPtr0 = (aRow0 >= 0) ? (x_fp16 + static_cast<size_t>(aRow0) * hidden_size) : nullptr;
        const int active_wm = (mLen > 32) ? 4 : 2;

        *reinterpret_cast<uint4*>(&smem.p.sA[0][ldRowA0][ldSwizA * 8]) =
            aPtr0 ? __ldg(reinterpret_cast<const uint4*>(aPtr0 + ldColC * 8)) : make_uint4(0u, 0u, 0u, 0u);
        smem.p.sB[0][bKh][bStripe][bLane] = ldcs_u4(wExp + (static_cast<size_t>(bKh) * n_stripes_tot + bGlobSt) * 32 + bLane);
        if (tid < 64) smem.p.sS[0][sKh][sStripe][sCol] = ldcs_u2(sExp + (static_cast<size_t>(sKh) * n_stripes_tot + sGlobSt) * 8 + sCol);
        __syncthreads();

        float accF[FP16_ACC ? 1 : 4][4][4];
        uint32_t accH[FP16_ACC ? 4 : 1][4][2];
        if constexpr (FP16_ACC) zero_arr3(accH); else zero_arr3(accF);

        int stage = 0;
#pragma unroll 1
        for (int32_t k32 = 0; k32 < num_k32; ++k32) {
            const bool hasNext = (k32 + 1 < num_k32);
            const int nxt = stage ^ 1;
            const int32_t kNext = (k32 + 1) << 5, kgNext = (k32 + 1) << 1;
            uint4 pB, pA0 = make_uint4(0u, 0u, 0u, 0u);
            uint2 pS;
            if (hasNext) {
                pB = ldcs_u4(wExp + (static_cast<size_t>(kgNext + bKh) * n_stripes_tot + bGlobSt) * 32 + bLane);
                if (tid < 64) pS = ldcs_u2(sExp + (static_cast<size_t>(kgNext + sKh) * n_stripes_tot + sGlobSt) * 8 + sCol);
                if (aPtr0) pA0 = __ldg(reinterpret_cast<const uint4*>(aPtr0 + kNext + ldColC * 8));
            }

#pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                const uint2 vW = reinterpret_cast<const uint2*>(&smem.p.sB[stage][kh][st][lane])[halfSt];
                const uint32_t scW = reinterpret_cast<const uint32_t*>(&smem.p.sS[stage][kh][st][tcCol])[halfSt];
                const uint32_t qW[2] = {vW.x, vW.y};
                const uint32_t pW[2] = {__byte_perm(scW, 0u, 0x4140u), __byte_perm(scW, 0u, 0x4342u)};
                uint32_t bLo[4], bHi[4];
                const uint32_t scMul = FP16_ACC ? sScaleMulH2 : 0x5C005C00u;
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    nvfp4_decode_16cols(qW[j], pW[j], scMul, bLo[j * 2], bHi[j * 2], bLo[j * 2 + 1], bHi[j * 2 + 1]);
                }
#pragma unroll
                for (int wm = 0; wm < 4; ++wm) {
                    if (wm < active_wm) {
                        const int row = wm * 16 + rA;
                        const int chunk = (kh * 2 + cABit) ^ ((row >> 1) & 3);
                        uint32_t a0, a1, a2, a3;
                        ldsm_x4(a0, a1, a2, a3, &smem.p.sA[stage][row][chunk * 8]);
#pragma unroll
                        for (int wn = 0; wn < 4; ++wn) {
                            if constexpr (FP16_ACC) {
                                mma1688_f16(accH[wm][wn][0], accH[wm][wn][1], a0, a1, bLo[wn]);
                                mma1688_f16(accH[wm][wn][0], accH[wm][wn][1], a2, a3, bHi[wn]);
                            } else {
                                mma1688_f32(accF[wm][wn][0], accF[wm][wn][1], accF[wm][wn][2], accF[wm][wn][3], a0, a1, bLo[wn]);
                                mma1688_f32(accF[wm][wn][0], accF[wm][wn][1], accF[wm][wn][2], accF[wm][wn][3], a2, a3, bHi[wn]);
                            }
                        }
                    }
                }
            }
            if (hasNext) {
                smem.p.sB[nxt][bKh][bStripe][bLane] = pB;
                if (tid < 64) smem.p.sS[nxt][sKh][sStripe][sCol] = pS;
                *reinterpret_cast<uint4*>(&smem.p.sA[nxt][ldRowA0][ldSwizA * 8]) = pA0;
                __syncthreads();
                stage = nxt;
            }
        }
        __syncthreads();

        const float postScale = sPostScale;
        if (warpM2 == 1) {
#pragma unroll
            for (int wm = 0; wm < 4; ++wm) {
                if (wm < active_wm) {
                    const int r0 = wm * 16 + gRow, r1 = r0 + 8;
#pragma unroll
                    for (int wn = 0; wn < 4; ++wn) {
                        const int col = warpN4 * 32 + wn * 8 + gPair;
                        if constexpr (FP16_ACC) {
                            *reinterpret_cast<uint32_t*>(&smem.sUp[r0][col]) = accH[wm][wn][0];
                            *reinterpret_cast<uint32_t*>(&smem.sUp[r1][col]) = accH[wm][wn][1];
                        } else {
                            *reinterpret_cast<__half2*>(&smem.sUp[r0][col]) = __floats2half2_rn(accF[wm][wn][0] * postScale, accF[wm][wn][1] * postScale);
                            *reinterpret_cast<__half2*>(&smem.sUp[r1][col]) = __floats2half2_rn(accF[wm][wn][2] * postScale, accF[wm][wn][3] * postScale);
                        }
                    }
                }
            }
        }
        __syncthreads();

        if (warpM2 == 0) {
            const int32_t colBase = c128 * 128 + warpN4 * 32;
#pragma unroll
            for (int wm = 0; wm < 4; ++wm) {
                if (wm < active_wm) {
#pragma unroll
                    for (int sub = 0; sub < 2; ++sub) {
                        const int r = wm * 16 + gRow + sub * 8;
                        if (r < mLen) {
#pragma unroll
                            for (int wn = 0; wn < 4; ++wn) {
                                const int lc = warpN4 * 32 + wn * 8 + gPair;
                                const int32_t col = colBase + wn * 8 + gPair;
                                const float2 u = __half22float2(*reinterpret_cast<const __half2*>(&smem.sUp[r][lc]));
                                float gx, gy, ux = u.x, uy = u.y;
                                if constexpr (FP16_ACC) {
                                    const float2 g = __half22float2(u32_to_half2(accH[wm][wn][sub]));
                                    gx = g.x * postScale; gy = g.y * postScale; ux *= postScale; uy *= postScale;
                                } else {
                                    gx = accF[wm][wn][sub * 2 + 0] * postScale; gy = accF[wm][wn][sub * 2 + 1] * postScale;
                                }
                                *reinterpret_cast<__half2*>(&out_act_sorted[static_cast<size_t>(mBase + r) * inter_size + col]) =
                                    __floats2half2_rn(ptx_swiglu_f32(gx, ux), ptx_swiglu_f32(gy, uy));
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
}

// =========================================================================
// Stage 3A (quant_kind == 0, NVFP4): Fused Down BM=64, L2-banded, red.add.f16x2
//   SMEM = 30,212 B (29.50 KiB <= 32 KiB -> 2 CTAs/SM), 0 B LMEM + 0 B STACK.
// =========================================================================
template <bool FP16_ACC>
__global__ __launch_bounds__(kThreads256, 2)
void moe_nvfp4_down_bm64_kernel(
    const __half* __restrict__ act_sorted,
    const uint4* __restrict__ w2_u4, const uint2* __restrict__ s2_u2,
    const float* __restrict__ gscales,
    __half* __restrict__ out_with_shared,
    const int32_t* __restrict__ sorted_tasks,
    const int32_t* __restrict__ te_64, const int32_t* __restrict__ ts_64, const int32_t* __restrict__ tl_64,
    const int32_t* __restrict__ num_blocks_quad,
    int32_t* __restrict__ work_counter,
    const float* __restrict__ topk_weights,
    int32_t hidden_size, int32_t inter_size, int32_t top_k, int32_t band_width) {
    const int32_t total_tiles = num_blocks_quad[4], num_n_tiles = hidden_size >> 7;
    if (total_tiles <= 0 || num_n_tiles <= 0) return;
    const int32_t eff_band = (band_width > 0 && band_width < num_n_tiles) ? band_width : num_n_tiles;
    const int32_t num_bands = (num_n_tiles + eff_band - 1) / eff_band;
    const int32_t total_work = num_bands * total_tiles;

    __shared__ __align__(16) __half sA[64][128];
    __shared__ __align__(16) uint4 sB[2][4][2][32];
    __shared__ __align__(16) uint2 sS[2][4][2][8];
    __shared__ __align__(16) uint32_t sEpi[2][8][64];
    __shared__ float sScore[64];
    __shared__ int32_t sTokRow[64];
    __shared__ int32_t sWorkIdx;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31;
    const int warpM = warp >> 2, warpN = warp & 3;
    const int st = warpN >> 1, halfSt = warpN & 1;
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
        uint32_t scMul = 0x5C005C00u;
        float bScale = gsc;
        if constexpr (FP16_ACC) {
            compute_nvfp4_prescale(gsc, scMul, bScale);
        }

        if (tid < 64) {
            if (tid < curM) {
                const int32_t task_id = sorted_tasks[curBase + tid];
                sTokRow[tid] = task_id / top_k;
                sScore[tid] = __ldg(&topk_weights[task_id]) * bScale;
            } else {
                sTokRow[tid] = -1; sScore[tid] = 0.0f;
            }
        }
        const bool resident_k = (inter_size == 128);
        if (resident_k) load_sa_down128(act_sorted, sA, curBase, curM, inter_size, 0, tid);

        for (int32_t nTile = nBegin; nTile < nStop; ++nTile) {
            float totF[2][4][4];
            uint32_t totH[2][4][2];
            if constexpr (FP16_ACC) zero_arr3(totH); else zero_arr3(totF);

            for (int32_t k_blk = 0; k_blk < inter_size; k_blk += 128) {
                if (!resident_k) load_sa_down128(act_sorted, sA, curBase, curM, inter_size, k_blk, tid);
                const int32_t kg_base = k_blk >> 4;
                sB[0][bKh][bSt][bLane] = ldcs_u4(wExp + (static_cast<size_t>(kg_base + bKh) * n_stripes + nTile * 2 + bSt) * 32 + bLane);
                if (loadS) sS[0][sKh][sSt][sCol] = ldcs_u2(sExp + (static_cast<size_t>(kg_base + sKh) * n_stripes + nTile * 2 + sSt) * 8 + sCol);
                __syncthreads();

                int stage = 0;
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    if (ks == 0) {
                        const uint4 pB = ldcs_u4(wExp + (static_cast<size_t>(kg_base + 4 + bKh) * n_stripes + nTile * 2 + bSt) * 32 + bLane);
                        uint2 pS = make_uint2(0u, 0u);
                        if (loadS) pS = ldcs_u2(sExp + (static_cast<size_t>(kg_base + 4 + sKh) * n_stripes + nTile * 2 + sSt) * 8 + sCol);
                        sB[1][bKh][bSt][bLane] = pB;
                        if (loadS) sS[1][sKh][sSt][sCol] = pS;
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
                        const uint2 vB = reinterpret_cast<const uint2*>(&sB[stage][kh][st][lane])[halfSt];
                        const uint32_t scW = reinterpret_cast<const uint32_t*>(&sS[stage][kh][st][tcCol])[halfSt];
                        const uint32_t qW[2] = {vB.x, vB.y};
                        const uint32_t pW[2] = {__byte_perm(scW, 0u, 0x4140u), __byte_perm(scW, 0u, 0x4342u)};
#pragma unroll
                        for (int j = 0; j < 2; ++j) {
                            uint32_t b0_lo, b0_hi, b1_lo, b1_hi;
                            nvfp4_decode_16cols(qW[j], pW[j], scMul, b0_lo, b0_hi, b1_lo, b1_hi);
                            const int n0 = j * 2, n1 = j * 2 + 1;
#pragma unroll
                            for (int wm = 0; wm < 2; ++wm) {
                                if constexpr (FP16_ACC) {
                                    mma1688_f16(totH[wm][n0][0], totH[wm][n0][1], aF[wm][0], aF[wm][1], b0_lo);
                                    mma1688_f16(totH[wm][n0][0], totH[wm][n0][1], aF[wm][2], aF[wm][3], b0_hi);
                                    mma1688_f16(totH[wm][n1][0], totH[wm][n1][1], aF[wm][0], aF[wm][1], b1_lo);
                                    mma1688_f16(totH[wm][n1][0], totH[wm][n1][1], aF[wm][2], aF[wm][3], b1_hi);
                                } else {
                                    mma1688_f32(totF[wm][n0][0], totF[wm][n0][1], totF[wm][n0][2], totF[wm][n0][3], aF[wm][0], aF[wm][1], b0_lo);
                                    mma1688_f32(totF[wm][n0][0], totF[wm][n0][1], totF[wm][n0][2], totF[wm][n0][3], aF[wm][2], aF[wm][3], b0_hi);
                                    mma1688_f32(totF[wm][n1][0], totF[wm][n1][1], totF[wm][n1][2], totF[wm][n1][3], aF[wm][0], aF[wm][1], b1_lo);
                                    mma1688_f32(totF[wm][n1][0], totF[wm][n1][1], totF[wm][n1][2], totF[wm][n1][3], aF[wm][2], aF[wm][3], b1_hi);
                                }
                            }
                        }
                    }
                    if (ks == 0) { __syncthreads(); stage = 1; }
                }
                if (!resident_k) __syncthreads();
            }

            down_epilogue_red_add_f16x2<FP16_ACC>(
                totF, totH, sEpi, sScore, sTokRow, out_with_shared,
                hidden_size, nTile * 128, curM, warpM, warpN, lane, gRow, gCol2);
            __syncthreads();
        }
        __syncthreads();
    }
}

// =========================================================================
// Stage 2B & 3B (quant_kind == 1, FP8_E4M3_BLOCK_128):
//   GateUp BM=64 x BN=64 (warpM2=0 Gate / warpM2=1 Up): <= 64 accum regs, 17.0 KiB SMEM -> 2 CTAs/SM!
//   Down   BM=64 x BN=128 (L2-banded): <= 64 accum regs, 25.0 KiB SMEM -> 2 CTAs/SM, 0 B LMEM!
// =========================================================================
template <bool FP16_ACC>
__global__ __launch_bounds__(kThreads256, 2)
void moe_fp8_gateup_bm64_kernel(
    const __half* __restrict__ x_fp16,
    const uint8_t* __restrict__ w13_fp8, const float* __restrict__ s13_f32,
    const float* __restrict__ gscales,
    __half* __restrict__ out_act_sorted,
    const int32_t* __restrict__ sorted_tasks,
    const int32_t* __restrict__ te_64, const int32_t* __restrict__ ts_64, const int32_t* __restrict__ tl_64,
    const int32_t* __restrict__ num_blocks_quad,
    int32_t* __restrict__ work_counter,
    int32_t hidden_size, int32_t inter_size, int32_t top_k) {
    const int32_t total_tiles = num_blocks_quad[4], n_chunks64 = inter_size >> 6;
    if (total_tiles <= 0 || n_chunks64 <= 0) return;

    __shared__ __align__(16) union {
        struct { __half sA[2][64][32]; uint8_t sB[2][2][64][36]; } p;  // 17,408 B (17.0 KiB)
        __half sUp[64][64];                                            //  8,192 B
    } smem;
    __shared__ int32_t sMeta[4];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31;
    const int warpM2 = warp >> 2, warpN4 = warp & 3;  // 16 cols/warp (2x m16n8)
    const int ldRowA0 = tid >> 2, ldColC = tid & 3, ldSwizA = ldColC ^ ((ldRowA0 >> 1) & 3);
    const int bGu = tid >> 7, bRow = (tid >> 1) & 63, bHalf = tid & 1;
    const int rA = lane & 15, cABit = lane >> 4, tcCol = lane >> 2, tcRow = (lane & 3) * 2;
    const int gRow = lane >> 2, gPair = 2 * (lane & 3);

    const int32_t num_k128 = hidden_size >> 7;
    const int32_t n_chunks128 = inter_size >> 7;
    const size_t exp_w_bytes = static_cast<size_t>(inter_size * 2) * hidden_size;
    const size_t exp_s_elems = static_cast<size_t>(n_chunks128 * 2) * num_k128;
    const int32_t total_work = total_tiles * n_chunks64;

    while (true) {
        if (tid == 0) {
            const int32_t wi = atomicAdd(work_counter, 1);
            sMeta[0] = wi;
            if (wi < total_work) {
                const int32_t ti = wi / n_chunks64;
                sMeta[1] = ts_64[ti]; sMeta[2] = tl_64[ti]; sMeta[3] = te_64[ti];
            }
        }
        __syncthreads();
        const int32_t wi = sMeta[0];
        if (wi >= total_work) break;
        const int32_t ti = wi / n_chunks64, c64 = wi - ti * n_chunks64;
        const int32_t mBase = sMeta[1], mLen = sMeta[2], expert = sMeta[3];

        const uint8_t* wExp = w13_fp8 + static_cast<size_t>(expert) * exp_w_bytes;
        const float* sExp = s13_f32 + static_cast<size_t>(expert) * exp_s_elems;
        const uint8_t* wMyLoad = wExp + static_cast<size_t>(bGu * inter_size + c64 * 64 + bRow) * hidden_size;
        const float* sMyRow = sExp + static_cast<size_t>(warpM2 * n_chunks128 + (c64 >> 1)) * num_k128;

        const int32_t aRow0 = (ldRowA0 < mLen) ? (__ldg(&sorted_tasks[mBase + ldRowA0]) / top_k) : -1;
        const __half* aPtr0 = (aRow0 >= 0) ? (x_fp16 + static_cast<size_t>(aRow0) * hidden_size) : nullptr;
        const int active_wm = (mLen > 32) ? 4 : 2;

        float totF[4][2][4];
        zero_arr3(totF);

        for (int32_t kb = 0; kb < num_k128; ++kb) {
            const float blkScale = __ldg(&sMyRow[kb]) * 128.0f;
            float blkF[FP16_ACC ? 1 : 4][2][4];
            uint32_t blkH[FP16_ACC ? 4 : 1][2][2];
            if constexpr (FP16_ACC) zero_arr3(blkH); else zero_arr3(blkF);

            for (int ks32 = 0; ks32 < 4; ++ks32) {
                const int32_t k0 = kb * 128 + ks32 * 32;
                const int stg = ks32 & 1;
                *reinterpret_cast<uint4*>(&smem.p.sA[stg][ldRowA0][ldSwizA * 8]) =
                    aPtr0 ? __ldg(reinterpret_cast<const uint4*>(aPtr0 + k0 + ldColC * 8)) : make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&smem.p.sB[stg][bGu][bRow][bHalf * 16]) = ldcs_u4(wMyLoad + k0 + bHalf * 16);
                __syncthreads();

#pragma unroll
                for (int kh = 0; kh < 2; ++kh) {
                    const int k_off = kh * 16;
                    uint32_t bLo[2], bHi[2];
#pragma unroll
                    for (int wn = 0; wn < 2; ++wn) {
                        const int n_row = warpN4 * 16 + wn * 8 + tcCol;
                        bLo[wn] = decode_fp8_pair_div128(*reinterpret_cast<const uint16_t*>(&smem.p.sB[stg][warpM2][n_row][k_off + tcRow]));
                        bHi[wn] = decode_fp8_pair_div128(*reinterpret_cast<const uint16_t*>(&smem.p.sB[stg][warpM2][n_row][k_off + 8 + tcRow]));
                    }
#pragma unroll
                    for (int wm = 0; wm < 4; ++wm) {
                        if (wm < active_wm) {
                            const int row = wm * 16 + rA;
                            const int chunk = (kh * 2 + cABit) ^ ((row >> 1) & 3);
                            uint32_t a0, a1, a2, a3;
                            ldsm_x4(a0, a1, a2, a3, &smem.p.sA[stg][row][chunk * 8]);
#pragma unroll
                            for (int wn = 0; wn < 2; ++wn) {
                                if constexpr (FP16_ACC) {
                                    mma1688_f16(blkH[wm][wn][0], blkH[wm][wn][1], a0, a1, bLo[wn]);
                                    mma1688_f16(blkH[wm][wn][0], blkH[wm][wn][1], a2, a3, bHi[wn]);
                                } else {
                                    mma1688_f32(blkF[wm][wn][0], blkF[wm][wn][1], blkF[wm][wn][2], blkF[wm][wn][3], a0, a1, bLo[wn]);
                                    mma1688_f32(blkF[wm][wn][0], blkF[wm][wn][1], blkF[wm][wn][2], blkF[wm][wn][3], a2, a3, bHi[wn]);
                                }
                            }
                        }
                    }
                }
                __syncthreads();
            }

            flush_fp8_blk_to_tot<FP16_ACC, 4, 2>(totF, blkF, blkH, blkScale, active_wm);
        }
        __syncthreads();

        const float gsc = (gscales != nullptr) ? __ldg(&gscales[expert]) : 1.0f;
        if (warpM2 == 1) {
#pragma unroll
            for (int wm = 0; wm < 4; ++wm) {
                if (wm < active_wm) {
                    const int r0 = wm * 16 + gRow, r1 = r0 + 8;
#pragma unroll
                    for (int wn = 0; wn < 2; ++wn) {
                        const int col = warpN4 * 16 + wn * 8 + gPair;
                        *reinterpret_cast<__half2*>(&smem.sUp[r0][col]) = __floats2half2_rn(totF[wm][wn][0] * gsc, totF[wm][wn][1] * gsc);
                        *reinterpret_cast<__half2*>(&smem.sUp[r1][col]) = __floats2half2_rn(totF[wm][wn][2] * gsc, totF[wm][wn][3] * gsc);
                    }
                }
            }
        }
        __syncthreads();

        if (warpM2 == 0) {
            const int32_t colBase = c64 * 64 + warpN4 * 16;
#pragma unroll
            for (int wm = 0; wm < 4; ++wm) {
                if (wm < active_wm) {
#pragma unroll
                    for (int sub = 0; sub < 2; ++sub) {
                        const int r = wm * 16 + gRow + sub * 8;
                        if (r < mLen) {
#pragma unroll
                            for (int wn = 0; wn < 2; ++wn) {
                                const int lc = warpN4 * 16 + wn * 8 + gPair;
                                const int32_t col = colBase + wn * 8 + gPair;
                                const float2 u = __half22float2(*reinterpret_cast<const __half2*>(&smem.sUp[r][lc]));
                                *reinterpret_cast<__half2*>(&out_act_sorted[static_cast<size_t>(mBase + r) * inter_size + col]) =
                                    __floats2half2_rn(ptx_swiglu_f32(totF[wm][wn][sub * 2 + 0] * gsc, u.x),
                                                      ptx_swiglu_f32(totF[wm][wn][sub * 2 + 1] * gsc, u.y));
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
}

template <bool FP16_ACC>
__global__ __launch_bounds__(kThreads256, FP16_ACC ? 2 : 1)
void moe_fp8_down_bm64_kernel(
    const __half* __restrict__ act_sorted,
    const uint8_t* __restrict__ w2_fp8, const float* __restrict__ s2_f32,
    const float* __restrict__ gscales,
    __half* __restrict__ out_with_shared,
    const int32_t* __restrict__ sorted_tasks,
    const int32_t* __restrict__ te_64, const int32_t* __restrict__ ts_64, const int32_t* __restrict__ tl_64,
    const int32_t* __restrict__ num_blocks_quad,
    int32_t* __restrict__ work_counter,
    const float* __restrict__ topk_weights,
    int32_t hidden_size, int32_t inter_size, int32_t top_k, int32_t band_width) {
    const int32_t total_tiles = num_blocks_quad[4], num_n_tiles = hidden_size >> 7;
    if (total_tiles <= 0 || num_n_tiles <= 0) return;
    const int32_t eff_band = (band_width > 0 && band_width < num_n_tiles) ? band_width : num_n_tiles;
    const int32_t num_bands = (num_n_tiles + eff_band - 1) / eff_band;
    const int32_t total_work = num_bands * total_tiles;

    __shared__ __align__(16) __half sA[64][128];
    __shared__ __align__(16) uint8_t sB[128][36];
    __shared__ __align__(16) uint32_t sEpi[2][8][64];
    __shared__ float sScore[64];
    __shared__ int32_t sTokRow[64];
    __shared__ int32_t sWorkIdx;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31;
    const int warpM = warp >> 2, warpN = warp & 3;
    const int rA = lane & 15, cABit = lane >> 4, tcCol = lane >> 2, tcRow = (lane & 3) * 2;
    const int gRow = lane >> 2, gCol2 = lane & 3, bRow = tid >> 1, bHalf = tid & 1;

    const int32_t num_k128 = inter_size >> 7;
    const size_t exp_w_bytes = static_cast<size_t>(hidden_size) * inter_size;
    const size_t exp_s_elems = static_cast<size_t>(num_n_tiles) * num_k128;

    while (true) {
        if (tid == 0) sWorkIdx = atomicAdd(work_counter, 1);
        __syncthreads();
        const int32_t wi = sWorkIdx;
        if (wi >= total_work) break;
        const int32_t band = wi / total_tiles, tile_idx = wi - band * total_tiles;
        const int32_t nBegin = band * eff_band, nStop = min(num_n_tiles, nBegin + eff_band);
        const int32_t expert = te_64[tile_idx], curBase = ts_64[tile_idx], curM = tl_64[tile_idx];
        const uint8_t* wExp = w2_fp8 + static_cast<size_t>(expert) * exp_w_bytes;
        const float* sExp = s2_f32 + static_cast<size_t>(expert) * exp_s_elems;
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
        __syncthreads();

        for (int32_t nTile = nBegin; nTile < nStop; ++nTile) {
            const uint8_t* wTile = wExp + static_cast<size_t>(nTile * 128) * inter_size;
            float totF[2][4][4];
            uint32_t dummyH[2][4][2] = {};
            zero_arr3(totF);

            for (int32_t kb = 0; kb < num_k128; ++kb) {
                if (!resident_k) {
                    load_sa_down128(act_sorted, sA, curBase, curM, inter_size, kb * 128, tid);
                    __syncthreads();
                }
                const float blkScale = __ldg(&sExp[static_cast<size_t>(nTile) * num_k128 + kb]) * 128.0f;
                float blkF[FP16_ACC ? 1 : 2][4][4];
                uint32_t blkH[FP16_ACC ? 2 : 1][4][2];
                if constexpr (FP16_ACC) zero_arr3(blkH); else zero_arr3(blkF);

                for (int ks32 = 0; ks32 < 4; ++ks32) {
                    const int32_t k0 = kb * 128 + ks32 * 32;
                    *reinterpret_cast<uint4*>(&sB[bRow][bHalf * 16]) =
                        ldcs_u4(wTile + static_cast<size_t>(bRow) * inter_size + k0 + bHalf * 16);
                    __syncthreads();

#pragma unroll
                    for (int kh = 0; kh < 2; ++kh) {
                        uint32_t aF[2][4];
#pragma unroll
                        for (int wm = 0; wm < 2; ++wm) {
                            const int row = warpM * 32 + wm * 16 + rA;
                            const int cRaw = ks32 * 4 + kh * 2 + cABit;
                            const int cChunk = (cRaw & 8) | ((cRaw & 7) ^ (row & 7));
                            ldsm_x4(aF[wm][0], aF[wm][1], aF[wm][2], aF[wm][3], &sA[row][cChunk * 8]);
                        }
                        const int k_off = kh * 16;
#pragma unroll
                        for (int wn = 0; wn < 4; ++wn) {
                            const int n_row = warpN * 32 + wn * 8 + tcCol;
                            const uint32_t bLo = decode_fp8_pair_div128(*reinterpret_cast<const uint16_t*>(&sB[n_row][k_off + tcRow]));
                            const uint32_t bHi = decode_fp8_pair_div128(*reinterpret_cast<const uint16_t*>(&sB[n_row][k_off + 8 + tcRow]));
#pragma unroll
                            for (int wm = 0; wm < 2; ++wm) {
                                if constexpr (FP16_ACC) {
                                    mma1688_f16(blkH[wm][wn][0], blkH[wm][wn][1], aF[wm][0], aF[wm][1], bLo);
                                    mma1688_f16(blkH[wm][wn][0], blkH[wm][wn][1], aF[wm][2], aF[wm][3], bHi);
                                } else {
                                    mma1688_f32(blkF[wm][wn][0], blkF[wm][wn][1], blkF[wm][wn][2], blkF[wm][wn][3], aF[wm][0], aF[wm][1], bLo);
                                    mma1688_f32(blkF[wm][wn][0], blkF[wm][wn][1], blkF[wm][wn][2], blkF[wm][wn][3], aF[wm][2], aF[wm][3], bHi);
                                }
                            }
                        }
                    }
                    __syncthreads();
                }

                flush_fp8_blk_to_tot<FP16_ACC, 2, 4>(totF, blkF, blkH, blkScale, 2);
            }

            down_epilogue_red_add_f16x2<false>(
                totF, dummyH, sEpi, sScore, sTokRow, out_with_shared,
                hidden_size, nTile * 128, curM, warpM, warpN, lane, gRow, gCol2);
            __syncthreads();
        }
        __syncthreads();
    }
}

void ensure_smem_carveout_once(int dev, cudaStream_t cu_stream) {
    const int slot = dev & 63;
    if (g_carveout_set[slot] != 0) return;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(cu_stream, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) return;
#define SM75_CARVE100(K) cudaFuncSetAttribute(K, cudaFuncAttributePreferredSharedMemoryCarveout, 100)
    SM75_CARVE100(moe_nvfp4_gateup_bm128_kernel<false>); SM75_CARVE100(moe_nvfp4_gateup_bm128_kernel<true>);
    SM75_CARVE100(moe_nvfp4_gateup_tail64_32_kernel<false>); SM75_CARVE100(moe_nvfp4_gateup_tail64_32_kernel<true>);
    SM75_CARVE100(moe_nvfp4_down_bm64_kernel<false>); SM75_CARVE100(moe_nvfp4_down_bm64_kernel<true>);
    SM75_CARVE100(moe_fp8_gateup_bm64_kernel<false>); SM75_CARVE100(moe_fp8_gateup_bm64_kernel<true>);
    SM75_CARVE100(moe_fp8_down_bm64_kernel<false>); SM75_CARVE100(moe_fp8_down_bm64_kernel<true>);
#undef SM75_CARVE100
    (void)cudaGetLastError();
    g_carveout_set[slot] = 1;
}

struct MoePrefillWs {
    int32_t *counts, *starts, *cursors, *te_big, *ts_big, *tl_big, *te_32, *ts_32, *tl_32, *te_64, *ts_64, *tl_64, *sorted, *quad, *work;
    __half* act;
    int32_t total_tasks, max_big, max_32, max_64;
    unsigned int persist_grid;
};

Sm75Status prepare_moe_prefill_ws(
    void* workspace, size_t ws_bytes, int32_t num_tokens, int32_t hidden_size, int32_t inter_size,
    int32_t E, int32_t top_k, int32_t quant_kind, int32_t accum_mode, cudaStream_t cu_stream, MoePrefillWs& w) {
    if (num_tokens < 0 || hidden_size <= 0 || inter_size <= 0 || E <= 0 || top_k <= 0 || top_k > 32) return SM75_ERR_INVALID_ARG;
    if ((quant_kind != 0 && quant_kind != 1) || (accum_mode != 0 && accum_mode != 1)) return SM75_ERR_UNSUPPORTED;
    if (E > kMaxLocalExperts || (hidden_size & 127) != 0 || (inter_size & 127) != 0) return SM75_ERR_UNSUPPORTED;
    if (num_tokens == 0) return SM75_OK;
    if (!workspace) return SM75_ERR_INVALID_ARG;
    const int64_t total_tasks_64 = static_cast<int64_t>(num_tokens) * top_k;
    if (total_tasks_64 > 2147483647LL) return SM75_ERR_UNSUPPORTED;
    w.total_tasks = static_cast<int32_t>(total_tasks_64);
    w.max_big = (w.total_tasks + E * 63 + 63) / 64 + E; w.max_32 = E; w.max_64 = (w.total_tasks + 63) / 64 + E + 64;
    uint8_t* ws = static_cast<uint8_t*>(workspace);
    size_t off = 0;
    auto bump = [&](size_t bytes) -> void* { void* p = ws + off; off += align_up_256(bytes); return p; };
    const size_t sz_e = static_cast<size_t>(E) * 4u, sz_big = static_cast<size_t>(w.max_big) * 4u;
    const size_t sz_32 = static_cast<size_t>(w.max_32) * 4u, sz_64 = static_cast<size_t>(w.max_64) * 4u;
    w.counts = static_cast<int32_t*>(bump(sz_e)); w.starts = static_cast<int32_t*>(bump(sz_e)); w.cursors = static_cast<int32_t*>(bump(sz_e));
    w.te_big = static_cast<int32_t*>(bump(sz_big)); w.ts_big = static_cast<int32_t*>(bump(sz_big)); w.tl_big = static_cast<int32_t*>(bump(sz_big));
    w.te_32  = static_cast<int32_t*>(bump(sz_32)); w.ts_32  = static_cast<int32_t*>(bump(sz_32)); w.tl_32  = static_cast<int32_t*>(bump(sz_32));
    w.te_64  = static_cast<int32_t*>(bump(sz_64)); w.ts_64  = static_cast<int32_t*>(bump(sz_64)); w.tl_64  = static_cast<int32_t*>(bump(sz_64));
    w.sorted = static_cast<int32_t*>(bump(static_cast<size_t>(w.total_tasks) * 4u));
    w.quad = static_cast<int32_t*>(bump(32u)); w.work = static_cast<int32_t*>(bump(256u));
    w.act  = static_cast<__half*>(bump(static_cast<size_t>(w.total_tasks) * inter_size * 2u));
    if (ws_bytes < off) return SM75_ERR_INVALID_ARG;
    int dev = 0;
    const int32_t sm_count = resolve_sm_count_cached(cu_stream, &dev);
    ensure_smem_carveout_once(dev, cu_stream);
    w.persist_grid = static_cast<unsigned int>(sm_count * 2);
    return SM75_OK;
}

template <bool ACC>
void launch_gateup_stage(
    const __half* x_ptr, const void* w13_p, const void* w13_s, const float* w13_gs,
    const MoePrefillWs& w, int32_t H, int32_t I, int32_t K, int32_t qk, cudaStream_t s) {
    if (qk == 0) {
        const uint4* w13_u4 = static_cast<const uint4*>(w13_p);
        const uint2* s13_u2 = static_cast<const uint2*>(w13_s);
        moe_nvfp4_gateup_bm128_kernel<ACC><<<w.persist_grid, kThreads256, 0, s>>>(x_ptr, w13_u4, s13_u2, w13_gs, w.act, w.sorted, w.te_big, w.ts_big, w.tl_big, w.quad, w.work + 0, H, I, K);
        moe_nvfp4_gateup_tail64_32_kernel<ACC><<<w.persist_grid, kThreads256, 0, s>>>(x_ptr, w13_u4, s13_u2, w13_gs, w.act, w.sorted, w.te_big, w.ts_big, w.tl_big, w.te_32, w.ts_32, w.tl_32, w.quad, w.work + 1, H, I, K);
    } else {
        moe_fp8_gateup_bm64_kernel<ACC><<<w.persist_grid, kThreads256, 0, s>>>(x_ptr, static_cast<const uint8_t*>(w13_p), static_cast<const float*>(w13_s), w13_gs, w.act, w.sorted, w.te_64, w.ts_64, w.tl_64, w.quad, w.work + 0, H, I, K);
    }
}

template <bool ACC>
void launch_down_stage(
    const float* tw, const void* w2_p, const void* w2_s, const float* w2_gs, __half* out_p,
    const MoePrefillWs& w, int32_t H, int32_t I, int32_t K, int32_t qk, int32_t band, cudaStream_t s) {
    if (qk == 0)
        moe_nvfp4_down_bm64_kernel<ACC><<<w.persist_grid, kThreads256, 0, s>>>(w.act, static_cast<const uint4*>(w2_p), static_cast<const uint2*>(w2_s), w2_gs, out_p, w.sorted, w.te_64, w.ts_64, w.tl_64, w.quad, w.work + 2, tw, H, I, K, band);
    else
        moe_fp8_down_bm64_kernel<ACC><<<w.persist_grid, kThreads256, 0, s>>>(w.act, static_cast<const uint8_t*>(w2_p), static_cast<const float*>(w2_s), w2_gs, out_p, w.sorted, w.te_64, w.ts_64, w.tl_64, w.quad, w.work + 2, tw, H, I, K, band);
}

}  // namespace

extern "C" Sm75Status sm75_moe_prefill_fused_gateup_sm75(
    const void* x_fp16, const int32_t* topk_ids, const void* w13_packed, const void* w13_scales,
    const float* w13_gscales, void* workspace, size_t ws_bytes, int32_t num_tokens,
    int32_t hidden_size, int32_t inter_size, int32_t num_experts_local, int32_t expert_offset,
    int32_t top_k, int32_t quant_kind, int32_t accum_mode, Sm75Stream stream) {
    if (expert_offset < 0) return SM75_ERR_INVALID_ARG;
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    MoePrefillWs w{};
    const Sm75Status rc = prepare_moe_prefill_ws(workspace, ws_bytes, num_tokens, hidden_size, inter_size, num_experts_local, top_k, quant_kind, accum_mode, cu_stream, w);
    if (rc != SM75_OK || num_tokens == 0) return rc;
    if (!x_fp16 || !topk_ids || !w13_packed || !w13_scales || !is_aligned_16(x_fp16) || !is_aligned_16(w13_packed) || (quant_kind == 0 && !is_aligned_8(w13_scales))) return SM75_ERR_INVALID_ARG;
    if (cudaMemsetAsync(w.counts, 0, static_cast<size_t>(num_experts_local) * sizeof(int32_t), cu_stream) != cudaSuccess) return SM75_ERR_CUDA;
    const unsigned int cnt_grid = static_cast<unsigned int>(min(32, (w.total_tasks + kThreads256 - 1) / kThreads256));
    moe_prefill_count_smem_kernel<<<cnt_grid, kThreads256, 0, cu_stream>>>(topk_ids, w.counts, w.total_tasks, num_experts_local, expert_offset);
    moe_prefill_build_tiles_triple_kernel<<<1, kThreads256, 0, cu_stream>>>(w.counts, w.starts, w.cursors, w.te_big, w.ts_big, w.tl_big, w.te_32, w.ts_32, w.tl_32, w.te_64, w.ts_64, w.tl_64, w.quad, w.work, num_experts_local, w.max_big, w.max_32, w.max_64, 4);
    moe_prefill_scatter_tasks_kernel<<<static_cast<unsigned int>((w.total_tasks + kThreads256 - 1) / kThreads256), kThreads256, 0, cu_stream>>>(topk_ids, w.starts, w.cursors, w.sorted, w.total_tasks, num_experts_local, expert_offset);
    const __half* x_ptr = static_cast<const __half*>(x_fp16);
    if (accum_mode == 1) launch_gateup_stage<true>(x_ptr, w13_packed, w13_scales, w13_gscales, w, hidden_size, inter_size, top_k, quant_kind, cu_stream);
    else launch_gateup_stage<false>(x_ptr, w13_packed, w13_scales, w13_gscales, w, hidden_size, inter_size, top_k, quant_kind, cu_stream);
    return (cudaGetLastError() == cudaSuccess) ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_moe_prefill_fused_down_sm75(
    const float* topk_weights, const void* w2_packed, const void* w2_scales, const float* w2_gscales,
    void* out_with_shared_fp16, void* workspace, size_t ws_bytes, int32_t num_tokens,
    int32_t hidden_size, int32_t inter_size, int32_t num_experts_local, int32_t top_k,
    int32_t quant_kind, int32_t accum_mode, int32_t down_band_n_tiles, Sm75Stream stream) {
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    MoePrefillWs w{};
    const Sm75Status rc = prepare_moe_prefill_ws(workspace, ws_bytes, num_tokens, hidden_size, inter_size, num_experts_local, top_k, quant_kind, accum_mode, cu_stream, w);
    if (rc != SM75_OK || num_tokens == 0) return rc;
    if (!topk_weights || !w2_packed || !w2_scales || !out_with_shared_fp16 || !is_aligned_16(w2_packed) || !is_aligned_4(out_with_shared_fp16) || (quant_kind == 0 && !is_aligned_8(w2_scales))) return SM75_ERR_INVALID_ARG;
    const int32_t num_down_n_tiles = hidden_size >> 7;
    int32_t eff_band = (down_band_n_tiles > 0) ? down_band_n_tiles : 2;
    if (eff_band > num_down_n_tiles) eff_band = num_down_n_tiles;
    __half* out_ptr = static_cast<__half*>(out_with_shared_fp16);
    if (accum_mode == 1) launch_down_stage<true>(topk_weights, w2_packed, w2_scales, w2_gscales, out_ptr, w, hidden_size, inter_size, top_k, quant_kind, eff_band, cu_stream);
    else launch_down_stage<false>(topk_weights, w2_packed, w2_scales, w2_gscales, out_ptr, w, hidden_size, inter_size, top_k, quant_kind, eff_band, cu_stream);
    return (cudaGetLastError() == cudaSuccess) ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_moe_prefill_fused_sm75(
    const void* x_fp16, const int32_t* topk_ids, const float* topk_weights,
    const void* w13_packed, const void* w13_scales, const float* w13_gscales,
    const void* w2_packed, const void* w2_scales, const float* w2_gscales,
    void* out_with_shared_fp16, void* workspace, size_t ws_bytes,
    int32_t num_tokens, int32_t hidden_size, int32_t inter_size,
    int32_t num_experts_local, int32_t expert_offset, int32_t top_k,
    int32_t quant_kind, int32_t accum_mode, int32_t down_band_n_tiles, Sm75Stream stream) {
    if (num_tokens > 0 && (quant_kind == 0 || quant_kind == 1) && (accum_mode == 0 || accum_mode == 1) &&
        num_experts_local > 0 && num_experts_local <= kMaxLocalExperts && (hidden_size & 127) == 0 && (inter_size & 127) == 0 &&
        (!topk_weights || !w2_packed || !w2_scales || !out_with_shared_fp16 ||
         !is_aligned_16(w2_packed) || !is_aligned_4(out_with_shared_fp16) || (quant_kind == 0 && !is_aligned_8(w2_scales))))
        return SM75_ERR_INVALID_ARG;
    const Sm75Status rc = sm75_moe_prefill_fused_gateup_sm75(
        x_fp16, topk_ids, w13_packed, w13_scales, w13_gscales, workspace, ws_bytes,
        num_tokens, hidden_size, inter_size, num_experts_local, expert_offset, top_k, quant_kind, accum_mode, stream);
    if (rc != SM75_OK) return rc;
    return sm75_moe_prefill_fused_down_sm75(
        topk_weights, w2_packed, w2_scales, w2_gscales, out_with_shared_fp16, workspace, ws_bytes,
        num_tokens, hidden_size, inter_size, num_experts_local, top_k, quant_kind, accum_mode, down_band_n_tiles, stream);
}
