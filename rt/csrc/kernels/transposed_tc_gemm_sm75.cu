// SPDX-License-Identifier: Apache-2.0
// Pure C-ABI SM75 (Turing / Tesla T10) Zero-SMEM-Load Transposed Tensor-Core GEMM (M = 1..8):
//   1. sm75_transposed_tc_gemm_fp16_m2_8      : Transposed mma.sync.aligned.m16n8k8 (16N x 8M, FP16 -> FP32 acc)
//                                               Zero SMEM in K-loop; ld.global.cs (W) + __ldg (X); <= 3.09 KiB epilogue
//   2. sm75_transposed_tc_gemm_int8_g128_m2_8 : SM75-exclusive 130 TOPS mma.sync.aligned.m8n8k16.row.col.satfinite
//                                               Consumes single-copy b_flat [K/16, N, 16] + b_scale [K/128, N]
//                                               (bs_is_humming_layout = 0 or 1 64-col 8x8 involution), zero extra copy!
//                                               3-shuffle in-group XOR register transpose, <= 4.00 KiB epilogue SMEM.
//
// SM75 Hard Invariants:
//   - Strictly sm_75 PTX (m16n8k8 FP16 + m8n8k16 INT8), strictly 0 B LMEM + 0 B STACK
//   - Zero SMEM weight/activation staging; epilogue SMEM <= 4,096 B (4.00 KiB)
//   - 100% CUDA Graph capture/replay safe

#include "sm75_aot.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

namespace {

__host__ __forceinline__ bool is_aligned_4(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 3u) == 0u;
}

__host__ __forceinline__ bool is_aligned_16(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u;
}

__device__ __forceinline__ uint4 ldcs_u4(const uint4* ptr) {
    uint4 v;
    asm("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr));
    return v;
}

__device__ __forceinline__ int4 ldcs_i4(const int4* ptr) {
    int4 v;
    asm("ld.global.cs.v4.s32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint32_t load_s8x4_ldg_unaligned(const int8_t* ptr) {
    const uint32_t b0 = static_cast<uint32_t>(static_cast<uint8_t>(__ldg(ptr + 0)));
    const uint32_t b1 = static_cast<uint32_t>(static_cast<uint8_t>(__ldg(ptr + 1)));
    const uint32_t b2 = static_cast<uint32_t>(static_cast<uint8_t>(__ldg(ptr + 2)));
    const uint32_t b3 = static_cast<uint32_t>(static_cast<uint8_t>(__ldg(ptr + 3)));
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

__device__ __forceinline__ uint16_t ldg_u16(const __half* ptr) {
    return __ldg(reinterpret_cast<const uint16_t*>(ptr));
}

__device__ __forceinline__ uint16_t ldcs_u16(const __half* ptr) {
    uint16_t v;
    asm("ld.global.cs.u16 %0, [%1];" : "=h"(v) : "l"(ptr));
    return v;
}

// Humming involutive 64-column 8x8 transpose index (exact match with int8_gemv_sm75.cu).
__device__ __forceinline__ int32_t map_bscale_n(int32_t n, int32_t bs_is_humming_layout) {
    if (bs_is_humming_layout != 0) {
        return (n & ~static_cast<int32_t>(63)) | ((n & 7) << 3) | ((n >> 3) & 7);
    }
    return n;
}

// SM75 FP16 Tensor Core MMA: D[16,8] += A[16,8] * B[8,8], A row-major, B col-major, FP32 accum.
__device__ __forceinline__ void mma_m16n8k8_f16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t b0) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(b0));
}

// SM75-exclusive 130 TOPS INT8 Tensor Core MMA: D[8,8] += A[8,16] * B[16,8] (s8 x s8 -> s32).
__device__ __forceinline__ void mma_m8n8k16_s8_s32(
    int32_t& d0, int32_t& d1,
    uint32_t a0, uint32_t b0) {
    asm volatile(
        "mma.sync.aligned.m8n8k16.row.col.satfinite.s32.s8.s8.s32 "
        "{%0, %1}, {%2}, {%3}, {%0, %1};\n"
        : "+r"(d0), "+r"(d1)
        : "r"(a0), "r"(b0));
}

// Register-only 3-shuffle 4x4 transpose inside each 4-lane group {4q+0 .. 4q+3}.
// Input:  lane (4q + t) holds 4 uint32 words (w.x, w.y, w.z, w.w) for column (n_base + 4q + t).
// Output: lane (4q + t) holds (u0, u1, u2, u3) where u_c is word t of column (n_base + 4q + c),
//         which is an exact m8n8k16 Matrix A fragment for columns {4q + c | q = 0..7}.
__device__ __forceinline__ void transpose_4x4_int4_regs(
    int4 w, int t,
    uint32_t& u0, uint32_t& u1, uint32_t& u2, uint32_t& u3) {
    const uint32_t wx = static_cast<uint32_t>(w.x);
    const uint32_t wy = static_cast<uint32_t>(w.y);
    const uint32_t wz = static_cast<uint32_t>(w.z);
    const uint32_t ww = static_cast<uint32_t>(w.w);

    const uint32_t self_w = (t == 0) ? wx : ((t == 1) ? wy : ((t == 2) ? wz : ww));
    const uint32_t send1  = (t == 0) ? wy : ((t == 1) ? wx : ((t == 2) ? ww : wz));
    const uint32_t send2  = (t == 0) ? wz : ((t == 1) ? ww : ((t == 2) ? wx : wy));
    const uint32_t send3  = (t == 0) ? ww : ((t == 1) ? wz : ((t == 2) ? wy : wx));

    const uint32_t recv1 = __shfl_xor_sync(0xffffffffu, send1, 1);
    const uint32_t recv2 = __shfl_xor_sync(0xffffffffu, send2, 2);
    const uint32_t recv3 = __shfl_xor_sync(0xffffffffu, send3, 3);

    u0 = (t == 0) ? self_w : ((t == 1) ? recv1 : ((t == 2) ? recv2 : recv3));
    u1 = (t == 0) ? recv1  : ((t == 1) ? self_w : ((t == 2) ? recv3 : recv2));
    u2 = (t == 0) ? recv2  : ((t == 1) ? recv3  : ((t == 2) ? self_w : recv1));
    u3 = (t == 0) ? recv3  : ((t == 1) ? recv2  : ((t == 2) ? recv1  : self_w));
}

// =========================================================================
// 1. FP16 Zero-SMEM-Load Transposed TC GEMM (M = 1..8, C = A @ B^T)
//    Tier A (N > 1024 or K < 512): 32 cols/CTA x 4 warps Split-K (3,168 B SMEM)
//    Tier B (N <= 1024 && K >= 512): 16 cols/CTA x 8 warps Split-K (2,048 B SMEM)
//    Tier C (unaligned or K % 32 != 0): 16 cols/CTA x 4 warps K_step=8 (1,632 B SMEM)
// =========================================================================

// Tier A: 32 cols/CTA x 4 warps Split-K, 128-bit ld.global.cs (W) + __ldg (X), 3,168 B epilogue SMEM.
__global__ __launch_bounds__(128, 4)
void transposed_tc_gemm_fp16_n32_w4_kernel(
    const uint4* __restrict__ a_u4,
    const uint4* __restrict__ b_u4,
    __half* __restrict__ c_fp16,
    int32_t M,
    int32_t N,
    int32_t K) {
    // Only warps 1..3 store into SMEM -> 3 * 8 * 33 * 4 = 3,168 B (< 4 KiB).
    __shared__ __align__(16) float s_red[3][8][33];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;  // 0..7
    const int t = lane & 3;   // 0..3

    const int32_t n_base = static_cast<int32_t>(blockIdx.x) * 32;
    const int32_t n0 = n_base + g;
    const int32_t n1 = n_base + g + 8;
    const int32_t n2 = n_base + g + 16;
    const int32_t n3 = n_base + g + 24;
    const bool v0 = (n0 < N);
    const bool v1 = (n1 < N);
    const bool v2 = (n2 < N);
    const bool v3 = (n3 < N);
    const bool vm = (g < M);

    const int64_t k_u4 = static_cast<int64_t>(K) >> 3;
    const int32_t k_tiles = K >> 5;  // K / 32
    const uint4 zero_u4 = make_uint4(0u, 0u, 0u, 0u);

    const uint4* a_row = a_u4 + static_cast<int64_t>(g) * k_u4;
    const uint4* b_row0 = b_u4 + static_cast<int64_t>(n0) * k_u4;
    const uint4* b_row1 = b_u4 + static_cast<int64_t>(n1) * k_u4;
    const uint4* b_row2 = b_u4 + static_cast<int64_t>(n2) * k_u4;
    const uint4* b_row3 = b_u4 + static_cast<int64_t>(n3) * k_u4;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;

    for (int32_t kt = warp; kt < k_tiles; kt += 4) {
        const int64_t off = static_cast<int64_t>(kt) * 4 + t;
        const uint4 xv = vm ? __ldg(a_row + off) : zero_u4;
        const uint4 w0 = v0 ? ldcs_u4(b_row0 + off) : zero_u4;
        const uint4 w1 = v1 ? ldcs_u4(b_row1 + off) : zero_u4;
        const uint4 w2 = v2 ? ldcs_u4(b_row2 + off) : zero_u4;
        const uint4 w3 = v3 ? ldcs_u4(b_row3 + off) : zero_u4;

        // Exact K-bijection across k = kt*32 + 8*t + {0..7} (4 consecutive m16n8k8 steps).
        mma_m16n8k8_f16_f32(d0, d1, d2, d3, w0.x, w1.x, xv.x);
        mma_m16n8k8_f16_f32(e0, e1, e2, e3, w2.x, w3.x, xv.x);
        mma_m16n8k8_f16_f32(d0, d1, d2, d3, w0.y, w1.y, xv.y);
        mma_m16n8k8_f16_f32(e0, e1, e2, e3, w2.y, w3.y, xv.y);
        mma_m16n8k8_f16_f32(d0, d1, d2, d3, w0.z, w1.z, xv.z);
        mma_m16n8k8_f16_f32(e0, e1, e2, e3, w2.z, w3.z, xv.z);
        mma_m16n8k8_f16_f32(d0, d1, d2, d3, w0.w, w1.w, xv.w);
        mma_m16n8k8_f16_f32(e0, e1, e2, e3, w2.w, w3.w, xv.w);
    }

    const int m0 = t * 2;
    const int m1 = m0 + 1;
    if (warp > 0) {
        const int slot = warp - 1;
        s_red[slot][m0][g]      = d0;
        s_red[slot][m1][g]      = d1;
        s_red[slot][m0][g + 8]  = d2;
        s_red[slot][m1][g + 8]  = d3;
        s_red[slot][m0][g + 16] = e0;
        s_red[slot][m1][g + 16] = e1;
        s_red[slot][m0][g + 24] = e2;
        s_red[slot][m1][g + 24] = e3;
    }
    __syncthreads();

    if (warp == 0) {
        s_red[0][m0][g]      = (d0 + s_red[0][m0][g])      + (s_red[1][m0][g]      + s_red[2][m0][g]);
        s_red[0][m1][g]      = (d1 + s_red[0][m1][g])      + (s_red[1][m1][g]      + s_red[2][m1][g]);
        s_red[0][m0][g + 8]  = (d2 + s_red[0][m0][g + 8])  + (s_red[1][m0][g + 8]  + s_red[2][m0][g + 8]);
        s_red[0][m1][g + 8]  = (d3 + s_red[0][m1][g + 8])  + (s_red[1][m1][g + 8]  + s_red[2][m1][g + 8]);
        s_red[0][m0][g + 16] = (e0 + s_red[0][m0][g + 16]) + (s_red[1][m0][g + 16] + s_red[2][m0][g + 16]);
        s_red[0][m1][g + 16] = (e1 + s_red[0][m1][g + 16]) + (s_red[1][m1][g + 16] + s_red[2][m1][g + 16]);
        s_red[0][m0][g + 24] = (e2 + s_red[0][m0][g + 24]) + (s_red[1][m0][g + 24] + s_red[2][m0][g + 24]);
        s_red[0][m1][g + 24] = (e3 + s_red[0][m1][g + 24]) + (s_red[1][m1][g + 24] + s_red[2][m1][g + 24]);
    }
    __syncthreads();

    const int ln = tid & 31;
    const int base_m = tid >> 5;  // 0..3
    const int32_t col = n_base + ln;
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int m = base_m + pass * 4;
        if (m < M && col < N) {
            c_fp16[static_cast<int64_t>(m) * N + col] = __float2half_rn(s_red[0][m][ln]);
        }
    }
}

// Tier B: 16 cols/CTA x 8 warps Split-K (narrow N <= 1024, K >= 512), 2,048 B epilogue SMEM.
__global__ __launch_bounds__(256, 2)
void transposed_tc_gemm_fp16_n16_w8_kernel(
    const uint4* __restrict__ a_u4,
    const uint4* __restrict__ b_u4,
    __half* __restrict__ c_fp16,
    int32_t M,
    int32_t N,
    int32_t K) {
    // 2-stage warp reduction in 4 * 8 * 16 * 4 = 2,048 B (2.00 KiB).
    __shared__ __align__(16) float s_red[4][8][16];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;  // 0..7
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    const int32_t n_base = static_cast<int32_t>(blockIdx.x) * 16;
    const int32_t n0 = n_base + g;
    const int32_t n1 = n_base + g + 8;
    const bool v0 = (n0 < N);
    const bool v1 = (n1 < N);
    const bool vm = (g < M);

    const int64_t k_u4 = static_cast<int64_t>(K) >> 3;
    const int32_t k_tiles = K >> 5;
    const uint4 zero_u4 = make_uint4(0u, 0u, 0u, 0u);

    const uint4* a_row = a_u4 + static_cast<int64_t>(g) * k_u4;
    const uint4* b_row0 = b_u4 + static_cast<int64_t>(n0) * k_u4;
    const uint4* b_row1 = b_u4 + static_cast<int64_t>(n1) * k_u4;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    for (int32_t kt = warp; kt < k_tiles; kt += 8) {
        const int64_t off = static_cast<int64_t>(kt) * 4 + t;
        const uint4 xv = vm ? __ldg(a_row + off) : zero_u4;
        const uint4 w0 = v0 ? ldcs_u4(b_row0 + off) : zero_u4;
        const uint4 w1 = v1 ? ldcs_u4(b_row1 + off) : zero_u4;

        mma_m16n8k8_f16_f32(d0, d1, d2, d3, w0.x, w1.x, xv.x);
        mma_m16n8k8_f16_f32(d0, d1, d2, d3, w0.y, w1.y, xv.y);
        mma_m16n8k8_f16_f32(d0, d1, d2, d3, w0.z, w1.z, xv.z);
        mma_m16n8k8_f16_f32(d0, d1, d2, d3, w0.w, w1.w, xv.w);
    }

    const int m0 = t * 2;
    const int m1 = m0 + 1;
    // Stage 1: warps 4..7 -> s_red[0..3], warps 0..3 fold in place.
    if (warp >= 4) {
        const int slot = warp - 4;
        s_red[slot][m0][g]     = d0;
        s_red[slot][m1][g]     = d1;
        s_red[slot][m0][g + 8] = d2;
        s_red[slot][m1][g + 8] = d3;
    }
    __syncthreads();

    if (warp < 4) {
        d0 += s_red[warp][m0][g];
        d1 += s_red[warp][m1][g];
        d2 += s_red[warp][m0][g + 8];
        d3 += s_red[warp][m1][g + 8];
    }
    __syncthreads();

    // Stage 2: warps 0..3 write to s_red[0..3], first 128 threads (8 tokens x 16 cols) reduce + store.
    if (warp < 4) {
        s_red[warp][m0][g]     = d0;
        s_red[warp][m1][g]     = d1;
        s_red[warp][m0][g + 8] = d2;
        s_red[warp][m1][g + 8] = d3;
    }
    __syncthreads();

    if (tid < 128) {
        const int m = tid >> 4;
        const int ln = tid & 15;
        const int32_t col = n_base + ln;
        if (m < M && col < N) {
            const float sum = (s_red[0][m][ln] + s_red[1][m][ln]) +
                              (s_red[2][m][ln] + s_red[3][m][ln]);
            c_fp16[static_cast<int64_t>(m) * N + col] = __float2half_rn(sum);
        }
    }
}

// Tier C: General FP16 transposed TC GEMM (any K >= 1, any alignment), 1,632 B epilogue SMEM.
__global__ __launch_bounds__(128, 4)
void transposed_tc_gemm_fp16_general_kernel(
    const __half* __restrict__ a_fp16,
    const __half* __restrict__ b_fp16,
    __half* __restrict__ c_fp16,
    int32_t M,
    int32_t N,
    int32_t K) {
    // 3 * 8 * 17 * 4 = 1,632 B (< 2 KiB).
    __shared__ __align__(16) float s_red[3][8][17];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    const int32_t n_base = static_cast<int32_t>(blockIdx.x) * 16;
    const int32_t n0 = n_base + g;
    const int32_t n1 = n_base + g + 8;
    const bool v0 = (n0 < N);
    const bool v1 = (n1 < N);
    const bool vm = (g < M);
    const int32_t k_tiles = (K + 7) >> 3;

    const __half* a_row = a_fp16 + static_cast<int64_t>(g) * K;
    const __half* b_row0 = b_fp16 + static_cast<int64_t>(n0) * K;
    const __half* b_row1 = b_fp16 + static_cast<int64_t>(n1) * K;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    for (int32_t kt = warp; kt < k_tiles; kt += 4) {
        const int32_t k0 = kt * 8 + t * 2;
        const int32_t k1 = k0 + 1;
        const bool vk0 = (k0 < K);
        const bool vk1 = (k1 < K);

        const uint32_t x0 = (vm && vk0) ? static_cast<uint32_t>(ldg_u16(a_row + k0)) : 0u;
        const uint32_t x1 = (vm && vk1) ? static_cast<uint32_t>(ldg_u16(a_row + k1)) : 0u;
        const uint32_t b_frag = x0 | (x1 << 16);

        const uint32_t w00 = (v0 && vk0) ? static_cast<uint32_t>(ldcs_u16(b_row0 + k0)) : 0u;
        const uint32_t w01 = (v0 && vk1) ? static_cast<uint32_t>(ldcs_u16(b_row0 + k1)) : 0u;
        const uint32_t a0_frag = w00 | (w01 << 16);

        const uint32_t w10 = (v1 && vk0) ? static_cast<uint32_t>(ldcs_u16(b_row1 + k0)) : 0u;
        const uint32_t w11 = (v1 && vk1) ? static_cast<uint32_t>(ldcs_u16(b_row1 + k1)) : 0u;
        const uint32_t a1_frag = w10 | (w11 << 16);

        mma_m16n8k8_f16_f32(d0, d1, d2, d3, a0_frag, a1_frag, b_frag);
    }

    const int m0 = t * 2;
    const int m1 = m0 + 1;
    if (warp > 0) {
        const int slot = warp - 1;
        s_red[slot][m0][g]     = d0;
        s_red[slot][m1][g]     = d1;
        s_red[slot][m0][g + 8] = d2;
        s_red[slot][m1][g + 8] = d3;
    }
    __syncthreads();

    if (warp == 0) {
        s_red[0][m0][g]     = (d0 + s_red[0][m0][g])     + (s_red[1][m0][g]     + s_red[2][m0][g]);
        s_red[0][m1][g]     = (d1 + s_red[0][m1][g])     + (s_red[1][m1][g]     + s_red[2][m1][g]);
        s_red[0][m0][g + 8] = (d2 + s_red[0][m0][g + 8]) + (s_red[1][m0][g + 8] + s_red[2][m0][g + 8]);
        s_red[0][m1][g + 8] = (d3 + s_red[0][m1][g + 8]) + (s_red[1][m1][g + 8] + s_red[2][m1][g + 8]);
    }
    __syncthreads();

    const int m = tid >> 4;
    const int ln = tid & 15;
    const int32_t col = n_base + ln;
    if (m < M && col < N) {
        c_fp16[static_cast<int64_t>(m) * N + col] = __float2half_rn(s_red[0][m][ln]);
    }
}

// =========================================================================
// 2. SM75-Exclusive INT8 Group128 Transposed TC GEMM (mma.m8n8k16, 130 TOPS)
//    Directly consumes single-copy b_flat [K/16, N, 16] + b_scale [K/128, N]
//    (bs_is_humming_layout = 0 or 1), zero SMEM in K-loop, <= 4,096 B epilogue.
// =========================================================================
template <int WARPS_K, bool ALIGNED_A>
__global__ __launch_bounds__(WARPS_K * 32, (WARPS_K == 4) ? 4 : 2)
void transposed_tc_gemm_int8_g128_kernel(
    const int8_t* __restrict__ a_int8,
    const float* __restrict__ a_scale,
    const int4* __restrict__ b_flat_v4,
    const float* __restrict__ b_scale,
    __half* __restrict__ c_fp16,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t bs_is_humming_layout) {
    // WARPS_K=4: 3 * 8 * 33 * 4 = 3,168 B (3.09 KiB).
    // WARPS_K=8: 4 * 8 * 32 * 4 = 4,096 B (4.00 KiB, 2-stage warp reduction).
    constexpr int kSmemSlots = (WARPS_K == 4) ? 3 : 4;
    constexpr int kSmemCols  = (WARPS_K == 4) ? 33 : 32;
    __shared__ __align__(16) float s_red[kSmemSlots][8][kSmemCols];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int q = lane >> 2;  // 0..7 (groupID)
    const int t = lane & 3;   // 0..3 (threadID_in_group)

    const int32_t n_base = static_cast<int32_t>(blockIdx.x) * 32;
    const int32_t n_load = n_base + lane;
    const bool load_valid = (n_load < N);

    const int32_t nc0 = n_base + 4 * q + 0;
    const int32_t nc1 = n_base + 4 * q + 1;
    const int32_t nc2 = n_base + 4 * q + 2;
    const int32_t nc3 = n_base + 4 * q + 3;
    const bool vc0 = (nc0 < N);
    const bool vc1 = (nc1 < N);
    const bool vc2 = (nc2 < N);
    const bool vc3 = (nc3 < N);
    const int32_t bs_idx0 = vc0 ? map_bscale_n(nc0, bs_is_humming_layout) : 0;
    const int32_t bs_idx1 = vc1 ? map_bscale_n(nc1, bs_is_humming_layout) : 0;
    const int32_t bs_idx2 = vc2 ? map_bscale_n(nc2, bs_is_humming_layout) : 0;
    const int32_t bs_idx3 = vc3 ? map_bscale_n(nc3, bs_is_humming_layout) : 0;

    const int m0 = t * 2;
    const int m1 = m0 + 1;
    const bool vm_q = (q < M);
    const bool vm0 = (m0 < M);
    const bool vm1 = (m1 < M);

    const int64_t N64 = static_cast<int64_t>(N);
    const int32_t num_groups = K >> 7;  // K / 128
    const int64_t k_u32 = static_cast<int64_t>(K) >> 2;
    const uint32_t* a_u32 = reinterpret_cast<const uint32_t*>(a_int8);
    const int4 zero_i4 = make_int4(0, 0, 0, 0);

    float f0_0 = 0.0f, f0_1 = 0.0f;
    float f1_0 = 0.0f, f1_1 = 0.0f;
    float f2_0 = 0.0f, f2_1 = 0.0f;
    float f3_0 = 0.0f, f3_1 = 0.0f;

    for (int32_t g_k = warp; g_k < num_groups; g_k += WARPS_K) {
        int32_t i0_0 = 0, i0_1 = 0;
        int32_t i1_0 = 0, i1_1 = 0;
        int32_t i2_0 = 0, i2_1 = 0;
        int32_t i3_0 = 0, i3_1 = 0;

        const int64_t kc_base = static_cast<int64_t>(g_k) << 3;
#pragma unroll
        for (int sub = 0; sub < 8; ++sub) {
            const int64_t kc = kc_base + sub;
            // 100% coalesced 512-byte streaming load of 32 columns x 16 K int8 weights.
            const int4 w = load_valid ? ldcs_i4(b_flat_v4 + kc * N64 + n_load) : zero_i4;

            uint32_t u0, u1, u2, u3;
            transpose_4x4_int4_regs(w, t, u0, u1, u2, u3);

            // L1-cached load of activation a_int8[q, kc*16 + 4*t .. +3].
            uint32_t b_reg = 0u;
            if (vm_q) {
                if constexpr (ALIGNED_A) {
                    b_reg = __ldg(a_u32 + static_cast<int64_t>(q) * k_u32 + kc * 4 + t);
                } else {
                    b_reg = load_s8x4_ldg_unaligned(
                        a_int8 + static_cast<int64_t>(q) * K + kc * 16 + t * 4);
                }
            }

            mma_m8n8k16_s8_s32(i0_0, i0_1, u0, b_reg);
            mma_m8n8k16_s8_s32(i1_0, i1_1, u1, b_reg);
            mma_m8n8k16_s8_s32(i2_0, i2_1, u2, b_reg);
            mma_m8n8k16_s8_s32(i3_0, i3_1, u3, b_reg);
        }

        // Exact Group128 FP32 dequantization.
        const float as0 = vm0 ? __ldg(a_scale + static_cast<int64_t>(m0) * num_groups + g_k) : 0.0f;
        const float as1 = vm1 ? __ldg(a_scale + static_cast<int64_t>(m1) * num_groups + g_k) : 0.0f;
        const int64_t bs_row = static_cast<int64_t>(g_k) * N64;
        const float bs0 = vc0 ? __ldg(b_scale + bs_row + bs_idx0) : 0.0f;
        const float bs1 = vc1 ? __ldg(b_scale + bs_row + bs_idx1) : 0.0f;
        const float bs2 = vc2 ? __ldg(b_scale + bs_row + bs_idx2) : 0.0f;
        const float bs3 = vc3 ? __ldg(b_scale + bs_row + bs_idx3) : 0.0f;

        f0_0 = fmaf(static_cast<float>(i0_0), as0 * bs0, f0_0);
        f0_1 = fmaf(static_cast<float>(i0_1), as1 * bs0, f0_1);
        f1_0 = fmaf(static_cast<float>(i1_0), as0 * bs1, f1_0);
        f1_1 = fmaf(static_cast<float>(i1_1), as1 * bs1, f1_1);
        f2_0 = fmaf(static_cast<float>(i2_0), as0 * bs2, f2_0);
        f2_1 = fmaf(static_cast<float>(i2_1), as1 * bs2, f2_1);
        f3_0 = fmaf(static_cast<float>(i3_0), as0 * bs3, f3_0);
        f3_1 = fmaf(static_cast<float>(i3_1), as1 * bs3, f3_1);
    }

    const int col0 = 4 * q;
    if constexpr (WARPS_K == 4) {
        if (warp > 0) {
            const int slot = warp - 1;
            s_red[slot][m0][col0 + 0] = f0_0;
            s_red[slot][m1][col0 + 0] = f0_1;
            s_red[slot][m0][col0 + 1] = f1_0;
            s_red[slot][m1][col0 + 1] = f1_1;
            s_red[slot][m0][col0 + 2] = f2_0;
            s_red[slot][m1][col0 + 2] = f2_1;
            s_red[slot][m0][col0 + 3] = f3_0;
            s_red[slot][m1][col0 + 3] = f3_1;
        }
        __syncthreads();

        if (warp == 0) {
            s_red[0][m0][col0 + 0] = (f0_0 + s_red[0][m0][col0 + 0]) + (s_red[1][m0][col0 + 0] + s_red[2][m0][col0 + 0]);
            s_red[0][m1][col0 + 0] = (f0_1 + s_red[0][m1][col0 + 0]) + (s_red[1][m1][col0 + 0] + s_red[2][m1][col0 + 0]);
            s_red[0][m0][col0 + 1] = (f1_0 + s_red[0][m0][col0 + 1]) + (s_red[1][m0][col0 + 1] + s_red[2][m0][col0 + 1]);
            s_red[0][m1][col0 + 1] = (f1_1 + s_red[0][m1][col0 + 1]) + (s_red[1][m1][col0 + 1] + s_red[2][m1][col0 + 1]);
            s_red[0][m0][col0 + 2] = (f2_0 + s_red[0][m0][col0 + 2]) + (s_red[1][m0][col0 + 2] + s_red[2][m0][col0 + 2]);
            s_red[0][m1][col0 + 2] = (f2_1 + s_red[0][m1][col0 + 2]) + (s_red[1][m1][col0 + 2] + s_red[2][m1][col0 + 2]);
            s_red[0][m0][col0 + 3] = (f3_0 + s_red[0][m0][col0 + 3]) + (s_red[1][m0][col0 + 3] + s_red[2][m0][col0 + 3]);
            s_red[0][m1][col0 + 3] = (f3_1 + s_red[0][m1][col0 + 3]) + (s_red[1][m1][col0 + 3] + s_red[2][m1][col0 + 3]);
        }
        __syncthreads();

        const int ln = tid & 31;
        const int base_m = tid >> 5;
        const int32_t col = n_base + ln;
#pragma unroll
        for (int pass = 0; pass < 2; ++pass) {
            const int m = base_m + pass * 4;
            if (m < M && col < N) {
                c_fp16[static_cast<int64_t>(m) * N64 + col] = __float2half_rn(s_red[0][m][ln]);
            }
        }
    } else {
        // WARPS_K == 8: 2-stage warp reduction inside exact 4,096 B SMEM.
        if (warp >= 4) {
            const int slot = warp - 4;
            s_red[slot][m0][col0 + 0] = f0_0;
            s_red[slot][m1][col0 + 0] = f0_1;
            s_red[slot][m0][col0 + 1] = f1_0;
            s_red[slot][m1][col0 + 1] = f1_1;
            s_red[slot][m0][col0 + 2] = f2_0;
            s_red[slot][m1][col0 + 2] = f2_1;
            s_red[slot][m0][col0 + 3] = f3_0;
            s_red[slot][m1][col0 + 3] = f3_1;
        }
        __syncthreads();

        if (warp < 4) {
            f0_0 += s_red[warp][m0][col0 + 0];
            f0_1 += s_red[warp][m1][col0 + 0];
            f1_0 += s_red[warp][m0][col0 + 1];
            f1_1 += s_red[warp][m1][col0 + 1];
            f2_0 += s_red[warp][m0][col0 + 2];
            f2_1 += s_red[warp][m1][col0 + 2];
            f3_0 += s_red[warp][m0][col0 + 3];
            f3_1 += s_red[warp][m1][col0 + 3];
        }
        __syncthreads();

        if (warp < 4) {
            s_red[warp][m0][col0 + 0] = f0_0;
            s_red[warp][m1][col0 + 0] = f0_1;
            s_red[warp][m0][col0 + 1] = f1_0;
            s_red[warp][m1][col0 + 1] = f1_1;
            s_red[warp][m0][col0 + 2] = f2_0;
            s_red[warp][m1][col0 + 2] = f2_1;
            s_red[warp][m0][col0 + 3] = f3_0;
            s_red[warp][m1][col0 + 3] = f3_1;
        }
        __syncthreads();

        // 256 threads = 8 tokens x 32 contiguous columns -> 100% coalesced FP16 stores.
        const int m = tid >> 5;
        const int ln = tid & 31;
        const int32_t col = n_base + ln;
        if (m < M && col < N) {
            const float sum = (s_red[0][m][ln] + s_red[1][m][ln]) +
                              (s_red[2][m][ln] + s_red[3][m][ln]);
            c_fp16[static_cast<int64_t>(m) * N64 + col] = __float2half_rn(sum);
        }
    }
}

}  // namespace

extern "C" Sm75Status sm75_transposed_tc_gemm_fp16_m2_8(
    const void* a_fp16,
    const void* b_fp16_rowmajor,
    void* c_fp16,
    int32_t M,
    int32_t N,
    int32_t K,
    Sm75Stream stream) {
    if (a_fp16 == nullptr || b_fp16_rowmajor == nullptr || c_fp16 == nullptr) {
        return SM75_ERR_INVALID_ARG;
    }
    if (M < 0 || N <= 0 || K <= 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (M == 0) {
        return SM75_OK;
    }
    if (M > 8) {
        return SM75_ERR_UNSUPPORTED;
    }

    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    const bool fast_vec8 = ((K % 32) == 0) && is_aligned_16(a_fp16) && is_aligned_16(b_fp16_rowmajor);

    if (fast_vec8) {
        if (N <= 1024 && K >= 512) {
            const unsigned int grid_x = static_cast<unsigned int>((N + 15) / 16);
            transposed_tc_gemm_fp16_n16_w8_kernel<<<grid_x, 256, 0, cu_stream>>>(
                static_cast<const uint4*>(a_fp16),
                static_cast<const uint4*>(b_fp16_rowmajor),
                static_cast<__half*>(c_fp16),
                M, N, K);
        } else {
            const unsigned int grid_x = static_cast<unsigned int>((N + 31) / 32);
            transposed_tc_gemm_fp16_n32_w4_kernel<<<grid_x, 128, 0, cu_stream>>>(
                static_cast<const uint4*>(a_fp16),
                static_cast<const uint4*>(b_fp16_rowmajor),
                static_cast<__half*>(c_fp16),
                M, N, K);
        }
    } else {
        const unsigned int grid_x = static_cast<unsigned int>((N + 15) / 16);
        transposed_tc_gemm_fp16_general_kernel<<<grid_x, 128, 0, cu_stream>>>(
            static_cast<const __half*>(a_fp16),
            static_cast<const __half*>(b_fp16_rowmajor),
            static_cast<__half*>(c_fp16),
            M, N, K);
    }
    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_transposed_tc_gemm_int8_g128_m2_8(
    const int8_t* a_int8,
    const float* a_scale,
    const int8_t* b_flat,
    const float* b_scale,
    void* c_fp16,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t bs_is_humming_layout,
    Sm75Stream stream) {
    if (a_int8 == nullptr || a_scale == nullptr ||
        b_flat == nullptr || b_scale == nullptr || c_fp16 == nullptr) {
        return SM75_ERR_INVALID_ARG;
    }
    if (M < 0 || N <= 0 || K <= 0 || (K % 128) != 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (bs_is_humming_layout != 0 && (N % 64) != 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (!is_aligned_16(b_flat)) {
        return SM75_ERR_INVALID_ARG;
    }
    if (M == 0) {
        return SM75_OK;
    }
    if (M > 8) {
        return SM75_ERR_UNSUPPORTED;
    }

    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    const unsigned int grid_x = static_cast<unsigned int>((N + 31) / 32);
    const int32_t num_groups = K >> 7;
    const bool aligned_a = is_aligned_4(a_int8);
    const bool use_8w = (N <= 1024 && num_groups >= 8);

    if (use_8w) {
        if (aligned_a) {
            transposed_tc_gemm_int8_g128_kernel<8, true><<<grid_x, 256, 0, cu_stream>>>(
                a_int8, a_scale,
                reinterpret_cast<const int4*>(b_flat), b_scale,
                static_cast<__half*>(c_fp16),
                M, N, K, bs_is_humming_layout);
        } else {
            transposed_tc_gemm_int8_g128_kernel<8, false><<<grid_x, 256, 0, cu_stream>>>(
                a_int8, a_scale,
                reinterpret_cast<const int4*>(b_flat), b_scale,
                static_cast<__half*>(c_fp16),
                M, N, K, bs_is_humming_layout);
        }
    } else {
        if (aligned_a) {
            transposed_tc_gemm_int8_g128_kernel<4, true><<<grid_x, 128, 0, cu_stream>>>(
                a_int8, a_scale,
                reinterpret_cast<const int4*>(b_flat), b_scale,
                static_cast<__half*>(c_fp16),
                M, N, K, bs_is_humming_layout);
        } else {
            transposed_tc_gemm_int8_g128_kernel<4, false><<<grid_x, 128, 0, cu_stream>>>(
                a_int8, a_scale,
                reinterpret_cast<const int4*>(b_flat), b_scale,
                static_cast<__half*>(c_fp16),
                M, N, K, bs_is_humming_layout);
        }
    }
    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}
