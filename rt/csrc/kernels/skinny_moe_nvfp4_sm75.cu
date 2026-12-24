// SPDX-License-Identifier: Apache-2.0
// Pure C-ABI SM75 (Turing / Tesla T10) Skinny NVFP4 MoE (M <= 8) Kernels:
//   1. sm75_nvfp4_repack_vec4                  : One-time row-major NVFP4 + FP8 E4M3 scale -> VEC4 layout
//                                                (0% memory overhead, Gate+Up interleaving supported)
//   2. sm75_skinny_moe_nvfp4_w13_swiglu        : Transposed m16n8k8 (16N x <=8M) W13 + fused SwiGLU (8.25 KiB SMEM)
//   3. sm75_skinny_moe_nvfp4_w2_shared_reduce  : Transposed m16n8k8 (32N x <=8M) W2 + router weight reduce
//                                                + optional gated shared expert residual (8.47 KiB SMEM)
//
// SM75 Hard Invariants:
//   - Strictly sm_75 PTX (mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32, ex2.approx.ftz.f32)
//   - Strictly 0 B LMEM + 0 B STACK (no dynamically indexed local arrays, no libdevice transcendental calls)
//   - SMEM <= 12 KiB (8.25 / 8.47 KiB -> 4+ CTAs/SM on Tesla T10 64 KiB SMEM)
//   - Bit-exact re-biased NVFP4 E2M1*2^8 x FP8_E4M3FN*2^-8 dequantization (0 ULP vs Humming NVFP4)
//   - 100% CUDA Graph capture/replay safe (zero host sync, zero alloc, zero blocking queries)

#include "sm75_aot.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

namespace {

constexpr int kMoeThreads = 128;  // 4 warps/CTA
constexpr int kMoeWarps = kMoeThreads / 32;
constexpr float kLog2E = 1.44269504088896340736f;

__host__ __forceinline__ bool is_aligned_4(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 3u) == 0u;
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

__device__ __forceinline__ uint4 ldcs_u4(const uint4* ptr) {
    uint4 v;
    asm("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint32_t ldcs_u32(const uint32_t* ptr) {
    uint32_t v;
    asm("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint32_t load_u32_bytes(const uint8_t* ptr) {
    return static_cast<uint32_t>(ptr[0]) |
           (static_cast<uint32_t>(ptr[1]) << 8) |
           (static_cast<uint32_t>(ptr[2]) << 16) |
           (static_cast<uint32_t>(ptr[3]) << 24);
}

// Single-instruction SM75 SFU 2^x (0 B LMEM, 0 B STACK).
__device__ __forceinline__ float fast_exp2f(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

// Overflow-free branchless sigmoid(x) using only SM75 MUFU.EX2 (0 B LMEM, 0 B STACK).
__device__ __forceinline__ float fast_sigmoid_f32(float x) {
    const float ax = fabsf(x);
    const float e = fast_exp2f(-ax * kLog2E);
    const float inv = 1.0f / (1.0f + e);
    return (x >= 0.0f) ? inv : (e * inv);
}

// Overflow-free SiLU(x) = x * sigmoid(x) (0 B LMEM, 0 B STACK).
__device__ __forceinline__ float fast_silu_f32(float x) {
    if (x < -88.0f) {
        return 0.0f;
    }
    return x * fast_sigmoid_f32(x);
}

// Exact re-biased FP8 E4M3FN byte -> FP16x2 representing (fp8_val * 2^-8).
// Handles zero, all subnormals (e=0: m*2^-9 * 2^-8 = m*2^-17 = (m<<7)*2^-24),
// and all finite normals (e=1..15: (1+m/8)*2^(e-7) * 2^-8 = (1+m/8)*2^(e-15)) with 0 ULP error.
// Maps NaN (0x7F / 0xFF) to +0.0h, matching sm75-models::qwen4_full::fp8_e4m3fn_to_f32.
__device__ __forceinline__ __half2 fp8_e4m3_to_h2_div256(uint32_t b) {
    const uint32_t mag = b & 0x7fu;
    const uint32_t f16 = (mag == 0x7fu) ? 0u : (((b & 0x80u) << 8) | (mag << 7));
    return u32_to_half2(f16 | (f16 << 16));
}

// Decode 2 E2M1 4-bit nibbles (lo=even k, hi=odd k) into FP16x2 scaled by 2^+8, then multiply by
// re-biased FP8 scale (scale * 2^-8) via IEEE-754 __hmul2 (subnormal-preserving, no FTZ).
// Result is bit-exact IEEE-754 FP16 (e2m1 * fp8_scale), guaranteed normal (never subnormal into HMMA)
// and bounded by 6.0 * 448.0 = 2688.0 (never overflows FP16).
__device__ __forceinline__ uint32_t decode_nvfp4_byte_scaled_h2(
    uint32_t packed_byte,
    __half2 scale_div256_h2) {
    // E2M1 magnitudes {0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0} * 256 in FP16 high bytes:
    //   0->0x00, 1->0x58 (128), 2->0x5c (256), 3->0x5e (384)
    //   4->0x60 (512), 5->0x62 (768), 6->0x64 (1024), 7->0x66 (1536)
    constexpr uint32_t kE2m1High03 = 0x5e5c5800u;
    constexpr uint32_t kE2m1High47 = 0x66646260u;
    const uint32_t sel = ((packed_byte & 7u) << 4) | ((packed_byte & 0x70u) << 8);
    const uint32_t mag = __byte_perm(kE2m1High03, kE2m1High47, sel) & 0xff00ff00u;
    const uint32_t e2m1_x256 = mag | ((packed_byte & 8u) << 12) | ((packed_byte & 0x80u) << 24);
    return half2_to_u32(__hmul2(u32_to_half2(e2m1_x256), scale_div256_h2));
}

// SM75 native Tensor Core MMA: D[16,8] += A[16,8] * B[8,8], A row-major, B col-major, FP32 accum.
__device__ __forceinline__ void mma_m16n8k8_f16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t b0) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(b0));
}

// Accumulate 16 rows x 32 K (2 NVFP4 groups of 16) against 8 tokens via 4x m16n8k8 using the exact
// K-bijection k = 8*t + 2*b + p (t = lane&3, b = 0..3, p = 0..1).
__device__ __forceinline__ void nvfp4_mma_16x8x32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t w_lo, uint32_t w_hi,
    __half2 sc_lo, __half2 sc_hi,
    uint4 x_vec) {
    {
        const uint32_t a0 = decode_nvfp4_byte_scaled_h2((w_lo >> 0) & 0xffu, sc_lo);
        const uint32_t a1 = decode_nvfp4_byte_scaled_h2((w_hi >> 0) & 0xffu, sc_hi);
        mma_m16n8k8_f16_f32(d0, d1, d2, d3, a0, a1, x_vec.x);
    }
    {
        const uint32_t a0 = decode_nvfp4_byte_scaled_h2((w_lo >> 8) & 0xffu, sc_lo);
        const uint32_t a1 = decode_nvfp4_byte_scaled_h2((w_hi >> 8) & 0xffu, sc_hi);
        mma_m16n8k8_f16_f32(d0, d1, d2, d3, a0, a1, x_vec.y);
    }
    {
        const uint32_t a0 = decode_nvfp4_byte_scaled_h2((w_lo >> 16) & 0xffu, sc_lo);
        const uint32_t a1 = decode_nvfp4_byte_scaled_h2((w_hi >> 16) & 0xffu, sc_hi);
        mma_m16n8k8_f16_f32(d0, d1, d2, d3, a0, a1, x_vec.z);
    }
    {
        const uint32_t a0 = decode_nvfp4_byte_scaled_h2((w_lo >> 24) & 0xffu, sc_lo);
        const uint32_t a1 = decode_nvfp4_byte_scaled_h2((w_hi >> 24) & 0xffu, sc_hi);
        mma_m16n8k8_f16_f32(d0, d1, d2, d3, a0, a1, x_vec.w);
    }
}

// =========================================================================
// 1. One-Time Row-Major NVFP4 + FP8 Scale -> VEC4 Repack Kernel (0 B SMEM)
//    dst_qweight_vec4: [E, N/32, K/32, 32] uint4    (exact 1:1 bytes, 0% overhead)
//    dst_scale_vec4  : [E, N/32, K/32, 16] uint32_t (exact 1:1 bytes, 0% overhead)
// =========================================================================
template <bool INTERLEAVE_GATE_UP, bool ALIGNED_SRC>
__global__ __launch_bounds__(kMoeThreads, 4)
void nvfp4_repack_vec4_kernel(
    const uint8_t* __restrict__ src_qweight,
    const uint8_t* __restrict__ src_scale,
    uint4* __restrict__ dst_qweight_vec4,
    uint32_t* __restrict__ dst_scale_vec4,
    int32_t N,
    int32_t K,
    int32_t num_n_tiles,
    int32_t k_tiles) {
    const int32_t tile_n = static_cast<int32_t>(blockIdx.x);
    const int32_t warp = static_cast<int32_t>(threadIdx.x) >> 5;
    const int32_t lane = static_cast<int32_t>(threadIdx.x) & 31;
    const int32_t kt = static_cast<int32_t>(blockIdx.y) * kMoeWarps + warp;
    const int32_t expert = static_cast<int32_t>(blockIdx.z);
    if (kt >= k_tiles) {
        return;
    }

    const int32_t g = lane >> 2;  // 0..7
    const int32_t t = lane & 3;   // 0..3
    const int32_t half_n = N >> 1;

    const int32_t row_a0 = INTERLEAVE_GATE_UP ? (tile_n * 16 + g) : (tile_n * 32 + g);
    const int32_t row_a1 = row_a0 + 8;
    const int32_t row_b0 = INTERLEAVE_GATE_UP ? (half_n + tile_n * 16 + g) : (tile_n * 32 + 16 + g);
    const int32_t row_b1 = row_b0 + 8;

    const int64_t k_bytes = static_cast<int64_t>(K) >> 1;
    const int64_t exp_w_base = static_cast<int64_t>(expert) * N * k_bytes;
    const int64_t col_byte = static_cast<int64_t>(kt) * 16 + static_cast<int64_t>(t) * 4;

    uint32_t wx, wy, wz, ww;
    if constexpr (ALIGNED_SRC) {
        const uint32_t* src_u32 = reinterpret_cast<const uint32_t*>(src_qweight);
        const int64_t k_u32 = k_bytes >> 2;
        const int64_t exp_u32_base = static_cast<int64_t>(expert) * N * k_u32;
        const int64_t col_u32 = static_cast<int64_t>(kt) * 4 + t;
        wx = __ldg(src_u32 + exp_u32_base + static_cast<int64_t>(row_a0) * k_u32 + col_u32);
        wy = __ldg(src_u32 + exp_u32_base + static_cast<int64_t>(row_a1) * k_u32 + col_u32);
        wz = __ldg(src_u32 + exp_u32_base + static_cast<int64_t>(row_b0) * k_u32 + col_u32);
        ww = __ldg(src_u32 + exp_u32_base + static_cast<int64_t>(row_b1) * k_u32 + col_u32);
    } else {
        wx = load_u32_bytes(src_qweight + exp_w_base + static_cast<int64_t>(row_a0) * k_bytes + col_byte);
        wy = load_u32_bytes(src_qweight + exp_w_base + static_cast<int64_t>(row_a1) * k_bytes + col_byte);
        wz = load_u32_bytes(src_qweight + exp_w_base + static_cast<int64_t>(row_b0) * k_bytes + col_byte);
        ww = load_u32_bytes(src_qweight + exp_w_base + static_cast<int64_t>(row_b1) * k_bytes + col_byte);
    }

    const int64_t tile_linear =
        (static_cast<int64_t>(expert) * num_n_tiles + tile_n) * k_tiles + kt;
    dst_qweight_vec4[tile_linear * 32 + lane] = make_uint4(wx, wy, wz, ww);

    if (lane < 16) {
        const int32_t kg_sub = lane >> 3;  // 0 or 1
        const int32_t gs = lane & 7;       // 0..7
        const int32_t sr_a0 = INTERLEAVE_GATE_UP ? (tile_n * 16 + gs) : (tile_n * 32 + gs);
        const int32_t sr_a1 = sr_a0 + 8;
        const int32_t sr_b0 = INTERLEAVE_GATE_UP ? (half_n + tile_n * 16 + gs) : (tile_n * 32 + 16 + gs);
        const int32_t sr_b1 = sr_b0 + 8;

        const int64_t num_g = static_cast<int64_t>(K) >> 4;
        const int64_t exp_s_base = static_cast<int64_t>(expert) * N * num_g;
        const int64_t g_col = static_cast<int64_t>(kt) * 2 + kg_sub;

        const uint32_t s0 = static_cast<uint32_t>(__ldg(src_scale + exp_s_base + static_cast<int64_t>(sr_a0) * num_g + g_col));
        const uint32_t s1 = static_cast<uint32_t>(__ldg(src_scale + exp_s_base + static_cast<int64_t>(sr_a1) * num_g + g_col));
        const uint32_t s2 = static_cast<uint32_t>(__ldg(src_scale + exp_s_base + static_cast<int64_t>(sr_b0) * num_g + g_col));
        const uint32_t s3 = static_cast<uint32_t>(__ldg(src_scale + exp_s_base + static_cast<int64_t>(sr_b1) * num_g + g_col));
        dst_scale_vec4[tile_linear * 16 + lane] = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }
}

// =========================================================================
// 2. Skinny MoE NVFP4 W13 + Fused SwiGLU Kernel (M <= 8 per active expert)
//    SMEM: union(s_a[8][65] uint4 = 8,320 B, s_red[4][8][32] float = 4,096 B)
//          + s_cid[8] (32 B) + s_src[8] (32 B) + s_mcnt (4 B) = 8,388 B (8.19 KiB)
//    0 B LMEM, 0 B STACK, 4+ CTAs/SM occupancy on Tesla T10.
// =========================================================================
__global__ __launch_bounds__(kMoeThreads, 4)
void skinny_moe_nvfp4_w13_swiglu_kernel(
    const uint4* __restrict__ a_u4,
    const uint4* __restrict__ w13_vec4,
    const uint32_t* __restrict__ w13_scale_vec4,
    const float* __restrict__ w13_scale2,
    const uint32_t* __restrict__ sorted_ids,
    const uint32_t* __restrict__ expert_ids,
    const uint32_t* __restrict__ num_tokens_padded,
    const int32_t* __restrict__ compact_src_tokens,
    __half* __restrict__ out_act_fp16,
    int32_t max_blocks,
    int32_t block_size,
    int32_t compact_cap,
    int32_t num_local_experts,
    int32_t inter_size,
    int32_t hidden_size) {
    // K_TILE = 512 FP16 = 64 uint4 (+1 uint4 pad for conflict-reduced LDS.128) = 8,320 B.
    constexpr int kTileK = 512;
    constexpr int kTileU4 = kTileK / 8;  // 64
    union SharedBuf {
        uint4 s_a[8][kTileU4 + 1];        // 8 * 65 * 16 = 8,320 B
        float s_red[kMoeWarps][8][32];    // 4 * 8 * 32 * 4 = 4,096 B
    };
    __shared__ __align__(16) SharedBuf smem;
    __shared__ uint32_t s_cid[8];
    __shared__ int32_t s_src[8];
    __shared__ int32_t s_mcnt;

    const int32_t tile_n = static_cast<int32_t>(blockIdx.x);
    const int32_t blk = static_cast<int32_t>(blockIdx.y);
    const uint32_t padded = num_tokens_padded[0];
    const int32_t active_blocks = static_cast<int32_t>(padded / static_cast<uint32_t>(block_size));
    if (blk >= active_blocks || blk >= max_blocks) {
        return;
    }

    const uint32_t le_u = expert_ids[blk];
    if (le_u >= static_cast<uint32_t>(num_local_experts)) {
        return;
    }
    const int32_t le = static_cast<int32_t>(le_u);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;  // 0..7
    const int t = lane & 3;   // 0..3

    const int32_t num_n_tiles = inter_size >> 4;  // 16 inter channels (16 Gate + 16 Up) per tile
    const int32_t k_tiles = hidden_size >> 5;     // 32 K elements per step
    const int32_t k_u4_total = hidden_size >> 3;
    const float scale2 = (w13_scale2 != nullptr) ? __ldg(w13_scale2 + le) : 1.0f;

    const int64_t tile_base = (static_cast<int64_t>(le) * num_n_tiles + tile_n) * k_tiles;
    const uint4* w_tile_base = w13_vec4 + tile_base * 32;
    const uint32_t* s_tile_base = w13_scale_vec4 + tile_base * 16;
    const int32_t s_lane_off = ((t >> 1) << 3) | g;
    const uint4 zero_u4 = make_uint4(0u, 0u, 0u, 0u);

    for (int32_t s_base = 0; s_base < block_size; s_base += 8) {
        if (tid < 8) {
            const int32_t slot = s_base + tid;
            uint32_t cid = static_cast<uint32_t>(compact_cap);
            int32_t src_row = -1;
            if (slot < block_size) {
                cid = sorted_ids[static_cast<int64_t>(blk) * block_size + slot];
                if (cid < static_cast<uint32_t>(compact_cap)) {
                    src_row = (compact_src_tokens != nullptr)
                                  ? compact_src_tokens[cid]
                                  : static_cast<int32_t>(cid);
                }
            }
            s_cid[tid] = cid;
            s_src[tid] = src_row;
            const bool valid = (cid < static_cast<uint32_t>(compact_cap)) && (src_row >= 0);
            const uint32_t mask = __ballot_sync(0x000000ffu, valid);
            if (tid == 0) {
                s_mcnt = (mask == 0u) ? 0 : (32 - __clz(mask));
            }
        }
        __syncthreads();

        const int32_t m_chunk = s_mcnt;
        if (m_chunk <= 0) {
            break;
        }

        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
        float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;

        for (int32_t k_base = 0; k_base < hidden_size; k_base += kTileK) {
            const int32_t k_rem_u4 = k_u4_total - (k_base >> 3);
            const int32_t tile_u4_cnt = (k_rem_u4 < kTileU4) ? k_rem_u4 : kTileU4;
            const int32_t k_tile_start = k_base >> 5;
            const int32_t tile_kt_cnt = tile_u4_cnt >> 2;

            // Load [m_chunk, tile_u4_cnt] activations into SMEM (512 uint4 / 128 threads = 4 loads/thread).
#pragma unroll
            for (int32_t idx = tid; idx < 8 * kTileU4; idx += kMoeThreads) {
                const int32_t lm = idx >> 6;
                const int32_t ku = idx & 63;
                uint4 v = zero_u4;
                if (lm < m_chunk && ku < tile_u4_cnt) {
                    const int32_t src_row = s_src[lm];
                    if (src_row >= 0) {
                        v = __ldg(a_u4 + static_cast<int64_t>(src_row) * k_u4_total + (k_base >> 3) + ku);
                    }
                }
                smem.s_a[lm][ku] = v;
            }
            __syncthreads();

            for (int32_t kt_loc = warp; kt_loc < tile_kt_cnt; kt_loc += kMoeWarps) {
                const int32_t kt = k_tile_start + kt_loc;
                const uint4 w = ldcs_u4(w_tile_base + static_cast<int64_t>(kt) * 32 + lane);
                const uint32_t sc4 = ldcs_u32(s_tile_base + static_cast<int64_t>(kt) * 16 + s_lane_off);
                const uint4 x = smem.s_a[g][kt_loc * 4 + t];

                const __half2 sc_g0 = fp8_e4m3_to_h2_div256((sc4 >> 0) & 0xffu);
                const __half2 sc_g1 = fp8_e4m3_to_h2_div256((sc4 >> 8) & 0xffu);
                const __half2 sc_u0 = fp8_e4m3_to_h2_div256((sc4 >> 16) & 0xffu);
                const __half2 sc_u1 = fp8_e4m3_to_h2_div256((sc4 >> 24) & 0xffu);

                nvfp4_mma_16x8x32(g0, g1, g2, g3, w.x, w.y, sc_g0, sc_g1, x);
                nvfp4_mma_16x8x32(u0, u1, u2, u3, w.z, w.w, sc_u0, sc_u1, x);
            }
            __syncthreads();
        }

        // Epilogue: 4-warp Split-K reduction in aliased SMEM + fused scale2 + SwiGLU.
        const int m0 = t * 2;
        const int m1 = m0 + 1;
        smem.s_red[warp][m0][g]      = g0;
        smem.s_red[warp][m1][g]      = g1;
        smem.s_red[warp][m0][g + 8]  = g2;
        smem.s_red[warp][m1][g + 8]  = g3;
        smem.s_red[warp][m0][16 + g] = u0;
        smem.s_red[warp][m1][16 + g] = u1;
        smem.s_red[warp][m0][24 + g] = u2;
        smem.s_red[warp][m1][24 + g] = u3;
        __syncthreads();

        // 128 threads = 8 tokens x 16 intermediate channels -> 100% coalesced FP16 stores.
        const int lm = tid >> 4;
        const int lc = tid & 15;
        if (lm < m_chunk) {
            const uint32_t cid = s_cid[lm];
            if (cid < static_cast<uint32_t>(compact_cap)) {
                const float g_sum = ((smem.s_red[0][lm][lc] + smem.s_red[1][lm][lc]) +
                                     (smem.s_red[2][lm][lc] + smem.s_red[3][lm][lc])) * scale2;
                const float u_sum = ((smem.s_red[0][lm][16 + lc] + smem.s_red[1][lm][16 + lc]) +
                                     (smem.s_red[2][lm][16 + lc] + smem.s_red[3][lm][16 + lc])) * scale2;
                const float y = fast_silu_f32(g_sum) * u_sum;
                out_act_fp16[static_cast<int64_t>(cid) * inter_size + tile_n * 16 + lc] = __float2half_rn(y);
            }
        }

        if (m_chunk < 8 || s_base + 8 >= block_size) {
            break;
        }
        __syncthreads();
    }
}

// =========================================================================
// 3. Skinny MoE NVFP4 W2 + Router-Weight Reduce + Optional Shared Expert Residual
//    Output-stationary: 1 CTA owns 32 hidden cols across ALL M <= 8 tokens.
//    Zero cross-CTA races, zero intermediate w2 DRAM buffer, zero extra launches.
//    SMEM: s_a[8][33] uint4 (4,224 B) + s_warp_out[4][8][33] float (4,224 B)
//          + s_cid[8] (32 B) + s_src[8] (32 B) + s_rw[8] (32 B) + s_sg[8] (32 B)
//          + s_mcnt (4 B) = 8,580 B (8.38 KiB)
//    0 B LMEM, 0 B STACK, 4+ CTAs/SM occupancy on Tesla T10.
// =========================================================================
__global__ __launch_bounds__(kMoeThreads, 4)
void skinny_moe_nvfp4_w2_shared_reduce_kernel(
    const uint4* __restrict__ act_u4,
    const uint4* __restrict__ w2_vec4,
    const uint32_t* __restrict__ w2_scale_vec4,
    const float* __restrict__ w2_scale2,
    const uint32_t* __restrict__ sorted_ids,
    const uint32_t* __restrict__ expert_ids,
    const uint32_t* __restrict__ num_tokens_padded,
    const int32_t* __restrict__ compact_src_tokens,
    const float* __restrict__ compact_weights,
    const __half* __restrict__ shared_out_fp16,
    const __half* __restrict__ shared_gate_logit,
    __half* __restrict__ out_hidden_fp16,
    int32_t num_tokens,
    int32_t max_blocks,
    int32_t block_size,
    int32_t compact_cap,
    int32_t num_local_experts,
    int32_t hidden_size,
    int32_t inter_size) {
    // K_TILE = 256 FP16 = 32 uint4 (+1 uint4 pad) = 4,224 B. Covers full Qwen4 EP4 local_inter=128 in 1 pass!
    constexpr int kTileK = 256;
    constexpr int kTileU4 = kTileK / 8;  // 32
    __shared__ __align__(16) uint4 s_a[8][kTileU4 + 1];        // 4,224 B
    __shared__ __align__(16) float s_warp_out[kMoeWarps][8][33];  // 4,224 B
    __shared__ uint32_t s_cid[8];
    __shared__ int32_t s_src[8];
    __shared__ float s_rw[8];
    __shared__ float s_sg[8];
    __shared__ int32_t s_mcnt;

    const int32_t tile_n = static_cast<int32_t>(blockIdx.x);
    const int32_t n_base = tile_n * 32;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;  // 0..7
    const int t = lane & 3;   // 0..3

    // Zero per-warp output accumulators (4 * 8 * 33 = 1,056 floats).
    float* s_out_flat = &s_warp_out[0][0][0];
    for (int i = tid; i < kMoeWarps * 8 * 33; i += kMoeThreads) {
        s_out_flat[i] = 0.0f;
    }
    if (tid < 8) {
        float sg = 0.0f;
        if (tid < num_tokens && shared_out_fp16 != nullptr) {
            sg = (shared_gate_logit != nullptr)
                     ? fast_sigmoid_f32(__half2float(__ldg(shared_gate_logit + tid)))
                     : 1.0f;
        }
        s_sg[tid] = sg;
    }
    __syncthreads();

    const uint32_t padded = num_tokens_padded[0];
    int32_t active_blocks = static_cast<int32_t>(padded / static_cast<uint32_t>(block_size));
    if (active_blocks > max_blocks) {
        active_blocks = max_blocks;
    }

    const int32_t num_n_tiles = hidden_size >> 5;  // 32 hidden cols per tile
    const int32_t k_tiles = inter_size >> 5;       // 32 inter cols per step
    const int32_t k_u4_total = inter_size >> 3;
    const int32_t s_lane_off = ((t >> 1) << 3) | g;
    const uint4 zero_u4 = make_uint4(0u, 0u, 0u, 0u);

    for (int32_t blk = 0; blk < active_blocks; ++blk) {
        const uint32_t le_u = expert_ids[blk];
        if (le_u >= static_cast<uint32_t>(num_local_experts)) {
            continue;
        }
        const int32_t le = static_cast<int32_t>(le_u);
        const float scale2 = (w2_scale2 != nullptr) ? __ldg(w2_scale2 + le) : 1.0f;

        const int64_t tile_base = (static_cast<int64_t>(le) * num_n_tiles + tile_n) * k_tiles;
        const uint4* w_tile_base = w2_vec4 + tile_base * 32;
        const uint32_t* s_tile_base = w2_scale_vec4 + tile_base * 16;

        for (int32_t s_base = 0; s_base < block_size; s_base += 8) {
            if (tid < 8) {
                const int32_t slot = s_base + tid;
                uint32_t cid = static_cast<uint32_t>(compact_cap);
                int32_t src_tok = -1;
                float rw = 0.0f;
                if (slot < block_size) {
                    cid = sorted_ids[static_cast<int64_t>(blk) * block_size + slot];
                    if (cid < static_cast<uint32_t>(compact_cap)) {
                        src_tok = compact_src_tokens[cid];
                        rw = (compact_weights != nullptr) ? compact_weights[cid] : 1.0f;
                    }
                }
                s_cid[tid] = cid;
                s_src[tid] = src_tok;
                s_rw[tid] = rw * scale2;
                const bool valid =
                    (cid < static_cast<uint32_t>(compact_cap)) && (src_tok >= 0) && (src_tok < num_tokens);
                const uint32_t mask = __ballot_sync(0x000000ffu, valid);
                if (tid == 0) {
                    s_mcnt = (mask == 0u) ? 0 : (32 - __clz(mask));
                }
            }
            __syncthreads();

            const int32_t m_chunk = s_mcnt;
            if (m_chunk <= 0) {
                break;
            }

            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;

            for (int32_t k_base = 0; k_base < inter_size; k_base += kTileK) {
                const int32_t k_rem_u4 = k_u4_total - (k_base >> 3);
                const int32_t tile_u4_cnt = (k_rem_u4 < kTileU4) ? k_rem_u4 : kTileU4;
                const int32_t k_tile_start = k_base >> 5;
                const int32_t tile_kt_cnt = tile_u4_cnt >> 2;

                // Load [m_chunk, tile_u4_cnt] intermediate activations (256 uint4 / 128 threads = 2 loads/thread).
#pragma unroll
                for (int32_t idx = tid; idx < 8 * kTileU4; idx += kMoeThreads) {
                    const int32_t lm = idx >> 5;
                    const int32_t ku = idx & 31;
                    uint4 v = zero_u4;
                    if (lm < m_chunk && ku < tile_u4_cnt) {
                        const uint32_t cid = s_cid[lm];
                        if (cid < static_cast<uint32_t>(compact_cap)) {
                            v = __ldg(act_u4 + static_cast<int64_t>(cid) * k_u4_total + (k_base >> 3) + ku);
                        }
                    }
                    s_a[lm][ku] = v;
                }
                __syncthreads();

                for (int32_t kt_loc = warp; kt_loc < tile_kt_cnt; kt_loc += kMoeWarps) {
                    const int32_t kt = k_tile_start + kt_loc;
                    const uint4 w = ldcs_u4(w_tile_base + static_cast<int64_t>(kt) * 32 + lane);
                    const uint32_t sc4 = ldcs_u32(s_tile_base + static_cast<int64_t>(kt) * 16 + s_lane_off);
                    const uint4 x = s_a[g][kt_loc * 4 + t];

                    const __half2 sc_a0 = fp8_e4m3_to_h2_div256((sc4 >> 0) & 0xffu);
                    const __half2 sc_a1 = fp8_e4m3_to_h2_div256((sc4 >> 8) & 0xffu);
                    const __half2 sc_b0 = fp8_e4m3_to_h2_div256((sc4 >> 16) & 0xffu);
                    const __half2 sc_b1 = fp8_e4m3_to_h2_div256((sc4 >> 24) & 0xffu);

                    nvfp4_mma_16x8x32(a0, a1, a2, a3, w.x, w.y, sc_a0, sc_a1, x);
                    nvfp4_mma_16x8x32(b0, b1, b2, b3, w.z, w.w, sc_b0, sc_b1, x);
                }
                __syncthreads();
            }

            // Accumulate weighted expert contribution into this warp's private SMEM output slice.
            const int m0 = t * 2;
            const int m1 = m0 + 1;
            if (m0 < m_chunk) {
                const int32_t tok0 = s_src[m0];
                if (tok0 >= 0 && tok0 < num_tokens) {
                    const float rw0 = s_rw[m0];
                    atomicAdd(&s_warp_out[warp][tok0][g],      a0 * rw0);
                    atomicAdd(&s_warp_out[warp][tok0][g + 8],  a2 * rw0);
                    atomicAdd(&s_warp_out[warp][tok0][g + 16], b0 * rw0);
                    atomicAdd(&s_warp_out[warp][tok0][g + 24], b2 * rw0);
                }
            }
            if (m1 < m_chunk) {
                const int32_t tok1 = s_src[m1];
                if (tok1 >= 0 && tok1 < num_tokens) {
                    const float rw1 = s_rw[m1];
                    atomicAdd(&s_warp_out[warp][tok1][g],      a1 * rw1);
                    atomicAdd(&s_warp_out[warp][tok1][g + 8],  a3 * rw1);
                    atomicAdd(&s_warp_out[warp][tok1][g + 16], b1 * rw1);
                    atomicAdd(&s_warp_out[warp][tok1][g + 24], b3 * rw1);
                }
            }

            if (m_chunk < 8 || s_base + 8 >= block_size) {
                break;
            }
            __syncthreads();
        }
        __syncthreads();
    }

    // Final epilogue: reduce across 4 Split-K warps, fuse optional gated shared expert, store FP16.
    const int ln = tid & 31;  // 0..31 contiguous hidden col
    const int base_m = tid >> 5;  // 0..3
    const int32_t col = n_base + ln;
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int m = base_m + pass * 4;
        if (m < num_tokens && col < hidden_size) {
            float sum = (s_warp_out[0][m][ln] + s_warp_out[1][m][ln]) +
                        (s_warp_out[2][m][ln] + s_warp_out[3][m][ln]);
            if (shared_out_fp16 != nullptr) {
                const float sh = __half2float(__ldg(
                    shared_out_fp16 + static_cast<int64_t>(m) * hidden_size + col));
                sum = fmaf(s_sg[m], sh, sum);
            }
            out_hidden_fp16[static_cast<int64_t>(m) * hidden_size + col] = __float2half_rn(sum);
        }
    }
}

}  // namespace

extern "C" Sm75Status sm75_nvfp4_repack_vec4(
    const uint8_t* src_qweight,
    const uint8_t* src_scale,
    void* dst_qweight_vec4,
    void* dst_scale_vec4,
    int32_t num_experts,
    int32_t N,
    int32_t K,
    int32_t interleave_gate_up,
    Sm75Stream stream) {
    if (src_qweight == nullptr || src_scale == nullptr ||
        dst_qweight_vec4 == nullptr || dst_scale_vec4 == nullptr) {
        return SM75_ERR_INVALID_ARG;
    }
    if (num_experts <= 0 || N <= 0 || K <= 0 || (N % 32) != 0 || (K % 32) != 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (!is_aligned_16(dst_qweight_vec4) || !is_aligned_4(dst_scale_vec4)) {
        return SM75_ERR_INVALID_ARG;
    }

    const int32_t num_n_tiles = N >> 5;
    const int32_t k_tiles = K >> 5;
    const dim3 grid(
        static_cast<unsigned int>(num_n_tiles),
        static_cast<unsigned int>((k_tiles + kMoeWarps - 1) / kMoeWarps),
        static_cast<unsigned int>(num_experts));
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    const bool aligned_src = is_aligned_4(src_qweight);

    if (interleave_gate_up != 0) {
        if (aligned_src) {
            nvfp4_repack_vec4_kernel<true, true><<<grid, kMoeThreads, 0, cu_stream>>>(
                src_qweight,
                src_scale,
                static_cast<uint4*>(dst_qweight_vec4),
                static_cast<uint32_t*>(dst_scale_vec4),
                N, K, num_n_tiles, k_tiles);
        } else {
            nvfp4_repack_vec4_kernel<true, false><<<grid, kMoeThreads, 0, cu_stream>>>(
                src_qweight,
                src_scale,
                static_cast<uint4*>(dst_qweight_vec4),
                static_cast<uint32_t*>(dst_scale_vec4),
                N, K, num_n_tiles, k_tiles);
        }
    } else {
        if (aligned_src) {
            nvfp4_repack_vec4_kernel<false, true><<<grid, kMoeThreads, 0, cu_stream>>>(
                src_qweight,
                src_scale,
                static_cast<uint4*>(dst_qweight_vec4),
                static_cast<uint32_t*>(dst_scale_vec4),
                N, K, num_n_tiles, k_tiles);
        } else {
            nvfp4_repack_vec4_kernel<false, false><<<grid, kMoeThreads, 0, cu_stream>>>(
                src_qweight,
                src_scale,
                static_cast<uint4*>(dst_qweight_vec4),
                static_cast<uint32_t*>(dst_scale_vec4),
                N, K, num_n_tiles, k_tiles);
        }
    }
    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_skinny_moe_nvfp4_w13_swiglu(
    const void* a_fp16,
    const void* w13_vec4,
    const void* w13_scale_vec4,
    const float* w13_scale2,
    const uint32_t* sorted_ids,
    const uint32_t* expert_ids,
    const uint32_t* num_tokens_padded,
    const int32_t* compact_src_tokens,
    void* out_act_fp16,
    int32_t max_blocks,
    int32_t block_size,
    int32_t compact_cap,
    int32_t num_local_experts,
    int32_t inter_size,
    int32_t hidden_size,
    Sm75Stream stream) {
    if (a_fp16 == nullptr || w13_vec4 == nullptr || w13_scale_vec4 == nullptr ||
        sorted_ids == nullptr || expert_ids == nullptr ||
        num_tokens_padded == nullptr || out_act_fp16 == nullptr) {
        return SM75_ERR_INVALID_ARG;
    }
    if (max_blocks < 0 || block_size <= 0 || compact_cap < 0 ||
        num_local_experts <= 0 || inter_size <= 0 || hidden_size <= 0 ||
        (inter_size % 16) != 0 || (hidden_size % 32) != 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (!is_aligned_16(a_fp16) || !is_aligned_16(w13_vec4) || !is_aligned_4(w13_scale_vec4)) {
        return SM75_ERR_INVALID_ARG;
    }
    if (max_blocks == 0 || compact_cap == 0) {
        return SM75_OK;
    }

    const int32_t num_n_tiles = inter_size >> 4;
    const dim3 grid(
        static_cast<unsigned int>(num_n_tiles),
        static_cast<unsigned int>(max_blocks));
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);

    skinny_moe_nvfp4_w13_swiglu_kernel<<<grid, kMoeThreads, 0, cu_stream>>>(
        static_cast<const uint4*>(a_fp16),
        static_cast<const uint4*>(w13_vec4),
        static_cast<const uint32_t*>(w13_scale_vec4),
        w13_scale2,
        sorted_ids,
        expert_ids,
        num_tokens_padded,
        compact_src_tokens,
        static_cast<__half*>(out_act_fp16),
        max_blocks,
        block_size,
        compact_cap,
        num_local_experts,
        inter_size,
        hidden_size);
    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_skinny_moe_nvfp4_w2_shared_reduce(
    const void* act_fp16,
    const void* w2_vec4,
    const void* w2_scale_vec4,
    const float* w2_scale2,
    const uint32_t* sorted_ids,
    const uint32_t* expert_ids,
    const uint32_t* num_tokens_padded,
    const int32_t* compact_src_tokens,
    const float* compact_weights,
    const void* shared_out_fp16,
    const void* shared_gate_logit,
    void* out_hidden_fp16,
    int32_t num_tokens,
    int32_t top_k,
    int32_t max_blocks,
    int32_t block_size,
    int32_t compact_cap,
    int32_t num_local_experts,
    int32_t hidden_size,
    int32_t inter_size,
    Sm75Stream stream) {
    if (act_fp16 == nullptr || w2_vec4 == nullptr || w2_scale_vec4 == nullptr ||
        sorted_ids == nullptr || expert_ids == nullptr || num_tokens_padded == nullptr ||
        compact_src_tokens == nullptr || out_hidden_fp16 == nullptr) {
        return SM75_ERR_INVALID_ARG;
    }
    if (num_tokens < 0 || top_k <= 0 || top_k > 16 || max_blocks < 0 ||
        block_size <= 0 || compact_cap < 0 || num_local_experts <= 0 ||
        hidden_size <= 0 || inter_size <= 0 ||
        (hidden_size % 32) != 0 || (inter_size % 32) != 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (num_tokens == 0) {
        return SM75_OK;
    }
    if (num_tokens > 8) {
        return SM75_ERR_UNSUPPORTED;
    }
    if (!is_aligned_16(act_fp16) || !is_aligned_16(w2_vec4) || !is_aligned_4(w2_scale_vec4)) {
        return SM75_ERR_INVALID_ARG;
    }

    const int32_t num_n_tiles = hidden_size >> 5;
    const dim3 grid(static_cast<unsigned int>(num_n_tiles));
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);

    skinny_moe_nvfp4_w2_shared_reduce_kernel<<<grid, kMoeThreads, 0, cu_stream>>>(
        static_cast<const uint4*>(act_fp16),
        static_cast<const uint4*>(w2_vec4),
        static_cast<const uint32_t*>(w2_scale_vec4),
        w2_scale2,
        sorted_ids,
        expert_ids,
        num_tokens_padded,
        compact_src_tokens,
        compact_weights,
        static_cast<const __half*>(shared_out_fp16),
        static_cast<const __half*>(shared_gate_logit),
        static_cast<__half*>(out_hidden_fp16),
        num_tokens,
        max_blocks,
        block_size,
        compact_cap,
        num_local_experts,
        hidden_size,
        inter_size);
    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}
