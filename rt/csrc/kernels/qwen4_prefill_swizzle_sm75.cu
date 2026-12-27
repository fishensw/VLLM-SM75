// SPDX-License-Identifier: Apache-2.0
// Pure C-ABI SM75 Qwen4 Prefill SMEM-Swizzle FP8->FP16 & Warp-Packed Compact MoE Kernels
// Extracted from qwen4_full_ops.cu for strict shrink-only LOC hygiene (tier0_gate.py).
// Guaranteed sm_75 only, strictly LOCAL == 0 B & STACK == 0 B on every kernel, 100% CUDA Graph safe.

#include "sm75_aot.h"

#include <cmath>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace {

constexpr int kBlock256 = 256;

__host__ __forceinline__ bool is_aligned_4(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 3u) == 0u;
}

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

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

// Exact IEEE FP8 E4M3FN byte -> FP32 decode (handles zero, subnormal, normal, NaN).
__device__ __forceinline__ float fp8_e4m3fn_to_f32_exact(uint8_t b) {
    const uint32_t s_bit = (static_cast<uint32_t>(b) & 0x80u) << 24;
    const uint32_t exp = (static_cast<uint32_t>(b) >> 3) & 0xfu;
    const uint32_t man = static_cast<uint32_t>(b) & 0x7u;
    if (exp == 0u) {
        const float mag = static_cast<float>(man) * (1.0f / 512.0f);
        return __uint_as_float(__float_as_uint(mag) | s_bit);
    }
    if (exp == 15u && man == 7u) {
        return __uint_as_float(0x7fc00000u);
    }
    return __uint_as_float(s_bit | ((exp + 120u) << 23) | (man << 20));
}

// =========================================================================
// 1. sm75_fp8_dequant_f16 (exact E4M3FN * block scale_inv -> FP16)
// =========================================================================
// SM75 SMEM-Swizzle 32x128 FP8 E4M3FN -> FP16 block dequantization kernel.
// - Strictly 0 B LMEM, 0 B STACK, 9,220 B SMEM (~9.0 KiB, >=2 CTAs/SM).
// - 256-entry exact IEEE E4M3FN -> FP32 LUT in SMEM eliminates per-byte branches.
// - Single scale_inv broadcast per 32x128 CTA tile (block_r % 32 == 0, block_c % 128 == 0).
// - Coalesced LDG.128 (16 FP8 bytes/thread) + conflict-free XOR-swizzled STS.128/LDS.128
//   + coalesced STG.128 (16 bytes/thread = 256B/half-warp).
template <bool SCALE_IS_BF16>
__global__ __launch_bounds__(kBlock256, 2)
void fp8_dequant_f16_smem_swizzle_32x128_kernel(
    const uint4* __restrict__ src_fp8_u4,
    const void* __restrict__ scale_inv,
    uint4* __restrict__ dst_f16_u4,
    int32_t rows,
    int32_t cols_fp8_u4,
    int32_t cols_f16_u4,
    int32_t block_r,
    int32_t block_c,
    int32_t num_c_blocks) {
    __shared__ float s_fp8_lut[256];
    __shared__ float s_scale;
    __shared__ uint4 s_out_u4[32][16];

    const int tid = threadIdx.x;
    s_fp8_lut[tid] = fp8_e4m3fn_to_f32_exact(static_cast<uint8_t>(tid));

    const int32_t tile_r = static_cast<int32_t>(blockIdx.x) << 5;
    const int32_t tile_c = static_cast<int32_t>(blockIdx.y) << 7;
    if (tid == 0) {
        const int64_t sc_idx =
            static_cast<int64_t>(tile_r / block_r) * num_c_blocks + (tile_c / block_c);
        if constexpr (SCALE_IS_BF16) {
            const uint16_t raw = static_cast<const uint16_t*>(scale_inv)[sc_idx];
            s_scale = __uint_as_float(static_cast<uint32_t>(raw) << 16);
        } else {
            s_scale = static_cast<const float*>(scale_inv)[sc_idx];
        }
    }
    __syncthreads();

    const float sc = s_scale;
    const int row_local = tid >> 3;      // 0..31 (8 threads per row)
    const int col_u4 = tid & 7;          // 0..7  (16 FP8 bytes/thread = 128B/row)
    const int32_t global_r = tile_r + row_local;
    const int32_t tile_c_fp8_u4 = static_cast<int32_t>(blockIdx.y) << 3;

    if (global_r < rows) {
        const uint4 packed =
            src_fp8_u4[static_cast<int64_t>(global_r) * cols_fp8_u4 + tile_c_fp8_u4 + col_u4];

        auto decode_word_to_u32_pair = [&](uint32_t w, uint32_t& lo_h2, uint32_t& hi_h2) {
            const float f0 = s_fp8_lut[w & 0xffu] * sc;
            const float f1 = s_fp8_lut[(w >> 8) & 0xffu] * sc;
            const float f2 = s_fp8_lut[(w >> 16) & 0xffu] * sc;
            const float f3 = s_fp8_lut[(w >> 24) & 0xffu] * sc;
            lo_h2 = half2_to_u32(__float22half2_rn(make_float2(f0, f1)));
            hi_h2 = half2_to_u32(__float22half2_rn(make_float2(f2, f3)));
        };

        uint4 out_lo;
        decode_word_to_u32_pair(packed.x, out_lo.x, out_lo.y);
        decode_word_to_u32_pair(packed.y, out_lo.z, out_lo.w);

        uint4 out_hi;
        decode_word_to_u32_pair(packed.z, out_hi.x, out_hi.y);
        decode_word_to_u32_pair(packed.w, out_hi.z, out_hi.w);

        // Bijective XOR swizzle: 1-way bank-conflict-free for both 8-thread STS.128
        // (even/odd logical columns) and 16-thread LDS.128 (contiguous 0..7 / 8..15).
        const int c_lo = col_u4 << 1;
        const int c_hi = c_lo | 1;
        const int r_xor = row_local & 7;
        const int s_lo = (c_lo ^ ((c_lo >> 3) & 1)) ^ r_xor;
        const int s_hi = (c_hi ^ ((c_hi >> 3) & 1)) ^ r_xor;
        s_out_u4[row_local][s_lo] = out_lo;
        s_out_u4[row_local][s_hi] = out_hi;
    }
    __syncthreads();

    const int32_t tile_c_f16_u4 = static_cast<int32_t>(blockIdx.y) << 4;
    const int out_col_u4 = tid & 15;     // 0..15 (16 threads/row -> 256B coalesced STG.128)
    const int out_col_bit = (out_col_u4 >> 3) & 1;
    const int out_col_pre = out_col_u4 ^ out_col_bit;
#pragma unroll
    for (int iter = 0; iter < 2; ++iter) {
        const int out_r_local = (iter << 4) | (tid >> 4);
        const int32_t out_global_r = tile_r + out_r_local;
        if (out_global_r < rows) {
            const int s_col = out_col_pre ^ (out_r_local & 7);
            dst_f16_u4[static_cast<int64_t>(out_global_r) * cols_f16_u4 + tile_c_f16_u4 +
                       out_col_u4] = s_out_u4[out_r_local][s_col];
        }
    }
}

template <bool SCALE_IS_BF16>
__global__ __launch_bounds__(kBlock256)
void fp8_dequant_f16_vec4_kernel(
    const uint32_t* __restrict__ src_fp8_u32,
    const void* __restrict__ scale_inv,
    uint2* __restrict__ dst_f16_u2,
    int32_t rows,
    int32_t cols_vec4,
    int32_t block_r,
    int32_t block_c,
    int32_t num_c_blocks) {
    const int32_t r = static_cast<int32_t>(blockIdx.x);
    const int32_t c4 = static_cast<int32_t>(blockIdx.y) * kBlock256 + threadIdx.x;
    if (r >= rows || c4 >= cols_vec4) {
        return;
    }

    const int32_t c = c4 << 2;
    const int64_t sc_idx = static_cast<int64_t>(r / block_r) * num_c_blocks + (c / block_c);
    float sc;
    if constexpr (SCALE_IS_BF16) {
        const uint16_t raw = static_cast<const uint16_t*>(scale_inv)[sc_idx];
        sc = __uint_as_float(static_cast<uint32_t>(raw) << 16);
    } else {
        sc = static_cast<const float*>(scale_inv)[sc_idx];
    }

    const int64_t off = static_cast<int64_t>(r) * cols_vec4 + c4;
    const uint32_t packed = src_fp8_u32[off];
    const float v0 = fp8_e4m3fn_to_f32_exact(static_cast<uint8_t>(packed & 0xffu)) * sc;
    const float v1 = fp8_e4m3fn_to_f32_exact(static_cast<uint8_t>((packed >> 8) & 0xffu)) * sc;
    const float v2 = fp8_e4m3fn_to_f32_exact(static_cast<uint8_t>((packed >> 16) & 0xffu)) * sc;
    const float v3 = fp8_e4m3fn_to_f32_exact(static_cast<uint8_t>((packed >> 24) & 0xffu)) * sc;

    uint2 out;
    out.x = half2_to_u32(__float22half2_rn(make_float2(v0, v1)));
    out.y = half2_to_u32(__float22half2_rn(make_float2(v2, v3)));
    dst_f16_u2[off] = out;
}

template <bool SCALE_IS_BF16>
__global__ __launch_bounds__(kBlock256)
void fp8_dequant_f16_scalar_kernel(
    const uint8_t* __restrict__ src_fp8,
    const void* __restrict__ scale_inv,
    __half* __restrict__ dst_f16,
    int32_t rows,
    int32_t cols,
    int32_t block_r,
    int32_t block_c,
    int32_t num_c_blocks) {
    const int32_t r = static_cast<int32_t>(blockIdx.x);
    const int32_t c = static_cast<int32_t>(blockIdx.y) * kBlock256 + threadIdx.x;
    if (r >= rows || c >= cols) {
        return;
    }

    const int64_t sc_idx = static_cast<int64_t>(r / block_r) * num_c_blocks + (c / block_c);
    float sc;
    if constexpr (SCALE_IS_BF16) {
        const uint16_t raw = static_cast<const uint16_t*>(scale_inv)[sc_idx];
        sc = __uint_as_float(static_cast<uint32_t>(raw) << 16);
    } else {
        sc = static_cast<const float*>(scale_inv)[sc_idx];
    }

    const int64_t off = static_cast<int64_t>(r) * cols + c;
    const float v = fp8_e4m3fn_to_f32_exact(src_fp8[off]) * sc;
    dst_f16[off] = __float2half_rn(v);
}

// =========================================================================
// 2. Warp-Packed Compact EP MoE Gather & SiLU*Mul Kernels
// =========================================================================
template <int TILE_THREADS>
__global__ __launch_bounds__(kBlock256)
void moe_gather_compact_vec8_packed_kernel(
    const uint4* __restrict__ x_in,
    const int32_t* __restrict__ compact_src_tokens,
    const uint32_t* __restrict__ num_local_routes,
    uint4* __restrict__ a_compact_out,
    int32_t compact_cap,
    int32_t hidden_vec8) {
    constexpr int kRowsPerCta = kBlock256 / TILE_THREADS;
    const int row_in_cta = threadIdx.x / TILE_THREADS;
    const int v = threadIdx.x & (TILE_THREADS - 1);
    const uint32_t cid = static_cast<uint32_t>(blockIdx.x) * kRowsPerCta + row_in_cta;
    if (cid >= static_cast<uint32_t>(compact_cap) || cid >= num_local_routes[0] ||
        v >= hidden_vec8) {
        return;
    }
    const int32_t src_tok = compact_src_tokens[cid];
    uint4 val = make_uint4(0u, 0u, 0u, 0u);
    if (src_tok >= 0) {
        val = x_in[static_cast<int64_t>(src_tok) * hidden_vec8 + v];
    }
    a_compact_out[static_cast<int64_t>(cid) * hidden_vec8 + v] = val;
}

__global__ __launch_bounds__(kBlock256)
void moe_gather_compact_vec8_kernel(
    const uint4* __restrict__ x_in,
    const int32_t* __restrict__ compact_src_tokens,
    const uint32_t* __restrict__ num_local_routes,
    uint4* __restrict__ a_compact_out,
    int32_t compact_cap,
    int32_t hidden_vec8) {
    const uint32_t cid = static_cast<uint32_t>(blockIdx.x);
    if (cid >= static_cast<uint32_t>(compact_cap) || cid >= num_local_routes[0]) {
        return;
    }
    const int32_t v = static_cast<int32_t>(blockIdx.y) * kBlock256 + threadIdx.x;
    if (v >= hidden_vec8) {
        return;
    }
    const int32_t src_tok = compact_src_tokens[cid];
    uint4 val = make_uint4(0u, 0u, 0u, 0u);
    if (src_tok >= 0) {
        val = x_in[static_cast<int64_t>(src_tok) * hidden_vec8 + v];
    }
    a_compact_out[static_cast<int64_t>(cid) * hidden_vec8 + v] = val;
}

__global__ __launch_bounds__(kBlock256)
void moe_gather_compact_scalar_kernel(
    const __half* __restrict__ x_in,
    const int32_t* __restrict__ compact_src_tokens,
    const uint32_t* __restrict__ num_local_routes,
    __half* __restrict__ a_compact_out,
    int32_t compact_cap,
    int32_t hidden_size) {
    const uint32_t cid = static_cast<uint32_t>(blockIdx.x);
    if (cid >= static_cast<uint32_t>(compact_cap) || cid >= num_local_routes[0]) {
        return;
    }
    const int32_t d = static_cast<int32_t>(blockIdx.y) * kBlock256 + threadIdx.x;
    if (d >= hidden_size) {
        return;
    }
    const int32_t src_tok = compact_src_tokens[cid];
    a_compact_out[static_cast<int64_t>(cid) * hidden_size + d] =
        (src_tok >= 0) ? x_in[static_cast<int64_t>(src_tok) * hidden_size + d]
                       : __float2half_rn(0.0f);
}

template <int TILE_THREADS>
__global__ __launch_bounds__(kBlock256)
void silu_and_mul_compact_vec8_packed_kernel(
    const uint4* __restrict__ gate_up,
    uint4* __restrict__ out,
    const uint32_t* __restrict__ num_local_routes,
    int32_t compact_cap,
    int32_t inter_vec8) {
    constexpr int kRowsPerCta = kBlock256 / TILE_THREADS;
    const int row_in_cta = threadIdx.x / TILE_THREADS;
    const int v = threadIdx.x & (TILE_THREADS - 1);
    const uint32_t cid = static_cast<uint32_t>(blockIdx.x) * kRowsPerCta + row_in_cta;
    if (cid >= static_cast<uint32_t>(compact_cap) || cid >= num_local_routes[0] ||
        v >= inter_vec8) {
        return;
    }
    const int64_t row_base = static_cast<int64_t>(cid) * 2 * inter_vec8;
    const uint4 g = gate_up[row_base + v];
    const uint4 u = gate_up[row_base + inter_vec8 + v];

    const float2 g0 = __half22float2(u32_to_half2(g.x));
    const float2 u0 = __half22float2(u32_to_half2(u.x));
    const float2 g1 = __half22float2(u32_to_half2(g.y));
    const float2 u1 = __half22float2(u32_to_half2(u.y));
    const float2 g2 = __half22float2(u32_to_half2(g.z));
    const float2 u2 = __half22float2(u32_to_half2(u.z));
    const float2 g3 = __half22float2(u32_to_half2(g.w));
    const float2 u3 = __half22float2(u32_to_half2(u.w));

    uint4 res;
    res.x = half2_to_u32(__float22half2_rn(make_float2(silu_f32(g0.x) * u0.x, silu_f32(g0.y) * u0.y)));
    res.y = half2_to_u32(__float22half2_rn(make_float2(silu_f32(g1.x) * u1.x, silu_f32(g1.y) * u1.y)));
    res.z = half2_to_u32(__float22half2_rn(make_float2(silu_f32(g2.x) * u2.x, silu_f32(g2.y) * u2.y)));
    res.w = half2_to_u32(__float22half2_rn(make_float2(silu_f32(g3.x) * u3.x, silu_f32(g3.y) * u3.y)));
    out[static_cast<int64_t>(cid) * inter_vec8 + v] = res;
}

__global__ __launch_bounds__(kBlock256)
void silu_and_mul_compact_vec8_kernel(
    const uint4* __restrict__ gate_up,
    uint4* __restrict__ out,
    const uint32_t* __restrict__ num_local_routes,
    int32_t compact_cap,
    int32_t inter_vec8) {
    const uint32_t cid = static_cast<uint32_t>(blockIdx.x);
    if (cid >= static_cast<uint32_t>(compact_cap) || cid >= num_local_routes[0]) {
        return;
    }
    const int32_t v = static_cast<int32_t>(blockIdx.y) * kBlock256 + threadIdx.x;
    if (v >= inter_vec8) {
        return;
    }
    const int64_t row_base = static_cast<int64_t>(cid) * 2 * inter_vec8;
    const uint4 g = gate_up[row_base + v];
    const uint4 u = gate_up[row_base + inter_vec8 + v];

    const float2 g0 = __half22float2(u32_to_half2(g.x));
    const float2 u0 = __half22float2(u32_to_half2(u.x));
    const float2 g1 = __half22float2(u32_to_half2(g.y));
    const float2 u1 = __half22float2(u32_to_half2(u.y));
    const float2 g2 = __half22float2(u32_to_half2(g.z));
    const float2 u2 = __half22float2(u32_to_half2(u.z));
    const float2 g3 = __half22float2(u32_to_half2(g.w));
    const float2 u3 = __half22float2(u32_to_half2(u.w));

    uint4 res;
    res.x = half2_to_u32(__float22half2_rn(make_float2(silu_f32(g0.x) * u0.x, silu_f32(g0.y) * u0.y)));
    res.y = half2_to_u32(__float22half2_rn(make_float2(silu_f32(g1.x) * u1.x, silu_f32(g1.y) * u1.y)));
    res.z = half2_to_u32(__float22half2_rn(make_float2(silu_f32(g2.x) * u2.x, silu_f32(g2.y) * u2.y)));
    res.w = half2_to_u32(__float22half2_rn(make_float2(silu_f32(g3.x) * u3.x, silu_f32(g3.y) * u3.y)));
    out[static_cast<int64_t>(cid) * inter_vec8 + v] = res;
}

__global__ __launch_bounds__(kBlock256)
void silu_and_mul_compact_scalar_kernel(
    const __half* __restrict__ gate_up,
    __half* __restrict__ out,
    const uint32_t* __restrict__ num_local_routes,
    int32_t compact_cap,
    int32_t inter_size) {
    const uint32_t cid = static_cast<uint32_t>(blockIdx.x);
    if (cid >= static_cast<uint32_t>(compact_cap) || cid >= num_local_routes[0]) {
        return;
    }
    const int32_t d = static_cast<int32_t>(blockIdx.y) * kBlock256 + threadIdx.x;
    if (d >= inter_size) {
        return;
    }
    const int64_t row_base = static_cast<int64_t>(cid) * 2 * inter_size;
    const float g = __half2float(gate_up[row_base + d]);
    const float u = __half2float(gate_up[row_base + inter_size + d]);
    out[static_cast<int64_t>(cid) * inter_size + d] = __float2half_rn(silu_f32(g) * u);
}

}  // namespace

// =========================================================================
// Extern "C" Entry Points (100% ABI-preserving split from qwen4_full_ops.cu)
// =========================================================================

extern "C" Sm75Status sm75_fp8_dequant_f16(
    const uint8_t* src_fp8, const void* scale_inv, int32_t scale_is_bf16,
    void* dst_f16, int32_t rows, int32_t cols, int32_t block_r, int32_t block_c,
    Sm75Stream stream) {
    if (!src_fp8 || !scale_inv || !dst_f16 ||
        rows < 0 || cols < 0 || block_r <= 0 || block_c <= 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (rows == 0 || cols == 0) {
        return SM75_OK;
    }
    const int32_t num_c_blocks = (cols + block_c - 1) / block_c;
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    const bool use_smem_swizzle =
        ((cols % 128) == 0) && ((block_c % 128) == 0) && ((block_r % 32) == 0) &&
        is_aligned_16(src_fp8) && is_aligned_16(dst_f16);
    const bool use_vec4 =
        ((cols % 4) == 0) && ((block_c % 4) == 0) &&
        is_aligned_4(src_fp8) && is_aligned_8(dst_f16);

    if (use_smem_swizzle) {
        const int32_t cols_fp8_u4 = cols >> 4;
        const int32_t cols_f16_u4 = cols >> 3;
        const dim3 grid(static_cast<unsigned int>((rows + 31) >> 5),
                        static_cast<unsigned int>(cols >> 7));
        if (scale_is_bf16 != 0) {
            fp8_dequant_f16_smem_swizzle_32x128_kernel<true><<<grid, kBlock256, 0, cu_stream>>>(
                reinterpret_cast<const uint4*>(src_fp8),
                scale_inv,
                static_cast<uint4*>(dst_f16),
                rows,
                cols_fp8_u4,
                cols_f16_u4,
                block_r,
                block_c,
                num_c_blocks);
        } else {
            fp8_dequant_f16_smem_swizzle_32x128_kernel<false><<<grid, kBlock256, 0, cu_stream>>>(
                reinterpret_cast<const uint4*>(src_fp8),
                scale_inv,
                static_cast<uint4*>(dst_f16),
                rows,
                cols_fp8_u4,
                cols_f16_u4,
                block_r,
                block_c,
                num_c_blocks);
        }
    } else if (use_vec4) {
        const int32_t cols_vec4 = cols >> 2;
        const dim3 grid(static_cast<unsigned int>(rows),
                        static_cast<unsigned int>((cols_vec4 + kBlock256 - 1) / kBlock256));
        if (scale_is_bf16 != 0) {
            fp8_dequant_f16_vec4_kernel<true><<<grid, kBlock256, 0, cu_stream>>>(
                reinterpret_cast<const uint32_t*>(src_fp8),
                scale_inv,
                static_cast<uint2*>(dst_f16),
                rows,
                cols_vec4,
                block_r,
                block_c,
                num_c_blocks);
        } else {
            fp8_dequant_f16_vec4_kernel<false><<<grid, kBlock256, 0, cu_stream>>>(
                reinterpret_cast<const uint32_t*>(src_fp8),
                scale_inv,
                static_cast<uint2*>(dst_f16),
                rows,
                cols_vec4,
                block_r,
                block_c,
                num_c_blocks);
        }
    } else {
        const dim3 grid(static_cast<unsigned int>(rows),
                        static_cast<unsigned int>((cols + kBlock256 - 1) / kBlock256));
        if (scale_is_bf16 != 0) {
            fp8_dequant_f16_scalar_kernel<true><<<grid, kBlock256, 0, cu_stream>>>(
                src_fp8,
                scale_inv,
                static_cast<__half*>(dst_f16),
                rows,
                cols,
                block_r,
                block_c,
                num_c_blocks);
        } else {
            fp8_dequant_f16_scalar_kernel<false><<<grid, kBlock256, 0, cu_stream>>>(
                src_fp8,
                scale_inv,
                static_cast<__half*>(dst_f16),
                rows,
                cols,
                block_r,
                block_c,
                num_c_blocks);
        }
    }
    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_moe_gather_compact_fp16(
    const void* x_in,
    const int32_t* compact_src_tokens,
    const uint32_t* num_local_routes,
    void* a_compact_out,
    int32_t compact_cap,
    int32_t hidden_size,
    Sm75Stream stream) {
    if (!x_in || !compact_src_tokens || !num_local_routes || !a_compact_out ||
        compact_cap < 0 || hidden_size <= 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (compact_cap == 0) {
        return SM75_OK;
    }
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    if ((hidden_size % 8) == 0 && is_aligned_16(x_in) && is_aligned_16(a_compact_out)) {
        const int32_t hidden_vec8 = hidden_size >> 3;
        if (hidden_vec8 <= 32) {
            const unsigned int grid_x = static_cast<unsigned int>((compact_cap + 7) >> 3);
            moe_gather_compact_vec8_packed_kernel<32><<<grid_x, kBlock256, 0, cu_stream>>>(
                static_cast<const uint4*>(x_in),
                compact_src_tokens,
                num_local_routes,
                static_cast<uint4*>(a_compact_out),
                compact_cap,
                hidden_vec8);
        } else if (hidden_vec8 <= 64) {
            const unsigned int grid_x = static_cast<unsigned int>((compact_cap + 3) >> 2);
            moe_gather_compact_vec8_packed_kernel<64><<<grid_x, kBlock256, 0, cu_stream>>>(
                static_cast<const uint4*>(x_in),
                compact_src_tokens,
                num_local_routes,
                static_cast<uint4*>(a_compact_out),
                compact_cap,
                hidden_vec8);
        } else if (hidden_vec8 <= 128) {
            const unsigned int grid_x = static_cast<unsigned int>((compact_cap + 1) >> 1);
            moe_gather_compact_vec8_packed_kernel<128><<<grid_x, kBlock256, 0, cu_stream>>>(
                static_cast<const uint4*>(x_in),
                compact_src_tokens,
                num_local_routes,
                static_cast<uint4*>(a_compact_out),
                compact_cap,
                hidden_vec8);
        } else {
            const dim3 grid(static_cast<unsigned int>(compact_cap),
                            static_cast<unsigned int>((hidden_vec8 + kBlock256 - 1) / kBlock256));
            moe_gather_compact_vec8_kernel<<<grid, kBlock256, 0, cu_stream>>>(
                static_cast<const uint4*>(x_in),
                compact_src_tokens,
                num_local_routes,
                static_cast<uint4*>(a_compact_out),
                compact_cap,
                hidden_vec8);
        }
    } else {
        const dim3 grid(static_cast<unsigned int>(compact_cap),
                        static_cast<unsigned int>((hidden_size + kBlock256 - 1) / kBlock256));
        moe_gather_compact_scalar_kernel<<<grid, kBlock256, 0, cu_stream>>>(
            static_cast<const __half*>(x_in),
            compact_src_tokens,
            num_local_routes,
            static_cast<__half*>(a_compact_out),
            compact_cap,
            hidden_size);
    }
    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_silu_and_mul_compact_fp16(
    const void* gate_up,
    void* out,
    const uint32_t* num_local_routes,
    int32_t compact_cap,
    int32_t inter_size,
    Sm75Stream stream) {
    if (!gate_up || !out || !num_local_routes || compact_cap < 0 || inter_size <= 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (compact_cap == 0) {
        return SM75_OK;
    }
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    if ((inter_size % 8) == 0 && is_aligned_16(gate_up) && is_aligned_16(out)) {
        const int32_t inter_vec8 = inter_size >> 3;
        if (inter_vec8 <= 32) {
            const unsigned int grid_x = static_cast<unsigned int>((compact_cap + 7) >> 3);
            silu_and_mul_compact_vec8_packed_kernel<32><<<grid_x, kBlock256, 0, cu_stream>>>(
                static_cast<const uint4*>(gate_up),
                static_cast<uint4*>(out),
                num_local_routes,
                compact_cap,
                inter_vec8);
        } else if (inter_vec8 <= 64) {
            const unsigned int grid_x = static_cast<unsigned int>((compact_cap + 3) >> 2);
            silu_and_mul_compact_vec8_packed_kernel<64><<<grid_x, kBlock256, 0, cu_stream>>>(
                static_cast<const uint4*>(gate_up),
                static_cast<uint4*>(out),
                num_local_routes,
                compact_cap,
                inter_vec8);
        } else if (inter_vec8 <= 128) {
            const unsigned int grid_x = static_cast<unsigned int>((compact_cap + 1) >> 1);
            silu_and_mul_compact_vec8_packed_kernel<128><<<grid_x, kBlock256, 0, cu_stream>>>(
                static_cast<const uint4*>(gate_up),
                static_cast<uint4*>(out),
                num_local_routes,
                compact_cap,
                inter_vec8);
        } else {
            const dim3 grid(static_cast<unsigned int>(compact_cap),
                            static_cast<unsigned int>((inter_vec8 + kBlock256 - 1) / kBlock256));
            silu_and_mul_compact_vec8_kernel<<<grid, kBlock256, 0, cu_stream>>>(
                static_cast<const uint4*>(gate_up),
                static_cast<uint4*>(out),
                num_local_routes,
                compact_cap,
                inter_vec8);
        }
    } else {
        const dim3 grid(static_cast<unsigned int>(compact_cap),
                        static_cast<unsigned int>((inter_size + kBlock256 - 1) / kBlock256));
        silu_and_mul_compact_scalar_kernel<<<grid, kBlock256, 0, cu_stream>>>(
            static_cast<const __half*>(gate_up),
            static_cast<__half*>(out),
            num_local_routes,
            compact_cap,
            inter_size);
    }
    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}
