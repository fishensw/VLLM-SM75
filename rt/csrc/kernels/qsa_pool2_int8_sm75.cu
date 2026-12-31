// SPDX-License-Identifier: Apache-2.0
// Pure C-ABI SM75 (Turing / Tesla T10) QSA10 Pool-2 Page-Local SoA INT8 Kernels:
//   1. sm75_qsa_compress_store_int8_soa:
//        FP32 mean-pool (compress_ratio=4) -> GemmaRMSNorm -> FP64 NeoX partial RoPE ->
//        per-128-dim symmetric INT8 quant -> Page-Local SoA [k_q[page][128] | k_scale[page]]
//        (exact 132 B/block, 16B aligned for page_size % 4 == 0) + race-free raw_k_ring commit.
//   2. sm75_qsa_scorer_dp4a_int8_soa:
//        100% CUDA Graph safe Decode & Verify scorer (M=1..8), on-the-fly SMEM Q quant,
//        8-lane/key coalesced LDG.E.128 + native __dp4a against Page-Local SoA Pool-2.
//   3. sm75_qsa_dequant_pool2_int8_soa_to_fp16:
//        Ranged [k_start, k_start + num_blocks_out) dequant to contiguous FP16 for rare
//        eager/multimodal fallback paths and parity verification tests.
//
// SM75 Hard Invariants: sm_75 only, STRICT_IEEE_SOURCES safe, 0 B LMEM + 0 B STACK, pure LF.
// Page-Local SoA guard: (page_size & 3) == 0 && idx_dim == 128 (SM75_ERR_UNSUPPORTED otherwise).

#include "sm75_aot.h"

#include <cmath>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <math_constants.h>
#include <stdint.h>

namespace {

constexpr int kIdxDim = 128;
constexpr int kIdxHeads = 4;
constexpr int kPool2BlockBytes = 132;  // 128B int8 + 4B float scale
constexpr int kCompressThreads = 128;  // 4 warps = 1 thread per d in [0..127]
constexpr int kCompressWarps = kCompressThreads / 32;
constexpr int kScorerThreads = 128;    // 4 warps = 16 sub-warps of 8 lanes/key
constexpr int kScorerSubWarps = kScorerThreads / 8;
constexpr int kScorerTilePos = 64;
constexpr float kMinQuantAmax = 1e-30f;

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
__device__ __forceinline__ float sanitize_finite_f32(float v) {
    const uint32_t bits = __float_as_uint(v);
    if ((bits & 0x7f800000u) != 0x7f800000u) return v;
    if ((bits & 0x007fffffu) != 0u) return 0.0f;
    return (bits & 0x80000000u) ? -65504.0f : 65504.0f;
}
__device__ __forceinline__ int8_t quantize_f32_to_s8(float v, float inv_scale) {
    int32_t q = __float2int_rn(v * inv_scale);
    if (q > 127) q = 127;
    else if (q < -127) q = -127;
    return static_cast<int8_t>(q);
}
__device__ __forceinline__ uint32_t pack_s8x4(int8_t q0, int8_t q1, int8_t q2, int8_t q3) {
    return (static_cast<uint32_t>(static_cast<uint8_t>(q0)) << 0) |
           (static_cast<uint32_t>(static_cast<uint8_t>(q1)) << 8) |
           (static_cast<uint32_t>(static_cast<uint8_t>(q2)) << 16) |
           (static_cast<uint32_t>(static_cast<uint8_t>(q3)) << 24);
}

// Pure-register FP64 2^x (zero libdevice calls, strictly 0 B LMEM, bit-exact w/ qsa_pipeline.cu).
__device__ __forceinline__ double exp2_f64_reg(double x) {
    const double nd = rint(x);
    const int64_t n = static_cast<int64_t>(nd);
    const double u = (x - nd) * 0.693147180559945309417232121458176568;
    double p = 1.0 / 39916800.0;
    p = fma(p, u, 1.0 / 3628800.0); p = fma(p, u, 1.0 / 362880.0);
    p = fma(p, u, 1.0 / 40320.0);   p = fma(p, u, 1.0 / 5040.0);
    p = fma(p, u, 1.0 / 720.0);     p = fma(p, u, 1.0 / 120.0);
    p = fma(p, u, 1.0 / 24.0);      p = fma(p, u, 1.0 / 6.0);
    p = fma(p, u, 0.5);             p = fma(p, u, 1.0);
    p = fma(p, u, 1.0);
    if (n < -1022LL) return 0.0;
    if (n > 1023LL) return CUDART_INF;
    return p * __longlong_as_double((n + 1023LL) << 52);
}

// Pure-register FP64 3-part Cody-Waite + degree-12/13 Taylor sincos (0 B LMEM, bit-exact).
__device__ __forceinline__ void sincos_f64_reg(double angle, float& out_s, float& out_c) {
    constexpr double kInvPiO2 = 0.636619772367581343075535053490057448;
    const double pio2_1 = __longlong_as_double(0x3ff921fb54400000LL);
    const double pio2_2 = __longlong_as_double(0x3dd0b4611a600000LL);
    const double pio2_3 = __longlong_as_double(0x3ba3198a2e037073LL);
    const double kd = rint(angle * kInvPiO2);
    double r = fma(-kd, pio2_3, fma(-kd, pio2_2, fma(-kd, pio2_1, angle)));
    const double r2 = r * r;
    double s = 1.0 / 6227020800.0;
    s = fma(r2, s, -1.0 / 39916800.0); s = fma(r2, s, 1.0 / 362880.0);
    s = fma(r2, s, -1.0 / 5040.0);     s = fma(r2, s, 1.0 / 120.0);
    s = fma(r2, s, -1.0 / 6.0);        s = fma(r * r2, s, r);
    double c = 1.0 / 479001600.0;
    c = fma(r2, c, -1.0 / 3628800.0);  c = fma(r2, c, 1.0 / 40320.0);
    c = fma(r2, c, -1.0 / 720.0);      c = fma(r2, c, 1.0 / 24.0);
    c = fma(r2, c, -0.5);              c = fma(r2, c, 1.0);
    const int q = static_cast<int>(static_cast<int64_t>(kd) & 3LL);
    double rs = (q == 0) ? s : (q == 1 ? c : (q == 2 ? -s : -c));
    double rc = (q == 0) ? c : (q == 1 ? -s : (q == 2 ? -c : s));
    out_s = static_cast<float>(rs);
    out_c = static_cast<float>(rc);
}

// =========================================================================
// 1. QSA Pool-2 Compress4 Store -> Page-Local SoA INT8 (132 B/block)
//    Page[phys_blk] = [int8_t k_q[page_size][128] | float k_scale[page_size]]
// =========================================================================
__global__ __launch_bounds__(kCompressThreads, 4)
void qsa_compress_store_int8_soa_step1_kernel(
    const __half* __restrict__ raw_k_in, const int64_t* __restrict__ positions,
    const int64_t* __restrict__ rope_positions, const int32_t* __restrict__ token_to_req,
    const __half* __restrict__ raw_k_ring, const __half* __restrict__ k_ln_weight,
    const int32_t* __restrict__ comp_block_table, uint8_t* __restrict__ compressed_k_cache,
    int32_t num_tokens, int32_t compress_ratio, int32_t ring_cap, int32_t page_size,
    int32_t comp_table_width, int32_t rotary_dim, double neg_2_log2_theta_over_rot,
    float rms_eps, int32_t gemma_mode) {
    __shared__ float s_vec[kIdxDim];
    __shared__ float s_warps[kCompressWarps];
    __shared__ float s_scalar;

    const int32_t t = static_cast<int32_t>(blockIdx.x);
    if (t >= num_tokens) return;
    const int64_t pos = positions[t];
    const int32_t req = (token_to_req != nullptr) ? token_to_req[t] : t;
    if (pos < 0 || req < 0) return;

    const int64_t r64 = static_cast<int64_t>(compress_ratio);
    if (((pos + 1) % r64) != 0) return;
    const int64_t comp_pos = pos / r64;
    const int64_t first_pos = comp_pos * r64;
    const int64_t page_size64 = static_cast<int64_t>(page_size);
    const int64_t comp_page = comp_pos / page_size64;
    const int64_t comp_off = comp_pos - comp_page * page_size64;
    if (comp_page < 0 || comp_page >= static_cast<int64_t>(comp_table_width)) return;

    const int32_t phys_blk =
        comp_block_table[static_cast<int64_t>(req) * comp_table_width + comp_page];
    if (phys_blk < 0) return;

    const int tid = static_cast<int>(threadIdx.x);  // 0..127 == dim d
    const int warp = tid >> 5, lane = tid & 31;
    const float inv_r = 1.0f / static_cast<float>(compress_ratio);
    const int64_t ring_cap64 = static_cast<int64_t>(ring_cap);
    const int64_t req_ring_base = static_cast<int64_t>(req) * ring_cap64 * kIdxDim;

    // 1. FP32 mean-pool over compress_ratio raw K vectors.
    float acc = 0.0f;
    for (int32_t j = 0; j < compress_ratio; ++j) {
        const int32_t back = (compress_ratio - 1) - j;
        const int64_t target_pos = first_pos + static_cast<int64_t>(j);
        const __half* src_row = nullptr;
        if (t >= back) {
            const int32_t t_src = t - back;
            const int32_t req_src = (token_to_req != nullptr) ? token_to_req[t_src] : t_src;
            if (req_src == req && positions[t_src] == target_pos) {
                src_row = raw_k_in + static_cast<int64_t>(t_src) * kIdxDim;
            }
        }
        if (src_row == nullptr) {
            src_row = raw_k_ring + req_ring_base + (target_pos % ring_cap64) * kIdxDim;
        }
        acc += __half2float(src_row[tid]);
    }
    const float mean_val = acc * inv_r;
    s_vec[tid] = mean_val;

    // 2. Optional GemmaRMSNorm / plain RMSNorm.
    if (k_ln_weight != nullptr) {
        const float wsum = warp_reduce_sum(mean_val * mean_val);
        if (lane == 0) s_warps[warp] = wsum;
        __syncthreads();
        if (warp == 0) {
            const float total_sq = warp_reduce_sum((lane < kCompressWarps) ? s_warps[lane] : 0.0f);
            if (lane == 0) s_scalar = rsqrtf(total_sq * (1.0f / 128.0f) + rms_eps);
        }
        __syncthreads();
        const float off = (gemma_mode != 0) ? 1.0f : 0.0f;
        s_vec[tid] = mean_val * s_scalar * (off + __half2float(k_ln_weight[tid]));
    }
    __syncthreads();

    // 3. NeoX partial RoPE on [0, rotary_dim) at group's first_pos (or rope_positions[first]).
    if (rotary_dim > 0) {
        int64_t rope_pos = first_pos;
        if (rope_positions != nullptr) {
            const int32_t back = compress_ratio - 1;
            if (t >= back) {
                const int32_t t0 = t - back;
                const int32_t req0 = (token_to_req != nullptr) ? token_to_req[t0] : t0;
                rope_pos = (req0 == req && positions[t0] == first_pos)
                               ? rope_positions[t0]
                               : (rope_positions[t] - static_cast<int64_t>(back));
            } else {
                rope_pos = rope_positions[t] - static_cast<int64_t>(back);
            }
        }
        const int32_t half_r = rotary_dim >> 1;
        if (tid < half_r) {
            const double inv_freq =
                exp2_f64_reg(static_cast<double>(tid) * neg_2_log2_theta_over_rot);
            float sv, cv;
            sincos_f64_reg(static_cast<double>(rope_pos) * inv_freq, sv, cv);
            const float x0 = s_vec[tid], x1 = s_vec[tid + half_r];
            s_vec[tid] = x0 * cv - x1 * sv;
            s_vec[tid + half_r] = x1 * cv + x0 * sv;
        }
        __syncthreads();
    }

    // 4. Per-128-dim symmetric INT8 quantization + coalesced STG.128 into Page-Local SoA.
    const float val = sanitize_finite_f32(s_vec[tid]);
    const float wmax = warp_reduce_max(fabsf(val));
    if (lane == 0) s_warps[warp] = wmax;
    __syncthreads();
    if (warp == 0) {
        const float amax = warp_reduce_max((lane < kCompressWarps) ? s_warps[lane] : 0.0f);
        if (lane == 0) s_scalar = amax;
    }
    __syncthreads();

    const float amax = s_scalar;
    const bool valid = (amax > kMinQuantAmax) && isfinite(amax);
    const float scale = valid ? (amax / 127.0f) : 0.0f;
    const float inv_scale = valid ? (127.0f / amax) : 0.0f;

    const uint32_t qb =
        static_cast<uint32_t>(static_cast<uint8_t>(quantize_f32_to_s8(val, inv_scale)));
    const uint32_t q1 = __shfl_down_sync(0xffffffffu, qb, 1);
    const uint32_t q2 = __shfl_down_sync(0xffffffffu, qb, 2);
    const uint32_t q3 = __shfl_down_sync(0xffffffffu, qb, 3);
    const uint32_t w0 = qb | (q1 << 8) | (q2 << 16) | (q3 << 24);
    const uint32_t w1 = __shfl_down_sync(0xffffffffu, w0, 4);
    const uint32_t w2 = __shfl_down_sync(0xffffffffu, w0, 8);
    const uint32_t w3 = __shfl_down_sync(0xffffffffu, w0, 12);

    uint8_t* page_ptr =
        compressed_k_cache + static_cast<int64_t>(phys_blk) * (page_size64 * kPool2BlockBytes);
    if ((lane & 15) == 0) {
        reinterpret_cast<uint4*>(page_ptr + comp_off * kIdxDim)[tid >> 4] =
            make_uint4(w0, w1, w2, w3);
    }
    if (tid == 0) {
        reinterpret_cast<float*>(page_ptr + page_size64 * kIdxDim)[comp_off] = scale;
    }
}

template <bool VEC8>
__global__ __launch_bounds__(kCompressThreads, 4)
void qsa_compress_store_int8_step2_ring_kernel(
    const void* __restrict__ raw_k_in, const int64_t* __restrict__ positions,
    const int32_t* __restrict__ token_to_req, void* __restrict__ raw_k_ring,
    int32_t num_tokens, int32_t ring_cap) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int32_t t = static_cast<int32_t>(blockIdx.x) * kCompressWarps + warp;
    if (t >= num_tokens) return;
    const int64_t pos = positions[t];
    const int32_t req = (token_to_req != nullptr) ? token_to_req[t] : t;
    if (pos < 0 || req < 0) return;
    if (token_to_req != nullptr) {
        const int32_t next_t = t + ring_cap;
        if (next_t < num_tokens && token_to_req[next_t] == req &&
            positions[next_t] == (pos + static_cast<int64_t>(ring_cap))) {
            return;
        }
    }
    const int64_t ring_cap64 = static_cast<int64_t>(ring_cap);
    const int64_t slot_row = static_cast<int64_t>(req) * ring_cap64 + (pos % ring_cap64);
    if constexpr (VEC8) {
        const uint4* src = static_cast<const uint4*>(raw_k_in) + static_cast<int64_t>(t) * 16;
        uint4* dst = static_cast<uint4*>(raw_k_ring) + slot_row * 16;
        if (lane < 16) dst[lane] = src[lane];
    } else {
        const __half* src = static_cast<const __half*>(raw_k_in) + static_cast<int64_t>(t) * kIdxDim;
        __half* dst = static_cast<__half*>(raw_k_ring) + slot_row * kIdxDim;
#pragma unroll
        for (int d = lane; d < kIdxDim; d += 32) dst[d] = src[d];
    }
}

// =========================================================================
// 2. CUDA-Graph-Safe Decode & Verify (M=1..8) Pool-2 INT8 SoA __dp4a Scorer
//    - 128 threads = 16 sub-warps of 8 lanes/key (8 x 16B LDG.E.128 = 128B).
//    - On-the-fly warp Q quantization into SMEM (512 B for M=1; 4 KiB for M=8).
//    - GPU-driven visible_blocks early exit BEFORE loading Q.
// =========================================================================
template <int MAX_Q>
__global__ __launch_bounds__(kScorerThreads, 4)
void qsa_scorer_dp4a_int8_soa_kernel(
    const uint2* __restrict__ q_idx_u2, const uint8_t* __restrict__ compressed_k_cache,
    const int32_t* __restrict__ comp_block_table, const int32_t* __restrict__ token_to_req,
    const int32_t* __restrict__ visible_blocks, const float* __restrict__ index_weights,
    float* __restrict__ scores_out, int32_t num_groups, int32_t group_q, int32_t page_size,
    int32_t comp_table_width, int32_t max_comp_blocks, float scale, int32_t num_pos_tiles) {
    __shared__ __align__(16) uint4 s_q[MAX_Q][kIdxHeads][8];
    __shared__ float s_qw[MAX_Q][kIdxHeads];
    __shared__ int32_t s_vis[MAX_Q > 1 ? MAX_Q : 1];

    const int32_t group = static_cast<int32_t>(blockIdx.x);
    if (group >= num_groups) return;
    const int32_t q_len = (MAX_Q == 1) ? 1 : group_q;
    const int32_t t_base = group * q_len;
    const int32_t first_tile_start = static_cast<int32_t>(blockIdx.y) * kScorerTilePos;

    int32_t req = -1, max_vis = 0;
    if constexpr (MAX_Q == 1) {
        req = (token_to_req != nullptr) ? token_to_req[t_base] : group;
        const int32_t v = (visible_blocks != nullptr) ? visible_blocks[t_base] : max_comp_blocks;
        if (req >= 0 && v > 0) max_vis = (v < max_comp_blocks) ? v : max_comp_blocks;
    } else {
        for (int32_t q = 0; q < q_len; ++q) {
            const int32_t t = t_base + q;
            const int32_t rq = (token_to_req != nullptr) ? token_to_req[t] : group;
            int32_t v = (visible_blocks != nullptr) ? visible_blocks[t] : max_comp_blocks;
            if (rq >= 0 && v > 0) {
                if (v > max_comp_blocks) v = max_comp_blocks;
                if (req < 0) req = rq;
                if (rq == req && v > max_vis) max_vis = v;
            }
        }
    }
    if (req < 0 || max_vis <= 0 || first_tile_start >= max_vis) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31;
    const int32_t total_q_rows = q_len * kIdxHeads;
    for (int32_t qr = warp; qr < total_q_rows; qr += (kScorerThreads >> 5)) {
        const int32_t q_i = qr >> 2, h_i = qr & 3;
        const int64_t g_row = static_cast<int64_t>(t_base + q_i) * kIdxHeads + h_i;
        const uint2 raw = __ldg(q_idx_u2 + g_row * 32 + lane);
        const float2 p0 = __half22float2(u32_to_half2(raw.x));
        const float2 p1 = __half22float2(u32_to_half2(raw.y));
        const float v0 = sanitize_finite_f32(p0.x), v1 = sanitize_finite_f32(p0.y);
        const float v2 = sanitize_finite_f32(p1.x), v3 = sanitize_finite_f32(p1.y);
        const float amax = warp_reduce_max(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
        const bool valid = (amax > kMinQuantAmax) && isfinite(amax);
        const float q_scale = valid ? (amax / 127.0f) : 0.0f;
        const float inv = valid ? (127.0f / amax) : 0.0f;
        reinterpret_cast<uint32_t*>(&s_q[q_i][h_i][0])[lane] = pack_s8x4(
            quantize_f32_to_s8(v0, inv), quantize_f32_to_s8(v1, inv),
            quantize_f32_to_s8(v2, inv), quantize_f32_to_s8(v3, inv));
        if (lane == 0) {
            const float hw = (index_weights != nullptr) ? __ldg(index_weights + g_row) : 1.0f;
            s_qw[q_i][h_i] = q_scale * hw * scale;
        }
    }
    if constexpr (MAX_Q > 1) {
        if (tid < q_len) {
            const int32_t t = t_base + tid;
            const int32_t rq = (token_to_req != nullptr) ? token_to_req[t] : group;
            const int32_t v = (visible_blocks != nullptr) ? visible_blocks[t] : max_comp_blocks;
            s_vis[tid] = (rq == req && v > 0) ? ((v < max_comp_blocks) ? v : max_comp_blocks) : 0;
        }
    }
    __syncthreads();

    const int sw = tid >> 3, l8 = tid & 7;
    const uint32_t sw_mask = 0xffu << (tid & 24);
    const int32_t* bt_row = comp_block_table + static_cast<int64_t>(req) * comp_table_width;
    const int64_t page_size64 = static_cast<int64_t>(page_size);
    const int64_t page_bytes = page_size64 * kPool2BlockBytes;
    const int64_t scale_off_bytes = page_size64 * kIdxDim;

    for (int32_t tile = static_cast<int32_t>(blockIdx.y);
         tile < num_pos_tiles;
         tile += static_cast<int32_t>(gridDim.y)) {
        const int32_t tile_start = tile * kScorerTilePos;
        if (tile_start >= max_vis) break;
        const int32_t tile_end =
            (tile_start + kScorerTilePos < max_vis) ? (tile_start + kScorerTilePos) : max_vis;

        for (int32_t pos = tile_start + sw; pos < tile_end; pos += kScorerSubWarps) {
            const int32_t lp = pos / page_size;
            const int32_t po = pos - lp * page_size;
            const int32_t pp = (lp < comp_table_width) ? __ldg(bt_row + lp) : -1;
            if (pp < 0) {
                if (l8 == 0) {
                    for (int32_t q = 0; q < q_len; ++q) {
                        if constexpr (MAX_Q > 1) { if (pos >= s_vis[q]) continue; }
                        scores_out[static_cast<int64_t>(t_base + q) * max_comp_blocks + pos] =
                            -CUDART_INF_F;
                    }
                }
                continue;
            }
            const uint8_t* page_ptr = compressed_k_cache + static_cast<int64_t>(pp) * page_bytes;
            const uint4 kv = __ldg(
                reinterpret_cast<const uint4*>(page_ptr + static_cast<int64_t>(po) * kIdxDim) + l8);
            const float k_sc = (l8 == 0)
                                   ? __ldg(reinterpret_cast<const float*>(page_ptr + scale_off_bytes) + po)
                                   : 0.0f;

            for (int32_t q = 0; q < q_len; ++q) {
                if constexpr (MAX_Q > 1) { if (pos >= s_vis[q]) continue; }
                float score_sum = 0.0f;
#pragma unroll
                for (int h = 0; h < kIdxHeads; ++h) {
                    const uint4 qv = s_q[q][h][l8];
                    int32_t dot = __dp4a(static_cast<int>(qv.x), static_cast<int>(kv.x), 0);
                    dot = __dp4a(static_cast<int>(qv.y), static_cast<int>(kv.y), dot);
                    dot = __dp4a(static_cast<int>(qv.z), static_cast<int>(kv.z), dot);
                    dot = __dp4a(static_cast<int>(qv.w), static_cast<int>(kv.w), dot);
                    dot += __shfl_xor_sync(sw_mask, dot, 4, 8);
                    dot += __shfl_xor_sync(sw_mask, dot, 2, 8);
                    dot += __shfl_xor_sync(sw_mask, dot, 1, 8);
                    if (l8 == 0 && dot > 0) {
                        score_sum = fmaf(static_cast<float>(dot), k_sc * s_qw[q][h], score_sum);
                    }
                }
                if (l8 == 0) {
                    scores_out[static_cast<int64_t>(t_base + q) * max_comp_blocks + pos] = score_sum;
                }
            }
        }
    }
}

// =========================================================================
// 3. Ranged Pool-2 INT8 SoA -> Contiguous FP16 Dequantizer
// =========================================================================
__device__ __forceinline__ uint2 dequant_s8x4_to_h2x2(uint32_t p, float sc) {
    uint2 out;
    out.x = half2_to_u32(__floats2half2_rn(
        static_cast<float>(static_cast<int8_t>(p & 0xffu)) * sc,
        static_cast<float>(static_cast<int8_t>((p >> 8) & 0xffu)) * sc));
    out.y = half2_to_u32(__floats2half2_rn(
        static_cast<float>(static_cast<int8_t>((p >> 16) & 0xffu)) * sc,
        static_cast<float>(static_cast<int8_t>((p >> 24) & 0xffu)) * sc));
    return out;
}

__global__ __launch_bounds__(kScorerThreads, 4)
void qsa_dequant_pool2_int8_soa_to_fp16_kernel(
    const uint8_t* __restrict__ compressed_k_cache, const int32_t* __restrict__ block_table,
    uint4* __restrict__ out_fp16_u4, int32_t k_start, int32_t num_blocks_out,
    int32_t num_kv_blocks, int32_t comp_page_size, int32_t max_blocks_per_seq) {
    const int tid = static_cast<int>(threadIdx.x);
    const int sw = tid >> 3, l8 = tid & 7;
    const int32_t out_idx = static_cast<int32_t>(blockIdx.x) * kScorerSubWarps + sw;
    if (out_idx >= num_blocks_out) return;

    const int32_t blk = k_start + out_idx;
    const int32_t lp = blk / comp_page_size;
    const int32_t po = blk - lp * comp_page_size;
    int32_t pp = lp;
    if (block_table != nullptr) {
        pp = (max_blocks_per_seq > 0 && lp >= max_blocks_per_seq) ? -1 : __ldg(block_table + lp);
    }

    uint4* dst = out_fp16_u4 + static_cast<int64_t>(out_idx) * 16 + (l8 << 1);
    if (pp < 0 || (num_kv_blocks > 0 && pp >= num_kv_blocks)) {
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        dst[0] = z; dst[1] = z;
        return;
    }

    const int64_t page_size64 = static_cast<int64_t>(comp_page_size);
    const uint8_t* page_ptr =
        compressed_k_cache + static_cast<int64_t>(pp) * (page_size64 * kPool2BlockBytes);
    const uint4 kv =
        __ldg(reinterpret_cast<const uint4*>(page_ptr + static_cast<int64_t>(po) * kIdxDim) + l8);
    const float sc =
        __ldg(reinterpret_cast<const float*>(page_ptr + page_size64 * kIdxDim) + po);

    const uint2 h0 = dequant_s8x4_to_h2x2(kv.x, sc), h1 = dequant_s8x4_to_h2x2(kv.y, sc);
    const uint2 h2 = dequant_s8x4_to_h2x2(kv.z, sc), h3 = dequant_s8x4_to_h2x2(kv.w, sc);
    dst[0] = make_uint4(h0.x, h0.y, h1.x, h1.y);
    dst[1] = make_uint4(h2.x, h2.y, h3.x, h3.y);
}

}  // namespace

extern "C" Sm75Status sm75_qsa_compress_store_int8_soa(
    const void* raw_k_in, const int64_t* positions, const int64_t* rope_positions,
    const int32_t* token_to_req, void* raw_k_ring, const void* k_ln_weight,
    const int32_t* comp_block_table, void* compressed_k_cache, int32_t num_tokens,
    int32_t idx_dim, int32_t compress_ratio, int32_t ring_cap, int32_t page_size,
    int32_t comp_table_width, int32_t rotary_dim, float rope_theta, float rms_eps,
    int32_t gemma_mode, Sm75Stream stream) {
    if (!raw_k_in || !positions || !comp_block_table || !compressed_k_cache) {
        return SM75_ERR_INVALID_ARG;
    }
    if (num_tokens < 0 || idx_dim <= 0 || compress_ratio <= 0 ||
        page_size <= 0 || comp_table_width <= 0 ||
        rotary_dim < 0 || rotary_dim > idx_dim || (rotary_dim & 1) != 0 ||
        (rotary_dim > 0 && rope_theta <= 0.0f)) {
        return SM75_ERR_INVALID_ARG;
    }
    if ((compress_ratio > 1 || raw_k_ring != nullptr) && (!raw_k_ring || ring_cap < compress_ratio)) {
        return SM75_ERR_INVALID_ARG;
    }
    if (idx_dim != kIdxDim || (page_size & 3) != 0) return SM75_ERR_UNSUPPORTED;
    if (!is_aligned_16(compressed_k_cache)) return SM75_ERR_INVALID_ARG;
    if (num_tokens == 0) return SM75_OK;

    const double neg_2_log2_theta_over_rot =
        (rotary_dim > 0)
            ? (-2.0 * std::log2(static_cast<double>(rope_theta)) / static_cast<double>(rotary_dim))
            : 0.0;
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);

    qsa_compress_store_int8_soa_step1_kernel<<<
        static_cast<unsigned int>(num_tokens), kCompressThreads, 0, cu_stream>>>(
        static_cast<const __half*>(raw_k_in), positions, rope_positions, token_to_req,
        static_cast<const __half*>(raw_k_ring), static_cast<const __half*>(k_ln_weight),
        comp_block_table, static_cast<uint8_t*>(compressed_k_cache), num_tokens,
        compress_ratio, ring_cap, page_size, comp_table_width, rotary_dim,
        neg_2_log2_theta_over_rot, rms_eps, gemma_mode);
    if (cudaGetLastError() != cudaSuccess) return SM75_ERR_CUDA;

    if (raw_k_ring != nullptr && ring_cap > 0) {
        const unsigned int ring_blocks =
            static_cast<unsigned int>((num_tokens + kCompressWarps - 1) / kCompressWarps);
        if (is_aligned_16(raw_k_in) && is_aligned_16(raw_k_ring)) {
            qsa_compress_store_int8_step2_ring_kernel<true><<<
                ring_blocks, kCompressThreads, 0, cu_stream>>>(
                raw_k_in, positions, token_to_req, raw_k_ring, num_tokens, ring_cap);
        } else {
            qsa_compress_store_int8_step2_ring_kernel<false><<<
                ring_blocks, kCompressThreads, 0, cu_stream>>>(
                raw_k_in, positions, token_to_req, raw_k_ring, num_tokens, ring_cap);
        }
        if (cudaGetLastError() != cudaSuccess) return SM75_ERR_CUDA;
    }
    return SM75_OK;
}

extern "C" Sm75Status sm75_qsa_scorer_dp4a_int8_soa(
    const void* q_idx, const void* compressed_k_cache, const int32_t* comp_block_table,
    const int32_t* token_to_req, const int32_t* visible_blocks, const float* index_weights,
    float* scores_out, int32_t num_tokens, int32_t num_reqs, int32_t decode_query_len,
    int32_t idx_heads, int32_t idx_dim, int32_t page_size, int32_t comp_table_width,
    int32_t max_comp_blocks, float scale, Sm75Stream stream) {
    if (!q_idx || !compressed_k_cache || !comp_block_table || !scores_out) {
        return SM75_ERR_INVALID_ARG;
    }
    if (num_tokens < 0 || idx_heads <= 0 || idx_dim <= 0 ||
        page_size <= 0 || comp_table_width <= 0 || max_comp_blocks <= 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (idx_heads != kIdxHeads || idx_dim != kIdxDim || (page_size & 3) != 0) {
        return SM75_ERR_UNSUPPORTED;
    }
    if (!is_aligned_16(q_idx) || !is_aligned_16(compressed_k_cache)) return SM75_ERR_INVALID_ARG;
    if (num_tokens == 0) return SM75_OK;

    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    const int32_t num_pos_tiles = (max_comp_blocks + kScorerTilePos - 1) / kScorerTilePos;
    const unsigned int grid_y =
        static_cast<unsigned int>(num_pos_tiles < 65535 ? num_pos_tiles : 65535);
    const int32_t q_per_req = (decode_query_len > 0) ? decode_query_len : 1;
    int32_t group_q = 1;
    if (q_per_req > 1 && q_per_req <= 8 && (num_tokens % q_per_req) == 0 &&
        (num_reqs <= 0 || num_reqs * q_per_req == num_tokens)) {
        group_q = q_per_req;
    }
    const int32_t num_groups = num_tokens / group_q;
    const dim3 grid(static_cast<unsigned int>(num_groups), grid_y);
    if (group_q == 1) {
        qsa_scorer_dp4a_int8_soa_kernel<1><<<grid, kScorerThreads, 0, cu_stream>>>(
            static_cast<const uint2*>(q_idx), static_cast<const uint8_t*>(compressed_k_cache),
            comp_block_table, token_to_req, visible_blocks, index_weights, scores_out,
            num_groups, 1, page_size, comp_table_width, max_comp_blocks, scale, num_pos_tiles);
    } else {
        qsa_scorer_dp4a_int8_soa_kernel<8><<<grid, kScorerThreads, 0, cu_stream>>>(
            static_cast<const uint2*>(q_idx), static_cast<const uint8_t*>(compressed_k_cache),
            comp_block_table, token_to_req, visible_blocks, index_weights, scores_out,
            num_groups, group_q, page_size, comp_table_width, max_comp_blocks, scale, num_pos_tiles);
    }
    return (cudaGetLastError() == cudaSuccess) ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_qsa_dequant_pool2_int8_soa_to_fp16(
    const void* compressed_k_cache, const int32_t* block_table, void* out_fp16,
    int32_t k_start, int32_t num_blocks_out, int32_t num_kv_blocks,
    int32_t comp_page_size, int32_t max_blocks_per_seq, int32_t idx_dim, Sm75Stream stream) {
    if (!compressed_k_cache || !out_fp16) return SM75_ERR_INVALID_ARG;
    if (k_start < 0 || num_blocks_out < 0 || comp_page_size <= 0 ||
        max_blocks_per_seq < 0 || num_kv_blocks < 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (idx_dim != kIdxDim || (comp_page_size & 3) != 0) return SM75_ERR_UNSUPPORTED;
    if (!is_aligned_16(compressed_k_cache) || !is_aligned_16(out_fp16)) return SM75_ERR_INVALID_ARG;
    if (num_blocks_out == 0) return SM75_OK;

    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    const unsigned int grid_x =
        static_cast<unsigned int>((num_blocks_out + kScorerSubWarps - 1) / kScorerSubWarps);
    qsa_dequant_pool2_int8_soa_to_fp16_kernel<<<grid_x, kScorerThreads, 0, cu_stream>>>(
        static_cast<const uint8_t*>(compressed_k_cache), block_table,
        static_cast<uint4*>(out_fp16), k_start, num_blocks_out, num_kv_blocks,
        comp_page_size, max_blocks_per_seq);
    return (cudaGetLastError() == cudaSuccess) ? SM75_OK : SM75_ERR_CUDA;
}
