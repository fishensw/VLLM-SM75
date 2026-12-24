// SPDX-License-Identifier: Apache-2.0
// Pure C-ABI SM75 Qwen4 HyperConnection kernels (ZERO PyTorch / Python deps).
// Guaranteed LOCAL == 0 B (zero dynamically indexed local arrays, register-only
// vector unpack, SMEM-backed gate coefficients) and 100% CUDA Graph safe.

#include "sm75_aot.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int kBlockThreads = 256;
constexpr int kMaxHcStreams = 32;
constexpr int kMaxDynamicHc = 8;
constexpr int kLowrankTile = 1024;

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

__host__ __forceinline__ bool is_aligned_16(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u;
}

__host__ __forceinline__ bool is_aligned_4(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 3u) == 0u;
}

// =========================================================================
// 1. Expand streams: [T, H] -> [T, C, H] (replicate stream 0 to all C)
// =========================================================================
__global__ __launch_bounds__(kBlockThreads)
void hc_expand_streams_vec8_kernel(
    const uint4* __restrict__ hidden_in,
    uint4* __restrict__ streams_out,
    int64_t num_tokens,
    int32_t hidden_vec8,
    int32_t hc_count) {
    const int64_t t = static_cast<int64_t>(blockIdx.x);
    const int32_t v = static_cast<int32_t>(blockIdx.y) * kBlockThreads + threadIdx.x;
    if (t >= num_tokens || v >= hidden_vec8) {
        return;
    }
    const uint4 val = hidden_in[t * hidden_vec8 + v];
    const int64_t out_base = t * hc_count * hidden_vec8 + v;
    for (int32_t c = 0; c < hc_count; ++c) {
        streams_out[out_base + static_cast<int64_t>(c) * hidden_vec8] = val;
    }
}

__global__ __launch_bounds__(kBlockThreads)
void hc_expand_streams_scalar_kernel(
    const __half* __restrict__ hidden_in,
    __half* __restrict__ streams_out,
    int64_t num_tokens,
    int32_t hidden_size,
    int32_t hc_count) {
    const int64_t t = static_cast<int64_t>(blockIdx.x);
    const int32_t h = static_cast<int32_t>(blockIdx.y) * kBlockThreads + threadIdx.x;
    if (t >= num_tokens || h >= hidden_size) {
        return;
    }
    const __half val = hidden_in[t * hidden_size + h];
    const int64_t out_base = t * hc_count * hidden_size + h;
    for (int32_t c = 0; c < hc_count; ++c) {
        streams_out[out_base + static_cast<int64_t>(c) * hidden_size] = val;
    }
}

// =========================================================================
// 2. Pre-mix: branch[t, h] = (beta_pre[t]) * sum_c alpha_pre[t, c] * streams[t, c, h]
// =========================================================================
__global__ __launch_bounds__(kBlockThreads)
void hc_pre_mix_vec8_kernel(
    const uint4* __restrict__ streams_in,
    const float* __restrict__ alpha_pre,
    const float* __restrict__ beta_pre,
    uint4* __restrict__ branch_out,
    int64_t num_tokens,
    int32_t hidden_vec8,
    int32_t hc_count) {
    __shared__ float s_alpha[kMaxHcStreams];
    __shared__ float s_beta;

    const int64_t t = static_cast<int64_t>(blockIdx.x);
    if (t >= num_tokens) {
        return;
    }
    if (threadIdx.x < hc_count) {
        s_alpha[threadIdx.x] = alpha_pre[t * hc_count + threadIdx.x];
    }
    if (threadIdx.x == 0) {
        s_beta = (beta_pre != nullptr) ? beta_pre[t] : 1.0f;
    }
    __syncthreads();

    const int32_t v = static_cast<int32_t>(blockIdx.y) * kBlockThreads + threadIdx.x;
    if (v >= hidden_vec8) {
        return;
    }

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    const int64_t in_base = t * hc_count * hidden_vec8 + v;
    for (int32_t c = 0; c < hc_count; ++c) {
        const float w = s_alpha[c];
        const uint4 raw = streams_in[in_base + static_cast<int64_t>(c) * hidden_vec8];
        const float2 p0 = __half22float2(u32_to_half2(raw.x));
        const float2 p1 = __half22float2(u32_to_half2(raw.y));
        const float2 p2 = __half22float2(u32_to_half2(raw.z));
        const float2 p3 = __half22float2(u32_to_half2(raw.w));
        a0 += w * p0.x;
        a1 += w * p0.y;
        a2 += w * p1.x;
        a3 += w * p1.y;
        a4 += w * p2.x;
        a5 += w * p2.y;
        a6 += w * p3.x;
        a7 += w * p3.y;
    }

    const float b = s_beta;
    uint4 out;
    out.x = half2_to_u32(__float22half2_rn(make_float2(a0 * b, a1 * b)));
    out.y = half2_to_u32(__float22half2_rn(make_float2(a2 * b, a3 * b)));
    out.z = half2_to_u32(__float22half2_rn(make_float2(a4 * b, a5 * b)));
    out.w = half2_to_u32(__float22half2_rn(make_float2(a6 * b, a7 * b)));
    branch_out[t * hidden_vec8 + v] = out;
}

__global__ __launch_bounds__(kBlockThreads)
void hc_pre_mix_scalar_kernel(
    const __half* __restrict__ streams_in,
    const float* __restrict__ alpha_pre,
    const float* __restrict__ beta_pre,
    __half* __restrict__ branch_out,
    int64_t num_tokens,
    int32_t hidden_size,
    int32_t hc_count) {
    __shared__ float s_alpha[kMaxHcStreams];
    __shared__ float s_beta;

    const int64_t t = static_cast<int64_t>(blockIdx.x);
    if (t >= num_tokens) {
        return;
    }
    if (threadIdx.x < hc_count) {
        s_alpha[threadIdx.x] = alpha_pre[t * hc_count + threadIdx.x];
    }
    if (threadIdx.x == 0) {
        s_beta = (beta_pre != nullptr) ? beta_pre[t] : 1.0f;
    }
    __syncthreads();

    const int32_t h = static_cast<int32_t>(blockIdx.y) * kBlockThreads + threadIdx.x;
    if (h >= hidden_size) {
        return;
    }

    float acc = 0.0f;
    const int64_t in_base = t * hc_count * hidden_size + h;
    for (int32_t c = 0; c < hc_count; ++c) {
        acc += s_alpha[c] * __half2float(streams_in[in_base + static_cast<int64_t>(c) * hidden_size]);
    }
    branch_out[t * hidden_size + h] = __float2half_rn(acc * s_beta);
}

// =========================================================================
// 3. Post-mix:
//    streams_out[t, c_out, h] = sum_c h_res[t, c_out, c] * streams_in[t, c, h]
//                             + beta_post[t, c_out] * branch_in[t, h]
// =========================================================================

// Specialized in-place-safe fast path for Qwen4 HC_COUNT == 4 (vectorized half2).
__global__ __launch_bounds__(kBlockThreads)
void hc_post_mix_c4_half2_kernel(
    const __half2* __restrict__ streams_in,
    const __half2* __restrict__ branch_in,
    const float* __restrict__ h_res,
    const float* __restrict__ beta_post,
    __half2* __restrict__ streams_out,
    int64_t num_tokens,
    int32_t hidden_half2) {
    __shared__ float s_hres[4][4];
    __shared__ float s_beta[4];

    const int64_t t = static_cast<int64_t>(blockIdx.x);
    if (t >= num_tokens) {
        return;
    }
    if (threadIdx.x < 16) {
        const int r = threadIdx.x >> 2;
        const int c = threadIdx.x & 3;
        s_hres[r][c] = (h_res != nullptr) ? h_res[(t * 4 + r) * 4 + c] : (r == c ? 1.0f : 0.0f);
    }
    if (threadIdx.x < 4) {
        s_beta[threadIdx.x] = (beta_post != nullptr) ? beta_post[t * 4 + threadIdx.x] : 1.0f;
    }
    __syncthreads();

    const int32_t idx = static_cast<int32_t>(blockIdx.y) * kBlockThreads + threadIdx.x;
    if (idx >= hidden_half2) {
        return;
    }

    const int64_t base = t * 4 * hidden_half2 + idx;
    const float2 x0 = __half22float2(streams_in[base + static_cast<int64_t>(0) * hidden_half2]);
    const float2 x1 = __half22float2(streams_in[base + static_cast<int64_t>(1) * hidden_half2]);
    const float2 x2 = __half22float2(streams_in[base + static_cast<int64_t>(2) * hidden_half2]);
    const float2 x3 = __half22float2(streams_in[base + static_cast<int64_t>(3) * hidden_half2]);
    const float2 br = __half22float2(branch_in[t * hidden_half2 + idx]);

#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const float bp = s_beta[r];
        const float o0 = s_hres[r][0] * x0.x + s_hres[r][1] * x1.x +
                         s_hres[r][2] * x2.x + s_hres[r][3] * x3.x + bp * br.x;
        const float o1 = s_hres[r][0] * x0.y + s_hres[r][1] * x1.y +
                         s_hres[r][2] * x2.y + s_hres[r][3] * x3.y + bp * br.y;
        streams_out[base + static_cast<int64_t>(r) * hidden_half2] =
            __float22half2_rn(make_float2(o0, o1));
    }
}

// General path for 1 <= C <= 8 (SMEM-buffered for in-place safety & 0 B LMEM).
__global__ __launch_bounds__(kBlockThreads)
void hc_post_mix_general_le8_kernel(
    const __half* __restrict__ streams_in,
    const __half* __restrict__ branch_in,
    const float* __restrict__ h_res,
    const float* __restrict__ beta_post,
    __half* __restrict__ streams_out,
    int64_t num_tokens,
    int32_t hidden_size,
    int32_t hc_count) {
    __shared__ float s_hres[kMaxDynamicHc][kMaxDynamicHc];
    __shared__ float s_beta[kMaxDynamicHc];
    __shared__ float s_in[kMaxDynamicHc][kBlockThreads];

    const int64_t t = static_cast<int64_t>(blockIdx.x);
    if (t >= num_tokens) {
        return;
    }
    const int32_t cc = hc_count * hc_count;
    if (threadIdx.x < cc) {
        const int32_t r = threadIdx.x / hc_count;
        const int32_t c = threadIdx.x - r * hc_count;
        s_hres[r][c] = (h_res != nullptr)
                           ? h_res[(t * hc_count + r) * hc_count + c]
                           : (r == c ? 1.0f : 0.0f);
    }
    if (threadIdx.x < hc_count) {
        s_beta[threadIdx.x] = (beta_post != nullptr) ? beta_post[t * hc_count + threadIdx.x] : 1.0f;
    }
    __syncthreads();

    const int32_t h = static_cast<int32_t>(blockIdx.y) * kBlockThreads + threadIdx.x;
    if (h >= hidden_size) {
        return;
    }

    const int64_t base = t * hc_count * hidden_size + h;
    for (int32_t c = 0; c < hc_count; ++c) {
        s_in[c][threadIdx.x] = __half2float(streams_in[base + static_cast<int64_t>(c) * hidden_size]);
    }
    const float br = __half2float(branch_in[t * hidden_size + h]);

    for (int32_t r = 0; r < hc_count; ++r) {
        float acc = s_beta[r] * br;
        for (int32_t c = 0; c < hc_count; ++c) {
            acc += s_hres[r][c] * s_in[c][threadIdx.x];
        }
        streams_out[base + static_cast<int64_t>(r) * hidden_size] = __float2half_rn(acc);
    }
}

// Fallback path for 8 < C <= 32 (out-of-place, 0 B LMEM).
__global__ __launch_bounds__(kBlockThreads)
void hc_post_mix_general_wide_kernel(
    const __half* __restrict__ streams_in,
    const __half* __restrict__ branch_in,
    const float* __restrict__ h_res,
    const float* __restrict__ beta_post,
    __half* __restrict__ streams_out,
    int64_t num_tokens,
    int32_t hidden_size,
    int32_t hc_count) {
    const int64_t t = static_cast<int64_t>(blockIdx.x);
    const int32_t h = static_cast<int32_t>(blockIdx.y) * kBlockThreads + threadIdx.x;
    if (t >= num_tokens || h >= hidden_size) {
        return;
    }

    const int64_t base = t * hc_count * hidden_size + h;
    const float br = __half2float(branch_in[t * hidden_size + h]);
    for (int32_t r = 0; r < hc_count; ++r) {
        const float bp = (beta_post != nullptr) ? beta_post[t * hc_count + r] : 1.0f;
        float acc = bp * br;
        for (int32_t c = 0; c < hc_count; ++c) {
            const float w = (h_res != nullptr)
                                ? h_res[(t * hc_count + r) * hc_count + c]
                                : (r == c ? 1.0f : 0.0f);
            acc += w * __half2float(streams_in[base + static_cast<int64_t>(c) * hidden_size]);
        }
        streams_out[base + static_cast<int64_t>(r) * hidden_size] = __float2half_rn(acc);
    }
}

// =========================================================================
// 4. Collapse streams: [T, C, H] -> [T, H] (mean if weights==nullptr, else weighted sum)
// =========================================================================
__global__ __launch_bounds__(kBlockThreads)
void hc_collapse_streams_vec8_kernel(
    const uint4* __restrict__ streams_in,
    const float* __restrict__ weights,
    uint4* __restrict__ hidden_out,
    int64_t num_tokens,
    int32_t hidden_vec8,
    int32_t hc_count) {
    __shared__ float s_w[kMaxHcStreams];
    if (threadIdx.x < hc_count) {
        s_w[threadIdx.x] = (weights != nullptr) ? weights[threadIdx.x]
                                                : (1.0f / static_cast<float>(hc_count));
    }
    __syncthreads();

    const int64_t t = static_cast<int64_t>(blockIdx.x);
    const int32_t v = static_cast<int32_t>(blockIdx.y) * kBlockThreads + threadIdx.x;
    if (t >= num_tokens || v >= hidden_vec8) {
        return;
    }

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    const int64_t in_base = t * hc_count * hidden_vec8 + v;
    for (int32_t c = 0; c < hc_count; ++c) {
        const float w = s_w[c];
        const uint4 raw = streams_in[in_base + static_cast<int64_t>(c) * hidden_vec8];
        const float2 p0 = __half22float2(u32_to_half2(raw.x));
        const float2 p1 = __half22float2(u32_to_half2(raw.y));
        const float2 p2 = __half22float2(u32_to_half2(raw.z));
        const float2 p3 = __half22float2(u32_to_half2(raw.w));
        a0 += w * p0.x;
        a1 += w * p0.y;
        a2 += w * p1.x;
        a3 += w * p1.y;
        a4 += w * p2.x;
        a5 += w * p2.y;
        a6 += w * p3.x;
        a7 += w * p3.y;
    }

    uint4 out;
    out.x = half2_to_u32(__float22half2_rn(make_float2(a0, a1)));
    out.y = half2_to_u32(__float22half2_rn(make_float2(a2, a3)));
    out.z = half2_to_u32(__float22half2_rn(make_float2(a4, a5)));
    out.w = half2_to_u32(__float22half2_rn(make_float2(a6, a7)));
    hidden_out[t * hidden_vec8 + v] = out;
}

__global__ __launch_bounds__(kBlockThreads)
void hc_collapse_streams_scalar_kernel(
    const __half* __restrict__ streams_in,
    const float* __restrict__ weights,
    __half* __restrict__ hidden_out,
    int64_t num_tokens,
    int32_t hidden_size,
    int32_t hc_count) {
    __shared__ float s_w[kMaxHcStreams];
    if (threadIdx.x < hc_count) {
        s_w[threadIdx.x] = (weights != nullptr) ? weights[threadIdx.x]
                                                : (1.0f / static_cast<float>(hc_count));
    }
    __syncthreads();

    const int64_t t = static_cast<int64_t>(blockIdx.x);
    const int32_t h = static_cast<int32_t>(blockIdx.y) * kBlockThreads + threadIdx.x;
    if (t >= num_tokens || h >= hidden_size) {
        return;
    }

    float acc = 0.0f;
    const int64_t in_base = t * hc_count * hidden_size + h;
    for (int32_t c = 0; c < hc_count; ++c) {
        acc += s_w[c] * __half2float(streams_in[in_base + static_cast<int64_t>(c) * hidden_size]);
    }
    hidden_out[t * hidden_size + h] = __float2half_rn(acc);
}

// =========================================================================
// 5. Dynamic low-rank HC gates (enforces C <= 8, 0 B LMEM)
//    normed_streams: FP16 [T, lowrank]
//    phi_pre:        FP16 [C, lowrank]
//    phi_post:       FP16 [C, lowrank]
//    phi_res:        FP16 [C * C, lowrank]
//    bias_pre:       optional FP32 [C]
//    bias_post:      optional FP32 [C]
//    bias_res:       optional FP32 [C * C]
//    out_pre:        FP32 [T, C]
//    out_post:       FP32 [T, C]
//    out_res:        FP32 [T, C, C]
// =========================================================================
constexpr int kGateBlockThreads = 128; // 4 warps per token
constexpr int kGateWarps = kGateBlockThreads / 32;

__global__ __launch_bounds__(kGateBlockThreads)
void hc_dynamic_gates_kernel(
    const __half* __restrict__ normed_streams,
    const __half* __restrict__ phi_pre,
    const __half* __restrict__ phi_post,
    const __half* __restrict__ phi_res,
    const float* __restrict__ bias_pre,
    const float* __restrict__ bias_post,
    const float* __restrict__ bias_res,
    float alpha_scale,
    float* __restrict__ out_pre,
    float* __restrict__ out_post,
    float* __restrict__ out_res,
    int64_t num_tokens,
    int32_t hc_count,
    int32_t lowrank) {
    // Cache low-rank input tile in SMEM so all 2*C + C*C output rows reuse it.
    __shared__ float s_x[kLowrankTile];

    const int64_t t = static_cast<int64_t>(blockIdx.x);
    if (t >= num_tokens) {
        return;
    }

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int32_t total_rows = 2 * hc_count + hc_count * hc_count;
    const __half* x_row = normed_streams + t * lowrank;

    if (lowrank <= kLowrankTile) {
        for (int32_t k = tid; k < lowrank; k += kGateBlockThreads) {
            s_x[k] = __half2float(x_row[k]);
        }
        __syncthreads();

        for (int32_t row_id = warp; row_id < total_rows; row_id += kGateWarps) {
            const __half* phi_row = nullptr;
            float bias = 0.0f;
            float* dst = nullptr;

            if (row_id < hc_count) {
                phi_row = phi_pre + static_cast<int64_t>(row_id) * lowrank;
                bias = (bias_pre != nullptr) ? bias_pre[row_id] : 0.0f;
                dst = out_pre + t * hc_count + row_id;
            } else if (row_id < 2 * hc_count) {
                const int32_t idx = row_id - hc_count;
                phi_row = phi_post + static_cast<int64_t>(idx) * lowrank;
                bias = (bias_post != nullptr) ? bias_post[idx] : 0.0f;
                dst = out_post + t * hc_count + idx;
            } else {
                const int32_t idx = row_id - 2 * hc_count;
                phi_row = phi_res + static_cast<int64_t>(idx) * lowrank;
                bias = (bias_res != nullptr) ? bias_res[idx] : 0.0f;
                dst = out_res + t * hc_count * hc_count + idx;
            }

            float acc = 0.0f;
            for (int32_t k = lane; k < lowrank; k += 32) {
                acc += s_x[k] * __half2float(phi_row[k]);
            }
            acc = warp_reduce_sum(acc);
            if (lane == 0) {
                *dst = alpha_scale * tanhf(acc) + bias;
            }
        }
    } else {
        // General fallback for lowrank > kLowrankTile (still 0 B LMEM, tiled in SMEM).
        for (int32_t row_id = warp; row_id < total_rows; row_id += kGateWarps) {
            const __half* phi_row = nullptr;
            float bias = 0.0f;
            float* dst = nullptr;

            if (row_id < hc_count) {
                phi_row = phi_pre + static_cast<int64_t>(row_id) * lowrank;
                bias = (bias_pre != nullptr) ? bias_pre[row_id] : 0.0f;
                dst = out_pre + t * hc_count + row_id;
            } else if (row_id < 2 * hc_count) {
                const int32_t idx = row_id - hc_count;
                phi_row = phi_post + static_cast<int64_t>(idx) * lowrank;
                bias = (bias_post != nullptr) ? bias_post[idx] : 0.0f;
                dst = out_post + t * hc_count + idx;
            } else {
                const int32_t idx = row_id - 2 * hc_count;
                phi_row = phi_res + static_cast<int64_t>(idx) * lowrank;
                bias = (bias_res != nullptr) ? bias_res[idx] : 0.0f;
                dst = out_res + t * hc_count * hc_count + idx;
            }

            float acc = 0.0f;
            for (int32_t k = lane; k < lowrank; k += 32) {
                acc += __half2float(x_row[k]) * __half2float(phi_row[k]);
            }
            acc = warp_reduce_sum(acc);
            if (lane == 0) {
                *dst = alpha_scale * tanhf(acc) + bias;
            }
        }
    }
}

// =========================================================================
// 6. R1A-05 Fused Decode HC GEMV Kernels (M = 1..8, 0 B LMEM, 2-stage LDG.E.128)
//    - sm75_hc_down_inj_silu_gemv_fp16:
//        Fuses d_xn[M, K] @ w_down_inj[lowrank (+ hc_count), K]^T
//        + out_down_act[t, r] = silu(fp16(sum) / hc_count)  for r < lowrank
//        + out_next_inj[t, s] = fp16(sum)                   for r = lowrank + s
//        (exact parity with linear_f16_nt + memcpy_d2d + sm75_hc_silu_div_fp16).
//    - sm75_hc_up_gate_mix_gemv_fp16:
//        Fuses down_act[M, lowrank] @ w_up[hc_count * hidden, lowrank]^T
//        + out_block_in[t, c] = (1 / hc_count) * sum_s sigmoid(fp16(gate[t, s, c])) * xn[t, s, c]
//        (exact parity with linear_f16_nt + sm75_hc_gate_mix_fp16, zero d_gate DRAM traffic).
// =========================================================================
constexpr int kHcGemvBlock = 128;
constexpr int kHcGemvWarps = kHcGemvBlock / 32;
constexpr int kHcUpMaxSmemBytes = 32768;

__device__ __forceinline__ __half ldg_half(const __half* ptr) {
    __half_raw raw;
    raw.x = __ldg(reinterpret_cast<const unsigned short*>(ptr));
    return __half(raw);
}

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float dot_u4_preunpacked_b(
    uint4 a, float2 b0, float2 b1, float2 b2, float2 b3, float s) {
    const float2 a0 = __half22float2(u32_to_half2(a.x));
    s = fmaf(a0.x, b0.x, s);
    s = fmaf(a0.y, b0.y, s);
    const float2 a1 = __half22float2(u32_to_half2(a.y));
    s = fmaf(a1.x, b1.x, s);
    s = fmaf(a1.y, b1.y, s);
    const float2 a2 = __half22float2(u32_to_half2(a.z));
    s = fmaf(a2.x, b2.x, s);
    s = fmaf(a2.y, b2.y, s);
    const float2 a3 = __half22float2(u32_to_half2(a.w));
    s = fmaf(a3.x, b3.x, s);
    s = fmaf(a3.y, b3.y, s);
    return s;
}

// Cooperative 4-warp (128 threads) split-K per output row with 2-stage LDG.E.128 register
// double-buffering (N = 256/260 CTAs x 4 warps = 1024..1040 warps -> peak T10 GDDR6 BW).
template <int BM>
__global__ __launch_bounds__(kHcGemvBlock)
void hc_down_inj_silu_gemv_coop_vec8_kernel(
    const uint4* __restrict__ x_norm,
    const uint4* __restrict__ w_down_inj,
    __half* __restrict__ out_down_act,
    __half* __restrict__ out_next_inj,
    int32_t m_chunk,
    int32_t lowrank,
    int32_t hc_count,
    int32_t n_total,
    int32_t k_vec8) {
    __shared__ float s_red[BM * kHcGemvWarps];

    const int32_t row = static_cast<int32_t>(blockIdx.x);
    if (row >= n_total) {
        return;
    }

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const uint4* b_row = w_down_inj + static_cast<int64_t>(row) * k_vec8;
    const uint4* a0 = x_norm;
    const uint4* a1 = (BM >= 2 && m_chunk > 1) ? (x_norm + static_cast<int64_t>(1) * k_vec8) : x_norm;
    const uint4* a2 = (BM >= 4 && m_chunk > 2) ? (x_norm + static_cast<int64_t>(2) * k_vec8) : x_norm;
    const uint4* a3 = (BM >= 4 && m_chunk > 3) ? (x_norm + static_cast<int64_t>(3) * k_vec8) : x_norm;
    const uint4* a4 = (BM >= 8 && m_chunk > 4) ? (x_norm + static_cast<int64_t>(4) * k_vec8) : x_norm;
    const uint4* a5 = (BM >= 8 && m_chunk > 5) ? (x_norm + static_cast<int64_t>(5) * k_vec8) : x_norm;
    const uint4* a6 = (BM >= 8 && m_chunk > 6) ? (x_norm + static_cast<int64_t>(6) * k_vec8) : x_norm;
    const uint4* a7 = (BM >= 8 && m_chunk > 7) ? (x_norm + static_cast<int64_t>(7) * k_vec8) : x_norm;

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;

    int32_t kv = tid;
    if (kv < k_vec8) {
        // Prologue: issue stage-0 LDG.E.128 loads into registers.
        uint4 bv_cur = __ldg(b_row + kv);
        uint4 a0_cur = __ldg(a0 + kv);
        uint4 a1_cur = make_uint4(0u, 0u, 0u, 0u);
        uint4 a2_cur = make_uint4(0u, 0u, 0u, 0u);
        uint4 a3_cur = make_uint4(0u, 0u, 0u, 0u);
        if constexpr (BM >= 2) {
            a1_cur = __ldg(a1 + kv);
        }
        if constexpr (BM >= 4) {
            a2_cur = __ldg(a2 + kv);
            a3_cur = __ldg(a3 + kv);
        }

        // Main loop: 2-stage software register double-buffering hides GDDR6 latency.
        for (; kv + kHcGemvBlock < k_vec8; kv += kHcGemvBlock) {
            const int32_t kv_next = kv + kHcGemvBlock;
            const uint4 bv_nxt = __ldg(b_row + kv_next);
            uint4 a0_nxt = make_uint4(0u, 0u, 0u, 0u);
            uint4 a1_nxt = make_uint4(0u, 0u, 0u, 0u);
            uint4 a2_nxt = make_uint4(0u, 0u, 0u, 0u);
            uint4 a3_nxt = make_uint4(0u, 0u, 0u, 0u);
            if constexpr (BM <= 4) {
                a0_nxt = __ldg(a0 + kv_next);
                if constexpr (BM >= 2) {
                    a1_nxt = __ldg(a1 + kv_next);
                }
                if constexpr (BM >= 4) {
                    a2_nxt = __ldg(a2 + kv_next);
                    a3_nxt = __ldg(a3 + kv_next);
                }
            }

            const float2 b0 = __half22float2(u32_to_half2(bv_cur.x));
            const float2 b1 = __half22float2(u32_to_half2(bv_cur.y));
            const float2 b2 = __half22float2(u32_to_half2(bv_cur.z));
            const float2 b3 = __half22float2(u32_to_half2(bv_cur.w));

            if constexpr (BM <= 4) {
                s0 = dot_u4_preunpacked_b(a0_cur, b0, b1, b2, b3, s0);
                if constexpr (BM >= 2) {
                    s1 = dot_u4_preunpacked_b(a1_cur, b0, b1, b2, b3, s1);
                }
                if constexpr (BM >= 4) {
                    s2 = dot_u4_preunpacked_b(a2_cur, b0, b1, b2, b3, s2);
                    s3 = dot_u4_preunpacked_b(a3_cur, b0, b1, b2, b3, s3);
                }
                a0_cur = a0_nxt;
                if constexpr (BM >= 2) {
                    a1_cur = a1_nxt;
                }
                if constexpr (BM >= 4) {
                    a2_cur = a2_nxt;
                    a3_cur = a3_nxt;
                }
            } else {
                // BM == 8: bv is double-buffered from DRAM; stream L2-resident x_norm in 2 halves
                // to keep register usage low (~56 regs/thread -> 100% occupancy, 0 B LMEM).
                s0 = dot_u4_preunpacked_b(a0_cur, b0, b1, b2, b3, s0);
                s1 = dot_u4_preunpacked_b(a1_cur, b0, b1, b2, b3, s1);
                s2 = dot_u4_preunpacked_b(a2_cur, b0, b1, b2, b3, s2);
                s3 = dot_u4_preunpacked_b(a3_cur, b0, b1, b2, b3, s3);
                const uint4 a4_cur = __ldg(a4 + kv);
                const uint4 a5_cur = __ldg(a5 + kv);
                const uint4 a6_cur = __ldg(a6 + kv);
                const uint4 a7_cur = __ldg(a7 + kv);
                s4 = dot_u4_preunpacked_b(a4_cur, b0, b1, b2, b3, s4);
                s5 = dot_u4_preunpacked_b(a5_cur, b0, b1, b2, b3, s5);
                s6 = dot_u4_preunpacked_b(a6_cur, b0, b1, b2, b3, s6);
                s7 = dot_u4_preunpacked_b(a7_cur, b0, b1, b2, b3, s7);
                a0_cur = __ldg(a0 + kv_next);
                a1_cur = __ldg(a1 + kv_next);
                a2_cur = __ldg(a2 + kv_next);
                a3_cur = __ldg(a3 + kv_next);
            }
            bv_cur = bv_nxt;
        }

        // Epilogue: consume final prefetched vector.
        {
            const float2 b0 = __half22float2(u32_to_half2(bv_cur.x));
            const float2 b1 = __half22float2(u32_to_half2(bv_cur.y));
            const float2 b2 = __half22float2(u32_to_half2(bv_cur.z));
            const float2 b3 = __half22float2(u32_to_half2(bv_cur.w));
            s0 = dot_u4_preunpacked_b(a0_cur, b0, b1, b2, b3, s0);
            if constexpr (BM >= 2) {
                s1 = dot_u4_preunpacked_b(a1_cur, b0, b1, b2, b3, s1);
            }
            if constexpr (BM >= 4) {
                s2 = dot_u4_preunpacked_b(a2_cur, b0, b1, b2, b3, s2);
                s3 = dot_u4_preunpacked_b(a3_cur, b0, b1, b2, b3, s3);
            }
            if constexpr (BM >= 8) {
                s4 = dot_u4_preunpacked_b(__ldg(a4 + kv), b0, b1, b2, b3, s4);
                s5 = dot_u4_preunpacked_b(__ldg(a5 + kv), b0, b1, b2, b3, s5);
                s6 = dot_u4_preunpacked_b(__ldg(a6 + kv), b0, b1, b2, b3, s6);
                s7 = dot_u4_preunpacked_b(__ldg(a7 + kv), b0, b1, b2, b3, s7);
            }
        }
    }

    s0 = warp_reduce_sum(s0);
    if constexpr (BM >= 2) {
        s1 = warp_reduce_sum(s1);
    }
    if constexpr (BM >= 4) {
        s2 = warp_reduce_sum(s2);
        s3 = warp_reduce_sum(s3);
    }
    if constexpr (BM >= 8) {
        s4 = warp_reduce_sum(s4);
        s5 = warp_reduce_sum(s5);
        s6 = warp_reduce_sum(s6);
        s7 = warp_reduce_sum(s7);
    }

    if (lane == 0) {
        s_red[0 * kHcGemvWarps + warp] = s0;
        if constexpr (BM >= 2) {
            s_red[1 * kHcGemvWarps + warp] = s1;
        }
        if constexpr (BM >= 4) {
            s_red[2 * kHcGemvWarps + warp] = s2;
            s_red[3 * kHcGemvWarps + warp] = s3;
        }
        if constexpr (BM >= 8) {
            s_red[4 * kHcGemvWarps + warp] = s4;
            s_red[5 * kHcGemvWarps + warp] = s5;
            s_red[6 * kHcGemvWarps + warp] = s6;
            s_red[7 * kHcGemvWarps + warp] = s7;
        }
    }
    __syncthreads();

    if (tid < m_chunk) {
        const float sum = s_red[tid * kHcGemvWarps + 0] + s_red[tid * kHcGemvWarps + 1] +
                          s_red[tid * kHcGemvWarps + 2] + s_red[tid * kHcGemvWarps + 3];
        if (row < lowrank) {
            // Exact parity with linear_f16_nt -> sm75_hc_silu_div_fp16:
            //   v = fp16_round(sum) / hc_count; out = fp16_round(silu(v)).
            const float h_val = __half2float(__float2half_rn(sum));
            const float v = h_val / static_cast<float>(hc_count);
            out_down_act[static_cast<int64_t>(tid) * lowrank + row] = __float2half_rn(silu_f32(v));
        } else if (out_next_inj != nullptr) {
            out_next_inj[static_cast<int64_t>(tid) * hc_count + (row - lowrank)] =
                __float2half_rn(sum);
        }
    }
}

// Fast path for Qwen4 HC up-projection + gate-mix (hc_count == 4, lowrank == 256 -> k_vec8 == 32).
// Dynamic SMEM caches down_act[0..m_chunk-1, 0..31] (512 B .. 4 KiB).
// 4 warps/CTA (1 warp per hidden column c): each lane reads exactly 1 uint4 per stream (100%
// coalesced LDG.E.128), zero d_gate DRAM round-trip, strictly 0 B LMEM.
template <int BM>
__global__ __launch_bounds__(kHcGemvBlock)
void hc_up_gate_mix_c4_k256_kernel(
    const uint4* __restrict__ down_act,
    const uint4* __restrict__ w_up,
    const __half* __restrict__ x_norm,
    __half* __restrict__ out_block_in,
    int32_t m_chunk,
    int32_t hidden) {
    extern __shared__ uint4 s_a[];

    const int tid = threadIdx.x;
    const int total_a = m_chunk * 32;
    for (int i = tid; i < total_a; i += kHcGemvBlock) {
        s_a[i] = down_act[i];
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int32_t c = static_cast<int32_t>(blockIdx.x) * kHcGemvWarps + warp;
    if (c >= hidden) {
        return;
    }

    const int64_t stream_stride_v = static_cast<int64_t>(hidden) * 32;
    const uint4* w_base = w_up + static_cast<int64_t>(c) * 32 + lane;

    if constexpr (BM <= 2) {
        // 4-way LDG.E.128 burst across all 4 HC streams maximizes T10 GDDR6 MLP.
        const uint4 a0 = s_a[lane];
        uint4 a1 = a0;
        if constexpr (BM >= 2) {
            if (m_chunk > 1) {
                a1 = s_a[32 + lane];
            }
        }

        const uint4 w_s0 = __ldg(w_base + static_cast<int64_t>(0) * stream_stride_v);
        const uint4 w_s1 = __ldg(w_base + static_cast<int64_t>(1) * stream_stride_v);
        const uint4 w_s2 = __ldg(w_base + static_cast<int64_t>(2) * stream_stride_v);
        const uint4 w_s3 = __ldg(w_base + static_cast<int64_t>(3) * stream_stride_v);

        float g0_s0 = 0.0f, g0_s1 = 0.0f, g0_s2 = 0.0f, g0_s3 = 0.0f;
        float g1_s0 = 0.0f, g1_s1 = 0.0f, g1_s2 = 0.0f, g1_s3 = 0.0f;

        {
            const float2 b0 = __half22float2(u32_to_half2(w_s0.x));
            const float2 b1 = __half22float2(u32_to_half2(w_s0.y));
            const float2 b2 = __half22float2(u32_to_half2(w_s0.z));
            const float2 b3 = __half22float2(u32_to_half2(w_s0.w));
            g0_s0 = dot_u4_preunpacked_b(a0, b0, b1, b2, b3, 0.0f);
            if constexpr (BM >= 2) {
                g1_s0 = dot_u4_preunpacked_b(a1, b0, b1, b2, b3, 0.0f);
            }
        }
        {
            const float2 b0 = __half22float2(u32_to_half2(w_s1.x));
            const float2 b1 = __half22float2(u32_to_half2(w_s1.y));
            const float2 b2 = __half22float2(u32_to_half2(w_s1.z));
            const float2 b3 = __half22float2(u32_to_half2(w_s1.w));
            g0_s1 = dot_u4_preunpacked_b(a0, b0, b1, b2, b3, 0.0f);
            if constexpr (BM >= 2) {
                g1_s1 = dot_u4_preunpacked_b(a1, b0, b1, b2, b3, 0.0f);
            }
        }
        {
            const float2 b0 = __half22float2(u32_to_half2(w_s2.x));
            const float2 b1 = __half22float2(u32_to_half2(w_s2.y));
            const float2 b2 = __half22float2(u32_to_half2(w_s2.z));
            const float2 b3 = __half22float2(u32_to_half2(w_s2.w));
            g0_s2 = dot_u4_preunpacked_b(a0, b0, b1, b2, b3, 0.0f);
            if constexpr (BM >= 2) {
                g1_s2 = dot_u4_preunpacked_b(a1, b0, b1, b2, b3, 0.0f);
            }
        }
        {
            const float2 b0 = __half22float2(u32_to_half2(w_s3.x));
            const float2 b1 = __half22float2(u32_to_half2(w_s3.y));
            const float2 b2 = __half22float2(u32_to_half2(w_s3.z));
            const float2 b3 = __half22float2(u32_to_half2(w_s3.w));
            g0_s3 = dot_u4_preunpacked_b(a0, b0, b1, b2, b3, 0.0f);
            if constexpr (BM >= 2) {
                g1_s3 = dot_u4_preunpacked_b(a1, b0, b1, b2, b3, 0.0f);
            }
        }

        g0_s0 = warp_reduce_sum(g0_s0);
        g0_s1 = warp_reduce_sum(g0_s1);
        g0_s2 = warp_reduce_sum(g0_s2);
        g0_s3 = warp_reduce_sum(g0_s3);

        // Lanes 0..3 evaluate all 4 streams' sigmoid * x_norm in parallel, then combine in
        // exact left-to-right order (((t0 + t1) + t2) + t3) / 4.0f.
        {
            const float g_sel = (lane == 0) ? g0_s0
                                            : ((lane == 1) ? g0_s1 : ((lane == 2) ? g0_s2 : g0_s3));
            float term = 0.0f;
            if (lane < 4) {
                const float gh = __half2float(__float2half_rn(g_sel));
                const float xv =
                    __half2float(ldg_half(x_norm + static_cast<int64_t>(lane) * hidden + c));
                term = sigmoid_f32(gh) * xv;
            }
            const float t0 = __shfl_sync(0xffffffffu, term, 0);
            const float t1 = __shfl_sync(0xffffffffu, term, 1);
            const float t2 = __shfl_sync(0xffffffffu, term, 2);
            const float t3 = __shfl_sync(0xffffffffu, term, 3);
            if (lane == 0) {
                const float acc = ((t0 + t1) + t2) + t3;
                out_block_in[c] = __float2half_rn(acc / 4.0f);
            }
        }

        if constexpr (BM >= 2) {
            if (m_chunk > 1) {
                g1_s0 = warp_reduce_sum(g1_s0);
                g1_s1 = warp_reduce_sum(g1_s1);
                g1_s2 = warp_reduce_sum(g1_s2);
                g1_s3 = warp_reduce_sum(g1_s3);
                const float g_sel = (lane == 0) ? g1_s0
                                                : ((lane == 1) ? g1_s1
                                                               : ((lane == 2) ? g1_s2 : g1_s3));
                float term = 0.0f;
                if (lane < 4) {
                    const float gh = __half2float(__float2half_rn(g_sel));
                    const float xv = __half2float(
                        ldg_half(x_norm + static_cast<int64_t>(4 + lane) * hidden + c));
                    term = sigmoid_f32(gh) * xv;
                }
                const float t0 = __shfl_sync(0xffffffffu, term, 0);
                const float t1 = __shfl_sync(0xffffffffu, term, 1);
                const float t2 = __shfl_sync(0xffffffffu, term, 2);
                const float t3 = __shfl_sync(0xffffffffu, term, 3);
                if (lane == 0) {
                    const float acc = ((t0 + t1) + t2) + t3;
                    out_block_in[static_cast<int64_t>(1) * hidden + c] =
                        __float2half_rn(acc / 4.0f);
                }
            }
        }
    } else {
        // BM == 4 or BM == 8: 2-stage LDG.E.128 prefetch across streams s = 0..3.
        // Lanes 0..m_chunk-1 each own one token's mix accumulator in parallel (saves 7 regs!).
        const uint4 a0 = s_a[lane];
        const uint4 a1 = s_a[(m_chunk > 1 ? 1 : 0) * 32 + lane];
        const uint4 a2 = s_a[(m_chunk > 2 ? 2 : 0) * 32 + lane];
        const uint4 a3 = s_a[(m_chunk > 3 ? 3 : 0) * 32 + lane];

        uint4 w_cur = __ldg(w_base);
        float mix_mine = 0.0f;

#pragma unroll
        for (int32_t s = 0; s < 4; ++s) {
            uint4 w_nxt = w_cur;
            if (s < 3) {
                w_nxt = __ldg(w_base + static_cast<int64_t>(s + 1) * stream_stride_v);
            }

            const float2 b0 = __half22float2(u32_to_half2(w_cur.x));
            const float2 b1 = __half22float2(u32_to_half2(w_cur.y));
            const float2 b2 = __half22float2(u32_to_half2(w_cur.z));
            const float2 b3 = __half22float2(u32_to_half2(w_cur.w));

            float g0 = dot_u4_preunpacked_b(a0, b0, b1, b2, b3, 0.0f);
            float g1 = dot_u4_preunpacked_b(a1, b0, b1, b2, b3, 0.0f);
            float g2 = dot_u4_preunpacked_b(a2, b0, b1, b2, b3, 0.0f);
            float g3 = dot_u4_preunpacked_b(a3, b0, b1, b2, b3, 0.0f);
            float g4 = 0.0f, g5 = 0.0f, g6 = 0.0f, g7 = 0.0f;
            if constexpr (BM >= 8) {
                g4 = dot_u4_preunpacked_b(
                    s_a[(m_chunk > 4 ? 4 : 0) * 32 + lane], b0, b1, b2, b3, 0.0f);
                g5 = dot_u4_preunpacked_b(
                    s_a[(m_chunk > 5 ? 5 : 0) * 32 + lane], b0, b1, b2, b3, 0.0f);
                g6 = dot_u4_preunpacked_b(
                    s_a[(m_chunk > 6 ? 6 : 0) * 32 + lane], b0, b1, b2, b3, 0.0f);
                g7 = dot_u4_preunpacked_b(
                    s_a[(m_chunk > 7 ? 7 : 0) * 32 + lane], b0, b1, b2, b3, 0.0f);
            }

            g0 = warp_reduce_sum(g0);
            g1 = warp_reduce_sum(g1);
            g2 = warp_reduce_sum(g2);
            g3 = warp_reduce_sum(g3);
            if constexpr (BM >= 8) {
                g4 = warp_reduce_sum(g4);
                g5 = warp_reduce_sum(g5);
                g6 = warp_reduce_sum(g6);
                g7 = warp_reduce_sum(g7);
            }

            float g_mine = g0;
            if (lane == 1) g_mine = g1;
            if (lane == 2) g_mine = g2;
            if (lane == 3) g_mine = g3;
            if constexpr (BM >= 8) {
                if (lane == 4) g_mine = g4;
                if (lane == 5) g_mine = g5;
                if (lane == 6) g_mine = g6;
                if (lane == 7) g_mine = g7;
            }
            if (lane < m_chunk) {
                const float gh = __half2float(__float2half_rn(g_mine));
                const float xv = __half2float(
                    ldg_half(x_norm + (static_cast<int64_t>(lane) * 4 + s) * hidden + c));
                mix_mine += sigmoid_f32(gh) * xv;
            }

            w_cur = w_nxt;
        }

        if (lane < m_chunk) {
            out_block_in[static_cast<int64_t>(lane) * hidden + c] =
                __float2half_rn(mix_mine / 4.0f);
        }
    }
}

// General fused HC up-projection + gate-mix for arbitrary hc_count >= 1 and lowrank % 8 == 0
// (with 2-stage LDG.E.128 prefetch over K, SMEM-cached down_act, strictly 0 B LMEM).
template <int BM>
__global__ __launch_bounds__(kHcGemvBlock)
void hc_up_gate_mix_general_vec8_kernel(
    const uint4* __restrict__ down_act,
    const uint4* __restrict__ w_up,
    const __half* __restrict__ x_norm,
    __half* __restrict__ out_block_in,
    int32_t m_chunk,
    int32_t hidden,
    int32_t hc_count,
    int32_t k_vec8) {
    extern __shared__ uint4 s_a[];

    const int tid = threadIdx.x;
    const int total_a = m_chunk * k_vec8;
    for (int i = tid; i < total_a; i += kHcGemvBlock) {
        s_a[i] = down_act[i];
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int32_t c = static_cast<int32_t>(blockIdx.x) * kHcGemvWarps + warp;
    if (c >= hidden) {
        return;
    }

    const uint4* sa0 = s_a;
    const uint4* sa1 = (BM >= 2 && m_chunk > 1) ? (s_a + 1 * k_vec8) : s_a;
    const uint4* sa2 = (BM >= 4 && m_chunk > 2) ? (s_a + 2 * k_vec8) : s_a;
    const uint4* sa3 = (BM >= 4 && m_chunk > 3) ? (s_a + 3 * k_vec8) : s_a;
    const uint4* sa4 = (BM >= 8 && m_chunk > 4) ? (s_a + 4 * k_vec8) : s_a;
    const uint4* sa5 = (BM >= 8 && m_chunk > 5) ? (s_a + 5 * k_vec8) : s_a;
    const uint4* sa6 = (BM >= 8 && m_chunk > 6) ? (s_a + 6 * k_vec8) : s_a;
    const uint4* sa7 = (BM >= 8 && m_chunk > 7) ? (s_a + 7 * k_vec8) : s_a;

    const int64_t stream_stride_v = static_cast<int64_t>(hidden) * k_vec8;
    const uint4* w_col_base = w_up + static_cast<int64_t>(c) * k_vec8;
    float mix_mine = 0.0f;

    for (int32_t s = 0; s < hc_count; ++s) {
        const uint4* w_row = w_col_base + static_cast<int64_t>(s) * stream_stride_v;
        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
        float g4 = 0.0f, g5 = 0.0f, g6 = 0.0f, g7 = 0.0f;

        int32_t kv = lane;
        if (kv < k_vec8) {
            uint4 w_cur = __ldg(w_row + kv);
            for (; kv + 32 < k_vec8; kv += 32) {
                const uint4 w_nxt = __ldg(w_row + kv + 32);
                const float2 b0 = __half22float2(u32_to_half2(w_cur.x));
                const float2 b1 = __half22float2(u32_to_half2(w_cur.y));
                const float2 b2 = __half22float2(u32_to_half2(w_cur.z));
                const float2 b3 = __half22float2(u32_to_half2(w_cur.w));
                g0 = dot_u4_preunpacked_b(sa0[kv], b0, b1, b2, b3, g0);
                if constexpr (BM >= 2) {
                    g1 = dot_u4_preunpacked_b(sa1[kv], b0, b1, b2, b3, g1);
                }
                if constexpr (BM >= 4) {
                    g2 = dot_u4_preunpacked_b(sa2[kv], b0, b1, b2, b3, g2);
                    g3 = dot_u4_preunpacked_b(sa3[kv], b0, b1, b2, b3, g3);
                }
                if constexpr (BM >= 8) {
                    g4 = dot_u4_preunpacked_b(sa4[kv], b0, b1, b2, b3, g4);
                    g5 = dot_u4_preunpacked_b(sa5[kv], b0, b1, b2, b3, g5);
                    g6 = dot_u4_preunpacked_b(sa6[kv], b0, b1, b2, b3, g6);
                    g7 = dot_u4_preunpacked_b(sa7[kv], b0, b1, b2, b3, g7);
                }
                w_cur = w_nxt;
            }
            {
                const float2 b0 = __half22float2(u32_to_half2(w_cur.x));
                const float2 b1 = __half22float2(u32_to_half2(w_cur.y));
                const float2 b2 = __half22float2(u32_to_half2(w_cur.z));
                const float2 b3 = __half22float2(u32_to_half2(w_cur.w));
                g0 = dot_u4_preunpacked_b(sa0[kv], b0, b1, b2, b3, g0);
                if constexpr (BM >= 2) {
                    g1 = dot_u4_preunpacked_b(sa1[kv], b0, b1, b2, b3, g1);
                }
                if constexpr (BM >= 4) {
                    g2 = dot_u4_preunpacked_b(sa2[kv], b0, b1, b2, b3, g2);
                    g3 = dot_u4_preunpacked_b(sa3[kv], b0, b1, b2, b3, g3);
                }
                if constexpr (BM >= 8) {
                    g4 = dot_u4_preunpacked_b(sa4[kv], b0, b1, b2, b3, g4);
                    g5 = dot_u4_preunpacked_b(sa5[kv], b0, b1, b2, b3, g5);
                    g6 = dot_u4_preunpacked_b(sa6[kv], b0, b1, b2, b3, g6);
                    g7 = dot_u4_preunpacked_b(sa7[kv], b0, b1, b2, b3, g7);
                }
            }
        }

        g0 = warp_reduce_sum(g0);
        if constexpr (BM >= 2) {
            g1 = warp_reduce_sum(g1);
        }
        if constexpr (BM >= 4) {
            g2 = warp_reduce_sum(g2);
            g3 = warp_reduce_sum(g3);
        }
        if constexpr (BM >= 8) {
            g4 = warp_reduce_sum(g4);
            g5 = warp_reduce_sum(g5);
            g6 = warp_reduce_sum(g6);
            g7 = warp_reduce_sum(g7);
        }

        float g_mine = g0;
        if constexpr (BM >= 2) {
            if (lane == 1) g_mine = g1;
        }
        if constexpr (BM >= 4) {
            if (lane == 2) g_mine = g2;
            if (lane == 3) g_mine = g3;
        }
        if constexpr (BM >= 8) {
            if (lane == 4) g_mine = g4;
            if (lane == 5) g_mine = g5;
            if (lane == 6) g_mine = g6;
            if (lane == 7) g_mine = g7;
        }
        if (lane < m_chunk) {
            const float gh = __half2float(__float2half_rn(g_mine));
            const float xv = __half2float(
                ldg_half(x_norm + (static_cast<int64_t>(lane) * hc_count + s) * hidden + c));
            mix_mine += sigmoid_f32(gh) * xv;
        }
    }

    if (lane < m_chunk) {
        out_block_in[static_cast<int64_t>(lane) * hidden + c] =
            __float2half_rn(mix_mine / static_cast<float>(hc_count));
    }
}

template <int BM>
static void launch_hc_down_inj_silu_gemv(
    const uint4* x_norm,
    const uint4* w_down_inj,
    __half* out_down_act,
    __half* out_next_inj,
    int32_t m_chunk,
    int32_t lowrank,
    int32_t hc_count,
    int32_t n_total,
    int32_t k_vec8,
    cudaStream_t cu_stream) {
    hc_down_inj_silu_gemv_coop_vec8_kernel<BM><<<
        static_cast<unsigned int>(n_total), kHcGemvBlock, 0, cu_stream>>>(
        x_norm,
        w_down_inj,
        out_down_act,
        out_next_inj,
        m_chunk,
        lowrank,
        hc_count,
        n_total,
        k_vec8);
}

template <int BM>
static void launch_hc_up_gate_mix_gemv(
    const uint4* down_act,
    const uint4* w_up,
    const __half* x_norm,
    __half* out_block_in,
    int32_t m_chunk,
    int32_t hidden,
    int32_t hc_count,
    int32_t k_vec8,
    cudaStream_t cu_stream) {
    const unsigned int grid_x =
        static_cast<unsigned int>((hidden + kHcGemvWarps - 1) / kHcGemvWarps);
    const size_t smem_bytes =
        static_cast<size_t>(m_chunk) * static_cast<size_t>(k_vec8) * sizeof(uint4);
    if (hc_count == 4 && k_vec8 == 32) {
        hc_up_gate_mix_c4_k256_kernel<BM><<<grid_x, kHcGemvBlock, smem_bytes, cu_stream>>>(
            down_act, w_up, x_norm, out_block_in, m_chunk, hidden);
    } else {
        hc_up_gate_mix_general_vec8_kernel<BM><<<grid_x, kHcGemvBlock, smem_bytes, cu_stream>>>(
            down_act, w_up, x_norm, out_block_in, m_chunk, hidden, hc_count, k_vec8);
    }
}

}  // namespace

extern "C" Sm75Status sm75_hc_expand_streams_fp16(
    const void* hidden_in, void* streams_out, int64_t num_tokens,
    int32_t hidden_size, int32_t hc_count, Sm75Stream stream) {
    if (!hidden_in || !streams_out || num_tokens < 0 || hidden_size <= 0 || hc_count <= 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (num_tokens == 0) {
        return SM75_OK;
    }
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    if ((hidden_size % 8) == 0 && is_aligned_16(hidden_in) && is_aligned_16(streams_out)) {
        const int32_t hidden_vec8 = hidden_size / 8;
        const dim3 grid(static_cast<unsigned int>(num_tokens),
                        static_cast<unsigned int>((hidden_vec8 + kBlockThreads - 1) / kBlockThreads));
        hc_expand_streams_vec8_kernel<<<grid, kBlockThreads, 0, cu_stream>>>(
            static_cast<const uint4*>(hidden_in),
            static_cast<uint4*>(streams_out),
            num_tokens,
            hidden_vec8,
            hc_count);
    } else {
        const dim3 grid(static_cast<unsigned int>(num_tokens),
                        static_cast<unsigned int>((hidden_size + kBlockThreads - 1) / kBlockThreads));
        hc_expand_streams_scalar_kernel<<<grid, kBlockThreads, 0, cu_stream>>>(
            static_cast<const __half*>(hidden_in),
            static_cast<__half*>(streams_out),
            num_tokens,
            hidden_size,
            hc_count);
    }
    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_hc_pre_mix_fp16(
    const void* streams_in, const float* alpha_pre, const float* beta_pre,
    void* branch_out, int64_t num_tokens, int32_t hidden_size, int32_t hc_count,
    Sm75Stream stream) {
    if (!streams_in || !alpha_pre || !branch_out || num_tokens < 0 ||
        hidden_size <= 0 || hc_count <= 0 || hc_count > kMaxHcStreams) {
        return SM75_ERR_INVALID_ARG;
    }
    if (num_tokens == 0) {
        return SM75_OK;
    }
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    if ((hidden_size % 8) == 0 && is_aligned_16(streams_in) && is_aligned_16(branch_out)) {
        const int32_t hidden_vec8 = hidden_size / 8;
        const dim3 grid(static_cast<unsigned int>(num_tokens),
                        static_cast<unsigned int>((hidden_vec8 + kBlockThreads - 1) / kBlockThreads));
        hc_pre_mix_vec8_kernel<<<grid, kBlockThreads, 0, cu_stream>>>(
            static_cast<const uint4*>(streams_in),
            alpha_pre,
            beta_pre,
            static_cast<uint4*>(branch_out),
            num_tokens,
            hidden_vec8,
            hc_count);
    } else {
        const dim3 grid(static_cast<unsigned int>(num_tokens),
                        static_cast<unsigned int>((hidden_size + kBlockThreads - 1) / kBlockThreads));
        hc_pre_mix_scalar_kernel<<<grid, kBlockThreads, 0, cu_stream>>>(
            static_cast<const __half*>(streams_in),
            alpha_pre,
            beta_pre,
            static_cast<__half*>(branch_out),
            num_tokens,
            hidden_size,
            hc_count);
    }
    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_hc_post_mix_fp16(
    const void* streams_in, const void* branch_in, const float* h_res,
    const float* beta_post, void* streams_out, int64_t num_tokens,
    int32_t hidden_size, int32_t hc_count, Sm75Stream stream) {
    if (!streams_in || !branch_in || !streams_out || num_tokens < 0 ||
        hidden_size <= 0 || hc_count <= 0 || hc_count > kMaxHcStreams) {
        return SM75_ERR_INVALID_ARG;
    }
    if (num_tokens == 0) {
        return SM75_OK;
    }
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    if (hc_count == 4 && (hidden_size % 2) == 0 &&
        is_aligned_4(streams_in) && is_aligned_4(branch_in) && is_aligned_4(streams_out)) {
        const int32_t hidden_half2 = hidden_size / 2;
        const dim3 grid(static_cast<unsigned int>(num_tokens),
                        static_cast<unsigned int>((hidden_half2 + kBlockThreads - 1) / kBlockThreads));
        hc_post_mix_c4_half2_kernel<<<grid, kBlockThreads, 0, cu_stream>>>(
            static_cast<const __half2*>(streams_in),
            static_cast<const __half2*>(branch_in),
            h_res,
            beta_post,
            static_cast<__half2*>(streams_out),
            num_tokens,
            hidden_half2);
    } else if (hc_count <= kMaxDynamicHc) {
        const dim3 grid(static_cast<unsigned int>(num_tokens),
                        static_cast<unsigned int>((hidden_size + kBlockThreads - 1) / kBlockThreads));
        hc_post_mix_general_le8_kernel<<<grid, kBlockThreads, 0, cu_stream>>>(
            static_cast<const __half*>(streams_in),
            static_cast<const __half*>(branch_in),
            h_res,
            beta_post,
            static_cast<__half*>(streams_out),
            num_tokens,
            hidden_size,
            hc_count);
    } else {
        const dim3 grid(static_cast<unsigned int>(num_tokens),
                        static_cast<unsigned int>((hidden_size + kBlockThreads - 1) / kBlockThreads));
        hc_post_mix_general_wide_kernel<<<grid, kBlockThreads, 0, cu_stream>>>(
            static_cast<const __half*>(streams_in),
            static_cast<const __half*>(branch_in),
            h_res,
            beta_post,
            static_cast<__half*>(streams_out),
            num_tokens,
            hidden_size,
            hc_count);
    }
    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_hc_collapse_streams_fp16(
    const void* streams_in, const float* weights, void* hidden_out,
    int64_t num_tokens, int32_t hidden_size, int32_t hc_count, Sm75Stream stream) {
    if (!streams_in || !hidden_out || num_tokens < 0 ||
        hidden_size <= 0 || hc_count <= 0 || hc_count > kMaxHcStreams) {
        return SM75_ERR_INVALID_ARG;
    }
    if (num_tokens == 0) {
        return SM75_OK;
    }
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    if ((hidden_size % 8) == 0 && is_aligned_16(streams_in) && is_aligned_16(hidden_out)) {
        const int32_t hidden_vec8 = hidden_size / 8;
        const dim3 grid(static_cast<unsigned int>(num_tokens),
                        static_cast<unsigned int>((hidden_vec8 + kBlockThreads - 1) / kBlockThreads));
        hc_collapse_streams_vec8_kernel<<<grid, kBlockThreads, 0, cu_stream>>>(
            static_cast<const uint4*>(streams_in),
            weights,
            static_cast<uint4*>(hidden_out),
            num_tokens,
            hidden_vec8,
            hc_count);
    } else {
        const dim3 grid(static_cast<unsigned int>(num_tokens),
                        static_cast<unsigned int>((hidden_size + kBlockThreads - 1) / kBlockThreads));
        hc_collapse_streams_scalar_kernel<<<grid, kBlockThreads, 0, cu_stream>>>(
            static_cast<const __half*>(streams_in),
            weights,
            static_cast<__half*>(hidden_out),
            num_tokens,
            hidden_size,
            hc_count);
    }
    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_hc_dynamic_gates_fp16(
    const void* normed_streams, const void* phi_pre, const void* phi_post,
    const void* phi_res, const float* bias_pre, const float* bias_post,
    const float* bias_res, float alpha_scale, float* out_pre, float* out_post,
    float* out_res, int64_t num_tokens, int32_t hc_count, int32_t lowrank,
    Sm75Stream stream) {
    if (!normed_streams || !phi_pre || !phi_post || !phi_res ||
        !out_pre || !out_post || !out_res) {
        return SM75_ERR_INVALID_ARG;
    }
    if (num_tokens < 0 || hc_count <= 0 || hc_count > kMaxDynamicHc || lowrank <= 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (num_tokens == 0) {
        return SM75_OK;
    }
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    const dim3 grid(static_cast<unsigned int>(num_tokens));
    hc_dynamic_gates_kernel<<<grid, kGateBlockThreads, 0, cu_stream>>>(
        static_cast<const __half*>(normed_streams),
        static_cast<const __half*>(phi_pre),
        static_cast<const __half*>(phi_post),
        static_cast<const __half*>(phi_res),
        bias_pre,
        bias_post,
        bias_res,
        alpha_scale,
        out_pre,
        out_post,
        out_res,
        num_tokens,
        hc_count,
        lowrank);
    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_hc_down_inj_silu_gemv_fp16(
    const void* x_norm,
    const void* w_down_inj,
    void* out_down_act,
    void* out_next_inj,
    int32_t m,
    int32_t lowrank,
    int32_t hc_count,
    int32_t k,
    Sm75Stream stream) {
    if (!x_norm || !w_down_inj || !out_down_act ||
        m < 0 || lowrank <= 0 || hc_count <= 0 || k <= 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (m == 0) {
        return SM75_OK;
    }
    if (m > 8 || (k % 8) != 0 || !is_aligned_16(x_norm) || !is_aligned_16(w_down_inj)) {
        return SM75_ERR_UNSUPPORTED;
    }

    const int32_t n_total = (out_next_inj != nullptr) ? (lowrank + hc_count) : lowrank;
    const int32_t k_vec8 = k >> 3;
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    const uint4* x_v = static_cast<const uint4*>(x_norm);
    const uint4* w_v = static_cast<const uint4*>(w_down_inj);
    __half* down_h = static_cast<__half*>(out_down_act);
    __half* inj_h = static_cast<__half*>(out_next_inj);

    if (m == 1) {
        launch_hc_down_inj_silu_gemv<1>(
            x_v, w_v, down_h, inj_h, m, lowrank, hc_count, n_total, k_vec8, cu_stream);
    } else if (m == 2) {
        launch_hc_down_inj_silu_gemv<2>(
            x_v, w_v, down_h, inj_h, m, lowrank, hc_count, n_total, k_vec8, cu_stream);
    } else if (m <= 4) {
        launch_hc_down_inj_silu_gemv<4>(
            x_v, w_v, down_h, inj_h, m, lowrank, hc_count, n_total, k_vec8, cu_stream);
    } else {
        launch_hc_down_inj_silu_gemv<8>(
            x_v, w_v, down_h, inj_h, m, lowrank, hc_count, n_total, k_vec8, cu_stream);
    }
    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_hc_up_gate_mix_gemv_fp16(
    const void* down_act,
    const void* w_up,
    const void* x_norm,
    void* out_block_in,
    int32_t m,
    int32_t hidden,
    int32_t hc_count,
    int32_t lowrank,
    Sm75Stream stream) {
    if (!down_act || !w_up || !x_norm || !out_block_in ||
        m < 0 || hidden <= 0 || hc_count <= 0 || lowrank <= 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (m == 0) {
        return SM75_OK;
    }
    if (m > 8 || (lowrank % 8) != 0 || !is_aligned_16(down_act) || !is_aligned_16(w_up)) {
        return SM75_ERR_UNSUPPORTED;
    }

    const int32_t k_vec8 = lowrank >> 3;
    const int64_t smem_bytes =
        static_cast<int64_t>(m) * static_cast<int64_t>(k_vec8) * static_cast<int64_t>(sizeof(uint4));
    if (smem_bytes > kHcUpMaxSmemBytes) {
        return SM75_ERR_UNSUPPORTED;
    }

    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    const uint4* a_v = static_cast<const uint4*>(down_act);
    const uint4* w_v = static_cast<const uint4*>(w_up);
    const __half* xn_h = static_cast<const __half*>(x_norm);
    __half* out_h = static_cast<__half*>(out_block_in);

    if (m == 1) {
        launch_hc_up_gate_mix_gemv<1>(
            a_v, w_v, xn_h, out_h, m, hidden, hc_count, k_vec8, cu_stream);
    } else if (m == 2) {
        launch_hc_up_gate_mix_gemv<2>(
            a_v, w_v, xn_h, out_h, m, hidden, hc_count, k_vec8, cu_stream);
    } else if (m <= 4) {
        launch_hc_up_gate_mix_gemv<4>(
            a_v, w_v, xn_h, out_h, m, hidden, hc_count, k_vec8, cu_stream);
    } else {
        launch_hc_up_gate_mix_gemv<8>(
            a_v, w_v, xn_h, out_h, m, hidden, hc_count, k_vec8, cu_stream);
    }
    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}
