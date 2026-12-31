// SPDX-License-Identifier: Apache-2.0
// Pure C-ABI SM75 (Turing / Tesla T10) v0.2.2-beta9 Strided & Gated MoE / GDN Kernels:
//   1. sm75_topk_softmax_strided_fp16             (strided FP16 router [T, stride] -> topk FP32/I32)
//   2. sm75_silu_and_mul_gated_fp16               (fused sigmoid(scalar_gate) * silu(g) * u -> FP16)
//   3. sm75_silu_mul_gated_to_int8_g128           (fused sigmoid(scalar_gate) * silu(g) * u -> INT8 g128)
//   4. sm75_gdn_conv1d_split_l2norm_strided_fp16  (strided [T, 3072|3088] Conv1D + Split + L2Norm)
//   5. sm75_gdn_rmsnorm_sigmoid_gate_strided_fp16 (strided Z [T, 3072|3088] RMSNorm * sigmoid(z))
//   6. sm75_gdn_fused_sigmoid_gating_strided_fp16 (strided AB [T, 16|3088] -> FP32 g & beta)
//
// Zero PyTorch / Python deps, strictly sm_75-only, 0 B LMEM + 0 B STACK, 100% CUDA Graph safe,
// 100% mathematical & rounding parity with unstrided counterparts.

#include "sm75_aot.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <math_constants.h>
#include <stdint.h>

namespace {

constexpr int kWarpSize = 32;
constexpr int kTopkWarpsPerBlock = 4;
constexpr int kMaxTopK = 32;
constexpr int kElemThreads = 256;
constexpr int kQuantThreads = 128;
constexpr int kQuantWarps = kQuantThreads / 32;
constexpr int kBlock128 = 128;
constexpr int kWarps128 = kBlock128 / 32;
constexpr float kMinQuantAmax = 1e-30f;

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

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float ptx_exp2_f32(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float ptx_exp_f32(float x) {
    constexpr float kLog2E = 1.44269504088896340736f;
    return ptx_exp2_f32(x * kLog2E);
}

__device__ __forceinline__ float gdn_silu_f16_f32(float x) {
    const float y = x * __frcp_rn(1.0f + ptx_exp_f32(-x));
    return __half2float(__float2half_rn(y));
}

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

__device__ __forceinline__ void gdn_find_seq_bounds(
    const int32_t* __restrict__ cu_seqlens, int32_t num_seqs, int32_t t_fixed, int32_t t,
    int32_t& seq, int32_t& seq_start) {
    if (cu_seqlens == nullptr) {
        seq = (t_fixed > 0) ? (t / t_fixed) : 0;
        seq_start = seq * t_fixed;
        return;
    }
    int32_t lo = 0, hi = num_seqs - 1;
    while (lo < hi) {
        const int32_t mid = (lo + hi + 1) >> 1;
        if (cu_seqlens[mid] <= t) lo = mid; else hi = mid - 1;
    }
    seq = lo;
    seq_start = cu_seqlens[lo];
}

// =========================================================================
// 1. Strided Warp-Level Top-K Softmax FP16 (0 B LMEM, 0 B STACK)
// =========================================================================
template <int MAX_SLOTS, bool RENORM>
__global__ __launch_bounds__(kWarpSize * kTopkWarpsPerBlock)
void topk_softmax_strided_fp16_kernel(
    const __half* __restrict__ gating_fp16,
    int32_t gate_row_stride,
    float* __restrict__ out_weights_fp32,
    int32_t* __restrict__ out_ids_i32,
    int32_t num_tokens,
    int32_t num_experts,
    int32_t top_k) {
    const int warp_in_block = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int64_t token = static_cast<int64_t>(blockIdx.x) * kTopkWarpsPerBlock + warp_in_block;
    if (token >= num_tokens) {
        return;
    }

    __shared__ float s_top_exp[kTopkWarpsPerBlock][kMaxTopK];
    __shared__ int32_t s_top_idx[kTopkWarpsPerBlock][kMaxTopK];

    const __half* row = gating_fp16 + token * static_cast<int64_t>(gate_row_stride);

    float vals[MAX_SLOTS];
#pragma unroll
    for (int i = 0; i < MAX_SLOTS; ++i) {
        const int e = i * kWarpSize + lane;
        vals[i] = (e < num_experts) ? __half2float(row[e]) : -CUDART_INF_F;
    }

    float max_logit = 0.0f;
    float sum_r = 0.0f;
    float sum_all = 0.0f;

    for (int step = 0; step < top_k; ++step) {
        float best_val = -CUDART_INF_F;
        int best_idx = -1;
        int best_slot = -1;

#pragma unroll
        for (int i = 0; i < MAX_SLOTS; ++i) {
            const int e = i * kWarpSize + lane;
            const float v = vals[i];
            if (e < num_experts &&
                (v > best_val || (v == best_val && (best_idx < 0 || e < best_idx)))) {
                best_val = v;
                best_idx = e;
                best_slot = i;
            }
        }

        float w_val = best_val;
        int w_idx = best_idx;
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float o_val = __shfl_xor_sync(0xffffffffu, w_val, offset);
            const int o_idx = __shfl_xor_sync(0xffffffffu, w_idx, offset);
            if (o_val > w_val || (o_val == w_val && o_idx >= 0 && (w_idx < 0 || o_idx < w_idx))) {
                w_val = o_val;
                w_idx = o_idx;
            }
        }

        if (step == 0) {
            max_logit = w_val;
            if constexpr (!RENORM) {
                float lane_sum = 0.0f;
#pragma unroll
                for (int i = 0; i < MAX_SLOTS; ++i) {
                    const int e = i * kWarpSize + lane;
                    if (e < num_experts) {
                        lane_sum += expf(vals[i] - max_logit);
                    }
                }
                sum_all = warp_reduce_sum(lane_sum);
            }
        }

        if (best_idx == w_idx && best_slot >= 0) {
#pragma unroll
            for (int i = 0; i < MAX_SLOTS; ++i) {
                if (i == best_slot) {
                    vals[i] = -CUDART_INF_F;
                }
            }
        }

        const float e_val = expf(w_val - max_logit);
        if (lane == 0) {
            s_top_exp[warp_in_block][step] = e_val;
            s_top_idx[warp_in_block][step] = w_idx;
        }
        if constexpr (RENORM) {
            sum_r += e_val;
        }
    }

    __syncwarp();

    const float denom = fmaxf(RENORM ? sum_r : sum_all, 1e-8f);
    const float inv_denom = 1.0f / denom;

    float* out_w = out_weights_fp32 + token * top_k;
    int32_t* out_id = out_ids_i32 + token * top_k;
    if (lane < top_k) {
        out_w[lane] = s_top_exp[warp_in_block][lane] * inv_denom;
        out_id[lane] = s_top_idx[warp_in_block][lane];
    }
}

// =========================================================================
// 2. Scalar-Gated SiLU and Mul FP16: fp16(sigmoid(s_t) * silu(g) * u)
// =========================================================================
__global__ __launch_bounds__(kElemThreads)
void silu_and_mul_gated_fp16_vec8_kernel(
    const uint4* __restrict__ gate_up,
    const __half* __restrict__ scalar_gate,
    int32_t gate_row_stride,
    uint4* __restrict__ out,
    int32_t num_tokens,
    int32_t inter_vec8) {
    const int64_t t = static_cast<int64_t>(blockIdx.x);
    if (t >= num_tokens) {
        return;
    }

    const float s_t = sigmoid_f32(__half2float(scalar_gate[t * static_cast<int64_t>(gate_row_stride)]));
    const int64_t row_base = t * 2 * inter_vec8;
    const int64_t out_base = t * inter_vec8;
    const int32_t v_step = static_cast<int32_t>(gridDim.y) * kElemThreads;

    for (int32_t v = static_cast<int32_t>(blockIdx.y) * kElemThreads + threadIdx.x;
         v < inter_vec8;
         v += v_step) {
        const uint4 graw = gate_up[row_base + v];
        const uint4 uraw = gate_up[row_base + inter_vec8 + v];

        const float2 g0 = __half22float2(u32_to_half2(graw.x));
        const float2 g1 = __half22float2(u32_to_half2(graw.y));
        const float2 g2 = __half22float2(u32_to_half2(graw.z));
        const float2 g3 = __half22float2(u32_to_half2(graw.w));

        const float2 u0 = __half22float2(u32_to_half2(uraw.x));
        const float2 u1 = __half22float2(u32_to_half2(uraw.y));
        const float2 u2 = __half22float2(u32_to_half2(uraw.z));
        const float2 u3 = __half22float2(u32_to_half2(uraw.w));

        uint4 res;
        res.x = half2_to_u32(__float22half2_rn(make_float2(
            s_t * silu_f32(g0.x) * u0.x, s_t * silu_f32(g0.y) * u0.y)));
        res.y = half2_to_u32(__float22half2_rn(make_float2(
            s_t * silu_f32(g1.x) * u1.x, s_t * silu_f32(g1.y) * u1.y)));
        res.z = half2_to_u32(__float22half2_rn(make_float2(
            s_t * silu_f32(g2.x) * u2.x, s_t * silu_f32(g2.y) * u2.y)));
        res.w = half2_to_u32(__float22half2_rn(make_float2(
            s_t * silu_f32(g3.x) * u3.x, s_t * silu_f32(g3.y) * u3.y)));
        out[out_base + v] = res;
    }
}

__global__ __launch_bounds__(kElemThreads)
void silu_and_mul_gated_fp16_scalar_kernel(
    const __half* __restrict__ gate_up,
    const __half* __restrict__ scalar_gate,
    int32_t gate_row_stride,
    __half* __restrict__ out,
    int32_t num_tokens,
    int32_t inter_dim) {
    const int64_t t = static_cast<int64_t>(blockIdx.x);
    if (t >= num_tokens) {
        return;
    }

    const float s_t = sigmoid_f32(__half2float(scalar_gate[t * static_cast<int64_t>(gate_row_stride)]));
    const int64_t row_base = t * 2 * inter_dim;
    const int64_t out_base = t * inter_dim;
    const int32_t i_step = static_cast<int32_t>(gridDim.y) * kElemThreads;

    for (int32_t i = static_cast<int32_t>(blockIdx.y) * kElemThreads + threadIdx.x;
         i < inter_dim;
         i += i_step) {
        const float g = __half2float(gate_up[row_base + i]);
        const float u = __half2float(gate_up[row_base + inter_dim + i]);
        out[out_base + i] = __float2half_rn(s_t * silu_f32(g) * u);
    }
}

// =========================================================================
// 3. Fused Scalar-Gated SiLU*Mul -> DynamicGroup128 INT8 (0 B LMEM)
// =========================================================================
template <bool ALIGNED>
__global__ __launch_bounds__(kQuantThreads, 4)
void silu_mul_gated_to_int8_g128_kernel(
    const __half* __restrict__ gate_up_fp16,
    const __half* __restrict__ scalar_gate_fp16,
    int32_t gate_row_stride,
    int8_t* __restrict__ q_out,
    float* __restrict__ s_out,
    int32_t M,
    int32_t inter_dim) {
    const int32_t m = static_cast<int32_t>(blockIdx.x);
    if (m >= M) {
        return;
    }

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const float s_t = sigmoid_f32(
        __half2float(scalar_gate_fp16[static_cast<int64_t>(m) * gate_row_stride]));
    const int32_t num_groups = inter_dim >> 7;
    const int32_t g_start = static_cast<int32_t>(blockIdx.y) * kQuantWarps + warp;
    const int32_t g_step = static_cast<int32_t>(gridDim.y) * kQuantWarps;
    const int64_t inter_v4 = static_cast<int64_t>(inter_dim) >> 2;
    const int64_t row_base_v4 = static_cast<int64_t>(m) * 2 * inter_v4;
    const int64_t row_g_base = static_cast<int64_t>(m) * num_groups;

    for (int32_t g = g_start; g < num_groups; g += g_step) {
        const int64_t col_v4 = static_cast<int64_t>(g) * 32 + lane;
        float g0, g1, g2, g3;
        float u0, u1, u2, u3;
        load_f16x4<ALIGNED>(gate_up_fp16, row_base_v4 + col_v4, g0, g1, g2, g3);
        load_f16x4<ALIGNED>(gate_up_fp16, row_base_v4 + inter_v4 + col_v4, u0, u1, u2, u3);

        warp_quantize_group128_store<ALIGNED>(
            s_t * silu_f32(g0) * u0,
            s_t * silu_f32(g1) * u1,
            s_t * silu_f32(g2) * u2,
            s_t * silu_f32(g3) * u3,
            q_out,
            s_out,
            row_g_base + g,
            lane);
    }
}

// =========================================================================
// 4. Strided GDN Fused Causal Conv1D + SiLU + Split Q/K/V + Q/K L2Norm
// =========================================================================
__global__ void __launch_bounds__(128, 4)
gdn_conv1d_split_l2norm_d128_k4_strided_kernel(
    const __half* __restrict__ x_qkv, int32_t x_row_stride,
    const __half* __restrict__ conv_w, const __half* __restrict__ conv_b,
    const __half* __restrict__ conv_state,
    const int32_t* __restrict__ cu_seqlens, const int32_t* __restrict__ state_indices,
    __half* __restrict__ out_q, __half* __restrict__ out_k, __half* __restrict__ out_v,
    int32_t num_seqs, int32_t total_tokens, int32_t t_fixed,
    int32_t q_heads, int32_t v_heads, float l2_eps) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int32_t t = static_cast<int32_t>(blockIdx.x);
    const int32_t total_heads = 2 * q_heads + v_heads;
    const int32_t h_slot = static_cast<int32_t>(blockIdx.y) * 4 + warp;
    if (t >= total_tokens || h_slot >= total_heads) return;

    int32_t seq = 0, seq_start = 0;
    gdn_find_seq_bounds(cu_seqlens, num_seqs, t_fixed, t, seq, seq_start);
    const int32_t j = t - seq_start;
    const int32_t slot = (state_indices != nullptr) ? state_indices[seq] : seq;
    const bool has_state = (conv_state != nullptr) && (slot >= 0);
    const int32_t channels = total_heads * 128;
    const int32_t c0 = h_slot * 128 + lane * 4;
    const __half* st_base = has_state
        ? (conv_state + static_cast<int64_t>(slot) * 3 * channels + c0)
        : nullptr;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    if (conv_b != nullptr) {
        const uint2 b_raw = *reinterpret_cast<const uint2*>(conv_b + c0);
        const float2 b01 = __half22float2(u32_to_half2(b_raw.x));
        const float2 b23 = __half22float2(u32_to_half2(b_raw.y));
        a0 = b01.x; a1 = b01.y; a2 = b23.x; a3 = b23.y;
    }

    const uint4 w01_u = *reinterpret_cast<const uint4*>(conv_w + static_cast<int64_t>(c0) * 4);
    const uint4 w23_u = *reinterpret_cast<const uint4*>(conv_w + static_cast<int64_t>(c0 + 2) * 4);
    const float2 w0_01 = __half22float2(u32_to_half2(w01_u.x));
    const float2 w0_23 = __half22float2(u32_to_half2(w01_u.y));
    const float2 w1_01 = __half22float2(u32_to_half2(w01_u.z));
    const float2 w1_23 = __half22float2(u32_to_half2(w01_u.w));
    const float2 w2_01 = __half22float2(u32_to_half2(w23_u.x));
    const float2 w2_23 = __half22float2(u32_to_half2(w23_u.y));
    const float2 w3_01 = __half22float2(u32_to_half2(w23_u.z));
    const float2 w3_23 = __half22float2(u32_to_half2(w23_u.w));

    auto load_tap = [&](int32_t k_idx) -> uint2 {
        const int32_t h = j + k_idx;
        if (h < 3) {
            return has_state
                ? *reinterpret_cast<const uint2*>(st_base + static_cast<int64_t>(h) * channels)
                : make_uint2(0u, 0u);
        }
        const int32_t src_t = seq_start + (h - 3);
        return *reinterpret_cast<const uint2*>(x_qkv + static_cast<int64_t>(src_t) * x_row_stride + c0);
    };

    const uint2 t0 = load_tap(0), t1 = load_tap(1), t2 = load_tap(2), t3 = load_tap(3);
    const float2 x0_01 = __half22float2(u32_to_half2(t0.x)), x0_23 = __half22float2(u32_to_half2(t0.y));
    const float2 x1_01 = __half22float2(u32_to_half2(t1.x)), x1_23 = __half22float2(u32_to_half2(t1.y));
    const float2 x2_01 = __half22float2(u32_to_half2(t2.x)), x2_23 = __half22float2(u32_to_half2(t2.y));
    const float2 x3_01 = __half22float2(u32_to_half2(t3.x)), x3_23 = __half22float2(u32_to_half2(t3.y));

    a0 = fmaf(x3_01.x, w0_23.y, fmaf(x2_01.x, w0_23.x, fmaf(x1_01.x, w0_01.y, fmaf(x0_01.x, w0_01.x, a0))));
    a1 = fmaf(x3_01.y, w1_23.y, fmaf(x2_01.y, w1_23.x, fmaf(x1_01.y, w1_01.y, fmaf(x0_01.y, w1_01.x, a1))));
    a2 = fmaf(x3_23.x, w2_23.y, fmaf(x2_23.x, w2_23.x, fmaf(x1_23.x, w2_01.y, fmaf(x0_23.x, w2_01.x, a2))));
    a3 = fmaf(x3_23.y, w3_23.y, fmaf(x2_23.y, w3_23.x, fmaf(x1_23.y, w3_01.y, fmaf(x0_23.y, w3_01.x, a3))));

    const float y0 = gdn_silu_f16_f32(a0), y1 = gdn_silu_f16_f32(a1);
    const float y2 = gdn_silu_f16_f32(a2), y3 = gdn_silu_f16_f32(a3);

    if (h_slot >= 2 * q_heads) {
        const int32_t vh = h_slot - 2 * q_heads;
        uint2* v_dst = reinterpret_cast<uint2*>(out_v) + (static_cast<int64_t>(t) * v_heads + vh) * 32 + lane;
        *v_dst = make_uint2(half2_to_u32(__floats2half2_rn(y0, y1)), half2_to_u32(__floats2half2_rn(y2, y3)));
        return;
    }

    const float sq = y0 * y0 + y1 * y1 + y2 * y2 + y3 * y3;
    const float inv = rsqrtf(warp_reduce_sum(sq) + l2_eps);
    const uint2 res = make_uint2(
        half2_to_u32(__floats2half2_rn(y0 * inv, y1 * inv)),
        half2_to_u32(__floats2half2_rn(y2 * inv, y3 * inv)));
    if (h_slot < q_heads) {
        reinterpret_cast<uint2*>(out_q)[(static_cast<int64_t>(t) * q_heads + h_slot) * 32 + lane] = res;
    } else {
        reinterpret_cast<uint2*>(out_k)[(static_cast<int64_t>(t) * q_heads + (h_slot - q_heads)) * 32 + lane] = res;
    }
}

__global__ void __launch_bounds__(128, 4)
gdn_conv1d_split_l2norm_gen_strided_kernel(
    const __half* __restrict__ x_qkv, int32_t x_row_stride,
    const __half* __restrict__ conv_w, const __half* __restrict__ conv_b,
    const __half* __restrict__ conv_state,
    const int32_t* __restrict__ cu_seqlens, const int32_t* __restrict__ state_indices,
    __half* __restrict__ out_q, __half* __restrict__ out_k, __half* __restrict__ out_v,
    int32_t num_seqs, int32_t total_tokens, int32_t t_fixed,
    int32_t q_heads, int32_t v_heads, int32_t head_dim, int32_t kernel_size, float l2_eps) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int32_t t = static_cast<int32_t>(blockIdx.x);
    const int32_t total_heads = 2 * q_heads + v_heads;
    const int32_t h_slot = static_cast<int32_t>(blockIdx.y) * 4 + warp;
    if (t >= total_tokens || h_slot >= total_heads) return;

    int32_t seq = 0, seq_start = 0;
    gdn_find_seq_bounds(cu_seqlens, num_seqs, t_fixed, t, seq, seq_start);
    const int32_t j = t - seq_start;
    const int32_t state_len = kernel_size - 1;
    const int32_t slot = (state_indices != nullptr) ? state_indices[seq] : seq;
    const bool has_state = (conv_state != nullptr) && (slot >= 0) && (state_len > 0);
    const int32_t channels = total_heads * head_dim;
    const __half* st_base = has_state
        ? (conv_state + static_cast<int64_t>(slot) * state_len * channels)
        : nullptr;
    __half* dst = (h_slot < q_heads)
                      ? (out_q + (static_cast<int64_t>(t) * q_heads + h_slot) * head_dim)
                      : ((h_slot < 2 * q_heads)
                             ? (out_k + (static_cast<int64_t>(t) * q_heads + (h_slot - q_heads)) * head_dim)
                             : (out_v + (static_cast<int64_t>(t) * v_heads + (h_slot - 2 * q_heads)) * head_dim));

    float sq = 0.0f;
    for (int32_t d = lane; d < head_dim; d += 32) {
        const int32_t c = h_slot * head_dim + d;
        const __half* w_row = conv_w + static_cast<int64_t>(c) * kernel_size;
        float acc = (conv_b != nullptr) ? __half2float(conv_b[c]) : 0.0f;
        for (int32_t k = 0; k < kernel_size; ++k) {
            const int32_t h = j + k;
            float tap = 0.0f;
            if (h < state_len) {
                if (has_state) tap = __half2float(st_base[static_cast<int64_t>(h) * channels + c]);
            } else {
                tap = __half2float(x_qkv[static_cast<int64_t>(seq_start + h - state_len) * x_row_stride + c]);
            }
            acc = fmaf(tap, __half2float(w_row[k]), acc);
        }
        const float y = gdn_silu_f16_f32(acc);
        dst[d] = __float2half_rn(y);
        sq += y * y;
    }
    if (h_slot < 2 * q_heads) {
        const float inv = rsqrtf(warp_reduce_sum(sq) + l2_eps);
        for (int32_t d = lane; d < head_dim; d += 32) {
            dst[d] = __float2half_rn(__half2float(dst[d]) * inv);
        }
    }
}

__global__ void __launch_bounds__(256)
gdn_conv1d_state_update_seqs_strided_kernel(
    const __half* __restrict__ x_qkv, int32_t x_row_stride,
    __half* __restrict__ conv_state,
    const int32_t* __restrict__ cu_seqlens, const int32_t* __restrict__ state_indices,
    int32_t num_seqs, int32_t t_fixed, int32_t channels, int32_t state_len) {
    const int32_t seq = static_cast<int32_t>(blockIdx.x);
    const int32_t c = static_cast<int32_t>(blockIdx.y) * 256 + static_cast<int32_t>(threadIdx.x);
    if (seq >= num_seqs || c >= channels) return;
    const int32_t slot = (state_indices != nullptr) ? state_indices[seq] : seq;
    if (slot < 0) return;
    const int32_t seq_start = (cu_seqlens != nullptr) ? cu_seqlens[seq] : (seq * t_fixed);
    const int32_t seq_end = (cu_seqlens != nullptr) ? cu_seqlens[seq + 1] : (seq_start + t_fixed);
    const int32_t seq_len = seq_end - seq_start;
    if (seq_len <= 0) return;
    __half* slot_state = conv_state + static_cast<int64_t>(slot) * state_len * channels;
    for (int32_t i = 0; i < state_len; ++i) {
        const int32_t m = i + seq_len;
        const __half val = (m < state_len)
                               ? slot_state[static_cast<int64_t>(m) * channels + c]
                               : x_qkv[static_cast<int64_t>(seq_start + (m - state_len)) * x_row_stride + c];
        slot_state[static_cast<int64_t>(i) * channels + c] = val;
    }
}

// =========================================================================
// 5. Strided GDN RMSNorm * Sigmoid Gate FP16 (plain RMSNorm * w[d] * sigmoid(z))
// =========================================================================
__global__ __launch_bounds__(kBlock128)
void gdn_rmsnorm_sigmoid_gate_strided_d128_kernel(
    const uint2* o_in,
    const uint2* __restrict__ z_in,
    int32_t z_tok_stride_u2,
    const uint2* __restrict__ norm_w,
    uint2* out,
    int64_t num_tokens,
    int32_t v_heads,
    float eps) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int64_t t = static_cast<int64_t>(blockIdx.x);
    const int32_t h = static_cast<int32_t>(blockIdx.y) * kWarps128 + warp;
    if (t >= num_tokens || h >= v_heads) {
        return;
    }

    const int64_t o_idx = (t * static_cast<int64_t>(v_heads) + h) * 32 + lane;
    const int64_t z_idx = t * static_cast<int64_t>(z_tok_stride_u2) + static_cast<int64_t>(h) * 32 + lane;

    const uint2 oraw = o_in[o_idx];
    const float2 o0 = __half22float2(u32_to_half2(oraw.x));
    const float2 o1 = __half22float2(u32_to_half2(oraw.y));

    const float sq = o0.x * o0.x + o0.y * o0.y + o1.x * o1.x + o1.y * o1.y;
    const float rrms = rsqrtf(warp_reduce_sum(sq) * (1.0f / 128.0f) + eps);

    const uint2 zraw = z_in[z_idx];
    const float2 z0 = __half22float2(u32_to_half2(zraw.x));
    const float2 z1 = __half22float2(u32_to_half2(zraw.y));

    const uint2 wraw = norm_w[lane];
    const float2 w0 = __half22float2(u32_to_half2(wraw.x));
    const float2 w1 = __half22float2(u32_to_half2(wraw.y));

    uint2 res;
    res.x = half2_to_u32(__float22half2_rn(make_float2(
        o0.x * rrms * w0.x * sigmoid_f32(z0.x),
        o0.y * rrms * w0.y * sigmoid_f32(z0.y))));
    res.y = half2_to_u32(__float22half2_rn(make_float2(
        o1.x * rrms * w1.x * sigmoid_f32(z1.x),
        o1.y * rrms * w1.y * sigmoid_f32(z1.y))));
    out[o_idx] = res;
}

__global__ __launch_bounds__(kBlock128)
void gdn_rmsnorm_sigmoid_gate_strided_gen_kernel(
    const __half* o_in,
    const __half* __restrict__ z_in,
    int32_t z_tok_stride,
    const __half* __restrict__ norm_w,
    __half* out,
    int64_t num_tokens,
    int32_t v_heads,
    int32_t head_dim,
    float eps) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int64_t t = static_cast<int64_t>(blockIdx.x);
    const int32_t h = static_cast<int32_t>(blockIdx.y) * kWarps128 + warp;
    if (t >= num_tokens || h >= v_heads) {
        return;
    }

    const int64_t packed_off = (t * static_cast<int64_t>(v_heads) + h) * head_dim;
    const __half* o_row = o_in + packed_off;
    const __half* z_row = z_in + t * static_cast<int64_t>(z_tok_stride) + static_cast<int64_t>(h) * head_dim;
    __half* out_row = out + packed_off;

    float sq = 0.0f;
    for (int32_t d = lane; d < head_dim; d += 32) {
        const float ov = __half2float(o_row[d]);
        sq += ov * ov;
    }
    const float rrms = rsqrtf(warp_reduce_sum(sq) / static_cast<float>(head_dim) + eps);

    for (int32_t d = lane; d < head_dim; d += 32) {
        const float ov = __half2float(o_row[d]);
        const float wv = __half2float(norm_w[d]);
        const float zv = __half2float(z_row[d]);
        out_row[d] = __float2half_rn(ov * rrms * wv * sigmoid_f32(zv));
    }
}

// =========================================================================
// 6. Strided GDN Fused Sigmoid Gating (ab_in[t * ab_tok_stride + {0, v_heads} + h])
// =========================================================================
template <typename IdxT>
__global__ __launch_bounds__(kElemThreads)
void gdn_fused_sigmoid_gating_strided_fp16_kernel(
    const __half* __restrict__ ab_in,
    int32_t ab_tok_stride,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ g_out,
    float* __restrict__ beta_out,
    IdxT total_elems,
    int32_t v_heads) {
    const IdxT stride = static_cast<IdxT>(gridDim.x) * kElemThreads;
    for (IdxT idx = static_cast<IdxT>(blockIdx.x) * kElemThreads + threadIdx.x;
         idx < total_elems;
         idx += stride) {
        const IdxT t = idx / v_heads;
        const int32_t h = static_cast<int32_t>(idx - t * v_heads);
        const int64_t ab_base = static_cast<int64_t>(t) * ab_tok_stride + h;
        const float a = __half2float(ab_in[ab_base]);
        const float b = __half2float(ab_in[ab_base + v_heads]);
        const float x = a + ((dt_bias != nullptr) ? dt_bias[h] : 0.0f);
        const float sp = (x > 20.0f) ? x : log1pf(expf(x));
        g_out[idx] = -expf(a_log[h]) * sp;
        beta_out[idx] = 1.0f / (1.0f + expf(-b));
    }
}

}  // namespace

// =========================================================================
// Exported C-ABI v1 Entry Points (Section 16 v0.2.2-beta9)
// =========================================================================

extern "C" Sm75Status sm75_topk_softmax_strided_fp16(
    const void* gating_fp16,
    int32_t     gate_row_stride,
    void*       out_weights_fp32,
    int32_t*    out_ids_i32,
    int32_t     num_tokens,
    int32_t     num_experts,
    int32_t     top_k,
    int32_t     renormalize,
    Sm75Stream  stream) {
    if (!gating_fp16 || !out_weights_fp32 || !out_ids_i32) {
        return SM75_ERR_INVALID_ARG;
    }
    if (num_tokens < 0 || num_experts <= 0 || num_experts > 512 ||
        top_k <= 0 || top_k > kMaxTopK || top_k > num_experts ||
        gate_row_stride < num_experts) {
        return SM75_ERR_INVALID_ARG;
    }
    if (num_tokens == 0) {
        return SM75_OK;
    }

    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    const dim3 block(kWarpSize * kTopkWarpsPerBlock);
    const dim3 grid(static_cast<unsigned int>(
        (static_cast<int64_t>(num_tokens) + kTopkWarpsPerBlock - 1) / kTopkWarpsPerBlock));
    const __half* gate_ptr = static_cast<const __half*>(gating_fp16);
    float* w_ptr = static_cast<float*>(out_weights_fp32);

    if (num_experts <= 256) {
        if (renormalize != 0) {
            topk_softmax_strided_fp16_kernel<8, true><<<grid, block, 0, cu_stream>>>(
                gate_ptr, gate_row_stride, w_ptr, out_ids_i32, num_tokens, num_experts, top_k);
        } else {
            topk_softmax_strided_fp16_kernel<8, false><<<grid, block, 0, cu_stream>>>(
                gate_ptr, gate_row_stride, w_ptr, out_ids_i32, num_tokens, num_experts, top_k);
        }
    } else {
        if (renormalize != 0) {
            topk_softmax_strided_fp16_kernel<16, true><<<grid, block, 0, cu_stream>>>(
                gate_ptr, gate_row_stride, w_ptr, out_ids_i32, num_tokens, num_experts, top_k);
        } else {
            topk_softmax_strided_fp16_kernel<16, false><<<grid, block, 0, cu_stream>>>(
                gate_ptr, gate_row_stride, w_ptr, out_ids_i32, num_tokens, num_experts, top_k);
        }
    }
    return (cudaGetLastError() == cudaSuccess) ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_silu_and_mul_gated_fp16(
    const void* gate_up_fp16,
    const void* scalar_gate_fp16,
    int32_t     gate_row_stride,
    void*       out_fp16,
    int32_t     num_tokens,
    int32_t     inter_dim,
    Sm75Stream  stream) {
    if (!gate_up_fp16 || !scalar_gate_fp16 || !out_fp16 ||
        num_tokens < 0 || inter_dim <= 0 || gate_row_stride < 1) {
        return SM75_ERR_INVALID_ARG;
    }
    if (num_tokens == 0) {
        return SM75_OK;
    }

    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    if ((inter_dim % 8) == 0 && is_aligned_16(gate_up_fp16) && is_aligned_16(out_fp16)) {
        const int32_t inter_vec8 = inter_dim >> 3;
        const int32_t tiles_y = (inter_vec8 + kElemThreads - 1) / kElemThreads;
        const dim3 grid(static_cast<unsigned int>(num_tokens),
                        static_cast<unsigned int>(tiles_y > 65535 ? 65535 : tiles_y));
        silu_and_mul_gated_fp16_vec8_kernel<<<grid, kElemThreads, 0, cu_stream>>>(
            static_cast<const uint4*>(gate_up_fp16),
            static_cast<const __half*>(scalar_gate_fp16),
            gate_row_stride,
            static_cast<uint4*>(out_fp16),
            num_tokens,
            inter_vec8);
    } else {
        const int32_t tiles_y = (inter_dim + kElemThreads - 1) / kElemThreads;
        const dim3 grid(static_cast<unsigned int>(num_tokens),
                        static_cast<unsigned int>(tiles_y > 65535 ? 65535 : tiles_y));
        silu_and_mul_gated_fp16_scalar_kernel<<<grid, kElemThreads, 0, cu_stream>>>(
            static_cast<const __half*>(gate_up_fp16),
            static_cast<const __half*>(scalar_gate_fp16),
            gate_row_stride,
            static_cast<__half*>(out_fp16),
            num_tokens,
            inter_dim);
    }
    return (cudaGetLastError() == cudaSuccess) ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_silu_mul_gated_to_int8_g128(
    const void* gate_up_fp16,
    const void* scalar_gate_fp16,
    int32_t     gate_row_stride,
    int8_t*     out_q_i8,
    void*       out_scale_fp32,
    int32_t     num_tokens,
    int32_t     inter_dim,
    Sm75Stream  stream) {
    if (num_tokens < 0 || inter_dim <= 0 || (inter_dim & 127) != 0 || gate_row_stride < 1) {
        return SM75_ERR_INVALID_ARG;
    }
    if (!gate_up_fp16 || !scalar_gate_fp16 || !out_q_i8 || !out_scale_fp32) {
        return SM75_ERR_INVALID_ARG;
    }
    if (num_tokens == 0) {
        return SM75_OK;
    }

    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    const __half* gu_ptr = static_cast<const __half*>(gate_up_fp16);
    const __half* sg_ptr = static_cast<const __half*>(scalar_gate_fp16);
    float* s_ptr = static_cast<float*>(out_scale_fp32);
    const int32_t g_blocks = ((inter_dim >> 7) + kQuantWarps - 1) / kQuantWarps;
    const unsigned int gx = static_cast<unsigned int>(num_tokens);
    const unsigned int gy = static_cast<unsigned int>(g_blocks <= 65535 ? g_blocks : 65535);

    if (is_aligned_8(gate_up_fp16) && is_aligned_4(out_q_i8)) {
        silu_mul_gated_to_int8_g128_kernel<true><<<dim3(gx, gy), kQuantThreads, 0, cu_stream>>>(
            gu_ptr, sg_ptr, gate_row_stride, out_q_i8, s_ptr, num_tokens, inter_dim);
    } else {
        silu_mul_gated_to_int8_g128_kernel<false><<<dim3(gx, gy), kQuantThreads, 0, cu_stream>>>(
            gu_ptr, sg_ptr, gate_row_stride, out_q_i8, s_ptr, num_tokens, inter_dim);
    }
    return (cudaGetLastError() == cudaSuccess) ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_gdn_conv1d_split_l2norm_strided_fp16(
    const void*    x_qkv_fp16,
    int32_t        x_row_stride,
    const void*    conv_w_fp16,
    const void*    conv_b_fp16,
    void*          conv_state_fp16,
    const int32_t* cu_seqlens,
    const int32_t* state_indices,
    void*          out_q_fp16,
    void*          out_k_fp16,
    void*          out_v_fp16,
    int32_t        num_seqs,
    int32_t        total_tokens,
    int32_t        q_heads,
    int32_t        v_heads,
    int32_t        head_dim,
    int32_t        kernel_size,
    float          l2_eps,
    Sm75Stream     stream) {
    if (num_seqs <= 0 || total_tokens < 0 || q_heads <= 0 || v_heads <= 0 ||
        head_dim <= 0 || kernel_size <= 0 || kernel_size > 8) {
        return SM75_ERR_INVALID_ARG;
    }
    const int32_t total_heads = 2 * q_heads + v_heads;
    const int32_t channels = total_heads * head_dim;
    if (x_row_stride < channels) {
        return SM75_ERR_INVALID_ARG;
    }
    if (total_tokens == 0) {
        return SM75_OK;
    }
    if (!x_qkv_fp16 || !conv_w_fp16 || !out_q_fp16 || !out_k_fp16 || !out_v_fp16) {
        return SM75_ERR_INVALID_ARG;
    }
    int32_t t_fixed = 0;
    if (cu_seqlens == nullptr) {
        if ((total_tokens % num_seqs) != 0) {
            return SM75_ERR_INVALID_ARG;
        }
        t_fixed = total_tokens / num_seqs;
    }

    const float eps = (l2_eps > 0.0f) ? l2_eps : 1.0e-6f;
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    const dim3 fwd_grid(static_cast<unsigned int>(total_tokens),
                        static_cast<unsigned int>((total_heads + 3) / 4));
    const bool fast_d128_k4 = (head_dim == 128) && (kernel_size == 4) &&
        ((x_row_stride & 3) == 0) &&
        is_aligned_8(x_qkv_fp16) && is_aligned_16(conv_w_fp16) &&
        is_aligned_8(out_q_fp16) && is_aligned_8(out_k_fp16) && is_aligned_8(out_v_fp16) &&
        (conv_b_fp16 == nullptr || is_aligned_8(conv_b_fp16)) &&
        (conv_state_fp16 == nullptr || is_aligned_8(conv_state_fp16));

    if (fast_d128_k4) {
        gdn_conv1d_split_l2norm_d128_k4_strided_kernel<<<fwd_grid, 128, 0, cu_stream>>>(
            static_cast<const __half*>(x_qkv_fp16), x_row_stride,
            static_cast<const __half*>(conv_w_fp16), static_cast<const __half*>(conv_b_fp16),
            static_cast<const __half*>(conv_state_fp16), cu_seqlens, state_indices,
            static_cast<__half*>(out_q_fp16), static_cast<__half*>(out_k_fp16),
            static_cast<__half*>(out_v_fp16),
            num_seqs, total_tokens, t_fixed, q_heads, v_heads, eps);
    } else {
        gdn_conv1d_split_l2norm_gen_strided_kernel<<<fwd_grid, 128, 0, cu_stream>>>(
            static_cast<const __half*>(x_qkv_fp16), x_row_stride,
            static_cast<const __half*>(conv_w_fp16), static_cast<const __half*>(conv_b_fp16),
            static_cast<const __half*>(conv_state_fp16), cu_seqlens, state_indices,
            static_cast<__half*>(out_q_fp16), static_cast<__half*>(out_k_fp16),
            static_cast<__half*>(out_v_fp16),
            num_seqs, total_tokens, t_fixed, q_heads, v_heads, head_dim, kernel_size, eps);
    }
    if (cudaGetLastError() != cudaSuccess) {
        return SM75_ERR_CUDA;
    }
    if (conv_state_fp16 != nullptr && kernel_size > 1) {
        const dim3 st_grid(static_cast<unsigned int>(num_seqs),
                           static_cast<unsigned int>((channels + 255) / 256));
        gdn_conv1d_state_update_seqs_strided_kernel<<<st_grid, 256, 0, cu_stream>>>(
            static_cast<const __half*>(x_qkv_fp16), x_row_stride,
            static_cast<__half*>(conv_state_fp16),
            cu_seqlens, state_indices, num_seqs, t_fixed, channels, kernel_size - 1);
    }
    return (cudaGetLastError() == cudaSuccess) ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_gdn_rmsnorm_sigmoid_gate_strided_fp16(
    const void* o_in,
    const void* z_in,
    int32_t     z_tok_stride,
    const void* norm_w,
    void*       out,
    int64_t     num_tokens,
    int32_t     v_heads,
    int32_t     head_dim,
    float       eps,
    Sm75Stream  stream) {
    if (!o_in || !z_in || !norm_w || !out ||
        num_tokens < 0 || v_heads <= 0 || head_dim <= 0 ||
        static_cast<int64_t>(z_tok_stride) < static_cast<int64_t>(v_heads) * head_dim) {
        return SM75_ERR_INVALID_ARG;
    }
    if (num_tokens == 0) {
        return SM75_OK;
    }

    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    const dim3 grid(static_cast<unsigned int>(num_tokens),
                    static_cast<unsigned int>((v_heads + kWarps128 - 1) / kWarps128));
    if (head_dim == 128 && (z_tok_stride & 3) == 0 &&
        is_aligned_8(o_in) && is_aligned_8(z_in) && is_aligned_8(norm_w) && is_aligned_8(out)) {
        gdn_rmsnorm_sigmoid_gate_strided_d128_kernel<<<grid, kBlock128, 0, cu_stream>>>(
            static_cast<const uint2*>(o_in),
            static_cast<const uint2*>(z_in),
            z_tok_stride >> 2,
            static_cast<const uint2*>(norm_w),
            static_cast<uint2*>(out),
            num_tokens,
            v_heads,
            eps);
    } else {
        gdn_rmsnorm_sigmoid_gate_strided_gen_kernel<<<grid, kBlock128, 0, cu_stream>>>(
            static_cast<const __half*>(o_in),
            static_cast<const __half*>(z_in),
            z_tok_stride,
            static_cast<const __half*>(norm_w),
            static_cast<__half*>(out),
            num_tokens,
            v_heads,
            head_dim,
            eps);
    }
    return (cudaGetLastError() == cudaSuccess) ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_gdn_fused_sigmoid_gating_strided_fp16(
    const void*  ab_in,
    int32_t      ab_tok_stride,
    const float* a_log,
    const float* dt_bias,
    float*       g_out,
    float*       beta_out,
    int64_t      num_tokens,
    int32_t      v_heads,
    Sm75Stream   stream) {
    if (!ab_in || !a_log || !g_out || !beta_out ||
        num_tokens < 0 || v_heads <= 0 || ab_tok_stride < 2 * v_heads) {
        return SM75_ERR_INVALID_ARG;
    }
    if (num_tokens == 0) {
        return SM75_OK;
    }

    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    const int64_t total_elems = num_tokens * static_cast<int64_t>(v_heads);
    const int64_t raw_blocks = (total_elems + kElemThreads - 1) / kElemThreads;
    const unsigned int grid_x = static_cast<unsigned int>(raw_blocks < 65535 ? raw_blocks : 65535);
    const __half* ab_ptr = static_cast<const __half*>(ab_in);

    if (total_elems <= 2147483647LL) {
        gdn_fused_sigmoid_gating_strided_fp16_kernel<int32_t><<<grid_x, kElemThreads, 0, cu_stream>>>(
            ab_ptr, ab_tok_stride, a_log, dt_bias, g_out, beta_out,
            static_cast<int32_t>(total_elems), v_heads);
    } else {
        gdn_fused_sigmoid_gating_strided_fp16_kernel<int64_t><<<grid_x, kElemThreads, 0, cu_stream>>>(
            ab_ptr, ab_tok_stride, a_log, dt_bias, g_out, beta_out,
            total_elems, v_heads);
    }
    return (cudaGetLastError() == cudaSuccess) ? SM75_OK : SM75_ERR_CUDA;
}
