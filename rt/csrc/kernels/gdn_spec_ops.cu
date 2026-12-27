// SPDX-License-Identifier: Apache-2.0
// Pure C-ABI SM75 GDN Speculative Ops & DFlash2 Grouped Conv (ZERO PyTorch / Python deps).
// Guaranteed LOCAL == 0 B and 100% CUDA Graph capture safe.
//
// Tensor layouts:
//   sm75_gdn_causal_conv1d_fp16:
//     x_in, y_out:   FP16 [num_tokens, channels]
//     weight:        FP16 [channels, kernel_size] (k=0 oldest, k=K-1 newest)
//     bias:          optional FP16 [channels] (nullptr -> 0)
//     conv_state:    optional FP16 [num_slots, kernel_size - 1, channels]
//     state_indices: optional I32 [num_seqs] (defaults to seq index; <0 skips state)
//     cu_seqlens:    optional I32 [num_seqs + 1] (single seq when nullptr)
//
//   sm75_gdn_fused_sigmoid_gating:
//     a_in, b_in: FP16 [num_tokens, v_heads]
//     a_log:      FP32 [v_heads]
//     dt_bias:    optional FP32 [v_heads]
//     g_out:      FP32 [num_tokens, v_heads] = -exp(a_log[h]) * softplus(a + dt_bias[h])
//     beta_out:   FP32 [num_tokens, v_heads] = sigmoid(b)
//
//   sm75_gdn_state_rollback:
//     src_conv_state, dst_conv_state: optional FP16 [num_slots, conv_elems_per_slot]
//     src_ssm_state,  dst_ssm_state:  optional FP32 [num_slots, ssm_elems_per_slot]
//     src_slots, dst_slots:           I32 [num_seqs]
//
//   sm75_dflash2_grouped_conv_fp16:
//     x_in, y_out: FP16 [batch_size, block_size, hidden_size]
//     weight:      FP16 [hidden_size / group_size, kernel_size]
//                  (tap 0 = current pos, tap k = pos - k for pos >= k)

#include "sm75_aot.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int kBlockThreads = 256;
constexpr int kMaxConvKernel = 8;

int32_t g_cached_sm_count[64] = {};

inline int32_t resolve_sm_count_cached(cudaStream_t cu_stream) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) {
        return (g_cached_sm_count[0] > 0) ? g_cached_sm_count[0] : 56;
    }
    const int slot = dev & 63;
    if (g_cached_sm_count[slot] > 0) {
        return g_cached_sm_count[slot];
    }
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(cu_stream, &cap_status) == cudaSuccess &&
        cap_status != cudaStreamCaptureStatusNone) {
        return (g_cached_sm_count[0] > 0) ? g_cached_sm_count[0] : 56;
    }
    int sm_count = 0;
    if (cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess &&
        sm_count > 0) {
        g_cached_sm_count[slot] = sm_count;
        return sm_count;
    }
    return (g_cached_sm_count[0] > 0) ? g_cached_sm_count[0] : 56;
}

__host__ __forceinline__ bool is_aligned_16(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u;
}

__host__ __forceinline__ bool is_aligned_4(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 3u) == 0u;
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

struct SeqRange {
    int32_t seq;
    int32_t start;
    int32_t end;
};

// Find sequence index s such that cu_seqlens[s] <= token < cu_seqlens[s + 1].
// Guaranteed never to read past cu_seqlens[num_seqs] when token < num_tokens.
__device__ __forceinline__ SeqRange find_varlen_seq(
    const int32_t* __restrict__ cu_seqlens,
    int32_t token) {
    int32_t s = 0;
    while (true) {
        const int32_t end_pos = cu_seqlens[s + 1];
        if (token < end_pos) {
            return SeqRange{s, cu_seqlens[s], end_pos};
        }
        ++s;
    }
}

// =========================================================================
// 1. GDN Causal Depthwise Conv1d (K=4 fast path + general K <= 8)
// =========================================================================
template <bool SILU>
__global__ __launch_bounds__(kBlockThreads)
void gdn_causal_conv1d_decode_k4_kernel(
    const __half* __restrict__ x_in,
    const __half* __restrict__ weight,
    const __half* __restrict__ bias,
    __half* __restrict__ conv_state,
    const int32_t* __restrict__ state_indices,
    __half* __restrict__ y_out,
    int32_t num_tokens,
    int32_t channels) {
    const int32_t t = static_cast<int32_t>(blockIdx.x);
    const int32_t c = static_cast<int32_t>(blockIdx.y) * kBlockThreads + threadIdx.x;
    if (t >= num_tokens || c >= channels) {
        return;
    }

    const int32_t slot = (state_indices != nullptr) ? state_indices[t] : t;
    const bool has_state = (conv_state != nullptr) && (slot >= 0);
    __half* slot_state = has_state
                             ? (conv_state + static_cast<int64_t>(slot) * 3 * channels)
                             : nullptr;
    const __half* w_row = weight + static_cast<int64_t>(c) * 4;

    const __half s0_h = has_state ? slot_state[static_cast<int64_t>(0) * channels + c] : __float2half(0.0f);
    const __half s1_h = has_state ? slot_state[static_cast<int64_t>(1) * channels + c] : __float2half(0.0f);
    const __half s2_h = has_state ? slot_state[static_cast<int64_t>(2) * channels + c] : __float2half(0.0f);
    const __half x_h = x_in[static_cast<int64_t>(t) * channels + c];

    float acc = (bias != nullptr) ? __half2float(bias[c]) : 0.0f;
    acc += __half2float(s0_h) * __half2float(w_row[0]);
    acc += __half2float(s1_h) * __half2float(w_row[1]);
    acc += __half2float(s2_h) * __half2float(w_row[2]);
    acc += __half2float(x_h) * __half2float(w_row[3]);

    if constexpr (SILU) {
        acc = silu_f32(acc);
    }
    y_out[static_cast<int64_t>(t) * channels + c] = __float2half_rn(acc);

    if (has_state) {
        slot_state[static_cast<int64_t>(0) * channels + c] = s1_h;
        slot_state[static_cast<int64_t>(1) * channels + c] = s2_h;
        slot_state[static_cast<int64_t>(2) * channels + c] = x_h;
    }
}

template <bool SILU>
__global__ __launch_bounds__(kBlockThreads)
void gdn_causal_conv1d_decode_gen_kernel(
    const __half* __restrict__ x_in,
    const __half* __restrict__ weight,
    const __half* __restrict__ bias,
    __half* __restrict__ conv_state,
    const int32_t* __restrict__ state_indices,
    __half* __restrict__ y_out,
    int32_t num_tokens,
    int32_t channels,
    int32_t kernel_size) {
    const int32_t t = static_cast<int32_t>(blockIdx.x);
    const int32_t c = static_cast<int32_t>(blockIdx.y) * kBlockThreads + threadIdx.x;
    if (t >= num_tokens || c >= channels) {
        return;
    }

    const int32_t state_len = kernel_size - 1;
    const int32_t slot = (state_indices != nullptr) ? state_indices[t] : t;
    const bool has_state = (conv_state != nullptr) && (slot >= 0) && (state_len > 0);
    __half* slot_state = has_state
                             ? (conv_state + static_cast<int64_t>(slot) * state_len * channels)
                             : nullptr;
    const __half* w_row = weight + static_cast<int64_t>(c) * kernel_size;
    const __half x_h = x_in[static_cast<int64_t>(t) * channels + c];

    float acc = (bias != nullptr) ? __half2float(bias[c]) : 0.0f;
    for (int32_t k = 0; k < state_len; ++k) {
        const float tap = has_state
                              ? __half2float(slot_state[static_cast<int64_t>(k) * channels + c])
                              : 0.0f;
        acc += tap * __half2float(w_row[k]);
    }
    acc += __half2float(x_h) * __half2float(w_row[state_len]);

    if constexpr (SILU) {
        acc = silu_f32(acc);
    }
    y_out[static_cast<int64_t>(t) * channels + c] = __float2half_rn(acc);

    if (has_state) {
        for (int32_t s = 0; s < state_len - 1; ++s) {
            slot_state[static_cast<int64_t>(s) * channels + c] =
                slot_state[static_cast<int64_t>(s + 1) * channels + c];
        }
        slot_state[static_cast<int64_t>(state_len - 1) * channels + c] = x_h;
    }
}

template <bool SILU, int FIXED_K>
__global__ __launch_bounds__(kBlockThreads)
void gdn_causal_conv1d_prefill_fwd_kernel(
    const __half* __restrict__ x_in,
    const __half* __restrict__ weight,
    const __half* __restrict__ bias,
    const __half* __restrict__ conv_state,
    const int32_t* __restrict__ state_indices,
    const int32_t* __restrict__ cu_seqlens,
    __half* __restrict__ y_out,
    int32_t num_tokens,
    int32_t channels,
    int32_t kernel_size) {
    __shared__ int32_t s_seq;
    __shared__ int32_t s_seq_start;

    const int32_t t = static_cast<int32_t>(blockIdx.x);
    if (t >= num_tokens) {
        return;
    }

    if (threadIdx.x == 0) {
        if (cu_seqlens != nullptr) {
            const SeqRange r = find_varlen_seq(cu_seqlens, t);
            s_seq = r.seq;
            s_seq_start = r.start;
        } else {
            s_seq = 0;
            s_seq_start = 0;
        }
    }
    __syncthreads();

    const int32_t c = static_cast<int32_t>(blockIdx.y) * kBlockThreads + threadIdx.x;
    if (c >= channels) {
        return;
    }

    const int32_t K = (FIXED_K > 0) ? FIXED_K : kernel_size;
    const int32_t state_len = K - 1;
    const int32_t seq = s_seq;
    const int32_t j = t - s_seq_start;
    const int32_t slot = (state_indices != nullptr) ? state_indices[seq] : seq;
    const bool has_state = (conv_state != nullptr) && (slot >= 0) && (state_len > 0);
    const __half* slot_state = has_state
                                   ? (conv_state + static_cast<int64_t>(slot) * state_len * channels)
                                   : nullptr;
    const __half* w_row = weight + static_cast<int64_t>(c) * K;

    float acc = (bias != nullptr) ? __half2float(bias[c]) : 0.0f;
    if constexpr (FIXED_K > 0) {
#pragma unroll
        for (int32_t k = 0; k < FIXED_K; ++k) {
            const int32_t h = j + k;
            float tap = 0.0f;
            if (h < state_len) {
                if (has_state) {
                    tap = __half2float(slot_state[static_cast<int64_t>(h) * channels + c]);
                }
            } else {
                const int32_t src_t = s_seq_start + (h - state_len);
                tap = __half2float(x_in[static_cast<int64_t>(src_t) * channels + c]);
            }
            acc += tap * __half2float(w_row[k]);
        }
    } else {
        for (int32_t k = 0; k < K; ++k) {
            const int32_t h = j + k;
            float tap = 0.0f;
            if (h < state_len) {
                if (has_state) {
                    tap = __half2float(slot_state[static_cast<int64_t>(h) * channels + c]);
                }
            } else {
                const int32_t src_t = s_seq_start + (h - state_len);
                tap = __half2float(x_in[static_cast<int64_t>(src_t) * channels + c]);
            }
            acc += tap * __half2float(w_row[k]);
        }
    }

    if constexpr (SILU) {
        acc = silu_f32(acc);
    }
    y_out[static_cast<int64_t>(t) * channels + c] = __float2half_rn(acc);
}

__global__ __launch_bounds__(kBlockThreads)
void gdn_causal_conv1d_prefill_state_update_kernel(
    const __half* __restrict__ x_in,
    __half* __restrict__ conv_state,
    const int32_t* __restrict__ state_indices,
    const int32_t* __restrict__ cu_seqlens,
    int32_t num_tokens,
    int32_t channels,
    int32_t state_len) {
    __shared__ int32_t s_seq;
    __shared__ int32_t s_seq_start;
    __shared__ int32_t s_seq_end;

    const int32_t t = static_cast<int32_t>(blockIdx.x);
    if (t >= num_tokens) {
        return;
    }

    if (threadIdx.x == 0) {
        if (cu_seqlens != nullptr) {
            const SeqRange r = find_varlen_seq(cu_seqlens, t);
            s_seq = r.seq;
            s_seq_start = r.start;
            s_seq_end = r.end;
        } else {
            s_seq = 0;
            s_seq_start = 0;
            s_seq_end = num_tokens;
        }
    }
    __syncthreads();

    if (t != s_seq_end - 1) {
        return;
    }

    const int32_t c = static_cast<int32_t>(blockIdx.y) * kBlockThreads + threadIdx.x;
    if (c >= channels) {
        return;
    }

    const int32_t seq = s_seq;
    const int32_t seq_len = s_seq_end - s_seq_start;
    const int32_t slot = (state_indices != nullptr) ? state_indices[seq] : seq;
    if (slot < 0 || seq_len <= 0) {
        return;
    }

    __half* slot_state = conv_state + static_cast<int64_t>(slot) * state_len * channels;
    for (int32_t i = 0; i < state_len; ++i) {
        const int32_t m = i + seq_len;
        __half val;
        if (m < state_len) {
            val = slot_state[static_cast<int64_t>(m) * channels + c];
        } else {
            const int32_t src_t = s_seq_start + (m - state_len);
            val = x_in[static_cast<int64_t>(src_t) * channels + c];
        }
        slot_state[static_cast<int64_t>(i) * channels + c] = val;
    }
}

// =========================================================================
// 2. GDN Fused Sigmoid Gating
//    g = -exp(a_log[h]) * softplus(a + dt_bias[h])
//    beta = 1 / (1 + exp(-b))
// =========================================================================
__global__ __launch_bounds__(kBlockThreads)
void gdn_fused_sigmoid_gating_kernel(
    const __half* __restrict__ a_in,
    const __half* __restrict__ b_in,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ g_out,
    float* __restrict__ beta_out,
    int64_t total_elems,
    int32_t v_heads) {
    const int64_t stride = static_cast<int64_t>(gridDim.x) * kBlockThreads;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * kBlockThreads + threadIdx.x;
         idx < total_elems;
         idx += stride) {
        const int32_t h = static_cast<int32_t>(idx % v_heads);
        const float a = __half2float(a_in[idx]);
        const float b = __half2float(b_in[idx]);
        const float x = a + ((dt_bias != nullptr) ? dt_bias[h] : 0.0f);
        const float sp = (x > 20.0f) ? x : log1pf(expf(x));
        g_out[idx] = -expf(a_log[h]) * sp;
        beta_out[idx] = 1.0f / (1.0f + expf(-b));
    }
}

// =========================================================================
// 3. GDN Speculative State Rollback (Vectorized float4 / uint4)
// =========================================================================
__global__ __launch_bounds__(kBlockThreads)
void gdn_state_rollback_kernel(
    const uint16_t* __restrict__ src_conv,
    uint16_t* __restrict__ dst_conv,
    const float* __restrict__ src_ssm,
    float* __restrict__ dst_ssm,
    const int32_t* __restrict__ src_slots,
    const int32_t* __restrict__ dst_slots,
    int32_t num_seqs,
    int32_t conv_elems_per_slot,
    int32_t ssm_elems_per_slot,
    bool conv_vec8,
    bool ssm_vec4) {
    const int32_t seq = static_cast<int32_t>(blockIdx.y);
    if (seq >= num_seqs) {
        return;
    }

    const int32_t src_slot = src_slots[seq];
    const int32_t dst_slot = dst_slots[seq];
    if (src_slot < 0 || dst_slot < 0) {
        return;
    }

    const int32_t tid_in_seq = static_cast<int32_t>(blockIdx.x) * kBlockThreads + threadIdx.x;
    const int32_t seq_stride = static_cast<int32_t>(gridDim.x) * kBlockThreads;

    if (src_conv != nullptr && dst_conv != nullptr && conv_elems_per_slot > 0 &&
        !(src_conv == dst_conv && src_slot == dst_slot)) {
        if (conv_vec8) {
            const int32_t vec_n = conv_elems_per_slot >> 3;
            const uint4* src_v = reinterpret_cast<const uint4*>(
                src_conv + static_cast<int64_t>(src_slot) * conv_elems_per_slot);
            uint4* dst_v = reinterpret_cast<uint4*>(
                dst_conv + static_cast<int64_t>(dst_slot) * conv_elems_per_slot);
            for (int32_t i = tid_in_seq; i < vec_n; i += seq_stride) {
                dst_v[i] = src_v[i];
            }
        } else {
            const uint16_t* src_s = src_conv + static_cast<int64_t>(src_slot) * conv_elems_per_slot;
            uint16_t* dst_s = dst_conv + static_cast<int64_t>(dst_slot) * conv_elems_per_slot;
            for (int32_t i = tid_in_seq; i < conv_elems_per_slot; i += seq_stride) {
                dst_s[i] = src_s[i];
            }
        }
    }

    if (src_ssm != nullptr && dst_ssm != nullptr && ssm_elems_per_slot > 0 &&
        !(src_ssm == dst_ssm && src_slot == dst_slot)) {
        if (ssm_vec4) {
            const int32_t vec_n = ssm_elems_per_slot >> 2;
            const float4* src_v = reinterpret_cast<const float4*>(
                src_ssm + static_cast<int64_t>(src_slot) * ssm_elems_per_slot);
            float4* dst_v = reinterpret_cast<float4*>(
                dst_ssm + static_cast<int64_t>(dst_slot) * ssm_elems_per_slot);
            for (int32_t i = tid_in_seq; i < vec_n; i += seq_stride) {
                dst_v[i] = src_v[i];
            }
        } else {
            const float* src_s = src_ssm + static_cast<int64_t>(src_slot) * ssm_elems_per_slot;
            float* dst_s = dst_ssm + static_cast<int64_t>(dst_slot) * ssm_elems_per_slot;
            for (int32_t i = tid_in_seq; i < ssm_elems_per_slot; i += seq_stride) {
                dst_s[i] = src_s[i];
            }
        }
    }
}

// =========================================================================
// 4. DFlash2 Grouped Causal Conv1d over [B, block_size, H]
// =========================================================================
__global__ __launch_bounds__(kBlockThreads)
void dflash2_grouped_conv_k2_half2_kernel(
    const __half2* __restrict__ x_in,
    const __half* __restrict__ weight,
    __half2* __restrict__ y_out,
    int32_t batch_size,
    int32_t block_size,
    int32_t hidden_half2,
    int32_t group_half2) {
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    const int32_t total_rows = batch_size * block_size;
    const int32_t h2 = static_cast<int32_t>(blockIdx.y) * kBlockThreads + threadIdx.x;
    if (row >= total_rows || h2 >= hidden_half2) {
        return;
    }

    const int32_t pos = row % block_size;
    const int32_t g = h2 / group_half2;
    const float w0 = __half2float(weight[static_cast<int64_t>(g) * 2 + 0]);
    const float w1 = __half2float(weight[static_cast<int64_t>(g) * 2 + 1]);

    const float2 x0 = __half22float2(x_in[static_cast<int64_t>(row) * hidden_half2 + h2]);
    float o0 = w0 * x0.x;
    float o1 = w0 * x0.y;
    if (pos >= 1) {
        const float2 x1 = __half22float2(x_in[static_cast<int64_t>(row - 1) * hidden_half2 + h2]);
        o0 += w1 * x1.x;
        o1 += w1 * x1.y;
    }
    y_out[static_cast<int64_t>(row) * hidden_half2 + h2] = __float22half2_rn(make_float2(o0, o1));
}

__global__ __launch_bounds__(kBlockThreads)
void dflash2_grouped_conv_general_kernel(
    const __half* __restrict__ x_in,
    const __half* __restrict__ weight,
    __half* __restrict__ y_out,
    int32_t batch_size,
    int32_t block_size,
    int32_t hidden_size,
    int32_t kernel_size,
    int32_t group_size) {
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    const int32_t total_rows = batch_size * block_size;
    const int32_t h = static_cast<int32_t>(blockIdx.y) * kBlockThreads + threadIdx.x;
    if (row >= total_rows || h >= hidden_size) {
        return;
    }

    const int32_t pos = row % block_size;
    const int32_t g = h / group_size;
    const __half* w_g = weight + static_cast<int64_t>(g) * kernel_size;

    float acc = 0.0f;
    for (int32_t tap = 0; tap < kernel_size; ++tap) {
        if (pos >= tap) {
            const float xv = __half2float(x_in[static_cast<int64_t>(row - tap) * hidden_size + h]);
            acc += __half2float(w_g[tap]) * xv;
        }
    }
    y_out[static_cast<int64_t>(row) * hidden_size + h] = __float2half_rn(acc);
}

// =========================================================================
// 5. Wave 3.1: Zero-Copy Speculative GDN SSM Verification (LOCAL == 0 B)
//    ssm_state layout: [max_spec_seqs, max_spec_slots, v_heads, 128(V), 128(K)]
// =========================================================================
constexpr int kSpecVerifyThreads = 128;
constexpr int kSpecVerifyWarps = kSpecVerifyThreads / 32;

__device__ __forceinline__ __half2 spec_u32_to_half2(uint32_t u) {
    __half2_raw raw;
    raw.x = static_cast<unsigned short>(u & 0xffffu);
    raw.y = static_cast<unsigned short>(u >> 16);
    return __half2(raw);
}

__device__ __forceinline__ uint32_t spec_half2_to_u32(__half2 h) {
    __half2_raw raw = h;
    return static_cast<uint32_t>(raw.x) | (static_cast<uint32_t>(raw.y) << 16);
}

__device__ __forceinline__ float spec_warp_reduce_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ float spec_warp_reduce_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return v;
}

__device__ __forceinline__ float bf16_rne_f32(float value) {
    const uint32_t word = __float_as_uint(value);
    if ((word & 0x7F800000u) == 0x7F800000u && (word & 0x007FFFFFu) != 0u) {
        return __uint_as_float((word & 0xFFFF0000u) | 0x00400000u);
    }
    const uint32_t tie = (word >> 16) & 1u;
    const uint32_t rounded_word = (word + 0x7FFFu + tie) & 0xFFFF0000u;
    return __uint_as_float(rounded_word);
}

__device__ __forceinline__ float pow2_ceil_ge1_f32(float req) {
    if (!(req > 1.0f)) {
        return 1.0f;
    }
    if (!isfinite(req)) {
        return __uint_as_float(0x7F000000u);
    }
    const uint32_t u = __float_as_uint(req);
    const uint32_t exp_bits = u & 0x7F800000u;
    if ((u & 0x007FFFFFu) != 0u) {
        if (exp_bits >= 0x7F000000u) {
            return __uint_as_float(0x7F000000u);
        }
        return __uint_as_float(exp_bits + 0x00800000u);
    }
    return __uint_as_float(exp_bits);
}

__device__ __forceinline__ float spec_block_reduce_sum_256(float v, float* smem_warps) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    v = spec_warp_reduce_sum(v);
    if (lane == 0) {
        smem_warps[warp] = v;
    }
    __syncthreads();
    float total = 0.0f;
    if (warp == 0) {
        const float wv = (lane < 8) ? smem_warps[lane] : 0.0f;
        total = spec_warp_reduce_sum(wv);
    }
    return total;
}

template <bool VEC4_STATE>
__device__ __forceinline__ float4 load_state_vec4(const float* base, int64_t offset) {
    if constexpr (VEC4_STATE) {
        return *reinterpret_cast<const float4*>(base + offset);
    } else {
        return make_float4(base[offset + 0], base[offset + 1], base[offset + 2], base[offset + 3]);
    }
}

template <bool VEC4_STATE>
__device__ __forceinline__ void store_state_vec4(float* base, int64_t offset, float4 v) {
    if constexpr (VEC4_STATE) {
        *reinterpret_cast<float4*>(base + offset) = v;
    } else {
        base[offset + 0] = v.x;
        base[offset + 1] = v.y;
        base[offset + 2] = v.z;
        base[offset + 3] = v.w;
    }
}

template <bool VEC4_STATE>
__global__ __launch_bounds__(kSpecVerifyThreads)
void gdn_spec_verify_fp16_kernel(
    const __half* __restrict__ q,
    const __half* __restrict__ k,
    const __half* __restrict__ v,
    const float* __restrict__ gate,
    const float* __restrict__ beta,
    float* __restrict__ ssm_state,
    __half* __restrict__ output,
    const int32_t* __restrict__ seq_state_indices,
    const int32_t* __restrict__ prev_accepted_slots,
    const int32_t* __restrict__ cu_seqlens,
    int32_t num_seqs,
    int32_t tokens_per_seq,
    int32_t max_spec_slots,
    int32_t q_heads,
    int32_t v_heads,
    float scale) {
    __shared__ float s_q[128];
    __shared__ float s_k[128];

    const int32_t hv = static_cast<int32_t>(blockIdx.x);
    const int32_t seq = static_cast<int32_t>(blockIdx.y);
    const int32_t tile = static_cast<int32_t>(blockIdx.z);
    if (hv >= v_heads || seq >= num_seqs || tile >= 8) {
        return;
    }

    const int32_t seq_slot = (seq_state_indices != nullptr) ? seq_state_indices[seq] : seq;
    if (seq_slot < 0) {
        return;
    }

    const int32_t q_start = (cu_seqlens != nullptr) ? cu_seqlens[seq] : (seq * tokens_per_seq);
    const int32_t q_end = (cu_seqlens != nullptr) ? cu_seqlens[seq + 1] : ((seq + 1) * tokens_per_seq);
    const int32_t seq_tokens = q_end - q_start;
    if (seq_tokens <= 0) {
        return;
    }

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int32_t k0 = lane << 2;
    const int32_t col0 = tile * 16 + warp * 4;
    const int32_t hq = hv / (v_heads / q_heads);

    const int64_t head_elems = 128LL * 128LL;
    const int64_t slot_elems = static_cast<int64_t>(v_heads) * head_elems;
    const int64_t seq_base = static_cast<int64_t>(seq_slot) * max_spec_slots * slot_elems;
    const int64_t head_off = static_cast<int64_t>(hv) * head_elems;

    // Load initial state ONCE from prev_accepted_slots[seq] into 4 named float4 regs (0 B LMEM).
    const int32_t prev_slot = (prev_accepted_slots != nullptr) ? prev_accepted_slots[seq] : -1;
    float4 s0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 s1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 s2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 s3 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (prev_slot >= 0 && prev_slot < max_spec_slots) {
        const float* prev_head = ssm_state + seq_base + static_cast<int64_t>(prev_slot) * slot_elems + head_off;
        s0 = load_state_vec4<VEC4_STATE>(prev_head, static_cast<int64_t>(col0 + 0) * 128 + k0);
        s1 = load_state_vec4<VEC4_STATE>(prev_head, static_cast<int64_t>(col0 + 1) * 128 + k0);
        s2 = load_state_vec4<VEC4_STATE>(prev_head, static_cast<int64_t>(col0 + 2) * 128 + k0);
        s3 = load_state_vec4<VEC4_STATE>(prev_head, static_cast<int64_t>(col0 + 3) * 128 + k0);
    }

    for (int32_t t = 0; t < seq_tokens; ++t) {
        const int64_t tok = static_cast<int64_t>(q_start + t);
        const int64_t qk_base = (tok * q_heads + hq) * 128;
        s_q[tid] = __half2float(q[qk_base + tid]);
        s_k[tid] = __half2float(k[qk_base + tid]);
        __syncthreads();

        const float4 qv = *reinterpret_cast<const float4*>(s_q + k0);
        const float4 kv = *reinterpret_cast<const float4*>(s_k + k0);
        const int64_t gb_off = tok * v_heads + hv;
        const float g_exp = __expf(gate[gb_off]);
        const float b_val = beta[gb_off];
        const int64_t vo_base = (tok * v_heads + hv) * 128;

        // Column 0
        {
            const float kv_dot = spec_warp_reduce_sum(s0.x * kv.x + s0.y * kv.y + s0.z * kv.z + s0.w * kv.w);
            const float v_val = __half2float(v[vo_base + col0 + 0]);
            const float delta = (v_val - g_exp * kv_dot) * b_val;
            s0.x = fmaf(kv.x, delta, g_exp * s0.x);
            s0.y = fmaf(kv.y, delta, g_exp * s0.y);
            s0.z = fmaf(kv.z, delta, g_exp * s0.z);
            s0.w = fmaf(kv.w, delta, g_exp * s0.w);
            const float attn = spec_warp_reduce_sum(s0.x * qv.x + s0.y * qv.y + s0.z * qv.z + s0.w * qv.w);
            if (lane == 0) {
                output[vo_base + col0 + 0] = __float2half(attn * scale);
            }
        }
        // Column 1
        {
            const float kv_dot = spec_warp_reduce_sum(s1.x * kv.x + s1.y * kv.y + s1.z * kv.z + s1.w * kv.w);
            const float v_val = __half2float(v[vo_base + col0 + 1]);
            const float delta = (v_val - g_exp * kv_dot) * b_val;
            s1.x = fmaf(kv.x, delta, g_exp * s1.x);
            s1.y = fmaf(kv.y, delta, g_exp * s1.y);
            s1.z = fmaf(kv.z, delta, g_exp * s1.z);
            s1.w = fmaf(kv.w, delta, g_exp * s1.w);
            const float attn = spec_warp_reduce_sum(s1.x * qv.x + s1.y * qv.y + s1.z * qv.z + s1.w * qv.w);
            if (lane == 0) {
                output[vo_base + col0 + 1] = __float2half(attn * scale);
            }
        }
        // Column 2
        {
            const float kv_dot = spec_warp_reduce_sum(s2.x * kv.x + s2.y * kv.y + s2.z * kv.z + s2.w * kv.w);
            const float v_val = __half2float(v[vo_base + col0 + 2]);
            const float delta = (v_val - g_exp * kv_dot) * b_val;
            s2.x = fmaf(kv.x, delta, g_exp * s2.x);
            s2.y = fmaf(kv.y, delta, g_exp * s2.y);
            s2.z = fmaf(kv.z, delta, g_exp * s2.z);
            s2.w = fmaf(kv.w, delta, g_exp * s2.w);
            const float attn = spec_warp_reduce_sum(s2.x * qv.x + s2.y * qv.y + s2.z * qv.z + s2.w * qv.w);
            if (lane == 0) {
                output[vo_base + col0 + 2] = __float2half(attn * scale);
            }
        }
        // Column 3
        {
            const float kv_dot = spec_warp_reduce_sum(s3.x * kv.x + s3.y * kv.y + s3.z * kv.z + s3.w * kv.w);
            const float v_val = __half2float(v[vo_base + col0 + 3]);
            const float delta = (v_val - g_exp * kv_dot) * b_val;
            s3.x = fmaf(kv.x, delta, g_exp * s3.x);
            s3.y = fmaf(kv.y, delta, g_exp * s3.y);
            s3.z = fmaf(kv.z, delta, g_exp * s3.z);
            s3.w = fmaf(kv.w, delta, g_exp * s3.w);
            const float attn = spec_warp_reduce_sum(s3.x * qv.x + s3.y * qv.y + s3.z * qv.z + s3.w * qv.w);
            if (lane == 0) {
                output[vo_base + col0 + 3] = __float2half(attn * scale);
            }
        }

        // Write post-token-t state directly to slot (t % max_spec_slots) -> 0 us rollback.
        const int32_t dst_slot = t % max_spec_slots;
        float* dst_head = ssm_state + seq_base + static_cast<int64_t>(dst_slot) * slot_elems + head_off;
        store_state_vec4<VEC4_STATE>(dst_head, static_cast<int64_t>(col0 + 0) * 128 + k0, s0);
        store_state_vec4<VEC4_STATE>(dst_head, static_cast<int64_t>(col0 + 1) * 128 + k0, s1);
        store_state_vec4<VEC4_STATE>(dst_head, static_cast<int64_t>(col0 + 2) * 128 + k0, s2);
        store_state_vec4<VEC4_STATE>(dst_head, static_cast<int64_t>(col0 + 3) * 128 + k0, s3);

        __syncthreads();
    }
}

// =========================================================================
// 6. Wave 3.3a / R1A-4B: DFlash2-7 Dynamic Grouped Conv1d (exact qwen3_dflash2.py)
//    out[row, c] = out_scale * sum_{tap=0}^{taps-1}
//      (base[tap,c] + delta[row * delta_row_stride + tap * num_groups + c/G])
//      * (x[row-tap,c] * in_scale * (x_row_scales ? x_row_scales[row-tap] : 1))
// =========================================================================
template <bool OUT_FP32>
__global__ __launch_bounds__(kBlockThreads)
void dflash2_dynamic_grouped_conv_kernel(
    const __half* __restrict__ x_in,
    const __half* __restrict__ base,
    const __half* __restrict__ delta,
    const float* __restrict__ x_row_scales,
    void* __restrict__ y_out,
    int32_t num_rows,
    int32_t block_size,
    int32_t hidden_size,
    int32_t taps,
    int32_t group_size,
    int32_t num_groups,
    int32_t delta_row_stride,
    float in_scale,
    float out_scale) {
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    const int32_t c = static_cast<int32_t>(blockIdx.y) * kBlockThreads + threadIdx.x;
    if (row >= num_rows || c >= hidden_size) {
        return;
    }

    const int32_t pos = row % block_size;
    const int32_t g = c / group_size;
    const int64_t delta_row_base = static_cast<int64_t>(row) * delta_row_stride;

    float acc = 0.0f;
    for (int32_t tap = 0; tap < taps; ++tap) {
        if (pos >= tap) {
            const int32_t src_row = row - tap;
            const float w_base = __half2float(base[static_cast<int64_t>(tap) * hidden_size + c]);
            const float w_delta =
                __half2float(delta[delta_row_base + static_cast<int64_t>(tap) * num_groups + g]);
            const float row_mult = (x_row_scales != nullptr) ? (x_row_scales[src_row] * in_scale) : in_scale;
            const float xv = __half2float(x_in[static_cast<int64_t>(src_row) * hidden_size + c]) * row_mult;
            acc = fmaf(w_base + w_delta, xv, acc);
        }
    }
    acc *= out_scale;

    const int64_t out_off = static_cast<int64_t>(row) * hidden_size + c;
    if constexpr (OUT_FP32) {
        static_cast<float*>(y_out)[out_off] = acc;
    } else {
        static_cast<__half*>(y_out)[out_off] = __float2half_rn(acc);
    }
}

// =========================================================================
// 7. Wave 3.3b / R1A-4B: DFlash2-7 FP32 Residual + Plain RMSNorm -> FP16
//    (Optional exact SM75 BF16-RNE transport matching dflash2_sm75.py)
//    When BF16_RNE:
//      state = residual_in ? bf16_rne(x * x_scale + residual_in) : (x * x_scale)
//      out_f16 = fp16(bf16_rne(state * rrms * bf16_rne(w)))
// =========================================================================
template <bool X_FP32, bool BF16_RNE>
__global__ __launch_bounds__(kBlockThreads)
void dflash2_residual_rmsnorm_f32_singlepass_kernel(
    const void* x,
    const float* residual_in,
    const uint4* __restrict__ weight_v,
    uint4* __restrict__ out_f16_v,
    float* residual_out,
    int64_t num_rows,
    int32_t hidden_size,
    float eps,
    float x_scale) {
    __shared__ float s_warps[8];
    __shared__ float s_rrms;

    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= num_rows) {
        return;
    }

    const int tid = threadIdx.x;
    const int32_t hidden_vec8 = hidden_size >> 3;
    const bool active = (tid < hidden_vec8);
    const int64_t base_elem = row * hidden_size + static_cast<int64_t>(tid) * 8;

    float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
    float r4 = 0.0f, r5 = 0.0f, r6 = 0.0f, r7 = 0.0f;
    float sq = 0.0f;

    if (active) {
        if constexpr (X_FP32) {
            const float* xp = static_cast<const float*>(x) + base_elem;
            r0 = xp[0] * x_scale;
            r1 = xp[1] * x_scale;
            r2 = xp[2] * x_scale;
            r3 = xp[3] * x_scale;
            r4 = xp[4] * x_scale;
            r5 = xp[5] * x_scale;
            r6 = xp[6] * x_scale;
            r7 = xp[7] * x_scale;
        } else {
            const uint4 xraw = static_cast<const uint4*>(x)[row * hidden_vec8 + tid];
            const float2 xf0 = __half22float2(spec_u32_to_half2(xraw.x));
            const float2 xf1 = __half22float2(spec_u32_to_half2(xraw.y));
            const float2 xf2 = __half22float2(spec_u32_to_half2(xraw.z));
            const float2 xf3 = __half22float2(spec_u32_to_half2(xraw.w));
            r0 = xf0.x * x_scale;
            r1 = xf0.y * x_scale;
            r2 = xf1.x * x_scale;
            r3 = xf1.y * x_scale;
            r4 = xf2.x * x_scale;
            r5 = xf2.y * x_scale;
            r6 = xf3.x * x_scale;
            r7 = xf3.y * x_scale;
        }
        if (residual_in != nullptr) {
            const float* rp = residual_in + base_elem;
            r0 += rp[0];
            r1 += rp[1];
            r2 += rp[2];
            r3 += rp[3];
            r4 += rp[4];
            r5 += rp[5];
            r6 += rp[6];
            r7 += rp[7];
            if constexpr (BF16_RNE) {
                r0 = bf16_rne_f32(r0);
                r1 = bf16_rne_f32(r1);
                r2 = bf16_rne_f32(r2);
                r3 = bf16_rne_f32(r3);
                r4 = bf16_rne_f32(r4);
                r5 = bf16_rne_f32(r5);
                r6 = bf16_rne_f32(r6);
                r7 = bf16_rne_f32(r7);
            }
        }
        if (residual_out != nullptr) {
            float* rop = residual_out + base_elem;
            rop[0] = r0;
            rop[1] = r1;
            rop[2] = r2;
            rop[3] = r3;
            rop[4] = r4;
            rop[5] = r5;
            rop[6] = r6;
            rop[7] = r7;
        }
        sq = r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3 +
             r4 * r4 + r5 * r5 + r6 * r6 + r7 * r7;
    }

    const float total_sq = spec_block_reduce_sum_256(sq, s_warps);
    if (tid == 0) {
        s_rrms = rsqrtf(total_sq / static_cast<float>(hidden_size) + eps);
    }
    __syncthreads();

    if (active) {
        const float rrms = s_rrms;
        const uint4 wraw = weight_v[tid];
        const float2 w0 = __half22float2(spec_u32_to_half2(wraw.x));
        const float2 w1 = __half22float2(spec_u32_to_half2(wraw.y));
        const float2 w2 = __half22float2(spec_u32_to_half2(wraw.z));
        const float2 w3 = __half22float2(spec_u32_to_half2(wraw.w));

        float y0, y1, y2, y3, y4, y5, y6, y7;
        if constexpr (BF16_RNE) {
            y0 = bf16_rne_f32(r0 * rrms * bf16_rne_f32(w0.x));
            y1 = bf16_rne_f32(r1 * rrms * bf16_rne_f32(w0.y));
            y2 = bf16_rne_f32(r2 * rrms * bf16_rne_f32(w1.x));
            y3 = bf16_rne_f32(r3 * rrms * bf16_rne_f32(w1.y));
            y4 = bf16_rne_f32(r4 * rrms * bf16_rne_f32(w2.x));
            y5 = bf16_rne_f32(r5 * rrms * bf16_rne_f32(w2.y));
            y6 = bf16_rne_f32(r6 * rrms * bf16_rne_f32(w3.x));
            y7 = bf16_rne_f32(r7 * rrms * bf16_rne_f32(w3.y));
        } else {
            y0 = r0 * rrms * w0.x;
            y1 = r1 * rrms * w0.y;
            y2 = r2 * rrms * w1.x;
            y3 = r3 * rrms * w1.y;
            y4 = r4 * rrms * w2.x;
            y5 = r5 * rrms * w2.y;
            y6 = r6 * rrms * w3.x;
            y7 = r7 * rrms * w3.y;
        }

        uint4 out_v;
        out_v.x = spec_half2_to_u32(__float22half2_rn(make_float2(y0, y1)));
        out_v.y = spec_half2_to_u32(__float22half2_rn(make_float2(y2, y3)));
        out_v.z = spec_half2_to_u32(__float22half2_rn(make_float2(y4, y5)));
        out_v.w = spec_half2_to_u32(__float22half2_rn(make_float2(y6, y7)));
        out_f16_v[row * hidden_vec8 + tid] = out_v;
    }
}

template <bool X_FP32, bool BF16_RNE>
__global__ __launch_bounds__(kBlockThreads)
void dflash2_residual_rmsnorm_f32_general_kernel(
    const void* x,
    const float* residual_in,
    const __half* __restrict__ weight,
    __half* __restrict__ out_f16,
    float* residual_out,
    int64_t num_rows,
    int32_t hidden_size,
    float eps,
    float x_scale) {
    __shared__ float s_warps[8];
    __shared__ float s_rrms;

    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= num_rows) {
        return;
    }

    const int tid = threadIdx.x;
    const int64_t row_off = row * hidden_size;
    float sq = 0.0f;
    for (int32_t d = tid; d < hidden_size; d += kBlockThreads) {
        const float xv = X_FP32 ? static_cast<const float*>(x)[row_off + d]
                                : __half2float(static_cast<const __half*>(x)[row_off + d]);
        float val = xv * x_scale;
        if (residual_in != nullptr) {
            val += residual_in[row_off + d];
            if constexpr (BF16_RNE) {
                val = bf16_rne_f32(val);
            }
        }
        if (residual_out != nullptr) {
            residual_out[row_off + d] = val;
        }
        sq += val * val;
    }

    const float total_sq = spec_block_reduce_sum_256(sq, s_warps);
    if (tid == 0) {
        s_rrms = rsqrtf(total_sq / static_cast<float>(hidden_size) + eps);
    }
    __syncthreads();

    const float rrms = s_rrms;
    for (int32_t d = tid; d < hidden_size; d += kBlockThreads) {
        float val;
        if (residual_out != nullptr) {
            val = residual_out[row_off + d];
        } else {
            const float xv = X_FP32 ? static_cast<const float*>(x)[row_off + d]
                                    : __half2float(static_cast<const __half*>(x)[row_off + d]);
            val = xv * x_scale;
            if (residual_in != nullptr) {
                val += residual_in[row_off + d];
                if constexpr (BF16_RNE) {
                    val = bf16_rne_f32(val);
                }
            }
        }
        const float w = __half2float(weight[d]);
        const float y = BF16_RNE ? bf16_rne_f32(val * rrms * bf16_rne_f32(w)) : (val * rrms * w);
        out_f16[row_off + d] = __float2half_rn(y);
    }
}

// =========================================================================
// 8. Wave 3.3c: DFlash2-7 KV Ring Buffer Store (skips ring_slots[t] < 0)
// =========================================================================
__global__ __launch_bounds__(kBlockThreads)
void dflash2_kv_ring_store_vec8_kernel(
    const uint4* __restrict__ k_in,
    const uint4* __restrict__ v_in,
    const int32_t* __restrict__ ring_slots,
    uint4* __restrict__ k_ring,
    uint4* __restrict__ v_ring,
    int32_t num_tokens,
    int32_t row_vec8) {
    const int32_t t = static_cast<int32_t>(blockIdx.x);
    if (t >= num_tokens) {
        return;
    }
    const int32_t slot = ring_slots[t];
    if (slot < 0) {
        return;
    }
    const int32_t idx = static_cast<int32_t>(blockIdx.y) * kBlockThreads + threadIdx.x;
    if (idx >= row_vec8) {
        return;
    }
    const int64_t src_off = static_cast<int64_t>(t) * row_vec8 + idx;
    const int64_t dst_off = static_cast<int64_t>(slot) * row_vec8 + idx;
    k_ring[dst_off] = k_in[src_off];
    v_ring[dst_off] = v_in[src_off];
}

__global__ __launch_bounds__(kBlockThreads)
void dflash2_kv_ring_store_scalar_kernel(
    const __half* __restrict__ k_in,
    const __half* __restrict__ v_in,
    const int32_t* __restrict__ ring_slots,
    __half* __restrict__ k_ring,
    __half* __restrict__ v_ring,
    int32_t num_tokens,
    int32_t row_elems) {
    const int32_t t = static_cast<int32_t>(blockIdx.x);
    if (t >= num_tokens) {
        return;
    }
    const int32_t slot = ring_slots[t];
    if (slot < 0) {
        return;
    }
    const int32_t idx = static_cast<int32_t>(blockIdx.y) * kBlockThreads + threadIdx.x;
    if (idx >= row_elems) {
        return;
    }
    const int64_t src_off = static_cast<int64_t>(t) * row_elems + idx;
    const int64_t dst_off = static_cast<int64_t>(slot) * row_elems + idx;
    k_ring[dst_off] = k_in[src_off];
    v_ring[dst_off] = v_in[src_off];
}

// =========================================================================
// 9. Wave 3.3d + Wave R1-B.2 Turbo: DFlash2-7 Sliding-Window GQA Attention (head_dim=128)
//    Fast path: KV-Shared 16-token SMEM Tiling + Split-K (56-SM saturation, 16-32x less KV BW,
//               pow2 bitmask / zero-div ring wrap, tile-level exp2f online softmax, 0 B LMEM).
//    Fallback path: 4-warp per-query head_dim=128 kernel (also zero-div ring wrap + exp2f).
// =========================================================================
constexpr int kSwaMaxSplits = 64;
constexpr int kSwaMaxSplitQSlots = 4096;
constexpr float kSwaLog2E = 1.44269504088896340736f;

// Static device partial workspace for Split-K SWA (100% CUDA Graph safe, single-stream serial):
//   g_swa_partial_o: 4096 * 32 * 16 B = 2,097,152 B (2.00 MiB, 16-byte float4 aligned)
//   g_swa_partial_m: 4096 * 4 B       =    16,384 B
//   g_swa_partial_l: 4096 * 4 B       =    16,384 B
//   Total: 2,129,920 B (2.03125 MiB).
__device__ float4 g_swa_partial_o[kSwaMaxSplitQSlots * 32];
__device__ float g_swa_partial_m[kSwaMaxSplitQSlots];
__device__ float g_swa_partial_l[kSwaMaxSplitQSlots];

__device__ __forceinline__ bool swa_blk_key_valid(
    bool qv,
    int32_t qi,
    int32_t key_j,
    int32_t block_size,
    int32_t window_size,
    int32_t causal) {
    if (!qv || key_j >= block_size) {
        return false;
    }
    const int32_t bs =
        (window_size > 0 && qi + 1 > window_size) ? (qi + 1 - window_size) : 0;
    int32_t be = (causal != 0) ? (qi + 1) : block_size;
    if (causal == 0 && window_size > 0 && be > qi + window_size) {
        be = qi + window_size;
    }
    return (key_j >= bs) && (key_j < be);
}

// Single-instruction SM75 SFU exp2f (0 libdevice calls, 0 B STACK/LMEM, <=2 ULP on x <= 0).
__device__ __forceinline__ float swa_fast_exp2f(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ void swa_online_softmax_update(
    float dot,
    bool key_valid,
    float score_scale_log2,
    int lane,
    float* s_p_row,
    float& m_r,
    float& l_r,
    float& o0,
    float& o1,
    float& o2,
    float& o3) {
    const uint32_t vmask = __ballot_sync(0xffffffffu, key_valid) & 0xffffu;
    if (vmask != 0u) {
        const float s_masked = key_valid ? (dot * score_scale_log2) : -1e38f;
        float tm = s_masked;
        tm = fmaxf(tm, __shfl_xor_sync(0xffffffffu, tm, 8));
        tm = fmaxf(tm, __shfl_xor_sync(0xffffffffu, tm, 4));
        tm = fmaxf(tm, __shfl_xor_sync(0xffffffffu, tm, 2));
        tm = fmaxf(tm, __shfl_xor_sync(0xffffffffu, tm, 1));

        const float new_m = (l_r > 0.0f) ? fmaxf(m_r, tm) : tm;
        const float alpha = (l_r > 0.0f) ? swa_fast_exp2f(m_r - new_m) : 0.0f;
        const float p = key_valid ? swa_fast_exp2f(s_masked - new_m) : 0.0f;

        float tl = p;
        tl += __shfl_xor_sync(0xffffffffu, tl, 8);
        tl += __shfl_xor_sync(0xffffffffu, tl, 4);
        tl += __shfl_xor_sync(0xffffffffu, tl, 2);
        tl += __shfl_xor_sync(0xffffffffu, tl, 1);

        m_r = new_m;
        l_r = l_r * alpha + tl;
        o0 *= alpha;
        o1 *= alpha;
        o2 *= alpha;
        o3 *= alpha;
        if (lane < 16) {
            s_p_row[lane] = p;
        }
    } else if (lane < 16) {
        s_p_row[lane] = 0.0f;
    }
}

__device__ __forceinline__ void swa_store_partial(
    bool qvalid,
    int32_t qflat,
    int32_t split_id,
    int32_t num_splits,
    int lane,
    float m_r,
    float l_r,
    float o0,
    float o1,
    float o2,
    float o3) {
    if (!qvalid) {
        return;
    }
    const int32_t pslot = qflat * num_splits + split_id;
    if (lane == 0) {
        g_swa_partial_m[pslot] = (l_r > 0.0f) ? m_r : -1e38f;
        g_swa_partial_l[pslot] = l_r;
    }
    if (l_r > 0.0f) {
        g_swa_partial_o[static_cast<int64_t>(pslot) * 32 + lane] = make_float4(o0, o1, o2, o3);
    }
}

// Stage 1: KV-Shared 16-token Tile + Split-K SWA Attention (head_dim=128, block_size<=8).
// SMEM = 8192 + 4224 + 4096 + 2048 = 18,560 B (18.125 KiB <= 28 KiB -> 3 CTAs/SM on SM75).
// Strictly LOCAL == 0 B, STACK == 0 B (unified single loop + inline ex2.approx.ftz.f32).
template <bool POW2_WINDOW>
__global__ __launch_bounds__(kBlockThreads)
void dflash2_swa_splitk_d128_kernel(
    const uint2* __restrict__ q_block,
    const uint2* __restrict__ k_block,
    const uint2* __restrict__ v_block,
    const uint2* __restrict__ k_ring,
    const uint2* __restrict__ v_ring,
    const int32_t* __restrict__ seq_slots,
    const int32_t* __restrict__ ctx_lens,
    int32_t batch_size,
    int32_t block_size,
    int32_t q_heads,
    int32_t kv_heads,
    int32_t window_size,
    int32_t causal,
    int32_t num_splits,
    float score_scale_log2) {
    __shared__ uint2 s_q[32][32];
    __shared__ uint2 s_k[16][33];
    __shared__ uint2 s_v[16][32];
    __shared__ float s_p[32][16];

    const int32_t split_id = static_cast<int32_t>(blockIdx.x);
    const int32_t q_chunk = static_cast<int32_t>(blockIdx.y);
    const int32_t b_kvh = static_cast<int32_t>(blockIdx.z);
    const int32_t b = b_kvh / kv_heads;
    const int32_t kvh = b_kvh - b * kv_heads;
    if (split_id >= num_splits || b >= batch_size || kvh >= kv_heads) {
        return;
    }

    const int32_t gqa_ratio = q_heads / kv_heads;
    const int32_t m_q = gqa_ratio * block_size;
    const int32_t q_base_in_kv = q_chunk << 5;
    int32_t q_count = m_q - q_base_in_kv;
    if (q_count <= 0) {
        return;
    }
    if (q_count > 32) {
        q_count = 32;
    }

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int32_t ctx_len = (ctx_lens != nullptr) ? ctx_lens[b] : 0;
    const int32_t slot = (seq_slots != nullptr) ? seq_slots[b] : b;
    const bool has_ring =
        (k_ring != nullptr && v_ring != nullptr && window_size > 0 && ctx_len > 0 && slot >= 0);

    int32_t global_ctx_start = 0;
    int32_t total_ctx_tiles = 0;
    if (has_ring) {
        global_ctx_start = ctx_len + 1 - window_size;
        if (global_ctx_start < 0) {
            global_ctx_start = 0;
        }
        const int32_t total_ctx_tokens =
            (ctx_len > global_ctx_start) ? (ctx_len - global_ctx_start) : 0;
        total_ctx_tiles = (total_ctx_tokens + 15) >> 4;
    }

    const int32_t base_tiles = total_ctx_tiles / num_splits;
    const int32_t rem_tiles = total_ctx_tiles - base_tiles * num_splits;
    const int32_t tile_start =
        split_id * base_tiles + ((split_id < rem_tiles) ? split_id : rem_tiles);
    const int32_t my_tiles = base_tiles + ((split_id < rem_tiles) ? 1 : 0);
    const bool do_block = (split_id == num_splits - 1);

    // Fast exit for idle splits (e.g., short ctx_len or ctx_len == 0): write l=0 and skip Q/KV loads.
    if (my_tiles == 0 && !do_block) {
        if (tid < q_count) {
            const int32_t qm = q_base_in_kv + tid;
            const int32_t qi = qm / gqa_ratio;
            const int32_t qh_l = kvh * gqa_ratio + (qm - qi * gqa_ratio);
            const int32_t qflat = (b * block_size + qi) * q_heads + qh_l;
            const int32_t pslot = qflat * num_splits + split_id;
            g_swa_partial_m[pslot] = -1e38f;
            g_swa_partial_l[pslot] = 0.0f;
        }
        return;
    }

    // Cooperatively load up to 32 Q vectors sharing this KV head into s_q[32][32].
#pragma unroll
    for (int iter = 0; iter < 4; ++iter) {
        const int lq = (iter << 3) + warp;
        if (lq < q_count) {
            const int32_t qm = q_base_in_kv + lq;
            const int32_t qi = qm / gqa_ratio;
            const int32_t qh_l = kvh * gqa_ratio + (qm - qi * gqa_ratio);
            const int64_t q_row = (static_cast<int64_t>(b) * block_size + qi) * q_heads + qh_l;
            s_q[lq][lane] = q_block[q_row * 32 + lane];
        } else {
            s_q[lq][lane] = make_uint2(0u, 0u);
        }
    }
    __syncthreads();

    // Per-warp 4-query metadata & FP32 accumulators (all scalar registers -> 0 B LMEM / 0 B STACK).
    const int lq0 = warp << 2;
    const bool qvalid0 = (lq0 + 0 < q_count);
    const bool qvalid1 = (lq0 + 1 < q_count);
    const bool qvalid2 = (lq0 + 2 < q_count);
    const bool qvalid3 = (lq0 + 3 < q_count);

    int32_t qidx0 = 0, qidx1 = 0, qidx2 = 0, qidx3 = 0;
    int32_t qflat0 = 0, qflat1 = 0, qflat2 = 0, qflat3 = 0;
    if (qvalid0) {
        const int32_t qm = q_base_in_kv + lq0 + 0;
        qidx0 = qm / gqa_ratio;
        qflat0 = (b * block_size + qidx0) * q_heads + (kvh * gqa_ratio + (qm - qidx0 * gqa_ratio));
    }
    if (qvalid1) {
        const int32_t qm = q_base_in_kv + lq0 + 1;
        qidx1 = qm / gqa_ratio;
        qflat1 = (b * block_size + qidx1) * q_heads + (kvh * gqa_ratio + (qm - qidx1 * gqa_ratio));
    }
    if (qvalid2) {
        const int32_t qm = q_base_in_kv + lq0 + 2;
        qidx2 = qm / gqa_ratio;
        qflat2 = (b * block_size + qidx2) * q_heads + (kvh * gqa_ratio + (qm - qidx2 * gqa_ratio));
    }
    if (qvalid3) {
        const int32_t qm = q_base_in_kv + lq0 + 3;
        qidx3 = qm / gqa_ratio;
        qflat3 = (b * block_size + qidx3) * q_heads + (kvh * gqa_ratio + (qm - qidx3 * gqa_ratio));
    }

    const int32_t qcs0 = ctx_len + qidx0 + 1 - window_size;
    const int32_t qcs1 = ctx_len + qidx1 + 1 - window_size;
    const int32_t qcs2 = ctx_len + qidx2 + 1 - window_size;
    const int32_t qcs3 = ctx_len + qidx3 + 1 - window_size;

    float m0 = -1e38f, m1 = -1e38f, m2 = -1e38f, m3 = -1e38f;
    float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f;
    float o0_0 = 0.0f, o0_1 = 0.0f, o0_2 = 0.0f, o0_3 = 0.0f;
    float o1_0 = 0.0f, o1_1 = 0.0f, o1_2 = 0.0f, o1_3 = 0.0f;
    float o2_0 = 0.0f, o2_1 = 0.0f, o2_2 = 0.0f, o2_3 = 0.0f;
    float o3_0 = 0.0f, o3_1 = 0.0f, o3_2 = 0.0f, o3_3 = 0.0f;

    // Unified single loop over context ring KV tiles (0..my_tiles-1) + optional draft block tile.
    const int32_t total_steps = my_tiles + (do_block ? 1 : 0);
    const int64_t seq_ring_base = static_cast<int64_t>(slot) * window_size * kv_heads;
    const int64_t blk_seq_base = static_cast<int64_t>(b) * block_size * kv_heads;
    const int32_t win_mask = window_size - 1;
    int32_t r_base = 0;
    if constexpr (!POW2_WINDOW) {
        if (my_tiles > 0) {
            r_base = (global_ctx_start + (tile_start << 4)) % window_size;
        }
    }

    const int key_t = lane & 15;
    const int half_d = lane >> 4;

    for (int32_t step = 0; step < total_steps; ++step) {
        const bool is_blk = (step == my_tiles);
        int32_t tile_len;
        int32_t p_base = 0;

        if (!is_blk) {
            const int32_t tile = tile_start + step;
            p_base = global_ctx_start + (tile << 4);
            tile_len = ctx_len - p_base;
            if (tile_len > 16) {
                tile_len = 16;
            }
#pragma unroll
            for (int iter = 0; iter < 2; ++iter) {
                const int t = warp + (iter << 3);
                if (t < tile_len) {
                    int32_t r_pos;
                    if constexpr (POW2_WINDOW) {
                        r_pos = (p_base + t) & win_mask;
                    } else {
                        r_pos = r_base + t;
                        if (r_pos >= window_size) {
                            r_pos -= window_size;
                        }
                    }
                    const int64_t kv_u2 =
                        (seq_ring_base + static_cast<int64_t>(r_pos) * kv_heads + kvh) * 32 + lane;
                    s_k[t][lane] = k_ring[kv_u2];
                    s_v[t][lane] = v_ring[kv_u2];
                } else {
                    s_k[t][lane] = make_uint2(0u, 0u);
                    s_v[t][lane] = make_uint2(0u, 0u);
                }
            }
        } else {
            tile_len = block_size;
#pragma unroll
            for (int iter = 0; iter < 2; ++iter) {
                const int t = warp + (iter << 3);
                if (t < block_size) {
                    const int64_t kv_u2 =
                        (blk_seq_base + static_cast<int64_t>(t) * kv_heads + kvh) * 32 + lane;
                    s_k[t][lane] = k_block[kv_u2];
                    s_v[t][lane] = v_block[kv_u2];
                } else {
                    s_k[t][lane] = make_uint2(0u, 0u);
                    s_v[t][lane] = make_uint2(0u, 0u);
                }
            }
        }
        __syncthreads();

        if (qvalid0) {
            bool v0, v1, v2, v3;
            if (!is_blk) {
                const int32_t key_p = p_base + key_t;
                const bool in_tile = (key_t < tile_len);
                v0 = in_tile && qvalid0 && (key_p >= qcs0);
                v1 = in_tile && qvalid1 && (key_p >= qcs1);
                v2 = in_tile && qvalid2 && (key_p >= qcs2);
                v3 = in_tile && qvalid3 && (key_p >= qcs3);
            } else {
                v0 = swa_blk_key_valid(qvalid0, qidx0, key_t, block_size, window_size, causal);
                v1 = swa_blk_key_valid(qvalid1, qidx1, key_t, block_size, window_size, causal);
                v2 = swa_blk_key_valid(qvalid2, qidx2, key_t, block_size, window_size, causal);
                v3 = swa_blk_key_valid(qvalid3, qidx3, key_t, block_size, window_size, causal);
            }

            float dot0 = 0.0f;
            float dot1 = 0.0f;
            float dot2 = 0.0f;
            float dot3 = 0.0f;

#pragma unroll 4
            for (int ks = 0; ks < 16; ++ks) {
                const int d_u2 = (ks << 1) + half_d;
                const uint2 kv = s_k[key_t][d_u2];
                const float2 kf0 = __half22float2(spec_u32_to_half2(kv.x));
                const float2 kf1 = __half22float2(spec_u32_to_half2(kv.y));

                const uint2 qv0 = s_q[lq0 + 0][d_u2];
                const float2 q0f0 = __half22float2(spec_u32_to_half2(qv0.x));
                const float2 q0f1 = __half22float2(spec_u32_to_half2(qv0.y));
                dot0 = fmaf(q0f0.x, kf0.x, dot0);
                dot0 = fmaf(q0f0.y, kf0.y, dot0);
                dot0 = fmaf(q0f1.x, kf1.x, dot0);
                dot0 = fmaf(q0f1.y, kf1.y, dot0);

                const uint2 qv1 = s_q[lq0 + 1][d_u2];
                const float2 q1f0 = __half22float2(spec_u32_to_half2(qv1.x));
                const float2 q1f1 = __half22float2(spec_u32_to_half2(qv1.y));
                dot1 = fmaf(q1f0.x, kf0.x, dot1);
                dot1 = fmaf(q1f0.y, kf0.y, dot1);
                dot1 = fmaf(q1f1.x, kf1.x, dot1);
                dot1 = fmaf(q1f1.y, kf1.y, dot1);

                const uint2 qv2 = s_q[lq0 + 2][d_u2];
                const float2 q2f0 = __half22float2(spec_u32_to_half2(qv2.x));
                const float2 q2f1 = __half22float2(spec_u32_to_half2(qv2.y));
                dot2 = fmaf(q2f0.x, kf0.x, dot2);
                dot2 = fmaf(q2f0.y, kf0.y, dot2);
                dot2 = fmaf(q2f1.x, kf1.x, dot2);
                dot2 = fmaf(q2f1.y, kf1.y, dot2);

                const uint2 qv3 = s_q[lq0 + 3][d_u2];
                const float2 q3f0 = __half22float2(spec_u32_to_half2(qv3.x));
                const float2 q3f1 = __half22float2(spec_u32_to_half2(qv3.y));
                dot3 = fmaf(q3f0.x, kf0.x, dot3);
                dot3 = fmaf(q3f0.y, kf0.y, dot3);
                dot3 = fmaf(q3f1.x, kf1.x, dot3);
                dot3 = fmaf(q3f1.y, kf1.y, dot3);
            }

            dot0 += __shfl_xor_sync(0xffffffffu, dot0, 16);
            dot1 += __shfl_xor_sync(0xffffffffu, dot1, 16);
            dot2 += __shfl_xor_sync(0xffffffffu, dot2, 16);
            dot3 += __shfl_xor_sync(0xffffffffu, dot3, 16);

            swa_online_softmax_update(dot0, v0, score_scale_log2, lane, s_p[lq0 + 0], m0, l0, o0_0, o0_1, o0_2, o0_3);
            swa_online_softmax_update(dot1, v1, score_scale_log2, lane, s_p[lq0 + 1], m1, l1, o1_0, o1_1, o1_2, o1_3);
            swa_online_softmax_update(dot2, v2, score_scale_log2, lane, s_p[lq0 + 2], m2, l2, o2_0, o2_1, o2_2, o2_3);
            swa_online_softmax_update(dot3, v3, score_scale_log2, lane, s_p[lq0 + 3], m3, l3, o3_0, o3_1, o3_2, o3_3);
            __syncwarp();

#pragma unroll 4
            for (int t = 0; t < tile_len; ++t) {
                const uint2 vv = s_v[t][lane];
                const float2 vf0 = __half22float2(spec_u32_to_half2(vv.x));
                const float2 vf1 = __half22float2(spec_u32_to_half2(vv.y));

                const float p0 = s_p[lq0 + 0][t];
                o0_0 = fmaf(p0, vf0.x, o0_0);
                o0_1 = fmaf(p0, vf0.y, o0_1);
                o0_2 = fmaf(p0, vf1.x, o0_2);
                o0_3 = fmaf(p0, vf1.y, o0_3);

                const float p1 = s_p[lq0 + 1][t];
                o1_0 = fmaf(p1, vf0.x, o1_0);
                o1_1 = fmaf(p1, vf0.y, o1_1);
                o1_2 = fmaf(p1, vf1.x, o1_2);
                o1_3 = fmaf(p1, vf1.y, o1_3);

                const float p2 = s_p[lq0 + 2][t];
                o2_0 = fmaf(p2, vf0.x, o2_0);
                o2_1 = fmaf(p2, vf0.y, o2_1);
                o2_2 = fmaf(p2, vf1.x, o2_2);
                o2_3 = fmaf(p2, vf1.y, o2_3);

                const float p3 = s_p[lq0 + 3][t];
                o3_0 = fmaf(p3, vf0.x, o3_0);
                o3_1 = fmaf(p3, vf0.y, o3_1);
                o3_2 = fmaf(p3, vf1.x, o3_2);
                o3_3 = fmaf(p3, vf1.y, o3_3);
            }
        }

        if (step + 1 < total_steps) {
            __syncthreads();
            if constexpr (!POW2_WINDOW) {
                r_base += 16;
                if (r_base >= window_size) {
                    r_base -= window_size;
                }
            }
        }
    }

    swa_store_partial(qvalid0, qflat0, split_id, num_splits, lane, m0, l0, o0_0, o0_1, o0_2, o0_3);
    swa_store_partial(qvalid1, qflat1, split_id, num_splits, lane, m1, l1, o1_0, o1_1, o1_2, o1_3);
    swa_store_partial(qvalid2, qflat2, split_id, num_splits, lane, m2, l2, o2_0, o2_1, o2_2, o2_3);
    swa_store_partial(qvalid3, qflat3, split_id, num_splits, lane, m3, l3, o3_0, o3_1, o3_2, o3_3);
}

// Stage 2: Exact FP32 Split-K online-softmax merge (head_dim=128, 0 B LMEM, 2.8 KiB SMEM).
__global__ __launch_bounds__(kSpecVerifyThreads)
void dflash2_swa_merge_d128_kernel(
    const float* __restrict__ sink_bias,
    uint2* __restrict__ out_block,
    int32_t batch_size,
    int32_t block_size,
    int32_t q_heads,
    int32_t num_splits,
    float out_scale) {
    __shared__ float s_m[kSwaMaxSplits];
    __shared__ float s_l[kSwaMaxSplits];
    __shared__ float s_w[kSwaMaxSplits];
    __shared__ float s_o[kSpecVerifyWarps][128];
    __shared__ float s_inv_l;

    const int32_t qh = static_cast<int32_t>(blockIdx.x);
    const int32_t q_idx = static_cast<int32_t>(blockIdx.y);
    const int32_t b = static_cast<int32_t>(blockIdx.z);
    if (qh >= q_heads || q_idx >= block_size || b >= batch_size) {
        return;
    }

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int64_t q_flat = (static_cast<int64_t>(b) * block_size + q_idx) * q_heads + qh;
    const int64_t base_slot = q_flat * num_splits;

    if (tid < num_splits) {
        s_m[tid] = g_swa_partial_m[base_slot + tid];
        s_l[tid] = g_swa_partial_l[base_slot + tid];
    }
    __syncthreads();

    if (warp == 0) {
        const int s0 = lane;
        const int s1 = lane + 32;
        const bool v0 = (s0 < num_splits) && (s_l[s0] > 0.0f);
        const bool v1 = (s1 < num_splits) && (s_l[s1] > 0.0f);
        const bool has_split = (__ballot_sync(0xffffffffu, v0 || v1) != 0u);

        float my_m = -1e38f;
        if (v0) {
            my_m = s_m[s0];
        }
        if (v1) {
            my_m = v0 ? fmaxf(my_m, s_m[s1]) : s_m[s1];
        }
        float g_m = spec_warp_reduce_max(my_m);
        if (sink_bias != nullptr) {
            const float sb_log2 = sink_bias[qh] * kSwaLog2E;
            g_m = has_split ? fmaxf(g_m, sb_log2) : sb_log2;
        }

        const float w0 = v0 ? exp2f(s_m[s0] - g_m) : 0.0f;
        const float w1 = v1 ? exp2f(s_m[s1] - g_m) : 0.0f;
        if (s0 < num_splits) {
            s_w[s0] = w0;
        }
        if (s1 < num_splits) {
            s_w[s1] = w1;
        }

        const float my_l = (v0 ? (s_l[s0] * w0) : 0.0f) + (v1 ? (s_l[s1] * w1) : 0.0f);
        float g_l = spec_warp_reduce_sum(my_l);
        if (lane == 0) {
            if (sink_bias != nullptr) {
                const float sb_log2 = sink_bias[qh] * kSwaLog2E;
                g_l += exp2f(sb_log2 - g_m);
            }
            s_inv_l = (g_l > 0.0f) ? (out_scale / g_l) : 0.0f;
        }
    }
    __syncthreads();

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;
    for (int32_t s = warp; s < num_splits; s += kSpecVerifyWarps) {
        const float ws = s_w[s];
        if (ws > 0.0f) {
            const float4 ov = g_swa_partial_o[(base_slot + s) * 32 + lane];
            acc0 = fmaf(ws, ov.x, acc0);
            acc1 = fmaf(ws, ov.y, acc1);
            acc2 = fmaf(ws, ov.z, acc2);
            acc3 = fmaf(ws, ov.w, acc3);
        }
    }

    const int d0 = lane << 2;
    s_o[warp][d0 + 0] = acc0;
    s_o[warp][d0 + 1] = acc1;
    s_o[warp][d0 + 2] = acc2;
    s_o[warp][d0 + 3] = acc3;
    __syncthreads();

    if (warp == 0) {
        const float inv_l = s_inv_l;
        const float r0 =
            (s_o[0][d0 + 0] + s_o[1][d0 + 0] + s_o[2][d0 + 0] + s_o[3][d0 + 0]) * inv_l;
        const float r1 =
            (s_o[0][d0 + 1] + s_o[1][d0 + 1] + s_o[2][d0 + 1] + s_o[3][d0 + 1]) * inv_l;
        const float r2 =
            (s_o[0][d0 + 2] + s_o[1][d0 + 2] + s_o[2][d0 + 2] + s_o[3][d0 + 2]) * inv_l;
        const float r3 =
            (s_o[0][d0 + 3] + s_o[1][d0 + 3] + s_o[2][d0 + 3] + s_o[3][d0 + 3]) * inv_l;

        uint2 out_v;
        out_v.x = spec_half2_to_u32(__float22half2_rn(make_float2(r0, r1)));
        out_v.y = spec_half2_to_u32(__float22half2_rn(make_float2(r2, r3)));
        out_block[q_flat * 32 + lane] = out_v;
    }
}

__global__ __launch_bounds__(kSpecVerifyThreads)
void dflash2_swa_attn_d128_kernel(
    const uint2* __restrict__ q_block,
    const uint2* __restrict__ k_block,
    const uint2* __restrict__ v_block,
    const uint2* __restrict__ k_ring,
    const uint2* __restrict__ v_ring,
    const int32_t* __restrict__ seq_slots,
    const int32_t* __restrict__ ctx_lens,
    const float* __restrict__ sink_bias,
    uint2* __restrict__ out_block,
    int32_t batch_size,
    int32_t block_size,
    int32_t q_heads,
    int32_t kv_heads,
    int32_t window_size,
    int32_t causal,
    float softmax_scale,
    float out_scale) {
    __shared__ float s_m[kSpecVerifyWarps];
    __shared__ float s_l[kSpecVerifyWarps];
    __shared__ float s_o[kSpecVerifyWarps][128];

    const int32_t qh = static_cast<int32_t>(blockIdx.x);
    const int32_t q_idx = static_cast<int32_t>(blockIdx.y);
    const int32_t b = static_cast<int32_t>(blockIdx.z);
    if (qh >= q_heads || q_idx >= block_size || b >= batch_size) {
        return;
    }

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int32_t kvh = (qh * kv_heads) / q_heads;
    const float q_scale = softmax_scale * kSwaLog2E;

    // Load 4 Q values per lane (32 lanes * 4 = 128), pre-scaled by softmax_scale * log2(e).
    const int64_t q_row_u2 = (static_cast<int64_t>(b) * block_size + q_idx) * q_heads + qh;
    const uint2 q_raw = q_block[q_row_u2 * 32 + lane];
    const float2 qf0 = __half22float2(spec_u32_to_half2(q_raw.x));
    const float2 qf1 = __half22float2(spec_u32_to_half2(q_raw.y));
    const float q0 = qf0.x * q_scale;
    const float q1 = qf0.y * q_scale;
    const float q2 = qf1.x * q_scale;
    const float q3 = qf1.y * q_scale;

    float m_w = -1e38f;
    bool has_any = false;
    float l_w = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    // Context ring KV (matches vLLM SWA mask: (query_abs_pos - key_pos) < window_size)
    const int32_t ctx_len = (ctx_lens != nullptr) ? ctx_lens[b] : 0;
    const int32_t slot = (seq_slots != nullptr) ? seq_slots[b] : b;
    if (k_ring != nullptr && v_ring != nullptr && window_size > 0 && ctx_len > 0 && slot >= 0) {
        int32_t ctx_start = ctx_len + q_idx + 1 - window_size;
        if (ctx_start < 0) {
            ctx_start = 0;
        }
        const int64_t seq_ring_base = static_cast<int64_t>(slot) * window_size * kv_heads;
        const bool pow2_win = (window_size & (window_size - 1)) == 0;
        const int32_t win_mask = window_size - 1;
        int32_t r_pos_inc = (ctx_start + warp < ctx_len && !pow2_win)
                                ? ((ctx_start + warp) % window_size)
                                : 0;
        for (int32_t p = ctx_start + warp; p < ctx_len; p += kSpecVerifyWarps) {
            const int32_t r_pos = pow2_win ? (p & win_mask) : r_pos_inc;
            if (!pow2_win) {
                r_pos_inc += kSpecVerifyWarps;
                if (r_pos_inc >= window_size) {
                    r_pos_inc -= window_size;
                }
            }
            const int64_t kv_u2 = (seq_ring_base + static_cast<int64_t>(r_pos) * kv_heads + kvh) * 32 + lane;
            const uint2 k_raw = k_ring[kv_u2];
            const float2 kf0 = __half22float2(spec_u32_to_half2(k_raw.x));
            const float2 kf1 = __half22float2(spec_u32_to_half2(k_raw.y));
            const float dot = q0 * kf0.x + q1 * kf0.y + q2 * kf1.x + q3 * kf1.y;
            const float score = spec_warp_reduce_sum(dot);

            const float new_m = has_any ? fmaxf(m_w, score) : score;
            const float alpha = has_any ? exp2f(m_w - new_m) : 0.0f;
            const float prob = exp2f(score - new_m);
            has_any = true;
            m_w = new_m;
            l_w = l_w * alpha + prob;

            const uint2 v_raw = v_ring[kv_u2];
            const float2 vf0 = __half22float2(spec_u32_to_half2(v_raw.x));
            const float2 vf1 = __half22float2(spec_u32_to_half2(v_raw.y));
            o0 = fmaf(o0, alpha, prob * vf0.x);
            o1 = fmaf(o1, alpha, prob * vf0.y);
            o2 = fmaf(o2, alpha, prob * vf1.x);
            o3 = fmaf(o3, alpha, prob * vf1.y);
        }
    }

    // Current draft block KV (0..q_idx if causal else full bidirectional 0..block_size-1 within SWA)
    const int32_t block_start =
        (window_size > 0 && q_idx + 1 > window_size) ? (q_idx + 1 - window_size) : 0;
    int32_t block_end = (causal != 0) ? (q_idx + 1) : block_size;
    if (causal == 0 && window_size > 0 && block_end > q_idx + window_size) {
        block_end = q_idx + window_size;
    }
    const int64_t blk_seq_base = static_cast<int64_t>(b) * block_size * kv_heads;
    for (int32_t j = block_start + warp; j < block_end; j += kSpecVerifyWarps) {
        const int64_t kv_u2 = (blk_seq_base + static_cast<int64_t>(j) * kv_heads + kvh) * 32 + lane;
        const uint2 k_raw = k_block[kv_u2];
        const float2 kf0 = __half22float2(spec_u32_to_half2(k_raw.x));
        const float2 kf1 = __half22float2(spec_u32_to_half2(k_raw.y));
        const float dot = q0 * kf0.x + q1 * kf0.y + q2 * kf1.x + q3 * kf1.y;
        const float score = spec_warp_reduce_sum(dot);

        const float new_m = has_any ? fmaxf(m_w, score) : score;
        const float alpha = has_any ? exp2f(m_w - new_m) : 0.0f;
        const float prob = exp2f(score - new_m);
        has_any = true;
        m_w = new_m;
        l_w = l_w * alpha + prob;

        const uint2 v_raw = v_block[kv_u2];
        const float2 vf0 = __half22float2(spec_u32_to_half2(v_raw.x));
        const float2 vf1 = __half22float2(spec_u32_to_half2(v_raw.y));
        o0 = fmaf(o0, alpha, prob * vf0.x);
        o1 = fmaf(o1, alpha, prob * vf0.y);
        o2 = fmaf(o2, alpha, prob * vf1.x);
        o3 = fmaf(o3, alpha, prob * vf1.y);
    }

    if (lane == 0) {
        s_m[warp] = has_any ? m_w : -1e38f;
        s_l[warp] = has_any ? l_w : 0.0f;
    }
    const int d0 = lane << 2;
    s_o[warp][d0 + 0] = o0;
    s_o[warp][d0 + 1] = o1;
    s_o[warp][d0 + 2] = o2;
    s_o[warp][d0 + 3] = o3;
    __syncthreads();

    if (warp == 0) {
        float g_m = -1e38f;
        bool any_valid = false;
#pragma unroll
        for (int w = 0; w < kSpecVerifyWarps; ++w) {
            if (s_l[w] > 0.0f) {
                g_m = any_valid ? fmaxf(g_m, s_m[w]) : s_m[w];
                any_valid = true;
            }
        }
        if (sink_bias != nullptr) {
            const float sb = sink_bias[qh] * kSwaLog2E;
            g_m = any_valid ? fmaxf(g_m, sb) : sb;
            any_valid = true;
        }

        const float w0 = (s_l[0] > 0.0f) ? exp2f(s_m[0] - g_m) : 0.0f;
        const float w1 = (s_l[1] > 0.0f) ? exp2f(s_m[1] - g_m) : 0.0f;
        const float w2 = (s_l[2] > 0.0f) ? exp2f(s_m[2] - g_m) : 0.0f;
        const float w3 = (s_l[3] > 0.0f) ? exp2f(s_m[3] - g_m) : 0.0f;
        float g_l = s_l[0] * w0 + s_l[1] * w1 + s_l[2] * w2 + s_l[3] * w3;
        if (sink_bias != nullptr) {
            g_l += exp2f(sink_bias[qh] * kSwaLog2E - g_m);
        }
        const float inv_l = (g_l > 0.0f) ? (out_scale / g_l) : 0.0f;

        const float r0 = (s_o[0][d0 + 0] * w0 + s_o[1][d0 + 0] * w1 + s_o[2][d0 + 0] * w2 + s_o[3][d0 + 0] * w3) * inv_l;
        const float r1 = (s_o[0][d0 + 1] * w0 + s_o[1][d0 + 1] * w1 + s_o[2][d0 + 1] * w2 + s_o[3][d0 + 1] * w3) * inv_l;
        const float r2 = (s_o[0][d0 + 2] * w0 + s_o[1][d0 + 2] * w1 + s_o[2][d0 + 2] * w2 + s_o[3][d0 + 2] * w3) * inv_l;
        const float r3 = (s_o[0][d0 + 3] * w0 + s_o[1][d0 + 3] * w1 + s_o[2][d0 + 3] * w2 + s_o[3][d0 + 3] * w3) * inv_l;

        uint2 out_v;
        out_v.x = spec_half2_to_u32(__float22half2_rn(make_float2(r0, r1)));
        out_v.y = spec_half2_to_u32(__float22half2_rn(make_float2(r2, r3)));
        out_block[q_row_u2 * 32 + lane] = out_v;
    }
}

// General fallback SWA attention for head_dim != 128 or unaligned pointers (head_dim <= 512, 0 B LMEM).
__global__ __launch_bounds__(kBlockThreads)
void dflash2_swa_attn_general_kernel(
    const __half* __restrict__ q_block,
    const __half* __restrict__ k_block,
    const __half* __restrict__ v_block,
    const __half* __restrict__ k_ring,
    const __half* __restrict__ v_ring,
    const int32_t* __restrict__ seq_slots,
    const int32_t* __restrict__ ctx_lens,
    const float* __restrict__ sink_bias,
    __half* __restrict__ out_block,
    int32_t batch_size,
    int32_t block_size,
    int32_t q_heads,
    int32_t kv_heads,
    int32_t head_dim,
    int32_t window_size,
    int32_t causal,
    float softmax_scale,
    float out_scale) {
    __shared__ float s_warps[8];
    __shared__ float s_score;

    const int32_t qh = static_cast<int32_t>(blockIdx.x);
    const int32_t q_idx = static_cast<int32_t>(blockIdx.y);
    const int32_t b = static_cast<int32_t>(blockIdx.z);
    if (qh >= q_heads || q_idx >= block_size || b >= batch_size) {
        return;
    }

    const int tid = threadIdx.x;
    const int32_t kvh = (qh * kv_heads) / q_heads;
    const int64_t q_base = ((static_cast<int64_t>(b) * block_size + q_idx) * q_heads + qh) * head_dim;

    const int32_t d0 = tid;
    const int32_t d1 = tid + kBlockThreads;
    const float q0 = (d0 < head_dim) ? (__half2float(q_block[q_base + d0]) * softmax_scale) : 0.0f;
    const float q1 = (d1 < head_dim) ? (__half2float(q_block[q_base + d1]) * softmax_scale) : 0.0f;

    float m_cur = -1e38f;
    bool has_any = false;
    float l_cur = 0.0f;
    float o0 = 0.0f;
    float o1 = 0.0f;

    const int32_t ctx_len = (ctx_lens != nullptr) ? ctx_lens[b] : 0;
    const int32_t slot = (seq_slots != nullptr) ? seq_slots[b] : b;
    if (k_ring != nullptr && v_ring != nullptr && window_size > 0 && ctx_len > 0 && slot >= 0) {
        int32_t ctx_start = ctx_len + q_idx + 1 - window_size;
        if (ctx_start < 0) {
            ctx_start = 0;
        }
        const int64_t seq_ring_base = static_cast<int64_t>(slot) * window_size * kv_heads;
        for (int32_t p = ctx_start; p < ctx_len; ++p) {
            const int32_t r_pos = p % window_size;
            const int64_t kv_base = (seq_ring_base + static_cast<int64_t>(r_pos) * kv_heads + kvh) * head_dim;
            float partial = 0.0f;
            if (d0 < head_dim) partial += q0 * __half2float(k_ring[kv_base + d0]);
            if (d1 < head_dim) partial += q1 * __half2float(k_ring[kv_base + d1]);
            const float tot = spec_block_reduce_sum_256(partial, s_warps);
            if (tid == 0) {
                s_score = tot;
            }
            __syncthreads();

            const float score = s_score;
            const float new_m = has_any ? fmaxf(m_cur, score) : score;
            const float alpha = has_any ? expf(m_cur - new_m) : 0.0f;
            const float prob = expf(score - new_m);
            has_any = true;
            m_cur = new_m;
            l_cur = l_cur * alpha + prob;
            if (d0 < head_dim) o0 = fmaf(o0, alpha, prob * __half2float(v_ring[kv_base + d0]));
            if (d1 < head_dim) o1 = fmaf(o1, alpha, prob * __half2float(v_ring[kv_base + d1]));
        }
    }

    const int32_t block_start =
        (window_size > 0 && q_idx + 1 > window_size) ? (q_idx + 1 - window_size) : 0;
    int32_t block_end = (causal != 0) ? (q_idx + 1) : block_size;
    if (causal == 0 && window_size > 0 && block_end > q_idx + window_size) {
        block_end = q_idx + window_size;
    }
    const int64_t blk_seq_base = static_cast<int64_t>(b) * block_size * kv_heads;
    for (int32_t j = block_start; j < block_end; ++j) {
        const int64_t kv_base = (blk_seq_base + static_cast<int64_t>(j) * kv_heads + kvh) * head_dim;
        float partial = 0.0f;
        if (d0 < head_dim) partial += q0 * __half2float(k_block[kv_base + d0]);
        if (d1 < head_dim) partial += q1 * __half2float(k_block[kv_base + d1]);
        const float tot = spec_block_reduce_sum_256(partial, s_warps);
        if (tid == 0) {
            s_score = tot;
        }
        __syncthreads();

        const float score = s_score;
        const float new_m = has_any ? fmaxf(m_cur, score) : score;
        const float alpha = has_any ? expf(m_cur - new_m) : 0.0f;
        const float prob = expf(score - new_m);
        has_any = true;
        m_cur = new_m;
        l_cur = l_cur * alpha + prob;
        if (d0 < head_dim) o0 = fmaf(o0, alpha, prob * __half2float(v_block[kv_base + d0]));
        if (d1 < head_dim) o1 = fmaf(o1, alpha, prob * __half2float(v_block[kv_base + d1]));
    }

    if (sink_bias != nullptr) {
        const float sb = sink_bias[qh];
        const float new_m = has_any ? fmaxf(m_cur, sb) : sb;
        const float alpha = has_any ? expf(m_cur - new_m) : 0.0f;
        o0 *= alpha;
        o1 *= alpha;
        l_cur = l_cur * alpha + expf(sb - new_m);
    }

    const float inv_l = (l_cur > 0.0f) ? (out_scale / l_cur) : 0.0f;
    if (d0 < head_dim) {
        out_block[q_base + d0] = __float2half_rn(o0 * inv_l);
    }
    if (d1 < head_dim) {
        out_block[q_base + d1] = __float2half_rn(o1 * inv_l);
    }
}

// =========================================================================
// 10. Wave 3.3e: DFlash2-7 CandidateSelector Markov Edge Partial Scores
//     out_partial[(row * num_preds + pred) * top_k + c] =
//       sum_{r=0..rank_local-1} pred[prev, r] * hidden_proj[row, r] * succ[cand[row,c], r]
// =========================================================================
constexpr int kMaxCachedEdgeRank = 512;

__global__ __launch_bounds__(kSpecVerifyThreads)
void dflash2_candidate_edge_partial_f32_kernel(
    const int32_t* __restrict__ prev_token_ids,
    const int32_t* __restrict__ cand_ids,
    const __half* __restrict__ hidden_proj,
    const __half* __restrict__ pred_codebook,
    const __half* __restrict__ succ_codebook,
    float* __restrict__ out_partial,
    int32_t num_rows,
    int32_t num_preds,
    int32_t top_k,
    int32_t rank_local,
    int32_t vocab_size) {
    __shared__ float s_ph[kMaxCachedEdgeRank];

    const int32_t row = static_cast<int32_t>(blockIdx.x);
    const int32_t pred = static_cast<int32_t>(blockIdx.y);
    if (row >= num_rows || pred >= num_preds) {
        return;
    }

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int64_t rp_idx = static_cast<int64_t>(row) * num_preds + pred;
    const int32_t prev_id = prev_token_ids[rp_idx];
    float* out_row = out_partial + rp_idx * top_k;

    if (prev_id < 0 || prev_id >= vocab_size) {
        for (int32_t c = tid; c < top_k; c += kSpecVerifyThreads) {
            out_row[c] = 0.0f;
        }
        return;
    }

    const __half* h_row = hidden_proj + static_cast<int64_t>(row) * rank_local;
    const __half* p_row = pred_codebook + static_cast<int64_t>(prev_id) * rank_local;
    const int32_t* c_row = cand_ids + static_cast<int64_t>(row) * top_k;
    const bool use_smem = (rank_local <= kMaxCachedEdgeRank);

    if (use_smem) {
        for (int32_t r = tid; r < rank_local; r += kSpecVerifyThreads) {
            s_ph[r] = __half2float(p_row[r]) * __half2float(h_row[r]);
        }
        __syncthreads();
    }

    for (int32_t c = warp; c < top_k; c += kSpecVerifyWarps) {
        const int32_t cid = c_row[c];
        float acc = 0.0f;
        if (cid >= 0 && cid < vocab_size) {
            const __half* s_row = succ_codebook + static_cast<int64_t>(cid) * rank_local;
            if (use_smem) {
                for (int32_t r = lane; r < rank_local; r += 32) {
                    acc = fmaf(s_ph[r], __half2float(s_row[r]), acc);
                }
            } else {
                for (int32_t r = lane; r < rank_local; r += 32) {
                    const float ph = __half2float(p_row[r]) * __half2float(h_row[r]);
                    acc = fmaf(ph, __half2float(s_row[r]), acc);
                }
            }
            acc = spec_warp_reduce_sum(acc);
        }
        if (lane == 0) {
            out_row[c] = acc;
        }
    }
}

// =========================================================================
// 11. R1A-4B / #2013: SM75 BF16-Range MLP SwiGLU Encoder + TP Scale Sync (0 B LMEM)
//     Upgraded with uint4 (8x FP16) vectorized IO, BF16-compressed uint16_t SMEM
//     (16 KiB -> 8 KiB -> 4 CTAs/SM), and Split-CTA (rows <= 8, inter >= 4096) for T10 56 SMs.
// =========================================================================
constexpr int kMlpEncodeSmemCap = 4096;
constexpr int kMlpSplitThreads = 64;  // 2 warps/CTA -> 56 CTAs on T10 for rows=7..8, inter=4096
constexpr int kMlpMaxSplitRows = 8;
constexpr int kMlpMaxSplits = 64;

// Static device partial reduction workspace for Split-CTA DFlash2 MLP Encode (CUDA Graph safe, 4 KiB).
__device__ float g_mlp_enc_part_max[kMlpMaxSplitRows * kMlpMaxSplits];
__device__ float g_mlp_enc_part_sq[kMlpMaxSplitRows * kMlpMaxSplits];

__device__ __forceinline__ uint16_t f32_to_bf16_rne_bits(float value) {
    const uint32_t word = __float_as_uint(value);
    if ((word & 0x7F800000u) == 0x7F800000u && (word & 0x007FFFFFu) != 0u) {
        return static_cast<uint16_t>((word >> 16) | 0x0040u);
    }
    const uint32_t tie = (word >> 16) & 1u;
    return static_cast<uint16_t>((word + 0x7FFFu + tie) >> 16);
}

__device__ __forceinline__ float bf16_bits_to_f32(uint16_t bits) {
    return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

__device__ __forceinline__ uint16_t swiglu_bf16_rne_bits(
    float g_in,
    float u_in,
    float activation_gain,
    float& prod_out) {
    const float g = bf16_rne_f32(g_in * activation_gain);
    const float v = bf16_rne_f32(u_in * activation_gain);
    const float sig = 1.0f / (1.0f + expf(-g));
    const float gated = bf16_rne_f32(g * sig);
    const uint16_t prod_b16 = f32_to_bf16_rne_bits(gated * v);
    prod_out = bf16_bits_to_f32(prod_b16);
    return prod_b16;
}

__device__ __forceinline__ uint32_t swiglu_bf16_rne_pair(
    uint32_t g_h2_u32,
    uint32_t u_h2_u32,
    float activation_gain,
    float& local_max,
    float& local_sq) {
    const float2 g2 = __half22float2(spec_u32_to_half2(g_h2_u32));
    const float2 u2 = __half22float2(spec_u32_to_half2(u_h2_u32));
    float p0, p1;
    const uint16_t b0 = swiglu_bf16_rne_bits(g2.x, u2.x, activation_gain, p0);
    const uint16_t b1 = swiglu_bf16_rne_bits(g2.y, u2.y, activation_gain, p1);
    local_max = fmaxf(local_max, fmaxf(fabsf(p0), fabsf(p1)));
    local_sq += p0 * p0;
    local_sq += p1 * p1;
    return static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16);
}

__device__ __forceinline__ uint4 swiglu_bf16_rne_vec8(
    uint4 graw,
    uint4 uraw,
    float activation_gain,
    float& local_max,
    float& local_sq) {
    uint4 out;
    out.x = swiglu_bf16_rne_pair(graw.x, uraw.x, activation_gain, local_max, local_sq);
    out.y = swiglu_bf16_rne_pair(graw.y, uraw.y, activation_gain, local_max, local_sq);
    out.z = swiglu_bf16_rne_pair(graw.z, uraw.z, activation_gain, local_max, local_sq);
    out.w = swiglu_bf16_rne_pair(graw.w, uraw.w, activation_gain, local_max, local_sq);
    return out;
}

__device__ __forceinline__ uint32_t bf16_pair_scale_to_h2_u32(
    uint32_t b16_pair,
    float inv_row_scale) {
    const float p0 = bf16_bits_to_f32(static_cast<uint16_t>(b16_pair & 0xffffu));
    const float p1 = bf16_bits_to_f32(static_cast<uint16_t>(b16_pair >> 16));
    return spec_half2_to_u32(__float22half2_rn(make_float2(p0 * inv_row_scale, p1 * inv_row_scale)));
}

__device__ __forceinline__ uint4 bf16_vec8_scale_to_fp16_u4(uint4 pb, float inv_row_scale) {
    uint4 out;
    out.x = bf16_pair_scale_to_h2_u32(pb.x, inv_row_scale);
    out.y = bf16_pair_scale_to_h2_u32(pb.y, inv_row_scale);
    out.z = bf16_pair_scale_to_h2_u32(pb.z, inv_row_scale);
    out.w = bf16_pair_scale_to_h2_u32(pb.w, inv_row_scale);
    return out;
}

__device__ __forceinline__ float compute_mlp_row_scale(
    float total_max,
    float total_sq,
    int32_t inter_local,
    float payload_limit,
    float down_proj_l2_bound,
    float accumulation_limit) {
    float prod_l2 = sqrtf(total_sq);
    if (!isfinite(prod_l2)) {
        prod_l2 = total_max * sqrtf(static_cast<float>(inter_local));
    }
    const float req_payload = total_max / payload_limit;
    const float req_accum =
        (down_proj_l2_bound > 0.0f) ? (prod_l2 * down_proj_l2_bound / accumulation_limit) : 0.0f;
    return pow2_ceil_ge1_f32(fmaxf(req_payload, req_accum));
}

// Fast Vec8 + BF16-compressed SMEM kernel (8 KiB SMEM -> 4 CTAs/SM on SM75, 0 B LMEM/STACK).
__global__ __launch_bounds__(kBlockThreads)
void dflash2_mlp_encode_bf16_smem_vec8_kernel(
    const uint4* __restrict__ gate_up,
    uint4* __restrict__ payload_out,
    float* __restrict__ scales_out,
    int64_t num_rows,
    int32_t inter_local,
    float activation_gain,
    float payload_limit,
    float down_proj_l2_bound,
    float accumulation_limit) {
    // 512 * 16 B = 8,192 B (exact 8 KiB BF16 payload cache, halved from 16 KiB FP32).
    __shared__ uint4 s_prod_bf16[kMlpEncodeSmemCap / 8];
    __shared__ float s_warps_max[8];
    __shared__ float s_warps_sum[8];
    __shared__ float s_row_scale;

    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= num_rows) {
        return;
    }

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int32_t inter_vec8 = inter_local >> 3;
    const uint4* gate_v = gate_up + row * (static_cast<int64_t>(inter_vec8) * 2);
    const uint4* up_v = gate_v + inter_vec8;

    float local_max = 0.0f;
    float local_sq = 0.0f;
    for (int32_t v = tid; v < inter_vec8; v += kBlockThreads) {
        s_prod_bf16[v] = swiglu_bf16_rne_vec8(
            gate_v[v], up_v[v], activation_gain, local_max, local_sq);
    }

    const float w_max = spec_warp_reduce_max(local_max);
    const float w_sum = spec_warp_reduce_sum(local_sq);
    if (lane == 0) {
        s_warps_max[warp] = w_max;
        s_warps_sum[warp] = w_sum;
    }
    __syncthreads();

    if (warp == 0) {
        const float total_max = spec_warp_reduce_max((lane < 8) ? s_warps_max[lane] : 0.0f);
        const float total_sq = spec_warp_reduce_sum((lane < 8) ? s_warps_sum[lane] : 0.0f);
        if (lane == 0) {
            const float row_scale = compute_mlp_row_scale(
                total_max, total_sq, inter_local, payload_limit, down_proj_l2_bound, accumulation_limit);
            s_row_scale = row_scale;
            scales_out[row] = row_scale;
        }
    }
    __syncthreads();

    const float inv_row_scale = 1.0f / s_row_scale;
    uint4* dst_v = payload_out + row * inter_vec8;
    for (int32_t v = tid; v < inter_vec8; v += kBlockThreads) {
        dst_v[v] = bf16_vec8_scale_to_fp16_u4(s_prod_bf16[v], inv_row_scale);
    }
}

// Fast Vec8 Large-inter kernel (inter_local > 4096, rows > 8 or aliased):
// When NO_ALIAS, stages BF16 bits in payload_out during Pass 1 so expf is computed only ONCE.
template <bool NO_ALIAS>
__global__ __launch_bounds__(kBlockThreads)
void dflash2_mlp_encode_bf16_large_vec8_kernel(
    const uint4* __restrict__ gate_up,
    uint4* __restrict__ payload_out,
    float* __restrict__ scales_out,
    int64_t num_rows,
    int32_t inter_local,
    float activation_gain,
    float payload_limit,
    float down_proj_l2_bound,
    float accumulation_limit) {
    __shared__ float s_warps_max[8];
    __shared__ float s_warps_sum[8];
    __shared__ float s_row_scale;

    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= num_rows) {
        return;
    }

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int32_t inter_vec8 = inter_local >> 3;
    const uint4* gate_v = gate_up + row * (static_cast<int64_t>(inter_vec8) * 2);
    const uint4* up_v = gate_v + inter_vec8;
    uint4* dst_v = payload_out + row * inter_vec8;

    float local_max = 0.0f;
    float local_sq = 0.0f;
    for (int32_t v = tid; v < inter_vec8; v += kBlockThreads) {
        const uint4 pb = swiglu_bf16_rne_vec8(
            gate_v[v], up_v[v], activation_gain, local_max, local_sq);
        if constexpr (NO_ALIAS) {
            dst_v[v] = pb;
        }
    }

    const float w_max = spec_warp_reduce_max(local_max);
    const float w_sum = spec_warp_reduce_sum(local_sq);
    if (lane == 0) {
        s_warps_max[warp] = w_max;
        s_warps_sum[warp] = w_sum;
    }
    __syncthreads();

    if (warp == 0) {
        const float total_max = spec_warp_reduce_max((lane < 8) ? s_warps_max[lane] : 0.0f);
        const float total_sq = spec_warp_reduce_sum((lane < 8) ? s_warps_sum[lane] : 0.0f);
        if (lane == 0) {
            const float row_scale = compute_mlp_row_scale(
                total_max, total_sq, inter_local, payload_limit, down_proj_l2_bound, accumulation_limit);
            s_row_scale = row_scale;
            scales_out[row] = row_scale;
        }
    }
    __syncthreads();

    const float inv_row_scale = 1.0f / s_row_scale;
    if constexpr (NO_ALIAS) {
        for (int32_t v = tid; v < inter_vec8; v += kBlockThreads) {
            dst_v[v] = bf16_vec8_scale_to_fp16_u4(dst_v[v], inv_row_scale);
        }
    } else {
        float dummy_max = 0.0f;
        float dummy_sq = 0.0f;
        for (int32_t v = tid; v < inter_vec8; v += kBlockThreads) {
            const uint4 pb = swiglu_bf16_rne_vec8(
                gate_v[v], up_v[v], activation_gain, dummy_max, dummy_sq);
            dst_v[v] = bf16_vec8_scale_to_fp16_u4(pb, inv_row_scale);
        }
    }
}

// #2013 Split-CTA Stage 1 (rows <= 8, inter >= 4096): saturates T10 56 SMs.
// Computes BF16-RNE SwiGLU ONCE per element via uint4, stages BF16 bits in payload_out,
// writes partial (max, sq) to g_mlp_enc_part_{max,sq}. SMEM = 16 B, 0 B LMEM/STACK.
__global__ __launch_bounds__(kMlpSplitThreads)
void dflash2_mlp_encode_bf16_split_stage1_kernel(
    const uint4* __restrict__ gate_up,
    uint4* __restrict__ payload_out,
    int32_t num_rows,
    int32_t inter_vec8,
    int32_t num_splits,
    float activation_gain) {
    __shared__ float s_warps_max[2];
    __shared__ float s_warps_sum[2];

    const int32_t split_id = static_cast<int32_t>(blockIdx.x);
    const int32_t row = static_cast<int32_t>(blockIdx.y);
    if (split_id >= num_splits || row >= num_rows) {
        return;
    }

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int32_t seg_start =
        static_cast<int32_t>((static_cast<int64_t>(split_id) * inter_vec8) / num_splits);
    const int32_t seg_end =
        static_cast<int32_t>((static_cast<int64_t>(split_id + 1) * inter_vec8) / num_splits);

    const uint4* gate_v = gate_up + static_cast<int64_t>(row) * (static_cast<int64_t>(inter_vec8) * 2);
    const uint4* up_v = gate_v + inter_vec8;
    uint4* dst_v = payload_out + static_cast<int64_t>(row) * inter_vec8;

    float local_max = 0.0f;
    float local_sq = 0.0f;
    for (int32_t v = seg_start + tid; v < seg_end; v += kMlpSplitThreads) {
        dst_v[v] = swiglu_bf16_rne_vec8(
            gate_v[v], up_v[v], activation_gain, local_max, local_sq);
    }

    const float w_max = spec_warp_reduce_max(local_max);
    const float w_sum = spec_warp_reduce_sum(local_sq);
    if (lane == 0) {
        s_warps_max[warp] = w_max;
        s_warps_sum[warp] = w_sum;
    }
    __syncthreads();

    if (tid == 0) {
        const int32_t slot = row * num_splits + split_id;
        g_mlp_enc_part_max[slot] = fmaxf(s_warps_max[0], s_warps_max[1]);
        g_mlp_enc_part_sq[slot] = s_warps_sum[0] + s_warps_sum[1];
    }
}

// #2013 Split-CTA Stage 2: deterministic warp reduce of num_splits <= 64 partial stats,
// emits scales_out[row] & converts BF16 -> FP16 in-place (SMEM = 4 B, 0 B LMEM/STACK).
__global__ __launch_bounds__(kMlpSplitThreads)
void dflash2_mlp_encode_bf16_split_stage2_kernel(
    uint4* __restrict__ payload_inout,
    float* __restrict__ scales_out,
    int32_t num_rows,
    int32_t inter_local,
    int32_t num_splits,
    float payload_limit,
    float down_proj_l2_bound,
    float accumulation_limit) {
    __shared__ float s_inv_row_scale;

    const int32_t split_id = static_cast<int32_t>(blockIdx.x);
    const int32_t row = static_cast<int32_t>(blockIdx.y);
    if (split_id >= num_splits || row >= num_rows) {
        return;
    }

    const int tid = threadIdx.x;
    if (tid < 32) {
        const int32_t b0 = row * num_splits + tid;
        const bool hi = (tid + 32 < num_splits);
        const float pm = fmaxf((tid < num_splits) ? g_mlp_enc_part_max[b0] : 0.0f, hi ? g_mlp_enc_part_max[b0 + 32] : 0.0f);
        const float ps = ((tid < num_splits) ? g_mlp_enc_part_sq[b0] : 0.0f) + (hi ? g_mlp_enc_part_sq[b0 + 32] : 0.0f);
        const float total_max = spec_warp_reduce_max(pm);
        const float total_sq = spec_warp_reduce_sum(ps);
        if (tid == 0) {
            const float row_scale = compute_mlp_row_scale(
                total_max, total_sq, inter_local, payload_limit, down_proj_l2_bound, accumulation_limit);
            s_inv_row_scale = 1.0f / row_scale;
            if (split_id == 0) {
                scales_out[row] = row_scale;
            }
        }
    }
    __syncthreads();

    const float inv_row_scale = s_inv_row_scale;
    const int32_t inter_vec8 = inter_local >> 3;
    const int32_t seg_start =
        static_cast<int32_t>((static_cast<int64_t>(split_id) * inter_vec8) / num_splits);
    const int32_t seg_end =
        static_cast<int32_t>((static_cast<int64_t>(split_id + 1) * inter_vec8) / num_splits);
    uint4* dst_v = payload_inout + static_cast<int64_t>(row) * inter_vec8;

    for (int32_t v = seg_start + tid; v < seg_end; v += kMlpSplitThreads) {
        dst_v[v] = bf16_vec8_scale_to_fp16_u4(dst_v[v], inv_row_scale);
    }
}

// Scalar fallback with BF16-compressed uint16_t SMEM (8 KiB, halved from 16 KiB).
__global__ __launch_bounds__(kBlockThreads)
void dflash2_mlp_encode_bf16_smem_kernel(
    const __half* __restrict__ gate_up,
    __half* __restrict__ payload_out,
    float* __restrict__ scales_out,
    int64_t num_rows,
    int32_t inter_local,
    float activation_gain,
    float payload_limit,
    float down_proj_l2_bound,
    float accumulation_limit) {
    __shared__ uint16_t s_prod[kMlpEncodeSmemCap];
    __shared__ float s_warps_max[8];
    __shared__ float s_warps_sum[8];
    __shared__ float s_row_scale;

    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= num_rows) {
        return;
    }

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const __half* gate_ptr = gate_up + row * (static_cast<int64_t>(inter_local) * 2);
    const __half* up_ptr = gate_ptr + inter_local;

    float local_max = 0.0f;
    float local_sq = 0.0f;
    for (int32_t i = tid; i < inter_local; i += kBlockThreads) {
        float prod;
        s_prod[i] = swiglu_bf16_rne_bits(
            __half2float(gate_ptr[i]), __half2float(up_ptr[i]), activation_gain, prod);
        local_max = fmaxf(local_max, fabsf(prod));
        local_sq += prod * prod;
    }

    const float w_max = spec_warp_reduce_max(local_max);
    const float w_sum = spec_warp_reduce_sum(local_sq);
    if (lane == 0) {
        s_warps_max[warp] = w_max;
        s_warps_sum[warp] = w_sum;
    }
    __syncthreads();

    if (warp == 0) {
        const float total_max = spec_warp_reduce_max((lane < 8) ? s_warps_max[lane] : 0.0f);
        const float total_sq = spec_warp_reduce_sum((lane < 8) ? s_warps_sum[lane] : 0.0f);
        if (lane == 0) {
            const float row_scale = compute_mlp_row_scale(
                total_max, total_sq, inter_local, payload_limit, down_proj_l2_bound, accumulation_limit);
            s_row_scale = row_scale;
            scales_out[row] = row_scale;
        }
    }
    __syncthreads();

    const float inv_row_scale = 1.0f / s_row_scale;
    __half* dst = payload_out + row * inter_local;
    for (int32_t i = tid; i < inter_local; i += kBlockThreads) {
        dst[i] = __float2half_rn(bf16_bits_to_f32(s_prod[i]) * inv_row_scale);
    }
}

__global__ __launch_bounds__(kBlockThreads)
void dflash2_mlp_encode_bf16_large_kernel(
    const __half* __restrict__ gate_up,
    __half* __restrict__ payload_out,
    float* __restrict__ scales_out,
    int64_t num_rows,
    int32_t inter_local,
    float activation_gain,
    float payload_limit,
    float down_proj_l2_bound,
    float accumulation_limit) {
    __shared__ float s_warps_max[8];
    __shared__ float s_warps_sum[8];
    __shared__ float s_row_scale;

    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= num_rows) {
        return;
    }

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const __half* gate_ptr = gate_up + row * (static_cast<int64_t>(inter_local) * 2);
    const __half* up_ptr = gate_ptr + inter_local;

    float local_max = 0.0f;
    float local_sq = 0.0f;
    for (int32_t i = tid; i < inter_local; i += kBlockThreads) {
        float prod;
        (void)swiglu_bf16_rne_bits(
            __half2float(gate_ptr[i]), __half2float(up_ptr[i]), activation_gain, prod);
        local_max = fmaxf(local_max, fabsf(prod));
        local_sq += prod * prod;
    }

    const float w_max = spec_warp_reduce_max(local_max);
    const float w_sum = spec_warp_reduce_sum(local_sq);
    if (lane == 0) {
        s_warps_max[warp] = w_max;
        s_warps_sum[warp] = w_sum;
    }
    __syncthreads();

    if (warp == 0) {
        const float total_max = spec_warp_reduce_max((lane < 8) ? s_warps_max[lane] : 0.0f);
        const float total_sq = spec_warp_reduce_sum((lane < 8) ? s_warps_sum[lane] : 0.0f);
        if (lane == 0) {
            const float row_scale = compute_mlp_row_scale(
                total_max, total_sq, inter_local, payload_limit, down_proj_l2_bound, accumulation_limit);
            s_row_scale = row_scale;
            scales_out[row] = row_scale;
        }
    }
    __syncthreads();

    const float inv_row_scale = 1.0f / s_row_scale;
    __half* dst = payload_out + row * inter_local;
    for (int32_t i = tid; i < inter_local; i += kBlockThreads) {
        float prod;
        (void)swiglu_bf16_rne_bits(
            __half2float(gate_ptr[i]), __half2float(up_ptr[i]), activation_gain, prod);
        dst[i] = __float2half_rn(prod * inv_row_scale);
    }
}

__global__ __launch_bounds__(kBlockThreads)
void dflash2_mlp_sync_scales_vec8_kernel(
    uint4* __restrict__ payload_inout,
    const float* local_scales,
    const float* __restrict__ gathered_scales,
    float* shared_scales_out,
    int64_t num_rows,
    int32_t inter_vec8,
    int32_t world_size) {
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= num_rows) {
        return;
    }

    const float local_s = local_scales[row];
    const float* g_row = gathered_scales + row * world_size;
    float shared = local_s;
    for (int32_t p = 0; p < world_size; ++p) {
        shared = fmaxf(shared, g_row[p]);
    }
    __syncthreads();
    if (blockIdx.y == 0 && threadIdx.x == 0) {
        shared_scales_out[row] = shared;
    }

    const float ratio = (shared > 0.0f) ? __half2float(__float2half_rn(local_s / shared)) : 1.0f;
    if (ratio == 1.0f) {
        return;
    }

    const int32_t col_start = static_cast<int32_t>(blockIdx.y) * kBlockThreads + threadIdx.x;
    const int32_t col_step = static_cast<int32_t>(gridDim.y) * kBlockThreads;
    uint4* dst_row = payload_inout + row * inter_vec8;
    for (int32_t i = col_start; i < inter_vec8; i += col_step) {
        const uint4 raw = dst_row[i];
        const float2 f0 = __half22float2(spec_u32_to_half2(raw.x));
        const float2 f1 = __half22float2(spec_u32_to_half2(raw.y));
        const float2 f2 = __half22float2(spec_u32_to_half2(raw.z));
        const float2 f3 = __half22float2(spec_u32_to_half2(raw.w));
        uint4 out_v;
        out_v.x = spec_half2_to_u32(__float22half2_rn(make_float2(f0.x * ratio, f0.y * ratio)));
        out_v.y = spec_half2_to_u32(__float22half2_rn(make_float2(f1.x * ratio, f1.y * ratio)));
        out_v.z = spec_half2_to_u32(__float22half2_rn(make_float2(f2.x * ratio, f2.y * ratio)));
        out_v.w = spec_half2_to_u32(__float22half2_rn(make_float2(f3.x * ratio, f3.y * ratio)));
        dst_row[i] = out_v;
    }
}

__global__ __launch_bounds__(kBlockThreads)
void dflash2_mlp_sync_scales_scalar_kernel(
    __half* __restrict__ payload_inout,
    const float* local_scales,
    const float* __restrict__ gathered_scales,
    float* shared_scales_out,
    int64_t num_rows,
    int32_t inter_local,
    int32_t world_size) {
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= num_rows) {
        return;
    }

    const float local_s = local_scales[row];
    const float* g_row = gathered_scales + row * world_size;
    float shared = local_s;
    for (int32_t p = 0; p < world_size; ++p) {
        shared = fmaxf(shared, g_row[p]);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        shared_scales_out[row] = shared;
    }

    const float ratio = (shared > 0.0f) ? __half2float(__float2half_rn(local_s / shared)) : 1.0f;
    if (ratio == 1.0f) {
        return;
    }

    __half* dst_row = payload_inout + row * inter_local;
    for (int32_t i = threadIdx.x; i < inter_local; i += kBlockThreads) {
        dst_row[i] = __float2half_rn(__half2float(dst_row[i]) * ratio);
    }
}

// =========================================================================
// 12. R1A-4B: Single-Launch Batched All-Edges Candidate Selector Kernel
//     Computes step 0 (anchor -> cand[0]) AND steps 1..K-1 (cand[s-1] -> cand[s])
//     in 1 launch -> 1 D2H -> 1 sync -> 1 tp_sync.sum_f32_slice (0 B LMEM).
// =========================================================================
__global__ __launch_bounds__(kSpecVerifyThreads)
void dflash2_all_edges_partial_f32_kernel(
    const int32_t* __restrict__ anchor_ids,
    const int32_t* __restrict__ cand_ids,
    const __half* __restrict__ hidden_proj,
    const __half* __restrict__ pred_codebook,
    const __half* __restrict__ succ_codebook,
    float* __restrict__ out_partial,
    int32_t batch_size,
    int32_t num_steps,
    int32_t top_k,
    int32_t rank_local,
    int32_t vocab_size) {
    __shared__ float s_ph[kMaxCachedEdgeRank];

    const int32_t rows_per_seq = 1 + (num_steps - 1) * top_k;
    const int32_t row_in_seq = static_cast<int32_t>(blockIdx.x);
    const int32_t b = static_cast<int32_t>(blockIdx.y);
    if (row_in_seq >= rows_per_seq || b >= batch_size) {
        return;
    }

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    int32_t step;
    int32_t prev_id;
    if (row_in_seq == 0) {
        step = 0;
        prev_id = anchor_ids[b];
    } else {
        const int32_t idx = row_in_seq - 1;
        step = 1 + (idx / top_k);
        const int32_t pred_c = idx % top_k;
        const int64_t prev_cand_idx =
            (static_cast<int64_t>(b) * num_steps + (step - 1)) * top_k + pred_c;
        prev_id = cand_ids[prev_cand_idx];
    }

    float* out_row =
        out_partial + (static_cast<int64_t>(b) * rows_per_seq + row_in_seq) * top_k;
    if (prev_id < 0 || prev_id >= vocab_size) {
        for (int32_t c = tid; c < top_k; c += kSpecVerifyThreads) {
            out_row[c] = 0.0f;
        }
        return;
    }

    const int64_t step_row = static_cast<int64_t>(b) * num_steps + step;
    const __half* h_row = hidden_proj + step_row * rank_local;
    const __half* p_row = pred_codebook + static_cast<int64_t>(prev_id) * rank_local;
    const int32_t* c_row = cand_ids + step_row * top_k;
    const bool use_smem = (rank_local <= kMaxCachedEdgeRank);

    if (use_smem) {
        for (int32_t r = tid; r < rank_local; r += kSpecVerifyThreads) {
            s_ph[r] = __half2float(p_row[r]) * __half2float(h_row[r]);
        }
        __syncthreads();
    }

    for (int32_t c = warp; c < top_k; c += kSpecVerifyWarps) {
        const int32_t cid = c_row[c];
        float acc = 0.0f;
        if (cid >= 0 && cid < vocab_size) {
            const __half* s_row = succ_codebook + static_cast<int64_t>(cid) * rank_local;
            if (use_smem) {
                for (int32_t r = lane; r < rank_local; r += 32) {
                    acc = fmaf(s_ph[r], __half2float(s_row[r]), acc);
                }
            } else {
                for (int32_t r = lane; r < rank_local; r += 32) {
                    const float ph = __half2float(p_row[r]) * __half2float(h_row[r]);
                    acc = fmaf(ph, __half2float(s_row[r]), acc);
                }
            }
            acc = spec_warp_reduce_sum(acc);
        }
        if (lane == 0) {
            out_row[c] = acc;
        }
    }
}

template <bool BF16_RNE>
static Sm75Status launch_dflash2_residual_rmsnorm_f32(
    const void* x,
    const float* residual_in,
    const void* weight,
    void* out_f16,
    float* residual_out,
    int64_t num_rows,
    int32_t hidden_size,
    float eps,
    int32_t x_is_fp32,
    float x_scale,
    Sm75Stream stream) {
    if (!x || !weight || !out_f16 || num_rows < 0 || hidden_size <= 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (num_rows == 0) {
        return SM75_OK;
    }

    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    const bool can_singlepass =
        ((hidden_size % 8) == 0) &&
        (hidden_size <= kBlockThreads * 8) &&
        is_aligned_16(weight) &&
        is_aligned_16(out_f16) &&
        (x_is_fp32 != 0 || is_aligned_16(x));

    if (can_singlepass) {
        if (x_is_fp32 != 0) {
            dflash2_residual_rmsnorm_f32_singlepass_kernel<true, BF16_RNE><<<
                static_cast<unsigned int>(num_rows), kBlockThreads, 0, cu_stream>>>(
                x,
                residual_in,
                static_cast<const uint4*>(weight),
                static_cast<uint4*>(out_f16),
                residual_out,
                num_rows,
                hidden_size,
                eps,
                x_scale);
        } else {
            dflash2_residual_rmsnorm_f32_singlepass_kernel<false, BF16_RNE><<<
                static_cast<unsigned int>(num_rows), kBlockThreads, 0, cu_stream>>>(
                x,
                residual_in,
                static_cast<const uint4*>(weight),
                static_cast<uint4*>(out_f16),
                residual_out,
                num_rows,
                hidden_size,
                eps,
                x_scale);
        }
    } else {
        if (x_is_fp32 != 0) {
            dflash2_residual_rmsnorm_f32_general_kernel<true, BF16_RNE><<<
                static_cast<unsigned int>(num_rows), kBlockThreads, 0, cu_stream>>>(
                x,
                residual_in,
                static_cast<const __half*>(weight),
                static_cast<__half*>(out_f16),
                residual_out,
                num_rows,
                hidden_size,
                eps,
                x_scale);
        } else {
            dflash2_residual_rmsnorm_f32_general_kernel<false, BF16_RNE><<<
                static_cast<unsigned int>(num_rows), kBlockThreads, 0, cu_stream>>>(
                x,
                residual_in,
                static_cast<const __half*>(weight),
                static_cast<__half*>(out_f16),
                residual_out,
                num_rows,
                hidden_size,
                eps,
                x_scale);
        }
    }
    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}

}  // namespace

extern "C" Sm75Status sm75_gdn_causal_conv1d_fp16(
    const void* x_in, const void* weight, const void* bias,
    void* conv_state, const int32_t* state_indices, void* y_out,
    int32_t num_tokens, int32_t channels, int32_t kernel_size,
    int32_t silu_activation, int32_t is_prefill, const int32_t* cu_seqlens,
    Sm75Stream stream) {
    if (!x_in || !weight || !y_out || num_tokens < 0 || channels <= 0 ||
        kernel_size <= 0 || kernel_size > kMaxConvKernel) {
        return SM75_ERR_INVALID_ARG;
    }
    if (num_tokens == 0) {
        return SM75_OK;
    }

    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    const dim3 grid(static_cast<unsigned int>(num_tokens),
                    static_cast<unsigned int>((channels + kBlockThreads - 1) / kBlockThreads));

    if (!is_prefill) {
        if (kernel_size == 4) {
            if (silu_activation) {
                gdn_causal_conv1d_decode_k4_kernel<true><<<grid, kBlockThreads, 0, cu_stream>>>(
                    static_cast<const __half*>(x_in),
                    static_cast<const __half*>(weight),
                    static_cast<const __half*>(bias),
                    static_cast<__half*>(conv_state),
                    state_indices,
                    static_cast<__half*>(y_out),
                    num_tokens,
                    channels);
            } else {
                gdn_causal_conv1d_decode_k4_kernel<false><<<grid, kBlockThreads, 0, cu_stream>>>(
                    static_cast<const __half*>(x_in),
                    static_cast<const __half*>(weight),
                    static_cast<const __half*>(bias),
                    static_cast<__half*>(conv_state),
                    state_indices,
                    static_cast<__half*>(y_out),
                    num_tokens,
                    channels);
            }
        } else {
            if (silu_activation) {
                gdn_causal_conv1d_decode_gen_kernel<true><<<grid, kBlockThreads, 0, cu_stream>>>(
                    static_cast<const __half*>(x_in),
                    static_cast<const __half*>(weight),
                    static_cast<const __half*>(bias),
                    static_cast<__half*>(conv_state),
                    state_indices,
                    static_cast<__half*>(y_out),
                    num_tokens,
                    channels,
                    kernel_size);
            } else {
                gdn_causal_conv1d_decode_gen_kernel<false><<<grid, kBlockThreads, 0, cu_stream>>>(
                    static_cast<const __half*>(x_in),
                    static_cast<const __half*>(weight),
                    static_cast<const __half*>(bias),
                    static_cast<__half*>(conv_state),
                    state_indices,
                    static_cast<__half*>(y_out),
                    num_tokens,
                    channels,
                    kernel_size);
            }
        }
        return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
    }

    if (kernel_size == 4) {
        if (silu_activation) {
            gdn_causal_conv1d_prefill_fwd_kernel<true, 4><<<grid, kBlockThreads, 0, cu_stream>>>(
                static_cast<const __half*>(x_in),
                static_cast<const __half*>(weight),
                static_cast<const __half*>(bias),
                static_cast<const __half*>(conv_state),
                state_indices,
                cu_seqlens,
                static_cast<__half*>(y_out),
                num_tokens,
                channels,
                4);
        } else {
            gdn_causal_conv1d_prefill_fwd_kernel<false, 4><<<grid, kBlockThreads, 0, cu_stream>>>(
                static_cast<const __half*>(x_in),
                static_cast<const __half*>(weight),
                static_cast<const __half*>(bias),
                static_cast<const __half*>(conv_state),
                state_indices,
                cu_seqlens,
                static_cast<__half*>(y_out),
                num_tokens,
                channels,
                4);
        }
    } else {
        if (silu_activation) {
            gdn_causal_conv1d_prefill_fwd_kernel<true, 0><<<grid, kBlockThreads, 0, cu_stream>>>(
                static_cast<const __half*>(x_in),
                static_cast<const __half*>(weight),
                static_cast<const __half*>(bias),
                static_cast<const __half*>(conv_state),
                state_indices,
                cu_seqlens,
                static_cast<__half*>(y_out),
                num_tokens,
                channels,
                kernel_size);
        } else {
            gdn_causal_conv1d_prefill_fwd_kernel<false, 0><<<grid, kBlockThreads, 0, cu_stream>>>(
                static_cast<const __half*>(x_in),
                static_cast<const __half*>(weight),
                static_cast<const __half*>(bias),
                static_cast<const __half*>(conv_state),
                state_indices,
                cu_seqlens,
                static_cast<__half*>(y_out),
                num_tokens,
                channels,
                kernel_size);
        }
    }
    if (cudaGetLastError() != cudaSuccess) {
        return SM75_ERR_CUDA;
    }

    const int32_t state_len = kernel_size - 1;
    if (conv_state != nullptr && state_len > 0) {
        gdn_causal_conv1d_prefill_state_update_kernel<<<grid, kBlockThreads, 0, cu_stream>>>(
            static_cast<const __half*>(x_in),
            static_cast<__half*>(conv_state),
            state_indices,
            cu_seqlens,
            num_tokens,
            channels,
            state_len);
        if (cudaGetLastError() != cudaSuccess) {
            return SM75_ERR_CUDA;
        }
    }
    return SM75_OK;
}

extern "C" Sm75Status sm75_gdn_fused_sigmoid_gating(
    const void* a_in, const void* b_in, const float* a_log, const float* dt_bias,
    float* g_out, float* beta_out, int64_t num_tokens, int32_t v_heads,
    Sm75Stream stream) {
    if (!a_in || !b_in || !a_log || !g_out || !beta_out || num_tokens < 0 || v_heads <= 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (num_tokens == 0) {
        return SM75_OK;
    }

    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    const int64_t total_elems = num_tokens * static_cast<int64_t>(v_heads);
    const int64_t raw_blocks = (total_elems + kBlockThreads - 1) / kBlockThreads;
    const unsigned int grid_x = static_cast<unsigned int>(raw_blocks < 65535 ? raw_blocks : 65535);
    gdn_fused_sigmoid_gating_kernel<<<grid_x, kBlockThreads, 0, cu_stream>>>(
        static_cast<const __half*>(a_in),
        static_cast<const __half*>(b_in),
        a_log,
        dt_bias,
        g_out,
        beta_out,
        total_elems,
        v_heads);
    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_gdn_state_rollback(
    const void* src_conv_state, void* dst_conv_state,
    const float* src_ssm_state, float* dst_ssm_state,
    const int32_t* src_slots, const int32_t* dst_slots,
    int32_t num_seqs, int32_t conv_elems_per_slot, int32_t ssm_elems_per_slot,
    Sm75Stream stream) {
    if (!src_slots || !dst_slots || num_seqs < 0 ||
        conv_elems_per_slot < 0 || ssm_elems_per_slot < 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (num_seqs == 0 || (conv_elems_per_slot == 0 && ssm_elems_per_slot == 0)) {
        return SM75_OK;
    }
    const bool do_conv = (src_conv_state != nullptr && dst_conv_state != nullptr && conv_elems_per_slot > 0);
    const bool do_ssm = (src_ssm_state != nullptr && dst_ssm_state != nullptr && ssm_elems_per_slot > 0);
    if (!do_conv && !do_ssm) {
        return SM75_OK;
    }

    const bool conv_vec8 = do_conv && ((conv_elems_per_slot % 8) == 0) &&
                           is_aligned_16(src_conv_state) && is_aligned_16(dst_conv_state);
    const bool ssm_vec4 = do_ssm && ((ssm_elems_per_slot % 4) == 0) &&
                          is_aligned_16(src_ssm_state) && is_aligned_16(dst_ssm_state);

    const int32_t conv_work = do_conv ? (conv_vec8 ? (conv_elems_per_slot >> 3) : conv_elems_per_slot) : 0;
    const int32_t ssm_work = do_ssm ? (ssm_vec4 ? (ssm_elems_per_slot >> 2) : ssm_elems_per_slot) : 0;
    const int32_t max_work = (conv_work > ssm_work) ? conv_work : ssm_work;
    int32_t blocks_per_seq = (max_work + kBlockThreads - 1) / kBlockThreads;
    if (blocks_per_seq < 1) {
        blocks_per_seq = 1;
    } else if (blocks_per_seq > 128) {
        blocks_per_seq = 128;
    }

    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    const dim3 grid(static_cast<unsigned int>(blocks_per_seq), static_cast<unsigned int>(num_seqs));
    gdn_state_rollback_kernel<<<grid, kBlockThreads, 0, cu_stream>>>(
        static_cast<const uint16_t*>(src_conv_state),
        static_cast<uint16_t*>(dst_conv_state),
        src_ssm_state,
        dst_ssm_state,
        src_slots,
        dst_slots,
        num_seqs,
        conv_elems_per_slot,
        ssm_elems_per_slot,
        conv_vec8,
        ssm_vec4);
    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_dflash2_grouped_conv_fp16(
    const void* x_in, const void* weight, void* y_out,
    int32_t batch_size, int32_t block_size, int32_t hidden_size,
    int32_t kernel_size, int32_t group_size, Sm75Stream stream) {
    if (!x_in || !weight || !y_out || batch_size < 0 || block_size <= 0 ||
        hidden_size <= 0 || kernel_size <= 0 || group_size <= 0 ||
        (hidden_size % group_size) != 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (batch_size == 0) {
        return SM75_OK;
    }

    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    const int32_t total_rows = batch_size * block_size;
    if (kernel_size == 2 && (hidden_size % 2) == 0 && (group_size % 2) == 0 &&
        is_aligned_4(x_in) && is_aligned_4(y_out)) {
        const int32_t hidden_half2 = hidden_size / 2;
        const dim3 grid(static_cast<unsigned int>(total_rows),
                        static_cast<unsigned int>((hidden_half2 + kBlockThreads - 1) / kBlockThreads));
        dflash2_grouped_conv_k2_half2_kernel<<<grid, kBlockThreads, 0, cu_stream>>>(
            static_cast<const __half2*>(x_in),
            static_cast<const __half*>(weight),
            static_cast<__half2*>(y_out),
            batch_size,
            block_size,
            hidden_half2,
            group_size / 2);
    } else {
        const dim3 grid(static_cast<unsigned int>(total_rows),
                        static_cast<unsigned int>((hidden_size + kBlockThreads - 1) / kBlockThreads));
        dflash2_grouped_conv_general_kernel<<<grid, kBlockThreads, 0, cu_stream>>>(
            static_cast<const __half*>(x_in),
            static_cast<const __half*>(weight),
            static_cast<__half*>(y_out),
            batch_size,
            block_size,
            hidden_size,
            kernel_size,
            group_size);
    }
    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}

// =========================================================================
// Extern "C" Section 11 Entry Points (Waves 3.1 & 3.3)
// =========================================================================

extern "C" Sm75Status sm75_gdn_spec_verify_fp16(
    const void* q,
    const void* k,
    const void* v,
    const float* gate,
    const float* beta,
    float* ssm_state,
    void* output,
    const int32_t* seq_state_indices,
    const int32_t* prev_accepted_slots,
    const int32_t* cu_seqlens,
    int32_t num_seqs,
    int32_t tokens_per_seq,
    int32_t max_spec_slots,
    int32_t q_heads,
    int32_t v_heads,
    float scale,
    Sm75Stream stream) {
    if (!q || !k || !v || !gate || !beta || !ssm_state || !output ||
        num_seqs < 0 || max_spec_slots <= 0 || q_heads <= 0 || v_heads <= 0 ||
        (v_heads % q_heads) != 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (cu_seqlens == nullptr && tokens_per_seq < 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (num_seqs == 0 || (cu_seqlens == nullptr && tokens_per_seq == 0)) {
        return SM75_OK;
    }

    const float eff_scale = (scale == 0.0f) ? 0.08838834764831845f : scale;
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    const dim3 grid(static_cast<unsigned int>(v_heads),
                    static_cast<unsigned int>(num_seqs),
                    8u);
    if (is_aligned_16(ssm_state)) {
        gdn_spec_verify_fp16_kernel<true><<<grid, kSpecVerifyThreads, 0, cu_stream>>>(
            static_cast<const __half*>(q),
            static_cast<const __half*>(k),
            static_cast<const __half*>(v),
            gate,
            beta,
            ssm_state,
            static_cast<__half*>(output),
            seq_state_indices,
            prev_accepted_slots,
            cu_seqlens,
            num_seqs,
            tokens_per_seq,
            max_spec_slots,
            q_heads,
            v_heads,
            eff_scale);
    } else {
        gdn_spec_verify_fp16_kernel<false><<<grid, kSpecVerifyThreads, 0, cu_stream>>>(
            static_cast<const __half*>(q),
            static_cast<const __half*>(k),
            static_cast<const __half*>(v),
            gate,
            beta,
            ssm_state,
            static_cast<__half*>(output),
            seq_state_indices,
            prev_accepted_slots,
            cu_seqlens,
            num_seqs,
            tokens_per_seq,
            max_spec_slots,
            q_heads,
            v_heads,
            eff_scale);
    }
    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_dflash2_dynamic_grouped_conv_scaled_fp16(
    const void* x_in,
    const void* base,
    const void* delta,
    const float* x_row_scales,
    void* y_out,
    int32_t num_rows,
    int32_t block_size,
    int32_t hidden_size,
    int32_t taps,
    int32_t group_size,
    int32_t delta_row_stride,
    int32_t output_fp32,
    float in_scale,
    float out_scale,
    Sm75Stream stream) {
    if (!x_in || !base || !delta || !y_out ||
        num_rows < 0 || block_size <= 0 || hidden_size <= 0 ||
        taps <= 0 || group_size <= 0 || (hidden_size % group_size) != 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (num_rows == 0) {
        return SM75_OK;
    }

    const int32_t num_groups = hidden_size / group_size;
    const int32_t eff_stride = (delta_row_stride > 0) ? delta_row_stride : (taps * num_groups);
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    const dim3 grid(static_cast<unsigned int>(num_rows),
                    static_cast<unsigned int>((hidden_size + kBlockThreads - 1) / kBlockThreads));
    if (output_fp32 != 0) {
        dflash2_dynamic_grouped_conv_kernel<true><<<grid, kBlockThreads, 0, cu_stream>>>(
            static_cast<const __half*>(x_in),
            static_cast<const __half*>(base),
            static_cast<const __half*>(delta),
            x_row_scales,
            y_out,
            num_rows,
            block_size,
            hidden_size,
            taps,
            group_size,
            num_groups,
            eff_stride,
            in_scale,
            out_scale);
    } else {
        dflash2_dynamic_grouped_conv_kernel<false><<<grid, kBlockThreads, 0, cu_stream>>>(
            static_cast<const __half*>(x_in),
            static_cast<const __half*>(base),
            static_cast<const __half*>(delta),
            x_row_scales,
            y_out,
            num_rows,
            block_size,
            hidden_size,
            taps,
            group_size,
            num_groups,
            eff_stride,
            in_scale,
            out_scale);
    }
    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_dflash2_dynamic_grouped_conv_fp16(
    const void* x_in,
    const void* base,
    const void* delta,
    void* y_out,
    int32_t num_rows,
    int32_t block_size,
    int32_t hidden_size,
    int32_t taps,
    int32_t group_size,
    int32_t output_fp32,
    Sm75Stream stream) {
    return sm75_dflash2_dynamic_grouped_conv_scaled_fp16(
        x_in,
        base,
        delta,
        nullptr,
        y_out,
        num_rows,
        block_size,
        hidden_size,
        taps,
        group_size,
        0,
        output_fp32,
        1.0f,
        1.0f,
        stream);
}

extern "C" Sm75Status sm75_dflash2_residual_rmsnorm_f32(
    const void* x,
    const float* residual_in,
    const void* weight,
    void* out_f16,
    float* residual_out,
    int64_t num_rows,
    int32_t hidden_size,
    float eps,
    int32_t x_is_fp32,
    float x_scale,
    Sm75Stream stream) {
    return launch_dflash2_residual_rmsnorm_f32<false>(
        x, residual_in, weight, out_f16, residual_out, num_rows, hidden_size, eps, x_is_fp32, x_scale, stream);
}

extern "C" Sm75Status sm75_dflash2_residual_rmsnorm_bf16_f32(
    const void* x,
    const float* residual_in,
    const void* weight,
    void* out_f16,
    float* residual_out,
    int64_t num_rows,
    int32_t hidden_size,
    float eps,
    int32_t x_is_fp32,
    float x_scale,
    Sm75Stream stream) {
    return launch_dflash2_residual_rmsnorm_f32<true>(
        x, residual_in, weight, out_f16, residual_out, num_rows, hidden_size, eps, x_is_fp32, x_scale, stream);
}

extern "C" Sm75Status sm75_dflash2_kv_ring_store_fp16(
    const void* k_in,
    const void* v_in,
    const int32_t* ring_slots,
    void* k_ring,
    void* v_ring,
    int32_t num_tokens,
    int32_t kv_heads,
    int32_t head_dim,
    Sm75Stream stream) {
    if (!k_in || !v_in || !ring_slots || !k_ring || !v_ring ||
        num_tokens < 0 || kv_heads <= 0 || head_dim <= 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (num_tokens == 0) {
        return SM75_OK;
    }

    const int32_t row_elems = kv_heads * head_dim;
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    if ((row_elems % 8) == 0 &&
        is_aligned_16(k_in) && is_aligned_16(v_in) &&
        is_aligned_16(k_ring) && is_aligned_16(v_ring)) {
        const int32_t row_vec8 = row_elems >> 3;
        const dim3 grid(static_cast<unsigned int>(num_tokens),
                        static_cast<unsigned int>((row_vec8 + kBlockThreads - 1) / kBlockThreads));
        dflash2_kv_ring_store_vec8_kernel<<<grid, kBlockThreads, 0, cu_stream>>>(
            static_cast<const uint4*>(k_in),
            static_cast<const uint4*>(v_in),
            ring_slots,
            static_cast<uint4*>(k_ring),
            static_cast<uint4*>(v_ring),
            num_tokens,
            row_vec8);
    } else {
        const dim3 grid(static_cast<unsigned int>(num_tokens),
                        static_cast<unsigned int>((row_elems + kBlockThreads - 1) / kBlockThreads));
        dflash2_kv_ring_store_scalar_kernel<<<grid, kBlockThreads, 0, cu_stream>>>(
            static_cast<const __half*>(k_in),
            static_cast<const __half*>(v_in),
            ring_slots,
            static_cast<__half*>(k_ring),
            static_cast<__half*>(v_ring),
            num_tokens,
            row_elems);
    }
    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_dflash2_swa_attn_scaled_fp16(
    const void* q_block,
    const void* k_block,
    const void* v_block,
    const void* k_ring,
    const void* v_ring,
    const int32_t* seq_slots,
    const int32_t* ctx_lens,
    const float* sink_bias,
    void* out_block,
    int32_t batch_size,
    int32_t block_size,
    int32_t q_heads,
    int32_t kv_heads,
    int32_t head_dim,
    int32_t window_size,
    int32_t causal,
    float softmax_scale,
    float out_scale,
    Sm75Stream stream) {
    if (!q_block || !k_block || !v_block || !out_block ||
        batch_size < 0 || block_size <= 0 || q_heads <= 0 || kv_heads <= 0 ||
        (q_heads % kv_heads) != 0 || head_dim <= 0 || head_dim > 512 || window_size < 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (batch_size == 0) {
        return SM75_OK;
    }

    const float eff_scale = (softmax_scale == 0.0f)
                                ? (1.0f / sqrtf(static_cast<float>(head_dim)))
                                : softmax_scale;
    const float eff_out_scale = (out_scale == 0.0f) ? 1.0f : out_scale;
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    const dim3 grid(static_cast<unsigned int>(q_heads),
                    static_cast<unsigned int>(block_size),
                    static_cast<unsigned int>(batch_size));

    const bool use_d128 =
        (head_dim == 128) &&
        ((reinterpret_cast<uintptr_t>(q_block) & 7u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(k_block) & 7u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(v_block) & 7u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(out_block) & 7u) == 0u) &&
        (k_ring == nullptr || ((reinterpret_cast<uintptr_t>(k_ring) & 7u) == 0u)) &&
        (v_ring == nullptr || ((reinterpret_cast<uintptr_t>(v_ring) & 7u) == 0u));

    const int64_t total_q_64 =
        static_cast<int64_t>(batch_size) * static_cast<int64_t>(block_size) *
        static_cast<int64_t>(q_heads);
    const bool use_swa_splitk =
        use_d128 &&
        (block_size <= 8) &&
        (k_ring != nullptr && v_ring != nullptr && ctx_lens != nullptr && window_size >= 32) &&
        (total_q_64 > 0 && total_q_64 <= kSwaMaxSplitQSlots);

    if (use_swa_splitk) {
        const int32_t total_q = static_cast<int32_t>(total_q_64);
        const int32_t gqa_ratio = q_heads / kv_heads;
        const int32_t m_q = gqa_ratio * block_size;
        const int32_t q_chunks = (m_q + 31) / 32;
        const int32_t kv_q_groups = batch_size * kv_heads * q_chunks;

        int32_t max_splits = kSwaMaxSplitQSlots / total_q;
        if (max_splits > kSwaMaxSplits) {
            max_splits = kSwaMaxSplits;
        }
        const int32_t max_win_tiles = (window_size + 15) / 16;
        if (max_splits > max_win_tiles) {
            max_splits = max_win_tiles;
        }
        const int32_t sm_count = resolve_sm_count_cached(cu_stream);
        int32_t num_splits = (sm_count + kv_q_groups - 1) / kv_q_groups;
        if (num_splits > max_splits) {
            num_splits = max_splits;
        }
        if (num_splits < 1) {
            num_splits = 1;
        }

        const dim3 split_grid(static_cast<unsigned int>(num_splits),
                              static_cast<unsigned int>(q_chunks),
                              static_cast<unsigned int>(batch_size * kv_heads));
        const float score_scale_log2 = eff_scale * kSwaLog2E;
        const bool pow2_window = (window_size & (window_size - 1)) == 0;
        if (pow2_window) {
            dflash2_swa_splitk_d128_kernel<true><<<split_grid, kBlockThreads, 0, cu_stream>>>(
                static_cast<const uint2*>(q_block),
                static_cast<const uint2*>(k_block),
                static_cast<const uint2*>(v_block),
                static_cast<const uint2*>(k_ring),
                static_cast<const uint2*>(v_ring),
                seq_slots,
                ctx_lens,
                batch_size,
                block_size,
                q_heads,
                kv_heads,
                window_size,
                causal,
                num_splits,
                score_scale_log2);
        } else {
            dflash2_swa_splitk_d128_kernel<false><<<split_grid, kBlockThreads, 0, cu_stream>>>(
                static_cast<const uint2*>(q_block),
                static_cast<const uint2*>(k_block),
                static_cast<const uint2*>(v_block),
                static_cast<const uint2*>(k_ring),
                static_cast<const uint2*>(v_ring),
                seq_slots,
                ctx_lens,
                batch_size,
                block_size,
                q_heads,
                kv_heads,
                window_size,
                causal,
                num_splits,
                score_scale_log2);
        }
        if (cudaGetLastError() != cudaSuccess) {
            return SM75_ERR_CUDA;
        }
        dflash2_swa_merge_d128_kernel<<<grid, kSpecVerifyThreads, 0, cu_stream>>>(
            sink_bias,
            static_cast<uint2*>(out_block),
            batch_size,
            block_size,
            q_heads,
            num_splits,
            eff_out_scale);
    } else if (use_d128) {
        dflash2_swa_attn_d128_kernel<<<grid, kSpecVerifyThreads, 0, cu_stream>>>(
            static_cast<const uint2*>(q_block),
            static_cast<const uint2*>(k_block),
            static_cast<const uint2*>(v_block),
            static_cast<const uint2*>(k_ring),
            static_cast<const uint2*>(v_ring),
            seq_slots,
            ctx_lens,
            sink_bias,
            static_cast<uint2*>(out_block),
            batch_size,
            block_size,
            q_heads,
            kv_heads,
            window_size,
            causal,
            eff_scale,
            eff_out_scale);
    } else {
        dflash2_swa_attn_general_kernel<<<grid, kBlockThreads, 0, cu_stream>>>(
            static_cast<const __half*>(q_block),
            static_cast<const __half*>(k_block),
            static_cast<const __half*>(v_block),
            static_cast<const __half*>(k_ring),
            static_cast<const __half*>(v_ring),
            seq_slots,
            ctx_lens,
            sink_bias,
            static_cast<__half*>(out_block),
            batch_size,
            block_size,
            q_heads,
            kv_heads,
            head_dim,
            window_size,
            causal,
            eff_scale,
            eff_out_scale);
    }
    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_dflash2_swa_attn_fp16(
    const void* q_block,
    const void* k_block,
    const void* v_block,
    const void* k_ring,
    const void* v_ring,
    const int32_t* seq_slots,
    const int32_t* ctx_lens,
    const float* sink_bias,
    void* out_block,
    int32_t batch_size,
    int32_t block_size,
    int32_t q_heads,
    int32_t kv_heads,
    int32_t head_dim,
    int32_t window_size,
    int32_t causal,
    float softmax_scale,
    Sm75Stream stream) {
    return sm75_dflash2_swa_attn_scaled_fp16(
        q_block,
        k_block,
        v_block,
        k_ring,
        v_ring,
        seq_slots,
        ctx_lens,
        sink_bias,
        out_block,
        batch_size,
        block_size,
        q_heads,
        kv_heads,
        head_dim,
        window_size,
        causal,
        softmax_scale,
        1.0f,
        stream);
}

extern "C" Sm75Status sm75_dflash2_candidate_edge_partial_f32(
    const int32_t* prev_token_ids,
    const int32_t* cand_ids,
    const void* hidden_proj,
    const void* pred_codebook,
    const void* succ_codebook,
    float* out_partial,
    int32_t num_rows,
    int32_t num_preds,
    int32_t top_k,
    int32_t rank_local,
    int32_t vocab_size,
    Sm75Stream stream) {
    if (!prev_token_ids || !cand_ids || !hidden_proj || !pred_codebook || !succ_codebook ||
        !out_partial || num_rows < 0 || num_preds < 0 || top_k < 0 ||
        rank_local <= 0 || vocab_size <= 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (num_rows == 0 || num_preds == 0 || top_k == 0) {
        return SM75_OK;
    }

    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    const dim3 grid(static_cast<unsigned int>(num_rows), static_cast<unsigned int>(num_preds));
    dflash2_candidate_edge_partial_f32_kernel<<<grid, kSpecVerifyThreads, 0, cu_stream>>>(
        prev_token_ids,
        cand_ids,
        static_cast<const __half*>(hidden_proj),
        static_cast<const __half*>(pred_codebook),
        static_cast<const __half*>(succ_codebook),
        out_partial,
        num_rows,
        num_preds,
        top_k,
        rank_local,
        vocab_size);
    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_dflash2_mlp_encode_bf16_fp16(
    const void* gate_up,
    void* payload_out,
    float* scales_out,
    int64_t num_rows,
    int32_t inter_local,
    float activation_gain,
    float payload_limit,
    float down_proj_l2_bound,
    float accumulation_limit,
    Sm75Stream stream) {
    if (!gate_up || !payload_out || !scales_out ||
        num_rows < 0 || inter_local <= 0 ||
        payload_limit <= 0.0f || down_proj_l2_bound < 0.0f || accumulation_limit <= 0.0f) {
        return SM75_ERR_INVALID_ARG;
    }
    if (num_rows == 0) {
        return SM75_OK;
    }

    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    const bool can_vec8 =
        ((inter_local % 8) == 0) && is_aligned_16(gate_up) && is_aligned_16(payload_out);
    const uintptr_t gu_start = reinterpret_cast<uintptr_t>(gate_up);
    const uintptr_t gu_bytes =
        static_cast<uintptr_t>(num_rows) * static_cast<uintptr_t>(inter_local) * 4u;
    const uintptr_t out_start = reinterpret_cast<uintptr_t>(payload_out);
    const uintptr_t out_bytes =
        static_cast<uintptr_t>(num_rows) * static_cast<uintptr_t>(inter_local) * 2u;
    const uintptr_t gu_end = gu_start + gu_bytes;
    const uintptr_t out_end = out_start + out_bytes;
    const bool no_alias =
        (gu_end >= gu_start) && (out_end >= out_start) &&
        ((out_end <= gu_start) || (gu_end <= out_start));

    if (can_vec8 && no_alias && num_rows <= kMlpMaxSplitRows && inter_local >= 4096) {
        const int32_t rows_i32 = static_cast<int32_t>(num_rows);
        const int32_t inter_vec8 = inter_local >> 3;
        const int32_t sm_count = resolve_sm_count_cached(cu_stream);
        int32_t num_splits = (sm_count + rows_i32 - 1) / rows_i32;
        int32_t max_work_splits = inter_vec8 / kMlpSplitThreads;
        if (max_work_splits < 1) {
            max_work_splits = 1;
        }
        if (num_splits > max_work_splits) {
            num_splits = max_work_splits;
        }
        if (num_splits > kMlpMaxSplits) {
            num_splits = kMlpMaxSplits;
        }
        if (num_splits >= 2) {
            const dim3 split_grid(static_cast<unsigned int>(num_splits),
                                  static_cast<unsigned int>(rows_i32));
            dflash2_mlp_encode_bf16_split_stage1_kernel<<<
                split_grid, kMlpSplitThreads, 0, cu_stream>>>(
                static_cast<const uint4*>(gate_up),
                static_cast<uint4*>(payload_out),
                rows_i32,
                inter_vec8,
                num_splits,
                activation_gain);
            if (cudaGetLastError() != cudaSuccess) {
                return SM75_ERR_CUDA;
            }
            dflash2_mlp_encode_bf16_split_stage2_kernel<<<
                split_grid, kMlpSplitThreads, 0, cu_stream>>>(
                static_cast<uint4*>(payload_out),
                scales_out,
                rows_i32,
                inter_local,
                num_splits,
                payload_limit,
                down_proj_l2_bound,
                accumulation_limit);
            return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
        }
    }

    const unsigned int grid_x = static_cast<unsigned int>(num_rows);
    if (can_vec8) {
        if (inter_local <= kMlpEncodeSmemCap) {
            dflash2_mlp_encode_bf16_smem_vec8_kernel<<<grid_x, kBlockThreads, 0, cu_stream>>>(
                static_cast<const uint4*>(gate_up),
                static_cast<uint4*>(payload_out),
                scales_out,
                num_rows,
                inter_local,
                activation_gain,
                payload_limit,
                down_proj_l2_bound,
                accumulation_limit);
        } else if (no_alias) {
            dflash2_mlp_encode_bf16_large_vec8_kernel<true><<<grid_x, kBlockThreads, 0, cu_stream>>>(
                static_cast<const uint4*>(gate_up),
                static_cast<uint4*>(payload_out),
                scales_out,
                num_rows,
                inter_local,
                activation_gain,
                payload_limit,
                down_proj_l2_bound,
                accumulation_limit);
        } else {
            dflash2_mlp_encode_bf16_large_vec8_kernel<false><<<grid_x, kBlockThreads, 0, cu_stream>>>(
                static_cast<const uint4*>(gate_up),
                static_cast<uint4*>(payload_out),
                scales_out,
                num_rows,
                inter_local,
                activation_gain,
                payload_limit,
                down_proj_l2_bound,
                accumulation_limit);
        }
    } else if (inter_local <= kMlpEncodeSmemCap) {
        dflash2_mlp_encode_bf16_smem_kernel<<<grid_x, kBlockThreads, 0, cu_stream>>>(
            static_cast<const __half*>(gate_up),
            static_cast<__half*>(payload_out),
            scales_out,
            num_rows,
            inter_local,
            activation_gain,
            payload_limit,
            down_proj_l2_bound,
            accumulation_limit);
    } else {
        dflash2_mlp_encode_bf16_large_kernel<<<grid_x, kBlockThreads, 0, cu_stream>>>(
            static_cast<const __half*>(gate_up),
            static_cast<__half*>(payload_out),
            scales_out,
            num_rows,
            inter_local,
            activation_gain,
            payload_limit,
            down_proj_l2_bound,
            accumulation_limit);
    }
    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_dflash2_mlp_sync_scales_fp16(
    void* payload_inout,
    const float* local_scales,
    const float* gathered_scales,
    float* shared_scales_out,
    int64_t num_rows,
    int32_t inter_local,
    int32_t world_size,
    Sm75Stream stream) {
    if (!payload_inout || !local_scales || !gathered_scales || !shared_scales_out ||
        num_rows < 0 || inter_local <= 0 || world_size <= 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (num_rows == 0) {
        return SM75_OK;
    }

    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    const unsigned int grid_x = static_cast<unsigned int>(num_rows);
    if ((inter_local % 8) == 0 && is_aligned_16(payload_inout)) {
        const int32_t inter_vec8 = inter_local >> 3;
        const uintptr_t ls_a = reinterpret_cast<uintptr_t>(local_scales);
        const uintptr_t ss_a = reinterpret_cast<uintptr_t>(shared_scales_out);
        const uintptr_t scale_bytes = static_cast<uintptr_t>(num_rows) * sizeof(float);
        const uintptr_t ls_end = ls_a + scale_bytes;
        const uintptr_t ss_end = ss_a + scale_bytes;
        const bool scales_no_alias =
            (ls_end >= ls_a) && (ss_end >= ss_a) &&
            ((ss_end <= ls_a) || (ls_end <= ss_a));
        const int32_t tiles_y =
            (scales_no_alias && num_rows <= kMlpMaxSplitRows && inter_vec8 > kBlockThreads)
                ? ((inter_vec8 + kBlockThreads - 1) / kBlockThreads)
                : 1;
        const dim3 grid(grid_x, static_cast<unsigned int>(tiles_y));
        dflash2_mlp_sync_scales_vec8_kernel<<<grid, kBlockThreads, 0, cu_stream>>>(
            static_cast<uint4*>(payload_inout),
            local_scales,
            gathered_scales,
            shared_scales_out,
            num_rows,
            inter_vec8,
            world_size);
    } else {
        dflash2_mlp_sync_scales_scalar_kernel<<<grid_x, kBlockThreads, 0, cu_stream>>>(
            static_cast<__half*>(payload_inout),
            local_scales,
            gathered_scales,
            shared_scales_out,
            num_rows,
            inter_local,
            world_size);
    }
    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_dflash2_all_edges_partial_f32(
    const int32_t* anchor_ids,
    const int32_t* cand_ids,
    const void* hidden_proj,
    const void* pred_codebook,
    const void* succ_codebook,
    float* out_partial,
    int32_t batch_size,
    int32_t num_steps,
    int32_t top_k,
    int32_t rank_local,
    int32_t vocab_size,
    Sm75Stream stream) {
    if (!anchor_ids || !cand_ids || !hidden_proj || !pred_codebook || !succ_codebook ||
        !out_partial || batch_size < 0 || num_steps < 0 || top_k < 0 ||
        rank_local <= 0 || vocab_size <= 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (batch_size == 0 || num_steps == 0 || top_k == 0) {
        return SM75_OK;
    }

    const int32_t rows_per_seq = 1 + (num_steps - 1) * top_k;
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    const dim3 grid(static_cast<unsigned int>(rows_per_seq),
                    static_cast<unsigned int>(batch_size));
    dflash2_all_edges_partial_f32_kernel<<<grid, kSpecVerifyThreads, 0, cu_stream>>>(
        anchor_ids,
        cand_ids,
        static_cast<const __half*>(hidden_proj),
        static_cast<const __half*>(pred_codebook),
        static_cast<const __half*>(succ_codebook),
        out_partial,
        batch_size,
        num_steps,
        top_k,
        rank_local,
        vocab_size);
    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}
