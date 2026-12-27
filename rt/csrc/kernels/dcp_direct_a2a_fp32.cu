// SPDX-License-Identifier: Apache-2.0
// Pure C-ABI Direct UVA/IPC Symmetric-Memory DCP1/2/4/8 FP32 LSE All-to-All Reduce
// with optional fused Output Sigmoid Gate -> FP16 (ZERO PyTorch / Python deps).
// Guaranteed sm_75 strictly LOCAL == 0 B, 100% CUDA Graph replay safe, int64_t offset math
// (supports max_num_tokens up to 8192+ with zero overflow).
//
// Execution paths:
//   - Single-rank passthrough (world_size == 1):
//       validates LSE / seq_lens and applies optional FP32 sigmoid gate -> FP16/FP32.
//   - Decode fast path (single-CTA, 1 launch total, skips self-copy, parallel multi-peer push):
//       num_tokens * heads_per_rank * head_dim <= 32768 (e.g. T <= 64 for TP8+DCP4 Qwen4),
//       vector-aligned, non-aliasing -> flattened parallel remote dispatch + system barrier +
//       epoch advance + specialized DCP2/4/8 online-softmax LSE combine (__ldcg remote, direct
//       local, FP32 FMA) + optional sigmoid gate -> FP16/FP32.
//   - Prefill / large-T path (3 launches total, skips self-copy when non-aliasing):
//       1. dispatch_output_lse_kernel (remote peers only, vec4 16B or scalar alignment-safe writes)
//       2. signal_wait_and_advance_epoch_kernel (1x32 system-scope barrier + epoch advance)
//       3. lse_combine_{vec4,scalar}_kernel (specialized DCP2/4/8 float4 __ldcg + fused sigmoid gate).

#include "sm75_aot.h"
#include "dcp_direct_common.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math_constants.h>
#include <stdint.h>
#include <type_traits>

namespace {

using sm75_rt::direct_dcp::get_peer_ptr;
using sm75_rt::direct_dcp::peer_rank_step_i32;
using sm75_rt::direct_dcp::peer_rank_step_i64;
using sm75_rt::direct_dcp::sm75_next_epoch_nonzero;
using sm75_rt::direct_dcp::store_release_system;
using sm75_rt::direct_dcp::wait_for_epoch;

constexpr int kMaxDcpWorld = 32;
constexpr int kSingleCtaThreads = 256;
constexpr int kExchangeThreads = 256;
constexpr int kCombineVec4Threads = 64;
constexpr int kCombineScalarThreads = 128;
constexpr int64_t kSingleCtaMaxRankElems = 32768LL;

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

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float sanitize_lse_val(float value) {
    if (isnan(value) || value >= CUDART_INF_F || value <= -CUDART_INF_F) {
        return -CUDART_INF_F;
    }
    return value;
}

__device__ __forceinline__ int64_t find_sequence(const int32_t* query_start_loc,
                                                 int64_t token_idx,
                                                 int64_t num_seqs) {
    int64_t left = 0;
    int64_t right = num_seqs;
    while (left < right) {
        int64_t mid = (left + right) >> 1;
        if (query_start_loc[mid] <= token_idx) {
            left = mid + 1;
        } else {
            right = mid;
        }
    }
    return left - 1;
}

template <typename scalar_t>
__device__ __forceinline__ float to_float(scalar_t value) {
    if constexpr (std::is_same_v<scalar_t, float>) {
        return value;
    } else if constexpr (std::is_same_v<scalar_t, __half>) {
        return __half2float(value);
    } else {
        return __bfloat162float(value);
    }
}

// Numerically stable online-softmax LSE normalization into __shared__ `weights[0..world_size-1]`.
// Handles -inf / +inf / NaN / empty-KV shards cleanly across DCP2/4/8 (and up to 32) with 0 B LMEM.
template <typename lse_t, bool USE_LDCG_REMOTE, bool READ_SELF_DIRECT, int DcpWorld = 0>
__device__ __forceinline__ void compute_lse_weights_in_smem(
    const lse_t* __restrict__ partial_lse,
    const float* __restrict__ received_lse,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ query_start_loc,
    float* weights,
    int64_t world_size,
    int64_t rank,
    int64_t max_num_tokens,
    int64_t num_seqs,
    int64_t heads_per_rank,
    int64_t lse_token_stride,
    int64_t parity,
    int64_t token_idx,
    int64_t head_idx,
    int32_t is_lse_base_on_e) {
    const int64_t ws = (DcpWorld > 0) ? static_cast<int64_t>(DcpWorld) : world_size;
    bool self_empty = false;
    if constexpr (READ_SELF_DIRECT) {
        if (seq_lens != nullptr) {
            const int64_t seq_idx = find_sequence(query_start_loc, token_idx, num_seqs);
            self_empty = (seq_lens[seq_idx] == 0);
        }
    }

    const int64_t lse_peer_stride = max_num_tokens * heads_per_rank;
    const int64_t lse_item_off = token_idx * heads_per_rank + head_idx;
    const float* parity_lse = received_lse + (parity * ws) * lse_peer_stride + lse_item_off;

    const float scale = is_lse_base_on_e ? CUDART_L2E_F : 1.0f;
    float lse_max = -CUDART_INF_F;
    if constexpr (DcpWorld > 0) {
        #pragma unroll
        for (int64_t source_rank = 0; source_rank < DcpWorld; ++source_rank) {
            float value;
            if constexpr (READ_SELF_DIRECT) {
                if (source_rank == rank) {
                    if (self_empty) {
                        value = -CUDART_INF_F;
                    } else {
                        const int64_t self_lse_idx =
                            token_idx * lse_token_stride + rank * heads_per_rank + head_idx;
                        value = to_float(partial_lse[self_lse_idx]);
                    }
                } else {
                    const float* ptr = parity_lse + source_rank * lse_peer_stride;
                    value = USE_LDCG_REMOTE ? __ldcg(ptr) : *ptr;
                }
            } else {
                const float* ptr = parity_lse + source_rank * lse_peer_stride;
                value = USE_LDCG_REMOTE ? __ldcg(ptr) : *ptr;
            }
            value = sanitize_lse_val(value);
            weights[source_rank] = value;
            lse_max = fmaxf(lse_max, value);
        }

        if (lse_max == -CUDART_INF_F) {
            #pragma unroll
            for (int64_t source_rank = 0; source_rank < DcpWorld; ++source_rank) {
                weights[source_rank] = 0.0f;
            }
            return;
        }
        float lse_sum = 0.0f;
        #pragma unroll
        for (int64_t source_rank = 0; source_rank < DcpWorld; ++source_rank) {
            const float v = weights[source_rank];
            // Subtract lse_max BEFORE optional log2(e) scaling so diff <= 0.0f can NEVER overflow to +inf!
            const float e = (v == -CUDART_INF_F) ? 0.0f : exp2f((v - lse_max) * scale);
            weights[source_rank] = e;
            lse_sum += e;
        }
        const float inv_sum = (lse_sum > 0.0f) ? (1.0f / lse_sum) : 0.0f;
        #pragma unroll
        for (int64_t source_rank = 0; source_rank < DcpWorld; ++source_rank) {
            weights[source_rank] *= inv_sum;
        }
    } else {
        #pragma unroll 1
        for (int64_t source_rank = 0; source_rank < ws; ++source_rank) {
            float value;
            if constexpr (READ_SELF_DIRECT) {
                if (source_rank == rank) {
                    if (self_empty) {
                        value = -CUDART_INF_F;
                    } else {
                        const int64_t self_lse_idx =
                            token_idx * lse_token_stride + rank * heads_per_rank + head_idx;
                        value = to_float(partial_lse[self_lse_idx]);
                    }
                } else {
                    const float* ptr = parity_lse + source_rank * lse_peer_stride;
                    value = USE_LDCG_REMOTE ? __ldcg(ptr) : *ptr;
                }
            } else {
                const float* ptr = parity_lse + source_rank * lse_peer_stride;
                value = USE_LDCG_REMOTE ? __ldcg(ptr) : *ptr;
            }
            value = sanitize_lse_val(value);
            weights[source_rank] = value;
            lse_max = fmaxf(lse_max, value);
        }

        if (lse_max == -CUDART_INF_F) {
            #pragma unroll 1
            for (int64_t source_rank = 0; source_rank < ws; ++source_rank) {
                weights[source_rank] = 0.0f;
            }
            return;
        }
        float lse_sum = 0.0f;
        #pragma unroll 1
        for (int64_t source_rank = 0; source_rank < ws; ++source_rank) {
            const float v = weights[source_rank];
            const float e = (v == -CUDART_INF_F) ? 0.0f : exp2f((v - lse_max) * scale);
            weights[source_rank] = e;
            lse_sum += e;
        }
        const float inv_sum = (lse_sum > 0.0f) ? (1.0f / lse_sum) : 0.0f;
        #pragma unroll 1
        for (int64_t source_rank = 0; source_rank < ws; ++source_rank) {
            weights[source_rank] *= inv_sum;
        }
    }
}

// OutMode:
//   0 = FP32 ungated (combined_output)
//   1 = FP16 ungated (out_fp16, gate_mode == -1)
//   2 = FP16 + FP16 sigmoid gate (out_fp16, gate_mode == 0; FP32 acc * sigmoid(gate) -> FP16)
//   3 = FP16 + FP32 sigmoid gate (out_fp16, gate_mode == 1; FP32 acc * sigmoid(gate) -> FP16)
template <int OutMode>
__device__ __forceinline__ void apply_gate_and_store_vec4(
    float4 acc,
    const void* output_gate,
    void* output_dst,
    int64_t vec4_idx) {
    if constexpr (OutMode == 0) {
        static_cast<float4*>(output_dst)[vec4_idx] = acc;
    } else if constexpr (OutMode == 1) {
        uint2 out2;
        out2.x = half2_to_u32(__float22half2_rn(make_float2(acc.x, acc.y)));
        out2.y = half2_to_u32(__float22half2_rn(make_float2(acc.z, acc.w)));
        static_cast<uint2*>(output_dst)[vec4_idx] = out2;
    } else if constexpr (OutMode == 2) {
        const uint2 g_raw = static_cast<const uint2*>(output_gate)[vec4_idx];
        uint2 out2;
        {
            const float2 g01 = __half22float2(u32_to_half2(g_raw.x));
            out2.x = half2_to_u32(__float22half2_rn(
                make_float2(acc.x * sigmoid_f32(g01.x), acc.y * sigmoid_f32(g01.y))));
        }
        {
            const float2 g23 = __half22float2(u32_to_half2(g_raw.y));
            out2.y = half2_to_u32(__float22half2_rn(
                make_float2(acc.z * sigmoid_f32(g23.x), acc.w * sigmoid_f32(g23.y))));
        }
        static_cast<uint2*>(output_dst)[vec4_idx] = out2;
    } else {
        const float4 g = static_cast<const float4*>(output_gate)[vec4_idx];
        uint2 out2;
        out2.x = half2_to_u32(__float22half2_rn(
            make_float2(acc.x * sigmoid_f32(g.x), acc.y * sigmoid_f32(g.y))));
        out2.y = half2_to_u32(__float22half2_rn(
            make_float2(acc.z * sigmoid_f32(g.z), acc.w * sigmoid_f32(g.w))));
        static_cast<uint2*>(output_dst)[vec4_idx] = out2;
    }
}

template <int OutMode>
__device__ __forceinline__ void apply_gate_and_store_scalar(
    float acc,
    const void* output_gate,
    void* output_dst,
    int64_t elem_idx) {
    if constexpr (OutMode == 0) {
        static_cast<float*>(output_dst)[elem_idx] = acc;
    } else if constexpr (OutMode == 1) {
        static_cast<__half*>(output_dst)[elem_idx] = __float2half_rn(acc);
    } else if constexpr (OutMode == 2) {
        const float g = __half2float(static_cast<const __half*>(output_gate)[elem_idx]);
        static_cast<__half*>(output_dst)[elem_idx] = __float2half_rn(acc * sigmoid_f32(g));
    } else {
        const float g = static_cast<const float*>(output_gate)[elem_idx];
        static_cast<__half*>(output_dst)[elem_idx] = __float2half_rn(acc * sigmoid_f32(g));
    }
}

template <int DcpWorld>
__device__ __forceinline__ float4 combine_dcp_vec4_item(
    const float4* __restrict__ partial_output_v,
    const float4* __restrict__ parity_recv_v,
    const float* weights,
    int64_t world_size,
    int64_t rank,
    int64_t peer_stride_v,
    int64_t self_base_v,
    int64_t v) {
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if constexpr (DcpWorld == 4) {
        // Specialized unrolled 4-way FP32 FMA combine for TP8+DCP4 (0 B LMEM, __ldcg remote).
        const float w0 = weights[0];
        if (w0 != 0.0f) {
            const float4 val = (rank == 0) ? partial_output_v[self_base_v + v]
                                           : __ldcg(parity_recv_v + v);
            acc.x = fmaf(val.x, w0, acc.x);
            acc.y = fmaf(val.y, w0, acc.y);
            acc.z = fmaf(val.z, w0, acc.z);
            acc.w = fmaf(val.w, w0, acc.w);
        }
        const float w1 = weights[1];
        if (w1 != 0.0f) {
            const float4 val = (rank == 1) ? partial_output_v[self_base_v + v]
                                           : __ldcg(parity_recv_v + peer_stride_v + v);
            acc.x = fmaf(val.x, w1, acc.x);
            acc.y = fmaf(val.y, w1, acc.y);
            acc.z = fmaf(val.z, w1, acc.z);
            acc.w = fmaf(val.w, w1, acc.w);
        }
        const float w2 = weights[2];
        if (w2 != 0.0f) {
            const float4 val = (rank == 2) ? partial_output_v[self_base_v + v]
                                           : __ldcg(parity_recv_v + 2LL * peer_stride_v + v);
            acc.x = fmaf(val.x, w2, acc.x);
            acc.y = fmaf(val.y, w2, acc.y);
            acc.z = fmaf(val.z, w2, acc.z);
            acc.w = fmaf(val.w, w2, acc.w);
        }
        const float w3 = weights[3];
        if (w3 != 0.0f) {
            const float4 val = (rank == 3) ? partial_output_v[self_base_v + v]
                                           : __ldcg(parity_recv_v + 3LL * peer_stride_v + v);
            acc.x = fmaf(val.x, w3, acc.x);
            acc.y = fmaf(val.y, w3, acc.y);
            acc.z = fmaf(val.z, w3, acc.z);
            acc.w = fmaf(val.w, w3, acc.w);
        }
    } else if constexpr (DcpWorld == 2) {
        const float w0 = weights[0];
        if (w0 != 0.0f) {
            const float4 val = (rank == 0) ? partial_output_v[self_base_v + v]
                                           : __ldcg(parity_recv_v + v);
            acc.x = fmaf(val.x, w0, acc.x);
            acc.y = fmaf(val.y, w0, acc.y);
            acc.z = fmaf(val.z, w0, acc.z);
            acc.w = fmaf(val.w, w0, acc.w);
        }
        const float w1 = weights[1];
        if (w1 != 0.0f) {
            const float4 val = (rank == 1) ? partial_output_v[self_base_v + v]
                                           : __ldcg(parity_recv_v + peer_stride_v + v);
            acc.x = fmaf(val.x, w1, acc.x);
            acc.y = fmaf(val.y, w1, acc.y);
            acc.z = fmaf(val.z, w1, acc.z);
            acc.w = fmaf(val.w, w1, acc.w);
        }
    } else if constexpr (DcpWorld > 0) {
        #pragma unroll
        for (int64_t source_rank = 0; source_rank < DcpWorld; ++source_rank) {
            const float w = weights[source_rank];
            if (w == 0.0f) {
                continue;
            }
            const float4 val =
                (source_rank == rank)
                    ? partial_output_v[self_base_v + v]
                    : __ldcg(parity_recv_v + source_rank * peer_stride_v + v);
            acc.x = fmaf(val.x, w, acc.x);
            acc.y = fmaf(val.y, w, acc.y);
            acc.z = fmaf(val.z, w, acc.z);
            acc.w = fmaf(val.w, w, acc.w);
        }
    } else {
        int64_t peer_off = v;
        #pragma unroll 1
        for (int64_t source_rank = 0; source_rank < world_size; ++source_rank) {
            const float w = weights[source_rank];
            if (w != 0.0f) {
                const float4 val =
                    (source_rank == rank)
                        ? partial_output_v[self_base_v + v]
                        : __ldcg(parity_recv_v + peer_off);
                acc.x = fmaf(val.x, w, acc.x);
                acc.y = fmaf(val.y, w, acc.y);
                acc.z = fmaf(val.z, w, acc.z);
                acc.w = fmaf(val.w, w, acc.w);
            }
            peer_off += peer_stride_v;
        }
    }
    return acc;
}

// =========================================================================
// Single-Rank Passthrough (dcp_size == 1): LSE / empty-KV check + optional gate
// =========================================================================
template <typename lse_t, int OutMode, bool UseVec4>
__global__ __launch_bounds__(UseVec4 ? kCombineVec4Threads : kCombineScalarThreads)
void dcp_direct_single_rank_kernel(
    const float* partial_output,
    const lse_t* __restrict__ partial_lse,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ query_start_loc,
    const void* output_gate,
    void* output_dst,
    int64_t num_seqs,
    int64_t heads_per_rank,
    int64_t head_dim,
    int64_t output_token_stride,
    int64_t lse_token_stride) {
    __shared__ int32_t s_valid;

    const int64_t item = static_cast<int64_t>(blockIdx.x);
    const int64_t token_idx = item / heads_per_rank;
    const int64_t head_idx = item - token_idx * heads_per_rank;

    if (threadIdx.x == 0) {
        bool valid = true;
        if (seq_lens != nullptr) {
            const int64_t seq_idx = find_sequence(query_start_loc, token_idx, num_seqs);
            if (seq_lens[seq_idx] == 0) {
                valid = false;
            }
        }
        if (valid) {
            const float raw_lse = to_float(partial_lse[token_idx * lse_token_stride + head_idx]);
            const float lse_clean = sanitize_lse_val(raw_lse);
            valid = (lse_clean != -CUDART_INF_F);
        }
        s_valid = valid ? 1 : 0;
    }
    __syncthreads();

    const bool valid = (s_valid != 0);
    if constexpr (UseVec4) {
        const int64_t head_dim_vec4 = head_dim >> 2;
        const int64_t stride_vec4 = output_token_stride >> 2;
        const int64_t self_base_v = token_idx * stride_vec4 + head_idx * head_dim_vec4;
        const int64_t out_base_v = item * head_dim_vec4;
        const float4* partial_v = reinterpret_cast<const float4*>(partial_output);
        for (int64_t v = threadIdx.x; v < head_dim_vec4; v += kCombineVec4Threads) {
            const float4 acc =
                valid ? partial_v[self_base_v + v] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            apply_gate_and_store_vec4<OutMode>(acc, output_gate, output_dst, out_base_v + v);
        }
    } else {
        const int64_t self_base = token_idx * output_token_stride + head_idx * head_dim;
        const int64_t out_base = item * head_dim;
        for (int64_t d = threadIdx.x; d < head_dim; d += kCombineScalarThreads) {
            const float acc = valid ? partial_output[self_base + d] : 0.0f;
            apply_gate_and_store_scalar<OutMode>(acc, output_gate, output_dst, out_base + d);
        }
    }
}

// =========================================================================
// Fast Path: Single-CTA Fused Dispatch + System Barrier + LSE Combine + Gate
//            (1 kernel launch, skips self-copy, parallel multi-peer push,
//             4-item parallel float4 combine specialized for DCP2/4/8)
// =========================================================================
template <typename lse_t, int OutMode, int DcpWorld>
__global__ __launch_bounds__(kSingleCtaThreads, 1)
void dcp_direct_single_cta_a2a_combine_kernel(
    const float4* __restrict__ partial_output_v,
    const lse_t* __restrict__ partial_lse,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ query_start_loc,
    const int64_t* __restrict__ peer_output_ptrs,
    const int64_t* __restrict__ peer_lse_ptrs,
    const int64_t* __restrict__ peer_signal_ptrs,
    const float4* __restrict__ received_output_v,
    const float* __restrict__ received_lse,
    const uint32_t* __restrict__ received_signal,
    int64_t* __restrict__ epoch_ptr,
    const void* output_gate,
    void* output_dst,
    int64_t world_size,
    int64_t rank,
    int64_t num_tokens,
    int64_t max_num_tokens,
    int64_t num_seqs,
    int64_t heads_per_rank,
    int64_t head_dim,
    int64_t output_token_stride,
    int64_t lse_token_stride,
    int32_t is_lse_base_on_e) {
    __shared__ float s_weights[4][kMaxDcpWorld];

    // Launch precondition guarantees local_rank_elems <= 32768 and world_size <= 32,
    // so bounded loop indices/divisors fit in uint32_t/int32_t (avoids div.s64 register spill
    // and unrolled exp2f/LICM pressure -> strictly 0 B LMEM, 0 B STACK across all 48 instances)
    // while keeping int64_t for all buffer-stride pointer offsets (max_num_tokens >= 8192 safe).
    const int32_t ws_i32 = (DcpWorld > 0) ? DcpWorld : static_cast<int32_t>(world_size);
    const int32_t rank_i32 = static_cast<int32_t>(rank);
    const uint32_t heads_u32 = static_cast<uint32_t>(heads_per_rank);
    const int32_t heads_i32 = static_cast<int32_t>(heads_u32);
    const int32_t head_dim_vec4_i32 = static_cast<int32_t>(head_dim >> 2);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const uint32_t next_epoch = sm75_next_epoch_nonzero(static_cast<uint32_t>(epoch_ptr[0]));
    const int32_t parity_i32 = static_cast<int32_t>(next_epoch & 1u);

    const uint32_t vecs_per_token_u32 = heads_u32 * static_cast<uint32_t>(head_dim_vec4_i32);
    const uint32_t total_vecs_u32 = static_cast<uint32_t>(num_tokens) * vecs_per_token_u32;
    const uint32_t total_items_u32 = static_cast<uint32_t>(num_tokens) * heads_u32;

    // Phase 1: Flattened parallel push directly to all remote peers (skips self-copy;
    //          saturates Switchtec egress across all 3 remote DCP4 peers even at T=1!).
    {
        const int64_t stride_vec4 = output_token_stride >> 2;
        const int64_t dst_base_item =
            (static_cast<int64_t>(parity_i32 * ws_i32) + rank) * max_num_tokens * heads_per_rank;
        const uint32_t total_remote_vecs = static_cast<uint32_t>(ws_i32 - 1) * total_vecs_u32;
        const uint32_t total_remote_items = static_cast<uint32_t>(ws_i32 - 1) * total_items_u32;
        const uint4* partial_u4 = reinterpret_cast<const uint4*>(partial_output_v);
        if (seq_lens == nullptr) {
            for (uint32_t idx = static_cast<uint32_t>(tid); idx < total_remote_vecs;
                 idx += static_cast<uint32_t>(kSingleCtaThreads)) {
                const uint32_t peer_slot = idx / total_vecs_u32;
                const uint32_t v_idx = idx - peer_slot * total_vecs_u32;
                const int32_t dst_rank =
                    peer_rank_step_i32(rank_i32, static_cast<int32_t>(peer_slot) + 1, ws_i32);
                const uint32_t tok = v_idx / vecs_per_token_u32;
                const uint32_t vec_in_tok = v_idx - tok * vecs_per_token_u32;
                const int64_t src_vec =
                    static_cast<int64_t>(tok) * stride_vec4 +
                    static_cast<int64_t>(static_cast<uint32_t>(dst_rank) * vecs_per_token_u32 +
                                         vec_in_tok);
                const int64_t dst_vec =
                    (dst_base_item + static_cast<int64_t>(tok * heads_u32)) *
                        static_cast<int64_t>(head_dim_vec4_i32) +
                    static_cast<int64_t>(vec_in_tok);
                uint4* peer_out =
                    get_peer_ptr<uint4>(peer_output_ptrs, static_cast<int64_t>(dst_rank));
                peer_out[dst_vec] = partial_u4[src_vec];
            }
            for (uint32_t idx = static_cast<uint32_t>(tid); idx < total_remote_items;
                 idx += static_cast<uint32_t>(kSingleCtaThreads)) {
                const uint32_t peer_slot = idx / total_items_u32;
                const uint32_t item_idx = idx - peer_slot * total_items_u32;
                const int32_t dst_rank =
                    peer_rank_step_i32(rank_i32, static_cast<int32_t>(peer_slot) + 1, ws_i32);
                const uint32_t tok = item_idx / heads_u32;
                const uint32_t h = item_idx - tok * heads_u32;
                float* peer_lse =
                    get_peer_ptr<float>(peer_lse_ptrs, static_cast<int64_t>(dst_rank));
                peer_lse[dst_base_item + static_cast<int64_t>(item_idx)] = to_float(
                    partial_lse[static_cast<int64_t>(tok) * lse_token_stride +
                                static_cast<int64_t>(static_cast<uint32_t>(dst_rank) * heads_u32 +
                                                     h)]);
            }
        } else {
            for (uint32_t idx = static_cast<uint32_t>(tid); idx < total_remote_vecs;
                 idx += static_cast<uint32_t>(kSingleCtaThreads)) {
                const uint32_t peer_slot = idx / total_vecs_u32;
                const uint32_t v_idx = idx - peer_slot * total_vecs_u32;
                const uint32_t tok = v_idx / vecs_per_token_u32;
                const int64_t seq_idx =
                    find_sequence(query_start_loc, static_cast<int64_t>(tok), num_seqs);
                if (seq_lens[seq_idx] != 0) {
                    const int32_t dst_rank =
                        peer_rank_step_i32(rank_i32, static_cast<int32_t>(peer_slot) + 1, ws_i32);
                    const uint32_t vec_in_tok = v_idx - tok * vecs_per_token_u32;
                    const int64_t src_vec =
                        static_cast<int64_t>(tok) * stride_vec4 +
                        static_cast<int64_t>(static_cast<uint32_t>(dst_rank) * vecs_per_token_u32 +
                                             vec_in_tok);
                    const int64_t dst_vec =
                        (dst_base_item + static_cast<int64_t>(tok * heads_u32)) *
                            static_cast<int64_t>(head_dim_vec4_i32) +
                        static_cast<int64_t>(vec_in_tok);
                    uint4* peer_out =
                        get_peer_ptr<uint4>(peer_output_ptrs, static_cast<int64_t>(dst_rank));
                    peer_out[dst_vec] = partial_u4[src_vec];
                }
            }
            for (uint32_t idx = static_cast<uint32_t>(tid); idx < total_remote_items;
                 idx += static_cast<uint32_t>(kSingleCtaThreads)) {
                const uint32_t peer_slot = idx / total_items_u32;
                const uint32_t item_idx = idx - peer_slot * total_items_u32;
                const int32_t dst_rank =
                    peer_rank_step_i32(rank_i32, static_cast<int32_t>(peer_slot) + 1, ws_i32);
                const uint32_t tok = item_idx / heads_u32;
                const uint32_t h = item_idx - tok * heads_u32;
                const int64_t seq_idx =
                    find_sequence(query_start_loc, static_cast<int64_t>(tok), num_seqs);
                const bool empty_kv = (seq_lens[seq_idx] == 0);
                float* peer_lse =
                    get_peer_ptr<float>(peer_lse_ptrs, static_cast<int64_t>(dst_rank));
                peer_lse[dst_base_item + static_cast<int64_t>(item_idx)] =
                    empty_kv ? -CUDART_INF_F
                             : to_float(partial_lse[static_cast<int64_t>(tok) * lse_token_stride +
                                                    static_cast<int64_t>(
                                                        static_cast<uint32_t>(dst_rank) *
                                                            heads_u32 +
                                                        h)]);
            }
        }
    }

    // Phase 2: System-scope fence, release-signal remote peers, acquire-wait remote peers,
    //          then advance monotonic device epoch counter.
    __threadfence_system();
    __syncthreads();

    if (tid < 32) {
        if (tid > 0 && tid < ws_i32) {
            const int32_t dst_rank = peer_rank_step_i32(rank_i32, tid, ws_i32);
            uint32_t* peer_signal =
                get_peer_ptr<uint32_t>(peer_signal_ptrs, static_cast<int64_t>(dst_rank));
            store_release_system(peer_signal + parity_i32 * ws_i32 + rank_i32, next_epoch);
        }
        __syncwarp();
        if (tid > 0 && tid < ws_i32) {
            const int32_t src_rank = peer_rank_step_i32(rank_i32, tid, ws_i32);
            if (!wait_for_epoch(received_signal + parity_i32 * ws_i32 + src_rank, next_epoch)) {
                asm volatile("trap;");
            }
        }
        __syncwarp();
    }
    __syncthreads();
    if (tid == 0) {
        epoch_ptr[0] = static_cast<int64_t>(next_epoch);
    }

    // Phase 3: 4-item parallel float4 LSE combine (__ldcg remote, direct local) + optional gate.
    const int32_t sub = tid >> 6;
    const int32_t lane64 = tid & 63;
    const int64_t stride_vec4 = output_token_stride >> 2;
    const int64_t peer_stride_v = max_num_tokens * static_cast<int64_t>(vecs_per_token_u32);
    const float4* parity_base_v =
        received_output_v + static_cast<int64_t>(parity_i32 * ws_i32) * peer_stride_v;
    constexpr int kSingleCtaCombineWorld =
        (DcpWorld == 8 || (DcpWorld == 4 && OutMode >= 2)) ? 0 : DcpWorld;

    for (uint32_t base = 0; base < total_items_u32; base += 4u) {
        if (tid < 4) {
            const uint32_t w_item = base + static_cast<uint32_t>(tid);
            if (w_item < total_items_u32) {
                const uint32_t tok = w_item / heads_u32;
                const uint32_t head = w_item - tok * heads_u32;
                // Keep LSE weight normalization compact (non-unrolled 1x exp2f -> 0 B STACK).
                compute_lse_weights_in_smem<lse_t, true, true, 0>(
                    partial_lse,
                    received_lse,
                    seq_lens,
                    query_start_loc,
                    s_weights[tid],
                    world_size,
                    rank,
                    max_num_tokens,
                    num_seqs,
                    heads_per_rank,
                    lse_token_stride,
                    static_cast<int64_t>(parity_i32),
                    static_cast<int64_t>(tok),
                    static_cast<int64_t>(head),
                    is_lse_base_on_e);
            }
        }
        __syncthreads();

        const uint32_t item = base + static_cast<uint32_t>(sub);
        if (item < total_items_u32) {
            const uint32_t token_idx = item / heads_u32;
            const uint32_t head_idx = item - token_idx * heads_u32;
            const int64_t self_base_v =
                static_cast<int64_t>(token_idx) * stride_vec4 +
                static_cast<int64_t>((rank_i32 * heads_i32 + static_cast<int32_t>(head_idx)) *
                                     head_dim_vec4_i32);
            const int64_t out_base_v =
                static_cast<int64_t>(item * static_cast<uint32_t>(head_dim_vec4_i32));
            const float4* parity_recv_v = parity_base_v + out_base_v;

            for (int32_t v = lane64; v < head_dim_vec4_i32; v += 64) {
                const float4 acc = combine_dcp_vec4_item<kSingleCtaCombineWorld>(
                    partial_output_v,
                    parity_recv_v,
                    s_weights[sub],
                    world_size,
                    rank,
                    peer_stride_v,
                    self_base_v,
                    static_cast<int64_t>(v));
                apply_gate_and_store_vec4<OutMode>(
                    acc, output_gate, output_dst, out_base_v + static_cast<int64_t>(v));
            }
        }

        if (base + 4u < total_items_u32) {
            __syncthreads();
        }
    }
}

// =========================================================================
// Multi-CTA Stage 1: Dispatch partial_output & partial_lse to peers
//                    (alignment-safe: vec4 uint4 when 16B aligned, else scalar float)
// =========================================================================
template <typename lse_t, bool SkipSelf, bool UseVec4>
__global__ __launch_bounds__(kExchangeThreads)
void dispatch_output_lse_kernel(
    const float* __restrict__ partial_output,
    const lse_t* __restrict__ partial_lse,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ query_start_loc,
    const int64_t* __restrict__ peer_output_ptrs,
    const int64_t* __restrict__ peer_lse_ptrs,
    const int64_t* __restrict__ epoch_ptr,
    int64_t world_size,
    int64_t rank,
    int64_t num_tokens,
    int64_t max_num_tokens,
    int64_t num_seqs,
    int64_t heads_per_rank,
    int64_t head_dim,
    int64_t output_token_stride,
    int64_t lse_token_stride) {
    const int64_t item = static_cast<int64_t>(blockIdx.x);
    const int64_t peer_slot = item / num_tokens;
    const int64_t token_idx = item - peer_slot * num_tokens;
    const int64_t step = SkipSelf ? (peer_slot + 1) : peer_slot;
    const int64_t destination_rank = peer_rank_step_i64(rank, step, world_size);

    __shared__ bool empty_kv;
    if (threadIdx.x == 0) {
        empty_kv = false;
        if (seq_lens != nullptr) {
            const int64_t seq_idx = find_sequence(query_start_loc, token_idx, num_seqs);
            empty_kv = (seq_lens[seq_idx] == 0);
        }
    }
    __syncthreads();

    const uint32_t next_epoch = sm75_next_epoch_nonzero(static_cast<uint32_t>(epoch_ptr[0]));
    const int64_t parity = static_cast<int64_t>(next_epoch & 1u);
    const int64_t destination_item =
        ((parity * world_size + rank) * max_num_tokens + token_idx) * heads_per_rank;
    const int64_t source_head = destination_rank * heads_per_rank;

    if (!empty_kv) {
        if constexpr (UseVec4) {
            const uint4* partial_u4 = reinterpret_cast<const uint4*>(partial_output);
            uint4* peer_output = get_peer_ptr<uint4>(peer_output_ptrs, destination_rank);
            const int64_t head_dim_vec4 = head_dim >> 2;
            const int64_t stride_vec4 = output_token_stride >> 2;
            const int64_t vectors_per_item = heads_per_rank * head_dim_vec4;
            const int64_t source_vector =
                token_idx * stride_vec4 + source_head * head_dim_vec4;
            const int64_t destination_vector = destination_item * head_dim_vec4;
            for (int64_t vector_idx = threadIdx.x;
                 vector_idx < vectors_per_item;
                 vector_idx += blockDim.x) {
                peer_output[destination_vector + vector_idx] =
                    partial_u4[source_vector + vector_idx];
            }
        } else {
            float* peer_output = get_peer_ptr<float>(peer_output_ptrs, destination_rank);
            const int64_t elems_per_item = heads_per_rank * head_dim;
            const int64_t source_off =
                token_idx * output_token_stride + source_head * head_dim;
            const int64_t dest_off = destination_item * head_dim;
            for (int64_t elem_idx = threadIdx.x;
                 elem_idx < elems_per_item;
                 elem_idx += blockDim.x) {
                peer_output[dest_off + elem_idx] = partial_output[source_off + elem_idx];
            }
        }
    }

    float* peer_lse = get_peer_ptr<float>(peer_lse_ptrs, destination_rank);
    const int64_t source_lse = token_idx * lse_token_stride + source_head;
    for (int64_t head_idx = threadIdx.x; head_idx < heads_per_rank; head_idx += blockDim.x) {
        peer_lse[destination_item + head_idx] =
            empty_kv ? -CUDART_INF_F : to_float(partial_lse[source_lse + head_idx]);
    }
}

// =========================================================================
// Multi-CTA Stage 2: System-scope signal + wait barrier + epoch advance
//                    (eliminates per-CTA spin-wait in Stage 3!)
// =========================================================================
__global__ __launch_bounds__(32)
void signal_wait_and_advance_epoch_kernel(
    const int64_t* __restrict__ peer_signal_ptrs,
    const uint32_t* __restrict__ received_signal,
    int64_t* __restrict__ epoch_ptr,
    int64_t world_size,
    int64_t rank,
    int32_t skip_self) {
    const int64_t lane = static_cast<int64_t>(threadIdx.x);
    const uint32_t next_epoch = sm75_next_epoch_nonzero(static_cast<uint32_t>(epoch_ptr[0]));
    const int64_t parity = static_cast<int64_t>(next_epoch & 1u);

    __threadfence_system();

    if (lane < world_size) {
        const int64_t dst_rank = peer_rank_step_i64(rank, lane, world_size);
        if (!skip_self || dst_rank != rank) {
            uint32_t* peer_signal = get_peer_ptr<uint32_t>(peer_signal_ptrs, dst_rank);
            store_release_system(peer_signal + parity * world_size + rank, next_epoch);
        }
    }
    __syncwarp();
    if (lane < world_size) {
        const int64_t src_rank = peer_rank_step_i64(rank, lane, world_size);
        if (!skip_self || src_rank != rank) {
            if (!wait_for_epoch(received_signal + parity * world_size + src_rank, next_epoch)) {
                asm volatile("trap;");
            }
        }
    }
    __syncwarp();
    if (lane == 0) {
        epoch_ptr[0] = static_cast<int64_t>(next_epoch);
    }
}

// =========================================================================
// Multi-CTA Stage 3a: Vectorized float4 LSE Combine (+ Optional Sigmoid Gate)
//                     64 threads/CTA -> 100% utilization & occupancy on D=256!
// =========================================================================
template <typename lse_t, int OutMode, int DcpWorld>
__global__ __launch_bounds__(kCombineVec4Threads)
void lse_combine_vec4_kernel(
    const float4* __restrict__ partial_output_v,
    const lse_t* __restrict__ partial_lse,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ query_start_loc,
    const float4* __restrict__ received_output_v,
    const float* __restrict__ received_lse,
    const int64_t* __restrict__ epoch_ptr,
    const void* output_gate,
    void* output_dst,
    int64_t world_size,
    int64_t rank,
    int64_t max_num_tokens,
    int64_t num_seqs,
    int64_t heads_per_rank,
    int64_t head_dim,
    int64_t output_token_stride,
    int64_t lse_token_stride,
    int32_t is_lse_base_on_e) {
    __shared__ float weights[kMaxDcpWorld];

    const int64_t ws = (DcpWorld > 0) ? static_cast<int64_t>(DcpWorld) : world_size;
    const int64_t item = static_cast<int64_t>(blockIdx.x);
    const int64_t token_idx = item / heads_per_rank;
    const int64_t head_idx = item - token_idx * heads_per_rank;
    const uint32_t epoch = static_cast<uint32_t>(epoch_ptr[0]);
    const int64_t parity = static_cast<int64_t>(epoch & 1u);

    if (threadIdx.x == 0) {
        compute_lse_weights_in_smem<lse_t, true, true, DcpWorld>(
            partial_lse,
            received_lse,
            seq_lens,
            query_start_loc,
            weights,
            ws,
            rank,
            max_num_tokens,
            num_seqs,
            heads_per_rank,
            lse_token_stride,
            parity,
            token_idx,
            head_idx,
            is_lse_base_on_e);
    }
    __syncthreads();

    const int64_t head_dim_vec4 = head_dim >> 2;
    const int64_t stride_vec4 = output_token_stride >> 2;
    const int64_t self_base_v =
        token_idx * stride_vec4 + (rank * heads_per_rank + head_idx) * head_dim_vec4;
    const int64_t out_base_v = item * head_dim_vec4;
    const int64_t peer_stride_v = max_num_tokens * heads_per_rank * head_dim_vec4;
    const float4* parity_recv_v =
        received_output_v + (parity * ws) * peer_stride_v + out_base_v;

    for (int64_t v = threadIdx.x; v < head_dim_vec4; v += kCombineVec4Threads) {
        const float4 acc = combine_dcp_vec4_item<DcpWorld>(
            partial_output_v,
            parity_recv_v,
            weights,
            ws,
            rank,
            peer_stride_v,
            self_base_v,
            v);
        apply_gate_and_store_vec4<OutMode>(acc, output_gate, output_dst, out_base_v + v);
    }
}

// =========================================================================
// Multi-CTA Stage 3b: Scalar LSE Combine fallback (arbitrary alignment)
// =========================================================================
template <typename lse_t, int OutMode>
__global__ __launch_bounds__(kCombineScalarThreads)
void lse_combine_scalar_kernel(
    const float* __restrict__ partial_output,
    const lse_t* __restrict__ partial_lse,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ query_start_loc,
    const float* __restrict__ received_output,
    const float* __restrict__ received_lse,
    const int64_t* __restrict__ epoch_ptr,
    const void* output_gate,
    void* output_dst,
    int64_t world_size,
    int64_t rank,
    int64_t max_num_tokens,
    int64_t num_seqs,
    int64_t heads_per_rank,
    int64_t head_dim,
    int64_t output_token_stride,
    int64_t lse_token_stride,
    int32_t is_lse_base_on_e) {
    __shared__ float weights[kMaxDcpWorld];

    const int64_t item = static_cast<int64_t>(blockIdx.x);
    const int64_t token_idx = item / heads_per_rank;
    const int64_t head_idx = item - token_idx * heads_per_rank;
    const uint32_t epoch = static_cast<uint32_t>(epoch_ptr[0]);
    const int64_t parity = static_cast<int64_t>(epoch & 1u);

    if (threadIdx.x == 0) {
        compute_lse_weights_in_smem<lse_t, true, true, 0>(
            partial_lse,
            received_lse,
            seq_lens,
            query_start_loc,
            weights,
            world_size,
            rank,
            max_num_tokens,
            num_seqs,
            heads_per_rank,
            lse_token_stride,
            parity,
            token_idx,
            head_idx,
            is_lse_base_on_e);
    }
    __syncthreads();

    const int64_t self_base =
        token_idx * output_token_stride + (rank * heads_per_rank + head_idx) * head_dim;
    const int64_t out_base = item * head_dim;

    for (int64_t dim_idx = threadIdx.x; dim_idx < head_dim; dim_idx += kCombineScalarThreads) {
        float acc = 0.0f;
        for (int64_t source_rank = 0; source_rank < world_size; ++source_rank) {
            const float w = weights[source_rank];
            if (w == 0.0f) {
                continue;
            }
            float val;
            if (source_rank == rank) {
                val = partial_output[self_base + dim_idx];
            } else {
                const int64_t source_item =
                    ((parity * world_size + source_rank) * max_num_tokens + token_idx) *
                        heads_per_rank +
                    head_idx;
                val = __ldcg(received_output + source_item * head_dim + dim_idx);
            }
            acc = fmaf(val, w, acc);
        }
        apply_gate_and_store_scalar<OutMode>(acc, output_gate, output_dst, out_base + dim_idx);
    }
}

// Legacy in-place-safe combine when output_dst aliases partial_output.
template <int OutMode>
__global__ __launch_bounds__(kCombineScalarThreads)
void lse_combine_aliased_kernel(
    const float* __restrict__ received_output,
    const float* __restrict__ received_lse,
    const int64_t* __restrict__ epoch_ptr,
    const void* output_gate,
    void* output_dst,
    int64_t world_size,
    int64_t max_num_tokens,
    int64_t heads_per_rank,
    int64_t head_dim,
    int32_t is_lse_base_on_e) {
    __shared__ float weights[kMaxDcpWorld];

    const int64_t item = static_cast<int64_t>(blockIdx.x);
    const int64_t token_idx = item / heads_per_rank;
    const int64_t head_idx = item - token_idx * heads_per_rank;
    const uint32_t epoch = static_cast<uint32_t>(epoch_ptr[0]);
    const int64_t parity = static_cast<int64_t>(epoch & 1u);

    if (threadIdx.x == 0) {
        compute_lse_weights_in_smem<float, true, false, 0>(
            nullptr,
            received_lse,
            nullptr,
            nullptr,
            weights,
            world_size,
            0,
            max_num_tokens,
            0,
            heads_per_rank,
            0,
            parity,
            token_idx,
            head_idx,
            is_lse_base_on_e);
    }
    __syncthreads();

    const int64_t out_base = item * head_dim;
    for (int64_t dim_idx = threadIdx.x; dim_idx < head_dim; dim_idx += kCombineScalarThreads) {
        float acc = 0.0f;
        for (int64_t source_rank = 0; source_rank < world_size; ++source_rank) {
            const float w = weights[source_rank];
            if (w == 0.0f) {
                continue;
            }
            const int64_t source_item =
                ((parity * world_size + source_rank) * max_num_tokens + token_idx) *
                    heads_per_rank +
                head_idx;
            acc = fmaf(__ldcg(received_output + source_item * head_dim + dim_idx), w, acc);
        }
        apply_gate_and_store_scalar<OutMode>(acc, output_gate, output_dst, out_base + dim_idx);
    }
}

template <typename lse_t, int OutMode, int DcpWorld>
static Sm75Status launch_dcp_direct_multi(
    const Sm75DirectDcpArgs* args,
    const void* output_gate,
    void* output_dst,
    cudaStream_t cu_stream) {
    const int64_t ws = static_cast<int64_t>(args->world_size);
    const int64_t rk = static_cast<int64_t>(args->rank);
    const int64_t heads_per_rank = args->total_heads / ws;
    const int64_t local_rank_elems = args->num_tokens * heads_per_rank * args->head_dim;

    const bool no_alias =
        (static_cast<const void*>(args->partial_output) != static_cast<const void*>(output_dst));
    const bool dst_vec_ok =
        (OutMode == 0) ? is_aligned_16(output_dst) : is_aligned_8(output_dst);
    const bool gate_vec_ok =
        (OutMode == 0 || OutMode == 1) ? true
        : (OutMode == 2) ? is_aligned_8(output_gate)
                         : is_aligned_16(output_gate);
    const bool dispatch_vec4 =
        is_aligned_16(args->partial_output) && is_aligned_16(args->received_output);
    const bool can_vec4 = dispatch_vec4 && dst_vec_ok && gate_vec_ok;

    // Single-CTA fast path (1 launch total for Decode / small batch, skips self-copy).
    if (no_alias && can_vec4 && local_rank_elems <= kSingleCtaMaxRankElems) {
        dcp_direct_single_cta_a2a_combine_kernel<lse_t, OutMode, DcpWorld><<<
            1, kSingleCtaThreads, 0, cu_stream>>>(
            reinterpret_cast<const float4*>(args->partial_output),
            static_cast<const lse_t*>(args->partial_lse),
            args->seq_lens,
            args->query_start_loc,
            args->peer_output_ptrs,
            args->peer_lse_ptrs,
            args->peer_signal_ptrs,
            reinterpret_cast<const float4*>(args->received_output),
            args->received_lse,
            args->received_signal,
            args->epoch,
            output_gate,
            output_dst,
            ws,
            rk,
            args->num_tokens,
            args->max_num_tokens,
            args->num_seqs,
            heads_per_rank,
            args->head_dim,
            args->output_token_stride,
            args->lse_token_stride,
            args->is_lse_base_on_e);
        return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
    }

    // Multi-CTA path (Prefill up to max_num_tokens = 8192+ or unaligned/aliased buffers).
    const int64_t dispatch_blocks_64 = (no_alias ? (ws - 1) : ws) * args->num_tokens;
    const int64_t combine_blocks_64 = args->num_tokens * heads_per_rank;
    if (dispatch_blocks_64 <= 0 || dispatch_blocks_64 > 2147483647LL ||
        combine_blocks_64 <= 0 || combine_blocks_64 > 2147483647LL) {
        return SM75_ERR_INVALID_ARG;
    }

    const unsigned int dispatch_blocks = static_cast<unsigned int>(dispatch_blocks_64);
    if (no_alias && dispatch_vec4) {
        dispatch_output_lse_kernel<lse_t, true, true><<<dispatch_blocks, kExchangeThreads, 0, cu_stream>>>(
            args->partial_output,
            static_cast<const lse_t*>(args->partial_lse),
            args->seq_lens,
            args->query_start_loc,
            args->peer_output_ptrs,
            args->peer_lse_ptrs,
            args->epoch,
            ws,
            rk,
            args->num_tokens,
            args->max_num_tokens,
            args->num_seqs,
            heads_per_rank,
            args->head_dim,
            args->output_token_stride,
            args->lse_token_stride);
    } else if (no_alias) {
        dispatch_output_lse_kernel<lse_t, true, false><<<dispatch_blocks, kExchangeThreads, 0, cu_stream>>>(
            args->partial_output,
            static_cast<const lse_t*>(args->partial_lse),
            args->seq_lens,
            args->query_start_loc,
            args->peer_output_ptrs,
            args->peer_lse_ptrs,
            args->epoch,
            ws,
            rk,
            args->num_tokens,
            args->max_num_tokens,
            args->num_seqs,
            heads_per_rank,
            args->head_dim,
            args->output_token_stride,
            args->lse_token_stride);
    } else if (dispatch_vec4) {
        dispatch_output_lse_kernel<lse_t, false, true><<<dispatch_blocks, kExchangeThreads, 0, cu_stream>>>(
            args->partial_output,
            static_cast<const lse_t*>(args->partial_lse),
            args->seq_lens,
            args->query_start_loc,
            args->peer_output_ptrs,
            args->peer_lse_ptrs,
            args->epoch,
            ws,
            rk,
            args->num_tokens,
            args->max_num_tokens,
            args->num_seqs,
            heads_per_rank,
            args->head_dim,
            args->output_token_stride,
            args->lse_token_stride);
    } else {
        dispatch_output_lse_kernel<lse_t, false, false><<<dispatch_blocks, kExchangeThreads, 0, cu_stream>>>(
            args->partial_output,
            static_cast<const lse_t*>(args->partial_lse),
            args->seq_lens,
            args->query_start_loc,
            args->peer_output_ptrs,
            args->peer_lse_ptrs,
            args->epoch,
            ws,
            rk,
            args->num_tokens,
            args->max_num_tokens,
            args->num_seqs,
            heads_per_rank,
            args->head_dim,
            args->output_token_stride,
            args->lse_token_stride);
    }
    if (cudaGetLastError() != cudaSuccess) {
        return SM75_ERR_CUDA;
    }

    signal_wait_and_advance_epoch_kernel<<<1, 32, 0, cu_stream>>>(
        args->peer_signal_ptrs,
        args->received_signal,
        args->epoch,
        ws,
        rk,
        no_alias ? 1 : 0);
    if (cudaGetLastError() != cudaSuccess) {
        return SM75_ERR_CUDA;
    }

    const unsigned int combine_blocks = static_cast<unsigned int>(combine_blocks_64);
    if (!no_alias) {
        lse_combine_aliased_kernel<OutMode><<<combine_blocks, kCombineScalarThreads, 0, cu_stream>>>(
            args->received_output,
            args->received_lse,
            args->epoch,
            output_gate,
            output_dst,
            ws,
            args->max_num_tokens,
            heads_per_rank,
            args->head_dim,
            args->is_lse_base_on_e);
        return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
    }

    if (can_vec4) {
        lse_combine_vec4_kernel<lse_t, OutMode, DcpWorld><<<
            combine_blocks, kCombineVec4Threads, 0, cu_stream>>>(
            reinterpret_cast<const float4*>(args->partial_output),
            static_cast<const lse_t*>(args->partial_lse),
            args->seq_lens,
            args->query_start_loc,
            reinterpret_cast<const float4*>(args->received_output),
            args->received_lse,
            args->epoch,
            output_gate,
            output_dst,
            ws,
            rk,
            args->max_num_tokens,
            args->num_seqs,
            heads_per_rank,
            args->head_dim,
            args->output_token_stride,
            args->lse_token_stride,
            args->is_lse_base_on_e);
    } else {
        lse_combine_scalar_kernel<lse_t, OutMode><<<
            combine_blocks, kCombineScalarThreads, 0, cu_stream>>>(
            args->partial_output,
            static_cast<const lse_t*>(args->partial_lse),
            args->seq_lens,
            args->query_start_loc,
            args->received_output,
            args->received_lse,
            args->epoch,
            output_gate,
            output_dst,
            ws,
            rk,
            args->max_num_tokens,
            args->num_seqs,
            heads_per_rank,
            args->head_dim,
            args->output_token_stride,
            args->lse_token_stride,
            args->is_lse_base_on_e);
    }
    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}

template <typename lse_t, int OutMode>
static Sm75Status launch_dcp_direct_impl(
    const Sm75DirectDcpArgs* args,
    const void* output_gate,
    void* output_dst,
    cudaStream_t cu_stream) {
    if (args->world_size == 1) {
        const int64_t combine_blocks_64 = args->num_tokens * args->total_heads;
        if (combine_blocks_64 <= 0 || combine_blocks_64 > 2147483647LL) {
            return SM75_ERR_INVALID_ARG;
        }
        const bool dst_vec_ok =
            (OutMode == 0) ? is_aligned_16(output_dst) : is_aligned_8(output_dst);
        const bool gate_vec_ok =
            (OutMode == 0 || OutMode == 1) ? true
            : (OutMode == 2) ? is_aligned_8(output_gate)
                             : is_aligned_16(output_gate);
        const bool can_vec4 = is_aligned_16(args->partial_output) && dst_vec_ok && gate_vec_ok;
        const unsigned int blocks = static_cast<unsigned int>(combine_blocks_64);
        if (can_vec4) {
            dcp_direct_single_rank_kernel<lse_t, OutMode, true><<<
                blocks, kCombineVec4Threads, 0, cu_stream>>>(
                args->partial_output,
                static_cast<const lse_t*>(args->partial_lse),
                args->seq_lens,
                args->query_start_loc,
                output_gate,
                output_dst,
                args->num_seqs,
                args->total_heads,
                args->head_dim,
                args->output_token_stride,
                args->lse_token_stride);
        } else {
            dcp_direct_single_rank_kernel<lse_t, OutMode, false><<<
                blocks, kCombineScalarThreads, 0, cu_stream>>>(
                args->partial_output,
                static_cast<const lse_t*>(args->partial_lse),
                args->seq_lens,
                args->query_start_loc,
                output_gate,
                output_dst,
                args->num_seqs,
                args->total_heads,
                args->head_dim,
                args->output_token_stride,
                args->lse_token_stride);
        }
        return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
    }

    if (args->world_size == 4) {
        return launch_dcp_direct_multi<lse_t, OutMode, 4>(args, output_gate, output_dst, cu_stream);
    } else if (args->world_size == 2) {
        return launch_dcp_direct_multi<lse_t, OutMode, 2>(args, output_gate, output_dst, cu_stream);
    } else if (args->world_size == 8) {
        return launch_dcp_direct_multi<lse_t, OutMode, 8>(args, output_gate, output_dst, cu_stream);
    }
    return launch_dcp_direct_multi<lse_t, OutMode, 0>(args, output_gate, output_dst, cu_stream);
}

template <int OutMode>
static Sm75Status dispatch_dcp_by_lse_dtype(
    const Sm75DirectDcpArgs* args,
    const void* output_gate,
    void* output_dst,
    cudaStream_t cu_stream) {
    if (args->lse_dtype == SM75_DTYPE_F32) {
        return launch_dcp_direct_impl<float, OutMode>(args, output_gate, output_dst, cu_stream);
    } else if (args->lse_dtype == SM75_DTYPE_F16) {
        return launch_dcp_direct_impl<__half, OutMode>(args, output_gate, output_dst, cu_stream);
    } else if (args->lse_dtype == SM75_DTYPE_BF16) {
        return launch_dcp_direct_impl<__nv_bfloat16, OutMode>(
            args, output_gate, output_dst, cu_stream);
    }
    return SM75_ERR_UNSUPPORTED;
}

static Sm75Status validate_dcp_common_args(const Sm75DirectDcpArgs* args) {
    if (!args || !args->partial_output || !args->partial_lse) {
        return SM75_ERR_INVALID_ARG;
    }
    if (args->world_size < 1 || args->world_size > kMaxDcpWorld ||
        args->rank < 0 || args->rank >= args->world_size) {
        return SM75_ERR_INVALID_ARG;
    }
    if (args->world_size > 1) {
        if (!args->peer_output_ptrs || !args->peer_lse_ptrs || !args->peer_signal_ptrs ||
            !args->received_output || !args->received_lse || !args->received_signal ||
            !args->epoch) {
            return SM75_ERR_INVALID_ARG;
        }
        if (args->num_tokens > args->max_num_tokens) {
            return SM75_ERR_INVALID_ARG;
        }
    } else if (args->max_num_tokens > 0 && args->num_tokens > args->max_num_tokens) {
        return SM75_ERR_INVALID_ARG;
    }
    if (args->num_tokens <= 0 ||
        args->total_heads <= 0 || (args->total_heads % args->world_size) != 0 ||
        args->head_dim <= 0 || (args->head_dim % 8) != 0 ||
        args->output_token_stride < args->total_heads * args->head_dim ||
        (args->output_token_stride % 8) != 0 ||
        args->lse_token_stride < args->total_heads) {
        return SM75_ERR_INVALID_ARG;
    }
    if ((args->seq_lens == nullptr) != (args->query_start_loc == nullptr)) {
        return SM75_ERR_INVALID_ARG;
    }
    return SM75_OK;
}

__device__ __forceinline__ float dcp2_ex2_f32(float x) {
    float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y;
}
__host__ inline bool dcp2_ptr_array_is_device(const void* ptr) {
    cudaPointerAttributes attr{};
    if (cudaPointerGetAttributes(&attr, ptr) != cudaSuccess) { (void)cudaGetLastError(); return false; }
    return attr.type == cudaMemoryTypeDevice;
}
template <bool HAS_GATE>
__device__ __forceinline__ uint32_t dcp2_merge_h2_u32(uint32_t lu, uint32_t ru, uint32_t gu, float wl, float wr) {
    const float2 a = __half22float2(u32_to_half2(lu)), b = __half22float2(u32_to_half2(ru));
    float y0 = fmaf(wl, a.x, wr * b.x), y1 = fmaf(wl, a.y, wr * b.y);
    if constexpr (HAS_GATE) {
        const float2 g = __half22float2(u32_to_half2(gu));
        y0 *= __frcp_rn(1.0f + dcp2_ex2_f32(-g.x * 1.4426950408889634f));
        y1 *= __frcp_rn(1.0f + dcp2_ex2_f32(-g.y * 1.4426950408889634f));
    }
    return half2_to_u32(__float22half2_rn(make_float2(y0, y1)));
}
template <bool HAS_GATE>
__global__ void __launch_bounds__(128, 4)
dcp2_a2a_lse_reduce_fp16_gated_kernel(
    void* const* peer_o_dev, float* const* peer_lse_dev, const void* o_loc_h, const void* o_rem_h,
    const float* l_loc_h, const float* l_rem_h, const __half* __restrict__ gate_fp16, __half* __restrict__ out_fp16,
    int32_t dcp_rank, int32_t row_start, int32_t active_rows, int32_t num_q_heads, int32_t heads_per_rank, int32_t head_dim) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int64_t linear = static_cast<int64_t>(blockIdx.x) * 4 + warp;
    if (linear >= static_cast<int64_t>(active_rows) * heads_per_rank) return;
    const int32_t row = row_start + static_cast<int32_t>(linear / heads_per_rank);
    const int32_t h_local = static_cast<int32_t>(linear % heads_per_rank), h_global = dcp_rank * heads_per_rank + h_local;
    const __half *o_loc = static_cast<const __half*>(o_loc_h ? o_loc_h : peer_o_dev[dcp_rank]), *o_rem = static_cast<const __half*>(o_rem_h ? o_rem_h : peer_o_dev[1 - dcp_rank]);
    const float *l_loc = l_loc_h ? l_loc_h : peer_lse_dev[dcp_rank], *l_rem = l_rem_h ? l_rem_h : peer_lse_dev[1 - dcp_rank];
    float wl = 0.0f, wr = 0.0f;
    if (lane == 0) {
        const int64_t lo = (static_cast<int64_t>(row) * num_q_heads + h_global) * 2;
        const float m0 = __ldg(l_loc + lo), s0 = __ldg(l_loc + lo + 1), m1 = __ldcg(l_rem + lo), s1 = __ldcg(l_rem + lo + 1);
        const bool v0 = (s0 > 0.0f) && isfinite(m0) && (m0 > -1.0e30f), v1 = (s1 > 0.0f) && isfinite(m1) && (m1 > -1.0e30f);
        if (v0 && v1) {
            const float mx = fmaxf(m0, m1), a0 = s0 * dcp2_ex2_f32(m0 - mx), a1 = s1 * dcp2_ex2_f32(m1 - mx), dn = a0 + a1;
            if (dn > 0.0f) { const float inv = __frcp_rn(dn); wl = a0 * inv; wr = a1 * inv; }
        } else if (v0) { wl = 1.0f; } else if (v1) { wr = 1.0f; }
    }
    wl = __shfl_sync(0xffffffffu, wl, 0); wr = __shfl_sync(0xffffffffu, wr, 0);
    const int64_t ib = (static_cast<int64_t>(row) * num_q_heads + h_global) * head_dim, ob = (static_cast<int64_t>(row) * heads_per_rank + h_local) * head_dim;
    const bool vec8 = ((head_dim & 7) == 0) && (((reinterpret_cast<uintptr_t>(o_loc + ib) | reinterpret_cast<uintptr_t>(o_rem + ib) |
        reinterpret_cast<uintptr_t>(out_fp16 + ob) | (HAS_GATE ? reinterpret_cast<uintptr_t>(gate_fp16 + ob) : 0u)) & 15u) == 0u);
    if (vec8) {
        const uint4 *olv = reinterpret_cast<const uint4*>(o_loc + ib), *orv = reinterpret_cast<const uint4*>(o_rem + ib), *gv = HAS_GATE ? reinterpret_cast<const uint4*>(gate_fp16 + ob) : nullptr;
        uint4* dv = reinterpret_cast<uint4*>(out_fp16 + ob);
        for (int32_t v = lane; v < (head_dim >> 3); v += 32) {
            const uint4 a = (wl > 0.0f) ? __ldg(olv + v) : make_uint4(0u, 0u, 0u, 0u), b = (wr > 0.0f) ? __ldcg(orv + v) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 g = HAS_GATE ? __ldg(gv + v) : make_uint4(0u, 0u, 0u, 0u);
            dv[v] = make_uint4(dcp2_merge_h2_u32<HAS_GATE>(a.x, b.x, g.x, wl, wr), dcp2_merge_h2_u32<HAS_GATE>(a.y, b.y, g.y, wl, wr),
                               dcp2_merge_h2_u32<HAS_GATE>(a.z, b.z, g.z, wl, wr), dcp2_merge_h2_u32<HAS_GATE>(a.w, b.w, g.w, wl, wr));
        }
    } else {
        const unsigned short* or16 = reinterpret_cast<const unsigned short*>(o_rem + ib);
        for (int32_t d = lane; d < head_dim; d += 32) {
            float y = fmaf(wl, (wl > 0.0f) ? __half2float(__ldg(o_loc + ib + d)) : 0.0f,
                           wr * ((wr > 0.0f) ? __half2float(__ushort_as_half(__ldcg(or16 + d))) : 0.0f));
            if constexpr (HAS_GATE) y *= __frcp_rn(1.0f + dcp2_ex2_f32(-__half2float(__ldg(gate_fp16 + ob + d)) * 1.4426950408889634f));
            out_fp16[ob + d] = __float2half_rn(y);
        }
    }
}

}  // namespace

extern "C" Sm75Status sm75_dcp_direct_a2a_lse_reduce(
    const Sm75DirectDcpArgs* args, Sm75Stream stream) {
    const Sm75Status st = validate_dcp_common_args(args);
    if (st != SM75_OK) {
        return st;
    }
    if (!args->combined_output) {
        return SM75_ERR_INVALID_ARG;
    }
    return dispatch_dcp_by_lse_dtype<0>(
        args, nullptr, args->combined_output, static_cast<cudaStream_t>(stream));
}

extern "C" Sm75Status sm75_dcp_direct_a2a_lse_reduce_gated_fp16(
    const Sm75DirectDcpArgs* args,
    const void* output_gate,
    void* out_fp16,
    int32_t gate_mode,
    Sm75Stream stream) {
    const Sm75Status st = validate_dcp_common_args(args);
    if (st != SM75_OK) {
        return st;
    }
    if (!out_fp16) {
        return SM75_ERR_INVALID_ARG;
    }
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    if (gate_mode == -1) {
        return dispatch_dcp_by_lse_dtype<1>(args, nullptr, out_fp16, cu_stream);
    } else if (gate_mode == 0) {
        if (!output_gate) {
            return SM75_ERR_INVALID_ARG;
        }
        return dispatch_dcp_by_lse_dtype<2>(args, output_gate, out_fp16, cu_stream);
    } else if (gate_mode == 1) {
        if (!output_gate) {
            return SM75_ERR_INVALID_ARG;
        }
        return dispatch_dcp_by_lse_dtype<3>(args, output_gate, out_fp16, cu_stream);
    }
    return SM75_ERR_INVALID_ARG;
}

extern "C" Sm75Status sm75_dcp2_a2a_lse_reduce_fp16_gated(
    void* const* peer_o_fp16, float* const* peer_lse_f32_2, const void* gate_fp16, void* out_fp16,
    int32_t dcp_rank, int32_t num_queries, int32_t num_q_heads, int32_t head_dim,
    int32_t group_offset, int32_t group_count, Sm75Stream stream) {
    if (!peer_o_fp16 || !peer_lse_f32_2 || !out_fp16 || dcp_rank < 0 || dcp_rank > 1 ||
        num_queries < 0 || num_q_heads <= 0 || (num_q_heads & 1) != 0 || head_dim <= 0 || group_offset < 0) return SM75_ERR_INVALID_ARG;
    const int32_t row_start = group_offset * 4;
    if (num_queries == 0 || row_start >= num_queries) return SM75_OK;
    int32_t row_end = num_queries;
    if (group_count > 0) { const int64_t e = static_cast<int64_t>(group_offset + group_count) * 4; if (e < row_end) row_end = static_cast<int32_t>(e); }
    const int32_t active_rows = row_end - row_start;
    if (active_rows <= 0) return SM75_OK;
    const bool o_dev = dcp2_ptr_array_is_device(peer_o_fp16), l_dev = dcp2_ptr_array_is_device(peer_lse_f32_2);
    const void *o_loc_h = o_dev ? nullptr : peer_o_fp16[dcp_rank], *o_rem_h = o_dev ? nullptr : peer_o_fp16[1 - dcp_rank];
    const float *l_loc_h = l_dev ? nullptr : peer_lse_f32_2[dcp_rank], *l_rem_h = l_dev ? nullptr : peer_lse_f32_2[1 - dcp_rank];
    if ((!o_dev && (!o_loc_h || !o_rem_h)) || (!l_dev && (!l_loc_h || !l_rem_h))) return SM75_ERR_INVALID_ARG;
    const int32_t hpr = num_q_heads >> 1;
    const unsigned int blocks = static_cast<unsigned int>((static_cast<int64_t>(active_rows) * hpr + 3) / 4);
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    if (gate_fp16) dcp2_a2a_lse_reduce_fp16_gated_kernel<true><<<blocks, 128, 0, cu_stream>>>(peer_o_fp16, peer_lse_f32_2, o_loc_h, o_rem_h, l_loc_h, l_rem_h, static_cast<const __half*>(gate_fp16), static_cast<__half*>(out_fp16), dcp_rank, row_start, active_rows, num_q_heads, hpr, head_dim);
    else dcp2_a2a_lse_reduce_fp16_gated_kernel<false><<<blocks, 128, 0, cu_stream>>>(peer_o_fp16, peer_lse_f32_2, o_loc_h, o_rem_h, l_loc_h, l_rem_h, nullptr, static_cast<__half*>(out_fp16), dcp_rank, row_start, active_rows, num_q_heads, hpr, head_dim);
    return (cudaGetLastError() == cudaSuccess) ? SM75_OK : SM75_ERR_CUDA;
}
