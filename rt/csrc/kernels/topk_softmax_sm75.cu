// SPDX-License-Identifier: Apache-2.0
// Pure C-ABI SM75 warp-level fused top-k softmax with Watch Your Norms (Eq. 4)
// token_alpha norm calibration.
//
// Zero Local Memory Spill (LOCAL == 0 B) guarantee:
//   - Compile-time unrolled MAX_SLOTS (8 for E<=256, 16 for E<=512) keeps all
//     per-lane expert logits strictly in registers (no dynamic array indexing).
//   - Expert index is computed on the fly as (slot * 32 + lane), eliminating
//     the idxs[] register array entirely.
//   - Winning (top_exp, top_idx) buffers live in 1 KiB __shared__ memory per
//     block (4 warps * 32 * 8 B) instead of thread-local stack arrays.

#include "sm75_aot.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <stdint.h>

namespace {

constexpr int kWarpSize = 32;
constexpr int kWarpsPerBlock = 4;
constexpr int kMaxTopK = 32;

template <typename T>
__device__ __forceinline__ float to_float(T v);

template <>
__device__ __forceinline__ float to_float<float>(float v) {
    return v;
}

template <>
__device__ __forceinline__ float to_float<__half>(__half v) {
    return __half2float(v);
}

template <>
__device__ __forceinline__ float to_float<__nv_bfloat16>(__nv_bfloat16 v) {
    return __bfloat162float(v);
}

template <typename scalar_t, typename index_t, int MAX_SLOTS>
__global__ __launch_bounds__(kWarpSize * kWarpsPerBlock)
void fused_topk_softmax_token_alpha_kernel(
    const scalar_t* __restrict__ gating_output,
    float* __restrict__ topk_weights,
    index_t* __restrict__ topk_ids,
    int64_t num_tokens,
    int num_experts,
    int top_k,
    int k_train,
    float alpha_max) {
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t token = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + warp_in_block;
    if (token >= num_tokens) {
        return;
    }

    __shared__ float s_top_exp[kWarpsPerBlock][kMaxTopK];
    __shared__ int s_top_idx[kWarpsPerBlock][kMaxTopK];

    const scalar_t* row = gating_output + token * num_experts;

    // Strictly compile-time-indexed registers (0 B local memory spill).
    float vals[MAX_SLOTS];
#pragma unroll
    for (int i = 0; i < MAX_SLOTS; ++i) {
        const int e = i * kWarpSize + lane;
        vals[i] = (e < num_experts) ? to_float<scalar_t>(row[e]) : -CUDART_INF_F;
    }

    const int k_max = top_k > k_train ? top_k : k_train;
    float max_logit = 0.0f;
    float sum_r = 0.0f;
    float sum_train = 0.0f;

    for (int step = 0; step < k_max; ++step) {
        float best_val = -CUDART_INF_F;
        int best_idx = -1;
        int best_slot = -1;

#pragma unroll
        for (int i = 0; i < MAX_SLOTS; ++i) {
            const int e = i * kWarpSize + lane;
            const float v = vals[i];
            if (e < num_experts && (v > best_val || (v == best_val && (best_idx < 0 || e < best_idx)))) {
                best_val = v;
                best_idx = e;
                best_slot = i;
            }
        }

        // Warp-wide deterministic argmax (smaller expert id breaks ties).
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

        // Mask out winning element in owning lane via compile-time-indexed unroll.
        if (best_idx == w_idx && best_slot >= 0) {
#pragma unroll
            for (int i = 0; i < MAX_SLOTS; ++i) {
                if (i == best_slot) {
                    vals[i] = -CUDART_INF_F;
                }
            }
        }

        if (step == 0) {
            max_logit = w_val;
        }
        const float e_val = expf(w_val - max_logit);
        if (step < top_k) {
            if (lane == 0) {
                s_top_exp[warp_in_block][step] = e_val;
                s_top_idx[warp_in_block][step] = w_idx;
            }
            sum_r += e_val;
        }
        if (step < k_train) {
            sum_train += e_val;
        }
    }

    __syncwarp();

    float denom = fmaxf(sum_train, 1e-8f);
    if (alpha_max > 0.0f && sum_r > alpha_max * denom) {
        denom = sum_r / alpha_max;
    }
    const float inv_denom = 1.0f / fmaxf(denom, 1e-8f);

    float* out_w = topk_weights + token * top_k;
    index_t* out_id = topk_ids + token * top_k;
    if (lane < top_k) {
        out_w[lane] = s_top_exp[warp_in_block][lane] * inv_denom;
        out_id[lane] = static_cast<index_t>(s_top_idx[warp_in_block][lane]);
    }
}

template <typename scalar_t, typename index_t>
Sm75Status dispatch_slots(const Sm75TopkSoftmaxArgs* args, cudaStream_t stream) {
    const dim3 block(kWarpSize * kWarpsPerBlock);
    const dim3 grid(static_cast<unsigned int>((args->num_tokens + kWarpsPerBlock - 1) / kWarpsPerBlock));
    if (args->num_experts <= 256) {
        fused_topk_softmax_token_alpha_kernel<scalar_t, index_t, 8><<<grid, block, 0, stream>>>(
            static_cast<const scalar_t*>(args->gating_output),
            args->topk_weights,
            static_cast<index_t*>(args->topk_ids),
            args->num_tokens,
            args->num_experts,
            args->top_k,
            args->k_train,
            args->alpha_max);
    } else {
        fused_topk_softmax_token_alpha_kernel<scalar_t, index_t, 16><<<grid, block, 0, stream>>>(
            static_cast<const scalar_t*>(args->gating_output),
            args->topk_weights,
            static_cast<index_t*>(args->topk_ids),
            args->num_tokens,
            args->num_experts,
            args->top_k,
            args->k_train,
            args->alpha_max);
    }
    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}

template <typename index_t>
Sm75Status dispatch_gate(const Sm75TopkSoftmaxArgs* args, cudaStream_t stream) {
    switch (args->gate_dtype) {
        case SM75_DTYPE_F16:
            return dispatch_slots<__half, index_t>(args, stream);
        case SM75_DTYPE_F32:
            return dispatch_slots<float, index_t>(args, stream);
        case SM75_DTYPE_BF16:
            return dispatch_slots<__nv_bfloat16, index_t>(args, stream);
        default:
            return SM75_ERR_UNSUPPORTED;
    }
}

}  // namespace

extern "C" Sm75Status sm75_topk_softmax_token_alpha(const Sm75TopkSoftmaxArgs* args, Sm75Stream stream) {
    if (!args || !args->gating_output || !args->topk_weights || !args->topk_ids) {
        return SM75_ERR_INVALID_ARG;
    }
    if (args->num_tokens < 0 || args->num_experts <= 0 || args->num_experts > 512) {
        return SM75_ERR_INVALID_ARG;
    }
    if (args->top_k <= 0 || args->top_k > kMaxTopK || args->k_train <= 0 || args->k_train > kMaxTopK) {
        return SM75_ERR_INVALID_ARG;
    }
    if (args->top_k > args->num_experts || args->k_train > args->num_experts) {
        return SM75_ERR_INVALID_ARG;
    }
    if (args->num_tokens == 0) {
        return SM75_OK;
    }
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    if (args->id_dtype == SM75_DTYPE_I32) {
        return dispatch_gate<int32_t>(args, cu_stream);
    }
    if (args->id_dtype == SM75_DTYPE_I64) {
        return dispatch_gate<int64_t>(args, cu_stream);
    }
    return SM75_ERR_UNSUPPORTED;
}
