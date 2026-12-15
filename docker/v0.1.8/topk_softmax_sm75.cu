// SPDX-License-Identifier: Apache-2.0
// Fused SM75 warp-level top-k softmax with Watch Your Norms (Eq. 4) token_alpha
// norm calibration: single kernel launch, zero extra global memory traffic,
// CUDA-graph safe, zero CPU sync.
//
// Mathematical equivalence:
//   standard top-r renormalized weight:  w_i = p_i / sum_{j in top-r} p_j
//   Eq. 4 token_alpha scaling:           alpha = min(sum_r / sum_train, alpha_max)
//   fused result:                        w_i * alpha = p_i / max(sum_train, sum_r / alpha_max)
// Since softmax denominator Z cancels in numerator and denominator, we only
// extract top-max(r, k_train) logits in registers using expf(z - z_max).

#include <torch/extension.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

namespace {

constexpr int kWarpSize = 32;
constexpr int kWarpsPerBlock = 4;
constexpr int kMaxExpertsPerThread = 16;  // Supports up to 512 experts per token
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

template <typename scalar_t, typename index_t>
__global__ void fused_topk_softmax_token_alpha_kernel(
    const scalar_t* __restrict__ gating_output,
    float* __restrict__ topk_weights,
    index_t* __restrict__ topk_ids,
    int64_t num_tokens,
    int num_experts,
    int top_k,
    int k_train,
    float alpha_max) {
    const int warp_in_block = threadIdx.x / kWarpSize;
    const int lane = threadIdx.x & (kWarpSize - 1);
    const int64_t token = static_cast<int64_t>(blockIdx.x) * kWarpsPerBlock + warp_in_block;
    if (token >= num_tokens) {
        return;
    }

    const scalar_t* row = gating_output + token * num_experts;
    float vals[kMaxExpertsPerThread];
    int idxs[kMaxExpertsPerThread];
    int count = 0;

    for (int e = lane; e < num_experts; e += kWarpSize) {
        vals[count] = to_float<scalar_t>(row[e]);
        idxs[count] = e;
        ++count;
    }

    const int k_max = top_k > k_train ? top_k : k_train;
    float top_exp[kMaxTopK];
    int top_idx[kMaxTopK];
    float max_logit = 0.0f;
    float sum_r = 0.0f;
    float sum_train = 0.0f;

    for (int step = 0; step < k_max; ++step) {
        // Local argmax across this lane's registers
        float best_val = -CUDART_INF_F;
        int best_idx = -1;
        int best_slot = -1;
        for (int i = 0; i < count; ++i) {
            float v = vals[i];
            if (v > best_val || (v == best_val && idxs[i] < best_idx)) {
                best_val = v;
                best_idx = idxs[i];
                best_slot = i;
            }
        }

        // Warp-wide argmax reduction (deterministic tie-break: smaller expert id wins)
        float w_val = best_val;
        int w_idx = best_idx;
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            float o_val = __shfl_xor_sync(0xffffffffu, w_val, offset);
            int o_idx = __shfl_xor_sync(0xffffffffu, w_idx, offset);
            if (o_val > w_val || (o_val == w_val && o_idx >= 0 && (w_idx < 0 || o_idx < w_idx))) {
                w_val = o_val;
                w_idx = o_idx;
            }
        }

        // Mask out the winning element in its owning lane
        if (best_slot >= 0 && best_idx == w_idx) {
            vals[best_slot] = -CUDART_INF_F;
        }

        if (step == 0) {
            max_logit = w_val;
        }
        const float e_val = expf(w_val - max_logit);
        if (step < top_k) {
            top_exp[step] = e_val;
            top_idx[step] = w_idx;
            sum_r += e_val;
        }
        if (step < k_train) {
            sum_train += e_val;
        }
    }

    float denom = fmaxf(sum_train, 1e-8f);
    if (alpha_max > 0.0f && sum_r > alpha_max * denom) {
        denom = sum_r / alpha_max;
    }
    const float inv_denom = 1.0f / fmaxf(denom, 1e-8f);

    float* out_w = topk_weights + token * top_k;
    index_t* out_id = topk_ids + token * top_k;
    if (lane < top_k) {
        out_w[lane] = top_exp[lane] * inv_denom;
        out_id[lane] = static_cast<index_t>(top_idx[lane]);
    }
}

void fused_topk_softmax_token_alpha(
    torch::Tensor topk_weights,
    torch::Tensor topk_ids,
    torch::Tensor gating_output,
    int64_t k_train,
    double alpha_max) {
    TORCH_CHECK(gating_output.is_cuda(), "gating_output must be CUDA");
    TORCH_CHECK(topk_weights.is_cuda() && topk_ids.is_cuda(), "outputs must be CUDA");
    TORCH_CHECK(gating_output.dim() == 2 && gating_output.is_contiguous(), "gating_output must be contiguous 2D");
    TORCH_CHECK(topk_weights.dtype() == torch::kFloat32 && topk_weights.is_contiguous(), "topk_weights must be contiguous float32");
    TORCH_CHECK(topk_ids.is_contiguous(), "topk_ids must be contiguous");

    const int64_t num_tokens = gating_output.size(0);
    const int num_experts = static_cast<int>(gating_output.size(1));
    const int top_k = static_cast<int>(topk_weights.size(1));
    const int kt = static_cast<int>(k_train);

    TORCH_CHECK(num_experts > 0 && num_experts <= kWarpSize * kMaxExpertsPerThread,
                "num_experts must be in (0, 512], got ", num_experts);
    TORCH_CHECK(top_k > 0 && top_k <= kMaxTopK && kt > 0 && kt <= kMaxTopK,
                "top_k and k_train must be in (0, 32]");
    TORCH_CHECK(top_k <= num_experts && kt <= num_experts,
                "top_k and k_train must not exceed num_experts");
    if (num_tokens == 0) {
        return;
    }

    const at::cuda::CUDAGuard device_guard(gating_output.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
    const dim3 block(kWarpSize * kWarpsPerBlock);
    const dim3 grid(static_cast<unsigned int>((num_tokens + kWarpsPerBlock - 1) / kWarpsPerBlock));
    const float amax = static_cast<float>(alpha_max);

    auto launch_for_index = [&](auto* id_ptr) {
        using index_t = std::remove_pointer_t<decltype(id_ptr)>;
        if (gating_output.dtype() == torch::kFloat16) {
            fused_topk_softmax_token_alpha_kernel<__half, index_t><<<grid, block, 0, stream>>>(
                reinterpret_cast<const __half*>(gating_output.data_ptr<at::Half>()),
                topk_weights.data_ptr<float>(),
                id_ptr,
                num_tokens,
                num_experts,
                top_k,
                kt,
                amax);
        } else if (gating_output.dtype() == torch::kFloat32) {
            fused_topk_softmax_token_alpha_kernel<float, index_t><<<grid, block, 0, stream>>>(
                gating_output.data_ptr<float>(),
                topk_weights.data_ptr<float>(),
                id_ptr,
                num_tokens,
                num_experts,
                top_k,
                kt,
                amax);
        } else if (gating_output.dtype() == torch::kBFloat16) {
            fused_topk_softmax_token_alpha_kernel<__nv_bfloat16, index_t><<<grid, block, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(gating_output.data_ptr<at::BFloat16>()),
                topk_weights.data_ptr<float>(),
                id_ptr,
                num_tokens,
                num_experts,
                top_k,
                kt,
                amax);
        } else {
            TORCH_CHECK(false, "Unsupported gating_output dtype: ", gating_output.dtype());
        }
    };

    if (topk_ids.dtype() == torch::kInt32) {
        launch_for_index(topk_ids.data_ptr<int32_t>());
    } else if (topk_ids.dtype() == torch::kInt64) {
        launch_for_index(topk_ids.data_ptr<int64_t>());
    } else {
        TORCH_CHECK(false, "Unsupported topk_ids dtype: ", topk_ids.dtype());
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fused_topk_softmax_token_alpha", &fused_topk_softmax_token_alpha,
          "SM75 fused warp-level top-k softmax with Watch Your Norms token_alpha calibration");
}
