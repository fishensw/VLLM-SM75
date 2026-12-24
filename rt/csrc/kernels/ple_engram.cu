// SPDX-License-Identifier: Apache-2.0
// Pure C-ABI SM75 Qwen4 PLE / Engram kernels (ZERO PyTorch / Python deps).
// Guaranteed LOCAL == 0 B and 100% CUDA Graph capture safe.
//
// Tensor layouts:
//   sm75_ple_engram_gate_fuse_fp16:
//     hidden, engram_embed, out_hidden: FP16 [num_tokens, hidden_size]
//     w_k, w_v: optional FP16 [hidden_size] channel-wise key/value scales
//               (identity 1.0 when nullptr)
//     rms_h_weight, rms_e_weight: optional FP16 [hidden_size] RMSNorm weights
//                                 (1.0 when nullptr)
//     Formula:
//       k_i = e_i * w_k[i], v_i = e_i * w_v[i]
//       norm_h = rmsnorm(hidden, rms_h_weight, eps)
//       norm_e = rmsnorm(k_proj, rms_e_weight, eps)
//       gate = sigmoid(dot(norm_h, norm_e) / sqrt(H))
//       out_hidden[t, i] = hidden[t, i] + gate * v_i
//
//   sm75_ple_dilated_conv1d_fp16:
//     x_in, y_out:   FP16 [num_tokens, channels]
//     conv_weight:   FP16 [channels, kernel_size] (k=0 oldest, k=K-1 newest)
//     conv_state:    optional FP16 [num_slots, (kernel_size - 1) * dilation, channels]
//     state_indices: optional I32 [num_seqs] (defaults to seq index when nullptr; <0 skips state)
//     cu_seqlens:    optional I32 [num_seqs + 1] for varlen prefill (single seq when nullptr)

#include "sm75_aot.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int kGateThreads = 256;
constexpr int kGateWarps = kGateThreads / 32;
constexpr int kConvThreads = 256;
constexpr int kMaxKernelSize = 8;

__device__ __forceinline__ float warp_reduce_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ float block_reduce_sum(float v, float* smem_warps) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    v = warp_reduce_sum(v);
    if (lane == 0) {
        smem_warps[warp] = v;
    }
    __syncthreads();
    float total = 0.0f;
    if (warp == 0) {
        const float wv = (lane < kGateWarps) ? smem_warps[lane] : 0.0f;
        total = warp_reduce_sum(wv);
    }
    return total;
}

struct SeqRange {
    int32_t seq;
    int32_t start;
    int32_t end;
};

// Find sequence index s such that cu_seqlens[s] <= token < cu_seqlens[s + 1].
// Never reads past cu_seqlens[num_seqs] because token < num_tokens == cu_seqlens[num_seqs].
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
// 1. PLE / Engram RMSNorm + Cosine/Dot Scalar Gate + Fused Residual
// =========================================================================
__global__ __launch_bounds__(kGateThreads)
void ple_engram_gate_fuse_kernel(
    const __half* __restrict__ hidden,
    const __half* __restrict__ engram_embed,
    const __half* __restrict__ w_k,
    const __half* __restrict__ w_v,
    const __half* __restrict__ rms_h_weight,
    const __half* __restrict__ rms_e_weight,
    __half* __restrict__ out_hidden,
    int64_t num_tokens,
    int32_t hidden_size,
    float eps) {
    __shared__ float s_reduce_h[kGateWarps];
    __shared__ float s_reduce_e[kGateWarps];
    __shared__ float s_reduce_dot[kGateWarps];
    __shared__ float s_gate;

    const int64_t t = static_cast<int64_t>(blockIdx.x);
    if (t >= num_tokens) {
        return;
    }

    const int tid = threadIdx.x;
    const __half* h_row = hidden + t * hidden_size;
    const __half* e_row = engram_embed + t * hidden_size;
    __half* out_row = out_hidden + t * hidden_size;

    // Pass 1: compute sum_sq(h), sum_sq(k_proj), and weighted dot(h * rw_h, k_proj * rw_e).
    // Note: dot(h * rrms_h * rw_h, k * rrms_e * rw_e) == rrms_h * rrms_e * dot(h * rw_h, k * rw_e),
    // which eliminates an entire extra global-memory pass!
    float sq_h = 0.0f;
    float sq_e = 0.0f;
    float raw_dot = 0.0f;

    for (int32_t i = tid; i < hidden_size; i += kGateThreads) {
        const float hv = __half2float(h_row[i]);
        const float ev = __half2float(e_row[i]);
        const float kv = (w_k != nullptr) ? (ev * __half2float(w_k[i])) : ev;
        const float rwh = (rms_h_weight != nullptr) ? __half2float(rms_h_weight[i]) : 1.0f;
        const float rwe = (rms_e_weight != nullptr) ? __half2float(rms_e_weight[i]) : 1.0f;
        sq_h += hv * hv;
        sq_e += kv * kv;
        raw_dot += (hv * rwh) * (kv * rwe);
    }

    const float total_sq_h = block_reduce_sum(sq_h, s_reduce_h);
    const float total_sq_e = block_reduce_sum(sq_e, s_reduce_e);
    const float total_dot = block_reduce_sum(raw_dot, s_reduce_dot);

    if (tid == 0) {
        const float inv_h = 1.0f / static_cast<float>(hidden_size);
        const float rrms_h = rsqrtf(total_sq_h * inv_h + eps);
        const float rrms_e = rsqrtf(total_sq_e * inv_h + eps);
        const float scaled_dot = (total_dot * rrms_h * rrms_e) * rsqrtf(static_cast<float>(hidden_size));
        s_gate = 1.0f / (1.0f + expf(-scaled_dot));
    }
    __syncthreads();

    const float gate = s_gate;

    // Pass 2: fused residual write hidden + gate * v_proj.
    for (int32_t i = tid; i < hidden_size; i += kGateThreads) {
        const float hv = __half2float(h_row[i]);
        const float ev = __half2float(e_row[i]);
        const float vv = (w_v != nullptr) ? (ev * __half2float(w_v[i])) : ev;
        out_row[i] = __float2half_rn(hv + gate * vv);
    }
}

// =========================================================================
// 2. PLE Causal Dilated 1D Depthwise Convolution (kernel_size <= 8, dilation >= 1)
// =========================================================================

// Decode single-step kernel (is_prefill == 0): computes output & shifts ring state in 1 pass.
__global__ __launch_bounds__(kConvThreads)
void ple_dilated_conv1d_decode_kernel(
    const __half* __restrict__ x_in,
    const __half* __restrict__ conv_weight,
    __half* __restrict__ conv_state,
    const int32_t* __restrict__ state_indices,
    __half* __restrict__ y_out,
    int32_t num_tokens,
    int32_t channels,
    int32_t kernel_size,
    int32_t dilation) {
    const int32_t t = static_cast<int32_t>(blockIdx.x);
    const int32_t c = static_cast<int32_t>(blockIdx.y) * kConvThreads + threadIdx.x;
    if (t >= num_tokens || c >= channels) {
        return;
    }

    const int32_t state_len = (kernel_size - 1) * dilation;
    const int32_t slot = (state_indices != nullptr) ? state_indices[t] : t;
    const bool has_state = (conv_state != nullptr) && (slot >= 0) && (state_len > 0);
    __half* slot_state = has_state
                             ? (conv_state + static_cast<int64_t>(slot) * state_len * channels)
                             : nullptr;
    const __half* w_row = conv_weight + static_cast<int64_t>(c) * kernel_size;

    const __half x_cur_h = x_in[static_cast<int64_t>(t) * channels + c];
    const float x_cur = __half2float(x_cur_h);

    float acc = 0.0f;
    for (int32_t k = 0; k < kernel_size - 1; ++k) {
        const float tap = has_state
                              ? __half2float(slot_state[static_cast<int64_t>(k * dilation) * channels + c])
                              : 0.0f;
        acc += tap * __half2float(w_row[k]);
    }
    acc += x_cur * __half2float(w_row[kernel_size - 1]);
    y_out[static_cast<int64_t>(t) * channels + c] = __float2half_rn(acc);

    // Shift state left by 1 and append current input token at state_len - 1.
    if (has_state) {
        for (int32_t s = 0; s < state_len - 1; ++s) {
            slot_state[static_cast<int64_t>(s) * channels + c] =
                slot_state[static_cast<int64_t>(s + 1) * channels + c];
        }
        slot_state[static_cast<int64_t>(state_len - 1) * channels + c] = x_cur_h;
    }
}

// Prefill pass 1: read-only access to initial conv_state + x_in across all varlen tokens.
__global__ __launch_bounds__(kConvThreads)
void ple_dilated_conv1d_prefill_fwd_kernel(
    const __half* __restrict__ x_in,
    const __half* __restrict__ conv_weight,
    const __half* __restrict__ conv_state,
    const int32_t* __restrict__ state_indices,
    const int32_t* __restrict__ cu_seqlens,
    __half* __restrict__ y_out,
    int32_t num_tokens,
    int32_t channels,
    int32_t kernel_size,
    int32_t dilation) {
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

    const int32_t c = static_cast<int32_t>(blockIdx.y) * kConvThreads + threadIdx.x;
    if (c >= channels) {
        return;
    }

    const int32_t seq = s_seq;
    const int32_t j = t - s_seq_start;
    const int32_t state_len = (kernel_size - 1) * dilation;
    const int32_t slot = (state_indices != nullptr) ? state_indices[seq] : seq;
    const bool has_state = (conv_state != nullptr) && (slot >= 0) && (state_len > 0);
    const __half* slot_state = has_state
                                   ? (conv_state + static_cast<int64_t>(slot) * state_len * channels)
                                   : nullptr;
    const __half* w_row = conv_weight + static_cast<int64_t>(c) * kernel_size;

    float acc = 0.0f;
    for (int32_t k = 0; k < kernel_size; ++k) {
        const int32_t h = j + k * dilation;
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
    y_out[static_cast<int64_t>(t) * channels + c] = __float2half_rn(acc);
}

// Prefill pass 2: commit updated conv_state for each sequence's unique tail token (t == seq_end - 1).
__global__ __launch_bounds__(kConvThreads)
void ple_dilated_conv1d_prefill_state_update_kernel(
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

    const int32_t c = static_cast<int32_t>(blockIdx.y) * kConvThreads + threadIdx.x;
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
    // Ascending i is RAW-safe in-place because m = i + seq_len > i for all seq_len >= 1.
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

}  // namespace

extern "C" Sm75Status sm75_ple_engram_gate_fuse_fp16(
    const void* hidden, const void* engram_embed, const void* w_k, const void* w_v,
    const void* rms_h_weight, const void* rms_e_weight, void* out_hidden,
    int64_t num_tokens, int32_t hidden_size, float eps, Sm75Stream stream) {
    if (!hidden || !engram_embed || !out_hidden || num_tokens < 0 || hidden_size <= 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (num_tokens == 0) {
        return SM75_OK;
    }
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    const dim3 grid(static_cast<unsigned int>(num_tokens));
    ple_engram_gate_fuse_kernel<<<grid, kGateThreads, 0, cu_stream>>>(
        static_cast<const __half*>(hidden),
        static_cast<const __half*>(engram_embed),
        static_cast<const __half*>(w_k),
        static_cast<const __half*>(w_v),
        static_cast<const __half*>(rms_h_weight),
        static_cast<const __half*>(rms_e_weight),
        static_cast<__half*>(out_hidden),
        num_tokens,
        hidden_size,
        eps);
    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_ple_dilated_conv1d_fp16(
    const void* x_in, const void* conv_weight, void* conv_state,
    const int32_t* state_indices, void* y_out, int32_t num_tokens,
    int32_t channels, int32_t kernel_size, int32_t dilation,
    int32_t is_prefill, const int32_t* cu_seqlens, Sm75Stream stream) {
    if (!x_in || !conv_weight || !y_out || num_tokens < 0 || channels <= 0 ||
        kernel_size <= 0 || kernel_size > kMaxKernelSize || dilation <= 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (num_tokens == 0) {
        return SM75_OK;
    }

    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    const dim3 grid(static_cast<unsigned int>(num_tokens),
                    static_cast<unsigned int>((channels + kConvThreads - 1) / kConvThreads));

    if (!is_prefill) {
        ple_dilated_conv1d_decode_kernel<<<grid, kConvThreads, 0, cu_stream>>>(
            static_cast<const __half*>(x_in),
            static_cast<const __half*>(conv_weight),
            static_cast<__half*>(conv_state),
            state_indices,
            static_cast<__half*>(y_out),
            num_tokens,
            channels,
            kernel_size,
            dilation);
        return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
    }

    ple_dilated_conv1d_prefill_fwd_kernel<<<grid, kConvThreads, 0, cu_stream>>>(
        static_cast<const __half*>(x_in),
        static_cast<const __half*>(conv_weight),
        static_cast<const __half*>(conv_state),
        state_indices,
        cu_seqlens,
        static_cast<__half*>(y_out),
        num_tokens,
        channels,
        kernel_size,
        dilation);
    if (cudaGetLastError() != cudaSuccess) {
        return SM75_ERR_CUDA;
    }

    const int32_t state_len = (kernel_size - 1) * dilation;
    if (conv_state != nullptr && state_len > 0) {
        ple_dilated_conv1d_prefill_state_update_kernel<<<grid, kConvThreads, 0, cu_stream>>>(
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
