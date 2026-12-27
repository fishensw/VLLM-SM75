// SPDX-License-Identifier: Apache-2.0
// Pure C-ABI SM75 QSA Lower-Triangular Causal Indexer Scorer (Contract C-002):
//   sm75_qsa_indexer_causal_scores_fp16
// Computes lower triangle (k_pos <= max_k_blk) via SM75 m16n8k8 Tensor Cores
// (for num_heads == 4, head_dim <= 128, % 32 == 0) and skips upper-triangular
// tiles/warps entirely (writing -INF directly -> 50% FLOPs saved).
// SMEM = 8,832 B (8.63 KiB -> 4+ CTAs/SM), strictly 0 B LMEM + 0 B STACK.

#include "sm75_aot.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <math_constants.h>
#include <stdint.h>

namespace {

constexpr int kIdxMaxSmemQ = 2048;  // 4 KiB FP16 Q cache (Qwen4: 4 * 128 = 512)

__host__ __forceinline__ bool is_aligned_16(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

}  // namespace

namespace v0210_qsa_causal {

constexpr int kCausalThreads = 128;  // 4 warps
constexpr int kCausalTileQ = 8;      // 8 queries x 4 heads = 32 Q rows = 2x m16n8k8 M-tiles
constexpr int kCausalTileK = 32;     // 4 warps x 8 keys/warp

__device__ __forceinline__ void mma_m16n8k8_f16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t b0) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(b0));
}

__device__ __forceinline__ int32_t causal_max_k_pos(int32_t q_pos, int32_t compress_ratio) {
    if (q_pos < 0) {
        return -1;
    }
    return (compress_ratio > 1) ? (q_pos / compress_ratio) : q_pos;
}

__global__ __launch_bounds__(kCausalThreads, 4)
void qsa_indexer_causal_hmma_h4_kernel(
    const uint4* __restrict__ q_idx,
    const uint4* __restrict__ k_idx,
    const float* __restrict__ weights,
    float* __restrict__ scores_out,
    int32_t num_q,
    int32_t num_k,
    int32_t head_dim,
    int32_t q_start_pos,
    int32_t compress_ratio) {
    __shared__ __align__(16) uint4 s_q[32][17];  // 8,704 B
    __shared__ float s_w[32];                    //   128 B -> total 8,832 B (8.63 KiB)

    const int32_t q_base = static_cast<int32_t>(blockIdx.x) * kCausalTileQ;
    const int32_t k_base = static_cast<int32_t>(blockIdx.y) * kCausalTileK;
    if (q_base >= num_q || k_base >= num_k) {
        return;
    }
    const int32_t q_cnt = (num_q - q_base < kCausalTileQ) ? (num_q - q_base) : kCausalTileQ;
    const int32_t k_cnt = (num_k - k_base < kCausalTileK) ? (num_k - k_base) : kCausalTileK;
    const int tid = static_cast<int>(threadIdx.x);

    // Tile-level causal early skip: entire block lies strictly in the upper triangle!
    const int32_t max_q_pos = q_start_pos + q_base + q_cnt - 1;
    const int32_t max_k_blk_tile = causal_max_k_pos(max_q_pos, compress_ratio);
    if (k_base > max_k_blk_tile) {
        const int total_cells = q_cnt * k_cnt;
        for (int idx = tid; idx < total_cells; idx += kCausalThreads) {
            const int rq = idx / k_cnt;
            const int ck = idx - rq * k_cnt;
            scores_out[static_cast<int64_t>(q_base + rq) * num_k + (k_base + ck)] = -CUDART_INF_F;
        }
        return;
    }

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;  // 0..7
    const int t = lane & 3;   // 0..3

    const int32_t d_u4 = head_dim >> 3;     // 16 for d=128
    const int32_t d_steps = head_dim >> 5;  // 4 for d=128
    const int32_t q_rows = q_cnt * 4;
    const uint4 zero_u4 = make_uint4(0u, 0u, 0u, 0u);

    for (int32_t idx = tid; idx < 32 * 16; idx += kCausalThreads) {
        const int32_t r = idx >> 4;
        const int32_t c = idx & 15;
        uint4 v = zero_u4;
        if (r < q_rows && c < d_u4) {
            v = __ldg(q_idx + static_cast<int64_t>(q_base * 4 + r) * d_u4 + c);
        }
        s_q[r][c] = v;
    }
    if (tid < 32) {
        float wv = 1.0f;
        if (tid < q_rows && weights != nullptr) {
            wv = __ldg(weights + static_cast<int64_t>(q_base) * 4 + tid);
        }
        s_w[tid] = (tid < q_rows) ? wv : 0.0f;
    }
    __syncthreads();

    const int32_t warp_k_base = k_base + warp * 8;
    if (warp_k_base >= num_k) {
        return;
    }
    // Warp-level causal early skip when this warp's 8 keys all exceed max_k_blk_tile.
    if (warp_k_base > max_k_blk_tile) {
        const int32_t wk_cnt = (num_k - warp_k_base < 8) ? (num_k - warp_k_base) : 8;
        const int cells = q_cnt * wk_cnt;
        for (int idx = lane; idx < cells; idx += 32) {
            const int rq = idx / wk_cnt;
            const int ck = idx - rq * wk_cnt;
            scores_out[static_cast<int64_t>(q_base + rq) * num_k + (warp_k_base + ck)] = -CUDART_INF_F;
        }
        return;
    }

    const int32_t pos_g = warp_k_base + g;
    const bool k_valid = (pos_g < num_k) && (pos_g <= max_k_blk_tile);
    const uint4* k_row = k_valid ? (k_idx + static_cast<int64_t>(pos_g) * d_u4) : nullptr;

    float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
    float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;

    for (int32_t ds = 0; ds < d_steps; ++ds) {
        const int32_t c_u4 = ds * 4 + t;
        const uint4 kv = k_valid ? __ldg(k_row + c_u4) : zero_u4;
        const uint4 q0_lo = s_q[g][c_u4];
        const uint4 q0_hi = s_q[g + 8][c_u4];
        mma_m16n8k8_f16_f32(d0_0, d0_1, d0_2, d0_3, q0_lo.x, q0_hi.x, kv.x);
        mma_m16n8k8_f16_f32(d0_0, d0_1, d0_2, d0_3, q0_lo.y, q0_hi.y, kv.y);
        mma_m16n8k8_f16_f32(d0_0, d0_1, d0_2, d0_3, q0_lo.z, q0_hi.z, kv.z);
        mma_m16n8k8_f16_f32(d0_0, d0_1, d0_2, d0_3, q0_lo.w, q0_hi.w, kv.w);

        const uint4 q1_lo = s_q[16 + g][c_u4];
        const uint4 q1_hi = s_q[24 + g][c_u4];
        mma_m16n8k8_f16_f32(d1_0, d1_1, d1_2, d1_3, q1_lo.x, q1_hi.x, kv.x);
        mma_m16n8k8_f16_f32(d1_0, d1_1, d1_2, d1_3, q1_lo.y, q1_hi.y, kv.y);
        mma_m16n8k8_f16_f32(d1_0, d1_1, d1_2, d1_3, q1_lo.z, q1_hi.z, kv.z);
        mma_m16n8k8_f16_f32(d1_0, d1_1, d1_2, d1_3, q1_lo.w, q1_hi.w, kv.w);
    }

    // ReLU + per-(q, head) weight + 2-shuffle 4-head sum (xor 4, xor 8).
    float v0_0 = fmaxf(d0_0, 0.0f) * s_w[g];
    float v0_1 = fmaxf(d0_1, 0.0f) * s_w[g];
    float v0_2 = fmaxf(d0_2, 0.0f) * s_w[g + 8];
    float v0_3 = fmaxf(d0_3, 0.0f) * s_w[g + 8];
    float v1_0 = fmaxf(d1_0, 0.0f) * s_w[16 + g];
    float v1_1 = fmaxf(d1_1, 0.0f) * s_w[16 + g];
    float v1_2 = fmaxf(d1_2, 0.0f) * s_w[24 + g];
    float v1_3 = fmaxf(d1_3, 0.0f) * s_w[24 + g];

    v0_0 += __shfl_xor_sync(0xffffffffu, v0_0, 4); v0_0 += __shfl_xor_sync(0xffffffffu, v0_0, 8);
    v0_1 += __shfl_xor_sync(0xffffffffu, v0_1, 4); v0_1 += __shfl_xor_sync(0xffffffffu, v0_1, 8);
    v0_2 += __shfl_xor_sync(0xffffffffu, v0_2, 4); v0_2 += __shfl_xor_sync(0xffffffffu, v0_2, 8);
    v0_3 += __shfl_xor_sync(0xffffffffu, v0_3, 4); v0_3 += __shfl_xor_sync(0xffffffffu, v0_3, 8);
    v1_0 += __shfl_xor_sync(0xffffffffu, v1_0, 4); v1_0 += __shfl_xor_sync(0xffffffffu, v1_0, 8);
    v1_1 += __shfl_xor_sync(0xffffffffu, v1_1, 4); v1_1 += __shfl_xor_sync(0xffffffffu, v1_1, 8);
    v1_2 += __shfl_xor_sync(0xffffffffu, v1_2, 4); v1_2 += __shfl_xor_sync(0xffffffffu, v1_2, 8);
    v1_3 += __shfl_xor_sync(0xffffffffu, v1_3, 4); v1_3 += __shfl_xor_sync(0xffffffffu, v1_3, 8);

    const bool is_head0 = ((g & 3) == 0);
    if (is_head0) {
        const int32_t out_k0 = warp_k_base + t * 2 + 0;
        const int32_t out_k1 = out_k0 + 1;
        const int32_t t0 = (g >> 2);
        const int32_t t1 = t0 + 2;
        const int32_t t2 = t0 + 4;
        const int32_t t3 = t0 + 6;

        if (t0 < q_cnt) {
            const int32_t max_k = causal_max_k_pos(q_start_pos + q_base + t0, compress_ratio);
            float* dst = scores_out + static_cast<int64_t>(q_base + t0) * num_k;
            if (out_k0 < num_k) dst[out_k0] = (out_k0 <= max_k) ? v0_0 : -CUDART_INF_F;
            if (out_k1 < num_k) dst[out_k1] = (out_k1 <= max_k) ? v0_1 : -CUDART_INF_F;
        }
        if (t1 < q_cnt) {
            const int32_t max_k = causal_max_k_pos(q_start_pos + q_base + t1, compress_ratio);
            float* dst = scores_out + static_cast<int64_t>(q_base + t1) * num_k;
            if (out_k0 < num_k) dst[out_k0] = (out_k0 <= max_k) ? v0_2 : -CUDART_INF_F;
            if (out_k1 < num_k) dst[out_k1] = (out_k1 <= max_k) ? v0_3 : -CUDART_INF_F;
        }
        if (t2 < q_cnt) {
            const int32_t max_k = causal_max_k_pos(q_start_pos + q_base + t2, compress_ratio);
            float* dst = scores_out + static_cast<int64_t>(q_base + t2) * num_k;
            if (out_k0 < num_k) dst[out_k0] = (out_k0 <= max_k) ? v1_0 : -CUDART_INF_F;
            if (out_k1 < num_k) dst[out_k1] = (out_k1 <= max_k) ? v1_1 : -CUDART_INF_F;
        }
        if (t3 < q_cnt) {
            const int32_t max_k = causal_max_k_pos(q_start_pos + q_base + t3, compress_ratio);
            float* dst = scores_out + static_cast<int64_t>(q_base + t3) * num_k;
            if (out_k0 < num_k) dst[out_k0] = (out_k0 <= max_k) ? v1_2 : -CUDART_INF_F;
            if (out_k1 < num_k) dst[out_k1] = (out_k1 <= max_k) ? v1_3 : -CUDART_INF_F;
        }
    }
}

__global__ __launch_bounds__(kCausalThreads, 4)
void qsa_indexer_causal_general_kernel(
    const __half* __restrict__ q_idx,
    const __half* __restrict__ k_idx,
    const float* __restrict__ weights,
    float* __restrict__ scores_out,
    int32_t num_q,
    int32_t num_k,
    int32_t head_dim,
    int32_t num_heads,
    int32_t q_start_pos,
    int32_t compress_ratio) {
    __shared__ __align__(16) __half s_q[kIdxMaxSmemQ];

    const int32_t qi = static_cast<int32_t>(blockIdx.x);
    const int32_t k_base = static_cast<int32_t>(blockIdx.y) * kCausalTileK;
    if (qi >= num_q || k_base >= num_k) {
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int32_t max_k_blk = causal_max_k_pos(q_start_pos + qi, compress_ratio);
    const int32_t k_end = (k_base + kCausalTileK < num_k) ? (k_base + kCausalTileK) : num_k;
    float* out_row = scores_out + static_cast<int64_t>(qi) * num_k;

    // Tile-level causal skip: entire key tile is strictly above causal diagonal.
    if (k_base > max_k_blk) {
        for (int32_t kp = k_base + tid; kp < k_end; kp += kCausalThreads) {
            out_row[kp] = -CUDART_INF_F;
        }
        return;
    }

    const int32_t q_elems = num_heads * head_dim;
    const bool use_smem = (q_elems <= kIdxMaxSmemQ);
    const __half* q_row = q_idx + static_cast<int64_t>(qi) * q_elems;
    if (use_smem) {
        for (int32_t i = tid; i < q_elems; i += kCausalThreads) {
            s_q[i] = __ldg(q_row + i);
        }
        __syncthreads();
    }
    const __half* q_src = use_smem ? s_q : q_row;

    for (int32_t kp = k_base + warp; kp < k_end; kp += 4) {
        if (kp > max_k_blk) {
            if (lane == 0) {
                out_row[kp] = -CUDART_INF_F;
            }
            continue;
        }
        const __half* k_row = k_idx + static_cast<int64_t>(kp) * head_dim;
        float score_sum = 0.0f;
        for (int32_t h = 0; h < num_heads; ++h) {
            const __half* qh = q_src + static_cast<int64_t>(h) * head_dim;
            float dot = 0.0f;
            for (int32_t d = lane; d < head_dim; d += 32) {
                dot = fmaf(__half2float(qh[d]), __half2float(__ldg(k_row + d)), dot);
            }
            dot = warp_reduce_sum(dot);
            const float w =
                (weights != nullptr) ? __ldg(weights + static_cast<int64_t>(qi) * num_heads + h) : 1.0f;
            score_sum = fmaf(fmaxf(dot, 0.0f), w, score_sum);
        }
        if (lane == 0) {
            out_row[kp] = score_sum;
        }
    }
}

}  // namespace v0210_qsa_causal

extern "C" Sm75Status sm75_qsa_indexer_causal_scores_fp16(
    const void* q_idx,
    const void* k_idx,
    const float* weights,
    float* scores_out,
    int32_t num_q,
    int32_t num_k,
    int32_t head_dim,
    int32_t num_heads,
    int32_t q_start_pos,
    int32_t compress_ratio,
    Sm75Stream stream) {
    if (num_q < 0 || num_k < 0 || head_dim <= 0 || num_heads <= 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (num_q == 0 || num_k == 0) {
        return SM75_OK;
    }
    if (q_idx == nullptr || k_idx == nullptr || scores_out == nullptr) {
        return SM75_ERR_INVALID_ARG;
    }

    const int32_t eff_ratio = (compress_ratio > 1) ? compress_ratio : 1;
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    const bool fast_hmma =
        (num_heads == 4) &&
        (head_dim <= 128) &&
        ((head_dim % 32) == 0) &&
        is_aligned_16(q_idx) &&
        is_aligned_16(k_idx);

    const unsigned int k_tiles =
        static_cast<unsigned int>((num_k + v0210_qsa_causal::kCausalTileK - 1) /
                                  v0210_qsa_causal::kCausalTileK);
    if (fast_hmma) {
        const unsigned int q_tiles =
            static_cast<unsigned int>((num_q + v0210_qsa_causal::kCausalTileQ - 1) /
                                      v0210_qsa_causal::kCausalTileQ);
        const dim3 grid(q_tiles, k_tiles);
        v0210_qsa_causal::qsa_indexer_causal_hmma_h4_kernel
            <<<grid, v0210_qsa_causal::kCausalThreads, 0, cu_stream>>>(
                static_cast<const uint4*>(q_idx),
                static_cast<const uint4*>(k_idx),
                weights,
                scores_out,
                num_q,
                num_k,
                head_dim,
                q_start_pos,
                eff_ratio);
    } else {
        const dim3 grid(static_cast<unsigned int>(num_q), k_tiles);
        v0210_qsa_causal::qsa_indexer_causal_general_kernel
            <<<grid, v0210_qsa_causal::kCausalThreads, 0, cu_stream>>>(
                static_cast<const __half*>(q_idx),
                static_cast<const __half*>(k_idx),
                weights,
                scores_out,
                num_q,
                num_k,
                head_dim,
                num_heads,
                q_start_pos,
                eff_ratio);
    }
    return (cudaGetLastError() == cudaSuccess) ? SM75_OK : SM75_ERR_CUDA;
}
