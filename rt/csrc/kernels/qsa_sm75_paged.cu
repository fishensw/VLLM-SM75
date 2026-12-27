// SPDX-License-Identifier: Apache-2.0
// Pure C-ABI SM75 WMMA QSA Sparse Paged Attention (FP16 / FP8 / NVFP4 144B) +
// Pure CUDA Split-K Merge (replaces Triton _qsa_merge_splitk_kernel). ZERO PyTorch deps.
#include "sm75_aot.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

#include <cmath>
#include <cstdint>

#define QSA_BLOCK_M 8
#define QSA_BLOCK_N 32
#define QSA_HEAD_DIM 256
#define QSA_STRIDE 264  // 256 + 8 padding halfs; 528 B rows = 33 * 16 B (aligned)

namespace {

using namespace nvcuda::wmma;

__device__ __forceinline__ float shfl_xor_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return v;
}

__device__ __forceinline__ float shfl_xor_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ void decode_nvfp4_word_to_dst(
    uint32_t word, half2 scale, half2* dst_pairs) {
    constexpr uint32_t fp16_high_bytes_0_3 = 0x3e3c3800u;
    constexpr uint32_t fp16_high_bytes_4_7 = 0x46444240u;
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        const uint32_t packed = (word >> (b * 8)) & 0xffu;
        const uint32_t selector = ((packed & 7u) << 4) | ((packed & 0x70u) << 8);
        const uint32_t magnitude =
            __byte_perm(fp16_high_bytes_0_3, fp16_high_bytes_4_7, selector) & 0xff00ff00u;
        const uint32_t bits = magnitude | ((packed & 8u) << 12) | ((packed & 0x80u) << 24);
        const __half2_raw unpacked{
            static_cast<unsigned short>(bits),
            static_cast<unsigned short>(bits >> 16)};
        dst_pairs[b] = __hmul2(scale, half2(unpacked));
    }
}

__device__ __forceinline__ void decode_fp8_word_to_smem(
    uint32_t word, const half* lut, half2* dst_pairs) {
    const half h0 = lut[(word >> 0) & 0xffu];
    const half h1 = lut[(word >> 8) & 0xffu];
    const half h2 = lut[(word >> 16) & 0xffu];
    const half h3 = lut[(word >> 24) & 0xffu];
    dst_pairs[0] = __halves2half2(h0, h1);
    dst_pairs[1] = __halves2half2(h2, h3);
}

struct GatherCtx {
    const void* cache;
    const half* lut;
    unsigned char* valid_smem;
    half (*kv_smem)[QSA_STRIDE];
    const int* indices;
    long long stride_indices_row;
    const int* block_table;
    long long stride_table_req;
    int row;
    int tile;
    int TOPK;
    int PAGE_SIZE;
    int PAGE_TABLE_WIDTH;
    int num_cache_blocks;
    long long stride_block;
    long long stride_token;
    long long stride_head;
    int kv_head;
    int safe_request;
    bool valid_request;
};

// Gather one BLOCK_N=32 token tile of K (or V) into KV_smem.
// Register-only byte unpacking (never takes &raw or local arrays) -> guaranteed 0 B LMEM.
template <int KV_FORMAT>
__device__ __forceinline__ void gather_kv_tile(const GatherCtx& ctx, int tid) {
    const int n = tid >> 2;
    const int d0 = (tid & 3) * 64;
    const int column = ctx.tile * QSA_BLOCK_N + n;

    int logical_token = -1;
    if (column < ctx.TOPK) {
        logical_token = ctx.indices[static_cast<long long>(ctx.row) * ctx.stride_indices_row + column];
    }
    const int safe_token = max(logical_token, 0);
    const int logical_page = safe_token / ctx.PAGE_SIZE;
    const int page_offset = safe_token % ctx.PAGE_SIZE;
    bool valid = ctx.valid_request && (logical_token >= 0) &&
                 (logical_page < ctx.PAGE_TABLE_WIDTH);
    int physical_page = -1;
    if (valid) {
        physical_page = ctx.block_table[
            static_cast<long long>(ctx.safe_request) * ctx.stride_table_req +
            min(logical_page, ctx.PAGE_TABLE_WIDTH - 1)];
        valid = (physical_page >= 0) && (physical_page < ctx.num_cache_blocks);
    }
    if ((tid & 3) == 0) {
        ctx.valid_smem[n] = valid ? 1 : 0;
    }

    half* dst = &ctx.kv_smem[n][d0];
    if (valid) {
        const long long base = static_cast<long long>(physical_page) * ctx.stride_block +
                               static_cast<long long>(page_offset) * ctx.stride_token +
                               static_cast<long long>(ctx.kv_head) * ctx.stride_head;
        if constexpr (KV_FORMAT == 2) {
            const auto* src = reinterpret_cast<const unsigned char*>(ctx.cache) + base;
            auto* dst_pairs = reinterpret_cast<half2*>(dst);
#pragma unroll
            for (int vector = 0; vector < 2; ++vector) {
                const uint4 raw = *reinterpret_cast<const uint4*>(src + d0 / 2 + vector * 16);
                const int sg0 = vector * 2;
                const int sg1 = vector * 2 + 1;
                const half2 scale0 = __half2half2(ctx.lut[src[128 + d0 / 16 + sg0]]);
                const half2 scale1 = __half2half2(ctx.lut[src[128 + d0 / 16 + sg1]]);
                decode_nvfp4_word_to_dst(raw.x, scale0, dst_pairs + sg0 * 8 + 0);
                decode_nvfp4_word_to_dst(raw.y, scale0, dst_pairs + sg0 * 8 + 4);
                decode_nvfp4_word_to_dst(raw.z, scale1, dst_pairs + sg1 * 8 + 0);
                decode_nvfp4_word_to_dst(raw.w, scale1, dst_pairs + sg1 * 8 + 4);
            }
        } else if constexpr (KV_FORMAT == 1) {
            const unsigned char* src = reinterpret_cast<const unsigned char*>(ctx.cache) + base;
            auto* dst_pairs = reinterpret_cast<half2*>(dst);
#pragma unroll
            for (int v4 = 0; v4 < 4; ++v4) {
                const uint4 raw = *reinterpret_cast<const uint4*>(src + d0 + v4 * 16);
                decode_fp8_word_to_smem(raw.x, ctx.lut, dst_pairs + v4 * 8 + 0);
                decode_fp8_word_to_smem(raw.y, ctx.lut, dst_pairs + v4 * 8 + 2);
                decode_fp8_word_to_smem(raw.z, ctx.lut, dst_pairs + v4 * 8 + 4);
                decode_fp8_word_to_smem(raw.w, ctx.lut, dst_pairs + v4 * 8 + 6);
            }
        } else {
            const half* src = reinterpret_cast<const half*>(ctx.cache) + base;
#pragma unroll
            for (int v4 = 0; v4 < 8; ++v4) {
                *reinterpret_cast<uint4*>(dst + v4 * 8) =
                    *reinterpret_cast<const uint4*>(src + d0 + v4 * 8);
            }
        }
    } else {
        const uint4 zeros = make_uint4(0, 0, 0, 0);
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            *reinterpret_cast<uint4*>(dst + v * 8) = zeros;
        }
    }
}

template <int KV_FORMAT, bool RETURN_LSE>
__global__ void __launch_bounds__(128, 2)
qsa_sparse_paged_gqa_splitk_wmma_kernel(
    const half* __restrict__ q,
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    const int* __restrict__ indices,
    const int* __restrict__ block_table,
    const int* __restrict__ token_to_req,
    void* __restrict__ partial_output,
    void* __restrict__ partial_lse,
    void* __restrict__ output,
    const half* __restrict__ output_gate,
    const half* __restrict__ lut,
    float softmax_scale,
    float output_scale,
    long long stride_q_row, long long stride_q_head,
    long long stride_k_block, long long stride_k_token, long long stride_k_head,
    long long stride_v_block, long long stride_v_token, long long stride_v_head,
    long long stride_indices_row, long long stride_table_req,
    long long stride_output_row, long long stride_output_head,
    long long stride_gate_row, long long stride_gate_head,
    int num_rows, int num_cache_blocks, int num_requests,
    int TOPK, int PAGE_SIZE, int PAGE_TABLE_WIDTH,
    int GROUP_SIZE, int NUM_QUERY_HEADS, int NUM_SPLITS, int REQ_SPLITS, int NUM_TILES) {
    __shared__ __align__(16) half Q_smem[QSA_BLOCK_M][QSA_STRIDE];
    __shared__ __align__(16) half KV_smem[QSA_BLOCK_N][QSA_STRIDE];
    __shared__ __align__(16) float scratch[4][QSA_BLOCK_M][QSA_BLOCK_N];
    __shared__ __align__(16) half P_smem[QSA_BLOCK_M][QSA_BLOCK_N];
    __shared__ __align__(16) half lut_smem[KV_FORMAT != 0 ? 256 : 1];
    __shared__ float alpha_smem[QSA_BLOCK_M];
    __shared__ float row_max_smem[QSA_BLOCK_M];
    __shared__ float row_norm_smem[QSA_BLOCK_M];
    __shared__ unsigned char valid_smem[QSA_BLOCK_N];

    const int row = blockIdx.x;
    const int kv_head = blockIdx.y;
    const int split_id = blockIdx.z;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int first_head = kv_head * GROUP_SIZE;

    const int request = token_to_req[row];
    const int safe_request = min(max(request, 0), num_requests - 1);
    const bool valid_request = (request >= 0) && (request < num_requests);
    const int valid_count = indices[static_cast<long long>(row) * stride_indices_row + TOPK];
    const int tile_end =
        min(NUM_TILES, (min(valid_count, TOPK) + QSA_BLOCK_N - 1) / QSA_BLOCK_N);
    const float score_scale = softmax_scale * 1.4426950408889634f;

    {
        const int m = tid >> 4;
        const int d0 = (tid & 15) * 16;
        if (m < GROUP_SIZE) {
            const half* src = q + static_cast<long long>(row) * stride_q_row +
                              static_cast<long long>(first_head + m) * stride_q_head;
#pragma unroll
            for (int j = 0; j < 16; ++j) Q_smem[m][d0 + j] = src[d0 + j];
        } else {
            const half zero = __float2half(0.0f);
#pragma unroll
            for (int j = 0; j < 16; ++j) Q_smem[m][d0 + j] = zero;
        }
    }
    if constexpr (KV_FORMAT != 0) {
#pragma unroll
        for (int i = tid; i < 256; i += 128) lut_smem[i] = lut[i];
    }
    __syncthreads();

    float row_max[2] = {-1.0e20f, -1.0e20f};
    float row_norm[2] = {0.0f, 0.0f};
    float acc_reg[2][QSA_BLOCK_M];
#pragma unroll
    for (int b = 0; b < 2; ++b)
#pragma unroll
        for (int m = 0; m < QSA_BLOCK_M; ++m) acc_reg[b][m] = 0.0f;

    fragment<matrix_a, 8, 32, 16, half, row_major> frag_a;
    fragment<matrix_b, 8, 32, 16, half, col_major> frag_b_qk;
    fragment<matrix_b, 8, 32, 16, half, row_major> frag_b_pv;
    fragment<accumulator, 8, 32, 16, float> frag_c;

    for (int tile = split_id; tile < tile_end; tile += NUM_SPLITS) {
        {
            GatherCtx ctx{k_cache, lut_smem, valid_smem, KV_smem, indices,
                          stride_indices_row, block_table, stride_table_req, row,
                          tile, TOPK, PAGE_SIZE, PAGE_TABLE_WIDTH,
                          num_cache_blocks, stride_k_block, stride_k_token,
                          stride_k_head, kv_head, safe_request, valid_request};
            gather_kv_tile<KV_FORMAT>(ctx, tid);
        }
        __syncthreads();

        fill_fragment(frag_c, 0.0f);
#pragma unroll
        for (int step = 0; step < 4; ++step) {
            load_matrix_sync(frag_a, &Q_smem[0][warp * 64 + step * 16], QSA_STRIDE);
            load_matrix_sync(frag_b_qk, &KV_smem[0][warp * 64 + step * 16], QSA_STRIDE);
            mma_sync(frag_c, frag_a, frag_b_qk, frag_c);
        }
        store_matrix_sync(&scratch[warp][0][0], frag_c, QSA_BLOCK_N, mem_row_major);
        __syncthreads();

#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int m = warp * 2 + r;
            float s = (scratch[0][m][lane] + scratch[1][m][lane] +
                       scratch[2][m][lane] + scratch[3][m][lane]) * score_scale;
            if (!valid_smem[lane]) s = -1.0e20f;
            const float rowmax = shfl_xor_max(s);
            const float next_max = fmaxf(row_max[r], rowmax);
            const float alpha = exp2f(row_max[r] - next_max);
            const float p = valid_smem[lane] ? exp2f(s - next_max) : 0.0f;
            const float psum = shfl_xor_sum(p);
            row_norm[r] = row_norm[r] * alpha + psum;
            row_max[r] = next_max;
            P_smem[m][lane] = __float2half(p);
            if (lane == 0) alpha_smem[m] = alpha;
        }
        __syncthreads();

        {
            GatherCtx ctx{v_cache, lut_smem, valid_smem, KV_smem, indices,
                          stride_indices_row, block_table, stride_table_req, row,
                          tile, TOPK, PAGE_SIZE, PAGE_TABLE_WIDTH,
                          num_cache_blocks, stride_v_block, stride_v_token,
                          stride_v_head, kv_head, safe_request, valid_request};
            gather_kv_tile<KV_FORMAT>(ctx, tid);
        }
        __syncthreads();

#pragma unroll
        for (int blk = 0; blk < 2; ++blk) {
            const int block_id = warp * 2 + blk;
            fill_fragment(frag_c, 0.0f);
#pragma unroll
            for (int step = 0; step < 2; ++step) {
                load_matrix_sync(frag_a, &P_smem[0][step * 16], QSA_BLOCK_N);
                load_matrix_sync(frag_b_pv, &KV_smem[step * 16][block_id * 32], QSA_STRIDE);
                mma_sync(frag_c, frag_a, frag_b_pv, frag_c);
            }
            store_matrix_sync(&scratch[warp][0][0], frag_c, QSA_BLOCK_N, mem_row_major);
            __syncwarp();
#pragma unroll
            for (int m = 0; m < QSA_BLOCK_M; ++m) {
                acc_reg[blk][m] = acc_reg[blk][m] * alpha_smem[m] + scratch[warp][m][lane];
            }
            __syncwarp();
        }
        __syncthreads();
    }

    if (lane == 0) {
        row_max_smem[warp * 2] = row_max[0];
        row_max_smem[warp * 2 + 1] = row_max[1];
        row_norm_smem[warp * 2] = row_norm[0];
        row_norm_smem[warp * 2 + 1] = row_norm[1];
    }
    __syncthreads();

    if (NUM_SPLITS == 1) {
        if constexpr (RETURN_LSE) {
            float* out_f = reinterpret_cast<float*>(output);
            float* lse_f = reinterpret_cast<float*>(partial_lse);
#pragma unroll
            for (int blk = 0; blk < 2; ++blk) {
                const int dim = warp * 64 + blk * 32 + lane;
#pragma unroll
                for (int m = 0; m < QSA_BLOCK_M; ++m) {
                    if (m >= GROUP_SIZE) continue;
                    const bool has = row_norm_smem[m] > 0.0f;
                    const float inv = output_scale / fmaxf(row_norm_smem[m], 1.0e-20f);
                    const float val = has ? acc_reg[blk][m] * inv : 0.0f;
                    out_f[static_cast<long long>(row) * stride_output_row +
                          static_cast<long long>(first_head + m) * stride_output_head + dim] = val;
                }
            }
            if (warp == 0 && lane < GROUP_SIZE) {
                const float norm = fmaxf(row_norm_smem[lane], 1.0e-20f);
                const float lse = (row_norm_smem[lane] > 0.0f)
                                      ? row_max_smem[lane] + log2f(norm)
                                      : -INFINITY;
                lse_f[static_cast<long long>(row) * NUM_QUERY_HEADS + first_head + lane] = lse;
            }
        } else {
            half* out_h = reinterpret_cast<half*>(output);
#pragma unroll
            for (int blk = 0; blk < 2; ++blk) {
                const int dim = warp * 64 + blk * 32 + lane;
#pragma unroll
                for (int m = 0; m < QSA_BLOCK_M; ++m) {
                    if (m >= GROUP_SIZE) continue;
                    const bool has = row_norm_smem[m] > 0.0f;
                    const float inv = output_scale / fmaxf(row_norm_smem[m], 1.0e-20f);
                    const float val = has ? acc_reg[blk][m] * inv : 0.0f;
                    const float g = __half2float(output_gate[
                        static_cast<long long>(row) * stride_gate_row +
                        static_cast<long long>(first_head + m) * stride_gate_head + dim]);
                    const float sig = 1.0f / (1.0f + expf(-g));
                    out_h[static_cast<long long>(row) * stride_output_row +
                          static_cast<long long>(first_head + m) * stride_output_head + dim] =
                        __float2half_rn(val * sig);
                }
            }
        }
    } else {
        float* p_out = reinterpret_cast<float*>(partial_output);
        float* p_lse = reinterpret_cast<float*>(partial_lse);
        const long long partial_row = static_cast<long long>(split_id) * num_rows + row;
#pragma unroll
        for (int blk = 0; blk < 2; ++blk) {
            const int dim = warp * 64 + blk * 32 + lane;
#pragma unroll
            for (int m = 0; m < QSA_BLOCK_M; ++m) {
                if (m >= GROUP_SIZE) continue;
                const bool has = row_norm_smem[m] > 0.0f;
                const float inv = output_scale / fmaxf(row_norm_smem[m], 1.0e-20f);
                const float val = has ? acc_reg[blk][m] * inv : 0.0f;
                p_out[(partial_row * NUM_QUERY_HEADS + first_head + m) * QSA_HEAD_DIM + dim] = val;
            }
        }
        if (warp == 0 && lane < GROUP_SIZE) {
            const float norm = fmaxf(row_norm_smem[lane], 1.0e-20f);
            const float lse = (row_norm_smem[lane] > 0.0f)
                                  ? row_max_smem[lane] + log2f(norm)
                                  : -INFINITY;
            p_lse[partial_row * NUM_QUERY_HEADS + first_head + lane] = lse;
            if (split_id == 0) {
                for (int s = NUM_SPLITS; s < REQ_SPLITS; ++s) {
                    const long long pad_row = static_cast<long long>(s) * num_rows + row;
                    p_lse[pad_row * NUM_QUERY_HEADS + first_head + lane] = -INFINITY;
                }
            }
        }
    }
}

// Pure CUDA replacement for Triton _qsa_merge_splitk_kernel.
// Grid = (rows, heads), Block = 256 threads (1 thread per head_dim element d in 0..255).
// Supports up to 128 splits in SMEM (512 B) with 0 B local memory.
constexpr int QSA_MAX_SPLITS = 128;

int g_qsa_sm_count_cache[64] = {};

inline int resolve_qsa_sm_count_cached(cudaStream_t cu_stream) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) {
        return (g_qsa_sm_count_cache[0] > 0) ? g_qsa_sm_count_cache[0] : 56;
    }
    const int slot = dev & 63;
    if (g_qsa_sm_count_cache[slot] > 0) {
        return g_qsa_sm_count_cache[slot];
    }
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(cu_stream, &cap_status) == cudaSuccess &&
        cap_status != cudaStreamCaptureStatusNone) {
        return (g_qsa_sm_count_cache[0] > 0) ? g_qsa_sm_count_cache[0] : 56;
    }
    int sm_count = 0;
    if (cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess &&
        sm_count > 0) {
        g_qsa_sm_count_cache[slot] = sm_count;
        return sm_count;
    }
    return (g_qsa_sm_count_cache[0] > 0) ? g_qsa_sm_count_cache[0] : 56;
}

template <bool RETURN_LSE>
__global__ void qsa_merge_splitk_kernel(
    const float* __restrict__ partial_output, // [num_splits, rows, heads, 256]
    const float* __restrict__ partial_lse,    // [num_splits, rows, heads]
    const half* __restrict__ output_gate,     // [rows, heads, 256] (when !RETURN_LSE)
    void* __restrict__ output,                // FP32 if RETURN_LSE else FP16
    float* __restrict__ out_lse,              // [rows, heads] (when RETURN_LSE)
    long long stride_out_row,
    long long stride_out_head,
    long long stride_gate_row,
    long long stride_gate_head,
    int num_rows,
    int num_heads,
    int num_splits) {
    __shared__ float s_weights[QSA_MAX_SPLITS];
    __shared__ float s_lse_max;
    __shared__ float s_denom;

    const int row = blockIdx.x;
    const int head = blockIdx.y;
    const int d = threadIdx.x; // 0..255

    // Warp 0 reduces LSE across splits (num_splits <= 128, strictly scalar regs -> 0 B LMEM)
    if (d < 32) {
        const long long lse_step = static_cast<long long>(num_rows) * num_heads;
        const long long lse_base = static_cast<long long>(row) * num_heads + head;
        const float l0 = (d < num_splits) ? partial_lse[static_cast<long long>(d) * lse_step + lse_base] : -INFINITY;
        const float l1 = (d + 32 < num_splits) ? partial_lse[static_cast<long long>(d + 32) * lse_step + lse_base] : -INFINITY;
        const float l2 = (d + 64 < num_splits) ? partial_lse[static_cast<long long>(d + 64) * lse_step + lse_base] : -INFINITY;
        const float l3 = (d + 96 < num_splits) ? partial_lse[static_cast<long long>(d + 96) * lse_step + lse_base] : -INFINITY;
        const float local_max = fmaxf(fmaxf(l0, l1), fmaxf(l2, l3));
        const float max_lse = shfl_xor_max(local_max);
        const bool has_values = (max_lse > -INFINITY);
        const float w0 = (d < num_splits && has_values) ? exp2f(l0 - max_lse) : 0.0f;
        const float w1 = (d + 32 < num_splits && has_values) ? exp2f(l1 - max_lse) : 0.0f;
        const float w2 = (d + 64 < num_splits && has_values) ? exp2f(l2 - max_lse) : 0.0f;
        const float w3 = (d + 96 < num_splits && has_values) ? exp2f(l3 - max_lse) : 0.0f;
        if (d < num_splits) s_weights[d] = w0;
        if (d + 32 < num_splits) s_weights[d + 32] = w1;
        if (d + 64 < num_splits) s_weights[d + 64] = w2;
        if (d + 96 < num_splits) s_weights[d + 96] = w3;
        const float denom = shfl_xor_sum((w0 + w1) + (w2 + w3));
        if (d == 0) {
            s_lse_max = max_lse;
            s_denom = denom;
        }
    }
    __syncthreads();

    const float denom = s_denom;
    float acc = 0.0f;
    if (denom > 0.0f) {
        for (int s = 0; s < num_splits; ++s) {
            const float w = s_weights[s];
            if (w > 0.0f) {
                const long long partial_row = static_cast<long long>(s) * num_rows + row;
                acc += partial_output[(partial_row * num_heads + head) * QSA_HEAD_DIM + d] * w;
            }
        }
        acc /= denom;
    }

    const long long out_off =
        static_cast<long long>(row) * stride_out_row +
        static_cast<long long>(head) * stride_out_head + d;
    if constexpr (RETURN_LSE) {
        reinterpret_cast<float*>(output)[out_off] = acc;
        if (d == 0 && out_lse != nullptr) {
            const bool has_values = (s_lse_max > -INFINITY) && (denom > 0.0f);
            out_lse[static_cast<long long>(row) * num_heads + head] =
                has_values ? (s_lse_max + log2f(fmaxf(denom, 1.0e-20f))) : -INFINITY;
        }
    } else {
        // Match beta11 qsa.py: FP32 acc * sigmoid(FP32 gate) BEFORE casting to FP16.
        const float g = __half2float(output_gate[
            static_cast<long long>(row) * stride_gate_row +
            static_cast<long long>(head) * stride_gate_head + d]);
        const float sig = 1.0f / (1.0f + expf(-g));
        reinterpret_cast<half*>(output)[out_off] = __float2half_rn(acc * sig);
    }
}

} // namespace

extern "C" Sm75Status sm75_qsa_paged_wmma(
    const Sm75QsaPagedArgs* args, Sm75Stream stream) {
    if (args == nullptr || args->q == nullptr || args->k_cache == nullptr ||
        args->v_cache == nullptr || args->indices == nullptr ||
        args->block_table == nullptr || args->token_to_req == nullptr) {
        return SM75_ERR_INVALID_ARG;
    }
    if (args->rows < 0 || args->kv_heads <= 0 || args->heads <= 0 ||
        (args->heads % args->kv_heads) != 0) {
        return SM75_ERR_INVALID_ARG;
    }
    const int group_size = args->heads / args->kv_heads;
    if (group_size > QSA_BLOCK_M || args->sel_width <= 0 || args->page_size <= 0 ||
        args->num_blocks <= 0 || args->num_requests <= 0 || args->table_width <= 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (args->kv_format != SM75_QSA_KV_FP16 &&
        args->kv_format != SM75_QSA_KV_FP8 &&
        args->kv_format != SM75_QSA_KV_NVFP4) {
        return SM75_ERR_INVALID_ARG;
    }
    if (args->kv_format != SM75_QSA_KV_FP16 && args->lut == nullptr) {
        return SM75_ERR_INVALID_ARG;
    }
    if (args->rows == 0) {
        return SM75_OK;
    }
    const int num_tiles = (args->sel_width + QSA_BLOCK_N - 1) / QSA_BLOCK_N;
    if (args->num_splits < 1 || args->num_splits > num_tiles) {
        return SM75_ERR_INVALID_ARG;
    }
    if (args->num_splits > 1) {
        if (args->partial_output == nullptr || args->partial_lse == nullptr) {
            return SM75_ERR_INVALID_ARG;
        }
    } else {
        if (args->output == nullptr) return SM75_ERR_INVALID_ARG;
        if (args->return_lse && args->partial_lse == nullptr) return SM75_ERR_INVALID_ARG;
        if (!args->return_lse && args->output_gate == nullptr) return SM75_ERR_INVALID_ARG;
    }
    // Verify 16-byte alignment on KV cache strides
    const int64_t elem_bytes = (args->kv_format == SM75_QSA_KV_FP16) ? 2 : 1;
    if (((args->stride_k_block * elem_bytes) % 16) != 0 ||
        ((args->stride_k_page * elem_bytes) % 16) != 0 ||
        ((args->stride_k_head * elem_bytes) % 16) != 0 ||
        ((args->stride_v_block * elem_bytes) % 16) != 0 ||
        ((args->stride_v_page * elem_bytes) % 16) != 0 ||
        ((args->stride_v_head * elem_bytes) % 16) != 0) {
        return SM75_ERR_INVALID_ARG;
    }

    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    // 56-SM wave alignment for t=1 single-kv-head decode: avoid 64 -> 56+8 (or 128 -> 112+16) tail wave.
    int eff_splits = args->num_splits;
    if (args->rows == 1 && args->kv_heads == 1 && eff_splits > 1) {
        const int sm_count = resolve_qsa_sm_count_cached(cu_stream);
        if (sm_count >= 2) {
            if (eff_splits > sm_count && eff_splits <= 64) {
                eff_splits = sm_count;
            } else if (eff_splits > 2 * sm_count && eff_splits <= QSA_MAX_SPLITS) {
                eff_splits = 2 * sm_count;
            }
        }
    }

    const dim3 grid(static_cast<unsigned int>(args->rows),
                    static_cast<unsigned int>(args->kv_heads),
                    static_cast<unsigned int>(eff_splits));

#define LAUNCH_QSA(FMT, LSE)                                                     \
    qsa_sparse_paged_gqa_splitk_wmma_kernel<FMT, LSE><<<grid, 128, 0, cu_stream>>>( \
        static_cast<const half*>(args->q),                                       \
        args->k_cache,                                                           \
        args->v_cache,                                                           \
        args->indices,                                                           \
        args->block_table,                                                       \
        args->token_to_req,                                                      \
        args->partial_output,                                                    \
        args->partial_lse,                                                       \
        args->output,                                                            \
        static_cast<const half*>(args->output_gate),                             \
        static_cast<const half*>(args->lut),                                     \
        args->softmax_scale,                                                     \
        args->output_scale,                                                      \
        args->stride_q_row, args->stride_q_head,                                 \
        args->stride_k_block, args->stride_k_page, args->stride_k_head,          \
        args->stride_v_block, args->stride_v_page, args->stride_v_head,          \
        args->stride_indices_row, args->stride_table_req,                        \
        args->stride_out_row, args->stride_out_head,                             \
        args->stride_gate_row, args->stride_gate_head,                           \
        args->rows, args->num_blocks, args->num_requests,                        \
        args->sel_width, args->page_size, args->table_width,                     \
        group_size, args->heads, eff_splits, args->num_splits, num_tiles)

    if (args->return_lse) {
        if (args->kv_format == SM75_QSA_KV_NVFP4) {
            LAUNCH_QSA(2, true);
        } else if (args->kv_format == SM75_QSA_KV_FP8) {
            LAUNCH_QSA(1, true);
        } else {
            LAUNCH_QSA(0, true);
        }
    } else {
        if (args->kv_format == SM75_QSA_KV_NVFP4) {
            LAUNCH_QSA(2, false);
        } else if (args->kv_format == SM75_QSA_KV_FP8) {
            LAUNCH_QSA(1, false);
        } else {
            LAUNCH_QSA(0, false);
        }
    }
#undef LAUNCH_QSA
    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_qsa_merge_splitk(
    const Sm75QsaMergeSplitkArgs* args, Sm75Stream stream) {
    if (args == nullptr || args->partial_output == nullptr ||
        args->partial_lse == nullptr || args->output == nullptr) {
        return SM75_ERR_INVALID_ARG;
    }
    if (args->rows < 0 || args->heads <= 0 ||
        args->num_splits < 1 || args->num_splits > QSA_MAX_SPLITS) {
        return SM75_ERR_INVALID_ARG;
    }
    if (!args->return_lse && args->output_gate == nullptr) {
        return SM75_ERR_INVALID_ARG;
    }
    if (args->return_lse && args->out_lse == nullptr) {
        return SM75_ERR_INVALID_ARG;
    }
    if (args->rows == 0) {
        return SM75_OK;
    }
    const dim3 grid(static_cast<unsigned int>(args->rows),
                    static_cast<unsigned int>(args->heads));
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    if (args->return_lse) {
        qsa_merge_splitk_kernel<true><<<grid, 256, 0, cu_stream>>>(
            args->partial_output, args->partial_lse,
            static_cast<const half*>(args->output_gate),
            args->output, args->out_lse,
            args->stride_out_row, args->stride_out_head,
            args->stride_gate_row, args->stride_gate_head,
            args->rows, args->heads, args->num_splits);
    } else {
        qsa_merge_splitk_kernel<false><<<grid, 256, 0, cu_stream>>>(
            args->partial_output, args->partial_lse,
            static_cast<const half*>(args->output_gate),
            args->output, args->out_lse,
            args->stride_out_row, args->stride_out_head,
            args->stride_gate_row, args->stride_gate_head,
            args->rows, args->heads, args->num_splits);
    }
    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}
