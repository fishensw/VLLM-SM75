// SPDX-License-Identifier: Apache-2.0
// Custom SM75 (Tesla T10 / Turing) Tensor-Core & Coalesced-Vector CUDA Kernels
// for Qwen4 QSA Sparse Attention (Prefill + Split-K Decode) & QSA Indexer.

#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cmath>

namespace {

constexpr float kLog2E = 1.4426950408889634f;
constexpr float kNegInf = -1.0e20f;

// Exact 6-instruction PTX decode of 4 FP8-E4M3 bytes -> two __half2 (scaled by 2^-8),
// bit-identical to vLLM's sm<89 _maybe_dequant inline PTX.
__device__ __forceinline__ void dequant_e4m3x4_to_half2x2(
    uint32_t v, uint32_t &r0, uint32_t &r1) {
    asm(
        "{\n"
        ".reg .b32 rot, high;\n"
        "shf.r.wrap.b32 rot, %2, %2, 1;\n"
        "lop3.b32 high, %2, rot, 0x80808080, 0xE4;\n"
        "prmt.b32 %0, rot, high, 0x5043;\n"
        "prmt.b32 %1, rot, high, 0x7261;\n"
        "and.b32 %0, %0, 0xBF80BF80;\n"
        "and.b32 %1, %1, 0xBF80BF80;\n"
        "}\n"
        : "=r"(r0), "=r"(r1)
        : "r"(v)
    );
}

// Turing SM75 native Tensor Core MMA: D[16,8] = A[16,8] * B_col[8,8] + C[16,8]
__device__ __forceinline__ void mma_m16n8k8_f32_f16(
    float &d0, float &d1, float &d2, float &d3,
    uint32_t a0, uint32_t a1, uint32_t b0,
    float c0, float c1, float c2, float c3) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%7, %8, %9, %10};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(b0), "f"(c0), "f"(c1), "f"(c2), "f"(c3)
    );
}

// ============================================================================
// 1. QSA Indexer Fast Helpers:
//    (a) Gather paged compressed FP16 keys [num_blocks, page_size, 1, 128] -> [Lc, 128]
//    (b) Fused ReLU + Sum(4 heads) + Causal Visibility Mask: [B, 4, Lc] fp16 -> [B, Lc] fp32
// ============================================================================

__global__ void qsa_gather_compressed_keys_kernel(
    const uint4* __restrict__ k_cache,
    const int32_t* __restrict__ page_table,
    uint4* __restrict__ k_out,
    int64_t stride_cache_block_u4,
    int64_t stride_cache_tok_u4,
    int page_size,
    int max_pages,
    int num_cols) {
    const int global_tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = global_tid >> 4;
    const int lane16 = global_tid & 15;
    if (row >= num_cols) return;
    const int logical_page = row / page_size;
    const int page_off = row % page_size;
    uint4 val = make_uint4(0, 0, 0, 0);
    if (logical_page < max_pages) {
        const int phys_page = page_table[logical_page];
        if (phys_page >= 0) {
            val = __ldg(k_cache + (int64_t)phys_page * stride_cache_block_u4 +
                        (int64_t)page_off * stride_cache_tok_u4 + lane16);
        }
    }
    k_out[(int64_t)row * 16 + lane16] = val;
}

__global__ void qsa_relu_sum4_mask_kernel(
    const __half* __restrict__ scores,     // [B * 4, Lc] contiguous row-major
    const int32_t* __restrict__ visible_blocks, // [q_offset + B]
    float* __restrict__ logits,            // [B, stride_logits]
    int B,
    int q_offset,
    int Lc,
    int64_t stride_scores_row,
    int64_t stride_logits_row) {
    const int col2 = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    const int r = blockIdx.y;
    if (r >= B || col2 >= Lc) return;

    const int vis = visible_blocks[q_offset + r];
    const int64_t base0 = ((int64_t)r * 4 + 0) * stride_scores_row + col2;
    const int64_t base1 = base0 + stride_scores_row;
    const int64_t base2 = base1 + stride_scores_row;
    const int64_t base3 = base2 + stride_scores_row;

    if (col2 + 1 < Lc && (stride_scores_row & 1) == 0 && (stride_logits_row & 1) == 0) {
        const __half2 h0 = *reinterpret_cast<const __half2*>(scores + base0);
        const __half2 h1 = *reinterpret_cast<const __half2*>(scores + base1);
        const __half2 h2 = *reinterpret_cast<const __half2*>(scores + base2);
        const __half2 h3 = *reinterpret_cast<const __half2*>(scores + base3);

        const float2 f0 = __half22float2(h0);
        const float2 f1 = __half22float2(h1);
        const float2 f2 = __half22float2(h2);
        const float2 f3 = __half22float2(h3);

        float s0 = (col2 < vis) ? (fmaxf(f0.x, 0.0f) + fmaxf(f1.x, 0.0f) + fmaxf(f2.x, 0.0f) + fmaxf(f3.x, 0.0f)) : 0.0f;
        float s1 = (col2 + 1 < vis) ? (fmaxf(f0.y, 0.0f) + fmaxf(f1.y, 0.0f) + fmaxf(f2.y, 0.0f) + fmaxf(f3.y, 0.0f)) : 0.0f;
        *reinterpret_cast<float2*>(logits + (int64_t)r * stride_logits_row + col2) = make_float2(s0, s1);
    } else {
        for (int j = 0; j < 2 && (col2 + j) < Lc; ++j) {
            float s = 0.0f;
            if (col2 + j < vis) {
                s = fmaxf(__half2float(scores[base0 + j]), 0.0f) +
                    fmaxf(__half2float(scores[base1 + j]), 0.0f) +
                    fmaxf(__half2float(scores[base2 + j]), 0.0f) +
                    fmaxf(__half2float(scores[base3 + j]), 0.0f);
            }
            logits[(int64_t)r * stride_logits_row + col2 + j] = s;
        }
    }
}

// ============================================================================
// 2. QSA Prefill 4-Query-Row Union Prepass + SM75 m16n8k8 Tensor Core Attention
//    Geometry: GROUP_SIZE = 4 query heads per KV head, HEAD_DIM = 256,
//              COMPRESS_RATIO = 4, PAGE_SIZE % 4 == 0, FP8 (uint8) KV cache.
// ============================================================================

constexpr int kUnionHTSize = 4096;
constexpr int kMaxUnionBlocks = 2056; // <= 4 * (512 + 1) = 2052

__global__ void qsa_build_group4_union_kernel(
    const int32_t* __restrict__ block_indices, // [num_rows, block_topk]
    const int64_t* __restrict__ positions,     // [num_rows]
    const int32_t* __restrict__ block_table,   // [num_reqs, page_table_width]
    const int32_t* __restrict__ token_to_req,  // [num_rows]
    int32_t* __restrict__ union_phys_page,     // [num_groups, kMaxUnionBlocks]
    int16_t* __restrict__ union_page_off,      // [num_groups, kMaxUnionBlocks]
    int32_t* __restrict__ union_logical_tok0,  // [num_groups, kMaxUnionBlocks] (blk * 4)
    uint8_t* __restrict__ union_row_mask,      // [num_groups, kMaxUnionBlocks]
    int32_t* __restrict__ union_counts,        // [num_groups]
    int num_rows,
    int block_topk,
    int stride_indices_row,
    int stride_table_req,
    int page_size,
    int page_table_width,
    int num_cache_blocks,
    int num_requests) {
    __shared__ int32_t s_ht_key[kUnionHTSize];
    __shared__ uint16_t s_ht_slot[kUnionHTSize];
    __shared__ uint32_t s_masks[kMaxUnionBlocks];
    __shared__ int32_t s_blks[kMaxUnionBlocks];
    __shared__ int16_t s_reqs[kMaxUnionBlocks];
    __shared__ int s_count;

    const int g = blockIdx.x;
    const int tid = threadIdx.x;
    const int row_base = g * 4;

    for (int i = tid; i < kUnionHTSize; i += blockDim.x) {
        s_ht_key[i] = -1;
        s_ht_slot[i] = 0xFFFFu;
    }
    for (int i = tid; i < kMaxUnionBlocks; i += blockDim.x) {
        s_masks[i] = 0;
    }
    if (tid == 0) s_count = 0;
    __syncthreads();

    for (int b = 0; b < 4; ++b) {
        const int row = row_base + b;
        if (row >= num_rows) break;
        const int req = token_to_req[row];
        if (req < 0 || req >= num_requests) continue;
        const int pos = (int)positions[row];
        const int seq_len = (pos + 1 > 0) ? (pos + 1) : 0;
        const int vis_blocks = seq_len >> 2;
        const int n_sel = (vis_blocks < block_topk) ? vis_blocks : block_topk;
        const int tail_count = seq_len & 3;
        const uint32_t bit = (1u << b);

        const int total_items = n_sel + (tail_count > 0 ? 1 : 0);
        for (int i = tid; i < total_items; i += blockDim.x) {
            const bool is_tail = (i >= n_sel);
            const int blk = is_tail ? vis_blocks : block_indices[(int64_t)row * stride_indices_row + i];
            if (blk < 0) continue;
            const uint32_t mask_bit = is_tail ? (bit << 4) : bit;
            const int32_t key = ((req & 0x3FF) << 20) | (blk & 0xFFFFF);
            uint32_t h = ((uint32_t)key * 2654435761u) & (kUnionHTSize - 1);
            while (true) {
                int32_t prev = atomicCAS(&s_ht_key[h], -1, key);
                if (prev == -1) {
                    int sl = atomicAdd(&s_count, 1);
                    s_blks[sl] = blk;
                    s_reqs[sl] = (int16_t)req;
                    *(volatile uint16_t*)&s_ht_slot[h] = (uint16_t)sl;
                    __threadfence_block();
                    atomicOr(&s_masks[sl], mask_bit);
                    break;
                } else if (prev == key) {
                    uint16_t sl;
                    do {
                        sl = *(volatile uint16_t*)&s_ht_slot[h];
                    } while (sl == 0xFFFFu);
                    atomicOr(&s_masks[sl], mask_bit);
                    break;
                }
                h = (h + 1) & (kUnionHTSize - 1);
            }
        }
    }
    __syncthreads();

    const int cnt = s_count;
    if (tid == 0) {
        union_counts[g] = cnt;
    }
    const int64_t out_base = (int64_t)g * kMaxUnionBlocks;
    for (int u = tid; u < cnt; u += blockDim.x) {
        const int blk = s_blks[u];
        const int req = s_reqs[u];
        const int tok0 = blk * 4;
        const int sel_page = tok0 / page_size;
        const int page_off = tok0 % page_size;
        int phys_page = -1;
        if (sel_page >= 0 && sel_page < page_table_width) {
            int pp = block_table[(int64_t)req * stride_table_req + sel_page];
            if (pp >= 0 && pp < num_cache_blocks) {
                phys_page = pp;
            }
        }
        union_phys_page[out_base + u] = phys_page;
        union_page_off[out_base + u] = (int16_t)page_off;
        union_logical_tok0[out_base + u] = tok0;
        union_row_mask[out_base + u] = (uint8_t)s_masks[u];
    }
}

struct Union4SharedStorage {
    __half Q[16][264];
    union {
        __half K[32][264];
        __half VT[256][36];
    } kv;
    float S[16][36];
    __half P[16][36];
    float alpha[16];
    float row_max[16];
    float row_norm[16];
    int tile_pp[8];
    int tile_po[8];
    int tile_tok0[8];
    uint8_t tile_mask[8];
};

__global__ __launch_bounds__(128, 2) void qsa_sm75_union4_mma_fp8_kernel(
    const uint8_t* __restrict__ q_ptr,            // [num_rows, num_q_heads, 256] uint8 (e4m3)
    const uint8_t* __restrict__ k_cache_ptr,      // [num_blocks, page_size, num_kv_heads, 256] uint8
    const uint8_t* __restrict__ v_cache_ptr,      // [num_blocks, page_size, num_kv_heads, 256] uint8
    const int64_t* __restrict__ positions,        // [num_rows]
    const int32_t* __restrict__ union_phys_page,  // [num_groups, kMaxUnionBlocks]
    const int16_t* __restrict__ union_page_off,   // [num_groups, kMaxUnionBlocks]
    const int32_t* __restrict__ union_logical_tok0, // [num_groups, kMaxUnionBlocks]
    const uint8_t* __restrict__ union_row_mask,   // [num_groups, kMaxUnionBlocks]
    const int32_t* __restrict__ union_counts,     // [num_groups]
    const __half* __restrict__ output_gate_ptr,   // [num_rows, num_q_heads, 256] fp16
    __half* __restrict__ output_ptr,              // [num_rows, num_q_heads, 256] fp16
    float softmax_scale,
    float output_scale,
    int64_t stride_q_row,
    int64_t stride_q_head,
    int64_t stride_k_block,
    int64_t stride_k_token,
    int64_t stride_k_head,
    int64_t stride_v_block,
    int64_t stride_v_token,
    int64_t stride_v_head,
    int64_t stride_out_row,
    int64_t stride_out_head,
    int64_t stride_gate_row,
    int64_t stride_gate_head,
    int num_rows) {

    extern __shared__ char smem_raw[];
    Union4SharedStorage &s = *reinterpret_cast<Union4SharedStorage*>(smem_raw);

    const int g = blockIdx.x;
    const int kv_head = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;  // 0..7
    const int t4 = lane & 3;    // 0..3
    const int row_base = g * 4;
    const int first_head = kv_head * 4;

    int pos_b[4];
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        pos_b[b] = (row_base + b < num_rows) ? (int)positions[row_base + b] : -1;
    }

    // 1. Load & dequant Q[16, 256] (4 tokens x 4 query heads) into s.Q[16][264]
    // 16 rows x 16 uint4s = 256 uint4s; 128 threads -> 2 uint4s per thread!
    #pragma unroll
    for (int idx = tid; idx < 256; idx += 128) {
        const int m = idx >> 4;       // 0..15
        const int d16 = (idx & 15) * 16;
        const int b = m >> 2;         // token 0..3
        const int h = m & 3;          // head 0..3
        const int row = row_base + b;
        uint4 q_u4 = make_uint4(0, 0, 0, 0);
        if (row < num_rows) {
            q_u4 = *reinterpret_cast<const uint4*>(
                q_ptr + (int64_t)row * stride_q_row + (int64_t)(first_head + h) * stride_q_head + d16);
        }
        uint32_t h0, h1, h2, h3, h4, h5, h6, h7;
        dequant_e4m3x4_to_half2x2(q_u4.x, h0, h1);
        dequant_e4m3x4_to_half2x2(q_u4.y, h2, h3);
        dequant_e4m3x4_to_half2x2(q_u4.z, h4, h5);
        dequant_e4m3x4_to_half2x2(q_u4.w, h6, h7);
        *reinterpret_cast<uint4*>(&s.Q[m][d16])     = make_uint4(h0, h1, h2, h3);
        *reinterpret_cast<uint4*>(&s.Q[m][d16 + 8]) = make_uint4(h4, h5, h6, h7);
    }

    if (tid < 16) {
        s.row_max[tid] = kNegInf;
        s.row_norm[tid] = 0.0f;
    }

    // Output accumulator in registers: each warp owns 64 columns of D=256 (8 m16n8 tiles x 4 floats = 32 regs)
    float acc[8][4];
    #pragma unroll
    for (int sub = 0; sub < 8; ++sub) {
        acc[sub][0] = 0.0f;
        acc[sub][1] = 0.0f;
        acc[sub][2] = 0.0f;
        acc[sub][3] = 0.0f;
    }

    __syncthreads();

    const int num_u_blocks = union_counts[g];
    const int64_t u_base = (int64_t)g * kMaxUnionBlocks;
    const float score_scale = softmax_scale * kLog2E;
    const int d_warp = warp_id * 64;

    // Process 8 compressed blocks (= 32 KV tokens) per tile!
    for (int u0 = 0; u0 < num_u_blocks; u0 += 8) {
        if (tid < 8) {
            if (u0 + tid < num_u_blocks) {
                s.tile_pp[tid]   = union_phys_page[u_base + u0 + tid];
                s.tile_po[tid]   = union_page_off[u_base + u0 + tid];
                s.tile_tok0[tid] = union_logical_tok0[u_base + u0 + tid];
                s.tile_mask[tid] = union_row_mask[u_base + u0 + tid];
            } else {
                s.tile_pp[tid]   = -1;
                s.tile_po[tid]   = 0;
                s.tile_tok0[tid] = 0;
                s.tile_mask[tid] = 0;
            }
        }
        __syncthreads();

        // Step A: Coalesced uint4 load & PTX dequant of K[32, 256] into s.kv.K[32][264]
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int n = it * 8 + (tid >> 4); // 0..31
            const int d16 = (tid & 15) * 16;
            const int blk_j = n >> 2;          // 0..7
            const int sub_c = n & 3;           // 0..3
            const int pp = s.tile_pp[blk_j];
            uint4 k_u4 = make_uint4(0, 0, 0, 0);
            if (pp >= 0) {
                const int64_t k_off = (int64_t)pp * stride_k_block +
                                      (int64_t)(s.tile_po[blk_j] + sub_c) * stride_k_token +
                                      (int64_t)kv_head * stride_k_head + d16;
                k_u4 = __ldg(reinterpret_cast<const uint4*>(k_cache_ptr + k_off));
            }
            uint32_t h0, h1, h2, h3, h4, h5, h6, h7;
            dequant_e4m3x4_to_half2x2(k_u4.x, h0, h1);
            dequant_e4m3x4_to_half2x2(k_u4.y, h2, h3);
            dequant_e4m3x4_to_half2x2(k_u4.z, h4, h5);
            dequant_e4m3x4_to_half2x2(k_u4.w, h6, h7);
            *reinterpret_cast<uint4*>(&s.kv.K[n][d16])     = make_uint4(h0, h1, h2, h3);
            *reinterpret_cast<uint4*>(&s.kv.K[n][d16 + 8]) = make_uint4(h4, h5, h6, h7);
        }
        __syncthreads();

        // Step B: Tensor Core QK^T: S[16, 32] = Q[16, 256] @ K[32, 256]^T
        const int n_base = warp_id * 8;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        #pragma unroll
        for (int k = 0; k < 256; k += 8) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s.Q[gid][k + 2 * t4]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s.Q[gid + 8][k + 2 * t4]);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s.kv.K[n_base + gid][k + 2 * t4]);
            mma_m16n8k8_f32_f16(s0, s1, s2, s3, a0, a1, b0, s0, s1, s2, s3);
        }

        // Scale & exact per-row membership + causal mask!
        const int col_even = n_base + 2 * t4;
        const int col_odd  = col_even + 1;
        const int bj_e = col_even >> 2;
        const int bj_o = col_odd >> 2;
        const int tok_e = s.tile_tok0[bj_e] + (col_even & 3);
        const int tok_o = s.tile_tok0[bj_o] + (col_odd & 3);
        const bool pp_ok_e = (s.tile_pp[bj_e] >= 0);
        const bool pp_ok_o = (s.tile_pp[bj_o] >= 0);
        const uint8_t m_e = s.tile_mask[bj_e];
        const uint8_t m_o = s.tile_mask[bj_o];

        const int b_top = gid >> 2;       // 0 or 1
        const int b_bot = (gid + 8) >> 2; // 2 or 3
        const uint8_t bit_top = (uint8_t)(1u << b_top);
        const uint8_t bit_bot = (uint8_t)(1u << b_bot);
        const uint8_t tbit_top = (uint8_t)(bit_top << 4);
        const uint8_t tbit_bot = (uint8_t)(bit_bot << 4);

        const bool val_te = pp_ok_e && (((m_e & bit_top) != 0) || (((m_e & tbit_top) != 0) && (tok_e <= pos_b[b_top])));
        const bool val_to = pp_ok_o && (((m_o & bit_top) != 0) || (((m_o & tbit_top) != 0) && (tok_o <= pos_b[b_top])));
        const bool val_be = pp_ok_e && (((m_e & bit_bot) != 0) || (((m_e & tbit_bot) != 0) && (tok_e <= pos_b[b_bot])));
        const bool val_bo = pp_ok_o && (((m_o & bit_bot) != 0) || (((m_o & tbit_bot) != 0) && (tok_o <= pos_b[b_bot])));

        s.S[gid][col_even]     = val_te ? (s0 * score_scale) : kNegInf;
        s.S[gid][col_odd]      = val_to ? (s1 * score_scale) : kNegInf;
        s.S[gid + 8][col_even] = val_be ? (s2 * score_scale) : kNegInf;
        s.S[gid + 8][col_odd]  = val_bo ? (s3 * score_scale) : kNegInf;
        __syncthreads();

        // Step C: Online base-2 Softmax across 32 columns for all 16 rows (16 groups of 8 threads = 128 threads!)
        {
            const int m = tid >> 3;     // row 0..15
            const int sub8 = tid & 7;   // 0..7 -> handles 4 columns (4*sub8 .. +3)
            float v0 = s.S[m][sub8 * 4 + 0];
            float v1 = s.S[m][sub8 * 4 + 1];
            float v2 = s.S[m][sub8 * 4 + 2];
            float v3 = s.S[m][sub8 * 4 + 3];
            float local_max = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
            // Reduce max across 8 threads (width-8 subwarp!)
            #pragma unroll
            for (int off = 4; off >= 1; off >>= 1) {
                local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, off, 8));
            }
            const float prev_max = s.row_max[m];
            const float next_max = fmaxf(prev_max, local_max);
            const float alpha = exp2f(prev_max - next_max);

            float p0 = (v0 > -1.0e19f) ? exp2f(v0 - next_max) : 0.0f;
            float p1 = (v1 > -1.0e19f) ? exp2f(v1 - next_max) : 0.0f;
            float p2 = (v2 > -1.0e19f) ? exp2f(v2 - next_max) : 0.0f;
            float p3 = (v3 > -1.0e19f) ? exp2f(v3 - next_max) : 0.0f;

            float local_sum = p0 + p1 + p2 + p3;
            #pragma unroll
            for (int off = 4; off >= 1; off >>= 1) {
                local_sum += __shfl_xor_sync(0xffffffffu, local_sum, off, 8);
            }
            *reinterpret_cast<__half2*>(&s.P[m][sub8 * 4 + 0]) = __floats2half2_rn(p0, p1);
            *reinterpret_cast<__half2*>(&s.P[m][sub8 * 4 + 2]) = __floats2half2_rn(p2, p3);
            if (sub8 == 0) {
                s.alpha[m] = alpha;
                s.row_max[m] = next_max;
                s.row_norm[m] = s.row_norm[m] * alpha + local_sum;
            }
        }

        // Step D: Coalesced uint4 load & PTX dequant of V[32, 256] transposed into s.kv.VT[256][40]
        // Note: s.kv.K is no longer needed because Step B finished before __syncthreads()!
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int n = it * 8 + (tid >> 4); // 0..31
            const int d16 = (tid & 15) * 16;
            const int blk_j = n >> 2;
            const int sub_c = n & 3;
            const int pp = s.tile_pp[blk_j];
            uint4 v_u4 = make_uint4(0, 0, 0, 0);
            if (pp >= 0) {
                const int64_t v_off = (int64_t)pp * stride_v_block +
                                      (int64_t)(s.tile_po[blk_j] + sub_c) * stride_v_token +
                                      (int64_t)kv_head * stride_v_head + d16;
                v_u4 = __ldg(reinterpret_cast<const uint4*>(v_cache_ptr + v_off));
            }
            uint32_t r[8];
            dequant_e4m3x4_to_half2x2(v_u4.x, r[0], r[1]);
            dequant_e4m3x4_to_half2x2(v_u4.y, r[2], r[3]);
            dequant_e4m3x4_to_half2x2(v_u4.z, r[4], r[5]);
            dequant_e4m3x4_to_half2x2(v_u4.w, r[6], r[7]);
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                const __half2 h2 = *reinterpret_cast<const __half2*>(&r[w]);
                s.kv.VT[d16 + 2 * w + 0][n] = __low2half(h2);
                s.kv.VT[d16 + 2 * w + 1][n] = __high2half(h2);
            }
        }
        __syncthreads();

        // Step E: Rescale O_acc by alpha & Tensor Core PV: O_acc[16, 256] += P[16, 32] @ V[32, 256]
        const float a_top = s.alpha[gid];
        const float a_bot = s.alpha[gid + 8];
        #pragma unroll
        for (int sub = 0; sub < 8; ++sub) {
            acc[sub][0] *= a_top;
            acc[sub][1] *= a_top;
            acc[sub][2] *= a_bot;
            acc[sub][3] *= a_bot;
        }

        #pragma unroll
        for (int k = 0; k < 32; k += 8) {
            const uint32_t p0 = *reinterpret_cast<const uint32_t*>(&s.P[gid][k + 2 * t4]);
            const uint32_t p1 = *reinterpret_cast<const uint32_t*>(&s.P[gid + 8][k + 2 * t4]);
            #pragma unroll
            for (int sub = 0; sub < 8; ++sub) {
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s.kv.VT[d_warp + sub * 8 + gid][k + 2 * t4]);
                mma_m16n8k8_f32_f16(
                    acc[sub][0], acc[sub][1], acc[sub][2], acc[sub][3],
                    p0, p1, b0,
                    acc[sub][0], acc[sub][1], acc[sub][2], acc[sub][3]);
            }
        }
        __syncthreads();
    }

    // 3. Final Normalize + FP16 Rounding + Sigmoid Output Gate + Coalesced Store!
    const float norm_top = s.row_norm[gid];
    const float norm_bot = s.row_norm[gid + 8];
    const float inv_top = (norm_top > 0.0f) ? (output_scale / fmaxf(norm_top, 1.0e-20f)) : 0.0f;
    const float inv_bot = (norm_bot > 0.0f) ? (output_scale / fmaxf(norm_bot, 1.0e-20f)) : 0.0f;

    const int row_top = row_base + (gid >> 2);
    const int head_top = first_head + (gid & 3);
    const int row_bot = row_base + ((gid + 8) >> 2);
    const int head_bot = first_head + ((gid + 8) & 3);

    #pragma unroll
    for (int sub = 0; sub < 8; ++sub) {
        const int d = d_warp + sub * 8 + 2 * t4;
        if (row_top < num_rows) {
            float o0 = __half2float(__float2half(acc[sub][0] * inv_top));
            float o1 = __half2float(__float2half(acc[sub][1] * inv_top));
            const __half2 g2 = *reinterpret_cast<const __half2*>(
                output_gate_ptr + (int64_t)row_top * stride_gate_row + (int64_t)head_top * stride_gate_head + d);
            const float2 gf = __half22float2(g2);
            o0 *= 1.0f / (1.0f + expf(-gf.x));
            o1 *= 1.0f / (1.0f + expf(-gf.y));
            *reinterpret_cast<__half2*>(
                output_ptr + (int64_t)row_top * stride_out_row + (int64_t)head_top * stride_out_head + d) =
                __floats2half2_rn(o0, o1);
        }
        if (row_bot < num_rows) {
            float o2 = __half2float(__float2half(acc[sub][2] * inv_bot));
            float o3 = __half2float(__float2half(acc[sub][3] * inv_bot));
            const __half2 g2 = *reinterpret_cast<const __half2*>(
                output_gate_ptr + (int64_t)row_bot * stride_gate_row + (int64_t)head_bot * stride_gate_head + d);
            const float2 gf = __half22float2(g2);
            o2 *= 1.0f / (1.0f + expf(-gf.x));
            o3 *= 1.0f / (1.0f + expf(-gf.y));
            *reinterpret_cast<__half2*>(
                output_ptr + (int64_t)row_bot * stride_out_row + (int64_t)head_bot * stride_out_head + d) =
                __floats2half2_rn(o2, o3);
        }
    }
}

// ============================================================================
// 3. QSA Split-K Decode Kernel (Zero-Spill Coalesced uint2 256-byte/warp, CUDA-Graph Safe!)
//    Supports BOTH:
//      - PHYSICAL_MODE = true  (HiSparse physical indices [rows, topk] + valid_counts int32)
//      - PHYSICAL_MODE = false (Logical compressed block_indices [rows, block_topk] + positions int64)
//    1 CTA = 128 threads = 4 warps; each warp processes 1 KV token per step with 100% coalesced
//    8-byte uint2 loads across 32 lanes (= 256 bytes/warp), zero register spilling!
// ============================================================================

template <bool kPhysicalMode>
__global__ __launch_bounds__(128, 4) void qsa_sm75_splitk_decode_fp8_kernel(
    const uint8_t* __restrict__ q_ptr,
    const uint8_t* __restrict__ k_cache_ptr,
    const uint8_t* __restrict__ v_cache_ptr,
    const int32_t* __restrict__ indices_ptr,
    const void* __restrict__ pos_or_counts_ptr, // int32_t* if kPhysicalMode else int64_t*
    const int32_t* __restrict__ block_table_ptr,
    const int32_t* __restrict__ token_to_req_ptr,
    float* __restrict__ partial_out_ptr,  // [num_splits, num_rows, num_q_heads, 256]
    float* __restrict__ partial_lse_ptr,  // [num_splits, num_rows, num_q_heads]
    __half* __restrict__ output_ptr,      // used directly when num_splits == 1
    const __half* __restrict__ output_gate_ptr,
    float softmax_scale,
    float output_scale,
    int64_t stride_q_row,
    int64_t stride_q_head,
    int64_t stride_k_block,
    int64_t stride_k_token,
    int64_t stride_k_head,
    int64_t stride_v_block,
    int64_t stride_v_token,
    int64_t stride_v_head,
    int64_t stride_indices_row,
    int64_t stride_table_req,
    int64_t stride_out_row,
    int64_t stride_out_head,
    int64_t stride_gate_row,
    int64_t stride_gate_head,
    int num_rows,
    int num_q_heads,
    int num_cache_blocks,
    int num_requests,
    int topk,
    int block_topk,
    int page_size,
    int page_table_width,
    int physical_block_stride,
    int num_splits) {

    const int row = blockIdx.x;
    const int kv_head = blockIdx.y;
    const int split_id = blockIdx.z;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5; // 0..3
    const int lane = tid & 31;    // 0..31 -> d8 = lane * 8
    const int d8 = lane * 8;
    const int first_head = kv_head * 4;

    const int req = token_to_req_ptr[row];
    const bool req_ok = (req >= 0 && req < num_requests);
    const int safe_req = req_ok ? req : 0;

    int valid_count = 0;
    int pos = -1;
    int vis_blocks = 0;
    int exp_count = 0;
    int tail_start = 0;
    int tail_count = 0;

    if constexpr (kPhysicalMode) {
        valid_count = reinterpret_cast<const int32_t*>(pos_or_counts_ptr)[row];
    } else {
        pos = (int)reinterpret_cast<const int64_t*>(pos_or_counts_ptr)[row];
        const int seq_len = (pos + 1 > 0) ? (pos + 1) : 0;
        vis_blocks = seq_len >> 2;
        const int comp_blks = (vis_blocks < block_topk) ? vis_blocks : block_topk;
        exp_count = comp_blks * 4;
        tail_start = vis_blocks * 4;
        tail_count = seq_len - tail_start;
        valid_count = exp_count + tail_count;
    }
    if (valid_count > topk) valid_count = topk;
    if (valid_count < 0) valid_count = 0;

    // Load Q[4 heads, d8..d8+7] into registers (4 heads x 4 half2 = 16 uint32 regs!)
    __half2 q_reg[4][4];
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        const uint2 q_u2 = *reinterpret_cast<const uint2*>(
            q_ptr + (int64_t)row * stride_q_row + (int64_t)(first_head + h) * stride_q_head + d8);
        uint32_t r0, r1, r2, r3;
        dequant_e4m3x4_to_half2x2(q_u2.x, r0, r1);
        dequant_e4m3x4_to_half2x2(q_u2.y, r2, r3);
        q_reg[h][0] = *reinterpret_cast<const __half2*>(&r0);
        q_reg[h][1] = *reinterpret_cast<const __half2*>(&r1);
        q_reg[h][2] = *reinterpret_cast<const __half2*>(&r2);
        q_reg[h][3] = *reinterpret_cast<const __half2*>(&r3);
    }

    float max_val[4] = {kNegInf, kNegInf, kNegInf, kNegInf};
    float norm_val[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc[4][8];
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[h][j] = 0.0f;
    }

    const float score_scale = softmax_scale * kLog2E;

    // Interleave columns across num_splits * 4 warps!
    const int step = num_splits * 4;
    const int start_col = split_id * 4 + warp_id;

    for (int col = start_col; col < valid_count; col += step) {
        int sel_tok = -1;
        if constexpr (kPhysicalMode) {
            sel_tok = indices_ptr[(int64_t)row * stride_indices_row + col];
        } else {
            if (col < exp_count) {
                const int blk = indices_ptr[(int64_t)row * stride_indices_row + (col >> 2)];
                if (blk >= 0) sel_tok = blk * 4 + (col & 3);
                if (sel_tok > pos) sel_tok = -1;
            } else if (col - exp_count < tail_count) {
                sel_tok = tail_start + (col - exp_count);
                if (sel_tok > pos) sel_tok = -1;
            }
        }

        if (!req_ok || sel_tok < 0) continue;

        int phys_page = -1;
        int page_off = 0;
        if constexpr (kPhysicalMode) {
            phys_page = sel_tok / physical_block_stride;
            page_off  = sel_tok % physical_block_stride;
            if (page_off >= page_size) phys_page = -1;
        } else {
            const int sel_page = sel_tok / page_size;
            page_off = sel_tok % page_size;
            if (sel_page < page_table_width) {
                phys_page = block_table_ptr[(int64_t)safe_req * stride_table_req + sel_page];
            }
        }
        if (phys_page < 0 || phys_page >= num_cache_blocks) continue;

        // Coalesced 256-byte warp load of K (32 lanes x 8 bytes uint2)
        const int64_t k_off = (int64_t)phys_page * stride_k_block +
                              (int64_t)page_off * stride_k_token +
                              (int64_t)kv_head * stride_k_head + d8;
        const uint2 k_u2 = __ldg(reinterpret_cast<const uint2*>(k_cache_ptr + k_off));
        uint32_t kr0, kr1, kr2, kr3;
        dequant_e4m3x4_to_half2x2(k_u2.x, kr0, kr1);
        dequant_e4m3x4_to_half2x2(k_u2.y, kr2, kr3);
        const float2 kf0 = __half22float2(*reinterpret_cast<const __half2*>(&kr0));
        const float2 kf1 = __half22float2(*reinterpret_cast<const __half2*>(&kr1));
        const float2 kf2 = __half22float2(*reinterpret_cast<const __half2*>(&kr2));
        const float2 kf3 = __half22float2(*reinterpret_cast<const __half2*>(&kr3));

        float probs[4];
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            const float2 qf0 = __half22float2(q_reg[h][0]);
            const float2 qf1 = __half22float2(q_reg[h][1]);
            const float2 qf2 = __half22float2(q_reg[h][2]);
            const float2 qf3 = __half22float2(q_reg[h][3]);
            float dot = qf0.x * kf0.x + qf0.y * kf0.y +
                        qf1.x * kf1.x + qf1.y * kf1.y +
                        qf2.x * kf2.x + qf2.y * kf2.y +
                        qf3.x * kf3.x + qf3.y * kf3.y;
            #pragma unroll
            for (int off = 16; off >= 1; off >>= 1) {
                dot += __shfl_xor_sync(0xffffffffu, dot, off);
            }
            const float sc = dot * score_scale;
            const float next_m = fmaxf(max_val[h], sc);
            const float alpha = exp2f(max_val[h] - next_m);
            const float p = exp2f(sc - next_m);
            norm_val[h] = norm_val[h] * alpha + p;
            max_val[h] = next_m;
            probs[h] = p;
            #pragma unroll
            for (int j = 0; j < 8; ++j) acc[h][j] *= alpha;
        }

        // Coalesced 256-byte warp load of V
        const int64_t v_off = (int64_t)phys_page * stride_v_block +
                              (int64_t)page_off * stride_v_token +
                              (int64_t)kv_head * stride_v_head + d8;
        const uint2 v_u2 = __ldg(reinterpret_cast<const uint2*>(v_cache_ptr + v_off));
        uint32_t vr0, vr1, vr2, vr3;
        dequant_e4m3x4_to_half2x2(v_u2.x, vr0, vr1);
        dequant_e4m3x4_to_half2x2(v_u2.y, vr2, vr3);
        const float2 vf0 = __half22float2(*reinterpret_cast<const __half2*>(&vr0));
        const float2 vf1 = __half22float2(*reinterpret_cast<const __half2*>(&vr1));
        const float2 vf2 = __half22float2(*reinterpret_cast<const __half2*>(&vr2));
        const float2 vf3 = __half22float2(*reinterpret_cast<const __half2*>(&vr3));

        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            const float p = probs[h];
            acc[h][0] += p * vf0.x;
            acc[h][1] += p * vf0.y;
            acc[h][2] += p * vf1.x;
            acc[h][3] += p * vf1.y;
            acc[h][4] += p * vf2.x;
            acc[h][5] += p * vf2.y;
            acc[h][6] += p * vf3.x;
            acc[h][7] += p * vf3.y;
        }
    }

    // Merge the 4 warps inside this CTA via 16.5 KB shared memory
    __shared__ float s_max[4][4];   // [warp][head]
    __shared__ float s_norm[4][4];  // [warp][head]
    __shared__ float s_acc[4][4][256]; // [warp][head][dim] = 16 KB

    if (lane == 0) {
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            s_max[warp_id][h] = max_val[h];
            s_norm[warp_id][h] = norm_val[h];
        }
    }
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            s_acc[warp_id][h][d8 + j] = acc[h][j];
        }
    }
    __syncthreads();

    // Warp h (warp_id = 0..3) finalizes head h (256 dims across 32 lanes = 8 dims/lane)!
    const int h = warp_id;
    const int head_idx = first_head + h;
    float m_all = kNegInf;
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        if (s_norm[w][h] > 0.0f) m_all = fmaxf(m_all, s_max[w][h]);
    }

    float n_all = 0.0f;
    float out_f[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if (m_all > -1.0e19f) {
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            if (s_norm[w][h] > 0.0f) {
                const float scale_w = exp2f(s_max[w][h] - m_all);
                n_all += s_norm[w][h] * scale_w;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    out_f[j] += s_acc[w][h][d8 + j] * scale_w;
                }
            }
        }
    }

    const bool has_val = (n_all > 0.0f);
    const float inv_n = has_val ? (output_scale / fmaxf(n_all, 1.0e-20f)) : 0.0f;

    if (num_splits == 1) {
        #pragma unroll
        for (int j = 0; j < 8; j += 2) {
            float o0 = __half2float(__float2half(out_f[j] * inv_n));
            float o1 = __half2float(__float2half(out_f[j + 1] * inv_n));
            const __half2 g2 = *reinterpret_cast<const __half2*>(
                output_gate_ptr + (int64_t)row * stride_gate_row + (int64_t)head_idx * stride_gate_head + d8 + j);
            const float2 gf = __half22float2(g2);
            o0 *= 1.0f / (1.0f + expf(-gf.x));
            o1 *= 1.0f / (1.0f + expf(-gf.y));
            *reinterpret_cast<__half2*>(
                output_ptr + (int64_t)row * stride_out_row + (int64_t)head_idx * stride_out_head + d8 + j) =
                __floats2half2_rn(o0, o1);
        }
    } else {
        const int64_t p_row = (int64_t)split_id * num_rows + row;
        float* dst = partial_out_ptr + (p_row * num_q_heads + head_idx) * 256 + d8;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            dst[j] = out_f[j] * inv_n;
        }
        if (lane == 0) {
            partial_lse_ptr[p_row * num_q_heads + head_idx] =
                has_val ? (m_all + log2f(fmaxf(n_all, 1.0e-20f))) : -INFINITY;
        }
    }
}

__global__ void qsa_sm75_merge_splitk_kernel(
    const float* __restrict__ partial_out_ptr, // [num_splits, num_rows, num_q_heads, 256]
    const float* __restrict__ partial_lse_ptr, // [num_splits, num_rows, num_q_heads]
    const __half* __restrict__ output_gate_ptr,
    __half* __restrict__ output_ptr,
    int64_t stride_out_row,
    int64_t stride_out_head,
    int64_t stride_gate_row,
    int64_t stride_gate_head,
    int num_rows,
    int num_q_heads,
    int num_splits) {
    // Grid: (num_rows, num_q_heads), Block: 128 threads (2 floats per thread for D=256)
    const int row = blockIdx.x;
    const int head = blockIdx.y;
    const int d2 = threadIdx.x * 2;

    float max_lse = -INFINITY;
    for (int s = 0; s < num_splits; ++s) {
        const float lse = partial_lse_ptr[((int64_t)s * num_rows + row) * num_q_heads + head];
        if (lse > max_lse) max_lse = lse;
    }

    float o0 = 0.0f, o1 = 0.0f;
    if (isfinite(max_lse)) {
        float sum_w = 0.0f;
        for (int s = 0; s < num_splits; ++s) {
            const int64_t idx = ((int64_t)s * num_rows + row) * num_q_heads + head;
            const float lse = partial_lse_ptr[idx];
            if (isfinite(lse)) {
                const float w = exp2f(lse - max_lse);
                sum_w += w;
                const float2 v = *reinterpret_cast<const float2*>(partial_out_ptr + idx * 256 + d2);
                o0 += w * v.x;
                o1 += w * v.y;
            }
        }
        const float inv_w = 1.0f / fmaxf(sum_w, 1.0e-20f);
        o0 = __half2float(__float2half(o0 * inv_w));
        o1 = __half2float(__float2half(o1 * inv_w));
    }

    const __half2 g2 = *reinterpret_cast<const __half2*>(
        output_gate_ptr + (int64_t)row * stride_gate_row + (int64_t)head * stride_gate_head + d2);
    const float2 gf = __half22float2(g2);
    o0 *= 1.0f / (1.0f + expf(-gf.x));
    o1 *= 1.0f / (1.0f + expf(-gf.y));
    *reinterpret_cast<__half2*>(
        output_ptr + (int64_t)row * stride_out_row + (int64_t)head * stride_out_head + d2) =
        __floats2half2_rn(o0, o1);
}

// ============================================================================
// 4. HiSparse 1M Sparse Selected-Row Mask Kernel:
//    Marks ONLY the 4-token compressed blocks actually selected by QSAIndexer
//    (intersected with plan_miss_mask) so unselected offloaded rows are NEVER
//    copied over PCIe during long-context (>180K..1M) chunked prefill!
// ============================================================================

__global__ void qsa_mark_selected_staged_rows_kernel(
    const int32_t* __restrict__ block_indices, // [num_rows, block_topk]
    const int64_t* __restrict__ positions,     // [num_rows]
    const int32_t* __restrict__ req_ids,       // [num_rows]
    const int32_t* __restrict__ plan_bt,       // [num_reqs, max_pages]
    const int32_t* __restrict__ plan_miss_mask,// [total_staged_rows]
    int32_t* __restrict__ out_miss_mask,       // [total_staged_rows] (zero-initialized)
    int num_rows,
    int block_topk,
    int stride_indices_row,
    int stride_bt_req,
    int max_pages,
    int num_reqs,
    int block_size,
    int64_t total_staged_rows) {
    const int row = blockIdx.x;
    if (row >= num_rows) return;
    const int req = req_ids[row];
    if (req < 0 || req >= num_reqs) return;

    const int pos = (int)positions[row];
    const int seq_len = (pos + 1 > 0) ? (pos + 1) : 0;
    const int vis_blocks = seq_len >> 2;
    const int n_sel = (vis_blocks < block_topk) ? vis_blocks : block_topk;
    const int tail_count = seq_len & 3;
    const int total_items = n_sel + (tail_count > 0 ? 1 : 0);

    for (int i = threadIdx.x; i < total_items; i += blockDim.x) {
        const int blk = (i < n_sel) ? block_indices[(int64_t)row * stride_indices_row + i] : vis_blocks;
        if (blk < 0) continue;
        const int tok0 = blk * 4;
        const int logical_page = tok0 / block_size;
        const int page_off = tok0 % block_size;
        if (logical_page < 0 || logical_page >= max_pages) continue;
        const int staged_page = plan_bt[(int64_t)req * stride_bt_req + logical_page];
        if (staged_page < 0) continue;
        const int64_t base_row = (int64_t)staged_page * block_size + page_off;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int64_t r = base_row + c;
            if (r < total_staged_rows && plan_miss_mask[r] != 0) {
                out_miss_mask[r] = 1;
            }
        }
    }
}

// ============================================================================
// 5. HiSparse 1M Zero-OOM Deterministic Compact Compressed-Block Staging:
//    Deduplicates selected 4-token compressed blocks (+ causal tail block)
//    via L2-resident byte flags + 2-pass prefix scan, builds a page_size=4
//    compact block_table [num_reqs, max_cblocks_per_req], and gathers ONLY
//    unique selected 4-token blocks from resident GPU cache (if hit) or UVA
//    pinned host cache in sorted ascending memory order.
// ============================================================================

__global__ void qsa_mark_compact_cblocks_kernel(
    const int32_t* __restrict__ block_indices, // [sub_rows, block_topk]
    const int64_t* __restrict__ positions,     // [sub_rows]
    const int32_t* __restrict__ req_ids,       // [sub_rows]
    const int32_t* __restrict__ plan_bt,       // [num_reqs, max_pages]
    uint8_t* __restrict__ cblock_used,         // [total_staged_cblocks]
    int sub_rows,
    int block_topk,
    int stride_indices_row,
    int stride_bt_req,
    int max_pages,
    int num_reqs,
    int orig_block_size,
    int total_staged_cblocks) {
    const int row = blockIdx.x;
    if (row >= sub_rows) return;
    const int req = req_ids[row];
    if (req < 0 || req >= num_reqs) return;

    const int pos = (int)positions[row];
    const int seq_len = (pos + 1 > 0) ? (pos + 1) : 0;
    const int vis_blocks = seq_len >> 2;
    const int n_sel = (vis_blocks < block_topk) ? vis_blocks : block_topk;
    const int tail_count = seq_len & 3;
    const int total_items = n_sel + (tail_count > 0 ? 1 : 0);

    for (int i = threadIdx.x; i < total_items; i += blockDim.x) {
        const int blk = (i < n_sel) ? block_indices[(int64_t)row * stride_indices_row + i] : vis_blocks;
        if (blk < 0) continue;
        const int tok0 = blk * 4;
        const int orig_page = tok0 / orig_block_size;
        const int orig_off  = tok0 % orig_block_size;
        if (orig_page < 0 || orig_page >= max_pages) continue;
        const int staged_page = plan_bt[(int64_t)req * stride_bt_req + orig_page];
        if (staged_page < 0) continue;
        const int sc = (int)(((int64_t)staged_page * orig_block_size + orig_off) >> 2);
        if (sc >= 0 && sc < total_staged_cblocks) {
            cblock_used[sc] = 1;
        }
    }
}

__global__ void qsa_scan_cblocks_pass1_kernel(
    const uint8_t* __restrict__ cblock_used,
    int32_t* __restrict__ tile_sums,
    int total_staged_cblocks) {
    __shared__ int s_warp[8];
    const int tid = threadIdx.x; // 0..255
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int base = (blockIdx.x * 256 + tid) * 4;

    int c = 0;
    if (base + 3 < total_staged_cblocks) {
        const uint32_t v = *reinterpret_cast<const uint32_t*>(cblock_used + base);
        c = (int)(v & 0xFFu) + (int)((v >> 8) & 0xFFu) +
            (int)((v >> 16) & 0xFFu) + (int)((v >> 24) & 0xFFu);
    } else {
        for (int j = 0; j < 4; ++j) {
            if (base + j < total_staged_cblocks) c += (int)cblock_used[base + j];
        }
    }

    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int n = __shfl_up_sync(0xffffffffu, c, off);
        if (lane >= off) c += n;
    }
    if (lane == 31) s_warp[warp_id] = c;
    __syncthreads();

    if (tid == 0) {
        int tot = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_warp[w];
        tile_sums[blockIdx.x] = tot;
    }
}

__global__ void qsa_scan_tile_offsets_kernel(
    const int32_t* __restrict__ tile_sums,
    int32_t* __restrict__ tile_offsets,
    int32_t* __restrict__ d_num_compact,
    int num_tiles) {
    // Supports up to 4096 tiles = 4,194,304 compressed blocks = 16,777,216 (16M) tokens!
    __shared__ int s_warp[32];
    const int tid = threadIdx.x; // 0..1023
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int base = tid * 4;

    int v0 = (base + 0 < num_tiles) ? tile_sums[base + 0] : 0;
    int v1 = (base + 1 < num_tiles) ? tile_sums[base + 1] : 0;
    int v2 = (base + 2 < num_tiles) ? tile_sums[base + 2] : 0;
    int v3 = (base + 3 < num_tiles) ? tile_sums[base + 3] : 0;
    int sum4 = v0 + v1 + v2 + v3;

    int inc = sum4;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int n = __shfl_up_sync(0xffffffffu, inc, off);
        if (lane >= off) inc += n;
    }
    if (lane == 31) s_warp[warp_id] = inc;
    __syncthreads();

    if (warp_id == 0) {
        int ws = s_warp[lane];
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int n = __shfl_up_sync(0xffffffffu, ws, off);
            if (lane >= off) ws += n;
        }
        s_warp[lane] = ws;
    }
    __syncthreads();

    const int warp_excl = (warp_id > 0) ? s_warp[warp_id - 1] : 0;
    const int thread_excl = warp_excl + (inc - sum4);

    if (base + 0 < num_tiles) tile_offsets[base + 0] = thread_excl;
    if (base + 1 < num_tiles) tile_offsets[base + 1] = thread_excl + v0;
    if (base + 2 < num_tiles) tile_offsets[base + 2] = thread_excl + v0 + v1;
    if (base + 3 < num_tiles) tile_offsets[base + 3] = thread_excl + v0 + v1 + v2;
    if (tid == 1023) {
        *d_num_compact = s_warp[31];
    }
}

__global__ void qsa_emit_compact_slots_kernel(
    const uint8_t* __restrict__ cblock_used,
    const int32_t* __restrict__ tile_offsets,
    int32_t* __restrict__ cblock_slot,
    int32_t* __restrict__ compact_base_row,
    int total_staged_cblocks,
    int max_compact_blocks) {
    __shared__ int s_warp[8];
    const int tid = threadIdx.x; // 0..255
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int base = (blockIdx.x * 256 + tid) * 4;

    uint8_t u0 = (base + 0 < total_staged_cblocks) ? cblock_used[base + 0] : 0;
    uint8_t u1 = (base + 1 < total_staged_cblocks) ? cblock_used[base + 1] : 0;
    uint8_t u2 = (base + 2 < total_staged_cblocks) ? cblock_used[base + 2] : 0;
    uint8_t u3 = (base + 3 < total_staged_cblocks) ? cblock_used[base + 3] : 0;
    const int sum4 = (int)u0 + (int)u1 + (int)u2 + (int)u3;

    int inc = sum4;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int n = __shfl_up_sync(0xffffffffu, inc, off);
        if (lane >= off) inc += n;
    }
    if (lane == 31) s_warp[warp_id] = inc;
    __syncthreads();

    if (tid < 8) {
        int ws = s_warp[tid];
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            const int n = __shfl_up_sync(0xffu, ws, off, 8);
            if (tid >= off) ws += n;
        }
        s_warp[tid] = ws;
    }
    __syncthreads();

    const int warp_excl = (warp_id > 0) ? s_warp[warp_id - 1] : 0;
    int cur = tile_offsets[blockIdx.x] + warp_excl + (inc - sum4);

    const uint8_t us[4] = {u0, u1, u2, u3};
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int sc = base + j;
        if (sc < total_staged_cblocks && us[j] != 0) {
            const int sl = cur++;
            if (sl < max_compact_blocks) {
                cblock_slot[sc] = sl;
                compact_base_row[sl] = sc * 4;
            } else {
                cblock_slot[sc] = -1;
            }
        }
    }
}

__global__ void qsa_build_compact_bt_kernel(
    const int32_t* __restrict__ plan_bt,
    const uint8_t* __restrict__ cblock_used,
    const int32_t* __restrict__ cblock_slot,
    int32_t* __restrict__ compact_bt,
    int stride_bt_req,
    int max_pages,
    int orig_block_size,
    int max_cblocks_per_req,
    int total_staged_cblocks) {
    const int blk = blockIdx.x * blockDim.x + threadIdx.x;
    const int req = blockIdx.y;
    if (blk >= max_cblocks_per_req) return;

    const int tok0 = blk * 4;
    const int orig_page = tok0 / orig_block_size;
    const int orig_off  = tok0 % orig_block_size;
    int out_slot = -1;
    if (orig_page < max_pages) {
        const int staged_page = plan_bt[(int64_t)req * stride_bt_req + orig_page];
        if (staged_page >= 0) {
            const int sc = (int)(((int64_t)staged_page * orig_block_size + orig_off) >> 2);
            if (sc >= 0 && sc < total_staged_cblocks && cblock_used[sc] != 0) {
                out_slot = cblock_slot[sc];
            }
        }
    }
    compact_bt[(int64_t)req * max_cblocks_per_req + blk] = out_slot;
}

__global__ void qsa_gather_compact_kv_512b_kernel(
    const uint8_t* __restrict__ resident_ptr, // [num_res_blocks, res_block_size, 512] or nullptr
    const uint8_t* __restrict__ host_ptr,     // [num_host_blocks, host_block_size, 512]
    const int32_t* __restrict__ plan_row_ids, // [total_staged_rows]
    const int32_t* __restrict__ plan_gpu_row_ids, // [total_staged_rows] or nullptr
    const int32_t* __restrict__ compact_base_row, // [max_compact_blocks]
    const int32_t* __restrict__ d_num_compact,
    uint8_t* __restrict__ staged_compact_ptr, // [max_compact_blocks, 4, 512] contiguous
    int64_t stride_res_block,
    int64_t stride_res_token,
    int res_num_blocks,
    int res_block_size,
    int64_t stride_host_block,
    int64_t stride_host_token,
    int host_num_blocks,
    int host_block_size,
    int64_t total_staged_rows,
    int max_compact_blocks) {
    // 256 threads = 8 warps -> 2 compact 4-token blocks per CTA (1 warp = 32 x uint4 = 512 bytes = 1 token row!)
    const int warp_id = threadIdx.x >> 5; // 0..7
    const int lane = threadIdx.x & 31;    // 0..31
    const int slot = blockIdx.x * 2 + (warp_id >> 2);
    const int n_comp = *d_num_compact;
    const int limit = (n_comp < max_compact_blocks) ? n_comp : max_compact_blocks;
    if (slot >= limit) return;

    const int c = warp_id & 3;
    const int64_t plan_row = (int64_t)compact_base_row[slot] + c;
    uint4 val = make_uint4(0, 0, 0, 0);
    bool loaded = false;

    if (resident_ptr != nullptr && plan_gpu_row_ids != nullptr && plan_row >= 0 && plan_row < total_staged_rows) {
        const int gpu_row = plan_gpu_row_ids[plan_row];
        if (gpu_row >= 0) {
            const int rb = gpu_row / res_block_size;
            const int ro = gpu_row % res_block_size;
            if (rb < res_num_blocks) {
                const int64_t byte_off = (int64_t)rb * stride_res_block + (int64_t)ro * stride_res_token + lane * 16;
                val = __ldg(reinterpret_cast<const uint4*>(resident_ptr + byte_off));
                loaded = true;
            }
        }
    }
    if (!loaded && plan_row >= 0 && plan_row < total_staged_rows) {
        const int host_row = plan_row_ids[plan_row];
        if (host_row >= 0) {
            const int hb = host_row / host_block_size;
            const int ho = host_row % host_block_size;
            if (hb < host_num_blocks) {
                const int64_t byte_off = (int64_t)hb * stride_host_block + (int64_t)ho * stride_host_token + lane * 16;
                val = *reinterpret_cast<const uint4*>(host_ptr + byte_off);
            }
        }
    }

    reinterpret_cast<uint4*>(staged_compact_ptr + ((int64_t)slot * 4 + c) * 512)[lane] = val;
}

} // namespace

// ============================================================================
// Host C++ Entrypoints
// ============================================================================

void qsa_gather_compressed_keys(
    torch::Tensor k_cache,
    torch::Tensor page_table,
    torch::Tensor k_out,
    int64_t num_cols) {
    const at::cuda::OptionalCUDAGuard device_guard(device_of(k_cache));
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    const int page_size = k_cache.size(1);
    const int max_pages = page_table.size(1);
    const int threads = 256;
    const int blocks = (int)((num_cols * 16 + threads - 1) / threads);
    if (blocks <= 0) return;
    qsa_gather_compressed_keys_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const uint4*>(k_cache.data_ptr()),
        page_table.data_ptr<int32_t>(),
        reinterpret_cast<uint4*>(k_out.data_ptr()),
        k_cache.stride(0) / 8,
        k_cache.stride(1) / 8,
        page_size,
        max_pages,
        (int)num_cols);
}

void qsa_relu_sum4_mask(
    torch::Tensor scores,
    torch::Tensor visible_blocks,
    torch::Tensor logits,
    int64_t q_offset) {
    const at::cuda::OptionalCUDAGuard device_guard(device_of(scores));
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    const int B = logits.size(0);
    const int Lc = logits.size(1);
    if (B <= 0 || Lc <= 0) return;
    const int threads = 256;
    const dim3 grid(((Lc + 1) / 2 + threads - 1) / threads, B);
    qsa_relu_sum4_mask_kernel<<<grid, threads, 0, stream>>>(
        reinterpret_cast<const __half*>(scores.data_ptr()),
        visible_blocks.data_ptr<int32_t>(),
        logits.data_ptr<float>(),
        B,
        (int)q_offset,
        Lc,
        scores.stride(0),
        logits.stride(0));
}

void qsa_prefill_union4_fp8(
    torch::Tensor q,
    torch::Tensor k_cache,
    torch::Tensor v_cache,
    torch::Tensor block_indices,
    torch::Tensor positions,
    torch::Tensor block_table,
    torch::Tensor token_to_req,
    torch::Tensor output_gate,
    torch::Tensor out,
    torch::Tensor union_phys_page,
    torch::Tensor union_page_off,
    torch::Tensor union_logical_tok0,
    torch::Tensor union_row_mask,
    torch::Tensor union_counts,
    double softmax_scale,
    double output_scale) {
    const at::cuda::OptionalCUDAGuard device_guard(device_of(q));
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    const int num_rows = q.size(0);
    if (num_rows == 0) return;
    const int num_groups = (num_rows + 3) / 4;
    const int num_kv_heads = k_cache.size(2);

    qsa_build_group4_union_kernel<<<num_groups, 128, 0, stream>>>(
        block_indices.data_ptr<int32_t>(),
        positions.data_ptr<int64_t>(),
        block_table.data_ptr<int32_t>(),
        token_to_req.data_ptr<int32_t>(),
        union_phys_page.data_ptr<int32_t>(),
        union_page_off.data_ptr<int16_t>(),
        union_logical_tok0.data_ptr<int32_t>(),
        union_row_mask.data_ptr<uint8_t>(),
        union_counts.data_ptr<int32_t>(),
        num_rows,
        (int)block_indices.size(1),
        (int)block_indices.stride(0),
        (int)block_table.stride(0),
        (int)k_cache.size(1),
        (int)block_table.size(1),
        (int)k_cache.size(0),
        (int)block_table.size(0));

    const size_t smem_bytes = sizeof(Union4SharedStorage);
    const dim3 grid(num_groups, num_kv_heads);
    qsa_sm75_union4_mma_fp8_kernel<<<grid, 128, smem_bytes, stream>>>(
        reinterpret_cast<const uint8_t*>(q.data_ptr()),
        reinterpret_cast<const uint8_t*>(k_cache.data_ptr()),
        reinterpret_cast<const uint8_t*>(v_cache.data_ptr()),
        positions.data_ptr<int64_t>(),
        union_phys_page.data_ptr<int32_t>(),
        union_page_off.data_ptr<int16_t>(),
        union_logical_tok0.data_ptr<int32_t>(),
        union_row_mask.data_ptr<uint8_t>(),
        union_counts.data_ptr<int32_t>(),
        reinterpret_cast<const __half*>(output_gate.data_ptr()),
        reinterpret_cast<__half*>(out.data_ptr()),
        (float)softmax_scale,
        (float)output_scale,
        q.stride(0),
        q.stride(1),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        v_cache.stride(0),
        v_cache.stride(1),
        v_cache.stride(2),
        out.stride(0),
        out.stride(1),
        output_gate.stride(0),
        output_gate.stride(1),
        num_rows);
}

void qsa_decode_splitk_fp8(
    torch::Tensor q,
    torch::Tensor k_cache,
    torch::Tensor v_cache,
    torch::Tensor indices,
    torch::Tensor pos_or_counts,
    torch::Tensor block_table,
    torch::Tensor token_to_req,
    torch::Tensor partial_out,
    torch::Tensor partial_lse,
    torch::Tensor output_gate,
    torch::Tensor out,
    double softmax_scale,
    double output_scale,
    int64_t topk,
    int64_t block_topk,
    int64_t physical_block_stride,
    int64_t num_splits,
    bool physical_mode) {
    const at::cuda::OptionalCUDAGuard device_guard(device_of(q));
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    const int num_rows = q.size(0);
    if (num_rows == 0) return;
    const int num_q_heads = q.size(1);
    const int num_kv_heads = k_cache.size(2);
    const dim3 grid(num_rows, num_kv_heads, (int)num_splits);

    float* p_out = (num_splits > 1) ? partial_out.data_ptr<float>() : nullptr;
    float* p_lse = (num_splits > 1) ? partial_lse.data_ptr<float>() : nullptr;

    if (physical_mode) {
        qsa_sm75_splitk_decode_fp8_kernel<true><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const uint8_t*>(q.data_ptr()),
            reinterpret_cast<const uint8_t*>(k_cache.data_ptr()),
            reinterpret_cast<const uint8_t*>(v_cache.data_ptr()),
            indices.data_ptr<int32_t>(),
            pos_or_counts.data_ptr<int32_t>(),
            block_table.data_ptr<int32_t>(),
            token_to_req.data_ptr<int32_t>(),
            p_out, p_lse,
            reinterpret_cast<__half*>(out.data_ptr()),
            reinterpret_cast<const __half*>(output_gate.data_ptr()),
            (float)softmax_scale, (float)output_scale,
            q.stride(0), q.stride(1),
            k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
            v_cache.stride(0), v_cache.stride(1), v_cache.stride(2),
            indices.stride(0), block_table.stride(0),
            out.stride(0), out.stride(1),
            output_gate.stride(0), output_gate.stride(1),
            num_rows, num_q_heads,
            (int)k_cache.size(0), (int)block_table.size(0),
            (int)topk, (int)block_topk,
            (int)k_cache.size(1), (int)block_table.size(1),
            (int)physical_block_stride, (int)num_splits);
    } else {
        qsa_sm75_splitk_decode_fp8_kernel<false><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const uint8_t*>(q.data_ptr()),
            reinterpret_cast<const uint8_t*>(k_cache.data_ptr()),
            reinterpret_cast<const uint8_t*>(v_cache.data_ptr()),
            indices.data_ptr<int32_t>(),
            pos_or_counts.data_ptr<int64_t>(),
            block_table.data_ptr<int32_t>(),
            token_to_req.data_ptr<int32_t>(),
            p_out, p_lse,
            reinterpret_cast<__half*>(out.data_ptr()),
            reinterpret_cast<const __half*>(output_gate.data_ptr()),
            (float)softmax_scale, (float)output_scale,
            q.stride(0), q.stride(1),
            k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
            v_cache.stride(0), v_cache.stride(1), v_cache.stride(2),
            indices.stride(0), block_table.stride(0),
            out.stride(0), out.stride(1),
            output_gate.stride(0), output_gate.stride(1),
            num_rows, num_q_heads,
            (int)k_cache.size(0), (int)block_table.size(0),
            (int)topk, (int)block_topk,
            (int)k_cache.size(1), (int)block_table.size(1),
            (int)physical_block_stride, (int)num_splits);
    }

    if (num_splits > 1) {
        const dim3 merge_grid(num_rows, num_q_heads);
        qsa_sm75_merge_splitk_kernel<<<merge_grid, 128, 0, stream>>>(
            p_out, p_lse,
            reinterpret_cast<const __half*>(output_gate.data_ptr()),
            reinterpret_cast<__half*>(out.data_ptr()),
            out.stride(0), out.stride(1),
            output_gate.stride(0), output_gate.stride(1),
            num_rows, num_q_heads, (int)num_splits);
    }
}

void qsa_mark_selected_staged_rows(
    torch::Tensor block_indices,
    torch::Tensor positions,
    torch::Tensor req_ids,
    torch::Tensor plan_bt,
    torch::Tensor plan_miss_mask,
    torch::Tensor out_miss_mask,
    int64_t block_size) {
    const at::cuda::OptionalCUDAGuard device_guard(device_of(block_indices));
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    const int num_rows = block_indices.size(0);
    if (num_rows <= 0) return;
    out_miss_mask.zero_();
    qsa_mark_selected_staged_rows_kernel<<<num_rows, 128, 0, stream>>>(
        block_indices.data_ptr<int32_t>(),
        positions.data_ptr<int64_t>(),
        req_ids.data_ptr<int32_t>(),
        plan_bt.data_ptr<int32_t>(),
        plan_miss_mask.data_ptr<int32_t>(),
        out_miss_mask.data_ptr<int32_t>(),
        num_rows,
        (int)block_indices.size(1),
        (int)block_indices.stride(0),
        (int)plan_bt.stride(0),
        (int)plan_bt.size(1),
        (int)plan_bt.size(0),
        (int)block_size,
        plan_miss_mask.numel());
}

void qsa_compact_stage_hisparse(
    torch::Tensor block_indices,      // [sub_rows, block_topk] int32
    torch::Tensor positions,          // [sub_rows] int64
    torch::Tensor req_ids,            // [sub_rows] int32
    torch::Tensor plan_bt,            // [num_reqs, max_pages] int32
    torch::Tensor plan_row_ids,       // [1, total_staged_rows] or [total_staged_rows] int32
    torch::Tensor plan_gpu_row_ids,   // [1, total_staged_rows] or empty int32
    torch::Tensor resident_cache,     // [res_blocks, res_bs, 512] uint8 or empty
    torch::Tensor host_rows,          // [host_blocks, host_bs, 512] uint8 (pinned UVA)
    torch::Tensor staged_compact,     // [max_compact_blocks, 4, 512] uint8
    torch::Tensor compact_bt,         // [num_reqs, max_cblocks_per_req] int32
    torch::Tensor cblock_used,        // [>= total_staged_cblocks] uint8
    torch::Tensor cblock_slot,        // [>= total_staged_cblocks] int32
    torch::Tensor compact_base_row,   // [>= max_compact_blocks] int32
    torch::Tensor tile_sums,          // [>= num_tiles] int32
    torch::Tensor tile_offsets,       // [>= num_tiles] int32
    torch::Tensor d_num_compact,      // [>= 1] int32
    int64_t orig_block_size) {
    const at::cuda::OptionalCUDAGuard device_guard(device_of(block_indices));
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    const int sub_rows = (int)block_indices.size(0);
    if (sub_rows <= 0) return;

    const int num_reqs = (int)plan_bt.size(0);
    const int max_pages = (int)plan_bt.size(1);
    const int64_t total_staged_rows = plan_row_ids.numel();
    const int total_staged_cblocks = (int)(total_staged_rows >> 2);
    const int max_compact_blocks = (int)staged_compact.size(0);
    const int max_cblocks_per_req = (int)compact_bt.size(1);
    if (total_staged_cblocks <= 0 || max_compact_blocks <= 0) return;

    cudaMemsetAsync(cblock_used.data_ptr(), 0, (size_t)total_staged_cblocks, stream);

    qsa_mark_compact_cblocks_kernel<<<sub_rows, 128, 0, stream>>>(
        block_indices.data_ptr<int32_t>(),
        positions.data_ptr<int64_t>(),
        req_ids.data_ptr<int32_t>(),
        plan_bt.data_ptr<int32_t>(),
        cblock_used.data_ptr<uint8_t>(),
        sub_rows,
        (int)block_indices.size(1),
        (int)block_indices.stride(0),
        (int)plan_bt.stride(0),
        max_pages,
        num_reqs,
        (int)orig_block_size,
        total_staged_cblocks);

    const int num_tiles = (total_staged_cblocks + 1023) / 1024;
    TORCH_CHECK(num_tiles <= 4096, "qsa_compact_stage_hisparse supports up to 16M tokens (4096 tiles)");

    qsa_scan_cblocks_pass1_kernel<<<num_tiles, 256, 0, stream>>>(
        cblock_used.data_ptr<uint8_t>(),
        tile_sums.data_ptr<int32_t>(),
        total_staged_cblocks);

    qsa_scan_tile_offsets_kernel<<<1, 1024, 0, stream>>>(
        tile_sums.data_ptr<int32_t>(),
        tile_offsets.data_ptr<int32_t>(),
        d_num_compact.data_ptr<int32_t>(),
        num_tiles);

    qsa_emit_compact_slots_kernel<<<num_tiles, 256, 0, stream>>>(
        cblock_used.data_ptr<uint8_t>(),
        tile_offsets.data_ptr<int32_t>(),
        cblock_slot.data_ptr<int32_t>(),
        compact_base_row.data_ptr<int32_t>(),
        total_staged_cblocks,
        max_compact_blocks);

    if (max_cblocks_per_req > 0 && num_reqs > 0) {
        const dim3 bt_grid((max_cblocks_per_req + 255) / 256, num_reqs);
        qsa_build_compact_bt_kernel<<<bt_grid, 256, 0, stream>>>(
            plan_bt.data_ptr<int32_t>(),
            cblock_used.data_ptr<uint8_t>(),
            cblock_slot.data_ptr<int32_t>(),
            compact_bt.data_ptr<int32_t>(),
            (int)plan_bt.stride(0),
            max_pages,
            (int)orig_block_size,
            max_cblocks_per_req,
            total_staged_cblocks);
    }

    const bool has_res = (resident_cache.numel() > 0 && plan_gpu_row_ids.numel() > 0);
    const uint8_t* res_ptr = has_res ? reinterpret_cast<const uint8_t*>(resident_cache.data_ptr()) : nullptr;
    const int32_t* gpu_rows_ptr = has_res ? plan_gpu_row_ids.data_ptr<int32_t>() : nullptr;
    const int64_t stride_res_block = has_res ? (resident_cache.stride(0) * resident_cache.element_size()) : 0;
    const int64_t stride_res_token = has_res ? (resident_cache.stride(1) * resident_cache.element_size()) : 0;
    const int res_num_blocks = has_res ? (int)resident_cache.size(0) : 0;
    const int res_block_size = has_res ? (int)resident_cache.size(1) : 1;

    const int64_t stride_host_block = host_rows.stride(0) * host_rows.element_size();
    const int64_t stride_host_token = host_rows.stride(1) * host_rows.element_size();
    const int host_num_blocks = (int)host_rows.size(0);
    const int host_block_size = (int)host_rows.size(1);

    const int gather_blocks = (max_compact_blocks + 1) / 2;
    qsa_gather_compact_kv_512b_kernel<<<gather_blocks, 256, 0, stream>>>(
        res_ptr,
        reinterpret_cast<const uint8_t*>(host_rows.data_ptr()),
        plan_row_ids.data_ptr<int32_t>(),
        gpu_rows_ptr,
        compact_base_row.data_ptr<int32_t>(),
        d_num_compact.data_ptr<int32_t>(),
        reinterpret_cast<uint8_t*>(staged_compact.data_ptr()),
        stride_res_block,
        stride_res_token,
        res_num_blocks,
        res_block_size,
        stride_host_block,
        stride_host_token,
        host_num_blocks,
        host_block_size,
        total_staged_rows,
        max_compact_blocks);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("qsa_gather_compressed_keys", &qsa_gather_compressed_keys);
    m.def("qsa_relu_sum4_mask", &qsa_relu_sum4_mask);
    m.def("qsa_prefill_union4_fp8", &qsa_prefill_union4_fp8);
    m.def("qsa_decode_splitk_fp8", &qsa_decode_splitk_fp8);
    m.def("qsa_mark_selected_staged_rows", &qsa_mark_selected_staged_rows);
    m.def("qsa_compact_stage_hisparse", &qsa_compact_stage_hisparse);
}
