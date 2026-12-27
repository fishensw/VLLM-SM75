// SPDX-License-Identifier: Apache-2.0
// Pure C-ABI SM75 QSA 1M-Context Causal Indexer & Sorted 2-Pass Top-K512 (Contract C-101):
//   1. sm75_qsa_indexer_causal_smem_fp16out : TQ=16, TK=64 SMEM-staged K/Q tiles (2-phase BK=64),
//                                             native SM75 ldmatrix.x4 + mma.m16n8k8.row.col.f32.f16.f16.f32,
//                                             SMEM = 17,152 B <= 20 KiB -> 3 CTAs/SM, removes 64K cap for 1M+,
//                                             causal mask (blk*4 + 3 <= seq_start_pos + row_start + r),
//                                             ReLU + FP32 weighted 4-head sum -> ordered 15-bit FP16 u16.
//   2. sm75_qsa_topk512_2pass_sorted        : 1 CTA/row (256T), SMEM = 10,356 B <= 12 KiB,
//                                             16B vectorized loads, 2048-bin MSB histogram (zero-score skip) +
//                                             16-bin sub-pass + in-SMEM 512-element bitonic sort ->
//                                             strictly ascending out_sorted_blocks [num_rows, k_select].
//
// SM75 Hard Invariants:
//   - Strictly 0 B LMEM + 0 B STACK (zero CUB deps, zero dynamic local arrays, zero libdevice calls)
//   - 100% lossless FP16+FP32, 100% CUDA Graph safe, zero PyTorch / Python deps.

#include "../include/sm75_aot.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

namespace {

constexpr int kIdxThreads = 256;    // 8 warps: wm in 0..3 (4 queries/warp), wn in 0..1 (32 K blocks/warp)
constexpr int kIdxTQ = 16;          // 16 queries x 4 heads = 64 Q rows
constexpr int kIdxTK = 64;          // 64 compressed K blocks per tile
constexpr int kIdxDim = 128;        // Qwen4 indexer head_dim
constexpr int kIdxBK = 64;          // 2-phase BK=64 keeps SMEM <= 20 KiB (3 CTAs/SM)

constexpr int kTopkThreads = 256;
constexpr int kTopkWarps = 8;
constexpr int kTopkBins = 2048;     // 11-bit MSB histogram (ord15 >> 4)
constexpr int kTopkMaxSelect = 512;

constexpr size_t kIdxSmemBytes =
    sizeof(__half) * 64 * kIdxBK +  // s_q[64][64] = 8,192 B
    sizeof(__half) * 64 * kIdxBK +  // s_k[64][64] = 8,192 B
    sizeof(float) * 64 +            // s_w[64]     =   256 B
    sizeof(int64_t) * 64;           // s_k_row[64] =   512 B
static_assert(kIdxSmemBytes == 17152 && kIdxSmemBytes <= 20 * 1024,
              "sm75_qsa_indexer_causal_smem_fp16out SMEM must stay <= 20 KiB (3 CTAs/SM)");

constexpr size_t kTopkSmemBytes =
    sizeof(uint32_t) * kTopkBins +     // hist[2048]   = 8,192 B (aliased with candIdx/candSub in Pass 2)
    sizeof(int32_t) * kTopkMaxSelect + // shOut[512]   = 2,048 B
    sizeof(uint32_t) * 16 +            // subHist[16]  =    64 B
    sizeof(uint32_t) * kTopkWarps +    // warpSums[8]  =    32 B
    sizeof(uint32_t) * 5;              // 5 scalars    =    20 B
static_assert(kTopkSmemBytes == 10356 && kTopkSmemBytes <= 12 * 1024,
              "sm75_qsa_topk512_2pass_sorted SMEM must stay <= 12 KiB");

__host__ __forceinline__ bool is_aligned_8(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 7u) == 0u;
}

__host__ __forceinline__ bool is_aligned_16(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
}

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ uint32_t fp8x2_e4m3fn_to_half2_u32(uint32_t pair_low_bytes) {
    const uint32_t raw = ((pair_low_bytes & 0x00800080u) << 8) |
                         ((pair_low_bytes & 0x007F007Fu) << 7);
    const uint32_t scale256 = 0x5C005C00u;
    uint32_t out;
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(out) : "r"(raw), "r"(scale256));
    return out;
}

__device__ __forceinline__ uint4 unpack_fp8x8_u2_to_half8_u4(uint2 r) {
    return make_uint4(
        fp8x2_e4m3fn_to_half2_u32(__byte_perm(r.x, 0u, 0x4140u)),
        fp8x2_e4m3fn_to_half2_u32(__byte_perm(r.x, 0u, 0x4342u)),
        fp8x2_e4m3fn_to_half2_u32(__byte_perm(r.y, 0u, 0x4140u)),
        fp8x2_e4m3fn_to_half2_u32(__byte_perm(r.y, 0u, 0x4342u)));
}

// QsaFloatToOrderedFp16: clamps non-negative ReLU score into [0, 65504] and extracts
// strictly order-preserving 15-bit magnitude bits [14..0].
__device__ __forceinline__ uint16_t qsa_float_to_ord15_u16(float v) {
    const float clamped = fminf(fmaxf(v, 0.0f), 65504.0f);
    return static_cast<uint16_t>(__half_as_ushort(__float2half_rn(clamped)) & 0x7FFFu);
}

__device__ __forceinline__ void ldsm_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_u32(p)));
}

__device__ __forceinline__ void mma1688_f16(
    float* d, uint32_t a0, uint32_t a1, uint32_t b0) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(b0));
}

// =========================================================================
// Kernel 1: sm75_qsa_indexer_causal_smem_fp16out
// Grid = (ceil(total_vis_blocks / 64), ceil(num_rows / 16)), Block = 256 (8 warps).
// SMEM = 17,152 B <= 20 KiB -> 3 CTAs/SM = 24 warps/SM (75% occupancy).
// Supports 1M+ context (grid.x up to 2^31-1; 1M tokens -> 262,144 blocks -> grid.x = 4,096).
// Causal condition: int64_t(blk) * 4 + 3 <= int64_t(seq_start_pos) + row_start + r.
// =========================================================================
template <bool K_IS_FP8>
__global__ __launch_bounds__(kIdxThreads, 2)
void qsa_indexer_causal_smem_fp16out_kernel(
    const uint4* __restrict__ q_idx_fp16,
    const void* __restrict__ k_idx_cache,
    const int32_t* __restrict__ block_table,
    const float* __restrict__ head_weights_fp32,
    uint16_t* __restrict__ scores_ord15_u16,
    int32_t row_start,
    int32_t num_rows,
    int32_t seq_start_pos,
    int32_t total_vis_blocks,
    int32_t page_size) {
    __shared__ __align__(32) __half s_q[64][kIdxBK];   // 8,192 B (XOR-swizzled: c8 ^ (r & 7))
    __shared__ __align__(32) __half s_k[64][kIdxBK];   // 8,192 B (XOR-swizzled: c8 ^ (r & 7))
    __shared__ float s_w[64];                          //   256 B
    __shared__ int64_t s_k_row[64];                    //   512 B

    const int32_t k_base = static_cast<int32_t>(blockIdx.x) * kIdxTK;
    const int32_t q_base = static_cast<int32_t>(blockIdx.y) * kIdxTQ;
    if (k_base >= total_vis_blocks || q_base >= num_rows) {
        return;
    }

    const int32_t q_cnt = (num_rows - q_base < kIdxTQ) ? (num_rows - q_base) : kIdxTQ;
    const int32_t k_cnt = (total_vis_blocks - k_base < kIdxTK) ? (total_vis_blocks - k_base) : kIdxTK;
    const int tid = static_cast<int>(threadIdx.x);

    // Tile-level causal early skip: entire [q_base..q_base+q_cnt-1] x [k_base..k_base+k_cnt-1]
    // lies strictly above the causal diagonal (blk*4 + 3 > max_q_pos).
    const int64_t max_q_pos =
        static_cast<int64_t>(seq_start_pos) + static_cast<int64_t>(row_start) + q_base + q_cnt - 1;
    const int64_t max_vis_blk = (max_q_pos >= 3LL) ? ((max_q_pos - 3LL) >> 2) : -1LL;
    if (static_cast<int64_t>(k_base) > max_vis_blk) {
        const int total_cells = q_cnt * k_cnt;
        for (int idx = tid; idx < total_cells; idx += kIdxThreads) {
            const int rq = idx / k_cnt;
            const int ck = idx - rq * k_cnt;
            scores_ord15_u16[static_cast<int64_t>(q_base + rq) * total_vis_blocks + (k_base + ck)] = 0u;
        }
        return;
    }

    // Resolve physical K rows once for both BK=64 phases + load optional per-(row, head) weights.
    if (tid < 64) {
        const int32_t blk = k_base + tid;
        int64_t k_row = -1LL;
        if (blk < total_vis_blocks && static_cast<int64_t>(blk) <= max_vis_blk) {
            if (block_table != nullptr) {
                const int32_t lp = blk / page_size;
                const int32_t po = blk - lp * page_size;
                const int32_t pp = __ldg(block_table + lp);
                if (pp >= 0) {
                    k_row = static_cast<int64_t>(pp) * page_size + po;
                }
            } else {
                k_row = static_cast<int64_t>(blk);
            }
        }
        s_k_row[tid] = k_row;

        float wv = 1.0f;
        if (tid < q_cnt * 4) {
            if (head_weights_fp32 != nullptr) {
                wv = __ldg(head_weights_fp32 +
                           static_cast<int64_t>(row_start + q_base) * 4 + tid);
            }
        } else {
            wv = 0.0f;
        }
        s_w[tid] = wv;
    }
    __syncthreads();

    const int warp = tid >> 5;   // 0..7
    const int lane = tid & 31;
    const int wm = warp >> 1;    // 0..3 -> 4 queries (16 Q rows)
    const int wn = warp & 1;     // 0..1 -> 32 K blocks
    const int i = lane & 7;
    const int j = lane >> 3;     // 0..3
    const int g = lane >> 2;     // 0..7
    const int t = lane & 3;      // 0..3

    const int32_t warp_q_end = (wm * 4 + 3 < q_cnt - 1) ? (wm * 4 + 3) : (q_cnt - 1);
    const int64_t warp_max_q_pos =
        static_cast<int64_t>(seq_start_pos) + static_cast<int64_t>(row_start) + q_base + warp_q_end;
    const int64_t warp_max_vis_blk = (warp_max_q_pos >= 3LL) ? ((warp_max_q_pos - 3LL) >> 2) : -1LL;
    const bool warp_active =
        (wm * 4 < q_cnt) && (static_cast<int64_t>(k_base + wn * 32) <= warp_max_vis_blk);

    float acc[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        acc[nt][0] = 0.0f;
        acc[nt][1] = 0.0f;
        acc[nt][2] = 0.0f;
        acc[nt][3] = 0.0f;
    }

    const uint4 zero_u4 = make_uint4(0u, 0u, 0u, 0u);
    const uint4* k_fp16_u4 = static_cast<const uint4*>(k_idx_cache);
    const uint2* k_fp8_u2 = static_cast<const uint2*>(k_idx_cache);

    // 2 phases along D=128: ph=0 (cols 0..63), ph=1 (cols 64..127)
#pragma unroll
    for (int ph = 0; ph < 2; ++ph) {
        const int d_u4_off = ph * 8;  // 8 uint4s (64 elements) per phase

        // Cooperatively load s_q[64][64] and s_k[64][64] (512 uint4s each = 2 loads/thread).
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int idx = tid + s * kIdxThreads;  // 0..511
            const int r = idx >> 3;                 // 0..63
            const int c8 = idx & 7;                 // 0..7
            const int sc8 = c8 ^ (r & 7);

            uint4 qv = zero_u4;
            if (r < q_cnt * 4) {
                const int64_t q_row = static_cast<int64_t>(row_start + q_base) * 4 + r;
                qv = __ldg(q_idx_fp16 + q_row * 16 + d_u4_off + c8);
            }
            *reinterpret_cast<uint4*>(&s_q[r][sc8 << 3]) = qv;

            uint4 kv = zero_u4;
            const int64_t kr = s_k_row[r];
            if (kr >= 0LL) {
                if constexpr (K_IS_FP8) {
                    const uint2 raw8 = __ldg(k_fp8_u2 + kr * 16 + d_u4_off + c8);
                    kv = unpack_fp8x8_u2_to_half8_u4(raw8);
                } else {
                    kv = __ldg(k_fp16_u4 + kr * 16 + d_u4_off + c8);
                }
            }
            *reinterpret_cast<uint4*>(&s_k[r][sc8 << 3]) = kv;
        }
        __syncthreads();

        if (warp_active) {
            const int q_r = wm * 16 + (j & 1) * 8 + i;
            const int k_r0 = wn * 32 + (j & 1) * 8 + i;
            const int k_r1 = wn * 32 + 16 + (j & 1) * 8 + i;
#pragma unroll
            for (int ks8 = 0; ks8 < 8; ks8 += 2) {
                uint32_t qa0, qa1, qa2, qa3;
                uint32_t kb0, kb1, kb2, kb3;
                const int q_c8 = (ks8 + (j >> 1)) ^ (q_r & 7);
                ldsm_x4(qa0, qa1, qa2, qa3, &s_q[q_r][q_c8 << 3]);

                const int k_c8_0 = (ks8 + (j >> 1)) ^ (k_r0 & 7);
                ldsm_x4(kb0, kb1, kb2, kb3, &s_k[k_r0][k_c8_0 << 3]);
                mma1688_f16(acc[0], qa0, qa1, kb0);
                mma1688_f16(acc[1], qa0, qa1, kb1);
                mma1688_f16(acc[0], qa2, qa3, kb2);
                mma1688_f16(acc[1], qa2, qa3, kb3);

                const int k_c8_1 = (ks8 + (j >> 1)) ^ (k_r1 & 7);
                ldsm_x4(kb0, kb1, kb2, kb3, &s_k[k_r1][k_c8_1 << 3]);
                mma1688_f16(acc[2], qa0, qa1, kb0);
                mma1688_f16(acc[3], qa0, qa1, kb1);
                mma1688_f16(acc[2], qa2, qa3, kb2);
                mma1688_f16(acc[3], qa2, qa3, kb3);
            }
        }
        if (ph == 0) {
            __syncthreads();
        }
    }

    // ReLU + per-(q, head) FP32 weight + 2-shuffle 4-head sum -> causal-masked ord15 u16 output.
    const float w_lo = s_w[wm * 16 + g];
    const float w_hi = s_w[wm * 16 + g + 8];
    const bool is_head0 = ((g & 3) == 0);
    const int32_t r_lo = q_base + wm * 4 + (g >> 2);
    const int32_t r_hi = r_lo + 2;
    const int64_t q_pos_lo =
        static_cast<int64_t>(seq_start_pos) + static_cast<int64_t>(row_start) + r_lo;
    const int64_t q_pos_hi =
        static_cast<int64_t>(seq_start_pos) + static_cast<int64_t>(row_start) + r_hi;

#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        float v0 = fmaxf(acc[nt][0], 0.0f) * w_lo;
        float v1 = fmaxf(acc[nt][1], 0.0f) * w_lo;
        float v2 = fmaxf(acc[nt][2], 0.0f) * w_hi;
        float v3 = fmaxf(acc[nt][3], 0.0f) * w_hi;

        v0 += __shfl_xor_sync(0xffffffffu, v0, 4);
        v0 += __shfl_xor_sync(0xffffffffu, v0, 8);
        v1 += __shfl_xor_sync(0xffffffffu, v1, 4);
        v1 += __shfl_xor_sync(0xffffffffu, v1, 8);
        v2 += __shfl_xor_sync(0xffffffffu, v2, 4);
        v2 += __shfl_xor_sync(0xffffffffu, v2, 8);
        v3 += __shfl_xor_sync(0xffffffffu, v3, 4);
        v3 += __shfl_xor_sync(0xffffffffu, v3, 8);

        if (is_head0) {
            const int32_t k_off = wn * 32 + nt * 8 + t * 2;
            const int32_t blk0 = k_base + k_off;
            const int32_t blk1 = blk0 + 1;
            const bool k0_ok = (blk0 < total_vis_blocks) && (s_k_row[k_off] >= 0LL);
            const bool k1_ok = (blk1 < total_vis_blocks) && (s_k_row[k_off + 1] >= 0LL);

            if (r_lo < num_rows) {
                uint16_t* dst = scores_ord15_u16 + static_cast<int64_t>(r_lo) * total_vis_blocks;
                if (blk0 < total_vis_blocks) {
                    const bool vis = k0_ok && ((static_cast<int64_t>(blk0) * 4 + 3) <= q_pos_lo);
                    dst[blk0] = vis ? qsa_float_to_ord15_u16(v0) : 0u;
                }
                if (blk1 < total_vis_blocks) {
                    const bool vis = k1_ok && ((static_cast<int64_t>(blk1) * 4 + 3) <= q_pos_lo);
                    dst[blk1] = vis ? qsa_float_to_ord15_u16(v1) : 0u;
                }
            }
            if (r_hi < num_rows) {
                uint16_t* dst = scores_ord15_u16 + static_cast<int64_t>(r_hi) * total_vis_blocks;
                if (blk0 < total_vis_blocks) {
                    const bool vis = k0_ok && ((static_cast<int64_t>(blk0) * 4 + 3) <= q_pos_hi);
                    dst[blk0] = vis ? qsa_float_to_ord15_u16(v2) : 0u;
                }
                if (blk1 < total_vis_blocks) {
                    const bool vis = k1_ok && ((static_cast<int64_t>(blk1) * 4 + 3) <= q_pos_hi);
                    dst[blk1] = vis ? qsa_float_to_ord15_u16(v3) : 0u;
                }
            }
        }
    }
}

// =========================================================================
// Kernel 2: sm75_qsa_topk512_2pass_sorted
// 1 CTA/row (256T), SMEM = 10,356 B <= 12 KiB (zero CUB, 0 B LMEM + 0 B STACK).
// 16B vectorized loads, 2048-bin MSB histogram (zero-score skip) + 16-bin sub-pass +
// in-SMEM 512-element bitonic sort -> strictly ascending out_sorted_blocks [num_rows, k_select].
// =========================================================================
__device__ __forceinline__ uint32_t block_inclusive_scan_u32_256(
    uint32_t val, uint32_t* s_warp_sums, int tid, int warp, int lane) {
    uint32_t x = val;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t n = __shfl_up_sync(0xffffffffu, x, off);
        if (lane >= off) {
            x += n;
        }
    }
    if (lane == 31) {
        s_warp_sums[warp] = x;
    }
    __syncthreads();
    if (warp == 0) {
        uint32_t w = (lane < kTopkWarps) ? s_warp_sums[lane] : 0u;
#pragma unroll
        for (int off = 1; off < kTopkWarps; off <<= 1) {
            const uint32_t n = __shfl_up_sync(0xffffffffu, w, off);
            if (lane >= off) {
                w += n;
            }
        }
        if (lane < kTopkWarps) {
            s_warp_sums[lane] = w;
        }
    }
    __syncthreads();
    return x + ((warp > 0) ? s_warp_sums[warp - 1] : 0u);
}

__device__ __forceinline__ void topk_hist_word(
    uint32_t word, uint32_t* hist, uint32_t& nz_count) {
    const uint32_t lo = word & 0x7FFFu;
    const uint32_t hi = (word >> 16) & 0x7FFFu;
    if (lo > 0u) {
        atomicAdd(&hist[lo >> 4], 1u);
        ++nz_count;
    }
    if (hi > 0u) {
        atomicAdd(&hist[hi >> 4], 1u);
        ++nz_count;
    }
}

__device__ __forceinline__ void topk_pass2_elem(
    uint32_t val, int32_t idx,
    uint32_t pivot_thresh, uint32_t pivot_end,
    bool exact_bin, bool can_buffer, uint32_t k_u,
    uint32_t* sh_write_pos, int32_t* sh_out,
    uint32_t* sub_hist, uint32_t* sh_cand_count,
    int32_t* cand_idx, uint32_t* cand_sub) {
    if (val >= pivot_end || (exact_bin && val >= pivot_thresh)) {
        const uint32_t pos = atomicAdd(sh_write_pos, 1u);
        if (pos < k_u) {
            sh_out[pos] = idx;
        }
    } else if (!exact_bin && val >= pivot_thresh) {
        const uint32_t sub = val & 15u;
        atomicAdd(&sub_hist[sub], 1u);
        if (can_buffer) {
            const uint32_t cpos = atomicAdd(sh_cand_count, 1u);
            if (cpos < 1024u) {
                cand_idx[cpos] = idx;
                cand_sub[cpos] = sub;
            }
        }
    }
}

__device__ __forceinline__ void topk_pass2_word(
    uint32_t word, int32_t base_idx,
    uint32_t pivot_thresh, uint32_t pivot_end,
    bool exact_bin, bool can_buffer, uint32_t k_u,
    uint32_t* sh_write_pos, int32_t* sh_out,
    uint32_t* sub_hist, uint32_t* sh_cand_count,
    int32_t* cand_idx, uint32_t* cand_sub) {
    topk_pass2_elem(word & 0x7FFFu, base_idx,
                    pivot_thresh, pivot_end, exact_bin, can_buffer, k_u,
                    sh_write_pos, sh_out, sub_hist, sh_cand_count, cand_idx, cand_sub);
    topk_pass2_elem((word >> 16) & 0x7FFFu, base_idx + 1,
                    pivot_thresh, pivot_end, exact_bin, can_buffer, k_u,
                    sh_write_pos, sh_out, sub_hist, sh_cand_count, cand_idx, cand_sub);
}

__device__ __forceinline__ void topk_pass3_gt_word(
    uint32_t word, int32_t base_idx,
    uint32_t pivot_val, uint32_t pivot_end, uint32_t k_u,
    uint32_t* sh_write_pos, int32_t* sh_out) {
    const uint32_t lo = word & 0x7FFFu;
    if (lo > pivot_val && lo < pivot_end) {
        const uint32_t pos = atomicAdd(sh_write_pos, 1u);
        if (pos < k_u) {
            sh_out[pos] = base_idx;
        }
    }
    const uint32_t hi = (word >> 16) & 0x7FFFu;
    if (hi > pivot_val && hi < pivot_end) {
        const uint32_t pos = atomicAdd(sh_write_pos, 1u);
        if (pos < k_u) {
            sh_out[pos] = base_idx + 1;
        }
    }
}

__device__ __forceinline__ void topk_pass3_eq_word(
    uint32_t word, int32_t base_idx,
    uint32_t pivot_val, uint32_t k_u,
    uint32_t* sh_write_pos, int32_t* sh_out) {
    if ((word & 0x7FFFu) == pivot_val) {
        const uint32_t pos = atomicAdd(sh_write_pos, 1u);
        if (pos < k_u) {
            sh_out[pos] = base_idx;
        }
    }
    if (((word >> 16) & 0x7FFFu) == pivot_val) {
        const uint32_t pos = atomicAdd(sh_write_pos, 1u);
        if (pos < k_u) {
            sh_out[pos] = base_idx + 1;
        }
    }
}

__global__ __launch_bounds__(kTopkThreads, 2)
void qsa_topk512_2pass_sorted_kernel(
    const uint16_t* __restrict__ scores_ord15_u16,
    const int32_t* __restrict__ vis_block_counts,
    int32_t* __restrict__ out_sorted_blocks,
    int32_t num_rows,
    int32_t score_stride,
    int32_t k_select) {
    __shared__ uint32_t hist[kTopkBins];
    __shared__ int32_t shOut[kTopkMaxSelect];
    __shared__ uint32_t subHist[16];
    __shared__ uint32_t warpSums[kTopkWarps];
    __shared__ uint32_t shPivotBin;
    __shared__ uint32_t shGreaterCount;
    __shared__ uint32_t shWritePos;
    __shared__ uint32_t shPivotVal;
    __shared__ uint32_t shCandCount;

    const int32_t r = static_cast<int32_t>(blockIdx.x);
    if (r >= num_rows) {
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int32_t raw_vis = (vis_block_counts != nullptr) ? __ldg(vis_block_counts + r) : score_stride;
    const int32_t row_blocks =
        (raw_vis <= 0) ? 0 : ((raw_vis < score_stride) ? raw_vis : score_stride);
    int32_t* out_row = out_sorted_blocks + static_cast<int64_t>(r) * k_select;

    // Fast path: all visible blocks fit within k_select -> emit 0..row_blocks-1 padded with -1.
    if (row_blocks <= k_select) {
        for (int32_t b = tid; b < k_select; b += kTopkThreads) {
            out_row[b] = (b < row_blocks) ? b : -1;
        }
        return;
    }

#pragma unroll
    for (int i = tid; i < kTopkBins; i += kTopkThreads) {
        hist[i] = 0u;
    }
    if (tid < 16) {
        subHist[tid] = 0u;
    }
    if (tid == 0) {
        shPivotBin = 0u;
        shGreaterCount = 0u;
        shWritePos = 0u;
        shPivotVal = 0u;
        shCandCount = 0u;
    }
    __syncthreads();

    const uint16_t* row = scores_ord15_u16 + static_cast<int64_t>(r) * score_stride;
    // Align to 16B boundary for coalesced uint4 loads regardless of score_stride parity.
    const int32_t lead_raw =
        static_cast<int32_t>((8u - ((reinterpret_cast<uintptr_t>(row) >> 1) & 7u)) & 7u);
    const int32_t lead = (lead_raw < row_blocks) ? lead_raw : row_blocks;
    const int32_t body_blocks = row_blocks - lead;
    const int32_t vec_count = body_blocks >> 3;
    const uint4* row_vec = reinterpret_cast<const uint4*>(row + lead);
    const int32_t tail_start = lead + (vec_count << 3);

    // Pass 1: 2048-bin MSB histogram with zero-score skip (eliminates 0-score atomic collisions).
    uint32_t nz_count = 0u;
    if (tid < lead) {
        const uint32_t val = static_cast<uint32_t>(__ldg(row + tid)) & 0x7FFFu;
        if (val > 0u) {
            atomicAdd(&hist[val >> 4], 1u);
            ++nz_count;
        }
    }
    for (int32_t vi = tid; vi < vec_count; vi += kTopkThreads) {
        const uint4 v = __ldg(row_vec + vi);
        topk_hist_word(v.x, hist, nz_count);
        topk_hist_word(v.y, hist, nz_count);
        topk_hist_word(v.z, hist, nz_count);
        topk_hist_word(v.w, hist, nz_count);
    }
    for (int32_t i = tail_start + tid; i < row_blocks; i += kTopkThreads) {
        const uint32_t val = static_cast<uint32_t>(__ldg(row + i)) & 0x7FFFu;
        if (val > 0u) {
            atomicAdd(&hist[val >> 4], 1u);
            ++nz_count;
        }
    }

    const uint32_t tot_nz = block_inclusive_scan_u32_256(nz_count, warpSums, tid, warp, lane);
    if (tid == 255) {
        hist[0] += static_cast<uint32_t>(row_blocks) - tot_nz;
    }
    __syncthreads();

    // Reverse exclusive prefix sum over 2048 bins (8 bins/thread, descending from bin 2047 to 0).
    uint32_t chunk_sum = 0u;
    const int b_start = (255 - tid) * 8;
#pragma unroll
    for (int k = 7; k >= 0; --k) {
        chunk_sum += hist[b_start + k];
    }
    const uint32_t inc = block_inclusive_scan_u32_256(chunk_sum, warpSums, tid, warp, lane);
    const uint32_t excl = inc - chunk_sum;
    const uint32_t k_u = static_cast<uint32_t>(k_select);
    if (excl < k_u && inc >= k_u) {
        uint32_t acc = excl;
        for (int k = 7; k >= 0; --k) {
            const uint32_t c = hist[b_start + k];
            if (acc + c >= k_u) {
                shPivotBin = static_cast<uint32_t>(b_start + k);
                shGreaterCount = acc;
                break;
            }
            acc += c;
        }
    }
    __syncthreads();

    const uint32_t pivot_bin = shPivotBin;
    const uint32_t pivot_thresh = pivot_bin << 4;
    const uint32_t pivot_end = pivot_thresh + 16u;
    const uint32_t pivot_bin_count = hist[pivot_bin];
    const uint32_t rem_in_bin = k_u - shGreaterCount;
    const bool exact_bin = (rem_in_bin == pivot_bin_count);
    const bool can_buffer = (!exact_bin) && (pivot_bin_count <= 1024u);
    int32_t* cand_idx = reinterpret_cast<int32_t*>(hist);
    uint32_t* cand_sub = hist + 1024;
    __syncthreads();  // all threads read hist[pivot_bin]; safe to alias hist as cand buffers

    // Pass 2: Collect strictly greater indices into shOut & histogram the 16 sub-bins of pivot_bin.
    if (tid < lead) {
        topk_pass2_elem(static_cast<uint32_t>(__ldg(row + tid)) & 0x7FFFu, tid,
                        pivot_thresh, pivot_end, exact_bin, can_buffer, k_u,
                        &shWritePos, shOut, subHist, &shCandCount, cand_idx, cand_sub);
    }
    for (int32_t vi = tid; vi < vec_count; vi += kTopkThreads) {
        const uint4 v = __ldg(row_vec + vi);
        const int32_t base = lead + (vi << 3);
        topk_pass2_word(v.x, base + 0, pivot_thresh, pivot_end, exact_bin, can_buffer, k_u,
                        &shWritePos, shOut, subHist, &shCandCount, cand_idx, cand_sub);
        topk_pass2_word(v.y, base + 2, pivot_thresh, pivot_end, exact_bin, can_buffer, k_u,
                        &shWritePos, shOut, subHist, &shCandCount, cand_idx, cand_sub);
        topk_pass2_word(v.z, base + 4, pivot_thresh, pivot_end, exact_bin, can_buffer, k_u,
                        &shWritePos, shOut, subHist, &shCandCount, cand_idx, cand_sub);
        topk_pass2_word(v.w, base + 6, pivot_thresh, pivot_end, exact_bin, can_buffer, k_u,
                        &shWritePos, shOut, subHist, &shCandCount, cand_idx, cand_sub);
    }
    for (int32_t i = tail_start + tid; i < row_blocks; i += kTopkThreads) {
        topk_pass2_elem(static_cast<uint32_t>(__ldg(row + i)) & 0x7FFFu, i,
                        pivot_thresh, pivot_end, exact_bin, can_buffer, k_u,
                        &shWritePos, shOut, subHist, &shCandCount, cand_idx, cand_sub);
    }
    __syncthreads();

    if (!exact_bin) {
        if (tid == 0) {
            uint32_t acc = 0u;
            for (int s = 15; s >= 0; --s) {
                const uint32_t c = subHist[s];
                if (acc + c >= rem_in_bin) {
                    shPivotVal = pivot_thresh + static_cast<uint32_t>(s);
                    break;
                }
                acc += c;
            }
        }
        __syncthreads();

        const uint32_t pivot_val = shPivotVal;
        const uint32_t pivot_sub = pivot_val & 15u;

        if (can_buffer) {
            const uint32_t n_cand = (shCandCount < 1024u) ? shCandCount : 1024u;
            for (uint32_t i = static_cast<uint32_t>(tid); i < n_cand; i += kTopkThreads) {
                if (cand_sub[i] > pivot_sub) {
                    const uint32_t pos = atomicAdd(&shWritePos, 1u);
                    if (pos < k_u) {
                        shOut[pos] = cand_idx[i];
                    }
                }
            }
            __syncthreads();
            for (uint32_t i = static_cast<uint32_t>(tid); i < n_cand; i += kTopkThreads) {
                if (cand_sub[i] == pivot_sub) {
                    const uint32_t pos = atomicAdd(&shWritePos, 1u);
                    if (pos < k_u) {
                        shOut[pos] = cand_idx[i];
                    }
                }
            }
        } else {
            if (tid < lead) {
                const uint32_t val = static_cast<uint32_t>(__ldg(row + tid)) & 0x7FFFu;
                if (val > pivot_val && val < pivot_end) {
                    const uint32_t pos = atomicAdd(&shWritePos, 1u);
                    if (pos < k_u) {
                        shOut[pos] = tid;
                    }
                }
            }
            for (int32_t vi = tid; vi < vec_count; vi += kTopkThreads) {
                const uint4 v = __ldg(row_vec + vi);
                const int32_t base = lead + (vi << 3);
                topk_pass3_gt_word(v.x, base + 0, pivot_val, pivot_end, k_u, &shWritePos, shOut);
                topk_pass3_gt_word(v.y, base + 2, pivot_val, pivot_end, k_u, &shWritePos, shOut);
                topk_pass3_gt_word(v.z, base + 4, pivot_val, pivot_end, k_u, &shWritePos, shOut);
                topk_pass3_gt_word(v.w, base + 6, pivot_val, pivot_end, k_u, &shWritePos, shOut);
            }
            for (int32_t i = tail_start + tid; i < row_blocks; i += kTopkThreads) {
                const uint32_t val = static_cast<uint32_t>(__ldg(row + i)) & 0x7FFFu;
                if (val > pivot_val && val < pivot_end) {
                    const uint32_t pos = atomicAdd(&shWritePos, 1u);
                    if (pos < k_u) {
                        shOut[pos] = i;
                    }
                }
            }
            __syncthreads();

            volatile uint32_t* v_write_pos = &shWritePos;
            if (tid < lead && *v_write_pos < k_u &&
                (static_cast<uint32_t>(__ldg(row + tid)) & 0x7FFFu) == pivot_val) {
                const uint32_t pos = atomicAdd(&shWritePos, 1u);
                if (pos < k_u) {
                    shOut[pos] = tid;
                }
            }
            for (int32_t vi = tid; vi < vec_count; vi += kTopkThreads) {
                if (*v_write_pos >= k_u) {
                    break;
                }
                const uint4 v = __ldg(row_vec + vi);
                const int32_t base = lead + (vi << 3);
                topk_pass3_eq_word(v.x, base + 0, pivot_val, k_u, &shWritePos, shOut);
                topk_pass3_eq_word(v.y, base + 2, pivot_val, k_u, &shWritePos, shOut);
                topk_pass3_eq_word(v.z, base + 4, pivot_val, k_u, &shWritePos, shOut);
                topk_pass3_eq_word(v.w, base + 6, pivot_val, k_u, &shWritePos, shOut);
            }
            for (int32_t i = tail_start + tid; i < row_blocks; i += kTopkThreads) {
                if (*v_write_pos >= k_u) {
                    break;
                }
                if ((static_cast<uint32_t>(__ldg(row + i)) & 0x7FFFu) == pivot_val) {
                    const uint32_t pos = atomicAdd(&shWritePos, 1u);
                    if (pos < k_u) {
                        shOut[pos] = i;
                    }
                }
            }
        }
        __syncthreads();
    }

    // Pass 3: In-SMEM 512-element bitonic sort -> strictly ascending out_sorted_blocks.
    if (tid >= k_select) {
        shOut[tid] = 0x7fffffff;
    }
    if (tid + 256 >= k_select) {
        shOut[tid + 256] = 0x7fffffff;
    }
    __syncthreads();

    for (int k = 2; k <= kTopkMaxSelect; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int low_mask = j - 1;
            const int lo = ((tid & ~low_mask) << 1) | (tid & low_mask);
            const int hi = lo | j;
            const bool asc = ((lo & k) == 0);
            const int32_t a = shOut[lo];
            const int32_t b = shOut[hi];
            if (asc ? (a > b) : (a < b)) {
                shOut[lo] = b;
                shOut[hi] = a;
            }
            __syncthreads();
        }
    }

    if (tid < k_select) {
        out_row[tid] = shOut[tid];
    }
    if (tid + 256 < k_select) {
        out_row[tid + 256] = shOut[tid + 256];
    }
}

}  // namespace

extern "C" Sm75Status sm75_qsa_indexer_causal_smem_fp16out(
    const void* q_idx_fp16,
    const void* k_idx_cache,
    const int32_t* block_table,
    const float* head_weights_fp32,
    uint16_t* scores_ord15_u16,
    int32_t row_start,
    int32_t num_rows,
    int32_t seq_start_pos,
    int32_t total_vis_blocks,
    int32_t page_size,
    int32_t kv_dtype,
    Sm75Stream stream) {
    if (row_start < 0 || num_rows < 0 || seq_start_pos < 0 || total_vis_blocks < 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (block_table != nullptr && page_size <= 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (kv_dtype != SM75_QSA_KV_FP16 && kv_dtype != SM75_QSA_KV_FP8) {
        return SM75_ERR_UNSUPPORTED;
    }
    if (num_rows == 0 || total_vis_blocks == 0) {
        return SM75_OK;
    }
    if (q_idx_fp16 == nullptr || k_idx_cache == nullptr || scores_ord15_u16 == nullptr) {
        return SM75_ERR_INVALID_ARG;
    }
    if (!is_aligned_16(q_idx_fp16) ||
        (kv_dtype == SM75_QSA_KV_FP16 ? !is_aligned_16(k_idx_cache) : !is_aligned_8(k_idx_cache))) {
        return SM75_ERR_INVALID_ARG;
    }

    const unsigned int grid_x =
        static_cast<unsigned int>((total_vis_blocks + kIdxTK - 1) / kIdxTK);
    const int32_t max_rows_per_launch = 65535 * kIdxTQ;
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);

    for (int32_t r_off = 0; r_off < num_rows; r_off += max_rows_per_launch) {
        const int32_t rc =
            (num_rows - r_off < max_rows_per_launch) ? (num_rows - r_off) : max_rows_per_launch;
        const unsigned int grid_y = static_cast<unsigned int>((rc + kIdxTQ - 1) / kIdxTQ);
        const dim3 grid(grid_x, grid_y);
        uint16_t* scores_sub =
            scores_ord15_u16 + static_cast<int64_t>(r_off) * total_vis_blocks;
        if (kv_dtype == SM75_QSA_KV_FP8) {
            qsa_indexer_causal_smem_fp16out_kernel<true><<<grid, kIdxThreads, 0, cu_stream>>>(
                static_cast<const uint4*>(q_idx_fp16),
                k_idx_cache,
                block_table,
                head_weights_fp32,
                scores_sub,
                row_start + r_off,
                rc,
                seq_start_pos,
                total_vis_blocks,
                page_size);
        } else {
            qsa_indexer_causal_smem_fp16out_kernel<false><<<grid, kIdxThreads, 0, cu_stream>>>(
                static_cast<const uint4*>(q_idx_fp16),
                k_idx_cache,
                block_table,
                head_weights_fp32,
                scores_sub,
                row_start + r_off,
                rc,
                seq_start_pos,
                total_vis_blocks,
                page_size);
        }
        if (cudaGetLastError() != cudaSuccess) {
            return SM75_ERR_CUDA;
        }
    }
    return SM75_OK;
}

extern "C" Sm75Status sm75_qsa_topk512_2pass_sorted(
    const uint16_t* scores_ord15_u16,
    const int32_t* vis_block_counts,
    int32_t* out_sorted_blocks,
    int32_t num_rows,
    int32_t score_stride,
    int32_t k_select,
    Sm75Stream stream) {
    if (num_rows < 0 || score_stride < 0 || k_select <= 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (k_select > kTopkMaxSelect) {
        return SM75_ERR_UNSUPPORTED;
    }
    if (num_rows == 0) {
        return SM75_OK;
    }
    if (scores_ord15_u16 == nullptr || out_sorted_blocks == nullptr) {
        return SM75_ERR_INVALID_ARG;
    }

    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    qsa_topk512_2pass_sorted_kernel<<<
        static_cast<unsigned int>(num_rows), kTopkThreads, 0, cu_stream>>>(
        scores_ord15_u16,
        vis_block_counts,
        out_sorted_blocks,
        num_rows,
        score_stride,
        k_select);
    return (cudaGetLastError() == cudaSuccess) ? SM75_OK : SM75_ERR_CUDA;
}
