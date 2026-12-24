// SPDX-License-Identifier: Apache-2.0
// Pure C-ABI SM75 AOT FlashAttention Dispatch covering all 4 production modes:
//   0. SM75_ATTN_CAUSAL_PAGED     (Qwen3.8 Full Attn D=256, GQA, FP16 & FP8 LUT)
//   1. SM75_ATTN_SWA_PAGED        (Sliding Window Attention, window_left > 0)
//   2. SM75_ATTN_BIDIR_VARLEN_VIT (ViT unpadded non-causal varlen, D=72 & D=128)
//   3. SM75_ATTN_DFLASH2_BLOCK    (DFlash2/DSpark draft block attn, D=128, GQA)
//
// Zero PyTorch / Python headers. Zero dynamic cudaMalloc.
// Guaranteed LOCAL == 0 B and STACK == 0 B across all instantiations:
//   - Compile-time unrolled register arrays q_reg[ELEMS] / o_reg[ELEMS] only.
//   - Tile scores and KV staging live strictly in __shared__ memory (<= 22 KiB).

#include "sm75_aot.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <cmath>
#include <stddef.h>
#include <stdint.h>

namespace {

constexpr int kWarpSize = 32;
constexpr int kNumWarps = 4;
constexpr int kBlockThreads = kWarpSize * kNumWarps; // 128
constexpr int kBlockN = 32;
constexpr float kLog2E = 1.44269504088896340736f;
constexpr float kLn2 = 0.69314718055994530942f;

template <int HEAD_DIM>
struct HeadDimTraits {
    static constexpr int kElemsPerLane = (HEAD_DIM + kWarpSize - 1) / kWarpSize;
    // Padded row stride (in halfs) aligned to 16 B while avoiding 32-bank conflicts.
    static constexpr int kStride =
        (HEAD_DIM == 64)  ? 72  :
        (HEAD_DIM == 72)  ? 80  :
        (HEAD_DIM == 128) ? 136 :
        (HEAD_DIM == 256) ? 264 : (((HEAD_DIM + 15) & ~7));
};

__device__ __forceinline__ float warp_reduce_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return v;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

// Exact OCP FP8 E4M3fn -> FP16 bit conversion used when kv_lut == nullptr.
__device__ __forceinline__ __half e4m3fn_to_half(uint32_t u) {
    const uint32_t sign = (u >> 7) & 1u;
    const uint32_t exp = (u >> 3) & 0xFu;
    const uint32_t mant = u & 7u;
    uint32_t h_bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            h_bits = sign << 15;
        } else {
            const uint32_t lz = static_cast<uint32_t>(31 - __clz(static_cast<int>(mant)));
            const uint32_t fp16_exp = 6u + lz;
            const uint32_t fp16_mant = ((mant << (3u - lz)) & 7u) << 7;
            h_bits = (sign << 15) | (fp16_exp << 10) | fp16_mant;
        }
    } else if (exp == 15u && mant == 7u) {
        h_bits = (sign << 15) | 0x7E00u;
    } else {
        const uint32_t fp16_exp = exp + 8u;
        const uint32_t fp16_mant = mant << 7;
        h_bits = (sign << 15) | (fp16_exp << 10) | fp16_mant;
    }
    return __ushort_as_half(static_cast<unsigned short>(h_bits));
}

__device__ __forceinline__ int find_sequence(
    const int32_t* __restrict__ cu_seqlens, int token_idx, int batch_size) {
    int left = 0;
    int right = batch_size;
    while (left < right) {
        const int mid = (left + right) >> 1;
        if (cu_seqlens[mid] <= token_idx) {
            left = mid + 1;
        } else {
            right = mid;
        }
    }
    const int idx = left - 1;
    return idx < 0 ? 0 : (idx >= batch_size ? batch_size - 1 : idx);
}

struct SeqKvMeta {
    int seq_id;
    int kv_seq_start;
    int kv_min;
    int kv_max_excl;
};

__device__ __forceinline__ SeqKvMeta compute_seq_kv_meta(
    int q_idx,
    int batch_size,
    int num_qo_tokens,
    int num_kv_tokens,
    const int32_t* __restrict__ cu_seqlens_q,
    const int32_t* __restrict__ cu_seqlens_kv,
    const int32_t* __restrict__ seq_lens_kv,
    int mode,
    int is_paged,
    int window_left) {
    int seq_id = 0;
    int q_start = 0;
    int q_len = 0;
    if (cu_seqlens_q != nullptr) {
        seq_id = find_sequence(cu_seqlens_q, q_idx, batch_size);
        q_start = cu_seqlens_q[seq_id];
        q_len = cu_seqlens_q[seq_id + 1] - q_start;
    } else {
        const int q_per_seq = num_qo_tokens / batch_size;
        seq_id = q_idx / q_per_seq;
        q_start = seq_id * q_per_seq;
        q_len = q_per_seq;
    }

    int kv_seq_start = 0;
    int seq_len_kv = 0;
    if (is_paged) {
        kv_seq_start = 0;
        seq_len_kv = seq_lens_kv[seq_id];
    } else {
        const int32_t* cu_kv = (cu_seqlens_kv != nullptr) ? cu_seqlens_kv : cu_seqlens_q;
        if (cu_kv != nullptr) {
            kv_seq_start = cu_kv[seq_id];
            seq_len_kv = cu_kv[seq_id + 1] - kv_seq_start;
        } else {
            const int kv_per_seq = num_kv_tokens / batch_size;
            kv_seq_start = seq_id * kv_per_seq;
            seq_len_kv = kv_per_seq;
        }
    }
    if (seq_len_kv < 0) {
        seq_len_kv = 0;
    }

    int kv_min = 0;
    int kv_max_excl = seq_len_kv;
    const int q_local = q_idx - q_start;

    if (mode == SM75_ATTN_CAUSAL_PAGED || mode == SM75_ATTN_SWA_PAGED) {
        const int q_pos = (seq_len_kv - q_len) + q_local;
        kv_max_excl = q_pos + 1;
        if (kv_max_excl > seq_len_kv) kv_max_excl = seq_len_kv;
        if (kv_max_excl < 0) kv_max_excl = 0;
        if (mode == SM75_ATTN_SWA_PAGED && window_left > 0) {
            kv_min = q_pos - window_left;
            if (kv_min < 0) kv_min = 0;
        }
        if (kv_min > kv_max_excl) kv_min = kv_max_excl;
    } else if (mode == SM75_ATTN_BIDIR_VARLEN_VIT) {
        kv_min = 0;
        kv_max_excl = seq_len_kv;
    } else {
        // SM75_ATTN_DFLASH2_BLOCK: block-causal over [context | draft_block].
        kv_min = 0;
        if (window_left > 0 && q_len > window_left) {
            const int blk_end = ((q_local / window_left) + 1) * window_left;
            const int ctx_len = (seq_len_kv > q_len) ? (seq_len_kv - q_len) : 0;
            kv_max_excl = ctx_len + blk_end;
            if (kv_max_excl > seq_len_kv) kv_max_excl = seq_len_kv;
        } else {
            kv_max_excl = seq_len_kv;
        }
    }

    return SeqKvMeta{seq_id, kv_seq_start, kv_min, kv_max_excl};
}

template <int KV_FORMAT>
__device__ __forceinline__ void init_lut_smem(
    __half* lut_smem, const __half* __restrict__ kv_lut, int tid) {
    if constexpr (KV_FORMAT == 1) {
        if (kv_lut != nullptr) {
#pragma unroll
            for (int i = tid; i < 256; i += kBlockThreads) {
                lut_smem[i] = kv_lut[i];
            }
        } else {
#pragma unroll
            for (int i = tid; i < 256; i += kBlockThreads) {
                lut_smem[i] = e4m3fn_to_half(static_cast<uint32_t>(i));
            }
        }
    }
}

template <int HEAD_DIM>
__device__ __forceinline__ void resolve_kv_tile_bases(
    int64_t* s_kv_row_base,
    int tid,
    int kv_base,
    int tile_len,
    int seq_id,
    int kv_seq_start,
    int kv_head,
    int num_kv_heads,
    int is_paged,
    int page_size,
    int max_blocks_per_seq,
    const int32_t* __restrict__ block_table) {
    if (tid < kBlockN) {
        int64_t row_base = -1;
        if (tid < tile_len) {
            const int kv_pos = kv_base + tid;
            if (is_paged) {
                const int logical_block = kv_pos / page_size;
                const int page_offset = kv_pos - logical_block * page_size;
                if (logical_block < max_blocks_per_seq) {
                    const int phys_block = block_table[
                        static_cast<int64_t>(seq_id) * max_blocks_per_seq + logical_block];
                    if (phys_block >= 0) {
                        row_base =
                            ((static_cast<int64_t>(phys_block) * page_size + page_offset) *
                                 num_kv_heads +
                             kv_head) *
                            HEAD_DIM;
                    }
                }
            } else {
                row_base =
                    (static_cast<int64_t>(kv_seq_start + kv_pos) * num_kv_heads + kv_head) *
                    HEAD_DIM;
            }
        }
        s_kv_row_base[tid] = row_base;
    }
}

// Cooperatively load a BLOCK_N=32 tile of K or V into KV_smem[32][kStride].
// Strictly aligned vector loads with zero thread-local arrays -> LOCAL == 0 B.
template <int HEAD_DIM, int STRIDE, int KV_FORMAT>
__device__ __forceinline__ void load_kv_tile(
    const void* __restrict__ src_ptr,
    const __half* lut_smem,
    const int64_t* s_kv_row_base,
    __half (*kv_smem)[STRIDE],
    int tid) {
    constexpr int kElemsPerThread = HEAD_DIM / 4; // 16, 18, 32, 64
    const int n = tid >> 2;                       // 0..31
    const int lane_in_row = tid & 3;              // 0..3
    const int d0 = lane_in_row * kElemsPerThread;
    const int64_t row_base = s_kv_row_base[n];
    __half* dst = &kv_smem[n][d0];

    if (row_base >= 0) {
        if constexpr (KV_FORMAT == 0) {
            const __half* src = static_cast<const __half*>(src_ptr) + row_base + d0;
            if constexpr (HEAD_DIM % 32 == 0) {
                constexpr int kVec4 = kElemsPerThread / 8;
#pragma unroll
                for (int i = 0; i < kVec4; ++i) {
                    *reinterpret_cast<uint4*>(dst + i * 8) =
                        *reinterpret_cast<const uint4*>(src + i * 8);
                }
            } else {
                // HEAD_DIM == 72: 18 halfs/thread = 9 x 4-byte aligned half2 loads.
                constexpr int kVec2 = kElemsPerThread / 2;
#pragma unroll
                for (int i = 0; i < kVec2; ++i) {
                    *reinterpret_cast<uint32_t*>(dst + i * 2) =
                        *reinterpret_cast<const uint32_t*>(src + i * 2);
                }
            }
        } else {
            const uint8_t* src = static_cast<const uint8_t*>(src_ptr) + row_base + d0;
            half2* dst_h2 = reinterpret_cast<half2*>(dst);
            if constexpr (HEAD_DIM % 16 == 0) {
                constexpr int kWords = kElemsPerThread / 4;
#pragma unroll
                for (int i = 0; i < kWords; ++i) {
                    const uint32_t w = *reinterpret_cast<const uint32_t*>(src + i * 4);
                    dst_h2[i * 2 + 0] = __halves2half2(
                        lut_smem[(w >> 0) & 0xFFu], lut_smem[(w >> 8) & 0xFFu]);
                    dst_h2[i * 2 + 1] = __halves2half2(
                        lut_smem[(w >> 16) & 0xFFu], lut_smem[(w >> 24) & 0xFFu]);
                }
            } else {
                // HEAD_DIM == 72: 18 bytes/thread = 9 x 2-byte aligned uint16 loads.
                constexpr int kPairs = kElemsPerThread / 2;
#pragma unroll
                for (int i = 0; i < kPairs; ++i) {
                    const uint32_t w =
                        static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(src + i * 2));
                    dst_h2[i] = __halves2half2(
                        lut_smem[w & 0xFFu], lut_smem[(w >> 8) & 0xFFu]);
                }
            }
        }
    } else {
        if constexpr (HEAD_DIM % 32 == 0) {
            constexpr int kVec4 = kElemsPerThread / 8;
            const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
            for (int i = 0; i < kVec4; ++i) {
                *reinterpret_cast<uint4*>(dst + i * 8) = zero4;
            }
        } else {
            constexpr int kVec2 = kElemsPerThread / 2;
#pragma unroll
            for (int i = 0; i < kVec2; ++i) {
                *reinterpret_cast<uint32_t*>(dst + i * 2) = 0u;
            }
        }
    }
}

// =========================================================================
// Kernel 1: GQA 4-Heads-Per-Block FlashAttention (group_size > 1)
// Grid = (num_qo_tokens, num_kv_heads, ceil(group_size / 4)), Block = 128.
// All 4 warps share SMEM-staged K/V tiles -> 4x KV bandwidth reuse on SM75.
// =========================================================================
template <int HEAD_DIM, int KV_FORMAT>
__global__ void __launch_bounds__(kBlockThreads, 2)
flash_attn_gqa4_sm75_kernel(
    const __half* __restrict__ q,
    const void* __restrict__ k,
    const void* __restrict__ v,
    const int32_t* __restrict__ cu_seqlens_q,
    const int32_t* __restrict__ cu_seqlens_kv,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ seq_lens_kv,
    const __half* __restrict__ kv_lut,
    __half* __restrict__ output,
    float* __restrict__ lse,
    int batch_size,
    int num_qo_tokens,
    int num_kv_tokens,
    int num_qo_heads,
    int num_kv_heads,
    int group_size,
    int page_size,
    int max_blocks_per_seq,
    int window_left,
    int mode,
    int is_paged,
    float softmax_scale) {
    constexpr int kElems = HeadDimTraits<HEAD_DIM>::kElemsPerLane;
    constexpr int kStride = HeadDimTraits<HEAD_DIM>::kStride;

    __shared__ __align__(16) uint16_t s_kv_raw[kBlockN * kStride];
    __shared__ __align__(16) float s_scores[kNumWarps][kBlockN];
    __shared__ __align__(16) int64_t s_kv_row_base[kBlockN];
    __shared__ __align__(16) __half s_lut[KV_FORMAT != 0 ? 256 : 1];
    __shared__ int s_meta[4]; // seq_id, kv_seq_start, kv_min, kv_max_excl

    __half (*kv_smem)[kStride] = reinterpret_cast<__half (*)[kStride]>(s_kv_raw);

    const int q_idx = static_cast<int>(blockIdx.x);
    const int kv_head = static_cast<int>(blockIdx.y);
    const int sub_g = static_cast<int>(blockIdx.z);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (tid == 0) {
        const SeqKvMeta meta = compute_seq_kv_meta(
            q_idx, batch_size, num_qo_tokens, num_kv_tokens,
            cu_seqlens_q, cu_seqlens_kv, seq_lens_kv,
            mode, is_paged, window_left);
        s_meta[0] = meta.seq_id;
        s_meta[1] = meta.kv_seq_start;
        s_meta[2] = meta.kv_min;
        s_meta[3] = meta.kv_max_excl;
    }
    init_lut_smem<KV_FORMAT>(s_lut, kv_lut, tid);
    __syncthreads();

    const int seq_id = s_meta[0];
    const int kv_seq_start = s_meta[1];
    const int kv_min = s_meta[2];
    const int kv_max_excl = s_meta[3];

    const int g_idx = sub_g * kNumWarps + warp;
    const bool head_active = (g_idx < group_size);
    const int qo_head = kv_head * group_size + g_idx;

    float q_reg[kElems];
    float o_reg[kElems];
#pragma unroll
    for (int e = 0; e < kElems; ++e) {
        q_reg[e] = 0.0f;
        o_reg[e] = 0.0f;
    }

    if (head_active) {
        const __half* q_ptr =
            q + (static_cast<int64_t>(q_idx) * num_qo_heads + qo_head) * HEAD_DIM;
#pragma unroll
        for (int e = 0; e < kElems; ++e) {
            const int d = e * kWarpSize + lane;
            if constexpr (HEAD_DIM % kWarpSize == 0) {
                q_reg[e] = __half2float(q_ptr[d]);
            } else if (d < HEAD_DIM) {
                q_reg[e] = __half2float(q_ptr[d]);
            }
        }
    }

    const float score_scale = softmax_scale * kLog2E;
    float m_val = -CUDART_INF_F;
    float l_val = 0.0f;

    for (int kv_base = kv_min; kv_base < kv_max_excl; kv_base += kBlockN) {
        const int tile_len = min(kBlockN, kv_max_excl - kv_base);
        resolve_kv_tile_bases<HEAD_DIM>(
            s_kv_row_base, tid, kv_base, tile_len, seq_id, kv_seq_start,
            kv_head, num_kv_heads, is_paged, page_size, max_blocks_per_seq, block_table);
        __syncthreads();

        // Stage K tile into SMEM.
        load_kv_tile<HEAD_DIM, kStride, KV_FORMAT>(k, s_lut, s_kv_row_base, kv_smem, tid);
        __syncthreads();

        if (head_active) {
            for (int j = 0; j < tile_len; ++j) {
                float dot = -CUDART_INF_F;
                if (s_kv_row_base[j] >= 0) {
                    dot = 0.0f;
#pragma unroll
                    for (int e = 0; e < kElems; ++e) {
                        const int d = e * kWarpSize + lane;
                        if constexpr (HEAD_DIM % kWarpSize == 0) {
                            dot = fmaf(q_reg[e], __half2float(kv_smem[j][d]), dot);
                        } else if (d < HEAD_DIM) {
                            dot = fmaf(q_reg[e], __half2float(kv_smem[j][d]), dot);
                        }
                    }
                    dot = warp_reduce_sum(dot) * score_scale;
                }
                if (lane == 0) {
                    s_scores[warp][j] = dot;
                }
            }
            __syncwarp();

            const bool key_valid = (lane < tile_len) && (s_kv_row_base[lane] >= 0);
            const float s_val = key_valid ? s_scores[warp][lane] : -CUDART_INF_F;
            const float tile_max = warp_reduce_max(s_val);
            const float new_max = fmaxf(m_val, tile_max);
            const float alpha = (m_val > -CUDART_INF_F && new_max > -CUDART_INF_F)
                                    ? exp2f(m_val - new_max)
                                    : 0.0f;
            const float p_val = (key_valid && new_max > -CUDART_INF_F)
                                    ? exp2f(s_val - new_max)
                                    : 0.0f;
            const float tile_sum = warp_reduce_sum(p_val);
            l_val = l_val * alpha + tile_sum;
            m_val = new_max;
            s_scores[warp][lane] = p_val;
#pragma unroll
            for (int e = 0; e < kElems; ++e) {
                o_reg[e] *= alpha;
            }
            __syncwarp();
        }
        __syncthreads();

        // Stage V tile into the same SMEM buffer.
        load_kv_tile<HEAD_DIM, kStride, KV_FORMAT>(v, s_lut, s_kv_row_base, kv_smem, tid);
        __syncthreads();

        if (head_active) {
            for (int j = 0; j < tile_len; ++j) {
                const float p = s_scores[warp][j];
                if (p != 0.0f) {
#pragma unroll
                    for (int e = 0; e < kElems; ++e) {
                        const int d = e * kWarpSize + lane;
                        if constexpr (HEAD_DIM % kWarpSize == 0) {
                            o_reg[e] = fmaf(p, __half2float(kv_smem[j][d]), o_reg[e]);
                        } else if (d < HEAD_DIM) {
                            o_reg[e] = fmaf(p, __half2float(kv_smem[j][d]), o_reg[e]);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    if (head_active) {
        const float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
        __half* out_ptr =
            output + (static_cast<int64_t>(q_idx) * num_qo_heads + qo_head) * HEAD_DIM;
#pragma unroll
        for (int e = 0; e < kElems; ++e) {
            const int d = e * kWarpSize + lane;
            if constexpr (HEAD_DIM % kWarpSize == 0) {
                out_ptr[d] = __float2half(o_reg[e] * inv_l);
            } else if (d < HEAD_DIM) {
                out_ptr[d] = __float2half(o_reg[e] * inv_l);
            }
        }
        if (lse != nullptr && lane == 0) {
            lse[static_cast<int64_t>(q_idx) * num_qo_heads + qo_head] =
                (l_val > 0.0f) ? ((m_val + log2f(l_val)) * kLn2) : -CUDART_INF_F;
        }
    }
}

// =========================================================================
// Kernel 2: MHA 4-Warp Cooperative Split-KV FlashAttention (group_size == 1)
// Grid = (num_qo_tokens, num_qo_heads, 1), Block = 128 (4 warps).
// Ideal for ViT bidirectional varlen attention (D=72, D=128) & MHA layers:
// all 4 warps cooperate on K/V loads and each warp processes 8 of 32 keys per
// tile, merging online softmax accumulators in SMEM at the end.
// =========================================================================
template <int HEAD_DIM, int KV_FORMAT>
__global__ void __launch_bounds__(kBlockThreads, 2)
flash_attn_mha_splitkv4_sm75_kernel(
    const __half* __restrict__ q,
    const void* __restrict__ k,
    const void* __restrict__ v,
    const int32_t* __restrict__ cu_seqlens_q,
    const int32_t* __restrict__ cu_seqlens_kv,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ seq_lens_kv,
    const __half* __restrict__ kv_lut,
    __half* __restrict__ output,
    float* __restrict__ lse,
    int batch_size,
    int num_qo_tokens,
    int num_kv_tokens,
    int num_qo_heads,
    int num_kv_heads,
    int page_size,
    int max_blocks_per_seq,
    int window_left,
    int mode,
    int is_paged,
    float softmax_scale) {
    constexpr int kElems = HeadDimTraits<HEAD_DIM>::kElemsPerLane;
    constexpr int kStride = HeadDimTraits<HEAD_DIM>::kStride;
    constexpr int kKeysPerWarp = kBlockN / kNumWarps; // 8

    // Reused at epilogue as float merge_o[4][kStride] (16*kStride B <= 64*kStride B).
    __shared__ __align__(16) uint16_t s_kv_raw[kBlockN * kStride];
    __shared__ __align__(16) float s_scores[kNumWarps][kKeysPerWarp];
    __shared__ __align__(16) int64_t s_kv_row_base[kBlockN];
    __shared__ __align__(16) __half s_lut[KV_FORMAT != 0 ? 256 : 1];
    __shared__ float s_warp_m[kNumWarps];
    __shared__ float s_warp_l[kNumWarps];
    __shared__ int s_meta[4];

    __half (*kv_smem)[kStride] = reinterpret_cast<__half (*)[kStride]>(s_kv_raw);
    float (*merge_o)[kStride] = reinterpret_cast<float (*)[kStride]>(s_kv_raw);

    const int q_idx = static_cast<int>(blockIdx.x);
    const int head = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (tid == 0) {
        const SeqKvMeta meta = compute_seq_kv_meta(
            q_idx, batch_size, num_qo_tokens, num_kv_tokens,
            cu_seqlens_q, cu_seqlens_kv, seq_lens_kv,
            mode, is_paged, window_left);
        s_meta[0] = meta.seq_id;
        s_meta[1] = meta.kv_seq_start;
        s_meta[2] = meta.kv_min;
        s_meta[3] = meta.kv_max_excl;
    }
    init_lut_smem<KV_FORMAT>(s_lut, kv_lut, tid);
    __syncthreads();

    const int seq_id = s_meta[0];
    const int kv_seq_start = s_meta[1];
    const int kv_min = s_meta[2];
    const int kv_max_excl = s_meta[3];

    const __half* q_ptr =
        q + (static_cast<int64_t>(q_idx) * num_qo_heads + head) * HEAD_DIM;

    float q_reg[kElems];
    float o_reg[kElems];
#pragma unroll
    for (int e = 0; e < kElems; ++e) {
        const int d = e * kWarpSize + lane;
        if constexpr (HEAD_DIM % kWarpSize == 0) {
            q_reg[e] = __half2float(q_ptr[d]);
        } else {
            q_reg[e] = (d < HEAD_DIM) ? __half2float(q_ptr[d]) : 0.0f;
        }
        o_reg[e] = 0.0f;
    }

    const float score_scale = softmax_scale * kLog2E;
    float m_val = -CUDART_INF_F;
    float l_val = 0.0f;

    for (int kv_base = kv_min; kv_base < kv_max_excl; kv_base += kBlockN) {
        const int tile_len = min(kBlockN, kv_max_excl - kv_base);
        resolve_kv_tile_bases<HEAD_DIM>(
            s_kv_row_base, tid, kv_base, tile_len, seq_id, kv_seq_start,
            head, num_kv_heads, is_paged, page_size, max_blocks_per_seq, block_table);
        __syncthreads();

        load_kv_tile<HEAD_DIM, kStride, KV_FORMAT>(k, s_lut, s_kv_row_base, kv_smem, tid);
        __syncthreads();

        // Each warp computes its 8 keys j = warp * 8 + slot.
#pragma unroll
        for (int slot = 0; slot < kKeysPerWarp; ++slot) {
            const int j = warp * kKeysPerWarp + slot;
            float dot = -CUDART_INF_F;
            if (j < tile_len && s_kv_row_base[j] >= 0) {
                dot = 0.0f;
#pragma unroll
                for (int e = 0; e < kElems; ++e) {
                    const int d = e * kWarpSize + lane;
                    if constexpr (HEAD_DIM % kWarpSize == 0) {
                        dot = fmaf(q_reg[e], __half2float(kv_smem[j][d]), dot);
                    } else if (d < HEAD_DIM) {
                        dot = fmaf(q_reg[e], __half2float(kv_smem[j][d]), dot);
                    }
                }
                dot = warp_reduce_sum(dot) * score_scale;
            }
            if (lane == 0) {
                s_scores[warp][slot] = dot;
            }
        }
        __syncwarp();

        const int my_j = warp * kKeysPerWarp + lane;
        const bool key_valid =
            (lane < kKeysPerWarp) && (my_j < tile_len) && (s_kv_row_base[my_j] >= 0);
        const float s_val = key_valid ? s_scores[warp][lane] : -CUDART_INF_F;
        const float tile_max = warp_reduce_max(s_val);
        const float new_max = fmaxf(m_val, tile_max);
        const float alpha = (m_val > -CUDART_INF_F && new_max > -CUDART_INF_F)
                                ? exp2f(m_val - new_max)
                                : 0.0f;
        const float p_val = (key_valid && new_max > -CUDART_INF_F)
                                ? exp2f(s_val - new_max)
                                : 0.0f;
        const float tile_sum = warp_reduce_sum(p_val);
        l_val = l_val * alpha + tile_sum;
        m_val = new_max;
        if (lane < kKeysPerWarp) {
            s_scores[warp][lane] = p_val;
        }
#pragma unroll
        for (int e = 0; e < kElems; ++e) {
            o_reg[e] *= alpha;
        }
        __syncthreads();

        load_kv_tile<HEAD_DIM, kStride, KV_FORMAT>(v, s_lut, s_kv_row_base, kv_smem, tid);
        __syncthreads();

#pragma unroll
        for (int slot = 0; slot < kKeysPerWarp; ++slot) {
            const int j = warp * kKeysPerWarp + slot;
            const float p = s_scores[warp][slot];
            if (j < tile_len && p != 0.0f) {
#pragma unroll
                for (int e = 0; e < kElems; ++e) {
                    const int d = e * kWarpSize + lane;
                    if constexpr (HEAD_DIM % kWarpSize == 0) {
                        o_reg[e] = fmaf(p, __half2float(kv_smem[j][d]), o_reg[e]);
                    } else if (d < HEAD_DIM) {
                        o_reg[e] = fmaf(p, __half2float(kv_smem[j][d]), o_reg[e]);
                    }
                }
            }
        }
        __syncthreads();
    }

    // Merge the 4 warps' unnormalized online-softmax accumulators in SMEM.
    if (lane == 0) {
        s_warp_m[warp] = m_val;
        s_warp_l[warp] = l_val;
    }
#pragma unroll
    for (int e = 0; e < kElems; ++e) {
        const int d = e * kWarpSize + lane;
        if constexpr (HEAD_DIM % kWarpSize == 0) {
            merge_o[warp][d] = o_reg[e];
        } else if (d < HEAD_DIM) {
            merge_o[warp][d] = o_reg[e];
        }
    }
    __syncthreads();

    if (warp == 0) {
        const float g_max = fmaxf(
            fmaxf(s_warp_m[0], s_warp_m[1]),
            fmaxf(s_warp_m[2], s_warp_m[3]));
        const bool has_any = (g_max > -CUDART_INF_F);
        const float w0 = (has_any && s_warp_l[0] > 0.0f) ? exp2f(s_warp_m[0] - g_max) : 0.0f;
        const float w1 = (has_any && s_warp_l[1] > 0.0f) ? exp2f(s_warp_m[1] - g_max) : 0.0f;
        const float w2 = (has_any && s_warp_l[2] > 0.0f) ? exp2f(s_warp_m[2] - g_max) : 0.0f;
        const float w3 = (has_any && s_warp_l[3] > 0.0f) ? exp2f(s_warp_m[3] - g_max) : 0.0f;
        const float g_sum =
            w0 * s_warp_l[0] + w1 * s_warp_l[1] + w2 * s_warp_l[2] + w3 * s_warp_l[3];
        const float inv_sum = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;

        __half* out_ptr =
            output + (static_cast<int64_t>(q_idx) * num_qo_heads + head) * HEAD_DIM;
#pragma unroll
        for (int e = 0; e < kElems; ++e) {
            const int d = e * kWarpSize + lane;
            if constexpr (HEAD_DIM % kWarpSize == 0) {
                const float acc = w0 * merge_o[0][d] + w1 * merge_o[1][d] +
                                  w2 * merge_o[2][d] + w3 * merge_o[3][d];
                out_ptr[d] = __float2half(acc * inv_sum);
            } else if (d < HEAD_DIM) {
                const float acc = w0 * merge_o[0][d] + w1 * merge_o[1][d] +
                                  w2 * merge_o[2][d] + w3 * merge_o[3][d];
                out_ptr[d] = __float2half(acc * inv_sum);
            }
        }
        if (lse != nullptr && lane == 0) {
            lse[static_cast<int64_t>(q_idx) * num_qo_heads + head] =
                (g_sum > 0.0f) ? ((g_max + log2f(g_sum)) * kLn2) : -CUDART_INF_F;
        }
    }
}

template <int HEAD_DIM, int KV_FORMAT>
Sm75Status launch_flash_attn_typed(
    const Sm75FlashAttnArgs* args,
    int is_paged,
    float scale,
    cudaStream_t cu_stream) {
    const int group_size = args->num_qo_heads / args->num_kv_heads;
    if (group_size == 1) {
        const dim3 grid(
            static_cast<unsigned int>(args->num_qo_tokens),
            static_cast<unsigned int>(args->num_qo_heads),
            1u);
        flash_attn_mha_splitkv4_sm75_kernel<HEAD_DIM, KV_FORMAT>
            <<<grid, kBlockThreads, 0, cu_stream>>>(
                static_cast<const __half*>(args->q),
                args->k,
                args->v,
                args->cu_seqlens_q,
                args->cu_seqlens_kv,
                args->block_table,
                args->seq_lens_kv,
                static_cast<const __half*>(args->kv_lut),
                static_cast<__half*>(args->output),
                args->lse,
                args->batch_size,
                args->num_qo_tokens,
                args->num_kv_tokens,
                args->num_qo_heads,
                args->num_kv_heads,
                args->page_size,
                args->max_blocks_per_seq,
                args->window_left,
                args->mode,
                is_paged,
                scale);
    } else {
        const int g_blocks = (group_size + kNumWarps - 1) / kNumWarps;
        const dim3 grid(
            static_cast<unsigned int>(args->num_qo_tokens),
            static_cast<unsigned int>(args->num_kv_heads),
            static_cast<unsigned int>(g_blocks));
        flash_attn_gqa4_sm75_kernel<HEAD_DIM, KV_FORMAT>
            <<<grid, kBlockThreads, 0, cu_stream>>>(
                static_cast<const __half*>(args->q),
                args->k,
                args->v,
                args->cu_seqlens_q,
                args->cu_seqlens_kv,
                args->block_table,
                args->seq_lens_kv,
                static_cast<const __half*>(args->kv_lut),
                static_cast<__half*>(args->output),
                args->lse,
                args->batch_size,
                args->num_qo_tokens,
                args->num_kv_tokens,
                args->num_qo_heads,
                args->num_kv_heads,
                group_size,
                args->page_size,
                args->max_blocks_per_seq,
                args->window_left,
                args->mode,
                is_paged,
                scale);
    }
    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}

template <int HEAD_DIM>
Sm75Status dispatch_kv_format(
    const Sm75FlashAttnArgs* args,
    int is_paged,
    float scale,
    cudaStream_t cu_stream) {
    if (args->kv_dtype == SM75_QSA_KV_FP16) {
        return launch_flash_attn_typed<HEAD_DIM, 0>(args, is_paged, scale, cu_stream);
    }
    return launch_flash_attn_typed<HEAD_DIM, 1>(args, is_paged, scale, cu_stream);
}

} // namespace

// W2-N1: Forward declaration of SM75 Tensor-Core FA2 D=256 Paged Prefill (defined in fa2_d256_sm75.cu).
// Callers needing fused FP32 sigmoid output gate or FP32/log2-LSE DCP output (e.g., W3-N2 Qwen3.8
// is_gated_q == true layers) should invoke sm75_fa2_d256_paged_prefill_fp16 directly.
extern "C" Sm75Status sm75_fa2_d256_paged_prefill_fp16(
    const void*    q,
    const void*    k_cache,
    const void*    v_cache,
    const int32_t* cu_seqlens_q,
    const int32_t* block_table,
    const int32_t* seq_lens_kv,
    const void*    kv_lut,
    const void*    gate_opt,
    void*          output,
    float*         lse_opt,
    void*          workspace,
    size_t         workspace_bytes,
    int32_t        batch_size,
    int32_t        num_qo_tokens,
    int32_t        num_qo_heads,
    int32_t        num_kv_heads,
    int32_t        page_size,
    int32_t        max_blocks_per_seq,
    int32_t        window_left,
    int32_t        kv_dtype,
    int32_t        causal,
    int32_t        lse_is_base_e,
    int32_t        output_is_fp32,
    float          softmax_scale,
    float          output_scale,
    Sm75Stream     stream);

extern "C" Sm75Status sm75_flash_attn_forward(
    const Sm75FlashAttnArgs* args, Sm75Stream stream) {
    if (args == nullptr) {
        return SM75_ERR_INVALID_ARG;
    }
    if (args->mode < SM75_ATTN_CAUSAL_PAGED || args->mode > SM75_ATTN_DFLASH2_BLOCK) {
        return SM75_ERR_INVALID_ARG;
    }
    if (args->kv_dtype != SM75_QSA_KV_FP16 && args->kv_dtype != SM75_QSA_KV_FP8) {
        return SM75_ERR_UNSUPPORTED;
    }
    if (args->batch_size < 0 || args->num_qo_tokens < 0 || args->num_kv_tokens < 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (args->num_qo_heads <= 0 || args->num_kv_heads <= 0 ||
        (args->num_qo_heads % args->num_kv_heads) != 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (args->head_dim != 64 && args->head_dim != 72 &&
        args->head_dim != 128 && args->head_dim != 256) {
        return SM75_ERR_UNSUPPORTED;
    }
    if (std::isnan(args->softmax_scale) || args->softmax_scale < 0.0f) {
        return SM75_ERR_INVALID_ARG;
    }
    if (args->batch_size == 0 || args->num_qo_tokens == 0) {
        return SM75_OK;
    }
    if (args->q == nullptr || args->k == nullptr || args->v == nullptr ||
        args->output == nullptr) {
        return SM75_ERR_INVALID_ARG;
    }
    if (args->cu_seqlens_q == nullptr && (args->num_qo_tokens % args->batch_size) != 0) {
        return SM75_ERR_INVALID_ARG;
    }

    int is_paged = 0;
    if (args->mode == SM75_ATTN_CAUSAL_PAGED || args->mode == SM75_ATTN_SWA_PAGED) {
        is_paged = 1;
    } else if (args->mode == SM75_ATTN_BIDIR_VARLEN_VIT) {
        is_paged = 0;
    } else {
        // SM75_ATTN_DFLASH2_BLOCK supports both paged and ragged varlen KV storage.
        is_paged = (args->block_table != nullptr) ? 1 : 0;
    }

    if (is_paged) {
        if (args->block_table == nullptr || args->seq_lens_kv == nullptr ||
            args->page_size <= 0 || args->max_blocks_per_seq <= 0) {
            return SM75_ERR_INVALID_ARG;
        }
    } else {
        if (args->cu_seqlens_kv == nullptr && args->cu_seqlens_q == nullptr &&
            (args->num_kv_tokens % args->batch_size) != 0) {
            return SM75_ERR_INVALID_ARG;
        }
    }

    const float scale = (args->softmax_scale > 0.0f)
                            ? args->softmax_scale
                            : (1.0f / std::sqrt(static_cast<float>(args->head_dim)));
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);

    switch (args->head_dim) {
        case 64:
            return dispatch_kv_format<64>(args, is_paged, scale, cu_stream);
        case 72:
            return dispatch_kv_format<72>(args, is_paged, scale, cu_stream);
        case 128:
            return dispatch_kv_format<128>(args, is_paged, scale, cu_stream);
        case 256:
            // W2-N1: Forward D=256 paged causal/SWA prefill to SM75 m16n8k8 FA2 kernel (32x KV reuse).
            if (is_paged &&
                (args->mode == SM75_ATTN_CAUSAL_PAGED || args->mode == SM75_ATTN_SWA_PAGED) &&
                static_cast<int64_t>(args->num_qo_tokens) >=
                    static_cast<int64_t>(args->batch_size) * 8) {
                const int32_t swa_win =
                    (args->mode == SM75_ATTN_SWA_PAGED) ? args->window_left : 0;
                const Sm75Status fa2_st = sm75_fa2_d256_paged_prefill_fp16(
                    args->q,
                    args->k,
                    args->v,
                    args->cu_seqlens_q,
                    args->block_table,
                    args->seq_lens_kv,
                    args->kv_lut,
                    nullptr,
                    args->output,
                    args->lse,
                    args->workspace,
                    args->workspace_bytes,
                    args->batch_size,
                    args->num_qo_tokens,
                    args->num_qo_heads,
                    args->num_kv_heads,
                    args->page_size,
                    args->max_blocks_per_seq,
                    swa_win,
                    args->kv_dtype,
                    1,
                    1,
                    0,
                    scale,
                    1.0f,
                    stream);
                if (fa2_st != SM75_ERR_UNSUPPORTED) {
                    return fa2_st;
                }
            }
            return dispatch_kv_format<256>(args, is_paged, scale, cu_stream);
        default:
            return SM75_ERR_UNSUPPORTED;
    }
}
