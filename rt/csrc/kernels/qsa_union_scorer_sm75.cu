// SPDX-License-Identifier: Apache-2.0
// Pure C-ABI SM75 (Turing / Tesla T10) QSA Union-Page Verify (M <= 8) & HMMA m16n8k8 Scorer (#2040):
//   1. sm75_qsa_union_page_verify_m2_8 : Windowed SMEM bitmap union-dedup (~145 vs 1024 pages = ~7x less KV BW)
//                                        + single-pass masked exact multi-token sparse paged attention
//                                        (FP16 / FP8 / NVFP4 144B KV, m16n8k8 + ldmatrix.x4, Split-K & DCP ready).
//                                        Static SMEM = 25,876 B (25.27 KiB <= 26 KiB -> 2 CTAs/SM on SM75!).
//   2. sm75_qsa_scorer_hmma_m16n8k8    : SM75 m16n8k8 Tensor Core QSA compressed-4 Indexer scorer
//                                        (up to 8 tokens x 4 heads/block, ReLU + optional index_weights + warp shfl).
//                                        Static SMEM = 8,896 B (8.69 KiB <= 16 KiB -> 4+ CTAs/SM on SM75!).
//
// SM75 Hard Invariants:
//   - Strictly sm_75 PTX (mma.sync.aligned.m16n8k8, ldmatrix.x4, ex2.approx.ftz.f32, lg2.approx.ftz.f32)
//   - Strictly 0 B LMEM + 0 B STACK (zero dynamically indexed local arrays, zero libdevice calls)
//   - 100% CUDA Graph capture/replay safe

#include "sm75_aot.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <stddef.h>
#include <stdint.h>

namespace {

constexpr int kQsaThreads = 128;      // 4 warps/CTA
constexpr int kQsaWarps = 4;
constexpr int kQsaHeadDim = 256;
constexpr int kQsaStride = 264;       // 256 + 8 halfs pad -> conflict-free ldmatrix.x4
constexpr int kQsaChunkSize = 16;     // 16 KV tokens per union chunk (= 1 Qwen4 page)
constexpr int kQsaBmpWords = 512;     // 16,384 chunks = 262,144 tokens per bitmap window
constexpr int kQsaWinChunks = kQsaBmpWords * 32;
constexpr int kQsaBatchChunks = 64;   // sorted unique chunks per mask/attention sub-batch
constexpr int kScorerTilePos = 32;    // 4 warps x 8 compressed K blocks per tile
constexpr float kLog2E = 1.44269504088896340736f;

__host__ __forceinline__ bool is_aligned_16(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u;
}

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ __half2 u32_to_half2(uint32_t u) {
    __half2_raw raw;
    raw.x = static_cast<unsigned short>(u & 0xffffu);
    raw.y = static_cast<unsigned short>(u >> 16);
    return __half2(raw);
}

__device__ __forceinline__ float fast_exp2f(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float fast_log2f(float x) {
    float y;
    asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float fast_sigmoid_f32(float x) {
    const float ax = fabsf(x);
    const float e = fast_exp2f(-ax * kLog2E);
    const float inv = 1.0f / (1.0f + e);
    return (x >= 0.0f) ? inv : (e * inv);
}

__device__ __forceinline__ void ldsm_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(smem_u32(p)));
}

__device__ __forceinline__ void ldsm_x4_t(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(smem_u32(p)));
}

__device__ __forceinline__ void mma_m16n8k8_f16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t b0) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(b0));
}

__device__ __forceinline__ float halfwarp_reduce_max_masked(float v, uint32_t hw_mask) {
    v = fmaxf(v, __shfl_xor_sync(hw_mask, v, 8));
    v = fmaxf(v, __shfl_xor_sync(hw_mask, v, 4));
    v = fmaxf(v, __shfl_xor_sync(hw_mask, v, 2));
    v = fmaxf(v, __shfl_xor_sync(hw_mask, v, 1));
    return v;
}

__device__ __forceinline__ float halfwarp_reduce_sum_masked(float v, uint32_t hw_mask) {
    v += __shfl_xor_sync(hw_mask, v, 8);
    v += __shfl_xor_sync(hw_mask, v, 4);
    v += __shfl_xor_sync(hw_mask, v, 2);
    v += __shfl_xor_sync(hw_mask, v, 1);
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

// Exact match with qsa_sm75_paged.cu::decode_nvfp4_word_to_dst (0 B LMEM).
__device__ __forceinline__ void decode_nvfp4_word_to_dst(
    uint32_t word, __half2 scale, __half2* dst_pairs) {
    constexpr uint32_t kFp16High03 = 0x3e3c3800u;
    constexpr uint32_t kFp16High47 = 0x46444240u;
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        const uint32_t packed = (word >> (b * 8)) & 0xffu;
        const uint32_t sel = ((packed & 7u) << 4) | ((packed & 0x70u) << 8);
        const uint32_t mag = __byte_perm(kFp16High03, kFp16High47, sel) & 0xff00ff00u;
        const uint32_t bits = mag | ((packed & 8u) << 12) | ((packed & 0x80u) << 24);
        dst_pairs[b] = __hmul2(scale, u32_to_half2(bits));
    }
}

__device__ __forceinline__ void decode_fp8_word_to_smem(
    uint32_t word, const __half* lut, __half2* dst_pairs) {
    const __half h0 = lut[(word >> 0) & 0xffu];
    const __half h1 = lut[(word >> 8) & 0xffu];
    const __half h2 = lut[(word >> 16) & 0xffu];
    const __half h3 = lut[(word >> 24) & 0xffu];
    dst_pairs[0] = __halves2half2(h0, h1);
    dst_pairs[1] = __halves2half2(h2, h3);
}

// 128-thread hierarchical inclusive prefix sum (4 warps x 32 lanes, uses s_warp_cnt[4]).
__device__ __forceinline__ uint32_t block_inclusive_scan_u32_128(
    uint32_t val, uint32_t* s_warp_cnt) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    uint32_t x = val;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t n = __shfl_up_sync(0xffffffffu, x, off);
        if (lane >= off) {
            x += n;
        }
    }
    if (lane == 31) {
        s_warp_cnt[warp] = x;
    }
    __syncthreads();
    if (warp == 0) {
        uint32_t w = (lane < kQsaWarps) ? s_warp_cnt[lane] : 0u;
        const uint32_t n1 = __shfl_up_sync(0xffffffffu, w, 1);
        if (lane >= 1) w += n1;
        const uint32_t n2 = __shfl_up_sync(0xffffffffu, w, 2);
        if (lane >= 2) w += n2;
        if (lane < kQsaWarps) {
            s_warp_cnt[lane] = w;
        }
    }
    __syncthreads();
    const uint32_t warp_off = (warp > 0) ? s_warp_cnt[warp - 1] : 0u;
    return x + warp_off;
}

// Gather 16 KV tokens of logical chunk `chunk_id` (tokens chunk_id*16 .. chunk_id*16+15) into KV_smem[16][264].
// 128 threads = 16 tokens x 8 threads/token (each thread decodes 32 dims). Zero LMEM / zero STACK.
template <int KV_FORMAT>
__device__ __forceinline__ void gather_kv_union_chunk(
    const void* __restrict__ cache,
    const __half* __restrict__ lut_smem,
    __half (*kv_smem)[kQsaStride],
    const int32_t* __restrict__ bt_row,
    int32_t chunk_id,
    uint32_t union_tok_mask,
    int32_t page_size,
    int32_t table_width,
    int32_t num_blocks,
    int64_t stride_block,
    int64_t stride_token,
    int64_t stride_head,
    int32_t kv_head,
    int tid) {
    const int n = tid >> 3;           // 0..15 token inside chunk
    const int d0 = (tid & 7) * 32;    // 0, 32, ..., 224
    const int32_t logical_tok = (chunk_id << 4) + n;
    bool valid = ((union_tok_mask >> n) & 1u) != 0u;
    int32_t logical_page = 0;
    int32_t page_off = 0;
    int32_t phys_page = -1;
    if (valid) {
        if (page_size == 16) {
            logical_page = chunk_id;
            page_off = n;
        } else {
            logical_page = logical_tok / page_size;
            page_off = logical_tok - logical_page * page_size;
        }
        if (logical_page >= 0 && logical_page < table_width) {
            phys_page = __ldg(bt_row + logical_page);
        }
        valid = (phys_page >= 0) && (phys_page < num_blocks);
    }

    __half* dst = &kv_smem[n][d0];
    if (valid) {
        const int64_t base = static_cast<int64_t>(phys_page) * stride_block +
                             static_cast<int64_t>(page_off) * stride_token +
                             static_cast<int64_t>(kv_head) * stride_head;
        if constexpr (KV_FORMAT == SM75_QSA_KV_NVFP4) {
            // NVFP4 144B layout: [128 B nibbles][16 B FP8 scales] (exact match with qsa_sm75_paged.cu).
            const uint8_t* src = reinterpret_cast<const uint8_t*>(cache) + base;
            __half2* dst_pairs = reinterpret_cast<__half2*>(dst);
            const uint4 raw = __ldg(reinterpret_cast<const uint4*>(src + (d0 >> 1)));
            const __half2 sc0 = __half2half2(lut_smem[__ldg(src + 128 + (d0 >> 4) + 0)]);
            const __half2 sc1 = __half2half2(lut_smem[__ldg(src + 128 + (d0 >> 4) + 1)]);
            decode_nvfp4_word_to_dst(raw.x, sc0, dst_pairs + 0);
            decode_nvfp4_word_to_dst(raw.y, sc0, dst_pairs + 4);
            decode_nvfp4_word_to_dst(raw.z, sc1, dst_pairs + 8);
            decode_nvfp4_word_to_dst(raw.w, sc1, dst_pairs + 12);
        } else if constexpr (KV_FORMAT == SM75_QSA_KV_FP8) {
            const uint8_t* src = reinterpret_cast<const uint8_t*>(cache) + base;
            __half2* dst_pairs = reinterpret_cast<__half2*>(dst);
            const uint4 raw0 = __ldg(reinterpret_cast<const uint4*>(src + d0 + 0));
            const uint4 raw1 = __ldg(reinterpret_cast<const uint4*>(src + d0 + 16));
            decode_fp8_word_to_smem(raw0.x, lut_smem, dst_pairs + 0);
            decode_fp8_word_to_smem(raw0.y, lut_smem, dst_pairs + 2);
            decode_fp8_word_to_smem(raw0.z, lut_smem, dst_pairs + 4);
            decode_fp8_word_to_smem(raw0.w, lut_smem, dst_pairs + 6);
            decode_fp8_word_to_smem(raw1.x, lut_smem, dst_pairs + 8);
            decode_fp8_word_to_smem(raw1.y, lut_smem, dst_pairs + 10);
            decode_fp8_word_to_smem(raw1.z, lut_smem, dst_pairs + 12);
            decode_fp8_word_to_smem(raw1.w, lut_smem, dst_pairs + 14);
        } else {
            const uint4* src_u4 = reinterpret_cast<const uint4*>(
                reinterpret_cast<const __half*>(cache) + base + d0);
            uint4* dst_u4 = reinterpret_cast<uint4*>(dst);
            dst_u4[0] = __ldg(src_u4 + 0);
            dst_u4[1] = __ldg(src_u4 + 1);
            dst_u4[2] = __ldg(src_u4 + 2);
            dst_u4[3] = __ldg(src_u4 + 3);
        }
    } else {
        const uint4 zeros = make_uint4(0u, 0u, 0u, 0u);
        uint4* dst_u4 = reinterpret_cast<uint4*>(dst);
        dst_u4[0] = zeros;
        dst_u4[1] = zeros;
        dst_u4[2] = zeros;
        dst_u4[3] = zeros;
    }
}

// =========================================================================
// 1. QSA Union-Page Verify Kernel (M = 1..8 tokens per request, D = 256)
//    Grid: (num_groups, kv_heads * ((group_size + 1) / 2), num_splits)
//    Each CTA computes 2 query heads x M <= 8 tokens = 16 Q rows simultaneously,
//    deduplicating pages in SMEM across all M tokens (~7x KV bandwidth reduction).
//
//    Exact SMEM Accounting (<= 26 KiB = 26,624 B -> 2 CTAs/SM on SM75 64 KiB):
//      Q_smem[16][264]        :  8,448 B
//      KV_smem[16][264]       :  8,448 B
//      s_page_bmp[512]        :  2,048 B
//      s_active_chunks[64]    :    256 B
//      s_chunk_mask[64][4]    :  1,024 B
//      s_lut[256]             :    512 B (2 B for FP16)
//      s_qk_red[4][16][16]    :  4,096 B
//      s_p[16][24]            :    768 B
//      scalars + control      :    276 B
//      TOTAL                  : 25,876 B (25.27 KiB <= 26 KiB!)
// =========================================================================
template <int KV_FORMAT, bool RETURN_LSE>
__global__ __launch_bounds__(kQsaThreads, 2)
void qsa_union_page_verify_m2_8_kernel(
    const __half* __restrict__ q,
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    const int32_t* __restrict__ indices,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ token_to_req,
    void* __restrict__ partial_output,
    void* __restrict__ partial_lse,
    void* __restrict__ output,
    const __half* __restrict__ output_gate,
    const __half* __restrict__ lut,
    float softmax_scale,
    float output_scale,
    int64_t stride_q_row, int64_t stride_q_head,
    int64_t stride_k_block, int64_t stride_k_page, int64_t stride_k_head,
    int64_t stride_v_block, int64_t stride_v_page, int64_t stride_v_head,
    int64_t stride_indices_row, int64_t stride_table_req,
    int64_t stride_out_row, int64_t stride_out_head,
    int64_t stride_gate_row, int64_t stride_gate_head,
    int32_t num_rows, int32_t num_blocks, int32_t num_requests,
    int32_t sel_width, int32_t page_size, int32_t table_width,
    int32_t group_size, int32_t num_heads, int32_t head_pairs_per_kv,
    int32_t group_query_len, int32_t num_splits) {
    __shared__ __align__(16) __half Q_smem[16][kQsaStride];
    __shared__ __align__(16) __half KV_smem[kQsaChunkSize][kQsaStride];
    __shared__ __align__(16) uint32_t s_page_bmp[kQsaBmpWords];
    __shared__ int32_t s_active_chunks[kQsaBatchChunks];
    __shared__ uint32_t s_chunk_mask[kQsaBatchChunks][4];
    __shared__ __align__(16) __half s_lut[KV_FORMAT != SM75_QSA_KV_FP16 ? 256 : 1];
    __shared__ __align__(16) float s_qk_red[kQsaWarps][16][16];
    __shared__ __align__(16) __half s_p[16][24];
    __shared__ float s_alpha[16];
    __shared__ float s_row_max[16];
    __shared__ float s_row_norm[16];
    __shared__ int32_t s_valid_cnt[8];
    __shared__ int32_t s_req[8];
    __shared__ uint32_t s_warp_cnt[kQsaWarps];
    __shared__ int32_t s_max_chunk_seen;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;  // 0..7
    const int t = lane & 3;   // 0..3
    const int j_ld = lane >> 3;
    const int i_ld = lane & 7;

    const int32_t grp = static_cast<int32_t>(blockIdx.x);
    const int32_t kv_h_pair = static_cast<int32_t>(blockIdx.y);
    const int32_t kv_head = kv_h_pair / head_pairs_per_kv;
    const int32_t pair_idx = kv_h_pair - kv_head * head_pairs_per_kv;
    const int32_t split_id = static_cast<int32_t>(blockIdx.z);

    const int32_t t_base = grp * group_query_len;
    const int32_t rem_rows = num_rows - t_base;
    const int32_t m_valid = (rem_rows < group_query_len) ? rem_rows : group_query_len;
    if (m_valid <= 0) {
        return;
    }

    const int32_t kv_first_head = kv_head * group_size;
    const int32_t head0 = kv_first_head + pair_idx * 2;
    const int32_t head1 = head0 + 1;
    const int32_t kv_head_end = kv_first_head + group_size;
    const bool has_h0 = (head0 < kv_head_end);
    const bool has_h1 = (head1 < kv_head_end);

    // Load per-token request IDs (handles both uniform and ragged multi-req groups).
    if (tid < 8) {
        int32_t rq = -1;
        if (tid < m_valid) {
            const int32_t r = token_to_req[t_base + tid];
            if (r >= 0 && r < num_requests) {
                rq = r;
            }
        }
        s_req[tid] = rq;
    }
    if (tid < 16) {
        s_row_max[tid] = -1.0e20f;
        s_row_norm[tid] = 0.0f;
        s_alpha[tid] = 1.0f;
    }

    // Load Q_smem[16][256]: rows 0..7 = head0 tokens 0..m_valid-1, rows 8..15 = head1 tokens 0..m_valid-1.
    // 16 rows x 32 uint4 = 512 uint4 / 128 threads = 4 uint4/thread.
    const uint4 zero_u4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
    for (int idx = tid; idx < 16 * 32; idx += kQsaThreads) {
        const int r = idx >> 5;
        const int u = idx & 31;
        const int h_loc = r >> 3;
        const int m = r & 7;
        const bool ok = (m < m_valid) && (h_loc == 0 ? has_h0 : has_h1);
        uint4 v = zero_u4;
        if (ok) {
            const int32_t row = t_base + m;
            const int32_t h_abs = (h_loc == 0) ? head0 : head1;
            const __half* src = q + static_cast<int64_t>(row) * stride_q_row +
                                static_cast<int64_t>(h_abs) * stride_q_head + u * 8;
            v = __ldg(reinterpret_cast<const uint4*>(src));
        }
        *reinterpret_cast<uint4*>(&Q_smem[r][u * 8]) = v;
    }
    if constexpr (KV_FORMAT != SM75_QSA_KV_FP16) {
        s_lut[tid] = lut[tid];
        s_lut[tid + 128] = lut[tid + 128];
    }
    __syncthreads();

    // Register-resident FP32 output accumulators: 8 N-tiles x 4 floats = 32 regs/thread (0 B LMEM).
    // Warp w owns D columns [w*64 .. w*64 + 63].
    float o_acc[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            o_acc[nt][e] = 0.0f;
        }
    }

    const int64_t max_logical_toks = static_cast<int64_t>(table_width) * page_size;
    const int32_t total_chunks_cap = static_cast<int32_t>((max_logical_toks + kQsaChunkSize - 1) >> 4);
    const float score_scale_log2 = softmax_scale * kLog2E;

    const int hw = tid >> 4;   // 0..7 half-warp = token m
    const int l16 = tid & 15;  // 0..15 position inside chunk
    const uint32_t hw_mask = ((tid & 31) < 16) ? 0x0000ffffu : 0xffff0000u;

    // Iterate over every distinct valid request ID in this group (1 pass for uniform groups;
    // exact per-request union pass for ragged multi-req batches without zeroing other tokens).
    for (int32_t seed = 0; seed < m_valid; ++seed) {
        const int32_t cur_req = s_req[seed];
        if (cur_req < 0) {
            continue;
        }
        bool seen_req = false;
        for (int32_t prev = 0; prev < seed; ++prev) {
            if (s_req[prev] == cur_req) {
                seen_req = true;
                break;
            }
        }
        if (seen_req) {
            continue;
        }

        if (tid < 8) {
            int32_t vc = 0;
            if (tid < m_valid && s_req[tid] == cur_req) {
                const int32_t row = t_base + tid;
                const int32_t raw_vc = indices[static_cast<int64_t>(row) * stride_indices_row + sel_width];
                vc = (raw_vc > sel_width) ? sel_width : ((raw_vc > 0) ? raw_vc : 0);
            }
            s_valid_cnt[tid] = vc;
        }
        if (tid == 0) {
            s_max_chunk_seen = -1;
        }
        __syncthreads();

        const int32_t* bt_row = block_table + static_cast<int64_t>(cur_req) * stride_table_req;
        uint32_t global_chunk_base = 0u;

        // Stream over 16,384-chunk (= 262,144-token) windows; Window 0 discovers exact max_chunk_seen.
        for (int32_t win_chunk = 0; win_chunk < total_chunks_cap; win_chunk += kQsaWinChunks) {
        if (win_chunk > 0 && win_chunk > s_max_chunk_seen) {
            break;
        }

        // 1. Clear 2 KiB SMEM bitmap (512 words / 128 threads = 4 words/thread).
        s_page_bmp[tid + 0]   = 0u;
        s_page_bmp[tid + 128] = 0u;
        s_page_bmp[tid + 256] = 0u;
        s_page_bmp[tid + 384] = 0u;
        __syncthreads();

        // 2. Build union chunk bitmap across all M <= 8 tokens in this window.
        int32_t local_max_c = -1;
        const int32_t win_end = win_chunk + kQsaWinChunks;
        for (int32_t m = 0; m < m_valid; ++m) {
            const int32_t vc = s_valid_cnt[m];
            if (vc <= 0) {
                continue;
            }
            const int32_t* idx_row = indices + static_cast<int64_t>(t_base + m) * stride_indices_row;
            for (int32_t col = tid; col < vc; col += kQsaThreads) {
                const int32_t tok = __ldg(idx_row + col);
                if (tok >= 0 && static_cast<int64_t>(tok) < max_logical_toks) {
                    const int32_t lp = (page_size == 16) ? (tok >> 4) : (tok / page_size);
                    const int32_t pp = (lp >= 0 && lp < table_width) ? __ldg(bt_row + lp) : -1;
                    if (pp >= 0 && pp < num_blocks) {
                        const int32_t c = tok >> 4;
                        if (win_chunk == 0 && c > local_max_c) {
                            local_max_c = c;
                        }
                        if (c >= win_chunk && c < win_end) {
                            const uint32_t rel = static_cast<uint32_t>(c - win_chunk);
                            atomicOr(&s_page_bmp[rel >> 5], 1u << (rel & 31u));
                        }
                    }
                }
            }
        }
        if (win_chunk == 0) {
            // Warp-reduce local_max_c so only 4 SMEM atomics run per CTA.
            local_max_c = max(local_max_c, __shfl_xor_sync(0xffffffffu, local_max_c, 16));
            local_max_c = max(local_max_c, __shfl_xor_sync(0xffffffffu, local_max_c, 8));
            local_max_c = max(local_max_c, __shfl_xor_sync(0xffffffffu, local_max_c, 4));
            local_max_c = max(local_max_c, __shfl_xor_sync(0xffffffffu, local_max_c, 2));
            local_max_c = max(local_max_c, __shfl_xor_sync(0xffffffffu, local_max_c, 1));
            if (lane == 0 && local_max_c >= 0) {
                atomicMax(&s_max_chunk_seen, local_max_c);
            }
        }
        __syncthreads();

        if (s_max_chunk_seen < win_chunk) {
            break;
        }

        // 3. Extract sorted unique chunks from s_page_bmp[512] in 4 passes of 128 words (= 4,096 chunks/pass).
        for (int32_t w_base = 0; w_base < kQsaBmpWords; w_base += kQsaThreads) {
            const int32_t w = w_base + tid;
            const uint32_t word = s_page_bmp[w];
            const uint32_t cnt = static_cast<uint32_t>(__popc(word));
            const uint32_t inc = block_inclusive_scan_u32_128(cnt, s_warp_cnt);
            const uint32_t exc = inc - cnt;
            const uint32_t total_in_pass = s_warp_cnt[kQsaWarps - 1];
            __syncthreads();
            if (total_in_pass == 0u) {
                continue;
            }

            // Stream sub-batches of up to 64 sorted unique chunks.
            for (uint32_t b_lo = 0u; b_lo < total_in_pass; b_lo += static_cast<uint32_t>(kQsaBatchChunks)) {
                const uint32_t rem_b = total_in_pass - b_lo;
                const int32_t batch_cnt = static_cast<int32_t>(
                    (rem_b < static_cast<uint32_t>(kQsaBatchChunks))
                        ? rem_b
                        : static_cast<uint32_t>(kQsaBatchChunks));
                const uint32_t b_hi = b_lo + static_cast<uint32_t>(batch_cnt);

                // Quick Split-K check: skip entire sub-batch if none of its chunks map to split_id.
                bool has_owned = false;
                if (num_splits == 1) {
                    has_owned = true;
                } else {
                    const uint32_t g0 = global_chunk_base + b_lo;
                    const uint32_t first_rem = g0 % static_cast<uint32_t>(num_splits);
                    const uint32_t dist = (static_cast<uint32_t>(split_id) >= first_rem)
                                              ? (static_cast<uint32_t>(split_id) - first_rem)
                                              : (static_cast<uint32_t>(num_splits) + static_cast<uint32_t>(split_id) - first_rem);
                    has_owned = (dist < static_cast<uint32_t>(batch_cnt));
                }
                if (!has_owned) {
                    continue;
                }

                // Scatter sorted unique chunk IDs into s_active_chunks[0..batch_cnt-1].
                if (inc > b_lo && exc < b_hi) {
                    uint32_t tmp = word;
                    uint32_t r = exc;
                    while (tmp != 0u) {
                        const int bit = __ffs(static_cast<int>(tmp)) - 1;
                        tmp &= (tmp - 1u);
                        if (r >= b_lo && r < b_hi) {
                            s_active_chunks[r - b_lo] = win_chunk + (w << 5) + bit;
                        }
                        ++r;
                    }
                }
                // Zero per-token 16-bit masks for this batch (64 * 4 = 256 u32 / 128 threads = 2 u32/thread).
                uint32_t* mask_flat = &s_chunk_mask[0][0];
                mask_flat[tid] = 0u;
                mask_flat[tid + 128] = 0u;
                __syncthreads();

                // 4. Populate exact per-token 16-bit membership masks via 6-step SMEM binary search.
                const int32_t c_lo = s_active_chunks[0];
                const int32_t c_hi = s_active_chunks[batch_cnt - 1];
                for (int32_t m = 0; m < m_valid; ++m) {
                    const int32_t vc = s_valid_cnt[m];
                    if (vc <= 0) {
                        continue;
                    }
                    const int32_t* idx_row = indices + static_cast<int64_t>(t_base + m) * stride_indices_row;
                    const uint32_t shift_hi = static_cast<uint32_t>((m & 1) * 16);
                    const int32_t m_word = m >> 1;
                    for (int32_t col = tid; col < vc; col += kQsaThreads) {
                        const int32_t tok = __ldg(idx_row + col);
                        if (tok >= 0 && static_cast<int64_t>(tok) < max_logical_toks) {
                            const int32_t c = tok >> 4;
                            if (c >= c_lo && c <= c_hi) {
                                const int32_t lp = (page_size == 16) ? c : (tok / page_size);
                                const int32_t pp = (lp >= 0 && lp < table_width) ? __ldg(bt_row + lp) : -1;
                                if (pp >= 0 && pp < num_blocks) {
                                    int32_t lo = 0;
                                    int32_t hi = batch_cnt - 1;
                                    while (lo < hi) {
                                        const int32_t mid = (lo + hi) >> 1;
                                        if (s_active_chunks[mid] < c) {
                                            lo = mid + 1;
                                        } else {
                                            hi = mid;
                                        }
                                    }
                                    if (s_active_chunks[lo] == c) {
                                        const uint32_t bit = 1u << static_cast<uint32_t>(tok & 15);
                                        atomicOr(&s_chunk_mask[lo][m_word], bit << shift_hi);
                                    }
                                }
                            }
                        }
                    }
                }
                __syncthreads();

                // 5. Single-pass KV gather + exact masked attention for each owned unique chunk.
                for (int32_t bi = 0; bi < batch_cnt; ++bi) {
                    const uint32_t g_idx = global_chunk_base + b_lo + static_cast<uint32_t>(bi);
                    if (num_splits > 1 &&
                        (g_idx % static_cast<uint32_t>(num_splits)) != static_cast<uint32_t>(split_id)) {
                        continue;
                    }

                    const uint32_t mw0 = s_chunk_mask[bi][0];
                    const uint32_t mw1 = s_chunk_mask[bi][1];
                    const uint32_t mw2 = s_chunk_mask[bi][2];
                    const uint32_t mw3 = s_chunk_mask[bi][3];
                    const uint32_t union_mask =
                        ((mw0 | (mw0 >> 16)) | (mw1 | (mw1 >> 16)) |
                         (mw2 | (mw2 >> 16)) | (mw3 | (mw3 >> 16))) & 0xffffu;
                    if (union_mask == 0u) {
                        continue;
                    }

                    const int32_t chunk_id = s_active_chunks[bi];

                    // 5a. Gather K chunk into KV_smem[16][264].
                    gather_kv_union_chunk<KV_FORMAT>(
                        k_cache, s_lut, KV_smem, bt_row, chunk_id, union_mask,
                        page_size, table_width, num_blocks,
                        stride_k_block, stride_k_page, stride_k_head, kv_head, tid);
                    __syncthreads();

                    // 5b. QK^T via SM75 m16n8k8 + ldmatrix.x4 (each warp covers 64 of 256 dims).
                    float s0_0 = 0.0f, s0_1 = 0.0f, s0_2 = 0.0f, s0_3 = 0.0f;
                    float s1_0 = 0.0f, s1_1 = 0.0f, s1_2 = 0.0f, s1_3 = 0.0f;
                    const int d_warp = warp * 64;
#pragma unroll
                    for (int ks = 0; ks < 64; ks += 16) {
                        uint32_t qa0, qa1, qa2, qa3;
                        uint32_t kb0, kb1, kb2, kb3;
                        ldsm_x4(qa0, qa1, qa2, qa3, &Q_smem[i_ld + (j_ld & 1) * 8][d_warp + ks + (j_ld >> 1) * 8]);
                        ldsm_x4(kb0, kb1, kb2, kb3, &KV_smem[(j_ld >> 1) * 8 + i_ld][d_warp + ks + (j_ld & 1) * 8]);

                        mma_m16n8k8_f16_f32(s0_0, s0_1, s0_2, s0_3, qa0, qa1, kb0);
                        mma_m16n8k8_f16_f32(s1_0, s1_1, s1_2, s1_3, qa0, qa1, kb2);
                        mma_m16n8k8_f16_f32(s0_0, s0_1, s0_2, s0_3, qa2, qa3, kb1);
                        mma_m16n8k8_f16_f32(s1_0, s1_1, s1_2, s1_3, qa2, qa3, kb3);
                    }

                    s_qk_red[warp][g][t * 2 + 0]     = s0_0;
                    s_qk_red[warp][g][t * 2 + 1]     = s0_1;
                    s_qk_red[warp][g + 8][t * 2 + 0] = s0_2;
                    s_qk_red[warp][g + 8][t * 2 + 1] = s0_3;
                    s_qk_red[warp][g][8 + t * 2 + 0]     = s1_0;
                    s_qk_red[warp][g][8 + t * 2 + 1]     = s1_1;
                    s_qk_red[warp][g + 8][8 + t * 2 + 0] = s1_2;
                    s_qk_red[warp][g + 8][8 + t * 2 + 1] = s1_3;
                    __syncthreads();

                    // 5c. Per-token exact masked online softmax (8 half-warps = 8 tokens x 2 heads).
                    const uint32_t tok_mask = (hw < m_valid)
                                                  ? ((s_chunk_mask[bi][hw >> 1] >> ((hw & 1) * 16)) & 0xffffu)
                                                  : 0u;
                    const bool tok_has_any = (tok_mask != 0u);
                    const bool elem_valid = ((tok_mask >> l16) & 1u) != 0u;

#pragma unroll
                    for (int h_loc = 0; h_loc < 2; ++h_loc) {
                        const int r = h_loc * 8 + hw;
                        if (!tok_has_any) {
                            s_p[r][l16] = __float2half(0.0f);
                            if (l16 == 0) {
                                s_alpha[r] = 1.0f;
                            }
                        } else {
                            const float dot = (s_qk_red[0][r][l16] + s_qk_red[1][r][l16]) +
                                              (s_qk_red[2][r][l16] + s_qk_red[3][r][l16]);
                            const float s = elem_valid ? (dot * score_scale_log2) : -1.0e20f;
                            const float tile_max = halfwarp_reduce_max_masked(s, hw_mask);
                            const float prev_max = s_row_max[r];
                            const float prev_norm = s_row_norm[r];
                            const float next_max = (prev_norm > 0.0f) ? fmaxf(prev_max, tile_max) : tile_max;
                            const float alpha = (prev_norm > 0.0f) ? fast_exp2f(prev_max - next_max) : 0.0f;
                            const float p = elem_valid ? fast_exp2f(s - next_max) : 0.0f;
                            const float psum = halfwarp_reduce_sum_masked(p, hw_mask);
                            s_p[r][l16] = __float2half(p);
                            if (l16 == 0) {
                                s_alpha[r] = alpha;
                                s_row_max[r] = next_max;
                                s_row_norm[r] = prev_norm * alpha + psum;
                            }
                        }
                    }
                    __syncthreads();

                    // 5d. Gather V chunk into KV_smem[16][264].
                    gather_kv_union_chunk<KV_FORMAT>(
                        v_cache, s_lut, KV_smem, bt_row, chunk_id, union_mask,
                        page_size, table_width, num_blocks,
                        stride_v_block, stride_v_page, stride_v_head, kv_head, tid);
                    __syncthreads();

                    // 5e. Rescale running O accumulators and accumulate P[16,16] @ V[16,64] via m16n8k8.
                    const float alpha0 = s_alpha[g];
                    const float alpha1 = s_alpha[g + 8];
#pragma unroll
                    for (int nt = 0; nt < 8; ++nt) {
                        o_acc[nt][0] *= alpha0;
                        o_acc[nt][1] *= alpha0;
                        o_acc[nt][2] *= alpha1;
                        o_acc[nt][3] *= alpha1;
                    }

                    uint32_t pa0, pa1, pa2, pa3;
                    ldsm_x4(pa0, pa1, pa2, pa3, &s_p[i_ld + (j_ld & 1) * 8][(j_ld >> 1) * 8]);

#pragma unroll
                    for (int np = 0; np < 4; ++np) {
                        uint32_t vb0, vb1, vb2, vb3;
                        ldsm_x4_t(vb0, vb1, vb2, vb3,
                                  &KV_smem[i_ld + (j_ld & 1) * 8][d_warp + np * 16 + (j_ld >> 1) * 8]);
                        mma_m16n8k8_f16_f32(o_acc[np * 2][0], o_acc[np * 2][1],
                                            o_acc[np * 2][2], o_acc[np * 2][3], pa0, pa1, vb0);
                        mma_m16n8k8_f16_f32(o_acc[np * 2 + 1][0], o_acc[np * 2 + 1][1],
                                            o_acc[np * 2 + 1][2], o_acc[np * 2 + 1][3], pa0, pa1, vb2);
                        mma_m16n8k8_f16_f32(o_acc[np * 2][0], o_acc[np * 2][1],
                                            o_acc[np * 2][2], o_acc[np * 2][3], pa2, pa3, vb1);
                        mma_m16n8k8_f16_f32(o_acc[np * 2 + 1][0], o_acc[np * 2 + 1][1],
                                            o_acc[np * 2 + 1][2], o_acc[np * 2 + 1][3], pa2, pa3, vb3);
                    }
                    __syncthreads();
                }
            }
            global_chunk_base += total_in_pass;
            __syncthreads();
        }
        }
        __syncthreads();
    }

    // 6. Finalize and write outputs (100% compatible with sm75_qsa_paged_wmma & sm75_qsa_merge_splitk).
    const int d_warp = warp * 64;
    const bool m_ok = (g < m_valid);
    const int32_t row = t_base + g;

    const float norm0 = s_row_norm[g];
    const float norm1 = s_row_norm[g + 8];
    const bool ok_r0 = m_ok && has_h0;
    const bool ok_r1 = m_ok && has_h1;
    const float inv0 = (norm0 > 0.0f) ? (output_scale / fmaxf(norm0, 1.0e-20f)) : 0.0f;
    const float inv1 = (norm1 > 0.0f) ? (output_scale / fmaxf(norm1, 1.0e-20f)) : 0.0f;

    if (num_splits == 1) {
        if constexpr (RETURN_LSE) {
            float* out_f = reinterpret_cast<float*>(output);
            float* lse_f = reinterpret_cast<float*>(partial_lse);
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int dim0 = d_warp + nt * 8 + t * 2 + 0;
                const int dim1 = dim0 + 1;
                if (ok_r0) {
                    const int64_t off0 = static_cast<int64_t>(row) * stride_out_row +
                                         static_cast<int64_t>(head0) * stride_out_head;
                    out_f[off0 + dim0] = o_acc[nt][0] * inv0;
                    out_f[off0 + dim1] = o_acc[nt][1] * inv0;
                }
                if (ok_r1) {
                    const int64_t off1 = static_cast<int64_t>(row) * stride_out_row +
                                         static_cast<int64_t>(head1) * stride_out_head;
                    out_f[off1 + dim0] = o_acc[nt][2] * inv1;
                    out_f[off1 + dim1] = o_acc[nt][3] * inv1;
                }
            }
            if (warp == 0 && t == 0) {
                if (ok_r0) {
                    const float lse0 = (norm0 > 0.0f)
                                           ? (s_row_max[g] + fast_log2f(fmaxf(norm0, 1.0e-20f)))
                                           : -CUDART_INF_F;
                    lse_f[static_cast<int64_t>(row) * num_heads + head0] = lse0;
                }
                if (ok_r1) {
                    const float lse1 = (norm1 > 0.0f)
                                           ? (s_row_max[g + 8] + fast_log2f(fmaxf(norm1, 1.0e-20f)))
                                           : -CUDART_INF_F;
                    lse_f[static_cast<int64_t>(row) * num_heads + head1] = lse1;
                }
            }
        } else {
            __half* out_h = reinterpret_cast<__half*>(output);
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int dim0 = d_warp + nt * 8 + t * 2 + 0;
                const int dim1 = dim0 + 1;
                if (ok_r0) {
                    const int64_t off0 = static_cast<int64_t>(row) * stride_out_row +
                                         static_cast<int64_t>(head0) * stride_out_head;
                    float v0 = o_acc[nt][0] * inv0;
                    float v1 = o_acc[nt][1] * inv0;
                    if (output_gate != nullptr) {
                        const int64_t goff0 = static_cast<int64_t>(row) * stride_gate_row +
                                              static_cast<int64_t>(head0) * stride_gate_head;
                        v0 *= fast_sigmoid_f32(__half2float(__ldg(output_gate + goff0 + dim0)));
                        v1 *= fast_sigmoid_f32(__half2float(__ldg(output_gate + goff0 + dim1)));
                    }
                    out_h[off0 + dim0] = __float2half_rn(v0);
                    out_h[off0 + dim1] = __float2half_rn(v1);
                }
                if (ok_r1) {
                    const int64_t off1 = static_cast<int64_t>(row) * stride_out_row +
                                         static_cast<int64_t>(head1) * stride_out_head;
                    float v2 = o_acc[nt][2] * inv1;
                    float v3 = o_acc[nt][3] * inv1;
                    if (output_gate != nullptr) {
                        const int64_t goff1 = static_cast<int64_t>(row) * stride_gate_row +
                                              static_cast<int64_t>(head1) * stride_gate_head;
                        v2 *= fast_sigmoid_f32(__half2float(__ldg(output_gate + goff1 + dim0)));
                        v3 *= fast_sigmoid_f32(__half2float(__ldg(output_gate + goff1 + dim1)));
                    }
                    out_h[off1 + dim0] = __float2half_rn(v2);
                    out_h[off1 + dim1] = __float2half_rn(v3);
                }
            }
        }
    } else {
        float* p_out = reinterpret_cast<float*>(partial_output);
        float* p_lse = reinterpret_cast<float*>(partial_lse);
        const int64_t partial_row = static_cast<int64_t>(split_id) * num_rows + row;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int dim0 = d_warp + nt * 8 + t * 2 + 0;
            const int dim1 = dim0 + 1;
            if (ok_r0) {
                const int64_t off0 = (partial_row * num_heads + head0) * kQsaHeadDim;
                p_out[off0 + dim0] = o_acc[nt][0] * inv0;
                p_out[off0 + dim1] = o_acc[nt][1] * inv0;
            }
            if (ok_r1) {
                const int64_t off1 = (partial_row * num_heads + head1) * kQsaHeadDim;
                p_out[off1 + dim0] = o_acc[nt][2] * inv1;
                p_out[off1 + dim1] = o_acc[nt][3] * inv1;
            }
        }
        if (warp == 0 && t == 0) {
            if (ok_r0) {
                const float lse0 = (norm0 > 0.0f)
                                       ? (s_row_max[g] + fast_log2f(fmaxf(norm0, 1.0e-20f)))
                                       : -CUDART_INF_F;
                p_lse[partial_row * num_heads + head0] = lse0;
            }
            if (ok_r1) {
                const float lse1 = (norm1 > 0.0f)
                                       ? (s_row_max[g + 8] + fast_log2f(fmaxf(norm1, 1.0e-20f)))
                                       : -CUDART_INF_F;
                p_lse[partial_row * num_heads + head1] = lse1;
            }
        }
    }
}

// =========================================================================
// 2. SM75 HMMA m16n8k8 QSA Compressed-4 Indexer Scorer (M = 1..8 tokens/req)
//    Replaces SIMT FMA in qsa_mqa_paged_decode_fp16 with native m16n8k8 Tensor Cores!
//    8 tokens x 4 heads = 32 Q rows = 2 x m16n8k8 M-tiles; 4 warps x 8 K pos = 32 K/tile.
//    Head aggregation (ReLU + optional index_weights) via 2 warp shuffles (xor 4, xor 8) -> ZERO SMEM!
//    Static SMEM = s_q[32][17] uint4 (8,704 B) + s_w[32] (128 B) + s_vis[8] (32 B) + s_req[8] (32 B)
//                = 8,896 B (8.69 KiB <= 16 KiB -> 4+ CTAs/SM on SM75!).
//    0 B LMEM, 0 B STACK, zero __syncthreads() inside KV tile loop.
// =========================================================================
template <bool TWO_MTILES>
__global__ __launch_bounds__(kQsaThreads, 4)
void qsa_scorer_hmma_m16n8k8_h4_d128_kernel(
    const uint4* __restrict__ q_idx,
    const uint4* __restrict__ compressed_k_cache,
    const int32_t* __restrict__ comp_block_table,
    const int32_t* __restrict__ token_to_req,
    const int32_t* __restrict__ visible_blocks,
    const float* __restrict__ index_weights,
    float* __restrict__ scores_out,
    int32_t num_groups,
    int32_t group_q,
    int32_t idx_dim,
    int32_t page_size,
    int32_t comp_table_width,
    int32_t max_comp_blocks,
    float scale,
    int32_t num_pos_tiles) {
    // 32 rows x (128 + 8) halfs = 32 * 17 * 16 = 8,704 B (+ 192 B meta = 8,896 B = 8.69 KiB).
    constexpr int kMaxRows = TWO_MTILES ? 32 : 16;
    __shared__ __align__(16) uint4 s_q[kMaxRows][17];
    __shared__ float s_w[kMaxRows];
    __shared__ int32_t s_vis[8];
    __shared__ int32_t s_req[8];

    const int32_t group = static_cast<int32_t>(blockIdx.x);
    if (group >= num_groups) {
        return;
    }

    const int32_t t_base = group * group_q;
    const int32_t first_tile_start = static_cast<int32_t>(blockIdx.y) * kScorerTilePos;

    // GPU-driven early exit across all distinct requests in this group before loading Q.
    int32_t group_max_vis = 0;
    for (int32_t q = 0; q < group_q; ++q) {
        const int32_t t_idx = t_base + q;
        const int32_t rq = (token_to_req != nullptr) ? token_to_req[t_idx] : group;
        int32_t v = (visible_blocks != nullptr) ? visible_blocks[t_idx] : max_comp_blocks;
        if (rq >= 0 && v > 0) {
            if (v > max_comp_blocks) {
                v = max_comp_blocks;
            }
            if (v > group_max_vis) {
                group_max_vis = v;
            }
        }
    }
    if (group_max_vis <= 0 || first_tile_start >= group_max_vis) {
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;  // 0..7
    const int t = lane & 3;   // 0..3

    const int32_t d_u4 = idx_dim >> 3;        // 16 for d=128, 8 for d=64
    const int32_t d_steps = idx_dim >> 5;     // 4 for d=128, 2 for d=64
    const int32_t q_rows = group_q * 4;
    const uint4 zero_u4 = make_uint4(0u, 0u, 0u, 0u);

    // Load Q [q_rows, idx_dim] into s_q[kMaxRows][17] (padded rows = 0).
    for (int32_t idx = tid; idx < kMaxRows * 16; idx += kQsaThreads) {
        const int32_t r = idx >> 4;
        const int32_t c = idx & 15;
        uint4 v = zero_u4;
        if (r < q_rows && c < d_u4) {
            v = __ldg(q_idx + static_cast<int64_t>(t_base * 4 + r) * d_u4 + c);
        }
        s_q[r][c] = v;
    }
    if (tid < kMaxRows) {
        float w_val = 1.0f;
        if (tid < q_rows && index_weights != nullptr) {
            w_val = __ldg(index_weights + static_cast<int64_t>(t_base) * 4 + tid);
        }
        s_w[tid] = (tid < q_rows) ? w_val : 0.0f;
    }
    if (tid < 8) {
        int32_t rq = -1;
        if (tid < group_q) {
            rq = (token_to_req != nullptr) ? token_to_req[t_base + tid] : group;
        }
        s_req[tid] = rq;
    }
    __syncthreads();

    const int64_t page_size64 = static_cast<int64_t>(page_size);

    const float w0_lo = s_w[g];
    const float w0_hi = s_w[g + 8];
    const float w1_lo = TWO_MTILES ? s_w[16 + g] : 0.0f;
    const float w1_hi = TWO_MTILES ? s_w[24 + g] : 0.0f;

    const int tok_lo0 = (g >> 2);      // 0 or 1
    const int tok_hi0 = tok_lo0 + 2;   // 2 or 3
    const int tok_lo1 = tok_lo0 + 4;   // 4 or 5
    const int tok_hi1 = tok_lo0 + 6;   // 6 or 7
    const bool is_head0 = ((g & 3) == 0);

    // Iterate over every distinct valid request ID in this group (1 pass for uniform groups).
    for (int32_t seed = 0; seed < group_q; ++seed) {
        const int32_t cur_req = s_req[seed];
        if (cur_req < 0) {
            continue;
        }
        bool seen_req = false;
        for (int32_t prev = 0; prev < seed; ++prev) {
            if (s_req[prev] == cur_req) {
                seen_req = true;
                break;
            }
        }
        if (seen_req) {
            continue;
        }

        int32_t max_vis = 0;
        for (int32_t q = 0; q < group_q; ++q) {
            if (s_req[q] == cur_req) {
                int32_t v = (visible_blocks != nullptr) ? visible_blocks[t_base + q] : max_comp_blocks;
                if (v > max_comp_blocks) {
                    v = max_comp_blocks;
                }
                if (v > max_vis) {
                    max_vis = v;
                }
            }
        }
        if (max_vis <= first_tile_start) {
            continue;
        }

        if (tid < 8) {
            int32_t v_out = 0;
            if (tid < group_q && s_req[tid] == cur_req) {
                const int32_t v = (visible_blocks != nullptr) ? visible_blocks[t_base + tid] : max_comp_blocks;
                if (v > 0) {
                    v_out = (v < max_comp_blocks) ? v : max_comp_blocks;
                }
            }
            s_vis[tid] = v_out;
        }
        __syncthreads();

        const int32_t* bt_row = comp_block_table + static_cast<int64_t>(cur_req) * comp_table_width;

        for (int32_t tile = static_cast<int32_t>(blockIdx.y);
         tile < num_pos_tiles;
         tile += static_cast<int32_t>(gridDim.y)) {
        const int32_t tile_start = tile * kScorerTilePos;
        if (tile_start >= max_vis) {
            break;
        }
        const int32_t warp_pos_base = tile_start + warp * 8;
        if (warp_pos_base >= max_vis) {
            continue;
        }

        // Each lane (g, t) resolves compressed K row for pos_g = warp_pos_base + g.
        const int32_t pos_g = warp_pos_base + g;
        int32_t phys_page = -1;
        int32_t page_off = 0;
        if (pos_g < max_vis) {
            const int32_t logical_page = pos_g / page_size;
            page_off = pos_g - logical_page * page_size;
            if (logical_page < comp_table_width) {
                phys_page = __ldg(bt_row + logical_page);
            }
        }
        const bool k_valid = (pos_g < max_vis) && (phys_page >= 0);
        const uint32_t k_valid_mask = __ballot_sync(0xffffffffu, k_valid);
        const uint4* k_row = k_valid
                                 ? (compressed_k_cache +
                                    (static_cast<int64_t>(phys_page) * page_size64 + page_off) * d_u4)
                                 : nullptr;

        float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
        float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;

        // Exact K-bijection across d = ds*32 + 8*t + {0..7} -> 4x m16n8k8 per step, zero SMEM K.
        for (int32_t ds = 0; ds < d_steps; ++ds) {
            const int32_t c_u4 = ds * 4 + t;
            const uint4 kv = k_valid ? __ldg(k_row + c_u4) : zero_u4;
            const uint4 q0_lo = s_q[g][c_u4];
            const uint4 q0_hi = s_q[g + 8][c_u4];

            mma_m16n8k8_f16_f32(d0_0, d0_1, d0_2, d0_3, q0_lo.x, q0_hi.x, kv.x);
            mma_m16n8k8_f16_f32(d0_0, d0_1, d0_2, d0_3, q0_lo.y, q0_hi.y, kv.y);
            mma_m16n8k8_f16_f32(d0_0, d0_1, d0_2, d0_3, q0_lo.z, q0_hi.z, kv.z);
            mma_m16n8k8_f16_f32(d0_0, d0_1, d0_2, d0_3, q0_lo.w, q0_hi.w, kv.w);

            if constexpr (TWO_MTILES) {
                const uint4 q1_lo = s_q[16 + g][c_u4];
                const uint4 q1_hi = s_q[24 + g][c_u4];
                mma_m16n8k8_f16_f32(d1_0, d1_1, d1_2, d1_3, q1_lo.x, q1_hi.x, kv.x);
                mma_m16n8k8_f16_f32(d1_0, d1_1, d1_2, d1_3, q1_lo.y, q1_hi.y, kv.y);
                mma_m16n8k8_f16_f32(d1_0, d1_1, d1_2, d1_3, q1_lo.z, q1_hi.z, kv.z);
                mma_m16n8k8_f16_f32(d1_0, d1_1, d1_2, d1_3, q1_lo.w, q1_hi.w, kv.w);
            }
        }

        // ReLU + per-(token, head) index_weights + 2-shuffle 4-head reduction (xor 4, xor 8).
        float v0_0 = fmaxf(d0_0, 0.0f) * w0_lo;
        float v0_1 = fmaxf(d0_1, 0.0f) * w0_lo;
        float v0_2 = fmaxf(d0_2, 0.0f) * w0_hi;
        float v0_3 = fmaxf(d0_3, 0.0f) * w0_hi;

        v0_0 += __shfl_xor_sync(0xffffffffu, v0_0, 4);
        v0_0 += __shfl_xor_sync(0xffffffffu, v0_0, 8);
        v0_1 += __shfl_xor_sync(0xffffffffu, v0_1, 4);
        v0_1 += __shfl_xor_sync(0xffffffffu, v0_1, 8);
        v0_2 += __shfl_xor_sync(0xffffffffu, v0_2, 4);
        v0_2 += __shfl_xor_sync(0xffffffffu, v0_2, 8);
        v0_3 += __shfl_xor_sync(0xffffffffu, v0_3, 4);
        v0_3 += __shfl_xor_sync(0xffffffffu, v0_3, 8);

        const int32_t out_pos0 = warp_pos_base + t * 2 + 0;
        const int32_t out_pos1 = out_pos0 + 1;
        const bool ok_p0 = (k_valid_mask & (1u << (4 * (t * 2 + 0)))) != 0u;
        const bool ok_p1 = (k_valid_mask & (1u << (4 * (t * 2 + 1)))) != 0u;

        if (is_head0) {
            if (tok_lo0 < group_q) {
                const int32_t vis = s_vis[tok_lo0];
                float* dst = scores_out + static_cast<int64_t>(t_base + tok_lo0) * max_comp_blocks;
                if (out_pos0 < vis) dst[out_pos0] = ok_p0 ? (v0_0 * scale) : -CUDART_INF_F;
                if (out_pos1 < vis) dst[out_pos1] = ok_p1 ? (v0_1 * scale) : -CUDART_INF_F;
            }
            if (tok_hi0 < group_q) {
                const int32_t vis = s_vis[tok_hi0];
                float* dst = scores_out + static_cast<int64_t>(t_base + tok_hi0) * max_comp_blocks;
                if (out_pos0 < vis) dst[out_pos0] = ok_p0 ? (v0_2 * scale) : -CUDART_INF_F;
                if (out_pos1 < vis) dst[out_pos1] = ok_p1 ? (v0_3 * scale) : -CUDART_INF_F;
            }
        }

        if constexpr (TWO_MTILES) {
            float v1_0 = fmaxf(d1_0, 0.0f) * w1_lo;
            float v1_1 = fmaxf(d1_1, 0.0f) * w1_lo;
            float v1_2 = fmaxf(d1_2, 0.0f) * w1_hi;
            float v1_3 = fmaxf(d1_3, 0.0f) * w1_hi;

            v1_0 += __shfl_xor_sync(0xffffffffu, v1_0, 4);
            v1_0 += __shfl_xor_sync(0xffffffffu, v1_0, 8);
            v1_1 += __shfl_xor_sync(0xffffffffu, v1_1, 4);
            v1_1 += __shfl_xor_sync(0xffffffffu, v1_1, 8);
            v1_2 += __shfl_xor_sync(0xffffffffu, v1_2, 4);
            v1_2 += __shfl_xor_sync(0xffffffffu, v1_2, 8);
            v1_3 += __shfl_xor_sync(0xffffffffu, v1_3, 4);
            v1_3 += __shfl_xor_sync(0xffffffffu, v1_3, 8);

            if (is_head0) {
                if (tok_lo1 < group_q) {
                    const int32_t vis = s_vis[tok_lo1];
                    float* dst = scores_out + static_cast<int64_t>(t_base + tok_lo1) * max_comp_blocks;
                    if (out_pos0 < vis) dst[out_pos0] = ok_p0 ? (v1_0 * scale) : -CUDART_INF_F;
                    if (out_pos1 < vis) dst[out_pos1] = ok_p1 ? (v1_1 * scale) : -CUDART_INF_F;
                }
                if (tok_hi1 < group_q) {
                    const int32_t vis = s_vis[tok_hi1];
                    float* dst = scores_out + static_cast<int64_t>(t_base + tok_hi1) * max_comp_blocks;
                    if (out_pos0 < vis) dst[out_pos0] = ok_p0 ? (v1_2 * scale) : -CUDART_INF_F;
                    if (out_pos1 < vis) dst[out_pos1] = ok_p1 ? (v1_3 * scale) : -CUDART_INF_F;
                }
            }
        }
        }
        __syncthreads();
    }
}

// General fallback scorer for non-(4-head, dim<=128) or unaligned shapes (0 B LMEM, 0 B STACK, 4 KiB SMEM).
__global__ __launch_bounds__(kQsaThreads, 4)
void qsa_scorer_general_kernel(
    const __half* __restrict__ q_idx,
    const __half* __restrict__ compressed_k_cache,
    const int32_t* __restrict__ comp_block_table,
    const int32_t* __restrict__ token_to_req,
    const int32_t* __restrict__ visible_blocks,
    const float* __restrict__ index_weights,
    float* __restrict__ scores_out,
    int32_t num_tokens,
    int32_t idx_heads,
    int32_t idx_dim,
    int32_t page_size,
    int32_t comp_table_width,
    int32_t max_comp_blocks,
    float scale,
    int32_t num_pos_tiles) {
    constexpr int kMaxSmemQ = 2048;  // 4 KiB
    __shared__ __align__(16) __half s_q[kMaxSmemQ];

    const int32_t tok = static_cast<int32_t>(blockIdx.x);
    if (tok >= num_tokens) {
        return;
    }
    const int32_t req = (token_to_req != nullptr) ? token_to_req[tok] : tok;
    const int32_t raw_vis = (visible_blocks != nullptr) ? visible_blocks[tok] : max_comp_blocks;
    const int32_t valid_vis = (req < 0 || raw_vis <= 0)
                                  ? 0
                                  : ((raw_vis < max_comp_blocks) ? raw_vis : max_comp_blocks);
    const int32_t first_tile_start = static_cast<int32_t>(blockIdx.y) * kScorerTilePos;
    if (valid_vis <= 0 || first_tile_start >= valid_vis) {
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int32_t q_elems = idx_heads * idx_dim;
    const bool use_smem = (q_elems <= kMaxSmemQ);
    const __half* q_row = q_idx + static_cast<int64_t>(tok) * q_elems;

    if (use_smem) {
        for (int32_t i = tid; i < q_elems; i += kQsaThreads) {
            s_q[i] = __ldg(q_row + i);
        }
        __syncthreads();
    }
    const __half* q_src = use_smem ? s_q : q_row;
    const int32_t* bt_row = comp_block_table + static_cast<int64_t>(req) * comp_table_width;
    float* out_row = scores_out + static_cast<int64_t>(tok) * max_comp_blocks;
    const int64_t block_stride = static_cast<int64_t>(page_size) * idx_dim;

    for (int32_t tile = static_cast<int32_t>(blockIdx.y);
         tile < num_pos_tiles;
         tile += static_cast<int32_t>(gridDim.y)) {
        const int32_t tile_start = tile * kScorerTilePos;
        if (tile_start >= valid_vis) {
            break;
        }
        const int32_t tile_end = (tile_start + kScorerTilePos < valid_vis)
                                     ? (tile_start + kScorerTilePos)
                                     : valid_vis;
        for (int32_t pos = tile_start + warp; pos < tile_end; pos += kQsaWarps) {
            const int32_t logical_page = pos / page_size;
            const int32_t page_off = pos - logical_page * page_size;
            const int32_t phys_page = (logical_page < comp_table_width) ? __ldg(bt_row + logical_page) : -1;
            if (phys_page < 0) {
                if (lane == 0) {
                    out_row[pos] = -CUDART_INF_F;
                }
                continue;
            }
            const __half* k_tok = compressed_k_cache +
                                  static_cast<int64_t>(phys_page) * block_stride +
                                  static_cast<int64_t>(page_off) * idx_dim;
            float score_sum = 0.0f;
            for (int32_t h = 0; h < idx_heads; ++h) {
                const __half* qh = q_src + static_cast<int64_t>(h) * idx_dim;
                float dot = 0.0f;
                for (int32_t d = lane; d < idx_dim; d += 32) {
                    dot = fmaf(__half2float(qh[d]), __half2float(__ldg(k_tok + d)), dot);
                }
                dot = warp_reduce_sum(dot);
                const float w = (index_weights != nullptr)
                                    ? __ldg(index_weights + static_cast<int64_t>(tok) * idx_heads + h)
                                    : 1.0f;
                score_sum = fmaf(fmaxf(dot, 0.0f), w, score_sum);
            }
            if (lane == 0) {
                out_row[pos] = score_sum * scale;
            }
        }
    }
}

}  // namespace

extern "C" Sm75Status sm75_qsa_union_page_verify_m2_8(
    const Sm75QsaPagedArgs* args,
    int32_t group_query_len,
    Sm75Stream stream) {
    if (args == nullptr || args->q == nullptr || args->k_cache == nullptr ||
        args->v_cache == nullptr || args->indices == nullptr ||
        args->block_table == nullptr || args->token_to_req == nullptr) {
        return SM75_ERR_INVALID_ARG;
    }
    if (args->rows < 0 || args->kv_heads <= 0 || args->heads <= 0 ||
        (args->heads % args->kv_heads) != 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (group_query_len <= 0 || group_query_len > 8) {
        return (group_query_len > 8) ? SM75_ERR_UNSUPPORTED : SM75_ERR_INVALID_ARG;
    }
    const int32_t group_size = args->heads / args->kv_heads;
    if (args->sel_width <= 0 || args->page_size <= 0 ||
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
    if (args->num_splits < 1 || args->num_splits > 64) {
        return SM75_ERR_INVALID_ARG;
    }
    if (args->num_splits > 1) {
        if (args->partial_output == nullptr || args->partial_lse == nullptr) {
            return SM75_ERR_INVALID_ARG;
        }
    } else {
        if (args->output == nullptr) {
            return SM75_ERR_INVALID_ARG;
        }
        if (args->return_lse && args->partial_lse == nullptr) {
            return SM75_ERR_INVALID_ARG;
        }
    }
    const int64_t elem_bytes = (args->kv_format == SM75_QSA_KV_FP16) ? 2 : 1;
    if (!is_aligned_16(args->q) ||
        ((args->stride_q_row * 2) % 16) != 0 ||
        ((args->stride_q_head * 2) % 16) != 0 ||
        ((args->stride_k_block * elem_bytes) % 16) != 0 ||
        ((args->stride_k_page * elem_bytes) % 16) != 0 ||
        ((args->stride_k_head * elem_bytes) % 16) != 0 ||
        ((args->stride_v_block * elem_bytes) % 16) != 0 ||
        ((args->stride_v_page * elem_bytes) % 16) != 0 ||
        ((args->stride_v_head * elem_bytes) % 16) != 0) {
        return SM75_ERR_INVALID_ARG;
    }

    const int32_t num_groups = (args->rows + group_query_len - 1) / group_query_len;
    const int32_t head_pairs_per_kv = (group_size + 1) / 2;
    const dim3 grid(
        static_cast<unsigned int>(num_groups),
        static_cast<unsigned int>(args->kv_heads * head_pairs_per_kv),
        static_cast<unsigned int>(args->num_splits));
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);

#define LAUNCH_QSA_UNION(FMT, LSE)                                                    \
    qsa_union_page_verify_m2_8_kernel<FMT, LSE><<<grid, kQsaThreads, 0, cu_stream>>>( \
        static_cast<const __half*>(args->q),                                          \
        args->k_cache,                                                                \
        args->v_cache,                                                                \
        args->indices,                                                                \
        args->block_table,                                                            \
        args->token_to_req,                                                           \
        args->partial_output,                                                         \
        args->partial_lse,                                                            \
        args->output,                                                                 \
        static_cast<const __half*>(args->output_gate),                                \
        static_cast<const __half*>(args->lut),                                        \
        args->softmax_scale,                                                          \
        args->output_scale,                                                           \
        args->stride_q_row, args->stride_q_head,                                      \
        args->stride_k_block, args->stride_k_page, args->stride_k_head,               \
        args->stride_v_block, args->stride_v_page, args->stride_v_head,               \
        args->stride_indices_row, args->stride_table_req,                             \
        args->stride_out_row, args->stride_out_head,                                  \
        args->stride_gate_row, args->stride_gate_head,                                \
        args->rows, args->num_blocks, args->num_requests,                             \
        args->sel_width, args->page_size, args->table_width,                          \
        group_size, args->heads, head_pairs_per_kv,                                   \
        group_query_len, args->num_splits)

    if (args->return_lse) {
        if (args->kv_format == SM75_QSA_KV_NVFP4) {
            LAUNCH_QSA_UNION(SM75_QSA_KV_NVFP4, true);
        } else if (args->kv_format == SM75_QSA_KV_FP8) {
            LAUNCH_QSA_UNION(SM75_QSA_KV_FP8, true);
        } else {
            LAUNCH_QSA_UNION(SM75_QSA_KV_FP16, true);
        }
    } else {
        if (args->kv_format == SM75_QSA_KV_NVFP4) {
            LAUNCH_QSA_UNION(SM75_QSA_KV_NVFP4, false);
        } else if (args->kv_format == SM75_QSA_KV_FP8) {
            LAUNCH_QSA_UNION(SM75_QSA_KV_FP8, false);
        } else {
            LAUNCH_QSA_UNION(SM75_QSA_KV_FP16, false);
        }
    }
#undef LAUNCH_QSA_UNION
    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_qsa_scorer_hmma_m16n8k8(
    const void* q_idx,
    const void* compressed_k_cache,
    const int32_t* comp_block_table,
    const int32_t* token_to_req,
    const int32_t* visible_blocks,
    const float* index_weights,
    float* scores_out,
    int32_t num_tokens,
    int32_t num_reqs,
    int32_t decode_query_len,
    int32_t idx_heads,
    int32_t idx_dim,
    int32_t page_size,
    int32_t comp_table_width,
    int32_t max_comp_blocks,
    float scale,
    Sm75Stream stream) {
    if (q_idx == nullptr || compressed_k_cache == nullptr ||
        comp_block_table == nullptr || scores_out == nullptr) {
        return SM75_ERR_INVALID_ARG;
    }
    if (num_tokens < 0 || idx_heads <= 0 || idx_dim <= 0 ||
        page_size <= 0 || comp_table_width <= 0 || max_comp_blocks <= 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (num_tokens == 0) {
        return SM75_OK;
    }

    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    const int32_t num_pos_tiles = (max_comp_blocks + kScorerTilePos - 1) / kScorerTilePos;
    const unsigned int grid_y = static_cast<unsigned int>(num_pos_tiles < 65535 ? num_pos_tiles : 65535);

    const bool fast_hmma = (idx_heads == 4) && (idx_dim <= 128) && ((idx_dim % 32) == 0) &&
                           is_aligned_16(q_idx) && is_aligned_16(compressed_k_cache);
    if (fast_hmma) {
        const int32_t q_per_req = (decode_query_len > 0) ? decode_query_len : 1;
        int32_t group_q = 1;
        if (q_per_req >= 1 && q_per_req <= 8 &&
            (num_tokens % q_per_req) == 0 &&
            (num_reqs <= 0 || num_reqs * q_per_req == num_tokens)) {
            group_q = q_per_req;
        }
        const int32_t num_groups = num_tokens / group_q;
        const dim3 grid(static_cast<unsigned int>(num_groups), grid_y);
        if (group_q <= 4) {
            qsa_scorer_hmma_m16n8k8_h4_d128_kernel<false><<<grid, kQsaThreads, 0, cu_stream>>>(
                static_cast<const uint4*>(q_idx),
                static_cast<const uint4*>(compressed_k_cache),
                comp_block_table,
                token_to_req,
                visible_blocks,
                index_weights,
                scores_out,
                num_groups, group_q, idx_dim, page_size, comp_table_width,
                max_comp_blocks, scale, num_pos_tiles);
        } else {
            qsa_scorer_hmma_m16n8k8_h4_d128_kernel<true><<<grid, kQsaThreads, 0, cu_stream>>>(
                static_cast<const uint4*>(q_idx),
                static_cast<const uint4*>(compressed_k_cache),
                comp_block_table,
                token_to_req,
                visible_blocks,
                index_weights,
                scores_out,
                num_groups, group_q, idx_dim, page_size, comp_table_width,
                max_comp_blocks, scale, num_pos_tiles);
        }
        return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
    }

    const dim3 grid(static_cast<unsigned int>(num_tokens), grid_y);
    qsa_scorer_general_kernel<<<grid, kQsaThreads, 0, cu_stream>>>(
        static_cast<const __half*>(q_idx),
        static_cast<const __half*>(compressed_k_cache),
        comp_block_table,
        token_to_req,
        visible_blocks,
        index_weights,
        scores_out,
        num_tokens, idx_heads, idx_dim, page_size, comp_table_width,
        max_comp_blocks, scale, num_pos_tiles);
    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}
