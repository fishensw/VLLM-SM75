// SPDX-License-Identifier: Apache-2.0
// SM75 Native Tensor-Core FlashAttention-2 (D=256) Paged Prefill:
//   - mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 + ldmatrix.sync.aligned.m8n8.x4[.trans]
//   - BM=32, BN=32, D=256 split 2x2 across 4 warps (2 M-warps x 2 D_split=128 warps)
//   - Q permanently resident in q_frag[8][4] registers; K and V share a single 17,408 B SMEM tile
//   - Total static + dynamic SMEM = 23,072 B (22.53 KiB) <= 28 KiB -> GUARANTEED 2 CTAs/SM on SM75!
//   - 32x KV HBM bandwidth reduction vs 1-tok/CTA qsa_paged_wmma & SIMT flash_attn_gqa4
//   - LPT causal tile scheduling (longest causal rows launched first -> eliminates tail bubbles)
//   - Direct Paged KV block_table lookup (page_size=16 fast shift + general page_size, FP16 & FP8 E4M3fn)
//   - Optional fused FP32 Sigmoid Output Gate (gate_opt != nullptr -> covers all 16 Qwen3.8 layers!)
//   - Optional FP32 output & log2/ln LSE export (compatible with Direct UVA DCP2/4 reduce)
//
// SM75 Hard Constraints:
//   - Strictly 0 B LMEM and 0 B STACK (no dynamic local arrays, no libdevice .func calls)
//   - Inline PTX ex2.approx.ftz.f32, lg2.approx.ftz.f32, rcp.approx.ftz.f32 (+1 NR step)
//   - Explicit __launch_bounds__(128, 2); zero PyTorch/Python headers; 100% CUDA Graph safe.

#include "sm75_aot.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <math_constants.h>
#include <stddef.h>
#include <stdint.h>

namespace {

constexpr int kBM = 32;
constexpr int kBN = 32;
constexpr int kHeadDim = 256;
constexpr int kDSplit = 128;
constexpr int kKvPad = 8;           // 128 + 8 = 136 halves (272 B = 68 banks): conflict-free ldmatrix
constexpr int kKvStride = kDSplit + kKvPad;  // 136
constexpr int kSStride = 36;        // 36 floats (144 B): 8B-aligned float2 + bank-conflict free
constexpr int kThreads = 128;       // 4 warps = 2 (M) x 2 (D_split)
constexpr float kLog2E = 1.44269504088896340736f;
constexpr float kLn2 = 0.69314718055994530942f;
constexpr float kNegInfThresh = -1.0e30f;

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ uint32_t half2_to_u32(half2 h) {
    __half2_raw raw = h;
    return static_cast<uint32_t>(raw.x) | (static_cast<uint32_t>(raw.y) << 16);
}

__device__ __forceinline__ float ptx_exp2_f32(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float ptx_exp_f32(float x) {
    return ptx_exp2_f32(x * kLog2E);
}

__device__ __forceinline__ float ptx_log2_f32(float x) {
    float y;
    asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float ptx_rcp_f32(float x) {
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y * fmaf(-x, y, 2.0f);
}

__device__ __forceinline__ float ptx_sigmoid_f32(float x) {
    if (x >= 0.0f) {
        const float e = ptx_exp_f32(-x);
        return ptx_rcp_f32(1.0f + e);
    }
    const float e = ptx_exp_f32(x);
    return e * ptx_rcp_f32(1.0f + e);
}

__device__ __forceinline__ void ldsm_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_u32(p)));
}

__device__ __forceinline__ void ldsm_x4_t(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_u32(p)));
}

__device__ __forceinline__ void mma1688_f16(
    float* d, uint32_t a0, uint32_t a1, uint32_t b0) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(b0));
}

// Exact OCP FP8 E4M3fn -> FP16 bit conversion when kv_lut == nullptr.
__device__ __forceinline__ half e4m3fn_to_half(uint32_t u) {
    const uint32_t sign = (u >> 7) & 1u;
    const uint32_t exp = (u >> 3) & 0xfu;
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
        h_bits = (sign << 15) | 0x7e00u;
    } else {
        const uint32_t fp16_exp = exp + 8u;
        const uint32_t fp16_mant = mant << 7;
        h_bits = (sign << 15) | (fp16_exp << 10) | fp16_mant;
    }
    return __ushort_as_half(static_cast<unsigned short>(h_bits));
}

__device__ __forceinline__ uint4 decode_fp8_u2_to_u4(uint2 w, const half* s_lut) {
    uint4 out;
    out.x = half2_to_u32(__halves2half2(s_lut[(w.x >> 0) & 0xffu], s_lut[(w.x >> 8) & 0xffu]));
    out.y = half2_to_u32(__halves2half2(s_lut[(w.x >> 16) & 0xffu], s_lut[(w.x >> 24) & 0xffu]));
    out.z = half2_to_u32(__halves2half2(s_lut[(w.y >> 0) & 0xffu], s_lut[(w.y >> 8) & 0xffu]));
    out.w = half2_to_u32(__halves2half2(s_lut[(w.y >> 16) & 0xffu], s_lut[(w.y >> 24) & 0xffu]));
    return out;
}

__device__ __forceinline__ int64_t resolve_single_kv_row(
    int kv_pos,
    int seq_id,
    int kv_seq_start,
    int kv_head,
    int num_kv_heads,
    int is_paged,
    int page_size,
    int max_blocks_per_seq,
    const int32_t* __restrict__ block_table) {
    if (!is_paged) {
        return (static_cast<int64_t>(kv_seq_start + kv_pos) * num_kv_heads + kv_head) * kHeadDim;
    }
    int logical_block = 0;
    int page_offset = 0;
    if (page_size == 16) {
        logical_block = kv_pos >> 4;
        page_offset = kv_pos & 15;
    } else {
        logical_block = kv_pos / page_size;
        page_offset = kv_pos - logical_block * page_size;
    }
    if (logical_block < 0 || logical_block >= max_blocks_per_seq) {
        return -1;
    }
    const int phys_block =
        block_table[static_cast<int64_t>(seq_id) * max_blocks_per_seq + logical_block];
    if (phys_block < 0) {
        return -1;
    }
    return ((static_cast<int64_t>(phys_block) * page_size + page_offset) * num_kv_heads +
            kv_head) *
           kHeadDim;
}

// Warp-per-row coalesced loader: 32 lanes read 256 elements contiguously (512B FP16 / 256B FP8)
// and split into sKV[0][n][0..127] and sKV[1][n][0..127] with zero SMEM bank conflicts.
template <int KV_FORMAT, bool RESOLVE_BASE>
__device__ __forceinline__ void load_kv_tile_d256(
    const void* __restrict__ src_ptr,
    const half* s_lut,
    int64_t* s_kv_row_base,
    half (*sKV)[kBN][kKvStride],
    int kv_base,
    int tile_len,
    int seq_id,
    int kv_seq_start,
    int kv_head,
    int num_kv_heads,
    int is_paged,
    int page_size,
    int max_blocks_per_seq,
    const int32_t* __restrict__ block_table,
    int wp,
    int lane) {
    const int d_half = lane >> 4;        // 0 -> [0..127], 1 -> [128..255]
    const int local_d = (lane & 15) * 8; // 0, 8, ..., 120
    const int global_d = lane * 8;       // 0, 8, ..., 248
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

#pragma unroll
    for (int step = 0; step < 8; ++step) {
        const int n = step * 4 + wp;
        int64_t row_base = -1;
        if constexpr (RESOLVE_BASE) {
            if (lane == 0) {
                if (n < tile_len) {
                    row_base = resolve_single_kv_row(
                        kv_base + n, seq_id, kv_seq_start, kv_head, num_kv_heads,
                        is_paged, page_size, max_blocks_per_seq, block_table);
                }
                s_kv_row_base[n] = row_base;
            }
            const uint32_t lo = __shfl_sync(
                0xffffffffu, static_cast<uint32_t>(static_cast<uint64_t>(row_base)), 0);
            const uint32_t hi = __shfl_sync(
                0xffffffffu, static_cast<uint32_t>(static_cast<uint64_t>(row_base) >> 32), 0);
            row_base = static_cast<int64_t>(
                (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo));
        } else {
            row_base = s_kv_row_base[n];
        }

        uint4 val = zero4;
        if (row_base >= 0) {
            if constexpr (KV_FORMAT == 0) {
                const half* src = static_cast<const half*>(src_ptr) + row_base + global_d;
                val = *reinterpret_cast<const uint4*>(src);
            } else {
                const uint8_t* src = static_cast<const uint8_t*>(src_ptr) + row_base + global_d;
                const uint2 raw8 = *reinterpret_cast<const uint2*>(src);
                val = decode_fp8_u2_to_u4(raw8, s_lut);
            }
        }
        *reinterpret_cast<uint4*>(&sKV[d_half][n][local_d]) = val;
    }
}

// Coalesced warp-per-row loader for Q or gate_opt [num_qo_tokens, num_qo_heads, 256] -> sKV[2][32][136].
__device__ __forceinline__ void load_qo_tile_d256(
    const half* __restrict__ src_ptr,
    half (*sKV)[kBM][kKvStride],
    int q_start,
    int q_block_start,
    int q_rows_valid,
    int qo_head,
    int num_qo_heads,
    int wp,
    int lane) {
    const int d_half = lane >> 4;
    const int local_d = (lane & 15) * 8;
    const int global_d = lane * 8;
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

#pragma unroll
    for (int step = 0; step < 8; ++step) {
        const int r = step * 4 + wp;
        uint4 val = zero4;
        if (r < q_rows_valid) {
            const int64_t q_tok = static_cast<int64_t>(q_start + q_block_start + r);
            const half* src =
                src_ptr + (q_tok * num_qo_heads + qo_head) * kHeadDim + global_d;
            val = *reinterpret_cast<const uint4*>(src);
        }
        *reinterpret_cast<uint4*>(&sKV[d_half][r][local_d]) = val;
    }
}

// =========================================================================
// Helper Kernel: 1-CTA Descending LPT Tile Builder for Ragged Varlen Batches
// Builds int4 descriptors {seq_id, q_block_start, q_start, q_len} sorted into
// 64 descending log-linear buckets by causal KV work -> longest tiles run FIRST.
// SMEM = 512 B, 0 B LMEM, 0 B STACK, 100% CUDA Graph safe.
// =========================================================================
__device__ __forceinline__ int lpt_bucket_from_kv_tiles(int kv_tiles) {
    if (kv_tiles <= 0) {
        return 63;
    }
    const int msb = 31 - __clz(kv_tiles);
    const int shift = (msb > 2) ? (msb - 2) : 0;
    const int key = (msb << 2) | ((kv_tiles >> shift) & 3);
    const int clamped = (key < 63) ? key : 63;
    return 63 - clamped;
}

__global__ void __launch_bounds__(128)
fa2_d256_build_lpt_tiles_kernel(
    const int32_t* __restrict__ cu_seqlens_q,
    const int32_t* __restrict__ seq_lens_kv,
    const int32_t* __restrict__ token_vis_lens_opt,
    int32_t* __restrict__ out_count,
    int4* __restrict__ out_tiles,
    int32_t batch_size,
    int32_t max_tiles,
    int32_t is_paged,
    int32_t causal,
    int32_t window_left) {
    __shared__ int32_t s_cnt[64];
    __shared__ int32_t s_cur[64];

    const int tid = static_cast<int>(threadIdx.x);
    if (tid < 64) {
        s_cnt[tid] = 0;
    }
    __syncthreads();

    // Pass 1: Histogram tiles by descending LPT bucket.
    for (int32_t s = 0; s < batch_size; ++s) {
        const int32_t q_start = cu_seqlens_q[s];
        const int32_t q_len = cu_seqlens_q[s + 1] - q_start;
        if (q_len <= 0) {
            continue;
        }
        const int32_t seq_kv = is_paged
                                   ? seq_lens_kv[s]
                                   : ((seq_lens_kv != nullptr) ? (seq_lens_kv[s + 1] - seq_lens_kv[s])
                                                               : q_len);
        const int32_t nqb = (q_len + kBM - 1) / kBM;
        for (int32_t qb = tid; qb < nqb; qb += 128) {
            const int32_t q_b0 = qb * kBM;
            const int32_t q_b1 = (q_b0 + kBM < q_len) ? (q_b0 + kBM) : q_len;
            int32_t kv_hi = 0;
            int32_t kv_lo = 0;
            if (token_vis_lens_opt != nullptr) {
                kv_hi = token_vis_lens_opt[q_start + q_b1 - 1];
                if (kv_hi > seq_kv) kv_hi = seq_kv;
                if (kv_hi < 0) kv_hi = 0;
                const int32_t v_lo = token_vis_lens_opt[q_start + q_b0];
                kv_lo = (window_left > 0) ? (v_lo - 1 - window_left) : 0;
            } else {
                const int32_t q_pos_max = (seq_kv - q_len) + (q_b1 - 1);
                const int32_t q_pos_min = (seq_kv - q_len) + q_b0;
                kv_hi = causal ? (q_pos_max + 1) : seq_kv;
                if (kv_hi > seq_kv) kv_hi = seq_kv;
                if (kv_hi < 0) kv_hi = 0;
                kv_lo = (window_left > 0) ? (q_pos_min - window_left) : 0;
            }
            if (kv_lo < 0) kv_lo = 0;
            if (kv_lo > kv_hi) kv_lo = kv_hi;
            const int32_t kv_tiles = (kv_hi - kv_lo + kBN - 1) / kBN;
            atomicAdd(&s_cnt[lpt_bucket_from_kv_tiles(kv_tiles)], 1);
        }
    }
    __syncthreads();

    // Exclusive prefix sum across 64 buckets (single thread: 64 iterations, ~100 cycles).
    if (tid == 0) {
        int32_t running = 0;
#pragma unroll
        for (int b = 0; b < 64; ++b) {
            s_cur[b] = running;
            running += s_cnt[b];
        }
        out_count[0] = (running < max_tiles) ? running : max_tiles;
    }
    __syncthreads();

    // Pass 2: Scatter descriptors into descending LPT order.
    for (int32_t s = 0; s < batch_size; ++s) {
        const int32_t q_start = cu_seqlens_q[s];
        const int32_t q_len = cu_seqlens_q[s + 1] - q_start;
        if (q_len <= 0) {
            continue;
        }
        const int32_t seq_kv = is_paged
                                   ? seq_lens_kv[s]
                                   : ((seq_lens_kv != nullptr) ? (seq_lens_kv[s + 1] - seq_lens_kv[s])
                                                               : q_len);
        const int32_t nqb = (q_len + kBM - 1) / kBM;
        for (int32_t qb = tid; qb < nqb; qb += 128) {
            const int32_t q_b0 = qb * kBM;
            const int32_t q_b1 = (q_b0 + kBM < q_len) ? (q_b0 + kBM) : q_len;
            int32_t kv_hi = 0;
            int32_t kv_lo = 0;
            if (token_vis_lens_opt != nullptr) {
                kv_hi = token_vis_lens_opt[q_start + q_b1 - 1];
                if (kv_hi > seq_kv) kv_hi = seq_kv;
                if (kv_hi < 0) kv_hi = 0;
                const int32_t v_lo = token_vis_lens_opt[q_start + q_b0];
                kv_lo = (window_left > 0) ? (v_lo - 1 - window_left) : 0;
            } else {
                const int32_t q_pos_max = (seq_kv - q_len) + (q_b1 - 1);
                const int32_t q_pos_min = (seq_kv - q_len) + q_b0;
                kv_hi = causal ? (q_pos_max + 1) : seq_kv;
                if (kv_hi > seq_kv) kv_hi = seq_kv;
                if (kv_hi < 0) kv_hi = 0;
                kv_lo = (window_left > 0) ? (q_pos_min - window_left) : 0;
            }
            if (kv_lo < 0) kv_lo = 0;
            if (kv_lo > kv_hi) kv_lo = kv_hi;
            const int32_t kv_tiles = (kv_hi - kv_lo + kBN - 1) / kBN;
            const int32_t bkt = lpt_bucket_from_kv_tiles(kv_tiles);
            const int32_t pos = atomicAdd(&s_cur[bkt], 1);
            if (pos < max_tiles) {
                out_tiles[pos] = make_int4(s, q_b0, q_start, q_len);
            }
        }
    }
}

// =========================================================================
// Main Kernel: SM75 m16n8k8 FlashAttention-2 D=256 Paged Prefill
//
// Exact Shared Memory Accounting (strictly <= 28 KiB -> 2 CTAs/SM on SM75!):
//   sKV[2][32][136] FP16 = 17,408 B  (Q prologue -> K/V loop -> gate/O epilogue)
//   sS[2][16][36]   FP32 =  4,608 B  (S_part1 cross-warp reduce -> overlaid by sP_u32 2,048 B)
//   sAlpha[2][16]   FP32 =    128 B
//   sInvL[2][16]    FP32 =    128 B
//   sKvRowBase[32]  I64  =    256 B
//   sLut[256]       FP16 =    512 B  (FP8 mode; 16 B in FP16 mode)
//   sMeta[8]        I32  =     32 B
//   TOTAL (FP8)          = 23,072 B = 22.53 KiB (strictly <= 28 KiB; 2x = 45.06 KiB <= 64 KiB!)
//   TOTAL (FP16)         = 22,576 B = 22.05 KiB (strictly <= 28 KiB; 2x = 44.10 KiB <= 64 KiB!)
// =========================================================================
constexpr size_t kFa2SmemFp8 =
    2 * kBN * kKvStride * sizeof(half) +
    2 * 16 * kSStride * sizeof(float) +
    2 * 16 * sizeof(float) +
    2 * 16 * sizeof(float) +
    kBN * sizeof(int64_t) +
    256 * sizeof(half) +
    8 * sizeof(int32_t);
static_assert(kFa2SmemFp8 == 23072 && kFa2SmemFp8 <= 28 * 1024,
              "FA2 D=256 SMEM must be 23,072 B <= 28 KiB for 2 CTAs/SM on SM75");
static_assert(4 * 2 * 32 * sizeof(uint32_t) <= 16 * kSStride * sizeof(float),
              "per-wp_m sP_m (1,024 B) must fit strictly inside sS[wp_m] (2,304 B)");

template <int KV_FORMAT, bool HAS_GATE, bool OUTPUT_FP32>
__global__ void __launch_bounds__(kThreads, 2)
fa2_d256_paged_prefill_sm75_kernel(
    const half* __restrict__ q,
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    const int32_t* __restrict__ cu_seqlens_q,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ seq_lens_kv,
    const int32_t* __restrict__ token_vis_lens_opt,
    const half* __restrict__ kv_lut,
    const half* __restrict__ gate_opt,
    void* __restrict__ output,
    float* __restrict__ lse_opt,
    const int32_t* __restrict__ lpt_count,
    const int4* __restrict__ lpt_tiles,
    int32_t batch_size,
    int32_t q_per_seq_fixed,
    int32_t num_qo_heads,
    int32_t num_kv_heads,
    int32_t page_size,
    int32_t max_blocks_per_seq,
    int32_t window_left,
    int32_t is_paged,
    int32_t causal,
    int32_t lse_is_base_e,
    float softmax_scale,
    float output_scale) {
    __shared__ __align__(16) half sKV[2][kBN][kKvStride];
    __shared__ __align__(16) float sS[2][16][kSStride];
    __shared__ __align__(16) float sAlpha[2][16];
    __shared__ __align__(16) float sInvL[2][16];
    __shared__ __align__(16) int64_t sKvRowBase[kBN];
    __shared__ __align__(16) half sLut[KV_FORMAT != 0 ? 256 : 8];
    __shared__ int32_t sMeta[8];  // [0]=seq_id, [1]=q_start, [2]=q_len, [3]=q_b0, [4]=kv_start, [5]=seq_kv, [6]=active

    const int tid = static_cast<int>(threadIdx.x);
    const int wp = tid >> 5;
    const int lane = tid & 31;
    const int wp_m = wp >> 1;      // 0..1 -> Q rows [16*wp_m, +16)
    const int wp_d = wp & 1;       // 0..1 -> D cols [128*wp_d, +128)
    const int gq = lane >> 2;      // 0..7
    const int tq = lane & 3;       // 0..3
    const int j = lane >> 3;       // 0..3
    const int i = lane & 7;        // 0..7

    // Overlay sP_m[4][2][32] (1,024 B) strictly inside sS[wp_m] (2,304 B):
    // disjoint per wp_m so warp 0 and warp 2 never alias each other's sS slice.
    uint32_t (*sP_m)[2][32] = reinterpret_cast<uint32_t (*)[2][32]>(&sS[wp_m][0][0]);

    const int group_size = num_qo_heads / num_kv_heads;
    int qo_head = 0;
    int seq_hint = -1;
    if (cu_seqlens_q == nullptr && batch_size > 1) {
        seq_hint = static_cast<int>(blockIdx.x) / num_qo_heads;
        qo_head = static_cast<int>(blockIdx.x) - seq_hint * num_qo_heads;
    } else {
        qo_head = static_cast<int>(blockIdx.x);
    }
    const int kv_head = qo_head / group_size;

    // Resolve (seq_id, q_block_start, q_start, q_len, seq_len_kv) using LPT schedule.
    if (tid == 0) {
        int32_t seq_id = 0;
        int32_t q_start = 0;
        int32_t q_len = 0;
        int32_t q_b0 = 0;
        int32_t active = 0;

        if (lpt_tiles != nullptr && lpt_count != nullptr) {
            const int32_t tile_idx = static_cast<int32_t>(blockIdx.y);
            if (tile_idx < lpt_count[0]) {
                const int4 d = lpt_tiles[tile_idx];
                seq_id = d.x;
                q_b0 = d.y;
                q_start = d.z;
                q_len = d.w;
                active = (q_len > q_b0) ? 1 : 0;
            }
        } else if (cu_seqlens_q == nullptr) {
            // Exact LPT: reverse blockIdx.y so longest causal rows launch first!
            seq_id = (batch_size > 1) ? seq_hint : 0;
            q_len = q_per_seq_fixed;
            q_start = seq_id * q_len;
            const int32_t nqb = static_cast<int32_t>(gridDim.y);
            const int32_t qb_lpt = causal ? (nqb - 1 - static_cast<int32_t>(blockIdx.y))
                                          : static_cast<int32_t>(blockIdx.y);
            q_b0 = qb_lpt * kBM;
            active = (q_b0 < q_len) ? 1 : 0;
        } else if (batch_size == 1) {
            // Single-sequence varlen: exact LPT reverse blockIdx.y!
            seq_id = 0;
            q_start = cu_seqlens_q[0];
            q_len = cu_seqlens_q[1] - q_start;
            const int32_t nqb = (q_len > 0) ? ((q_len + kBM - 1) / kBM) : 0;
            const int32_t tile_idx = static_cast<int32_t>(blockIdx.y);
            if (tile_idx < nqb) {
                const int32_t qb_lpt = causal ? (nqb - 1 - tile_idx) : tile_idx;
                q_b0 = qb_lpt * kBM;
                active = 1;
            }
        } else {
            // Zero-workspace varlen fallback: per-sequence reverse LPT scan.
            const int32_t tile_idx = static_cast<int32_t>(blockIdx.y);
            int32_t acc = 0;
            for (int32_t s = 0; s < batch_size; ++s) {
                const int32_t qs = cu_seqlens_q[s];
                const int32_t ql = cu_seqlens_q[s + 1] - qs;
                const int32_t nqb = (ql > 0) ? ((ql + kBM - 1) / kBM) : 0;
                if (tile_idx < acc + nqb) {
                    const int32_t local_idx = tile_idx - acc;
                    const int32_t qb_lpt = causal ? (nqb - 1 - local_idx) : local_idx;
                    seq_id = s;
                    q_start = qs;
                    q_len = ql;
                    q_b0 = qb_lpt * kBM;
                    active = 1;
                    break;
                }
                acc += nqb;
            }
        }

        int32_t kv_seq_start = 0;
        int32_t seq_kv = 0;
        if (active) {
            if (is_paged) {
                kv_seq_start = 0;
                seq_kv = seq_lens_kv[seq_id];
            } else if (seq_lens_kv != nullptr) {
                kv_seq_start = seq_lens_kv[seq_id];
                seq_kv = seq_lens_kv[seq_id + 1] - kv_seq_start;
            } else {
                kv_seq_start = q_start;
                seq_kv = q_len;
            }
            if (seq_kv < 0) {
                seq_kv = 0;
            }
        }
        sMeta[0] = seq_id;
        sMeta[1] = q_start;
        sMeta[2] = q_len;
        sMeta[3] = q_b0;
        sMeta[4] = kv_seq_start;
        sMeta[5] = seq_kv;
        sMeta[6] = active;
        sMeta[7] = 0;
    }

    if constexpr (KV_FORMAT == 1) {
        if (kv_lut != nullptr) {
#pragma unroll
            for (int idx = tid; idx < 256; idx += kThreads) {
                sLut[idx] = kv_lut[idx];
            }
        } else {
#pragma unroll
            for (int idx = tid; idx < 256; idx += kThreads) {
                sLut[idx] = e4m3fn_to_half(static_cast<uint32_t>(idx));
            }
        }
    }
    __syncthreads();

    if (sMeta[6] == 0) {
        return;
    }

    const int seq_id = sMeta[0];
    const int q_start = sMeta[1];
    const int q_len = sMeta[2];
    const int q_b0 = sMeta[3];
    const int kv_seq_start = sMeta[4];
    const int seq_kv = sMeta[5];
    const int q_rows_valid = (q_len - q_b0 < kBM) ? (q_len - q_b0) : kBM;

    // Optional per-token visibility length reduction (DCP=2/4) piggybacked onto Q prologue sync.
    if (token_vis_lens_opt != nullptr && tid < 32) {
        int32_t v = (tid < q_rows_valid) ? token_vis_lens_opt[q_start + q_b0 + tid] : 0;
        if (v < 0) v = 0;
        if (v > seq_kv) v = seq_kv;
        v = max(v, __shfl_xor_sync(0xffffffffu, v, 16));
        v = max(v, __shfl_xor_sync(0xffffffffu, v, 8));
        v = max(v, __shfl_xor_sync(0xffffffffu, v, 4));
        v = max(v, __shfl_xor_sync(0xffffffffu, v, 2));
        v = max(v, __shfl_xor_sync(0xffffffffu, v, 1));
        if (tid == 0) {
            sMeta[7] = v;
        }
    }

    // Prologue: Stage Q[32, 256] into sKV, then load permanently into q_frag[8][4] registers.
    load_qo_tile_d256(q, sKV, q_start, q_b0, q_rows_valid, qo_head, num_qo_heads, wp, lane);
    __syncthreads();

    uint32_t q_frag[8][4];
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        ldsm_x4(q_frag[ks][0], q_frag[ks][1], q_frag[ks][2], q_frag[ks][3],
                &sKV[wp_d][wp_m * 16 + i + (j & 1) * 8][ks * 16 + (j >> 1) * 8]);
    }
    __syncthreads();

    // Initialize O[16, 128] FP32 accumulators (64 regs/thread) and online softmax state.
    float o_acc[16][4];
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            o_acc[nt][e] = 0.0f;
        }
    }
    float m_val[2] = {-CUDART_INF_F, -CUDART_INF_F};
    float l_val[2] = {0.0f, 0.0f};

    // Causal, SWA, or per-token DCP KV loop bounds for this 32-row Q block.
    const float score_scale = softmax_scale * kLog2E;
    const int row0_local = wp_m * 16 + gq;
    const int row1_local = row0_local + 8;
    int block_kv_max_excl = 0;
    int block_kv_min = 0;
    int row0_kv_hi = 0;
    int row1_kv_hi = 0;
    int row0_kv_lo = 0;
    int row1_kv_lo = 0;

    if (token_vis_lens_opt != nullptr) {
        block_kv_max_excl = sMeta[7];
        const int v0 = (row0_local < q_rows_valid)
                           ? token_vis_lens_opt[q_start + q_b0 + row0_local]
                           : 0;
        const int v1 = (row1_local < q_rows_valid)
                           ? token_vis_lens_opt[q_start + q_b0 + row1_local]
                           : 0;
        row0_kv_hi = min(seq_kv, max(0, v0));
        row1_kv_hi = min(seq_kv, max(0, v1));
        row0_kv_lo = (window_left > 0) ? max(0, row0_kv_hi - 1 - window_left) : 0;
        row1_kv_lo = (window_left > 0) ? max(0, row1_kv_hi - 1 - window_left) : 0;
        if (window_left > 0 && q_rows_valid > 0) {
            const int v_first = min(seq_kv, max(0, token_vis_lens_opt[q_start + q_b0]));
            block_kv_min = max(0, v_first - 1 - window_left);
            if (block_kv_min > block_kv_max_excl) block_kv_min = block_kv_max_excl;
        }
    } else {
        const int q_pos_offset = seq_kv - q_len;
        const int q_pos_min = q_pos_offset + q_b0;
        const int q_pos_max = q_pos_offset + q_b0 + q_rows_valid - 1;
        block_kv_max_excl = causal ? (q_pos_max + 1) : seq_kv;
        if (block_kv_max_excl > seq_kv) block_kv_max_excl = seq_kv;
        if (block_kv_max_excl < 0) block_kv_max_excl = 0;
        block_kv_min = (window_left > 0) ? (q_pos_min - window_left) : 0;
        if (block_kv_min < 0) block_kv_min = 0;
        if (block_kv_min > block_kv_max_excl) block_kv_min = block_kv_max_excl;

        const int row0_q_pos = q_pos_offset + q_b0 + row0_local;
        const int row1_q_pos = q_pos_offset + q_b0 + row1_local;
        row0_kv_hi = causal ? min(seq_kv, row0_q_pos + 1) : seq_kv;
        row1_kv_hi = causal ? min(seq_kv, row1_q_pos + 1) : seq_kv;
        row0_kv_lo = (window_left > 0) ? max(0, row0_q_pos - window_left) : 0;
        row1_kv_lo = (window_left > 0) ? max(0, row1_q_pos - window_left) : 0;
    }

    // Main KV-tile loop (BN=32).
    for (int kv_base = block_kv_min; kv_base < block_kv_max_excl; kv_base += kBN) {
        const int tile_len = min(kBN, block_kv_max_excl - kv_base);

        // 1. Resolve paged KV addresses & cooperatively load K[32, 256] into sKV[2][32][136].
        load_kv_tile_d256<KV_FORMAT, true>(
            k_cache, sLut, sKvRowBase, sKV, kv_base, tile_len, seq_id, kv_seq_start,
            kv_head, num_kv_heads, is_paged, page_size, max_blocks_per_seq, block_table,
            wp, lane);
        __syncthreads();

        // 2. Partial S = Q_half @ K_half^T ([16, 128] x [128, 32] -> [16, 32]) on SM75 m16n8k8.
        float s_acc[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                s_acc[nt][e] = 0.0f;
            }
        }
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            uint32_t b[2][4];
#pragma unroll
            for (int np = 0; np < 2; ++np) {
                ldsm_x4(b[np][0], b[np][1], b[np][2], b[np][3],
                        &sKV[wp_d][np * 16 + (j >> 1) * 8 + i][ks * 16 + (j & 1) * 8]);
            }
#pragma unroll
            for (int np = 0; np < 2; ++np) {
                mma1688_f16(s_acc[np * 2 + 0], q_frag[ks][0], q_frag[ks][1], b[np][0]);
                mma1688_f16(s_acc[np * 2 + 1], q_frag[ks][0], q_frag[ks][1], b[np][2]);
            }
#pragma unroll
            for (int np = 0; np < 2; ++np) {
                mma1688_f16(s_acc[np * 2 + 0], q_frag[ks][2], q_frag[ks][3], b[np][1]);
                mma1688_f16(s_acc[np * 2 + 1], q_frag[ks][2], q_frag[ks][3], b[np][3]);
            }
        }

        // wp_d == 1 publishes S_part1 to sS[wp_m][16][36] for cross-D reduction.
        if (wp_d == 1) {
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int c0 = nt * 8 + tq * 2;
                *reinterpret_cast<float2*>(&sS[wp_m][gq][c0]) =
                    make_float2(s_acc[nt][0], s_acc[nt][1]);
                *reinterpret_cast<float2*>(&sS[wp_m][gq + 8][c0]) =
                    make_float2(s_acc[nt][2], s_acc[nt][3]);
            }
        }
        __syncthreads();

        // 3. Cooperatively load V[32, 256] into sKV (reusing resolved sKvRowBase).
        load_kv_tile_d256<KV_FORMAT, false>(
            v_cache, sLut, sKvRowBase, sKV, kv_base, tile_len, seq_id, kv_seq_start,
            kv_head, num_kv_heads, is_paged, page_size, max_blocks_per_seq, block_table,
            wp, lane);

        // 4. wp_d == 0 merges S_part0 + S_part1, runs quad-warp online softmax (PTX ex2),
        //    rescales its own o_acc, and writes conflict-free sP_u32 + sAlpha for wp_d == 1.
        uint32_t p_frag[4][2];
        if (wp_d == 0) {
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int c0 = nt * 8 + tq * 2;
                const float2 r0 = *reinterpret_cast<const float2*>(&sS[wp_m][gq][c0]);
                const float2 r1 = *reinterpret_cast<const float2*>(&sS[wp_m][gq + 8][c0]);
                s_acc[nt][0] = (s_acc[nt][0] + r0.x) * score_scale;
                s_acc[nt][1] = (s_acc[nt][1] + r0.y) * score_scale;
                s_acc[nt][2] = (s_acc[nt][2] + r1.x) * score_scale;
                s_acc[nt][3] = (s_acc[nt][3] + r1.y) * score_scale;
            }
            __syncwarp();  // All 32 lanes finished reading sS[wp_m] before overlaying sP_u32

#pragma unroll
            for (int half_ = 0; half_ < 2; ++half_) {
                const int r_local = (half_ == 0) ? row0_local : row1_local;
                const int kv_lo = (half_ == 0) ? row0_kv_lo : row1_kv_lo;
                const int kv_hi = (half_ == 0) ? row0_kv_hi : row1_kv_hi;
                const bool row_valid = (r_local < q_rows_valid);

                float rmax = -CUDART_INF_F;
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int c0 = nt * 8 + tq * 2;
                    const int kv0 = kv_base + c0;
                    const int kv1 = kv0 + 1;
                    const bool v0 = row_valid && (c0 < tile_len) && (sKvRowBase[c0] >= 0) &&
                                    (kv0 >= kv_lo) && (kv0 < kv_hi);
                    const bool v1 = row_valid && (c0 + 1 < tile_len) && (sKvRowBase[c0 + 1] >= 0) &&
                                    (kv1 >= kv_lo) && (kv1 < kv_hi);
                    if (!v0) s_acc[nt][half_ * 2 + 0] = -CUDART_INF_F;
                    if (!v1) s_acc[nt][half_ * 2 + 1] = -CUDART_INF_F;
                    rmax = fmaxf(rmax, s_acc[nt][half_ * 2 + 0]);
                    rmax = fmaxf(rmax, s_acc[nt][half_ * 2 + 1]);
                }
                // 4-lane quad reduce across tq = 0..3 (covers all 32 keys of this row).
                rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));
                rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));

                const float new_max = fmaxf(m_val[half_], rmax);
                const bool has_prev = (m_val[half_] > kNegInfThresh);
                const bool has_any = (new_max > kNegInfThresh);
                const float alpha = (has_prev && has_any)
                                        ? ptx_exp2_f32(m_val[half_] - new_max)
                                        : 0.0f;

                float rsum = 0.0f;
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const float s0 = s_acc[nt][half_ * 2 + 0];
                    const float s1 = s_acc[nt][half_ * 2 + 1];
                    const float p0 = (has_any && s0 > kNegInfThresh)
                                         ? ptx_exp2_f32(s0 - new_max)
                                         : 0.0f;
                    const float p1 = (has_any && s1 > kNegInfThresh)
                                         ? ptx_exp2_f32(s1 - new_max)
                                         : 0.0f;
                    rsum += p0 + p1;
                    const uint32_t packed = half2_to_u32(__floats2half2_rn(p0, p1));
                    p_frag[nt][half_] = packed;
                    sP_m[nt][half_][lane] = packed;
                }
                rsum += __shfl_xor_sync(0xffffffffu, rsum, 1);
                rsum += __shfl_xor_sync(0xffffffffu, rsum, 2);

                l_val[half_] = fmaf(l_val[half_], alpha, rsum);
                m_val[half_] = new_max;

                if (tq == 0) {
                    sAlpha[wp_m][gq + half_ * 8] = alpha;
                }
#pragma unroll
                for (int nt = 0; nt < 16; ++nt) {
                    o_acc[nt][half_ * 2 + 0] *= alpha;
                    o_acc[nt][half_ * 2 + 1] *= alpha;
                }
            }
        }
        __syncthreads();

        // wp_d == 1 loads sAlpha and sP_u32 (zero bank conflicts) and rescales its o_acc.
        if (wp_d == 1) {
            const float a0_sc = sAlpha[wp_m][gq];
            const float a1_sc = sAlpha[wp_m][gq + 8];
#pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                o_acc[nt][0] *= a0_sc;
                o_acc[nt][1] *= a0_sc;
                o_acc[nt][2] *= a1_sc;
                o_acc[nt][3] *= a1_sc;
            }
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                p_frag[nt][0] = sP_m[nt][0][lane];
                p_frag[nt][1] = sP_m[nt][1][lane];
            }
        }

        // 5. O += P @ V_half ([16, 32] x [32, 128] -> [16, 128]) on SM75 m16n8k8.
#pragma unroll
        for (int ss = 0; ss < 2; ++ss) {
            const uint32_t a0 = p_frag[ss * 2 + 0][0];
            const uint32_t a1 = p_frag[ss * 2 + 0][1];
            const uint32_t a2 = p_frag[ss * 2 + 1][0];
            const uint32_t a3 = p_frag[ss * 2 + 1][1];
#pragma unroll
            for (int np = 0; np < 8; ++np) {
                uint32_t b0, b1, b2, b3;
                ldsm_x4_t(b0, b1, b2, b3,
                          &sKV[wp_d][ss * 16 + (j & 1) * 8 + i][np * 16 + (j >> 1) * 8]);
                mma1688_f16(o_acc[np * 2 + 0], a0, a1, b0);
                mma1688_f16(o_acc[np * 2 + 1], a0, a1, b2);
                mma1688_f16(o_acc[np * 2 + 0], a2, a3, b1);
                mma1688_f16(o_acc[np * 2 + 1], a2, a3, b3);
            }
        }
        __syncthreads();
    }

    // Epilogue: Publish inv_l and optional LSE from wp_d == 0.
    if (wp_d == 0 && tq == 0) {
        const float inv0 = (l_val[0] > 0.0f) ? (output_scale * ptx_rcp_f32(l_val[0])) : 0.0f;
        const float inv1 = (l_val[1] > 0.0f) ? (output_scale * ptx_rcp_f32(l_val[1])) : 0.0f;
        sInvL[wp_m][gq] = inv0;
        sInvL[wp_m][gq + 8] = inv1;

        if (lse_opt != nullptr) {
            if (row0_local < q_rows_valid) {
                const float lse0 = (l_val[0] > 0.0f)
                                       ? (lse_is_base_e ? ((m_val[0] + ptx_log2_f32(l_val[0])) * kLn2)
                                                        : (m_val[0] + ptx_log2_f32(l_val[0])))
                                       : -CUDART_INF_F;
                lse_opt[static_cast<int64_t>(q_start + q_b0 + row0_local) * num_qo_heads +
                        qo_head] = lse0;
            }
            if (row1_local < q_rows_valid) {
                const float lse1 = (l_val[1] > 0.0f)
                                       ? (lse_is_base_e ? ((m_val[1] + ptx_log2_f32(l_val[1])) * kLn2)
                                                        : (m_val[1] + ptx_log2_f32(l_val[1])))
                                       : -CUDART_INF_F;
                lse_opt[static_cast<int64_t>(q_start + q_b0 + row1_local) * num_qo_heads +
                        qo_head] = lse1;
            }
        }
    }

    // Optional fused FP32 Sigmoid Output Gate: stage gate_opt into dead sKV for coalesced reads!
    if constexpr (HAS_GATE) {
        load_qo_tile_d256(
            gate_opt, sKV, q_start, q_b0, q_rows_valid, qo_head, num_qo_heads, wp, lane);
    }
    __syncthreads();

    const float inv_l0 = sInvL[wp_m][gq];
    const float inv_l1 = sInvL[wp_m][gq + 8];

    if constexpr (OUTPUT_FP32) {
        // Direct FP32 export (e.g., DCP2/4 partial output or standalone gated FP32 output).
        float* out_f32 = static_cast<float*>(output);
#pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            const int d_loc = nt * 8 + tq * 2;
            const int d0 = wp_d * kDSplit + d_loc;
            float v0 = o_acc[nt][0] * inv_l0;
            float v1 = o_acc[nt][1] * inv_l0;
            float v2 = o_acc[nt][2] * inv_l1;
            float v3 = o_acc[nt][3] * inv_l1;
            if constexpr (HAS_GATE) {
                const float2 g0 = __half22float2(
                    *reinterpret_cast<const half2*>(&sKV[wp_d][row0_local][d_loc]));
                const float2 g1 = __half22float2(
                    *reinterpret_cast<const half2*>(&sKV[wp_d][row1_local][d_loc]));
                v0 *= ptx_sigmoid_f32(g0.x);
                v1 *= ptx_sigmoid_f32(g0.y);
                v2 *= ptx_sigmoid_f32(g1.x);
                v3 *= ptx_sigmoid_f32(g1.y);
            }
            if (row0_local < q_rows_valid) {
                const int64_t off0 =
                    (static_cast<int64_t>(q_start + q_b0 + row0_local) * num_qo_heads + qo_head) *
                        kHeadDim +
                    d0;
                *reinterpret_cast<float2*>(out_f32 + off0) = make_float2(v0, v1);
            }
            if (row1_local < q_rows_valid) {
                const int64_t off1 =
                    (static_cast<int64_t>(q_start + q_b0 + row1_local) * num_qo_heads + qo_head) *
                        kHeadDim +
                    d0;
                *reinterpret_cast<float2*>(out_f32 + off1) = make_float2(v2, v3);
            }
        }
    } else {
        // Normalize (+ optional exact FP32 sigmoid(gate)) -> round FP16 into sKV -> 512B coalesced store!
#pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            const int d_loc = nt * 8 + tq * 2;
            float v0 = o_acc[nt][0] * inv_l0;
            float v1 = o_acc[nt][1] * inv_l0;
            float v2 = o_acc[nt][2] * inv_l1;
            float v3 = o_acc[nt][3] * inv_l1;
            if constexpr (HAS_GATE) {
                const float2 g0 = __half22float2(
                    *reinterpret_cast<const half2*>(&sKV[wp_d][row0_local][d_loc]));
                const float2 g1 = __half22float2(
                    *reinterpret_cast<const half2*>(&sKV[wp_d][row1_local][d_loc]));
                v0 *= ptx_sigmoid_f32(g0.x);
                v1 *= ptx_sigmoid_f32(g0.y);
                v2 *= ptx_sigmoid_f32(g1.x);
                v3 *= ptx_sigmoid_f32(g1.y);
            }
            *reinterpret_cast<half2*>(&sKV[wp_d][row0_local][d_loc]) = __floats2half2_rn(v0, v1);
            *reinterpret_cast<half2*>(&sKV[wp_d][row1_local][d_loc]) = __floats2half2_rn(v2, v3);
        }
        __syncthreads();

        half* out_f16 = static_cast<half*>(output);
        const int d_half = lane >> 4;
        const int local_d = (lane & 15) * 8;
        const int global_d = lane * 8;
#pragma unroll
        for (int step = 0; step < 8; ++step) {
            const int r = step * 4 + wp;
            if (r < q_rows_valid) {
                const int64_t q_tok = static_cast<int64_t>(q_start + q_b0 + r);
                half* dst =
                    out_f16 + (q_tok * num_qo_heads + qo_head) * kHeadDim + global_d;
                *reinterpret_cast<uint4*>(dst) =
                    *reinterpret_cast<const uint4*>(&sKV[d_half][r][local_d]);
            }
        }
    }
}

template <int KV_FORMAT, bool HAS_GATE, bool OUTPUT_FP32>
Sm75Status launch_fa2_d256_typed(
    dim3 grid,
    const half* q,
    const void* k_cache,
    const void* v_cache,
    const int32_t* cu_seqlens_q,
    const int32_t* block_table,
    const int32_t* seq_lens_kv,
    const int32_t* token_vis_lens_opt,
    const half* kv_lut,
    const half* gate_opt,
    void* output,
    float* lse_opt,
    const int32_t* lpt_count,
    const int4* lpt_tiles,
    int32_t batch_size,
    int32_t q_per_seq_fixed,
    int32_t num_qo_heads,
    int32_t num_kv_heads,
    int32_t page_size,
    int32_t max_blocks_per_seq,
    int32_t window_left,
    int32_t is_paged,
    int32_t causal,
    int32_t lse_is_base_e,
    float softmax_scale,
    float output_scale,
    cudaStream_t cu_stream) {
    fa2_d256_paged_prefill_sm75_kernel<KV_FORMAT, HAS_GATE, OUTPUT_FP32>
        <<<grid, kThreads, 0, cu_stream>>>(
            q, k_cache, v_cache, cu_seqlens_q, block_table, seq_lens_kv, token_vis_lens_opt,
            kv_lut, gate_opt, output, lse_opt, lpt_count, lpt_tiles, batch_size, q_per_seq_fixed,
            num_qo_heads, num_kv_heads, page_size, max_blocks_per_seq, window_left, is_paged,
            causal, lse_is_base_e, softmax_scale, output_scale);
    return (cudaGetLastError() == cudaSuccess) ? SM75_OK : SM75_ERR_CUDA;
}

template <int KV_FORMAT>
Sm75Status dispatch_fa2_d256_mode(
    dim3 grid,
    const half* q,
    const void* k_cache,
    const void* v_cache,
    const int32_t* cu_seqlens_q,
    const int32_t* block_table,
    const int32_t* seq_lens_kv,
    const int32_t* token_vis_lens_opt,
    const half* kv_lut,
    const half* gate_opt,
    void* output,
    float* lse_opt,
    const int32_t* lpt_count,
    const int4* lpt_tiles,
    int32_t batch_size,
    int32_t q_per_seq_fixed,
    int32_t num_qo_heads,
    int32_t num_kv_heads,
    int32_t page_size,
    int32_t max_blocks_per_seq,
    int32_t window_left,
    int32_t is_paged,
    int32_t causal,
    int32_t lse_is_base_e,
    int32_t output_is_fp32,
    float softmax_scale,
    float output_scale,
    cudaStream_t cu_stream) {
    if (output_is_fp32 != 0) {
        if (gate_opt != nullptr) {
            return launch_fa2_d256_typed<KV_FORMAT, true, true>(
                grid, q, k_cache, v_cache, cu_seqlens_q, block_table, seq_lens_kv,
                token_vis_lens_opt, kv_lut, gate_opt, output, lse_opt, lpt_count, lpt_tiles,
                batch_size, q_per_seq_fixed, num_qo_heads, num_kv_heads, page_size,
                max_blocks_per_seq, window_left, is_paged, causal, lse_is_base_e, softmax_scale,
                output_scale, cu_stream);
        }
        return launch_fa2_d256_typed<KV_FORMAT, false, true>(
            grid, q, k_cache, v_cache, cu_seqlens_q, block_table, seq_lens_kv, token_vis_lens_opt,
            kv_lut, nullptr, output, lse_opt, lpt_count, lpt_tiles, batch_size, q_per_seq_fixed,
            num_qo_heads, num_kv_heads, page_size, max_blocks_per_seq, window_left, is_paged,
            causal, lse_is_base_e, softmax_scale, output_scale, cu_stream);
    }
    if (gate_opt != nullptr) {
        return launch_fa2_d256_typed<KV_FORMAT, true, false>(
            grid, q, k_cache, v_cache, cu_seqlens_q, block_table, seq_lens_kv, token_vis_lens_opt,
            kv_lut, gate_opt, output, lse_opt, lpt_count, lpt_tiles, batch_size, q_per_seq_fixed,
            num_qo_heads, num_kv_heads, page_size, max_blocks_per_seq, window_left, is_paged,
            causal, lse_is_base_e, softmax_scale, output_scale, cu_stream);
    }
    return launch_fa2_d256_typed<KV_FORMAT, false, false>(
        grid, q, k_cache, v_cache, cu_seqlens_q, block_table, seq_lens_kv, token_vis_lens_opt,
        kv_lut, nullptr, output, lse_opt, lpt_count, lpt_tiles, batch_size, q_per_seq_fixed,
        num_qo_heads, num_kv_heads, page_size, max_blocks_per_seq, window_left, is_paged, causal,
        lse_is_base_e, softmax_scale, output_scale, cu_stream);
}

Sm75Status fa2_d256_paged_prefill_impl(
    const void*    q,
    const void*    k_cache,
    const void*    v_cache,
    const int32_t* cu_seqlens_q,
    const int32_t* block_table,
    const int32_t* seq_lens_kv,
    const int32_t* token_vis_lens_opt,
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
    Sm75Stream     stream) {
    if (batch_size < 0 || num_qo_tokens < 0 || num_qo_heads <= 0 || num_kv_heads <= 0 ||
        (num_qo_heads % num_kv_heads) != 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (kv_dtype != SM75_QSA_KV_FP16 && kv_dtype != SM75_QSA_KV_FP8) {
        return SM75_ERR_UNSUPPORTED;
    }
    if (batch_size == 0 || num_qo_tokens == 0) {
        return SM75_OK;
    }
    if (q == nullptr || k_cache == nullptr || v_cache == nullptr || output == nullptr) {
        return SM75_ERR_INVALID_ARG;
    }

    const int32_t is_paged = (block_table != nullptr) ? 1 : 0;
    if (is_paged) {
        if (seq_lens_kv == nullptr || page_size <= 0 || max_blocks_per_seq <= 0) {
            return SM75_ERR_INVALID_ARG;
        }
    }
    if (cu_seqlens_q == nullptr && (num_qo_tokens % batch_size) != 0) {
        return SM75_ERR_INVALID_ARG;
    }

    const float eff_softmax_scale =
        (softmax_scale > 0.0f) ? softmax_scale : (1.0f / sqrtf(static_cast<float>(kHeadDim)));
    const float eff_output_scale = (output_scale > 0.0f) ? output_scale : 1.0f;
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);

    int32_t q_per_seq_fixed = 0;
    const int32_t* lpt_count = nullptr;
    const int4* lpt_tiles = nullptr;
    dim3 grid(1u, 1u, 1u);

    if (cu_seqlens_q == nullptr) {
        q_per_seq_fixed = num_qo_tokens / batch_size;
        const int32_t nqb = (q_per_seq_fixed + kBM - 1) / kBM;
        grid = dim3(
            static_cast<unsigned int>(num_qo_heads * batch_size),
            static_cast<unsigned int>(nqb),
            1u);
    } else if (batch_size == 1) {
        const int32_t nqb = (num_qo_tokens + kBM - 1) / kBM;
        grid = dim3(
            static_cast<unsigned int>(num_qo_heads),
            static_cast<unsigned int>(nqb),
            1u);
    } else {
        const int32_t max_tiles = (num_qo_tokens + kBM - 1) / kBM + batch_size;
        const size_t needed_ws = 16u + static_cast<size_t>(max_tiles) * sizeof(int4);
        if (workspace != nullptr && workspace_bytes >= needed_ws) {
            int32_t* d_cnt = static_cast<int32_t*>(workspace);
            int4* d_tiles = reinterpret_cast<int4*>(static_cast<uint8_t*>(workspace) + 16);
            fa2_d256_build_lpt_tiles_kernel<<<1, 128, 0, cu_stream>>>(
                cu_seqlens_q,
                seq_lens_kv,
                token_vis_lens_opt,
                d_cnt,
                d_tiles,
                batch_size,
                max_tiles,
                is_paged,
                causal,
                window_left);
            if (cudaGetLastError() != cudaSuccess) {
                return SM75_ERR_CUDA;
            }
            lpt_count = d_cnt;
            lpt_tiles = d_tiles;
        }
        grid = dim3(
            static_cast<unsigned int>(num_qo_heads),
            static_cast<unsigned int>(max_tiles),
            1u);
    }

    if (kv_dtype == SM75_QSA_KV_FP16) {
        return dispatch_fa2_d256_mode<0>(
            grid,
            static_cast<const half*>(q),
            k_cache,
            v_cache,
            cu_seqlens_q,
            block_table,
            seq_lens_kv,
            token_vis_lens_opt,
            static_cast<const half*>(kv_lut),
            static_cast<const half*>(gate_opt),
            output,
            lse_opt,
            lpt_count,
            lpt_tiles,
            batch_size,
            q_per_seq_fixed,
            num_qo_heads,
            num_kv_heads,
            page_size,
            max_blocks_per_seq,
            window_left,
            is_paged,
            causal,
            lse_is_base_e,
            output_is_fp32,
            eff_softmax_scale,
            eff_output_scale,
            cu_stream);
    }
    return dispatch_fa2_d256_mode<1>(
        grid,
        static_cast<const half*>(q),
        k_cache,
        v_cache,
        cu_seqlens_q,
        block_table,
        seq_lens_kv,
        token_vis_lens_opt,
        static_cast<const half*>(kv_lut),
        static_cast<const half*>(gate_opt),
        output,
        lse_opt,
        lpt_count,
        lpt_tiles,
        batch_size,
        q_per_seq_fixed,
        num_qo_heads,
        num_kv_heads,
        page_size,
        max_blocks_per_seq,
        window_left,
        is_paged,
        causal,
        lse_is_base_e,
        output_is_fp32,
        eff_softmax_scale,
        eff_output_scale,
        cu_stream);
}

}  // namespace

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
    Sm75Stream     stream) {
    return fa2_d256_paged_prefill_impl(
        q, k_cache, v_cache, cu_seqlens_q, block_table, seq_lens_kv, nullptr, kv_lut, gate_opt,
        output, lse_opt, workspace, workspace_bytes, batch_size, num_qo_tokens, num_qo_heads,
        num_kv_heads, page_size, max_blocks_per_seq, window_left, kv_dtype, causal, lse_is_base_e,
        output_is_fp32, softmax_scale, output_scale, stream);
}

// Companion C-ABI entry for DCP=2/4 prefill: writes exact per-token per-head natural-log LSE
// (m + log(l)) in FP32 [num_qo_tokens, num_qo_heads] with optional per-token DCP visibility lens.
extern "C" Sm75Status sm75_fa2_d256_paged_prefill_lse_fp16(
    const void*    q,
    const void*    k_cache,
    const void*    v_cache,
    const int32_t* cu_seqlens_q,
    const int32_t* block_table,
    const int32_t* seq_lens_kv,
    const int32_t* token_vis_lens_opt,
    const void*    kv_lut,
    const void*    gate_opt,
    void*          output,
    float*         d_out_lse_fp32,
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
    int32_t        output_is_fp32,
    float          softmax_scale,
    float          output_scale,
    Sm75Stream     stream) {
    if (batch_size > 0 && num_qo_tokens > 0 && d_out_lse_fp32 == nullptr) {
        return SM75_ERR_INVALID_ARG;
    }
    return fa2_d256_paged_prefill_impl(
        q, k_cache, v_cache, cu_seqlens_q, block_table, seq_lens_kv, token_vis_lens_opt, kv_lut,
        gate_opt, output, d_out_lse_fp32, workspace, workspace_bytes, batch_size, num_qo_tokens,
        num_qo_heads, num_kv_heads, page_size, max_blocks_per_seq, window_left, kv_dtype, causal,
        1 /* lse_is_base_e: natural-log m + log(l) */, output_is_fp32, softmax_scale, output_scale,
        stream);
}
