// SPDX-License-Identifier: Apache-2.0
// Pure C-ABI SM75 QSA10 Reverse-Latest-32K 130-TOPS INT8 IMMA Indexer + Top-512:
//   - sm75_qsa_indexer_rev32k_int8_soa_sm75 (shares sm75_qsa_indexer_rev32k_workspace_bytes)
//
// Page-Local SoA Pool-2 ([k_q[page][128] | k_scale[page]] = page*132 B, page%4==0):
//   - 256T (4 warps_M x 2 warps_N), TQ=16 (64 Q rows), TK=64 K blocks, full D=128 single phase.
//   - On-the-fly Q warp quant folding q_scale into s_w_eff[row] = head_weight * q_scale * eff_scale.
//   - 0-bank-conflict XOR swizzle `((k16 ^ (r & 7)) << 2) | t` on s_q[64][32] & s_k[2][64][32]
//     -> SMEM = 26,112 B (25.50 KiB <= 28 KiB), Carveout=100 -> 2 CTAs/SM, 1 __syncthreads()/64 K.
//   - 8 unrolled mma.sync.aligned.m8n8k16.row.col.satfinite.s32.s8.s8.s32, shfl_xor(4)+(8) 4-head
//     ReLU sum, 4096-blk L2 K-strip (528 KiB), shared select_topk512_hist11_smem (8 KiB SMEM),
//     and bit-consistent __dp4a OverflowRecompute.
//
// SM75 Hard Invariants: sm_75 only, STRICT_IEEE_SOURCES safe, 0 B LMEM + 0 B STACK, pure LF.

#include "sm75_aot.h"

#include <atomic>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

namespace {

constexpr int kIdxThreads = 256;
constexpr int kSelectThreads = 256;
constexpr int kSelectWarps = 8;
constexpr int kTileQ = 16;
constexpr int kTileK = 64;
constexpr int kIdxDim = 128;
constexpr int kIdxHeads = 4;
constexpr int kPool2BlockBytes = 132;
constexpr int kL2StripKTiles = 64;   // 64 * 64 = 4,096 blocks = 528 KiB << 3 MiB T10 L2
constexpr int kTopK = 512;
constexpr int kWInit = 8192;
constexpr int kSbBlocks = 16384;
constexpr int kCandMax = 2048;
constexpr int kMergeCap = kTopK + kCandMax;
constexpr int kHistBins = 2048;
constexpr int kPivotBufCap = 1024;
constexpr int kTargetCtas = 112;
constexpr int kOvfMaxGrid = 224;
constexpr float kMinQuantAmax = 1e-30f;
constexpr float kMaxFiniteF32 = 3.402823466e+38f;

struct __align__(8) CandPair { float score; int32_t blk; };
static_assert(sizeof(CandPair) == 8, "CandPair must be 8 B");

struct __align__(32) Rev32kInt8Smem {
    uint32_t s_q[64][32];          //  8,192 B
    uint32_t s_k[2][64][32];       // 16,384 B
    float s_k_scale[2][64];        //    512 B
    int32_t s_k_page[2][64];       //    512 B
    uint8_t s_k_off[2][64];        //    128 B
    float s_w_eff[64];             //    256 B
    float s_thresh[16];            //     64 B
    int32_t s_vis[16];             //     64 B
};
static_assert(sizeof(Rev32kInt8Smem) == 26112 && sizeof(Rev32kInt8Smem) <= 28 * 1024,
              "Rev32kInt8Smem must be 26,112 B <= 28 KiB (2 CTAs/SM at 64 KiB carveout)");

struct Rev32kWorkspaceLayout {
    uint64_t total_bytes, kept_off, thresh_off, cand_cnt_off, ovf_rows_off, ovf_cnt_off;
    int32_t init_stride;
};

__host__ __forceinline__ bool is_aligned_16(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
}
__host__ __forceinline__ uint64_t align_up_256(uint64_t v) { return (v + 255ull) & ~255ull; }

__host__ __forceinline__ Rev32kWorkspaceLayout compute_workspace_layout(
    int32_t max_row_chunk, int32_t max_vis_blocks) {
    Rev32kWorkspaceLayout lay = {};
    if (max_row_chunk <= 0 || max_vis_blocks <= kTopK) return lay;
    const int32_t w_cap = (max_vis_blocks < kWInit) ? max_vis_blocks : kWInit;
    lay.init_stride = (w_cap + 7) & ~7;
    const uint64_t rows = static_cast<uint64_t>(max_row_chunk);
    const uint64_t init_bytes = align_up_256(rows * static_cast<uint64_t>(lay.init_stride) * 4ull);
    if (max_vis_blocks <= kWInit) { lay.total_bytes = init_bytes; return lay; }
    const uint64_t cand_bytes = align_up_256(rows * static_cast<uint64_t>(kCandMax) * sizeof(CandPair));
    uint64_t off = (init_bytes > cand_bytes) ? init_bytes : cand_bytes;
    lay.kept_off = off;     off += align_up_256(rows * static_cast<uint64_t>(kTopK) * sizeof(CandPair));
    lay.thresh_off = off;   off += align_up_256(rows * sizeof(float));
    lay.cand_cnt_off = off; off += align_up_256(rows * sizeof(uint32_t));
    lay.ovf_rows_off = off; off += align_up_256(rows * sizeof(int32_t));
    lay.ovf_cnt_off = off;  off += 256ull;
    lay.total_bytes = off;
    return lay;
}

__host__ __device__ __forceinline__ int32_t compute_vis_blocks(
    int32_t seq_start_pos, int32_t row_start_offset, int32_t r, int32_t max_vis_blocks) {
    const int64_t pos_p1 = static_cast<int64_t>(seq_start_pos) +
                           static_cast<int64_t>(row_start_offset) + static_cast<int64_t>(r) + 1LL;
    if (pos_p1 <= 0LL) return 0;
    const int64_t vis64 = pos_p1 >> 2, cap64 = static_cast<int64_t>(max_vis_blocks);
    return static_cast<int32_t>((vis64 < cap64) ? vis64 : cap64);
}

__device__ __forceinline__ __half2 u32_to_h2(uint32_t u) {
    __half2_raw raw;
    raw.x = static_cast<unsigned short>(u & 0xFFFFu);
    raw.y = static_cast<unsigned short>(u >> 16);
    return __half2(raw);
}
__device__ __forceinline__ float sanitize_finite_f32(float v) {
    const uint32_t bits = __float_as_uint(v);
    if ((bits & 0x7f800000u) != 0x7f800000u) return v;
    if ((bits & 0x007fffffu) != 0u) return 0.0f;
    return (bits & 0x80000000u) ? -65504.0f : 65504.0f;
}
__device__ __forceinline__ float sanitize_nonneg_score(float v) {
    return (v > 0.0f) ? fminf(v, kMaxFiniteF32) : 0.0f;
}
__device__ __forceinline__ int8_t quantize_f32_to_s8(float v, float inv_scale) {
    int32_t q = __float2int_rn(v * inv_scale);
    return static_cast<int8_t>(q > 127 ? 127 : (q < -127 ? -127 : q));
}
__device__ __forceinline__ uint32_t pack_s8x4(int8_t q0, int8_t q1, int8_t q2, int8_t q3) {
    return (static_cast<uint32_t>(static_cast<uint8_t>(q0)) << 0) |
           (static_cast<uint32_t>(static_cast<uint8_t>(q1)) << 8) |
           (static_cast<uint32_t>(static_cast<uint8_t>(q2)) << 16) |
           (static_cast<uint32_t>(static_cast<uint8_t>(q3)) << 24);
}
__device__ __forceinline__ float warp_reduce_max_f32(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return v;
}
__device__ __forceinline__ float safe_fp32_midpoint(float lo, float hi, int iter) {
    const uint32_t lo_u = __float_as_uint(lo), hi_u = __float_as_uint(hi);
    if (iter < 24) {
        const float mid = 0.5f * lo + 0.5f * hi;
        if (mid > lo && mid < hi) return mid;
    }
    return __uint_as_float(lo_u + ((hi_u - lo_u) >> 1));
}
__device__ __forceinline__ void mma_m8n8k16_s8_s32(int32_t& d0, int32_t& d1, uint32_t a0, uint32_t b0) {
    asm volatile(
        "mma.sync.aligned.m8n8k16.row.col.satfinite.s32.s8.s8.s32 "
        "{%0, %1}, {%2}, {%3}, {%0, %1};\n"
        : "+r"(d0), "+r"(d1) : "r"(a0), "r"(b0));
}

// Warp-collective Q[q_row, 0..127] FP16 -> symmetric INT8 (packed u32/lane) + q_scale.
__device__ __forceinline__ uint32_t warp_quant_q128_row(
    const uint2* __restrict__ q_idx_u2, int64_t q_row, int lane, float& out_q_scale) {
    const uint2 raw = __ldg(q_idx_u2 + q_row * 32 + lane);
    const float2 p0 = __half22float2(u32_to_h2(raw.x));
    const float2 p1 = __half22float2(u32_to_h2(raw.y));
    const float v0 = sanitize_finite_f32(p0.x), v1 = sanitize_finite_f32(p0.y);
    const float v2 = sanitize_finite_f32(p1.x), v3 = sanitize_finite_f32(p1.y);
    const float amax = warp_reduce_max_f32(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
    const bool valid = (amax > kMinQuantAmax) && isfinite(amax);
    out_q_scale = valid ? (amax / 127.0f) : 0.0f;
    const float inv = valid ? (127.0f / amax) : 0.0f;
    return pack_s8x4(
        quantize_f32_to_s8(v0, inv), quantize_f32_to_s8(v1, inv),
        quantize_f32_to_s8(v2, inv), quantize_f32_to_s8(v3, inv));
}

__device__ __forceinline__ uint32_t block_reduce_sum_u32_256(
    uint32_t v, uint32_t* s_warp, int warp, int lane) {
    v += __shfl_xor_sync(0xffffffffu, v, 16); v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);  v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    if (lane == 0) s_warp[warp] = v;
    __syncthreads();
    if (warp == 0) {
        uint32_t w = (lane < kSelectWarps) ? s_warp[lane] : 0u;
        w += __shfl_xor_sync(0xffffffffu, w, 4); w += __shfl_xor_sync(0xffffffffu, w, 2);
        w += __shfl_xor_sync(0xffffffffu, w, 1);
        if (lane == 0) s_warp[kSelectWarps] = w;
    }
    __syncthreads();
    return s_warp[kSelectWarps];
}
__device__ __forceinline__ float block_reduce_min_f32_256(
    float v, float* s_warp, int warp, int lane) {
    v = fminf(v, __shfl_xor_sync(0xffffffffu, v, 16)); v = fminf(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = fminf(v, __shfl_xor_sync(0xffffffffu, v, 4));  v = fminf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fminf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    if (lane == 0) s_warp[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float w = (lane < kSelectWarps) ? s_warp[lane] : kMaxFiniteF32;
        w = fminf(w, __shfl_xor_sync(0xffffffffu, w, 4));
        w = fminf(w, __shfl_xor_sync(0xffffffffu, w, 2));
        w = fminf(w, __shfl_xor_sync(0xffffffffu, w, 1));
        if (lane == 0) s_warp[kSelectWarps] = w;
    }
    __syncthreads();
    return s_warp[kSelectWarps];
}
__device__ __forceinline__ float block_reduce_max_f32_256(
    float v, float* s_warp, int warp, int lane) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16)); v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));  v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    if (lane == 0) s_warp[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float w = (lane < kSelectWarps) ? s_warp[lane] : 0.0f;
        w = fmaxf(w, __shfl_xor_sync(0xffffffffu, w, 4));
        w = fmaxf(w, __shfl_xor_sync(0xffffffffu, w, 2));
        w = fmaxf(w, __shfl_xor_sync(0xffffffffu, w, 1));
        if (lane == 0) s_warp[kSelectWarps] = w;
    }
    __syncthreads();
    return s_warp[kSelectWarps];
}
__device__ __forceinline__ uint32_t block_inclusive_scan_u32_256(
    uint32_t val, uint32_t* s_warp, int warp, int lane) {
    uint32_t x = val;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t n = __shfl_up_sync(0xffffffffu, x, off);
        if (lane >= off) x += n;
    }
    if (lane == 31) s_warp[warp] = x;
    __syncthreads();
    if (warp == 0) {
        uint32_t w = (lane < kSelectWarps) ? s_warp[lane] : 0u;
#pragma unroll
        for (int off = 1; off < kSelectWarps; off <<= 1) {
            const uint32_t n = __shfl_up_sync(0xffffffffu, w, off);
            if (lane >= off) w += n;
        }
        if (lane < kSelectWarps) s_warp[lane] = w;
    }
    __syncthreads();
    return x + ((warp > 0) ? s_warp[warp - 1] : 0u);
}
__device__ __forceinline__ void bitonic_sort_512_asc(int32_t* sh_blk, int tid) {
    for (int k = 2; k <= kTopK; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int low_mask = j - 1;
            const int lo = ((tid & ~low_mask) << 1) | (tid & low_mask);
            const int hi = lo | j;
            const bool asc = ((lo & k) == 0);
            const int32_t a = sh_blk[lo], b = sh_blk[hi];
            if (asc ? (a > b) : (a < b)) { sh_blk[lo] = b; sh_blk[hi] = a; }
            __syncthreads();
        }
    }
}

__device__ __forceinline__ void load_resident_q_and_weights_int8(
    Rev32kInt8Smem& smem, const uint2* __restrict__ q_idx_u2,
    const float* __restrict__ head_weights_fp32,
    int32_t row_start_offset, int32_t q_base, int32_t q_cnt,
    float eff_scale, int warp, int lane) {
    const int k16 = lane >> 2, t = lane & 3, valid_rows = q_cnt * kIdxHeads;
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        const int r = warp + s * 8;
        const int sc_col = ((k16 ^ (r & 7)) << 2) | t;
        if (r < valid_rows) {
            const int64_t q_row = static_cast<int64_t>(row_start_offset + q_base) * kIdxHeads + r;
            float q_scale = 0.0f;
            smem.s_q[r][sc_col] = warp_quant_q128_row(q_idx_u2, q_row, lane, q_scale);
            if (lane == 0) {
                const float hw = (head_weights_fp32 != nullptr)
                                     ? __ldg(head_weights_fp32 + q_row)
                                     : 1.0f;
                smem.s_w_eff[r] = hw * q_scale * eff_scale;
            }
        } else {
            smem.s_q[r][sc_col] = 0u;
            if (lane == 0) smem.s_w_eff[r] = 0.0f;
        }
    }
}

__device__ __forceinline__ void resolve_ktile_pages_int8(
    Rev32kInt8Smem& smem, int buf, int32_t global_k_base, int32_t k_limit,
    const int32_t* __restrict__ block_table, int32_t comp_page_size,
    int32_t max_blocks_per_seq, int tid) {
    if (tid < 64) {
        const int32_t blk = global_k_base + tid;
        int32_t pp = -1;
        uint8_t po = 0u;
        if (blk >= 0 && blk < k_limit) {
            const int32_t lp = blk / comp_page_size;
            po = static_cast<uint8_t>(blk - lp * comp_page_size);
            if (block_table == nullptr) pp = lp;
            else if (max_blocks_per_seq <= 0 || lp < max_blocks_per_seq) pp = __ldg(block_table + lp);
        }
        smem.s_k_page[buf][tid] = pp;
        smem.s_k_off[buf][tid] = po;
    }
}

__device__ __forceinline__ uint4 fetch_k_u4_soa(
    const Rev32kInt8Smem& smem, int buf, const uint8_t* __restrict__ comp_k_bytes,
    int64_t page_bytes, int k_r, int k_c16) {
    const int32_t pp = smem.s_k_page[buf][k_r];
    if (pp < 0) return make_uint4(0u, 0u, 0u, 0u);
    const int64_t po = static_cast<int64_t>(smem.s_k_off[buf][k_r]);
    return __ldg(reinterpret_cast<const uint4*>(
                     comp_k_bytes + static_cast<int64_t>(pp) * page_bytes + po * kIdxDim) + k_c16);
}
__device__ __forceinline__ float fetch_k_scale_soa(
    const Rev32kInt8Smem& smem, int buf, const uint8_t* __restrict__ comp_k_bytes,
    int64_t page_bytes, int64_t scale_off_bytes, int k_r) {
    const int32_t pp = smem.s_k_page[buf][k_r];
    if (pp < 0) return 0.0f;
    const int64_t po = static_cast<int64_t>(smem.s_k_off[buf][k_r]);
    return __ldg(reinterpret_cast<const float*>(
                     comp_k_bytes + static_cast<int64_t>(pp) * page_bytes + scale_off_bytes) + po);
}

__device__ __forceinline__ void preload_ktile0_and_resolve1(
    Rev32kInt8Smem& smem, const uint8_t* __restrict__ comp_k_bytes,
    const int32_t* __restrict__ block_table, int32_t comp_page_size, int32_t max_blocks_per_seq,
    int64_t page_bytes, int64_t scale_off_bytes, int32_t k_base1, int32_t k_limit,
    bool has_tile1, int tid, int k_r0_ld, int k_r1_ld, int k_c16_ld, int k_sc_ld) {
    *reinterpret_cast<uint4*>(&smem.s_k[0][k_r0_ld][k_sc_ld]) =
        fetch_k_u4_soa(smem, 0, comp_k_bytes, page_bytes, k_r0_ld, k_c16_ld);
    *reinterpret_cast<uint4*>(&smem.s_k[0][k_r1_ld][k_sc_ld]) =
        fetch_k_u4_soa(smem, 0, comp_k_bytes, page_bytes, k_r1_ld, k_c16_ld);
    if (tid < 64) {
        smem.s_k_scale[0][tid] =
            fetch_k_scale_soa(smem, 0, comp_k_bytes, page_bytes, scale_off_bytes, tid);
    }
    if (has_tile1) {
        resolve_ktile_pages_int8(
            smem, 1, k_base1, k_limit, block_table, comp_page_size, max_blocks_per_seq, tid);
    }
    __syncthreads();
}

// Single-phase full-D=128 double-buffered 130-TOPS IMMA + ReLU + 4-head shuffle sum.
// Overlaps 2 LDG.E.128/thd + next+2 page resolve with 64 mma.m8n8k16.s8 (1 __syncthreads()/64 K).
__device__ __forceinline__ void imma_ktile_4head_scores_db(
    Rev32kInt8Smem& smem, const uint8_t* __restrict__ comp_k_bytes,
    const int32_t* __restrict__ block_table, int32_t comp_page_size, int32_t max_blocks_per_seq,
    int64_t page_bytes, int64_t scale_off_bytes, float (&acc)[4][4], bool warp_q_active,
    int m_base_w, int n_base_w, int g, int t, float w_lo, float w_hi, int tid,
    int k_r0_ld, int k_r1_ld, int k_c16_ld, int k_sc_ld, int& cur_kb,
    bool has_next_kt, bool has_next2_kt, int32_t next2_global_k_base, int32_t k_limit) {
    const int nxt_kb = cur_kb ^ 1;
    uint4 kv_pref0 = make_uint4(0u, 0u, 0u, 0u), kv_pref1 = make_uint4(0u, 0u, 0u, 0u);
    float ks_pref = 0.0f;

    if (has_next_kt) {
        kv_pref0 = fetch_k_u4_soa(smem, nxt_kb, comp_k_bytes, page_bytes, k_r0_ld, k_c16_ld);
        kv_pref1 = fetch_k_u4_soa(smem, nxt_kb, comp_k_bytes, page_bytes, k_r1_ld, k_c16_ld);
        if (tid < 64) {
            ks_pref = fetch_k_scale_soa(smem, nxt_kb, comp_k_bytes, page_bytes, scale_off_bytes, tid);
        }
    }
    if (has_next2_kt) {
        resolve_ktile_pages_int8(
            smem, cur_kb, next2_global_k_base, k_limit,
            block_table, comp_page_size, max_blocks_per_seq, tid);
    }

    int32_t i_acc[2][4][2];
#pragma unroll
    for (int wm = 0; wm < 2; ++wm) {
#pragma unroll
        for (int wn = 0; wn < 4; ++wn) { i_acc[wm][wn][0] = 0; i_acc[wm][wn][1] = 0; }
    }
    if (warp_q_active) {
#pragma unroll
        for (int k16 = 0; k16 < 8; ++k16) {
            const int sc_col = ((k16 ^ g) << 2) | t;
            const uint32_t a0 = smem.s_q[m_base_w + 0 + g][sc_col];
            const uint32_t a1 = smem.s_q[m_base_w + 8 + g][sc_col];
#pragma unroll
            for (int wn = 0; wn < 4; ++wn) {
                const uint32_t b0 = smem.s_k[cur_kb][n_base_w + wn * 8 + g][sc_col];
                mma_m8n8k16_s8_s32(i_acc[0][wn][0], i_acc[0][wn][1], a0, b0);
                mma_m8n8k16_s8_s32(i_acc[1][wn][0], i_acc[1][wn][1], a1, b0);
            }
        }
    }

#pragma unroll
    for (int wn = 0; wn < 4; ++wn) {
        const int c0 = n_base_w + wn * 8 + (t << 1);
        const float ks0 = smem.s_k_scale[cur_kb][c0], ks1 = smem.s_k_scale[cur_kb][c0 + 1];
        float v0 = fmaxf(static_cast<float>(i_acc[0][wn][0]), 0.0f) * ks0 * w_lo;
        float v1 = fmaxf(static_cast<float>(i_acc[0][wn][1]), 0.0f) * ks1 * w_lo;
        float v2 = fmaxf(static_cast<float>(i_acc[1][wn][0]), 0.0f) * ks0 * w_hi;
        float v3 = fmaxf(static_cast<float>(i_acc[1][wn][1]), 0.0f) * ks1 * w_hi;
        v0 += __shfl_xor_sync(0xffffffffu, v0, 4); v0 += __shfl_xor_sync(0xffffffffu, v0, 8);
        v1 += __shfl_xor_sync(0xffffffffu, v1, 4); v1 += __shfl_xor_sync(0xffffffffu, v1, 8);
        v2 += __shfl_xor_sync(0xffffffffu, v2, 4); v2 += __shfl_xor_sync(0xffffffffu, v2, 8);
        v3 += __shfl_xor_sync(0xffffffffu, v3, 4); v3 += __shfl_xor_sync(0xffffffffu, v3, 8);
        acc[wn][0] = sanitize_nonneg_score(v0); acc[wn][1] = sanitize_nonneg_score(v1);
        acc[wn][2] = sanitize_nonneg_score(v2); acc[wn][3] = sanitize_nonneg_score(v3);
    }

    if (has_next_kt) {
        *reinterpret_cast<uint4*>(&smem.s_k[nxt_kb][k_r0_ld][k_sc_ld]) = kv_pref0;
        *reinterpret_cast<uint4*>(&smem.s_k[nxt_kb][k_r1_ld][k_sc_ld]) = kv_pref1;
        if (tid < 64) smem.s_k_scale[nxt_kb][tid] = ks_pref;
        __syncthreads();
        cur_kb = nxt_kb;
    }
}

template <bool USE_LDG>
__device__ __forceinline__ void find_fp32_midpoint_threshold(
    const float* scores, int32_t n, uint32_t target_k, float init_lo, float init_hi, int max_iters,
    uint32_t* s_warp_u32, float* s_warp_f32, int tid, int warp, int lane,
    bool& exact_gt_only, float& strict_cut, float& tau) {
    float lo = init_lo, hi = init_hi;
    exact_gt_only = false; strict_cut = 0.0f; tau = lo;
    bool resolved = (lo == hi);
    for (int iter = 0; !resolved && iter < max_iters; ++iter) {
        if (__float_as_uint(hi) <= __float_as_uint(lo) + 1u) break;
        const float mid = safe_fp32_midpoint(lo, hi, iter);
        uint32_t c_gt = 0u, c_eq = 0u;
        float t_min_gt = hi, t_max_lt = lo;
        for (int32_t i = tid; i < n; i += kSelectThreads) {
            const float sc = USE_LDG ? __ldg(scores + i) : scores[i];
            if (sc > mid) { ++c_gt; t_min_gt = fminf(t_min_gt, sc); }
            else if (sc == mid) { ++c_eq; }
            else { t_max_lt = fmaxf(t_max_lt, sc); }
        }
        const uint32_t tot_gt = block_reduce_sum_u32_256(c_gt, s_warp_u32, warp, lane);
        const uint32_t tot_eq = block_reduce_sum_u32_256(c_eq, s_warp_u32, warp, lane);
        if (tot_gt == target_k) {
            exact_gt_only = true; strict_cut = mid;
            tau = block_reduce_min_f32_256(t_min_gt, s_warp_f32, warp, lane); resolved = true;
        } else if (tot_gt < target_k && tot_gt + tot_eq >= target_k) {
            tau = mid; resolved = true;
        } else if (tot_gt > target_k) {
            lo = block_reduce_min_f32_256(t_min_gt, s_warp_f32, warp, lane);
            if (lo == hi) { tau = hi; resolved = true; }
        } else {
            hi = block_reduce_max_f32_256(t_max_lt, s_warp_f32, warp, lane);
            if (lo == hi) { tau = lo; resolved = true; }
        }
    }
    if (!resolved) {
        if (__float_as_uint(hi) > __float_as_uint(lo)) {
            uint32_t c_ge_hi = 0u;
            for (int32_t i = tid; i < n; i += kSelectThreads) {
                if ((USE_LDG ? __ldg(scores + i) : scores[i]) >= hi) ++c_ge_hi;
            }
            tau = (block_reduce_sum_u32_256(c_ge_hi, s_warp_u32, warp, lane) >= target_k) ? hi : lo;
        } else {
            tau = lo;
        }
    }
}

struct Hist11AccumOp {
    uint32_t* s_hist;
    __device__ __forceinline__ void operator()(float sc, int32_t) {
        atomicAdd(&s_hist[__float_as_uint(sc) >> 20], 1u);
    }
};
struct EmitGeBinOp {
    uint32_t pivot_bin; uint32_t* s_wp; float* s_sc; int32_t* s_blk;
    __device__ __forceinline__ void operator()(float sc, int32_t blk) {
        if ((__float_as_uint(sc) >> 20) >= pivot_bin) {
            const uint32_t wp = atomicAdd(s_wp, 1u);
            if (wp < static_cast<uint32_t>(kTopK)) { s_sc[wp] = sc; s_blk[wp] = blk; }
        }
    }
};
struct SplitPivotBinOp {
    uint32_t pivot_bin; uint32_t *s_wp, *s_ap; float *s_sc, *p_sc; int32_t *s_blk, *p_blk;
    __device__ __forceinline__ void operator()(float sc, int32_t blk) {
        const uint32_t bin = __float_as_uint(sc) >> 20;
        if (bin > pivot_bin) {
            const uint32_t wp = atomicAdd(s_wp, 1u);
            if (wp < static_cast<uint32_t>(kTopK)) { s_sc[wp] = sc; s_blk[wp] = blk; }
        } else if (bin == pivot_bin) {
            const uint32_t cp = atomicAdd(s_ap, 1u);
            if (cp < static_cast<uint32_t>(kPivotBufCap)) { p_sc[cp] = sc; p_blk[cp] = blk; }
        }
    }
};
struct MidpointBinCountOp {
    uint32_t pivot_bin; float mid, t_min_gt, t_max_lt; uint32_t c_gt, c_eq;
    __device__ __forceinline__ void operator()(float sc, int32_t) {
        if ((__float_as_uint(sc) >> 20) == pivot_bin) {
            if (sc > mid) { ++c_gt; t_min_gt = fminf(t_min_gt, sc); }
            else if (sc == mid) { ++c_eq; }
            else { t_max_lt = fmaxf(t_max_lt, sc); }
        }
    }
};
struct CountGeHiBinOp {
    uint32_t pivot_bin; float hi; uint32_t c_ge_hi;
    __device__ __forceinline__ void operator()(float sc, int32_t) {
        if ((__float_as_uint(sc) >> 20) == pivot_bin && sc >= hi) ++c_ge_hi;
    }
};
struct EmitCutOrTieOp {
    float cut, tau; bool exact_gt_only; uint32_t *s_wp, *s_ap;
    float* s_sc; int32_t *s_blk, *tie_blk;
    __device__ __forceinline__ void operator()(float sc, int32_t blk) {
        if (sc > cut) {
            const uint32_t wp = atomicAdd(s_wp, 1u);
            if (wp < static_cast<uint32_t>(kTopK)) { s_sc[wp] = sc; s_blk[wp] = blk; }
        } else if (!exact_gt_only && sc == tau) {
            const uint32_t tp = atomicAdd(s_ap, 1u);
            if (tp < static_cast<uint32_t>(kTopK)) tie_blk[tp] = blk;
        }
    }
};

template <typename ItemStream>
__device__ __forceinline__ void select_topk512_hist11_smem(
    const ItemStream& stream, uint32_t* s_hist, float* s_out_sc, int32_t* s_out_blk,
    uint32_t* s_warp_u32, float* s_warp_f32, uint32_t& s_pivot_bin, uint32_t& s_greater_cnt,
    uint32_t& s_write_pos, uint32_t& s_aux_pos, int tid, int warp, int lane) {
    const uint32_t k_u = static_cast<uint32_t>(kTopK);
#pragma unroll
    for (int b = tid; b < kHistBins; b += kSelectThreads) s_hist[b] = 0u;
    if (tid == 0) { s_pivot_bin = 0u; s_greater_cnt = 0u; s_write_pos = 0u; s_aux_pos = 0u; }
    __syncthreads();

    Hist11AccumOp hist_op{s_hist};
    stream.for_each(hist_op);
    __syncthreads();

    uint32_t chunk_sum = 0u;
    const int b_start = (255 - tid) * 8;
#pragma unroll
    for (int k = 7; k >= 0; --k) chunk_sum += s_hist[b_start + k];
    const uint32_t inc = block_inclusive_scan_u32_256(chunk_sum, s_warp_u32, warp, lane);
    const uint32_t excl = inc - chunk_sum;
    if (excl < k_u && inc >= k_u) {
        uint32_t acc = excl;
        for (int k = 7; k >= 0; --k) {
            const uint32_t c = s_hist[b_start + k];
            if (acc + c >= k_u) {
                s_pivot_bin = static_cast<uint32_t>(b_start + k); s_greater_cnt = acc; break;
            }
            acc += c;
        }
    }
    __syncthreads();

    const uint32_t pivot_bin = s_pivot_bin, pivot_cnt = s_hist[pivot_bin];
    const uint32_t rem = k_u - s_greater_cnt;
    __syncthreads();

    if (rem == pivot_cnt) {
        EmitGeBinOp emit_op{pivot_bin, &s_write_pos, s_out_sc, s_out_blk};
        stream.for_each(emit_op);
        __syncthreads();
    } else if (pivot_cnt <= static_cast<uint32_t>(kPivotBufCap)) {
        float* piv_sc = reinterpret_cast<float*>(s_hist);
        int32_t* piv_blk = reinterpret_cast<int32_t*>(s_hist + kPivotBufCap);
        SplitPivotBinOp split_op{pivot_bin, &s_write_pos, &s_aux_pos, s_out_sc, piv_sc, s_out_blk, piv_blk};
        stream.for_each(split_op);
        __syncthreads();

        const int32_t n_piv = static_cast<int32_t>(
            (s_aux_pos < static_cast<uint32_t>(kPivotBufCap)) ? s_aux_pos : static_cast<uint32_t>(kPivotBufCap));
        float lmin = kMaxFiniteF32, lmax = 0.0f;
        for (int32_t i = tid; i < n_piv; i += kSelectThreads) {
            lmin = fminf(lmin, piv_sc[i]); lmax = fmaxf(lmax, piv_sc[i]);
        }
        const float lo0 = block_reduce_min_f32_256(lmin, s_warp_f32, warp, lane);
        const float hi0 = block_reduce_max_f32_256(lmax, s_warp_f32, warp, lane);
        bool exact_gt_only = false; float strict_cut = 0.0f, tau = lo0;
        find_fp32_midpoint_threshold<false>(
            piv_sc, n_piv, rem, lo0, hi0, 32, s_warp_u32, s_warp_f32, tid, warp, lane,
            exact_gt_only, strict_cut, tau);

        const float cut = exact_gt_only ? strict_cut : tau;
        for (int32_t i = tid; i < n_piv; i += kSelectThreads) {
            if (piv_sc[i] > cut) {
                const uint32_t wp = atomicAdd(&s_write_pos, 1u);
                if (wp < k_u) { s_out_sc[wp] = piv_sc[i]; s_out_blk[wp] = piv_blk[i]; }
            }
        }
        __syncthreads();
        if (!exact_gt_only) {
            volatile uint32_t* v_wp = &s_write_pos;
            if (*v_wp < k_u) {
                for (int32_t i = tid; i < n_piv; i += kSelectThreads) {
                    if (*v_wp >= k_u) break;
                    if (piv_sc[i] == tau) {
                        const uint32_t wp = atomicAdd(&s_write_pos, 1u);
                        if (wp < k_u) { s_out_sc[wp] = piv_sc[i]; s_out_blk[wp] = piv_blk[i]; }
                    }
                }
            }
            __syncthreads();
        }
    } else {
        const uint32_t hi_u_raw = ((pivot_bin + 1u) << 20) - 1u;
        float lo = __uint_as_float(pivot_bin << 20);
        float hi = __uint_as_float((hi_u_raw < 0x7F7FFFFFu) ? hi_u_raw : 0x7F7FFFFFu);
        bool exact_gt_only = false, resolved = (lo == hi);
        float strict_cut = lo, tau = lo;
        for (int iter = 0; !resolved && iter < 24; ++iter) {
            if (__float_as_uint(hi) <= __float_as_uint(lo) + 1u) break;
            const float mid = safe_fp32_midpoint(lo, hi, iter);
            MidpointBinCountOp cnt_op{pivot_bin, mid, hi, lo, 0u, 0u};
            stream.for_each(cnt_op);
            const uint32_t tot_gt = block_reduce_sum_u32_256(cnt_op.c_gt, s_warp_u32, warp, lane);
            const uint32_t tot_eq = block_reduce_sum_u32_256(cnt_op.c_eq, s_warp_u32, warp, lane);
            if (tot_gt == rem) {
                exact_gt_only = true; strict_cut = mid;
                tau = block_reduce_min_f32_256(cnt_op.t_min_gt, s_warp_f32, warp, lane); resolved = true;
            } else if (tot_gt < rem && tot_gt + tot_eq >= rem) {
                tau = mid; resolved = true;
            } else if (tot_gt > rem) {
                lo = block_reduce_min_f32_256(cnt_op.t_min_gt, s_warp_f32, warp, lane);
                if (lo == hi) { tau = hi; resolved = true; }
            } else {
                hi = block_reduce_max_f32_256(cnt_op.t_max_lt, s_warp_f32, warp, lane);
                if (lo == hi) { tau = lo; resolved = true; }
            }
        }
        if (!resolved) {
            if (__float_as_uint(hi) > __float_as_uint(lo)) {
                CountGeHiBinOp ge_op{pivot_bin, hi, 0u};
                stream.for_each(ge_op);
                tau = (block_reduce_sum_u32_256(ge_op.c_ge_hi, s_warp_u32, warp, lane) >= rem) ? hi : lo;
            } else {
                tau = lo;
            }
        }
        int32_t* tie_blk = reinterpret_cast<int32_t*>(s_hist);
        const float cut = exact_gt_only ? strict_cut : tau;
        EmitCutOrTieOp cut_op{cut, tau, exact_gt_only, &s_write_pos, &s_aux_pos, s_out_sc, s_out_blk, tie_blk};
        stream.for_each(cut_op);
        __syncthreads();
        const uint32_t gt_written = s_write_pos;
        if (!exact_gt_only && gt_written < k_u) {
            const uint32_t need = k_u - gt_written;
            for (uint32_t i = static_cast<uint32_t>(tid); i < need; i += kSelectThreads) {
                s_out_sc[gt_written + i] = tau; s_out_blk[gt_written + i] = tie_blk[i];
            }
            __syncthreads();
        }
    }
}

struct Stage1bItemStream {
    const float* __restrict__ row;
    int32_t n, tile_init_start;
    int tid;
    template <typename Fn>
    __device__ __forceinline__ void for_each(Fn& fn) const {
        for (int32_t i = tid; i < n; i += kSelectThreads) fn(__ldg(row + i), tile_init_start + i);
    }
};

template <int PAIR_OFF>
__device__ __forceinline__ void subwarp4_emit_candidates(
    uint32_t hit_mask, const float (&acc)[4][4], bool valid, bool& ovf_flag,
    int32_t row_idx, int32_t global_k_base, int wn_w, int t,
    CandPair* __restrict__ d_cand, uint32_t* __restrict__ d_cand_cnt) {
    const int c = __popc(hit_mask);
    int excl = c;
    const int n1 = __shfl_up_sync(0xffffffffu, excl, 1, 4); if (t >= 1) excl += n1;
    const int n2 = __shfl_up_sync(0xffffffffu, excl, 2, 4); if (t >= 2) excl += n2;
    const int group_tot = __shfl_sync(0xffffffffu, excl, 3, 4);
    excl -= c;
    uint32_t base = 0u;
    if (valid && t == 0 && group_tot > 0) base = atomicAdd(d_cand_cnt + row_idx, static_cast<uint32_t>(group_tot));
    base = __shfl_sync(0xffffffffu, base, 0, 4);
    if (valid && group_tot > 0) {
        if (base + static_cast<uint32_t>(group_tot) > static_cast<uint32_t>(kCandMax)) ovf_flag = true;
        if (hit_mask != 0u && base < static_cast<uint32_t>(kCandMax)) {
            uint32_t wp = base + static_cast<uint32_t>(excl);
            CandPair* dst = d_cand + static_cast<int64_t>(row_idx) * kCandMax;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int32_t blk0 = global_k_base + wn_w * 32 + nt * 8 + (t << 1);
                if ((hit_mask & (1u << (nt * 2))) != 0u) {
                    if (wp < static_cast<uint32_t>(kCandMax)) dst[wp] = {acc[nt][PAIR_OFF], blk0};
                    ++wp;
                }
                if ((hit_mask & (1u << (nt * 2 + 1))) != 0u) {
                    if (wp < static_cast<uint32_t>(kCandMax)) dst[wp] = {acc[nt][PAIR_OFF + 1], blk0 + 1};
                    ++wp;
                }
            }
        }
    }
}

// Kernel 0: Fast Path (max_vis_blocks <= 512)
__global__ __launch_bounds__(kSelectThreads, 4)
void qsa_rev32k_int8_fast_emit_kernel(
    int32_t* __restrict__ out_sorted_blocks, int32_t num_rows,
    int32_t row_start_offset, int32_t seq_start_pos, int32_t max_vis_blocks) {
    const int32_t r = static_cast<int32_t>(blockIdx.x);
    if (r >= num_rows) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int32_t vis = compute_vis_blocks(seq_start_pos, row_start_offset, r, max_vis_blocks);
    int32_t* out_row = out_sorted_blocks + static_cast<int64_t>(r) * kTopK;
    out_row[tid] = (tid < vis) ? tid : -1;
    out_row[tid + 256] = (tid + 256 < vis) ? (tid + 256) : -1;
}

// Kernel 1a: Reverse-Latest-32K 130-TOPS INT8 IMMA Scorer (SMEM = 26,112 B)
__global__ __launch_bounds__(kIdxThreads, 2)
void qsa_rev32k_int8_stage1a_scores_kernel(
    const uint2* __restrict__ q_idx_u2, const uint8_t* __restrict__ comp_k_bytes,
    const int32_t* __restrict__ block_table, const float* __restrict__ head_weights_fp32,
    float* __restrict__ init_scores_fp32, int32_t num_rows, int32_t row_start_offset,
    int32_t seq_start_pos, int32_t max_vis_blocks, int32_t comp_page_size,
    int32_t max_blocks_per_seq, int32_t init_stride, int32_t strip_ktiles, float eff_scale) {
    __shared__ Rev32kInt8Smem smem;
    const int32_t q_base = static_cast<int32_t>(blockIdx.x) * kTileQ;
    const int32_t ks = static_cast<int32_t>(blockIdx.y);
    if (q_base >= num_rows) return;
    const int32_t q_cnt = (num_rows - q_base < kTileQ) ? (num_rows - q_base) : kTileQ;
    const int32_t tile_max_vis =
        compute_vis_blocks(seq_start_pos, row_start_offset, q_base + q_cnt - 1, max_vis_blocks);
    if (tile_max_vis <= kTopK) return;

    const int32_t tile_init_start = (tile_max_vis > kWInit) ? (tile_max_vis - kWInit) : 0;
    const int32_t n_ktiles = (tile_max_vis - tile_init_start + kTileK - 1) / kTileK;
    const int32_t kt_begin = ks * strip_ktiles;
    const int32_t kt_end = (kt_begin + strip_ktiles < n_ktiles) ? (kt_begin + strip_ktiles) : n_ktiles;
    if (kt_begin >= kt_end) return;

    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int64_t page_size64 = static_cast<int64_t>(comp_page_size);
    const int64_t page_bytes = page_size64 * kPool2BlockBytes, scale_off_bytes = page_size64 * kIdxDim;

    load_resident_q_and_weights_int8(
        smem, q_idx_u2, head_weights_fp32, row_start_offset, q_base, q_cnt, eff_scale, warp, lane);
    if (tid < 16) {
        smem.s_vis[tid] = (tid < q_cnt)
                              ? compute_vis_blocks(seq_start_pos, row_start_offset, q_base + tid, max_vis_blocks)
                              : 0;
        smem.s_thresh[tid] = 0.0f;
    }
    resolve_ktile_pages_int8(
        smem, 0, tile_init_start + kt_begin * kTileK, tile_max_vis,
        block_table, comp_page_size, max_blocks_per_seq, tid);
    __syncthreads();

    const int k_r0_ld = tid >> 3, k_r1_ld = k_r0_ld + 32, k_c16_ld = tid & 7;
    const int k_sc_ld = (k_c16_ld ^ (k_r0_ld & 7)) << 2;
    preload_ktile0_and_resolve1(
        smem, comp_k_bytes, block_table, comp_page_size, max_blocks_per_seq,
        page_bytes, scale_off_bytes, tile_init_start + (kt_begin + 1) * kTileK,
        tile_max_vis, (kt_begin + 1 < kt_end), tid, k_r0_ld, k_r1_ld, k_c16_ld, k_sc_ld);

    const int wm_w = warp >> 1, wn_w = warp & 1, g = lane >> 2, t = lane & 3;
    const int m_base_w = wm_w * 16, n_base_w = wn_w * 32;
    const bool warp_q_active = (wm_w * 4 < q_cnt), is_head0 = ((g & 3) == 0);
    const float w_lo = smem.s_w_eff[m_base_w + g], w_hi = smem.s_w_eff[m_base_w + 8 + g];
    const int rq_lo = wm_w * 4 + (g >> 2), rq_hi = rq_lo + 2;
    const int32_t r_lo = q_base + rq_lo, r_hi = q_base + rq_hi;
    const int32_t vis_lo = (rq_lo < q_cnt) ? smem.s_vis[rq_lo] : 0;
    const int32_t vis_hi = (rq_hi < q_cnt) ? smem.s_vis[rq_hi] : 0;

    int cur_kb = 0;
    for (int32_t kt = kt_begin; kt < kt_end; ++kt) {
        const int32_t local_k_base = kt * kTileK, global_k_base = tile_init_start + local_k_base;
        float acc[4][4];
        imma_ktile_4head_scores_db(
            smem, comp_k_bytes, block_table, comp_page_size, max_blocks_per_seq,
            page_bytes, scale_off_bytes, acc, warp_q_active, m_base_w, n_base_w, g, t,
            w_lo, w_hi, tid, k_r0_ld, k_r1_ld, k_c16_ld, k_sc_ld, cur_kb,
            (kt + 1 < kt_end), (kt + 2 < kt_end), global_k_base + 2 * kTileK, tile_max_vis);
        if (is_head0) {
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int32_t k_off = n_base_w + nt * 8 + (t << 1);
                const int32_t lk0 = local_k_base + k_off, blk0 = global_k_base + k_off;
                if (rq_lo < q_cnt) {
                    float* dst = init_scores_fp32 + static_cast<int64_t>(r_lo) * init_stride;
                    if (blk0 < vis_lo) dst[lk0] = acc[nt][0];
                    if (blk0 + 1 < vis_lo) dst[lk0 + 1] = acc[nt][1];
                }
                if (rq_hi < q_cnt) {
                    float* dst = init_scores_fp32 + static_cast<int64_t>(r_hi) * init_stride;
                    if (blk0 < vis_hi) dst[lk0] = acc[nt][2];
                    if (blk0 + 1 < vis_hi) dst[lk0 + 1] = acc[nt][3];
                }
            }
        }
    }
}

// Kernel 1b: Stage 1b Top-512 Init via 2-Pass 11-Bit FP32-MSB SMEM Histogram
template <bool DIRECT_OUTPUT>
__global__ __launch_bounds__(kSelectThreads, 2)
void qsa_rev32k_int8_stage1b_select_kernel(
    const float* __restrict__ init_scores_fp32, CandPair* __restrict__ d_kept,
    float* __restrict__ d_thresh, uint32_t* __restrict__ d_cand_cnt,
    int32_t* __restrict__ out_sorted_blocks, int32_t num_rows, int32_t row_start_offset,
    int32_t seq_start_pos, int32_t max_vis_blocks, int32_t init_stride) {
    __shared__ uint32_t s_hist[kHistBins];
    __shared__ int32_t s_out_blk[kTopK];
    __shared__ float s_out_sc[kTopK];
    __shared__ uint32_t s_warp_u32[kSelectWarps + 1];
    __shared__ float s_warp_f32[kSelectWarps + 1];
    __shared__ uint32_t s_pivot_bin, s_greater_cnt, s_write_pos, s_aux_pos;

    const int32_t r = static_cast<int32_t>(blockIdx.x);
    if (r >= num_rows) return;
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int32_t vis = compute_vis_blocks(seq_start_pos, row_start_offset, r, max_vis_blocks);
    if (vis <= kTopK) {
        if constexpr (DIRECT_OUTPUT) {
            int32_t* out_row = out_sorted_blocks + static_cast<int64_t>(r) * kTopK;
            out_row[tid] = (tid < vis) ? tid : -1;
            out_row[tid + 256] = (tid + 256 < vis) ? (tid + 256) : -1;
        } else {
            CandPair* krow = d_kept + static_cast<int64_t>(r) * kTopK;
            krow[tid] = {0.0f, (tid < vis) ? tid : -1};
            krow[tid + 256] = {0.0f, (tid + 256 < vis) ? (tid + 256) : -1};
            if (tid == 0) { d_thresh[r] = kMaxFiniteF32; d_cand_cnt[r] = 0u; }
        }
        return;
    }

    const int32_t q_base = r & ~15;
    const int32_t q_cnt = (num_rows - q_base < kTileQ) ? (num_rows - q_base) : kTileQ;
    const int32_t tile_max_vis =
        compute_vis_blocks(seq_start_pos, row_start_offset, q_base + q_cnt - 1, max_vis_blocks);
    const int32_t tile_init_start = (tile_max_vis > kWInit) ? (tile_max_vis - kWInit) : 0;
    const Stage1bItemStream item_stream{
        init_scores_fp32 + static_cast<int64_t>(r) * init_stride, vis - tile_init_start,
        tile_init_start, tid};
    select_topk512_hist11_smem(
        item_stream, s_hist, s_out_sc, s_out_blk, s_warp_u32, s_warp_f32,
        s_pivot_bin, s_greater_cnt, s_write_pos, s_aux_pos, tid, warp, lane);

    if constexpr (DIRECT_OUTPUT) {
        bitonic_sort_512_asc(s_out_blk, tid);
        int32_t* out_row = out_sorted_blocks + static_cast<int64_t>(r) * kTopK;
        out_row[tid] = s_out_blk[tid]; out_row[tid + 256] = s_out_blk[tid + 256];
    } else {
        const float tau_min = block_reduce_min_f32_256(
            fminf(s_out_sc[tid], s_out_sc[tid + 256]), s_warp_f32, warp, lane);
        CandPair* krow = d_kept + static_cast<int64_t>(r) * kTopK;
        krow[tid] = {s_out_sc[tid], s_out_blk[tid]};
        krow[tid + 256] = {s_out_sc[tid + 256], s_out_blk[tid + 256]};
        if (tid == 0) { d_thresh[r] = tau_min; d_cand_cnt[r] = 0u; }
    }
}

// Kernel 2: 64K Superblock Reverse Scan (130-TOPS INT8 IMMA, SMEM = 26,112 B)
__global__ __launch_bounds__(kIdxThreads, 2)
void qsa_rev32k_int8_stage2_scan_kernel(
    const uint2* __restrict__ q_idx_u2, const uint8_t* __restrict__ comp_k_bytes,
    const int32_t* __restrict__ block_table, const float* __restrict__ head_weights_fp32,
    const float* __restrict__ d_thresh, CandPair* __restrict__ d_cand,
    uint32_t* __restrict__ d_cand_cnt, int32_t num_rows, int32_t row_start_offset,
    int32_t seq_start_pos, int32_t max_vis_blocks, int32_t comp_page_size,
    int32_t max_blocks_per_seq, int32_t sb_start, int32_t sb_end,
    int32_t strip_ktiles, float eff_scale) {
    __shared__ Rev32kInt8Smem smem;
    const int32_t q_base = static_cast<int32_t>(blockIdx.x) * kTileQ;
    const int32_t ks = static_cast<int32_t>(blockIdx.y);
    if (q_base >= num_rows) return;
    const int32_t q_cnt = (num_rows - q_base < kTileQ) ? (num_rows - q_base) : kTileQ;
    const int32_t tile_max_vis =
        compute_vis_blocks(seq_start_pos, row_start_offset, q_base + q_cnt - 1, max_vis_blocks);
    const int32_t tile_init_start = (tile_max_vis > kWInit) ? (tile_max_vis - kWInit) : 0;
    const int32_t eff_end = (sb_end < tile_init_start) ? sb_end : tile_init_start;
    if (sb_start >= eff_end) return;

    const int32_t eff_ktiles = (eff_end - sb_start + kTileK - 1) / kTileK;
    const int32_t kt_begin = ks * strip_ktiles;
    const int32_t kt_end = (kt_begin + strip_ktiles < eff_ktiles) ? (kt_begin + strip_ktiles) : eff_ktiles;
    if (kt_begin >= kt_end) return;

    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int64_t page_size64 = static_cast<int64_t>(comp_page_size);
    const int64_t page_bytes = page_size64 * kPool2BlockBytes, scale_off_bytes = page_size64 * kIdxDim;

    load_resident_q_and_weights_int8(
        smem, q_idx_u2, head_weights_fp32, row_start_offset, q_base, q_cnt, eff_scale, warp, lane);
    if (tid < 16) {
        smem.s_thresh[tid] = (tid < q_cnt) ? __ldg(d_thresh + q_base + tid) : kMaxFiniteF32;
        smem.s_vis[tid] = 0;
    }
    resolve_ktile_pages_int8(
        smem, 0, sb_start + kt_begin * kTileK, eff_end,
        block_table, comp_page_size, max_blocks_per_seq, tid);
    __syncthreads();

    const int k_r0_ld = tid >> 3, k_r1_ld = k_r0_ld + 32, k_c16_ld = tid & 7;
    const int k_sc_ld = (k_c16_ld ^ (k_r0_ld & 7)) << 2;
    preload_ktile0_and_resolve1(
        smem, comp_k_bytes, block_table, comp_page_size, max_blocks_per_seq,
        page_bytes, scale_off_bytes, sb_start + (kt_begin + 1) * kTileK,
        eff_end, (kt_begin + 1 < kt_end), tid, k_r0_ld, k_r1_ld, k_c16_ld, k_sc_ld);

    const int wm_w = warp >> 1, wn_w = warp & 1, g = lane >> 2, t = lane & 3;
    const int m_base_w = wm_w * 16, n_base_w = wn_w * 32;
    const bool warp_q_active = (wm_w * 4 < q_cnt), is_head0 = ((g & 3) == 0);
    const float w_lo = smem.s_w_eff[m_base_w + g], w_hi = smem.s_w_eff[m_base_w + 8 + g];
    const int rq_lo = wm_w * 4 + (g >> 2), rq_hi = rq_lo + 2;
    const int32_t r_lo = q_base + rq_lo, r_hi = q_base + rq_hi;
    const float thr_lo = (rq_lo < q_cnt) ? smem.s_thresh[rq_lo] : kMaxFiniteF32;
    const float thr_hi = (rq_hi < q_cnt) ? smem.s_thresh[rq_hi] : kMaxFiniteF32;
    bool ovf_lo = false, ovf_hi = false;

    int cur_kb = 0;
    for (int32_t kt = kt_begin; kt < kt_end; ++kt) {
        const int32_t global_k_base = sb_start + kt * kTileK;
        float acc[4][4];
        imma_ktile_4head_scores_db(
            smem, comp_k_bytes, block_table, comp_page_size, max_blocks_per_seq,
            page_bytes, scale_off_bytes, acc, warp_q_active, m_base_w, n_base_w, g, t,
            w_lo, w_hi, tid, k_r0_ld, k_r1_ld, k_c16_ld, k_sc_ld, cur_kb,
            (kt + 1 < kt_end), (kt + 2 < kt_end), global_k_base + 2 * kTileK, eff_end);

        uint32_t hit_lo = 0u, hit_hi = 0u;
        const bool lo_valid = is_head0 && (rq_lo < q_cnt) && !ovf_lo;
        const bool hi_valid = is_head0 && (rq_hi < q_cnt) && !ovf_hi;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int32_t blk0 = global_k_base + n_base_w + nt * 8 + (t << 1);
            if (lo_valid) {
                if (blk0 < eff_end && acc[nt][0] > thr_lo) hit_lo |= (1u << (nt * 2));
                if (blk0 + 1 < eff_end && acc[nt][1] > thr_lo) hit_lo |= (1u << (nt * 2 + 1));
            }
            if (hi_valid) {
                if (blk0 < eff_end && acc[nt][2] > thr_hi) hit_hi |= (1u << (nt * 2));
                if (blk0 + 1 < eff_end && acc[nt][3] > thr_hi) hit_hi |= (1u << (nt * 2 + 1));
            }
        }
        subwarp4_emit_candidates<0>(
            hit_lo, acc, lo_valid, ovf_lo, r_lo, global_k_base, wn_w, t, d_cand, d_cand_cnt);
        subwarp4_emit_candidates<2>(
            hit_hi, acc, hi_valid, ovf_hi, r_hi, global_k_base, wn_w, t, d_cand, d_cand_cnt);
    }
}

// Kernel 3a: Stage 3 Merge / Tighten (SMEM = 20,572 B)
__global__ __launch_bounds__(kSelectThreads, 2)
void qsa_rev32k_int8_stage3_merge_kernel(
    CandPair* __restrict__ d_kept, const CandPair* __restrict__ d_cand,
    float* __restrict__ d_thresh, uint32_t* __restrict__ d_cand_cnt,
    int32_t* __restrict__ d_ovf_rows, uint32_t* __restrict__ d_ovf_count, int32_t num_rows) {
    __shared__ float s_sc[kMergeCap];
    __shared__ int32_t s_blk[kMergeCap];
    __shared__ uint32_t s_warp_u32[kSelectWarps + 1];
    __shared__ float s_warp_f32[kSelectWarps + 1];
    __shared__ uint32_t s_write_pos;

    const int32_t r = static_cast<int32_t>(blockIdx.x);
    if (r >= num_rows) return;
    const uint32_t cnt = d_cand_cnt[r];
    if (cnt == 0u) return;
    const int tid = static_cast<int>(threadIdx.x);
    if (cnt > static_cast<uint32_t>(kCandMax)) {
        if (tid == 0) d_ovf_rows[atomicAdd(d_ovf_count, 1u)] = r;
        return;
    }

    const int warp = tid >> 5, lane = tid & 31;
    const int32_t total = kTopK + static_cast<int32_t>(cnt);
    CandPair* krow = d_kept + static_cast<int64_t>(r) * kTopK;
    const CandPair* crow = d_cand + static_cast<int64_t>(r) * kCandMax;

    const CandPair p0 = krow[tid], p1 = krow[tid + 256];
    s_sc[tid] = p0.score; s_blk[tid] = p0.blk;
    s_sc[tid + 256] = p1.score; s_blk[tid + 256] = p1.blk;
    float lmin = fminf(p0.score, p1.score), lmax = fmaxf(p0.score, p1.score);
    for (int32_t i = tid; i < static_cast<int32_t>(cnt); i += kSelectThreads) {
        const CandPair pc = crow[i];
        s_sc[kTopK + i] = pc.score; s_blk[kTopK + i] = pc.blk;
        lmin = fminf(lmin, pc.score); lmax = fmaxf(lmax, pc.score);
    }
    __syncthreads();

    const float lo0 = block_reduce_min_f32_256(lmin, s_warp_f32, warp, lane);
    const float hi0 = block_reduce_max_f32_256(lmax, s_warp_f32, warp, lane);
    bool exact_gt_only = false; float strict_cut = 0.0f, tau = lo0;
    find_fp32_midpoint_threshold<false>(
        s_sc, total, static_cast<uint32_t>(kTopK), lo0, hi0, 56,
        s_warp_u32, s_warp_f32, tid, warp, lane, exact_gt_only, strict_cut, tau);
    if (tid == 0) s_write_pos = 0u;
    __syncthreads();

    float emitted_min = kMaxFiniteF32;
    const float cut = exact_gt_only ? strict_cut : tau;
    for (int32_t i = tid; i < total; i += kSelectThreads) {
        const float sc = s_sc[i];
        if (sc > cut) {
            const uint32_t wp = atomicAdd(&s_write_pos, 1u);
            if (wp < static_cast<uint32_t>(kTopK)) {
                krow[wp] = {sc, s_blk[i]}; emitted_min = fminf(emitted_min, sc);
            }
        }
    }
    if (!exact_gt_only) {
        __syncthreads();
        volatile uint32_t* v_wp = &s_write_pos;
        if (*v_wp < static_cast<uint32_t>(kTopK)) {
            for (int32_t i = tid; i < total; i += kSelectThreads) {
                if (*v_wp >= static_cast<uint32_t>(kTopK)) break;
                const float sc = s_sc[i];
                if (sc == tau) {
                    const uint32_t wp = atomicAdd(&s_write_pos, 1u);
                    if (wp < static_cast<uint32_t>(kTopK)) {
                        krow[wp] = {sc, s_blk[i]}; emitted_min = fminf(emitted_min, sc);
                    }
                }
            }
        }
    }
    const float tau_min = block_reduce_min_f32_256(emitted_min, s_warp_f32, warp, lane);
    if (tid == 0) { d_thresh[r] = tau_min; d_cand_cnt[r] = 0u; }
}

// Kernel 3b: Unconditional Zero-Host-Sync __dp4a OverflowRecompute (8 lanes/key, bit-consistent)
__device__ __forceinline__ float eval_overflow_block_score_dp4a_8t(
    int32_t blk, int32_t eff_end, const uint8_t* __restrict__ comp_k_bytes,
    const int32_t* __restrict__ block_table, int32_t comp_page_size, int32_t max_blocks_per_seq,
    int64_t page_bytes, int64_t scale_off_bytes,
    const uint4 (*s_q_row)[8], const float* s_w_row, int l8, uint32_t sw_mask) {
    uint4 kv = make_uint4(0u, 0u, 0u, 0u);
    float k_sc = 0.0f;
    if (blk < eff_end) {
        const int32_t lp = blk / comp_page_size, po = blk - lp * comp_page_size;
        int32_t pp = lp;
        if (block_table != nullptr) {
            pp = (max_blocks_per_seq > 0 && lp >= max_blocks_per_seq) ? -1 : __ldg(block_table + lp);
        }
        if (pp >= 0) {
            const uint8_t* page_ptr = comp_k_bytes + static_cast<int64_t>(pp) * page_bytes;
            kv = __ldg(reinterpret_cast<const uint4*>(page_ptr + static_cast<int64_t>(po) * kIdxDim) + l8);
            if (l8 == 0) k_sc = __ldg(reinterpret_cast<const float*>(page_ptr + scale_off_bytes) + po);
        }
    }
    float h0 = 0.0f, h1 = 0.0f, h2 = 0.0f, h3 = 0.0f;
#pragma unroll
    for (int h = 0; h < kIdxHeads; ++h) {
        const uint4 qv = s_q_row[h][l8];
        int32_t dot = __dp4a(static_cast<int>(qv.x), static_cast<int>(kv.x), 0);
        dot = __dp4a(static_cast<int>(qv.y), static_cast<int>(kv.y), dot);
        dot = __dp4a(static_cast<int>(qv.z), static_cast<int>(kv.z), dot);
        dot = __dp4a(static_cast<int>(qv.w), static_cast<int>(kv.w), dot);
        dot += __shfl_xor_sync(sw_mask, dot, 4, 8);
        dot += __shfl_xor_sync(sw_mask, dot, 2, 8);
        dot += __shfl_xor_sync(sw_mask, dot, 1, 8);
        if (l8 == 0 && dot > 0) {
            const float term = static_cast<float>(dot) * k_sc * s_w_row[h];
            if (h == 0) h0 = term;
            else if (h == 1) h1 = term;
            else if (h == 2) h2 = term;
            else h3 = term;
        }
    }
    return sanitize_nonneg_score((h0 + h1) + (h2 + h3));
}

struct Stage3bInt8ItemStream {
    const float* s_kept_sc; const int32_t* s_kept_blk;
    const uint8_t* __restrict__ comp_k_bytes; const int32_t* __restrict__ block_table;
    int32_t comp_page_size, max_blocks_per_seq;
    int64_t page_bytes, scale_off_bytes;
    const uint4 (*s_q_row)[8]; const float* s_w_row;
    int32_t sb_start, eff_end, eff_end_pad;
    float tau_prev;
    int tid, sw, l8;
    uint32_t sw_mask;
    template <typename Fn>
    __device__ __forceinline__ void for_each(Fn& fn) const {
        for (int s = 0; s < 2; ++s) fn(s_kept_sc[tid + s * 256], s_kept_blk[tid + s * 256]);
        for (int32_t blk = sb_start + sw; blk < eff_end_pad; blk += 32) {
            const float sc = eval_overflow_block_score_dp4a_8t(
                blk, eff_end, comp_k_bytes, block_table, comp_page_size, max_blocks_per_seq,
                page_bytes, scale_off_bytes, s_q_row, s_w_row, l8, sw_mask);
            if (blk < eff_end && l8 == 0 && sc > tau_prev) fn(sc, blk);
        }
    }
};

__global__ __launch_bounds__(kSelectThreads, 2)
void qsa_rev32k_int8_stage3b_overflow_kernel(
    const uint2* __restrict__ q_idx_u2, const uint8_t* __restrict__ comp_k_bytes,
    const int32_t* __restrict__ block_table, const float* __restrict__ head_weights_fp32,
    CandPair* __restrict__ d_kept, float* __restrict__ d_thresh,
    uint32_t* __restrict__ d_cand_cnt, const int32_t* __restrict__ d_ovf_rows,
    const uint32_t* __restrict__ d_ovf_count, int32_t num_rows, int32_t row_start_offset,
    int32_t seq_start_pos, int32_t max_vis_blocks, int32_t comp_page_size,
    int32_t max_blocks_per_seq, int32_t sb_start, int32_t sb_end, float eff_scale) {
    __shared__ uint32_t s_hist[kHistBins];
    __shared__ float s_kept_sc[kTopK];
    __shared__ int32_t s_kept_blk[kTopK];
    __shared__ float s_out_sc[kTopK];
    __shared__ int32_t s_out_blk[kTopK];
    __shared__ __align__(16) uint4 s_q_row[4][8];
    __shared__ float s_w_row[4];
    __shared__ uint32_t s_warp_u32[kSelectWarps + 1];
    __shared__ float s_warp_f32[kSelectWarps + 1];
    __shared__ uint32_t s_pivot_bin, s_greater_cnt, s_write_pos, s_aux_pos;

    const uint32_t ovf_n = *d_ovf_count;
    if (blockIdx.x >= ovf_n) return;

    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int sw = tid >> 3, l8 = tid & 7;
    const uint32_t sw_mask = 0xffu << (tid & 24);
    const int64_t page_size64 = static_cast<int64_t>(comp_page_size);
    const int64_t page_bytes = page_size64 * kPool2BlockBytes, scale_off_bytes = page_size64 * kIdxDim;

    for (uint32_t oi = blockIdx.x; oi < ovf_n; oi += gridDim.x) {
        const int32_t r = d_ovf_rows[oi], q_base = r & ~15;
        const int32_t q_cnt = (num_rows - q_base < kTileQ) ? (num_rows - q_base) : kTileQ;
        const int32_t tile_max_vis =
            compute_vis_blocks(seq_start_pos, row_start_offset, q_base + q_cnt - 1, max_vis_blocks);
        const int32_t tile_init_start = (tile_max_vis > kWInit) ? (tile_max_vis - kWInit) : 0;
        const int32_t eff_end = (sb_end < tile_init_start) ? sb_end : tile_init_start;
        if (sb_start >= eff_end) {
            if (tid == 0) d_cand_cnt[r] = 0u;
            __syncthreads();
            continue;
        }
        const int32_t eff_end_pad = sb_start + (((eff_end - sb_start) + 31) & ~31);
        const float tau_prev = d_thresh[r];

        if (warp < kIdxHeads) {
            const int64_t q_row = static_cast<int64_t>(row_start_offset + r) * kIdxHeads + warp;
            float q_scale = 0.0f;
            reinterpret_cast<uint32_t*>(&s_q_row[warp][0])[lane] =
                warp_quant_q128_row(q_idx_u2, q_row, lane, q_scale);
            if (lane == 0) {
                const float hw = (head_weights_fp32 != nullptr) ? __ldg(head_weights_fp32 + q_row) : 1.0f;
                s_w_row[warp] = hw * q_scale * eff_scale;
            }
        }
        CandPair* krow = d_kept + static_cast<int64_t>(r) * kTopK;
        const CandPair kp0 = krow[tid], kp1 = krow[tid + 256];
        s_kept_sc[tid] = kp0.score; s_kept_blk[tid] = kp0.blk;
        s_kept_sc[tid + 256] = kp1.score; s_kept_blk[tid + 256] = kp1.blk;

        const Stage3bInt8ItemStream item_stream{
            s_kept_sc, s_kept_blk, comp_k_bytes, block_table,
            comp_page_size, max_blocks_per_seq, page_bytes, scale_off_bytes,
            s_q_row, s_w_row, sb_start, eff_end, eff_end_pad, tau_prev, tid, sw, l8, sw_mask};
        select_topk512_hist11_smem(
            item_stream, s_hist, s_out_sc, s_out_blk, s_warp_u32, s_warp_f32,
            s_pivot_bin, s_greater_cnt, s_write_pos, s_aux_pos, tid, warp, lane);

        const float tau_min = block_reduce_min_f32_256(
            fminf(s_out_sc[tid], s_out_sc[tid + 256]), s_warp_f32, warp, lane);
        krow[tid] = {s_out_sc[tid], s_out_blk[tid]};
        krow[tid + 256] = {s_out_sc[tid + 256], s_out_blk[tid + 256]};
        if (tid == 0) { d_thresh[r] = tau_min; d_cand_cnt[r] = 0u; }
        __syncthreads();
    }
}

// Kernel 4: Final Epilogue (512-element SMEM bitonic sort -> ascending I32)
__global__ __launch_bounds__(kSelectThreads, 4)
void qsa_rev32k_int8_epilogue_sort_kernel(
    const CandPair* __restrict__ d_kept, int32_t* __restrict__ out_sorted_blocks,
    int32_t num_rows, int32_t row_start_offset, int32_t seq_start_pos, int32_t max_vis_blocks) {
    __shared__ int32_t sh_blk[kTopK];
    const int32_t r = static_cast<int32_t>(blockIdx.x);
    if (r >= num_rows) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int32_t vis = compute_vis_blocks(seq_start_pos, row_start_offset, r, max_vis_blocks);
    int32_t* out_row = out_sorted_blocks + static_cast<int64_t>(r) * kTopK;
    if (vis <= kTopK) {
        out_row[tid] = (tid < vis) ? tid : -1;
        out_row[tid + 256] = (tid + 256 < vis) ? (tid + 256) : -1;
        return;
    }
    const CandPair* krow = d_kept + static_cast<int64_t>(r) * kTopK;
    sh_blk[tid] = krow[tid].blk; sh_blk[tid + 256] = krow[tid + 256].blk;
    __syncthreads();
    bitonic_sort_512_asc(sh_blk, tid);
    out_row[tid] = sh_blk[tid]; out_row[tid + 256] = sh_blk[tid + 256];
}

// Graph-safe per-device SM75 64 KiB SMEM carveout guard (2 CTAs/SM).
std::atomic<uint8_t> g_rev32k_int8_carveout_set[64] = {};

void ensure_rev32k_int8_carveout_once(cudaStream_t cu_stream) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) return;
    const int slot = dev & 63;
    if (g_rev32k_int8_carveout_set[slot].load(std::memory_order_acquire) != 0u) return;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(cu_stream, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
        return;
    }
    (void)cudaFuncSetAttribute(qsa_rev32k_int8_stage1a_scores_kernel,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaFuncSetAttribute(qsa_rev32k_int8_stage1b_select_kernel<true>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaFuncSetAttribute(qsa_rev32k_int8_stage1b_select_kernel<false>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaFuncSetAttribute(qsa_rev32k_int8_stage2_scan_kernel,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaFuncSetAttribute(qsa_rev32k_int8_stage3_merge_kernel,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaFuncSetAttribute(qsa_rev32k_int8_stage3b_overflow_kernel,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaGetLastError();
    g_rev32k_int8_carveout_set[slot].store(1u, std::memory_order_release);
}

}  // namespace

extern "C" Sm75Status sm75_qsa_indexer_rev32k_int8_soa_sm75(
    const void* q_idx_fp16, const void* comp_k_cache_int8_soa, const int32_t* block_table,
    const void* head_weights_fp32_opt, int32_t* out_sorted_blocks_i32,
    void* workspace, uint64_t workspace_bytes, int32_t num_rows, int32_t row_start_offset,
    int32_t seq_start_pos, int32_t max_vis_blocks, int32_t comp_page_size,
    int32_t max_blocks_per_seq, int32_t idx_dim, float scale, Sm75Stream stream) {
    if (num_rows < 0 || row_start_offset < 0 || seq_start_pos < 0 ||
        max_vis_blocks < 0 || max_blocks_per_seq < 0 || comp_page_size <= 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (idx_dim != kIdxDim || (comp_page_size & 3) != 0 || comp_page_size > 256) {
        return SM75_ERR_UNSUPPORTED;
    }
    if (num_rows == 0) return SM75_OK;
    if (out_sorted_blocks_i32 == nullptr) return SM75_ERR_INVALID_ARG;

    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    const int32_t eff_max_vis =
        compute_vis_blocks(seq_start_pos, row_start_offset, num_rows - 1, max_vis_blocks);
    if (max_vis_blocks <= kTopK || eff_max_vis <= kTopK) {
        qsa_rev32k_int8_fast_emit_kernel<<<
            static_cast<unsigned int>(num_rows), kSelectThreads, 0, cu_stream>>>(
            out_sorted_blocks_i32, num_rows, row_start_offset, seq_start_pos, max_vis_blocks);
        return (cudaGetLastError() == cudaSuccess) ? SM75_OK : SM75_ERR_CUDA;
    }

    if (q_idx_fp16 == nullptr || comp_k_cache_int8_soa == nullptr ||
        !is_aligned_16(q_idx_fp16) || !is_aligned_16(comp_k_cache_int8_soa)) {
        return SM75_ERR_INVALID_ARG;
    }
    const int32_t num_q_tiles = (num_rows + kTileQ - 1) / kTileQ;
    if (num_q_tiles > 65535) return SM75_ERR_UNSUPPORTED;

    const Rev32kWorkspaceLayout lay = compute_workspace_layout(num_rows, eff_max_vis);
    if (lay.total_bytes > 0u &&
        (workspace == nullptr || workspace_bytes < lay.total_bytes || !is_aligned_16(workspace))) {
        return SM75_ERR_INVALID_ARG;
    }

    uint8_t* ws_base = static_cast<uint8_t*>(workspace);
    float* d_init_scores = reinterpret_cast<float*>(ws_base);
    CandPair* d_cand = reinterpret_cast<CandPair*>(ws_base);
    CandPair* d_kept = reinterpret_cast<CandPair*>(ws_base + lay.kept_off);
    float* d_thresh = reinterpret_cast<float*>(ws_base + lay.thresh_off);
    uint32_t* d_cand_cnt = reinterpret_cast<uint32_t*>(ws_base + lay.cand_cnt_off);
    int32_t* d_ovf_rows = reinterpret_cast<int32_t*>(ws_base + lay.ovf_rows_off);
    uint32_t* d_ovf_count = reinterpret_cast<uint32_t*>(ws_base + lay.ovf_cnt_off);

    const uint2* q_idx_u2 = static_cast<const uint2*>(q_idx_fp16);
    const uint8_t* comp_k_bytes = static_cast<const uint8_t*>(comp_k_cache_int8_soa);
    const float* head_weights_fp32 = static_cast<const float*>(head_weights_fp32_opt);
    const float eff_scale = (scale > 0.0f) ? scale : 1.0f;

    ensure_rev32k_int8_carveout_once(cu_stream);

    const int32_t init_span = (eff_max_vis < kWInit) ? eff_max_vis : kWInit;
    const int32_t max_init_ktiles = (init_span + kTileK - 1) / kTileK;
    int32_t s_init = (max_init_ktiles + kL2StripKTiles - 1) / kL2StripKTiles;
    const int32_t min_s_init =
        (num_q_tiles < kTargetCtas) ? ((kTargetCtas + num_q_tiles - 1) / num_q_tiles) : 1;
    if (s_init < min_s_init) s_init = min_s_init;
    if (s_init > max_init_ktiles) s_init = max_init_ktiles;
    if (s_init < 1) s_init = 1;
    const int32_t strip_ktiles_1a = (max_init_ktiles + s_init - 1) / s_init;

    const dim3 grid_1a(static_cast<unsigned int>(num_q_tiles), static_cast<unsigned int>(s_init));
    qsa_rev32k_int8_stage1a_scores_kernel<<<grid_1a, kIdxThreads, 0, cu_stream>>>(
        q_idx_u2, comp_k_bytes, block_table, head_weights_fp32, d_init_scores,
        num_rows, row_start_offset, seq_start_pos, max_vis_blocks,
        comp_page_size, max_blocks_per_seq, lay.init_stride, strip_ktiles_1a, eff_scale);
    if (cudaGetLastError() != cudaSuccess) return SM75_ERR_CUDA;

    if (eff_max_vis <= kWInit) {
        qsa_rev32k_int8_stage1b_select_kernel<true><<<
            static_cast<unsigned int>(num_rows), kSelectThreads, 0, cu_stream>>>(
            d_init_scores, nullptr, nullptr, nullptr, out_sorted_blocks_i32,
            num_rows, row_start_offset, seq_start_pos, max_vis_blocks, lay.init_stride);
        return (cudaGetLastError() == cudaSuccess) ? SM75_OK : SM75_ERR_CUDA;
    }

    qsa_rev32k_int8_stage1b_select_kernel<false><<<
        static_cast<unsigned int>(num_rows), kSelectThreads, 0, cu_stream>>>(
        d_init_scores, d_kept, d_thresh, d_cand_cnt, nullptr,
        num_rows, row_start_offset, seq_start_pos, max_vis_blocks, lay.init_stride);
    if (cudaGetLastError() != cudaSuccess) return SM75_ERR_CUDA;

    const int32_t max_init_start = eff_max_vis - kWInit;
    const unsigned int ovf_grid =
        static_cast<unsigned int>((num_rows < kOvfMaxGrid) ? num_rows : kOvfMaxGrid);

    for (int32_t sb_end = max_init_start; sb_end > 0; sb_end -= kSbBlocks) {
        const int32_t sb_start = (sb_end > kSbBlocks) ? (sb_end - kSbBlocks) : 0;
        const int32_t sb_ktiles = (sb_end - sb_start + kTileK - 1) / kTileK;
        int32_t s_sb = (sb_ktiles + kL2StripKTiles - 1) / kL2StripKTiles;
        const int32_t min_s_sb =
            (num_q_tiles < kTargetCtas) ? ((kTargetCtas + num_q_tiles - 1) / num_q_tiles) : 1;
        if (s_sb < min_s_sb) s_sb = min_s_sb;
        if (s_sb > sb_ktiles) s_sb = sb_ktiles;
        if (s_sb > 32) s_sb = 32;
        if (s_sb < 1) s_sb = 1;
        const int32_t strip_ktiles_2 = (sb_ktiles + s_sb - 1) / s_sb;

        const dim3 grid_2(static_cast<unsigned int>(num_q_tiles), static_cast<unsigned int>(s_sb));
        qsa_rev32k_int8_stage2_scan_kernel<<<grid_2, kIdxThreads, 0, cu_stream>>>(
            q_idx_u2, comp_k_bytes, block_table, head_weights_fp32, d_thresh, d_cand, d_cand_cnt,
            num_rows, row_start_offset, seq_start_pos, max_vis_blocks,
            comp_page_size, max_blocks_per_seq, sb_start, sb_end, strip_ktiles_2, eff_scale);
        if (cudaGetLastError() != cudaSuccess) return SM75_ERR_CUDA;

        if (cudaMemsetAsync(d_ovf_count, 0, sizeof(uint32_t), cu_stream) != cudaSuccess) {
            return SM75_ERR_CUDA;
        }
        qsa_rev32k_int8_stage3_merge_kernel<<<
            static_cast<unsigned int>(num_rows), kSelectThreads, 0, cu_stream>>>(
            d_kept, d_cand, d_thresh, d_cand_cnt, d_ovf_rows, d_ovf_count, num_rows);
        if (cudaGetLastError() != cudaSuccess) return SM75_ERR_CUDA;

        qsa_rev32k_int8_stage3b_overflow_kernel<<<ovf_grid, kSelectThreads, 0, cu_stream>>>(
            q_idx_u2, comp_k_bytes, block_table, head_weights_fp32,
            d_kept, d_thresh, d_cand_cnt, d_ovf_rows, d_ovf_count,
            num_rows, row_start_offset, seq_start_pos, max_vis_blocks,
            comp_page_size, max_blocks_per_seq, sb_start, sb_end, eff_scale);
        if (cudaGetLastError() != cudaSuccess) return SM75_ERR_CUDA;
    }

    qsa_rev32k_int8_epilogue_sort_kernel<<<
        static_cast<unsigned int>(num_rows), kSelectThreads, 0, cu_stream>>>(
        d_kept, out_sorted_blocks_i32, num_rows, row_start_offset, seq_start_pos, max_vis_blocks);
    return (cudaGetLastError() == cudaSuccess) ? SM75_OK : SM75_ERR_CUDA;
}
