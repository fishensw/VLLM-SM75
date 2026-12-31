// SPDX-License-Identifier: Apache-2.0
// Pure C-ABI SM75 QSA10 Reverse-Latest-32K Lossless FP16+FP32 Indexer + Top-512:
//   1. sm75_qsa_indexer_rev32k_workspace_bytes
//   2. sm75_qsa_indexer_rev32k_topk512_fp16
//
// Pipeline (100% strictly lossless FP16+FP32, O(1) workspace in context length):
//   - Path 0 (max_vis_blocks <= 512): 0-compute direct ascending emit 0..vis(r)-1 padded -1.
//   - Stage 1a/1b (W_init = 8192 blocks = latest 32K tokens):
//       * Resident-Q SMEM (s_q[2][64][64] XOR-swizzled = 16 KiB, double-buffered
//         s_k[2][64][32] = 8 KiB, s_k_row[2][64] = 1 KiB, SMEM = 25,984 B <= 28 KiB ->
//         2 CTAs/SM at 64 KiB carveout) + L2-resident K-strip CTA scheduling (4096 blocks
//         = 1.0 MiB << 3 MiB T10 L2) keeping all 56 SMs saturated and comp_k_cache hot in L2.
//       * Stage 1b shares select_topk512_hist11_smem (2-pass 11-bit FP32-MSB 8 KiB SMEM
//         histogram + SMEM pivot midpoint, dropping HBM traffic 12x vs 25-pass midpoint).
//       * If eff_max_vis <= 8192: direct 512-element SMEM bitonic sort -> DONE in 1 stage.
//   - Stage 2 (64K Superblock Reverse Scan, 16,384 blocks/SB over [0, tile_init_start)):
//       * Lossless Zero-Tie Theorem: emit ONLY strict score > s_thresh[r] (zero causal
//         branching inside [0, tile_init_start) and prevents tau_0 == 0.0f candidate flood).
//       * L2-resident K-strip grid (blockIdx.x = q_tile, blockIdx.y = k_strip, 1.0 MiB/strip)
//         + double-buffered s_k[2][64][32] overlapping LDG.128 with HMMA.
//       * 4-lane sub-warp scan emitting <= 1 atomicAdd(&cand_cnt[r], group_total) per warp
//         per query per 64-block tile ONLY when group_total > 0 (C_max = 2048/row).
//   - Stage 3 + Unconditional Zero-Host-Sync OverflowRecompute:
//       * Merge kept[r][0..511] + cand[r][0..cnt) in SMEM when cnt <= C_max, else append r
//         to d_ovf_rows[atomicAdd(d_ovf_count, 1)].
//       * Unconditional OverflowRecompute (grid = min(num_rows, 224)) with immediate
//         `if (blockIdx.x >= *d_ovf_count) return;` (~1-2 us no-op when 0 overflows),
//         1 KiB q_idx SMEM + 2-pass streaming 11-bit FP32-MSB histogram (8 KiB SMEM,
//         0 B global score scratch) + FP32 midpoint on pivot bin.
//   - Final Epilogue: 512-element SMEM bitonic sort emitting strictly ascending [num_rows, 512].
//
// SM75 Hard Invariants:
//   - Strictly sm_75 only, 0 B LMEM + 0 B STACK (zero CUB, zero dynamic local arrays,
//     zero libdevice calls, zero double), 100% CUDA Graph capture safe.

#include "sm75_aot.h"

#include <atomic>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

namespace {

constexpr int kIdxThreads = 256;       // 8 warps: wm in 0..3 (4 queries/warp), wn in 0..1 (32 K/warp)
constexpr int kSelectThreads = 256;    // 8 warps for Top-512 selection, merge, overflow, bitonic sort
constexpr int kSelectWarps = 8;
constexpr int kTileQ = 16;             // 16 queries x 4 heads = 64 Q rows
constexpr int kTileK = 64;             // 64 compressed K blocks per tile
constexpr int kIdxDim = 128;           // QSA indexer head_dim
constexpr int kIdxBK = 64;             // 2 phases x 64 = 128 for s_q
constexpr int kIdxKChunk = 32;         // 4 phases x 32 = 128 for double-buffered s_k[2]
constexpr int kL2StripKTiles = 64;     // 64 * 64 = 4,096 blocks = 1.0 MiB << 3 MiB T10 L2
constexpr int kTopK = 512;
constexpr int kWInit = 8192;           // Latest 32K tokens = 8,192 compressed blocks
constexpr int kSbBlocks = 16384;       // 64K tokens = 16,384 compressed blocks per Superblock (<= 2x W_init -> 0% overflow even on uniform text!)
constexpr int kCandMax = 2048;         // 2048 candidates/row * 8 B = 16 KiB/row = 16 MiB @ 1024 rows
constexpr int kMergeCap = kTopK + kCandMax;  // 2560 items staged in SMEM for Stage 3 merge
constexpr int kHistBins = 2048;        // 11-bit FP32-MSB histogram (__float_as_uint(score) >> 20)
constexpr int kPivotBufCap = 1024;     // 1024 * 8 B = 8 KiB aliased onto hist[2048]
constexpr int kTargetCtas = 112;       // 56 T10 SMs * 2 CTAs/SM
constexpr int kOvfMaxGrid = 224;       // 56 T10 SMs * 4 CTAs/SM cap for unconditional OverflowRecompute
constexpr float kMaxFiniteF32 = 3.402823466e+38f;

struct __align__(8) CandPair {
    float score;
    int32_t blk;
};
static_assert(sizeof(CandPair) == 8, "CandPair must be exactly 8 bytes");

struct __align__(32) Rev32kResidentSmem {
    __half s_q[2][64][kIdxBK];        // 16,384 B (XOR-swizzled: c8 ^ (r & 7))
    __half s_k[2][64][kIdxKChunk];    //  8,192 B (double-buffered, XOR-swizzled: c8 ^ ((r >> 1) & 3))
    int64_t s_k_row[2][64];           //  1,024 B (double-buffered physical K rows)
    float s_w[64];                    //    256 B
    float s_thresh[16];               //     64 B
    int32_t s_vis[16];                //     64 B
};
static_assert(sizeof(Rev32kResidentSmem) == 25984 && sizeof(Rev32kResidentSmem) <= 28 * 1024,
              "Rev32kResidentSmem must be 25,984 B <= 28 KiB (2 CTAs/SM at 64 KiB carveout)");

struct Rev32kWorkspaceLayout {
    uint64_t total_bytes;
    uint64_t kept_off;
    uint64_t thresh_off;
    uint64_t cand_cnt_off;
    uint64_t ovf_rows_off;
    uint64_t ovf_cnt_off;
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
    const uint64_t init_bytes =
        align_up_256(rows * static_cast<uint64_t>(lay.init_stride) * sizeof(float));
    if (max_vis_blocks <= kWInit) {
        lay.total_bytes = init_bytes;
        return lay;
    }
    const uint64_t cand_bytes =
        align_up_256(rows * static_cast<uint64_t>(kCandMax) * sizeof(CandPair));
    const uint64_t scratch_bytes = (init_bytes > cand_bytes) ? init_bytes : cand_bytes;
    uint64_t off = scratch_bytes;
    lay.kept_off = off;
    off += align_up_256(rows * static_cast<uint64_t>(kTopK) * sizeof(CandPair));
    lay.thresh_off = off;
    off += align_up_256(rows * sizeof(float));
    lay.cand_cnt_off = off;
    off += align_up_256(rows * sizeof(uint32_t));
    lay.ovf_rows_off = off;
    off += align_up_256(rows * sizeof(int32_t));
    lay.ovf_cnt_off = off;
    off += 256ull;
    lay.total_bytes = off;
    return lay;
}

__host__ __device__ __forceinline__ int32_t compute_vis_blocks(
    int32_t seq_start_pos, int32_t row_start_offset, int32_t r, int32_t max_vis_blocks) {
    const int64_t pos_p1 = static_cast<int64_t>(seq_start_pos) +
                           static_cast<int64_t>(row_start_offset) +
                           static_cast<int64_t>(r) + 1LL;
    if (pos_p1 <= 0LL) return 0;
    const int64_t vis64 = pos_p1 >> 2;
    const int64_t cap64 = static_cast<int64_t>(max_vis_blocks);
    return static_cast<int32_t>((vis64 < cap64) ? vis64 : cap64);
}

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ float sanitize_nonneg_score(float v) {
    return (v > 0.0f) ? fminf(v, kMaxFiniteF32) : 0.0f;
}
__device__ __forceinline__ float safe_fp32_midpoint(float lo, float hi, int iter) {
    const uint32_t lo_u = __float_as_uint(lo);
    const uint32_t hi_u = __float_as_uint(hi);
    if (iter < 24) {
        const float mid = 0.5f * lo + 0.5f * hi;
        if (mid > lo && mid < hi) return mid;
    }
    return __uint_as_float(lo_u + ((hi_u - lo_u) >> 1));
}
__device__ __forceinline__ int64_t resolve_k_row(
    int32_t blk, const int32_t* __restrict__ block_table,
    int32_t comp_page_size, int32_t max_blocks_per_seq) {
    if (blk < 0) return -1LL;
    if (block_table == nullptr) return static_cast<int64_t>(blk);
    const int32_t lp = blk / comp_page_size;
    if (max_blocks_per_seq > 0 && lp >= max_blocks_per_seq) return -1LL;
    const int32_t po = blk - lp * comp_page_size;
    const int32_t pp = __ldg(block_table + lp);
    return (pp >= 0) ? (static_cast<int64_t>(pp) * comp_page_size + po) : -1LL;
}

__device__ __forceinline__ void ldsm_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_u32(p)));
}
__device__ __forceinline__ void mma1688_f16(
    float* d, uint32_t a0, uint32_t a1, uint32_t b0) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a0), "r"(a1), "r"(b0));
}
__device__ __forceinline__ __half2 u32_to_h2(uint32_t u) {
    __half2_raw raw;
    raw.x = static_cast<unsigned short>(u & 0xFFFFu);
    raw.y = static_cast<unsigned short>(u >> 16);
    return __half2(raw);
}
__device__ __forceinline__ float dot8_half_u4(uint4 a, uint4 b) {
    const float2 a0 = __half22float2(u32_to_h2(a.x)), b0 = __half22float2(u32_to_h2(b.x));
    const float2 a1 = __half22float2(u32_to_h2(a.y)), b1 = __half22float2(u32_to_h2(b.y));
    const float2 a2 = __half22float2(u32_to_h2(a.z)), b2 = __half22float2(u32_to_h2(b.z));
    const float2 a3 = __half22float2(u32_to_h2(a.w)), b3 = __half22float2(u32_to_h2(b.w));
    float s = fmaf(a0.x, b0.x, 0.0f);
    s = fmaf(a0.y, b0.y, s); s = fmaf(a1.x, b1.x, s); s = fmaf(a1.y, b1.y, s);
    s = fmaf(a2.x, b2.x, s); s = fmaf(a2.y, b2.y, s); s = fmaf(a3.x, b3.x, s);
    return fmaf(a3.y, b3.y, s);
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
        w += __shfl_xor_sync(0xffffffffu, w, 4);
        w += __shfl_xor_sync(0xffffffffu, w, 2);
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

// Shared Resident-Q + head-weight loader for Stage 1a & Stage 2.
__device__ __forceinline__ void load_resident_q_and_weights(
    Rev32kResidentSmem& smem,
    const uint4* __restrict__ q_idx_u4,
    const float* __restrict__ head_weights_fp32,
    int32_t row_start_offset, int32_t q_base, int32_t q_cnt,
    float eff_scale, int tid) {
    const uint4 zero_u4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
    for (int ph = 0; ph < 2; ++ph) {
        const int d_u4_off = ph * 8;
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int idx = tid + s * kIdxThreads;
            const int r = idx >> 3;
            const int c8 = idx & 7;
            const int sc8 = c8 ^ (r & 7);
            uint4 qv = zero_u4;
            if (r < q_cnt * 4) {
                const int64_t q_row = static_cast<int64_t>(row_start_offset + q_base) * 4 + r;
                qv = __ldg(q_idx_u4 + q_row * 16 + d_u4_off + c8);
            }
            *reinterpret_cast<uint4*>(&smem.s_q[ph][r][sc8 << 3]) = qv;
        }
    }
    if (tid < 64) {
        float wv = 0.0f;
        if (tid < q_cnt * 4) {
            wv = (head_weights_fp32 != nullptr)
                     ? __ldg(head_weights_fp32 +
                             static_cast<int64_t>(row_start_offset + q_base) * 4 + tid)
                     : 1.0f;
            wv *= eff_scale;
        }
        smem.s_w[tid] = wv;
    }
}

__device__ __forceinline__ void resolve_ktile_rows(
    Rev32kResidentSmem& smem, int rb, int32_t global_k_base, int32_t k_limit,
    const int32_t* __restrict__ block_table, int32_t comp_page_size,
    int32_t max_blocks_per_seq, int tid) {
    if (tid < 64) {
        const int32_t blk = global_k_base + tid;
        smem.s_k_row[rb][tid] =
            (blk < k_limit)
                ? resolve_k_row(blk, block_table, comp_page_size, max_blocks_per_seq)
                : -1LL;
    }
}

__device__ __forceinline__ uint4 fetch_k_chunk32(
    const Rev32kResidentSmem& smem, int rb, const uint4* __restrict__ comp_k_u4,
    int d_u4_off, int k_r_ld, int k_c8_ld) {
    const int64_t kr = smem.s_k_row[rb][k_r_ld];
    return (kr >= 0LL) ? __ldg(comp_k_u4 + kr * 16 + d_u4_off + k_c8_ld)
                       : make_uint4(0u, 0u, 0u, 0u);
}

__device__ __forceinline__ void store_k_chunk32(
    Rev32kResidentSmem& smem, int kb, int k_r_ld, int k_sc8_ld, uint4 kv) {
    *reinterpret_cast<uint4*>(&smem.s_k[kb][k_r_ld][k_sc8_ld << 3]) = kv;
}

// Shared 4-phase D=128 (BK=32) Resident-Q double-buffered s_k[2] HMMA + ReLU + 4-head sum.
// Overlaps global comp_k_u4 LDG.128 + next-tile block_table resolve with mma.m16n8k8.
__device__ __forceinline__ void hmma_ktile_4head_scores_db(
    Rev32kResidentSmem& smem,
    const uint4* __restrict__ comp_k_u4,
    const int32_t* __restrict__ block_table,
    int32_t comp_page_size, int32_t max_blocks_per_seq,
    float (&acc)[4][4],
    bool warp_q_active, int q_r, int k_r0, int k_r1,
    float w_lo, float w_hi, int j, int tid,
    int k_r_ld, int k_c8_ld, int k_sc8_ld,
    int& cur_rb, int& cur_kb,
    bool has_next_kt, int32_t next_global_k_base, int32_t k_limit) {
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int nxt_kb = cur_kb ^ 1;
        const int nxt_rb = cur_rb ^ 1;
        uint4 k_pref = make_uint4(0u, 0u, 0u, 0u);
        if (p < 3) {
            k_pref = fetch_k_chunk32(smem, cur_rb, comp_k_u4, (p + 1) * 4, k_r_ld, k_c8_ld);
            if (p == 2 && has_next_kt) {
                resolve_ktile_rows(
                    smem, nxt_rb, next_global_k_base, k_limit,
                    block_table, comp_page_size, max_blocks_per_seq, tid);
            }
        } else if (has_next_kt) {
            k_pref = fetch_k_chunk32(smem, nxt_rb, comp_k_u4, 0, k_r_ld, k_c8_ld);
        }

        if (warp_q_active) {
            const int q_ph = p >> 1;
            const int q_ks_base = (p & 1) * 4;
#pragma unroll
            for (int ks8 = 0; ks8 < 4; ks8 += 2) {
                uint32_t qa0, qa1, qa2, qa3, kb0, kb1, kb2, kb3;
                const int q_c8 = (q_ks_base + ks8 + (j >> 1)) ^ (q_r & 7);
                ldsm_x4(qa0, qa1, qa2, qa3, &smem.s_q[q_ph][q_r][q_c8 << 3]);

                const int k_c8_0 = (ks8 + (j >> 1)) ^ ((k_r0 >> 1) & 3);
                ldsm_x4(kb0, kb1, kb2, kb3, &smem.s_k[cur_kb][k_r0][k_c8_0 << 3]);
                mma1688_f16(acc[0], qa0, qa1, kb0); mma1688_f16(acc[1], qa0, qa1, kb1);
                mma1688_f16(acc[0], qa2, qa3, kb2); mma1688_f16(acc[1], qa2, qa3, kb3);

                const int k_c8_1 = (ks8 + (j >> 1)) ^ ((k_r1 >> 1) & 3);
                ldsm_x4(kb0, kb1, kb2, kb3, &smem.s_k[cur_kb][k_r1][k_c8_1 << 3]);
                mma1688_f16(acc[2], qa0, qa1, kb0); mma1688_f16(acc[3], qa0, qa1, kb1);
                mma1688_f16(acc[2], qa2, qa3, kb2); mma1688_f16(acc[3], qa2, qa3, kb3);
            }
        }

        if (p < 3) {
            store_k_chunk32(smem, nxt_kb, k_r_ld, k_sc8_ld, k_pref);
            __syncthreads();
            cur_kb = nxt_kb;
        } else if (has_next_kt) {
            store_k_chunk32(smem, nxt_kb, k_r_ld, k_sc8_ld, k_pref);
            __syncthreads();
            cur_kb = nxt_kb;
            cur_rb = nxt_rb;
        }
    }
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        float v0 = fmaxf(acc[nt][0], 0.0f) * w_lo;
        float v1 = fmaxf(acc[nt][1], 0.0f) * w_lo;
        float v2 = fmaxf(acc[nt][2], 0.0f) * w_hi;
        float v3 = fmaxf(acc[nt][3], 0.0f) * w_hi;
        v0 += __shfl_xor_sync(0xffffffffu, v0, 4); v0 += __shfl_xor_sync(0xffffffffu, v0, 8);
        v1 += __shfl_xor_sync(0xffffffffu, v1, 4); v1 += __shfl_xor_sync(0xffffffffu, v1, 8);
        v2 += __shfl_xor_sync(0xffffffffu, v2, 4); v2 += __shfl_xor_sync(0xffffffffu, v2, 8);
        v3 += __shfl_xor_sync(0xffffffffu, v3, 4); v3 += __shfl_xor_sync(0xffffffffu, v3, 8);
        acc[nt][0] = sanitize_nonneg_score(v0);
        acc[nt][1] = sanitize_nonneg_score(v1);
        acc[nt][2] = sanitize_nonneg_score(v2);
        acc[nt][3] = sanitize_nonneg_score(v3);
    }
}

// Single-source-of-truth Overflow-Free Strict FP32 Midpoint Early-Exit over `scores[0..n)`.
// Uses mid = 0.5f * lo + 0.5f * hi, tightens lo = min_gt / hi = max_lt, and enforces 1-ULP
// uint32 float-bit termination so exactness is 100% guaranteed with zero infinite-loop risk.
template <bool USE_LDG>
__device__ __forceinline__ void find_fp32_midpoint_threshold(
    const float* scores, int32_t n, uint32_t target_k,
    float init_lo, float init_hi, int max_iters,
    uint32_t* s_warp_u32, float* s_warp_f32, int tid, int warp, int lane,
    bool& exact_gt_only, float& strict_cut, float& tau) {
    float lo = init_lo;
    float hi = init_hi;
    exact_gt_only = false;
    strict_cut = 0.0f;
    tau = lo;
    bool resolved = (lo == hi);

    for (int iter = 0; !resolved && iter < max_iters; ++iter) {
        const uint32_t lo_u = __float_as_uint(lo);
        const uint32_t hi_u = __float_as_uint(hi);
        if (hi_u <= lo_u + 1u) break;
        const float mid = safe_fp32_midpoint(lo, hi, iter);
        uint32_t c_gt = 0u, c_eq = 0u;
        float t_min_gt = hi, t_max_lt = lo;
        for (int32_t i = tid; i < n; i += kSelectThreads) {
            const float sc = USE_LDG ? __ldg(scores + i) : scores[i];
            if (sc > mid) {
                ++c_gt;
                t_min_gt = fminf(t_min_gt, sc);
            } else if (sc == mid) {
                ++c_eq;
            } else {
                t_max_lt = fmaxf(t_max_lt, sc);
            }
        }
        const uint32_t tot_gt = block_reduce_sum_u32_256(c_gt, s_warp_u32, warp, lane);
        const uint32_t tot_eq = block_reduce_sum_u32_256(c_eq, s_warp_u32, warp, lane);
        if (tot_gt == target_k) {
            exact_gt_only = true;
            strict_cut = mid;
            tau = block_reduce_min_f32_256(t_min_gt, s_warp_f32, warp, lane);
            resolved = true;
        } else if (tot_gt < target_k && tot_gt + tot_eq >= target_k) {
            tau = mid;
            resolved = true;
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
                const float sc = USE_LDG ? __ldg(scores + i) : scores[i];
                if (sc >= hi) ++c_ge_hi;
            }
            const uint32_t tot_ge_hi = block_reduce_sum_u32_256(c_ge_hi, s_warp_u32, warp, lane);
            tau = (tot_ge_hi >= target_k) ? hi : lo;
        } else {
            tau = lo;
        }
    }
}

struct Hist11AccumOp {
    uint32_t* s_hist;
    __device__ __forceinline__ void operator()(float sc, int32_t /*blk*/) {
        atomicAdd(&s_hist[__float_as_uint(sc) >> 20], 1u);
    }
};
struct EmitGeBinOp {
    uint32_t pivot_bin;
    uint32_t* s_write_pos;
    float* s_out_sc;
    int32_t* s_out_blk;
    __device__ __forceinline__ void operator()(float sc, int32_t blk) {
        if ((__float_as_uint(sc) >> 20) >= pivot_bin) {
            const uint32_t wp = atomicAdd(s_write_pos, 1u);
            if (wp < static_cast<uint32_t>(kTopK)) { s_out_sc[wp] = sc; s_out_blk[wp] = blk; }
        }
    }
};
struct SplitPivotBinOp {
    uint32_t pivot_bin;
    uint32_t* s_write_pos;
    uint32_t* s_aux_pos;
    float* s_out_sc;
    int32_t* s_out_blk;
    float* piv_sc;
    int32_t* piv_blk;
    __device__ __forceinline__ void operator()(float sc, int32_t blk) {
        const uint32_t bin = __float_as_uint(sc) >> 20;
        if (bin > pivot_bin) {
            const uint32_t wp = atomicAdd(s_write_pos, 1u);
            if (wp < static_cast<uint32_t>(kTopK)) { s_out_sc[wp] = sc; s_out_blk[wp] = blk; }
        } else if (bin == pivot_bin) {
            const uint32_t cp = atomicAdd(s_aux_pos, 1u);
            if (cp < static_cast<uint32_t>(kPivotBufCap)) { piv_sc[cp] = sc; piv_blk[cp] = blk; }
        }
    }
};
struct MidpointBinCountOp {
    uint32_t pivot_bin;
    float mid, t_min_gt, t_max_lt;
    uint32_t c_gt, c_eq;
    __device__ __forceinline__ void operator()(float sc, int32_t /*blk*/) {
        if ((__float_as_uint(sc) >> 20) == pivot_bin) {
            if (sc > mid) { ++c_gt; t_min_gt = fminf(t_min_gt, sc); }
            else if (sc == mid) { ++c_eq; }
            else { t_max_lt = fmaxf(t_max_lt, sc); }
        }
    }
};
struct CountGeHiBinOp {
    uint32_t pivot_bin;
    float hi;
    uint32_t c_ge_hi;
    __device__ __forceinline__ void operator()(float sc, int32_t /*blk*/) {
        if ((__float_as_uint(sc) >> 20) == pivot_bin && sc >= hi) ++c_ge_hi;
    }
};
struct EmitCutOrTieOp {
    float cut, tau;
    bool exact_gt_only;
    uint32_t* s_write_pos;
    uint32_t* s_aux_pos;
    float* s_out_sc;
    int32_t* s_out_blk;
    int32_t* tie_blk;
    __device__ __forceinline__ void operator()(float sc, int32_t blk) {
        if (sc > cut) {
            const uint32_t wp = atomicAdd(s_write_pos, 1u);
            if (wp < static_cast<uint32_t>(kTopK)) { s_out_sc[wp] = sc; s_out_blk[wp] = blk; }
        } else if (!exact_gt_only && sc == tau) {
            const uint32_t tp = atomicAdd(s_aux_pos, 1u);
            if (tp < static_cast<uint32_t>(kTopK)) tie_blk[tp] = blk;
        }
    }
};

// Single-source-of-truth 2-pass 11-bit FP32-MSB 8 KiB SMEM histogram + SMEM pivot midpoint
// Top-512 selector shared by BOTH Stage 1b (2 HBM passes instead of 25!) and Stage 3b overflow.
// Guaranteed 100% lossless exact Top-512 with overflow-safe 0.5f*lo + 0.5f*hi & 1-ULP guard.
template <typename ItemStream>
__device__ __forceinline__ void select_topk512_hist11_smem(
    const ItemStream& stream,
    uint32_t* s_hist,
    float* s_out_sc,
    int32_t* s_out_blk,
    uint32_t* s_warp_u32,
    float* s_warp_f32,
    uint32_t& s_pivot_bin,
    uint32_t& s_greater_cnt,
    uint32_t& s_write_pos,
    uint32_t& s_aux_pos,
    int tid, int warp, int lane) {
    const uint32_t k_u = static_cast<uint32_t>(kTopK);
#pragma unroll
    for (int b = tid; b < kHistBins; b += kSelectThreads) s_hist[b] = 0u;
    if (tid == 0) {
        s_pivot_bin = 0u;
        s_greater_cnt = 0u;
        s_write_pos = 0u;
        s_aux_pos = 0u;
    }
    __syncthreads();

    // Pass 1: 11-bit FP32-MSB histogram (bin = __float_as_uint(score) >> 20 in [0..2039]).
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
                s_pivot_bin = static_cast<uint32_t>(b_start + k);
                s_greater_cnt = acc;
                break;
            }
            acc += c;
        }
    }
    __syncthreads();

    const uint32_t pivot_bin = s_pivot_bin;
    const uint32_t pivot_cnt = s_hist[pivot_bin];
    const uint32_t rem = k_u - s_greater_cnt;
    __syncthreads();  // all threads read s_hist[pivot_bin]; safe to alias s_hist below

    if (rem == pivot_cnt) {
        // Sub-case A: exact 11-bit bin boundary -> single streaming collection pass.
        EmitGeBinOp emit_op{pivot_bin, &s_write_pos, s_out_sc, s_out_blk};
        stream.for_each(emit_op);
        __syncthreads();
    } else if (pivot_cnt <= static_cast<uint32_t>(kPivotBufCap)) {
        // Sub-case B1 (99.9%): buffer pivot_bin items in aliased s_hist (8 KiB) during Pass 2,
        // then run exact FP32 midpoint purely in SMEM (strictly 2 HBM passes total!).
        float* piv_sc = reinterpret_cast<float*>(s_hist);
        int32_t* piv_blk = reinterpret_cast<int32_t*>(s_hist + kPivotBufCap);
        SplitPivotBinOp split_op{pivot_bin, &s_write_pos, &s_aux_pos, s_out_sc, s_out_blk, piv_sc, piv_blk};
        stream.for_each(split_op);
        __syncthreads();

        const int32_t n_piv = static_cast<int32_t>(
            (s_aux_pos < static_cast<uint32_t>(kPivotBufCap)) ? s_aux_pos : static_cast<uint32_t>(kPivotBufCap));
        float lmin = kMaxFiniteF32, lmax = 0.0f;
        for (int32_t i = tid; i < n_piv; i += kSelectThreads) {
            lmin = fminf(lmin, piv_sc[i]);
            lmax = fmaxf(lmax, piv_sc[i]);
        }
        const float lo0 = block_reduce_min_f32_256(lmin, s_warp_f32, warp, lane);
        const float hi0 = block_reduce_max_f32_256(lmax, s_warp_f32, warp, lane);
        bool exact_gt_only = false;
        float strict_cut = 0.0f, tau = lo0;
        find_fp32_midpoint_threshold<false>(
            piv_sc, n_piv, rem, lo0, hi0, 32,
            s_warp_u32, s_warp_f32, tid, warp, lane, exact_gt_only, strict_cut, tau);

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
        // Sub-case B2 (pivot_cnt > 1024): streaming FP32 midpoint strictly inside pivot_bin
        // (20-bit mantissa span -> <= 20 iters, 1 iter if all bin values equal) + single collect pass.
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
                tau = block_reduce_min_f32_256(cnt_op.t_min_gt, s_warp_f32, warp, lane);
                resolved = true;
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
                s_out_sc[gt_written + i] = tau;
                s_out_blk[gt_written + i] = tie_blk[i];
            }
            __syncthreads();
        }
    }
}

struct Stage1bItemStream {
    const float* __restrict__ row;
    int32_t n;
    int32_t tile_init_start;
    int tid;
    template <typename Fn>
    __device__ __forceinline__ void for_each(Fn& fn) const {
        for (int32_t i = tid; i < n; i += kSelectThreads) {
            fn(__ldg(row + i), tile_init_start + i);
        }
    }
};

// 4-lane sub-warp scan + single atomicAdd per warp/query/64-block tile for Stage 2.
template <int PAIR_OFF>
__device__ __forceinline__ void subwarp4_emit_candidates(
    uint32_t hit_mask, const float (&acc)[4][4], bool valid, bool& ovf_flag,
    int32_t row_idx, int32_t global_k_base, int wn, int t,
    CandPair* __restrict__ d_cand, uint32_t* __restrict__ d_cand_cnt) {
    const int c = __popc(hit_mask);
    int excl = c;
    const int n1 = __shfl_up_sync(0xffffffffu, excl, 1, 4);
    if (t >= 1) excl += n1;
    const int n2 = __shfl_up_sync(0xffffffffu, excl, 2, 4);
    if (t >= 2) excl += n2;
    const int group_tot = __shfl_sync(0xffffffffu, excl, 3, 4);
    excl -= c;

    uint32_t base = 0u;
    if (valid && t == 0 && group_tot > 0) {
        base = atomicAdd(d_cand_cnt + row_idx, static_cast<uint32_t>(group_tot));
    }
    base = __shfl_sync(0xffffffffu, base, 0, 4);
    if (valid && group_tot > 0) {
        if (base + static_cast<uint32_t>(group_tot) > static_cast<uint32_t>(kCandMax)) {
            ovf_flag = true;
        }
        if (hit_mask != 0u && base < static_cast<uint32_t>(kCandMax)) {
            uint32_t wp = base + static_cast<uint32_t>(excl);
            CandPair* dst = d_cand + static_cast<int64_t>(row_idx) * kCandMax;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int32_t blk0 = global_k_base + wn * 32 + nt * 8 + t * 2;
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

// =========================================================================
// Kernel 0: Fast Path (max_vis_blocks <= 512) -> 0-compute ascending emit.
// =========================================================================
__global__ __launch_bounds__(kSelectThreads, 4)
void qsa_rev32k_fast_emit_kernel(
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

// =========================================================================
// Kernel 1a: Reverse-Latest-32K FP32 Scorer (Resident-Q + s_k[2] SMEM = 25,984 B)
// Grid = (num_q_tiles, n_strips): blockIdx.x = q_tile varies fastest so all Q-tiles
// share each L2-resident 1.0 MiB K-strip before advancing blockIdx.y.
// =========================================================================
__global__ __launch_bounds__(kIdxThreads, 2)
void qsa_rev32k_stage1a_scores_kernel(
    const uint4* __restrict__ q_idx_u4, const uint4* __restrict__ comp_k_u4,
    const int32_t* __restrict__ block_table, const float* __restrict__ head_weights_fp32,
    float* __restrict__ init_scores_fp32, int32_t num_rows, int32_t row_start_offset,
    int32_t seq_start_pos, int32_t max_vis_blocks, int32_t comp_page_size,
    int32_t max_blocks_per_seq, int32_t init_stride, int32_t strip_ktiles, float eff_scale) {
    __shared__ Rev32kResidentSmem smem;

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
    const int32_t kt_end_raw = kt_begin + strip_ktiles;
    const int32_t kt_end = (kt_end_raw < n_ktiles) ? kt_end_raw : n_ktiles;
    if (kt_begin >= kt_end) return;

    const int tid = static_cast<int>(threadIdx.x);
    load_resident_q_and_weights(
        smem, q_idx_u4, head_weights_fp32, row_start_offset, q_base, q_cnt, eff_scale, tid);
    if (tid < 16) {
        smem.s_vis[tid] = (tid < q_cnt)
                              ? compute_vis_blocks(seq_start_pos, row_start_offset, q_base + tid, max_vis_blocks)
                              : 0;
        smem.s_thresh[tid] = 0.0f;
    }
    resolve_ktile_rows(
        smem, 0, tile_init_start + kt_begin * kTileK, tile_max_vis,
        block_table, comp_page_size, max_blocks_per_seq, tid);
    __syncthreads();

    const int k_r_ld = tid >> 2, k_c8_ld = tid & 3, k_sc8_ld = k_c8_ld ^ ((k_r_ld >> 1) & 3);
    store_k_chunk32(smem, 0, k_r_ld, k_sc8_ld, fetch_k_chunk32(smem, 0, comp_k_u4, 0, k_r_ld, k_c8_ld));
    __syncthreads();

    const int warp = tid >> 5, lane = tid & 31, wm = warp >> 1, wn = warp & 1;
    const int i = lane & 7, j = lane >> 3, g = lane >> 2, t = lane & 3;
    const bool warp_q_active = (wm * 4 < q_cnt);
    const int q_r = wm * 16 + (j & 1) * 8 + i;
    const int k_r0 = wn * 32 + (j & 1) * 8 + i;
    const int k_r1 = wn * 32 + 16 + (j & 1) * 8 + i;
    const float w_lo = smem.s_w[wm * 16 + g], w_hi = smem.s_w[wm * 16 + g + 8];
    const bool is_head0 = ((g & 3) == 0);
    const int rq_lo = wm * 4 + (g >> 2), rq_hi = rq_lo + 2;
    const int32_t r_lo = q_base + rq_lo, r_hi = q_base + rq_hi;
    const int32_t vis_lo = (rq_lo < q_cnt) ? smem.s_vis[rq_lo] : 0;
    const int32_t vis_hi = (rq_hi < q_cnt) ? smem.s_vis[rq_hi] : 0;

    int cur_rb = 0, cur_kb = 0;
    for (int32_t kt = kt_begin; kt < kt_end; ++kt) {
        const int32_t local_k_base = kt * kTileK;
        const int32_t global_k_base = tile_init_start + local_k_base;
        const bool has_next_kt = (kt + 1 < kt_end);

        float acc[4][4];
        hmma_ktile_4head_scores_db(
            smem, comp_k_u4, block_table, comp_page_size, max_blocks_per_seq,
            acc, warp_q_active, q_r, k_r0, k_r1, w_lo, w_hi, j, tid,
            k_r_ld, k_c8_ld, k_sc8_ld, cur_rb, cur_kb,
            has_next_kt, global_k_base + kTileK, tile_max_vis);

        if (is_head0) {
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int32_t k_off = wn * 32 + nt * 8 + t * 2;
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

// =========================================================================
// Kernel 1b: Stage 1b Top-512 Init via 2-Pass 11-Bit FP32-MSB SMEM Histogram
//            (SMEM = 12,376 B, 2 HBM passes vs 25 -> 12x HBM traffic drop!)
// =========================================================================
template <bool DIRECT_OUTPUT>
__global__ __launch_bounds__(kSelectThreads, 2)
void qsa_rev32k_stage1b_select_kernel(
    const float* __restrict__ init_scores_fp32, CandPair* __restrict__ d_kept,
    float* __restrict__ d_thresh, uint32_t* __restrict__ d_cand_cnt,
    int32_t* __restrict__ out_sorted_blocks, int32_t num_rows, int32_t row_start_offset,
    int32_t seq_start_pos, int32_t max_vis_blocks, int32_t init_stride) {
    __shared__ uint32_t s_hist[kHistBins];             // 8,192 B (aliased with pivot/tie buffers)
    __shared__ int32_t s_out_blk[kTopK];               // 2,048 B
    __shared__ float s_out_sc[kTopK];                  // 2,048 B
    __shared__ uint32_t s_warp_u32[kSelectWarps + 1];  //    36 B (+slot 8 broadcast avoids WAR race)
    __shared__ float s_warp_f32[kSelectWarps + 1];     //    36 B (+slot 8 broadcast avoids WAR race)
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
    const int32_t n = vis - tile_init_start;
    const float* row = init_scores_fp32 + static_cast<int64_t>(r) * init_stride;

    const Stage1bItemStream item_stream{row, n, tile_init_start, tid};
    select_topk512_hist11_smem(
        item_stream, s_hist, s_out_sc, s_out_blk, s_warp_u32, s_warp_f32,
        s_pivot_bin, s_greater_cnt, s_write_pos, s_aux_pos, tid, warp, lane);

    if constexpr (DIRECT_OUTPUT) {
        bitonic_sort_512_asc(s_out_blk, tid);
        int32_t* out_row = out_sorted_blocks + static_cast<int64_t>(r) * kTopK;
        out_row[tid] = s_out_blk[tid];
        out_row[tid + 256] = s_out_blk[tid + 256];
    } else {
        const float tau_min = block_reduce_min_f32_256(
            fminf(s_out_sc[tid], s_out_sc[tid + 256]), s_warp_f32, warp, lane);
        CandPair* krow = d_kept + static_cast<int64_t>(r) * kTopK;
        krow[tid] = {s_out_sc[tid], s_out_blk[tid]};
        krow[tid + 256] = {s_out_sc[tid + 256], s_out_blk[tid + 256]};
        if (tid == 0) { d_thresh[r] = tau_min; d_cand_cnt[r] = 0u; }
    }
}

// =========================================================================
// Kernel 2: 64K Superblock Reverse Scan (Resident-Q + s_k[2] SMEM = 25,984 B)
// Grid = (num_q_tiles, n_strips): blockIdx.x = q_tile varies fastest so all Q-tiles
// share each L2-resident 1.0 MiB global K-strip [sb_start + ks*strip ..).
// =========================================================================
__global__ __launch_bounds__(kIdxThreads, 2)
void qsa_rev32k_stage2_scan_kernel(
    const uint4* __restrict__ q_idx_u4, const uint4* __restrict__ comp_k_u4,
    const int32_t* __restrict__ block_table, const float* __restrict__ head_weights_fp32,
    const float* __restrict__ d_thresh, CandPair* __restrict__ d_cand,
    uint32_t* __restrict__ d_cand_cnt, int32_t num_rows, int32_t row_start_offset,
    int32_t seq_start_pos, int32_t max_vis_blocks, int32_t comp_page_size,
    int32_t max_blocks_per_seq, int32_t sb_start, int32_t sb_end,
    int32_t strip_ktiles, float eff_scale) {
    __shared__ Rev32kResidentSmem smem;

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
    const int32_t kt_end_raw = kt_begin + strip_ktiles;
    const int32_t kt_end = (kt_end_raw < eff_ktiles) ? kt_end_raw : eff_ktiles;
    if (kt_begin >= kt_end) return;

    const int tid = static_cast<int>(threadIdx.x);
    load_resident_q_and_weights(
        smem, q_idx_u4, head_weights_fp32, row_start_offset, q_base, q_cnt, eff_scale, tid);
    if (tid < 16) {
        smem.s_thresh[tid] = (tid < q_cnt) ? __ldg(d_thresh + q_base + tid) : kMaxFiniteF32;
        smem.s_vis[tid] = 0;
    }
    resolve_ktile_rows(
        smem, 0, sb_start + kt_begin * kTileK, eff_end,
        block_table, comp_page_size, max_blocks_per_seq, tid);
    __syncthreads();

    const int k_r_ld = tid >> 2, k_c8_ld = tid & 3, k_sc8_ld = k_c8_ld ^ ((k_r_ld >> 1) & 3);
    store_k_chunk32(smem, 0, k_r_ld, k_sc8_ld, fetch_k_chunk32(smem, 0, comp_k_u4, 0, k_r_ld, k_c8_ld));
    __syncthreads();

    const int warp = tid >> 5, lane = tid & 31, wm = warp >> 1, wn = warp & 1;
    const int i = lane & 7, j = lane >> 3, g = lane >> 2, t = lane & 3;
    const bool warp_q_active = (wm * 4 < q_cnt);
    const int q_r = wm * 16 + (j & 1) * 8 + i;
    const int k_r0 = wn * 32 + (j & 1) * 8 + i;
    const int k_r1 = wn * 32 + 16 + (j & 1) * 8 + i;
    const float w_lo = smem.s_w[wm * 16 + g], w_hi = smem.s_w[wm * 16 + g + 8];
    const bool is_head0 = ((g & 3) == 0);
    const int rq_lo = wm * 4 + (g >> 2), rq_hi = rq_lo + 2;
    const int32_t r_lo = q_base + rq_lo, r_hi = q_base + rq_hi;
    const float thr_lo = (rq_lo < q_cnt) ? smem.s_thresh[rq_lo] : kMaxFiniteF32;
    const float thr_hi = (rq_hi < q_cnt) ? smem.s_thresh[rq_hi] : kMaxFiniteF32;
    bool ovf_lo = false, ovf_hi = false;

    int cur_rb = 0, cur_kb = 0;
    for (int32_t kt = kt_begin; kt < kt_end; ++kt) {
        const int32_t global_k_base = sb_start + kt * kTileK;
        const bool has_next_kt = (kt + 1 < kt_end);

        float acc[4][4];
        hmma_ktile_4head_scores_db(
            smem, comp_k_u4, block_table, comp_page_size, max_blocks_per_seq,
            acc, warp_q_active, q_r, k_r0, k_r1, w_lo, w_hi, j, tid,
            k_r_ld, k_c8_ld, k_sc8_ld, cur_rb, cur_kb,
            has_next_kt, global_k_base + kTileK, eff_end);

        uint32_t hit_lo = 0u, hit_hi = 0u;
        const bool lo_valid = is_head0 && (rq_lo < q_cnt) && !ovf_lo;
        const bool hi_valid = is_head0 && (rq_hi < q_cnt) && !ovf_hi;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int32_t blk0 = global_k_base + wn * 32 + nt * 8 + t * 2;
            if (lo_valid) {
                if (blk0 < eff_end && acc[nt][0] > thr_lo) hit_lo |= (1u << (nt * 2));
                if (blk0 + 1 < eff_end && acc[nt][1] > thr_lo) hit_lo |= (1u << (nt * 2 + 1));
            }
            if (hi_valid) {
                if (blk0 < eff_end && acc[nt][2] > thr_hi) hit_hi |= (1u << (nt * 2));
                if (blk0 + 1 < eff_end && acc[nt][3] > thr_hi) hit_hi |= (1u << (nt * 2 + 1));
            }
        }
        subwarp4_emit_candidates<0>(hit_lo, acc, lo_valid, ovf_lo, r_lo, global_k_base, wn, t, d_cand, d_cand_cnt);
        subwarp4_emit_candidates<2>(hit_hi, acc, hi_valid, ovf_hi, r_hi, global_k_base, wn, t, d_cand, d_cand_cnt);
    }
}

// =========================================================================
// Kernel 3a: Stage 3 Merge / Tighten (SMEM = 20,572 B <= 25,536 B)
// =========================================================================
__global__ __launch_bounds__(kSelectThreads, 2)
void qsa_rev32k_stage3_merge_kernel(
    CandPair* __restrict__ d_kept, const CandPair* __restrict__ d_cand,
    float* __restrict__ d_thresh, uint32_t* __restrict__ d_cand_cnt,
    int32_t* __restrict__ d_ovf_rows, uint32_t* __restrict__ d_ovf_count, int32_t num_rows) {
    __shared__ float s_sc[kMergeCap];                  // 10,240 B
    __shared__ int32_t s_blk[kMergeCap];               // 10,240 B
    __shared__ uint32_t s_warp_u32[kSelectWarps + 1];  //     36 B (+slot 8 broadcast avoids WAR race)
    __shared__ float s_warp_f32[kSelectWarps + 1];     //     36 B (+slot 8 broadcast avoids WAR race)
    __shared__ uint32_t s_write_pos;              //      4 B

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
    bool exact_gt_only = false;
    float strict_cut = 0.0f, tau = lo0;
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
                krow[wp] = {sc, s_blk[i]};
                emitted_min = fminf(emitted_min, sc);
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
                        krow[wp] = {sc, s_blk[i]};
                        emitted_min = fminf(emitted_min, sc);
                    }
                }
            }
        }
    }

    const float tau_min = block_reduce_min_f32_256(emitted_min, s_warp_f32, warp, lane);
    if (tid == 0) { d_thresh[r] = tau_min; d_cand_cnt[r] = 0u; }
}

// =========================================================================
// Kernel 3b: Unconditional Zero-Host-Sync OverflowRecompute
// Grid = min(num_rows, 224), Block = 256, SMEM = 17,496 B <= 25,536 B.
// =========================================================================
__device__ __forceinline__ float eval_overflow_block_score_16t(
    int32_t blk, int32_t eff_end, const uint4* __restrict__ comp_k_u4,
    const int32_t* __restrict__ block_table, int32_t comp_page_size, int32_t max_blocks_per_seq,
    const uint4 (*s_q_row)[16], const float* s_w_row, int hl, uint32_t hw_mask) {
    uint4 kv = make_uint4(0u, 0u, 0u, 0u);
    if (blk < eff_end) {
        const int64_t kr = resolve_k_row(blk, block_table, comp_page_size, max_blocks_per_seq);
        if (kr >= 0LL) kv = __ldg(comp_k_u4 + kr * 16 + hl);
    }
    float d0 = dot8_half_u4(s_q_row[0][hl], kv), d1 = dot8_half_u4(s_q_row[1][hl], kv);
    float d2 = dot8_half_u4(s_q_row[2][hl], kv), d3 = dot8_half_u4(s_q_row[3][hl], kv);
#pragma unroll
    for (int off = 8; off >= 1; off >>= 1) {
        d0 += __shfl_xor_sync(hw_mask, d0, off, 16);
        d1 += __shfl_xor_sync(hw_mask, d1, off, 16);
        d2 += __shfl_xor_sync(hw_mask, d2, off, 16);
        d3 += __shfl_xor_sync(hw_mask, d3, off, 16);
    }
    const float sum = fmaf(fmaxf(d0, 0.0f), s_w_row[0],
                      fmaf(fmaxf(d1, 0.0f), s_w_row[1],
                      fmaf(fmaxf(d2, 0.0f), s_w_row[2], fmaxf(d3, 0.0f) * s_w_row[3])));
    return sanitize_nonneg_score(sum);
}

struct Stage3bItemStream {
    const float* s_kept_sc;
    const int32_t* s_kept_blk;
    const uint4* __restrict__ comp_k_u4;
    const int32_t* __restrict__ block_table;
    int32_t comp_page_size;
    int32_t max_blocks_per_seq;
    const uint4 (*s_q_row)[16];
    const float* s_w_row;
    int32_t sb_start;
    int32_t eff_end;
    int32_t eff_end_pad;
    float tau_prev;
    int tid;
    int hw;
    int hl;
    uint32_t hw_mask;

    template <typename Fn>
    __device__ __forceinline__ void for_each(Fn& fn) const {
        for (int s = 0; s < 2; ++s) {
            const int idx = tid + s * 256;
            fn(s_kept_sc[idx], s_kept_blk[idx]);
        }
        for (int32_t blk = sb_start + hw; blk < eff_end_pad; blk += 16) {
            const float sc = eval_overflow_block_score_16t(
                blk, eff_end, comp_k_u4, block_table, comp_page_size, max_blocks_per_seq,
                s_q_row, s_w_row, hl, hw_mask);
            if (blk < eff_end && hl == 0 && sc > tau_prev) {
                fn(sc, blk);
            }
        }
    }
};

__global__ __launch_bounds__(kSelectThreads, 2)
void qsa_rev32k_stage3b_overflow_kernel(
    const uint4* __restrict__ q_idx_u4, const uint4* __restrict__ comp_k_u4,
    const int32_t* __restrict__ block_table, const float* __restrict__ head_weights_fp32,
    CandPair* __restrict__ d_kept, float* __restrict__ d_thresh,
    uint32_t* __restrict__ d_cand_cnt, const int32_t* __restrict__ d_ovf_rows,
    const uint32_t* __restrict__ d_ovf_count, int32_t num_rows, int32_t row_start_offset,
    int32_t seq_start_pos, int32_t max_vis_blocks, int32_t comp_page_size,
    int32_t max_blocks_per_seq, int32_t sb_start, int32_t sb_end, float eff_scale) {
    __shared__ uint32_t s_hist[kHistBins];         // 8,192 B (aliased with pivot/tie buffers)
    __shared__ float s_kept_sc[kTopK];             // 2,048 B
    __shared__ int32_t s_kept_blk[kTopK];          // 2,048 B
    __shared__ float s_out_sc[kTopK];              // 2,048 B
    __shared__ int32_t s_out_blk[kTopK];           // 2,048 B
    __shared__ __align__(16) uint4 s_q_row[4][16]; // 1,024 B (4 heads x 128 FP16)
    __shared__ float s_w_row[4];                       //    16 B
    __shared__ uint32_t s_warp_u32[kSelectWarps + 1];  //    36 B (+slot 8 broadcast avoids WAR race)
    __shared__ float s_warp_f32[kSelectWarps + 1];     //    36 B (+slot 8 broadcast avoids WAR race)
    __shared__ uint32_t s_pivot_bin, s_greater_cnt, s_write_pos, s_aux_pos;

    const uint32_t ovf_n = *d_ovf_count;
    if (blockIdx.x >= ovf_n) return;

    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int hw = tid >> 4, hl = tid & 15;
    const uint32_t hw_mask = (tid & 16) ? 0xFFFF0000u : 0x0000FFFFu;

    for (uint32_t oi = blockIdx.x; oi < ovf_n; oi += gridDim.x) {
        const int32_t r = d_ovf_rows[oi];
        const int32_t q_base = r & ~15;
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
        const int32_t eff_end_pad = sb_start + (((eff_end - sb_start) + 15) & ~15);
        const float tau_prev = d_thresh[r];

        if (tid < 64) {
            const int64_t q_row = static_cast<int64_t>(row_start_offset + r) * 4 + (tid >> 4);
            s_q_row[tid >> 4][tid & 15] = __ldg(q_idx_u4 + q_row * 16 + (tid & 15));
        }
        if (tid < 4) {
            const float wv = (head_weights_fp32 != nullptr)
                                 ? __ldg(head_weights_fp32 +
                                         static_cast<int64_t>(row_start_offset + r) * 4 + tid)
                                 : 1.0f;
            s_w_row[tid] = wv * eff_scale;
        }
        CandPair* krow = d_kept + static_cast<int64_t>(r) * kTopK;
        const CandPair kp0 = krow[tid], kp1 = krow[tid + 256];
        s_kept_sc[tid] = kp0.score; s_kept_blk[tid] = kp0.blk;
        s_kept_sc[tid + 256] = kp1.score; s_kept_blk[tid + 256] = kp1.blk;

        const Stage3bItemStream item_stream{
            s_kept_sc, s_kept_blk, comp_k_u4, block_table,
            comp_page_size, max_blocks_per_seq, s_q_row, s_w_row,
            sb_start, eff_end, eff_end_pad, tau_prev, tid, hw, hl, hw_mask};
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

// =========================================================================
// Kernel 4: Final Epilogue (512-element SMEM bitonic sort -> ascending I32)
// =========================================================================
__global__ __launch_bounds__(kSelectThreads, 4)
void qsa_rev32k_epilogue_sort_kernel(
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
    sh_blk[tid] = krow[tid].blk;
    sh_blk[tid + 256] = krow[tid + 256].blk;
    __syncthreads();
    bitonic_sort_512_asc(sh_blk, tid);
    out_row[tid] = sh_blk[tid];
    out_row[tid + 256] = sh_blk[tid + 256];
}

// Per-device SM75 64 KiB SMEM carveout guard (atomic, never invoked during CUDA Graph capture).
std::atomic<uint8_t> g_rev32k_carveout_set[64] = {};

void ensure_rev32k_carveout_once(cudaStream_t cu_stream) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) return;
    const int slot = dev & 63;
    if (g_rev32k_carveout_set[slot].load(std::memory_order_acquire) != 0u) return;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(cu_stream, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
        return;
    }
    (void)cudaFuncSetAttribute(qsa_rev32k_stage1a_scores_kernel,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaFuncSetAttribute(qsa_rev32k_stage1b_select_kernel<true>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaFuncSetAttribute(qsa_rev32k_stage1b_select_kernel<false>,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaFuncSetAttribute(qsa_rev32k_stage2_scan_kernel,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaFuncSetAttribute(qsa_rev32k_stage3_merge_kernel,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaFuncSetAttribute(qsa_rev32k_stage3b_overflow_kernel,
                               cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaGetLastError();
    g_rev32k_carveout_set[slot].store(1u, std::memory_order_release);
}

}  // namespace

extern "C" Sm75Status sm75_qsa_indexer_rev32k_workspace_bytes(
    int32_t max_row_chunk, int32_t max_vis_blocks, uint64_t* out_bytes) {
    if (out_bytes == nullptr || max_row_chunk < 0 || max_vis_blocks < 0) {
        return SM75_ERR_INVALID_ARG;
    }
    *out_bytes = compute_workspace_layout(max_row_chunk, max_vis_blocks).total_bytes;
    return SM75_OK;
}

extern "C" Sm75Status sm75_qsa_indexer_rev32k_topk512_fp16(
    const void* q_idx_fp16, const void* comp_k_cache_fp16, const int32_t* block_table,
    const void* head_weights_fp32_opt, int32_t* out_sorted_blocks_i32,
    void* workspace, uint64_t workspace_bytes, int32_t num_rows, int32_t row_start_offset,
    int32_t seq_start_pos, int32_t max_vis_blocks, int32_t comp_page_size,
    int32_t max_blocks_per_seq, int32_t idx_dim, float scale, void* stream) {
    if (num_rows < 0 || row_start_offset < 0 || seq_start_pos < 0 ||
        max_vis_blocks < 0 || max_blocks_per_seq < 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (idx_dim != kIdxDim) return SM75_ERR_UNSUPPORTED;
    if (block_table != nullptr && comp_page_size <= 0) return SM75_ERR_INVALID_ARG;
    if (num_rows == 0) return SM75_OK;
    if (out_sorted_blocks_i32 == nullptr) return SM75_ERR_INVALID_ARG;

    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    const int32_t eff_max_vis =
        compute_vis_blocks(seq_start_pos, row_start_offset, num_rows - 1, max_vis_blocks);

    if (max_vis_blocks <= kTopK || eff_max_vis <= kTopK) {
        qsa_rev32k_fast_emit_kernel<<<
            static_cast<unsigned int>(num_rows), kSelectThreads, 0, cu_stream>>>(
            out_sorted_blocks_i32, num_rows, row_start_offset, seq_start_pos, max_vis_blocks);
        return (cudaGetLastError() == cudaSuccess) ? SM75_OK : SM75_ERR_CUDA;
    }

    if (q_idx_fp16 == nullptr || comp_k_cache_fp16 == nullptr ||
        !is_aligned_16(q_idx_fp16) || !is_aligned_16(comp_k_cache_fp16)) {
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

    const uint4* q_idx_u4 = static_cast<const uint4*>(q_idx_fp16);
    const uint4* comp_k_u4 = static_cast<const uint4*>(comp_k_cache_fp16);
    const float* head_weights_fp32 = static_cast<const float*>(head_weights_fp32_opt);
    const float eff_scale = (scale > 0.0f) ? scale : 1.0f;

    ensure_rev32k_carveout_once(cu_stream);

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
    qsa_rev32k_stage1a_scores_kernel<<<grid_1a, kIdxThreads, 0, cu_stream>>>(
        q_idx_u4, comp_k_u4, block_table, head_weights_fp32, d_init_scores,
        num_rows, row_start_offset, seq_start_pos, max_vis_blocks,
        comp_page_size, max_blocks_per_seq, lay.init_stride, strip_ktiles_1a, eff_scale);
    if (cudaGetLastError() != cudaSuccess) return SM75_ERR_CUDA;

    if (eff_max_vis <= kWInit) {
        qsa_rev32k_stage1b_select_kernel<true><<<
            static_cast<unsigned int>(num_rows), kSelectThreads, 0, cu_stream>>>(
            d_init_scores, nullptr, nullptr, nullptr, out_sorted_blocks_i32,
            num_rows, row_start_offset, seq_start_pos, max_vis_blocks, lay.init_stride);
        return (cudaGetLastError() == cudaSuccess) ? SM75_OK : SM75_ERR_CUDA;
    }

    qsa_rev32k_stage1b_select_kernel<false><<<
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
        qsa_rev32k_stage2_scan_kernel<<<grid_2, kIdxThreads, 0, cu_stream>>>(
            q_idx_u4, comp_k_u4, block_table, head_weights_fp32, d_thresh, d_cand, d_cand_cnt,
            num_rows, row_start_offset, seq_start_pos, max_vis_blocks,
            comp_page_size, max_blocks_per_seq, sb_start, sb_end, strip_ktiles_2, eff_scale);
        if (cudaGetLastError() != cudaSuccess) return SM75_ERR_CUDA;

        if (cudaMemsetAsync(d_ovf_count, 0, sizeof(uint32_t), cu_stream) != cudaSuccess) {
            return SM75_ERR_CUDA;
        }

        qsa_rev32k_stage3_merge_kernel<<<
            static_cast<unsigned int>(num_rows), kSelectThreads, 0, cu_stream>>>(
            d_kept, d_cand, d_thresh, d_cand_cnt, d_ovf_rows, d_ovf_count, num_rows);
        if (cudaGetLastError() != cudaSuccess) return SM75_ERR_CUDA;

        qsa_rev32k_stage3b_overflow_kernel<<<ovf_grid, kSelectThreads, 0, cu_stream>>>(
            q_idx_u4, comp_k_u4, block_table, head_weights_fp32,
            d_kept, d_thresh, d_cand_cnt, d_ovf_rows, d_ovf_count,
            num_rows, row_start_offset, seq_start_pos, max_vis_blocks,
            comp_page_size, max_blocks_per_seq, sb_start, sb_end, eff_scale);
        if (cudaGetLastError() != cudaSuccess) return SM75_ERR_CUDA;
    }

    qsa_rev32k_epilogue_sort_kernel<<<
        static_cast<unsigned int>(num_rows), kSelectThreads, 0, cu_stream>>>(
        d_kept, out_sorted_blocks_i32, num_rows, row_start_offset, seq_start_pos, max_vis_blocks);
    return (cudaGetLastError() == cudaSuccess) ? SM75_OK : SM75_ERR_CUDA;
}
