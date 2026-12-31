// SPDX-License-Identifier: Apache-2.0
// Pure C-ABI SM75 QSA 128K-1M Sparse Prefill (Contract C-101):
//   1. sm75_qsa_plan_direct_bq4_dcp2   : 128T, 0-atomic 2-stage coRank Merge-Path Bq=4 planner
//                                        (SMEM = 18,632 B <= 21 KiB -> 3 CTAs/SM, uint8_t DCP2 masks)
//   2. sm75_qsa_flash_bq4_g8_bn32_ptx  : 256T (8 warps), Bq=4, G=8 (BM=32), BN=32, D=256 (BK=128 2-phase)
//                                        native SM75 PTX ldmatrix + mma.m16n8k8.row.col.f32.f16.f16.f32,
//                                        XOR-swizzled shQ/shKV, branchless register FP8 E4M3fn -> FP16x2,
//                                        ex2.approx.ftz.f32, double-buffered page-table meta + K/V prefetch,
//                                        Carveout=100 (64 KiB SMEM -> true 2 CTAs/SM),
//                                        reading pos%2 DCP=2 physical pages ({2b, 2b+1}),
//                                        emitting FP16 local_o + float2{max_log2, sum}
//                                        (SMEM = 28,744 B <= 29,696 B -> 2 CTAs/SM, <= 112 regs/thd).
//   3. sm75_qsa_flash_bq4_g8_bn32_headsplit_ptx : companion Head-Split [2, out_row_stride, q_h/2, 256]
//                                        output + [2, out_row_stride, q_h/2, 2] LSE sharing the exact
//                                        templated kernel body (zero duplication) for half-bandwidth DCP2.
//
// SM75 Hard Invariants:
//   - Strictly 0 B LMEM + 0 B STACK (no dynamic local arrays, no libdevice calls, no double math)
//   - 100% lossless FP16+FP32 math, 100% CUDA Graph safe, zero PyTorch / Python deps.

#include "../include/sm75_aot.h"

#include <atomic>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

namespace {

constexpr int kPlanThreads = 128;       // 4 warps = 4 queries (Bq=4)
constexpr int kPlanMaxRowBlocks = 516;  // covers top_k_blocks <= 512 + tail blocks
constexpr int kPlanMaxPairBlocks = kPlanMaxRowBlocks * 2;  // 1032

constexpr int kFlashThreads = 256;      // 8 warps: wm in 0..1, wn in 0..3
constexpr int kFlashHeadDim = 256;
constexpr int kFlashBn = 32;            // 16 compressed blocks x 2 DCP2 local sub-tokens = 32 KV tokens
constexpr int kFlashBlocksPerTile = 16;
constexpr float kLog2E = 1.44269504088896340736f;

constexpr size_t kPlanSmemBytes =
    sizeof(int32_t) * 4 * kPlanMaxRowBlocks +
    sizeof(int32_t) * 2 * kPlanMaxPairBlocks +
    sizeof(uint8_t) * 2 * kPlanMaxPairBlocks +
    sizeof(int32_t) * (4 + 2 + 4 + 4);
static_assert(kPlanSmemBytes == 18632 && kPlanSmemBytes <= 21 * 1024,
              "sm75_qsa_plan_direct_bq4_dcp2 SMEM must stay <= 21 KiB (3 CTAs/SM)");

constexpr size_t kFlashSmemBytes =
    sizeof(__half) * 32 * 256 +   // qOut union (shQ[32][256] / outStage[32][128]) = 16,384 B
    sizeof(__half) * 32 * 128 +   // shKV[32][128] = 8,192 B
    sizeof(__half) * 32 * 40 +    // shP[32][40] = 2,560 B
    sizeof(float) * 2 * 16 * 4 +  // shTmpMax[2][16][4] = 512 B
    sizeof(float) * 2 * 16 * 4 +  // shTmpSum[2][16][4] = 512 B
    sizeof(int64_t) * 2 * 32 +    // shTokOff[2][32] = 512 B
    sizeof(uint8_t) * 2 * 32 +    // shTokMask[2][32] = 64 B
    sizeof(uint32_t) * 2;         // shTileOrMask[2] = 8 B
static_assert(kFlashSmemBytes == 28744 && kFlashSmemBytes <= 29696,
              "sm75_qsa_flash_bq4_g8_bn32_ptx SMEM must stay <= 29,696 B (2 CTAs/SM)");

__host__ __forceinline__ bool is_aligned_8(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 7u) == 0u;
}

__host__ __forceinline__ bool is_aligned_16(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
}

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ uint32_t half2_to_u32(__half2 h) {
    __half2_raw raw = h;
    return static_cast<uint32_t>(raw.x) | (static_cast<uint32_t>(raw.y) << 16);
}

__device__ __forceinline__ float ptx_exp2_f32(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

// Branchless register-only OCP FP8 E4M3fn -> FP16x2 conversion (0 B SMEM LUT, bit-exact for all 254 finite codes).
// Maps sign (bit 7) -> FP16 sign (bit 15), 7-bit (exp<<3|mant) -> FP16 (exp<<10|mant<<7), then multiplies by 2^8 = 256.0h
// via non-FTZ mul.rn.f16x2 so both normal (exp 1..15) and subnormal (exp 0, mant 1..7) rescale exactly to 2^(e-7) / 2^-9.
__device__ __forceinline__ uint32_t fp8x2_e4m3fn_to_half2_u32(uint32_t pair_low_bytes) {
    const uint32_t raw = ((pair_low_bytes & 0x00800080u) << 8) |
                         ((pair_low_bytes & 0x007F007Fu) << 7);
    const uint32_t scale256 = 0x5C005C00u;  // half2(256.0h, 256.0h)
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

__device__ __forceinline__ void ldsm_x4_bq4(
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, const void* p) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
        : "r"(smem_u32(p)));
}

__device__ __forceinline__ void ldsm_x2_bq4(uint32_t& b0, uint32_t& b1, const void* p) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
        : "=r"(b0), "=r"(b1)
        : "r"(smem_u32(p)));
}

__device__ __forceinline__ void ldsm_x4_trans_bq4(
    uint32_t& b0, uint32_t& b1, uint32_t& b2, uint32_t& b3, const void* p) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3)
        : "r"(smem_u32(p)));
}

__device__ __forceinline__ void mma1688_f32_bq4(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t b0) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(b0));
}

template <int Q_C8_OFF>
__device__ __forceinline__ void qk_phase_mma_bq4(
    float& s0, float& s1, float& s2, float& s3,
    const __half (&shQ)[32][256], const __half (&shKV)[32][128],
    int qr_base, int kr_base, int lane) {
#pragma unroll
    for (int d8 = 0; d8 < 16; d8 += 2) {
        uint32_t qa0, qa1, qa2, qa3, kb0, kb1;
        const int qc8 = ((Q_C8_OFF + d8) + (lane >> 4)) ^ (qr_base & 7);
        const int kc8 = (d8 + ((lane >> 3) & 1)) ^ (kr_base & 7);
        ldsm_x4_bq4(qa0, qa1, qa2, qa3, &shQ[qr_base][qc8 << 3]);
        ldsm_x2_bq4(kb0, kb1, &shKV[kr_base][kc8 << 3]);
        mma1688_f32_bq4(s0, s1, s2, s3, qa0, qa1, kb0);
        mma1688_f32_bq4(s0, s1, s2, s3, qa2, qa3, kb1);
    }
}

template <int BASE_J>
__device__ __forceinline__ void pv_phase_mma_bq4(
    float (&o_acc)[8][4], const __half (&shP)[32][40], const __half (&shKV)[32][128],
    int p_row, int wn, int lane) {
#pragma unroll
    for (int kb = 0; kb < 32; kb += 16) {
        uint32_t pa0, pa1, pa2, pa3;
        ldsm_x4_bq4(pa0, pa1, pa2, pa3, &shP[p_row][kb + (lane >> 4) * 8]);
        {
            uint32_t vb0, vb1, vb2, vb3;
            const int vr = kb + (lane & 7);
            const int vc8 = (wn * 4 + (lane >> 3)) ^ (vr & 7);
            ldsm_x4_trans_bq4(vb0, vb1, vb2, vb3, &shKV[vr][vc8 << 3]);
            mma1688_f32_bq4(o_acc[BASE_J + 0][0], o_acc[BASE_J + 0][1], o_acc[BASE_J + 0][2], o_acc[BASE_J + 0][3], pa0, pa1, vb0);
            mma1688_f32_bq4(o_acc[BASE_J + 1][0], o_acc[BASE_J + 1][1], o_acc[BASE_J + 1][2], o_acc[BASE_J + 1][3], pa0, pa1, vb1);
            mma1688_f32_bq4(o_acc[BASE_J + 2][0], o_acc[BASE_J + 2][1], o_acc[BASE_J + 2][2], o_acc[BASE_J + 2][3], pa0, pa1, vb2);
            mma1688_f32_bq4(o_acc[BASE_J + 3][0], o_acc[BASE_J + 3][1], o_acc[BASE_J + 3][2], o_acc[BASE_J + 3][3], pa0, pa1, vb3);
        }
        {
            uint32_t vb0, vb1, vb2, vb3;
            const int vr = kb + 8 + (lane & 7);
            const int vc8 = (wn * 4 + (lane >> 3)) ^ (vr & 7);
            ldsm_x4_trans_bq4(vb0, vb1, vb2, vb3, &shKV[vr][vc8 << 3]);
            mma1688_f32_bq4(o_acc[BASE_J + 0][0], o_acc[BASE_J + 0][1], o_acc[BASE_J + 0][2], o_acc[BASE_J + 0][3], pa2, pa3, vb0);
            mma1688_f32_bq4(o_acc[BASE_J + 1][0], o_acc[BASE_J + 1][1], o_acc[BASE_J + 1][2], o_acc[BASE_J + 1][3], pa2, pa3, vb1);
            mma1688_f32_bq4(o_acc[BASE_J + 2][0], o_acc[BASE_J + 2][1], o_acc[BASE_J + 2][2], o_acc[BASE_J + 2][3], pa2, pa3, vb2);
            mma1688_f32_bq4(o_acc[BASE_J + 3][0], o_acc[BASE_J + 3][1], o_acc[BASE_J + 3][2], o_acc[BASE_J + 3][3], pa2, pa3, vb3);
        }
    }
}

__device__ __forceinline__ void co_rank_i32(
    const int32_t* A, int n0,
    const int32_t* B, int n1,
    int d, int& i_out, int& j_out) {
    int lo = (d > n1) ? (d - n1) : 0;
    int hi = (d < n0) ? d : n0;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        const int j = d - mid;
        if (A[mid] <= B[j - 1]) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    i_out = lo;
    j_out = d - lo;
}

__device__ __forceinline__ uint8_t compute_dcp2_mask8(
    int32_t blk, uint32_t m4, const int32_t* sh_qpos, bool has_qpos, int32_t dcp_rank) {
    if (!has_qpos) {
        return static_cast<uint8_t>(m4 | (m4 << 4));
    }
    const int64_t pos0 = (static_cast<int64_t>(blk) << 2) + dcp_rank;
    const int64_t pos1 = pos0 + 2LL;
    uint32_t m8 = 0u;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        if ((m4 >> q) & 1u) {
            const int64_t qp = static_cast<int64_t>(sh_qpos[q]);
            if (pos0 <= qp) {
                m8 |= (1u << q);
            }
            if (pos1 <= qp) {
                m8 |= (1u << (4 + q));
            }
        }
    }
    return static_cast<uint8_t>(m8);
}

// =========================================================================
// Kernel 1: sm75_qsa_plan_direct_bq4_dcp2
// 128 threads (4 warps), SMEM = 18,632 B <= 21 KiB (3 CTAs/SM), ZERO atomics.
// Reads strictly ascending sorted_block_indices [num_queries, top_k_blocks] (<0 ignored),
// optionally unions open-tail block (q_pos >> 2) with exact causal DCP2 sub-token masks,
// executes 2-stage binary-search coRank Merge-Path union across Bq=4 consecutive queries,
// emits strictly ascending plan_blocks [num_groups, max_union_blocks],
// compact uint8_t plan_masks8 [num_groups, max_union_blocks] where bit (sub*4 + q) indicates
// query q in {0..3} attends DCP2 local sub-token 2*b + sub (global 4*b + 2*sub + dcp_rank),
// and plan_counts[g] (<0 on overflow or unsorted/oversized input for safe caller fallback).
// =========================================================================
__global__ __launch_bounds__(kPlanThreads, 3)
void qsa_plan_direct_bq4_dcp2_kernel(
    const int32_t* __restrict__ sorted_block_indices,
    const int32_t* __restrict__ query_positions,
    int32_t num_queries,
    int32_t top_k_blocks,
    int32_t dcp_rank,
    int32_t* __restrict__ plan_blocks,
    uint8_t* __restrict__ plan_masks8,
    int32_t* __restrict__ plan_counts,
    int32_t max_union_blocks) {
    __shared__ int32_t shRowBlocks[4][kPlanMaxRowBlocks];
    __shared__ int32_t shPairBlocks[2][kPlanMaxPairBlocks];
    __shared__ uint8_t shPairMasks[2][kPlanMaxPairBlocks];
    __shared__ int32_t shRowCnt[4];
    __shared__ int32_t shPairCnt[2];
    __shared__ int32_t shWarpOff[4];
    __shared__ int32_t shQPos[4];

    const int32_t g = static_cast<int32_t>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;   // 0..3
    const int lane = tid & 31;
    const uint32_t lane_lt_mask = (1u << lane) - 1u;
    const bool has_qpos = (query_positions != nullptr);

    // Stage 1: Compact non-negative block IDs per query row into shRowBlocks[warp],
    // union open-tail block (q_pos >> 2) when query_positions != nullptr, and verify strict order.
    bool fast_ok = (top_k_blocks <= kPlanMaxRowBlocks);
    int32_t my_cnt = 0;
    const int32_t row = g * 4 + warp;
    int32_t q_pos = -1;
    if (has_qpos && row < num_queries) {
        q_pos = __ldg(query_positions + row);
    }
    if (lane == 0) {
        shQPos[warp] = q_pos;
    }
    if (fast_ok && row < num_queries) {
        const int32_t* row_sel =
            sorted_block_indices + static_cast<int64_t>(row) * top_k_blocks;
        for (int32_t base = 0; base < top_k_blocks; base += 32) {
            const int32_t j = base + lane;
            int32_t blk = -1;
            bool valid = false;
            if (j < top_k_blocks) {
                blk = __ldg(row_sel + j);
                valid = (blk >= 0);
            }
            const uint32_t ballot = __ballot_sync(0xffffffffu, valid);
            if (ballot != 0u) {
                const int32_t added = __popc(ballot);
                if (my_cnt + added > kPlanMaxRowBlocks) {
                    fast_ok = false;
                } else if (valid) {
                    const int32_t dst = my_cnt + __popc(ballot & lane_lt_mask);
                    shRowBlocks[warp][dst] = blk;
                }
                my_cnt += added;
            }
        }
        __syncwarp();
        if (fast_ok && has_qpos && q_pos >= 0) {
            const int32_t tail_blk = q_pos >> 2;
            const bool need_append = (my_cnt == 0) || (shRowBlocks[warp][my_cnt - 1] < tail_blk);
            if (need_append) {
                if (my_cnt < kPlanMaxRowBlocks) {
                    if (lane == 0) {
                        shRowBlocks[warp][my_cnt] = tail_blk;
                    }
                    __syncwarp();
                    ++my_cnt;
                } else {
                    fast_ok = false;
                }
            }
        }
        for (int32_t i = lane; i < my_cnt - 1; i += 32) {
            if (shRowBlocks[warp][i] >= shRowBlocks[warp][i + 1]) {
                fast_ok = false;
            }
        }
    }
    if (lane == 0) {
        shRowCnt[warp] = my_cnt;
    }
    if (__syncthreads_or(!fast_ok)) {
        if (tid == 0) {
            plan_counts[g] = -1;
        }
        return;
    }

    // Stage 2a: Two parallel 64-thread coRank Merge-Path unions:
    //   pair 0 = merge(row 0, row 1), pair 1 = merge(row 2, row 3).
    const int pi = warp >> 1;              // 0..1
    const int pair_warp = warp & 1;        // 0..1
    const int pair_tid = (pair_warp << 5) | lane;  // 0..63
    const int pn0 = shRowCnt[pi * 2 + 0];
    const int pn1 = shRowCnt[pi * 2 + 1];
    const int pM = pn0 + pn1;
    const int32_t* pA = shRowBlocks[pi * 2 + 0];
    const int32_t* pB = shRowBlocks[pi * 2 + 1];

    int pI0 = 0, pJ0 = 0, pI1 = 0, pJ1 = 0;
    int pLocCnt = 0;
    if (pM > 0) {
        const int pChunk = (pM + 63) >> 6;
        const int pd0 = (pair_tid * pChunk < pM) ? (pair_tid * pChunk) : pM;
        const int pd1 = (pd0 + pChunk < pM) ? (pd0 + pChunk) : pM;
        co_rank_i32(pA, pn0, pB, pn1, pd0, pI0, pJ0);
        co_rank_i32(pA, pn0, pB, pn1, pd1, pI1, pJ1);
        int i = pI0;
        int j = pJ0;
        while (i < pI1 || j < pJ1) {
            const bool take_a = (i < pI1) && (j == pJ1 || pA[i] <= pB[j]);
            if (take_a) {
                ++pLocCnt;
                ++i;
            } else {
                if (!(i > 0 && pA[i - 1] == pB[j])) {
                    ++pLocCnt;
                }
                ++j;
            }
        }
    }

    int pScan = pLocCnt;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int v = __shfl_up_sync(0xffffffffu, pScan, off);
        if (lane >= off) {
            pScan += v;
        }
    }
    if (lane == 31) {
        shWarpOff[warp] = pScan;
    }
    __syncthreads();

    if (pair_tid == 0) {
        shPairCnt[pi] = shWarpOff[pi * 2 + 0] + shWarpOff[pi * 2 + 1];
    }
    if (pM > 0) {
        int out_pos = (pair_warp ? shWarpOff[pi * 2 + 0] : 0) + (pScan - pLocCnt);
        int32_t* dst_p = shPairBlocks[pi];
        uint8_t* dst_m = shPairMasks[pi];
        int i = pI0;
        int j = pJ0;
        while (i < pI1 || j < pJ1) {
            const bool take_a = (i < pI1) && (j == pJ1 || pA[i] <= pB[j]);
            if (take_a) {
                const int32_t blk = pA[i];
                const uint8_t m2 = (j < pn1 && pB[j] == blk) ? 0x03u : 0x01u;
                dst_p[out_pos] = blk;
                dst_m[out_pos] = m2;
                ++out_pos;
                ++i;
            } else {
                const int32_t blk = pB[j];
                if (!(i > 0 && pA[i - 1] == blk)) {
                    dst_p[out_pos] = blk;
                    dst_m[out_pos] = 0x02u;
                    ++out_pos;
                }
                ++j;
            }
        }
    }
    __syncthreads();

    // Stage 2b: 128-thread coRank Merge-Path union of (pair 0, pair 1) -> global plan_blocks + plan_masks8.
    const int n0 = shPairCnt[0];
    const int n1 = shPairCnt[1];
    const int M = n0 + n1;
    if (M == 0) {
        if (tid == 0) {
            plan_counts[g] = 0;
        }
        return;
    }
    const int32_t* A = shPairBlocks[0];
    const int32_t* B = shPairBlocks[1];
    const uint8_t* mA = shPairMasks[0];
    const uint8_t* mB = shPairMasks[1];

    const int chunk = (M + 127) >> 7;
    const int d0 = (tid * chunk < M) ? (tid * chunk) : M;
    const int d1 = (d0 + chunk < M) ? (d0 + chunk) : M;
    int i0 = 0, j0 = 0, i1 = 0, j1 = 0;
    co_rank_i32(A, n0, B, n1, d0, i0, j0);
    co_rank_i32(A, n0, B, n1, d1, i1, j1);

    int loc_cnt = 0;
    {
        int i = i0;
        int j = j0;
        while (i < i1 || j < j1) {
            const bool take_a = (i < i1) && (j == j1 || A[i] <= B[j]);
            if (take_a) {
                const int32_t blk = A[i];
                const uint32_t m4 = static_cast<uint32_t>(mA[i]) |
                                    (((j < n1 && B[j] == blk) ? static_cast<uint32_t>(mB[j]) : 0u) << 2);
                if (compute_dcp2_mask8(blk, m4, shQPos, has_qpos, dcp_rank) != 0u) {
                    ++loc_cnt;
                }
                ++i;
            } else {
                const int32_t blk = B[j];
                if (!(i > 0 && A[i - 1] == blk)) {
                    const uint32_t m4 = static_cast<uint32_t>(mB[j]) << 2;
                    if (compute_dcp2_mask8(blk, m4, shQPos, has_qpos, dcp_rank) != 0u) {
                        ++loc_cnt;
                    }
                }
                ++j;
            }
        }
    }

    int scan = loc_cnt;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int v = __shfl_up_sync(0xffffffffu, scan, off);
        if (lane >= off) {
            scan += v;
        }
    }
    if (lane == 31) {
        shWarpOff[warp] = scan;
    }
    __syncthreads();

    const int total = shWarpOff[0] + shWarpOff[1] + shWarpOff[2] + shWarpOff[3];
    if (total > max_union_blocks) {
        if (tid == 0) {
            plan_counts[g] = -1;
        }
        return;
    }

    const int warp_base = (warp > 0 ? shWarpOff[0] : 0) +
                          (warp > 1 ? shWarpOff[1] : 0) +
                          (warp > 2 ? shWarpOff[2] : 0);
    int out_pos = warp_base + (scan - loc_cnt);
    int32_t* out_blocks = plan_blocks + static_cast<int64_t>(g) * max_union_blocks;
    uint8_t* out_masks = plan_masks8 + static_cast<int64_t>(g) * max_union_blocks;

    {
        int i = i0;
        int j = j0;
        while (i < i1 || j < j1) {
            const bool take_a = (i < i1) && (j == j1 || A[i] <= B[j]);
            if (take_a) {
                const int32_t blk = A[i];
                const uint32_t m4 = static_cast<uint32_t>(mA[i]) |
                                    (((j < n1 && B[j] == blk) ? static_cast<uint32_t>(mB[j]) : 0u) << 2);
                const uint8_t m8 = compute_dcp2_mask8(blk, m4, shQPos, has_qpos, dcp_rank);
                if (m8 != 0u) {
                    out_blocks[out_pos] = blk;
                    out_masks[out_pos] = m8;
                    ++out_pos;
                }
                ++i;
            } else {
                const int32_t blk = B[j];
                if (!(i > 0 && A[i - 1] == blk)) {
                    const uint32_t m4 = static_cast<uint32_t>(mB[j]) << 2;
                    const uint8_t m8 = compute_dcp2_mask8(blk, m4, shQPos, has_qpos, dcp_rank);
                    if (m8 != 0u) {
                        out_blocks[out_pos] = blk;
                        out_masks[out_pos] = m8;
                        ++out_pos;
                    }
                }
                ++j;
            }
        }
    }

    if (tid == 0) {
        plan_counts[g] = total;
    }
}

// =========================================================================
// Kernel 2: sm75_qsa_flash_bq4_g8_bn32_ptx / sm75_qsa_flash_bq4_g8_bn32_headsplit_ptx
// 256 threads (8 warps: wm in 0..1, wn in 0..3), Bq=4, G=8 (BM=32), BN=32, D=256 (BK=128 2-phase).
// SMEM = 28,744 B <= 29,696 B -> 2 CTAs/SM = 16 warps/SM (50% occupancy @ Carveout=100),
// <= 112 regs/thd, strictly 0 B LMEM + 0 B STACK.
// Reads existing pos%2 DCP=2 physical page layout:
//   local_tok = 2*b + sub (sub in {0, 1}), local_page = local_tok / page_size, off = local_tok % page_size,
//   k_cache_fp8 / v_cache_fp8 layout = [num_blocks, page_size, num_kv_heads, 256] uint8 (FP8 E4M3fn).
// Output layout:
//   - HEAD_SPLIT == false: local_o_fp16 [num_queries, num_q_heads, 256],
//                          local_lse_f32_2 [num_queries, num_q_heads, 2].
//   - HEAD_SPLIT == true : local_o_fp16 [2, out_row_stride, num_q_heads/2, 256],
//                          local_lse_f32_2 [2, out_row_stride, num_q_heads/2, 2],
//                          with row = (q_abs - out_row_offset) and half = (gh >= num_q_heads/2).
// =========================================================================
template <bool HEAD_SPLIT>
__device__ __forceinline__ int64_t qsa_out_head_slot(
    int32_t q_abs, int32_t gh, int32_t num_q_heads,
    int32_t out_row_offset, int32_t out_row_stride) {
    if constexpr (HEAD_SPLIT) {
        const int32_t half_heads = num_q_heads >> 1;
        const int32_t half_idx = (gh >= half_heads) ? 1 : 0;
        const int32_t lh = gh - half_idx * half_heads;
        const int64_t out_row = static_cast<int64_t>(q_abs - out_row_offset);
        return (static_cast<int64_t>(half_idx) * out_row_stride + out_row) * half_heads + lh;
    } else {
        return static_cast<int64_t>(q_abs) * num_q_heads + gh;
    }
}

template <bool HEAD_SPLIT>
__global__ __launch_bounds__(kFlashThreads, 2)
void qsa_flash_bq4_g8_bn32_ptx_kernel(
    const __half* __restrict__ q_fp16,
    const uint8_t* __restrict__ k_cache_fp8,
    const uint8_t* __restrict__ v_cache_fp8,
    const float* __restrict__ k_scales,
    const float* __restrict__ v_scales,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ plan_blocks,
    const uint8_t* __restrict__ plan_masks8,
    const int32_t* __restrict__ plan_counts,
    __half* __restrict__ local_o_fp16,
    float* __restrict__ local_lse_f32_2,
    int32_t num_queries,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t page_size,
    int32_t max_blocks_per_seq,
    int32_t max_union_blocks,
    int32_t group_offset,
    int32_t out_row_offset,
    int32_t out_row_stride,
    float softmax_scale) {
    __shared__ __align__(32) union {
        __half shQ[32][256];      // 16,384 B (XOR-swizzled: col8 ^ (row & 7))
        float outStage[32][128];  // 16,384 B (epilogue staging only)
    } qOut;
    __shared__ __align__(32) __half shKV[32][128];  // 8,192 B (XOR-swizzled: col8 ^ (row & 7))
    __shared__ __align__(32) __half shP[32][40];    // 2,560 B (stride 40 = 0 bank conflicts)
    __shared__ float shTmpMax[2][16][4];            //   512 B
    __shared__ float shTmpSum[2][16][4];            //   512 B
    __shared__ int64_t shTokOff[2][32];             //   512 B (double-buffered K/V byte offset)
    __shared__ uint8_t shTokMask[2][32];            //    64 B (double-buffered 4-bit query mask)
    __shared__ uint32_t shTileOrMask[2];            //     8 B (double-buffered dead-wm skip)

    const int32_t g = group_offset + static_cast<int32_t>(blockIdx.x);
    const int32_t kv_head = static_cast<int32_t>(blockIdx.y);
    const int32_t first_head = kv_head * 8;
    const int32_t q_start = g * 4;
    const int32_t active_q = (num_queries - q_start < 4) ? (num_queries - q_start) : 4;
    if (active_q <= 0) {
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const uint4 zero_u4 = make_uint4(0u, 0u, 0u, 0u);
    const int32_t num_active_blocks = plan_counts[g];
    if (num_active_blocks <= 0) {
        // Defense-in-depth: explicitly zero local_o_fp16 and write empty LSE {-1e38f, 0.0f}
        // so uninitialized arena memory can never leak into dcp2_a2a_lse_reduce_fp16_gated.
        if (local_lse_f32_2 != nullptr && tid < 32) {
            const int q = tid >> 3;
            const int gh = first_head + (tid & 7);
            if (q < active_q && gh < num_q_heads) {
                const int64_t l_off =
                    qsa_out_head_slot<HEAD_SPLIT>(q_start + q, gh, num_q_heads, out_row_offset, out_row_stride) * 2;
                local_lse_f32_2[l_off + 0] = -1.0e38f;
                local_lse_f32_2[l_off + 1] = 0.0f;
            }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = tid + i * 256;
            const int r = idx >> 5;
            const int c8 = idx & 31;
            const int q = r >> 3;
            const int gh = first_head + (r & 7);
            if (q < active_q && gh < num_q_heads) {
                const int64_t o_off =
                    qsa_out_head_slot<HEAD_SPLIT>(q_start + q, gh, num_q_heads, out_row_offset, out_row_stride) *
                        kFlashHeadDim +
                    (c8 << 3);
                *reinterpret_cast<uint4*>(local_o_fp16 + o_off) = zero_u4;
            }
        }
        return;
    }

    const int32_t* my_blocks = plan_blocks + static_cast<int64_t>(g) * max_union_blocks;
    const uint8_t* my_masks8 = plan_masks8 + static_cast<int64_t>(g) * max_union_blocks;

    const int warp = tid >> 5;   // 0..7
    const int lane = tid & 31;
    const int wm = warp >> 2;    // 0..1 (wm=0: q=0,1; wm=1: q=2,3)
    const int wn = warp & 3;     // 0..3
    const int acc_r0 = lane >> 2;  // 0..7
    const int acc_r1 = acc_r0 + 8; // 8..15
    const int tid4 = lane & 3;     // 0..3
    const int q0_idx = wm * 2;
    const int q1_idx = wm * 2 + 1;

    const float k_sc = (k_scales != nullptr) ? __ldg(k_scales + kv_head) : 1.0f;
    const float v_sc = (v_scales != nullptr) ? __ldg(v_scales + kv_head) : 1.0f;
    const float score_scale_log2 = softmax_scale * k_sc * kLog2E;

    // Load Q [32][256] (token-major [num_queries, num_q_heads, 256]) into XOR-swizzled qOut.shQ.
    // Kept unscaled in FP16 so QK mma.f32.f16.f16.f32 preserves full FP32 dynamic range.
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int idx = tid + i * 256;
        const int r = idx >> 5;    // 0..31
        const int c8 = idx & 31;   // 0..31
        const int q = r >> 3;      // 0..3
        const int h = r & 7;       // 0..7
        const int gh = first_head + h;
        uint4 qv = zero_u4;
        if (q < active_q && gh < num_q_heads) {
            const int64_t q_off =
                (static_cast<int64_t>(q_start + q) * num_q_heads + gh) * kFlashHeadDim + (c8 << 3);
            qv = __ldg(reinterpret_cast<const uint4*>(q_fp16 + q_off));
        }
        const int sc8 = c8 ^ (r & 7);
        *reinterpret_cast<uint4*>(&qOut.shQ[r][sc8 << 3]) = qv;
    }

    auto load_tile_meta = [&](int32_t b_base, int m_slot) {
        if (warp == 0) {
            const int32_t bi = lane >> 1;  // 0..15 blocks in this BN=32 tile
            const int32_t sub = lane & 1;  // 0..1 DCP2 local sub-token {2b, 2b+1}
            const int32_t b_idx = b_base + bi;
            uint32_t mb = 0u;
            int64_t tok_byte_off = 0LL;
            if (b_idx < num_active_blocks) {
                const uint32_t m8 = static_cast<uint32_t>(__ldg(my_masks8 + b_idx));
                const uint32_t raw_mb = (m8 >> (sub * 4)) & 0x0Fu;
                if (raw_mb != 0u) {
                    const int32_t blk = __ldg(my_blocks + b_idx);
                    if (blk >= 0) {
                        const int32_t local_tok = (blk << 1) + sub;
                        const int32_t logical_page =
                            (page_size == 16) ? (local_tok >> 4) : (local_tok / page_size);
                        const int32_t page_off =
                            (page_size == 16) ? (local_tok & 15) : (local_tok - logical_page * page_size);
                        if (logical_page >= 0 && logical_page < max_blocks_per_seq) {
                            const int32_t phys_page = __ldg(block_table + logical_page);
                            if (phys_page >= 0) {
                                tok_byte_off =
                                    ((static_cast<int64_t>(phys_page) * page_size + page_off) *
                                         num_kv_heads +
                                     kv_head) <<
                                    8;
                                mb = raw_mb;
                            }
                        }
                    }
                }
            }
            shTokMask[m_slot][lane] = static_cast<uint8_t>(mb);
            shTokOff[m_slot][lane] = tok_byte_off;
            uint32_t or_m = mb;
            or_m |= __shfl_xor_sync(0xffffffffu, or_m, 16);
            or_m |= __shfl_xor_sync(0xffffffffu, or_m, 8);
            or_m |= __shfl_xor_sync(0xffffffffu, or_m, 4);
            or_m |= __shfl_xor_sync(0xffffffffu, or_m, 2);
            or_m |= __shfl_xor_sync(0xffffffffu, or_m, 1);
            if (lane == 0) {
                shTileOrMask[m_slot] = or_m;
            }
        }
    };

    const int kv_r0 = tid >> 4;   // 0..15
    const int kv_r1 = kv_r0 + 16; // 16..31
    const int kv_c8 = tid & 15;   // 0..15
    const int kv_sc8_0 = kv_c8 ^ (kv_r0 & 7);
    const int kv_sc8_1 = kv_c8 ^ (kv_r1 & 7);

    auto load_half_kv = [&](const uint8_t* cache, int m_slot, int d_off,
                            uint2& raw0, uint2& raw1, uint32_t& m_pack) {
        const uint32_t m0 = shTokMask[m_slot][kv_r0];
        const uint32_t m1 = shTokMask[m_slot][kv_r1];
        m_pack = m0 | (m1 << 8);
        const int col_off = d_off + (kv_c8 << 3);
        if (m0 != 0u) {
            raw0 = __ldg(reinterpret_cast<const uint2*>(cache + shTokOff[m_slot][kv_r0] + col_off));
        }
        if (m1 != 0u) {
            raw1 = __ldg(reinterpret_cast<const uint2*>(cache + shTokOff[m_slot][kv_r1] + col_off));
        }
    };

    auto unpack_kv_regs = [&](uint2 raw0, uint2 raw1, uint32_t m_pack, uint4& u0, uint4& u1) {
        u0 = ((m_pack & 0x00FFu) != 0u) ? unpack_fp8x8_u2_to_half8_u4(raw0) : zero_u4;
        u1 = ((m_pack & 0xFF00u) != 0u) ? unpack_fp8x8_u2_to_half8_u4(raw1) : zero_u4;
    };

    auto store_kv_u4 = [&](uint4 u0, uint4 u1) {
        *reinterpret_cast<uint4*>(&shKV[kv_r0][kv_sc8_0 << 3]) = u0;
        *reinterpret_cast<uint4*>(&shKV[kv_r1][kv_sc8_1 << 3]) = u1;
    };

    float o_acc[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        o_acc[j][0] = 0.0f;
        o_acc[j][1] = 0.0f;
        o_acc[j][2] = 0.0f;
        o_acc[j][3] = 0.0f;
    }
    float row_max0 = -1.0e38f;
    float row_max1 = -1.0e38f;
    float row_sum0 = 0.0f;
    float row_sum1 = 0.0f;

    const uint32_t my_wm_bits = wm ? 0x0Cu : 0x03u;
    const int qr_base = wm * 16 + (lane & 15);
    const int kr_base = wn * 8 + (lane & 7);
    const int p_row = wm * 16 + (lane & 15);

    int cur_meta = 0;
    load_tile_meta(0, 0);
    __syncthreads();

    uint4 ku0 = zero_u4;
    uint4 ku1 = zero_u4;
    if ((shTileOrMask[0] & 0x0Fu) != 0u) {
        uint2 r0 = make_uint2(0u, 0u), r1 = make_uint2(0u, 0u);
        uint32_t km = 0u;
        load_half_kv(k_cache_fp8, 0, 0, r0, r1, km);
        unpack_kv_regs(r0, r1, km, ku0, ku1);
    }

    for (int32_t b_base = 0; b_base < num_active_blocks; b_base += kFlashBlocksPerTile) {
        const int32_t next_b_base = b_base + kFlashBlocksPerTile;
        const bool has_next = (next_b_base < num_active_blocks);
        const int next_meta = cur_meta ^ 1;
        const uint32_t tile_or = shTileOrMask[cur_meta];
        if ((tile_or & 0x0Fu) == 0u) {
            if (has_next) {
                load_tile_meta(next_b_base, next_meta);
                __syncthreads();
                if ((shTileOrMask[next_meta] & 0x0Fu) != 0u) {
                    uint2 r0 = make_uint2(0u, 0u), r1 = make_uint2(0u, 0u);
                    uint32_t km = 0u;
                    load_half_kv(k_cache_fp8, next_meta, 0, r0, r1, km);
                    unpack_kv_regs(r0, r1, km, ku0, ku1);
                }
            }
            cur_meta = next_meta;
            continue;
        }
        const bool wm_active = ((tile_or & my_wm_bits) != 0u);

        // Stage pre-unpacked K[0..127] into XOR-swizzled shKV (2x STS.128 only).
        store_kv_u4(ku0, ku1);
        __syncthreads();

        // Prefetch K[128..255] while computing QK Phase 0 (d=0..127); unpack before barrier.
        uint2 k_hi0 = make_uint2(0u, 0u), k_hi1 = make_uint2(0u, 0u);
        uint32_t khm = 0u;
        load_half_kv(k_cache_fp8, cur_meta, 128, k_hi0, k_hi1, khm);

        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        if (wm_active) {
            qk_phase_mma_bq4<0>(s0, s1, s2, s3, qOut.shQ, shKV, qr_base, kr_base, lane);
        }
        unpack_kv_regs(k_hi0, k_hi1, khm, ku0, ku1);
        __syncthreads();

        // Stage pre-unpacked K[128..255] into XOR-swizzled shKV (2x STS.128 only).
        store_kv_u4(ku0, ku1);
        __syncthreads();

        // Prefetch V[0..127] + next tile page-table meta while computing QK Phase 1 (d=128..255).
        uint2 v_lo0 = make_uint2(0u, 0u), v_lo1 = make_uint2(0u, 0u);
        uint32_t vlm = 0u;
        load_half_kv(v_cache_fp8, cur_meta, 0, v_lo0, v_lo1, vlm);
        if (has_next) {
            load_tile_meta(next_b_base, next_meta);
        }

        if (wm_active) {
            qk_phase_mma_bq4<16>(s0, s1, s2, s3, qOut.shQ, shKV, qr_base, kr_base, lane);
        }

        // Masked online softmax over BN=32 tokens across 4 wn warps (log2 scale + ex2.approx.ftz.f32).
        const int col0 = wn * 8 + tid4 * 2;
        const uint8_t cm0 = shTokMask[cur_meta][col0];
        const uint8_t cm1 = shTokMask[cur_meta][col0 + 1];
        const bool act00 = ((cm0 >> q0_idx) & 1u) != 0u;
        const bool act01 = ((cm1 >> q0_idx) & 1u) != 0u;
        const bool act10 = ((cm0 >> q1_idx) & 1u) != 0u;
        const bool act11 = ((cm1 >> q1_idx) & 1u) != 0u;
        s0 = act00 ? (s0 * score_scale_log2) : -1.0e38f;
        s1 = act01 ? (s1 * score_scale_log2) : -1.0e38f;
        s2 = act10 ? (s2 * score_scale_log2) : -1.0e38f;
        s3 = act11 ? (s3 * score_scale_log2) : -1.0e38f;

        float lm0 = fmaxf(s0, s1);
        lm0 = fmaxf(lm0, __shfl_xor_sync(0xffffffffu, lm0, 1));
        lm0 = fmaxf(lm0, __shfl_xor_sync(0xffffffffu, lm0, 2));
        float lm1 = fmaxf(s2, s3);
        lm1 = fmaxf(lm1, __shfl_xor_sync(0xffffffffu, lm1, 1));
        lm1 = fmaxf(lm1, __shfl_xor_sync(0xffffffffu, lm1, 2));
        if (tid4 == 0) {
            shTmpMax[wm][acc_r0][wn] = lm0;
            shTmpMax[wm][acc_r1][wn] = lm1;
        }
        unpack_kv_regs(v_lo0, v_lo1, vlm, ku0, ku1);
        __syncthreads();

        // Stage pre-unpacked V[0..127] into shKV (K[128..255] is dead since sync above).
        store_kv_u4(ku0, ku1);

        const float tm0 = fmaxf(
            fmaxf(shTmpMax[wm][acc_r0][0], shTmpMax[wm][acc_r0][1]),
            fmaxf(shTmpMax[wm][acc_r0][2], shTmpMax[wm][acc_r0][3]));
        const float tm1 = fmaxf(
            fmaxf(shTmpMax[wm][acc_r1][0], shTmpMax[wm][acc_r1][1]),
            fmaxf(shTmpMax[wm][acc_r1][2], shTmpMax[wm][acc_r1][3]));

        float alpha0 = 1.0f, p0 = 0.0f, p1 = 0.0f;
        if (tm0 > -1.0e30f) {
            const float nm0 = fmaxf(row_max0, tm0);
            alpha0 = (row_max0 <= -1.0e30f) ? 0.0f : ptx_exp2_f32(row_max0 - nm0);
            p0 = act00 ? ptx_exp2_f32(s0 - nm0) : 0.0f;
            p1 = act01 ? ptx_exp2_f32(s1 - nm0) : 0.0f;
            row_max0 = nm0;
        }
        float alpha1 = 1.0f, p2 = 0.0f, p3 = 0.0f;
        if (tm1 > -1.0e30f) {
            const float nm1 = fmaxf(row_max1, tm1);
            alpha1 = (row_max1 <= -1.0e30f) ? 0.0f : ptx_exp2_f32(row_max1 - nm1);
            p2 = act10 ? ptx_exp2_f32(s2 - nm1) : 0.0f;
            p3 = act11 ? ptx_exp2_f32(s3 - nm1) : 0.0f;
            row_max1 = nm1;
        }

        *reinterpret_cast<__half2*>(&shP[wm * 16 + acc_r0][col0]) = __floats2half2_rn(p0, p1);
        *reinterpret_cast<__half2*>(&shP[wm * 16 + acc_r1][col0]) = __floats2half2_rn(p2, p3);

        float ls0 = p0 + p1;
        ls0 += __shfl_xor_sync(0xffffffffu, ls0, 1);
        ls0 += __shfl_xor_sync(0xffffffffu, ls0, 2);
        float ls1 = p2 + p3;
        ls1 += __shfl_xor_sync(0xffffffffu, ls1, 1);
        ls1 += __shfl_xor_sync(0xffffffffu, ls1, 2);
        if (tid4 == 0) {
            shTmpSum[wm][acc_r0][wn] = ls0;
            shTmpSum[wm][acc_r1][wn] = ls1;
        }

        if (!__all_sync(0xffffffffu, (alpha0 == 1.0f) && (alpha1 == 1.0f))) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                o_acc[j][0] *= alpha0;
                o_acc[j][1] *= alpha0;
                o_acc[j][2] *= alpha1;
                o_acc[j][3] *= alpha1;
            }
        }
        __syncthreads();

        row_sum0 = row_sum0 * alpha0 +
                   ((shTmpSum[wm][acc_r0][0] + shTmpSum[wm][acc_r0][1]) +
                    (shTmpSum[wm][acc_r0][2] + shTmpSum[wm][acc_r0][3]));
        row_sum1 = row_sum1 * alpha1 +
                   ((shTmpSum[wm][acc_r1][0] + shTmpSum[wm][acc_r1][1]) +
                    (shTmpSum[wm][acc_r1][2] + shTmpSum[wm][acc_r1][3]));

        // Prefetch V[128..255] while computing PV Phase 0 (d=0..127 -> o_acc[0..3]).
        uint2 v_hi0 = make_uint2(0u, 0u), v_hi1 = make_uint2(0u, 0u);
        uint32_t vhm = 0u;
        load_half_kv(v_cache_fp8, cur_meta, 128, v_hi0, v_hi1, vhm);

        if (wm_active) {
            pv_phase_mma_bq4<0>(o_acc, shP, shKV, p_row, wn, lane);
        }
        unpack_kv_regs(v_hi0, v_hi1, vhm, ku0, ku1);
        __syncthreads();

        // Stage pre-unpacked V[128..255] into shKV (2x STS.128 only).
        store_kv_u4(ku0, ku1);
        __syncthreads();

        // Prefetch next tile K[0..127] while computing PV Phase 1 (d=128..255 -> o_acc[4..7]).
        const bool next_nonempty = has_next && ((shTileOrMask[next_meta] & 0x0Fu) != 0u);
        uint2 nk0 = make_uint2(0u, 0u), nk1 = make_uint2(0u, 0u);
        uint32_t nkm = 0u;
        if (next_nonempty) {
            load_half_kv(k_cache_fp8, next_meta, 0, nk0, nk1, nkm);
        }

        if (wm_active) {
            pv_phase_mma_bq4<4>(o_acc, shP, shKV, p_row, wn, lane);
        }
        if (next_nonempty) {
            unpack_kv_regs(nk0, nk1, nkm, ku0, ku1);
        }
        cur_meta = next_meta;
        if (has_next) {
            __syncthreads();
        }
    }

    // Emit local_lse_f32_2 = {max_log2, sum} (token-major or Head-Split [2, out_row_stride, q_h/2, 2]).
    if (local_lse_f32_2 != nullptr && wn == 0 && tid4 == 0) {
        const int r0 = wm * 16 + acc_r0;
        const int r1 = wm * 16 + acc_r1;
        const int q0 = r0 >> 3;
        const int h0 = first_head + (r0 & 7);
        const int q1 = r1 >> 3;
        const int h1 = first_head + (r1 & 7);
        if (q0 < active_q && h0 < num_q_heads) {
            const int64_t l_off =
                qsa_out_head_slot<HEAD_SPLIT>(q_start + q0, h0, num_q_heads, out_row_offset, out_row_stride) * 2;
            local_lse_f32_2[l_off + 0] = row_max0;
            local_lse_f32_2[l_off + 1] = row_sum0;
        }
        if (q1 < active_q && h1 < num_q_heads) {
            const int64_t l_off =
                qsa_out_head_slot<HEAD_SPLIT>(q_start + q1, h1, num_q_heads, out_row_offset, out_row_stride) * 2;
            local_lse_f32_2[l_off + 0] = row_max1;
            local_lse_f32_2[l_off + 1] = row_sum1;
        }
    }

    // Normalize FP32 accumulators (incorporating optional v_scale) and write coalesced FP16 local_o_fp16.
    const float inv0 = (row_sum0 > 0.0f) ? (v_sc * __frcp_rn(row_sum0)) : 0.0f;
    const float inv1 = (row_sum1 > 0.0f) ? (v_sc * __frcp_rn(row_sum1)) : 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        o_acc[j][0] *= inv0;
        o_acc[j][1] *= inv0;
        o_acc[j][2] *= inv1;
        o_acc[j][3] *= inv1;
    }

    // 2-phase epilogue reusing qOut.outStage[32][128] (shQ was last read before B4).
#pragma unroll
    for (int ph = 0; ph < 2; ++ph) {
        const int base_j = ph * 4;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c = wn * 32 + j * 8 + tid4 * 2;
            qOut.outStage[wm * 16 + acc_r0][c + 0] = o_acc[base_j + j][0];
            qOut.outStage[wm * 16 + acc_r0][c + 1] = o_acc[base_j + j][1];
            qOut.outStage[wm * 16 + acc_r1][c + 0] = o_acc[base_j + j][2];
            qOut.outStage[wm * 16 + acc_r1][c + 1] = o_acc[base_j + j][3];
        }
        __syncthreads();

#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx = tid + i * 256;
            const int r = idx >> 4;   // 0..31
            const int c8 = idx & 15;  // 0..15 (8 elements per chunk = 128 dims/phase)
            const int q = r >> 3;     // 0..3
            const int gh = first_head + (r & 7);
            if (q < active_q && gh < num_q_heads) {
                const float* src = &qOut.outStage[r][c8 * 8];
                const uint4 out_u4 = make_uint4(
                    half2_to_u32(__floats2half2_rn(src[0], src[1])),
                    half2_to_u32(__floats2half2_rn(src[2], src[3])),
                    half2_to_u32(__floats2half2_rn(src[4], src[5])),
                    half2_to_u32(__floats2half2_rn(src[6], src[7])));
                const int64_t o_off =
                    qsa_out_head_slot<HEAD_SPLIT>(q_start + q, gh, num_q_heads, out_row_offset, out_row_stride) *
                        kFlashHeadDim +
                    ph * 128 + c8 * 8;
                *reinterpret_cast<uint4*>(local_o_fp16 + o_off) = out_u4;
            }
        }
        if (ph == 0) {
            __syncthreads();
        }
    }
}

// Per-device SM75 64 KiB SMEM carveout guard (atomic, skipped during CUDA Graph capture)
// so Bq=4 planner (18,632 B -> 3 CTAs/SM) and flash (28,744 B -> 2 CTAs/SM) hit full occupancy.
std::atomic<uint8_t> g_qsa_bq4_carveout_set[64] = {};

void ensure_qsa_bq4_carveout_once(cudaStream_t cu_stream) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) return;
    const int slot = dev & 63;
    if (g_qsa_bq4_carveout_set[slot].load(std::memory_order_acquire) != 0u) return;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(cu_stream, &cap) == cudaSuccess &&
        cap != cudaStreamCaptureStatusNone) {
        return;
    }
    (void)cudaFuncSetAttribute(
        qsa_plan_direct_bq4_dcp2_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaFuncSetAttribute(
        qsa_flash_bq4_g8_bn32_ptx_kernel<false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaFuncSetAttribute(
        qsa_flash_bq4_g8_bn32_ptx_kernel<true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaGetLastError();
    g_qsa_bq4_carveout_set[slot].store(1u, std::memory_order_release);
}

template <bool HEAD_SPLIT>
Sm75Status launch_qsa_flash_bq4_impl(
    const void* q_fp16,
    const void* k_cache_fp8,
    const void* v_cache_fp8,
    const float* k_scales,
    const float* v_scales,
    const int32_t* block_table,
    const int32_t* plan_blocks,
    const uint8_t* plan_masks8,
    const int32_t* plan_counts,
    void* local_o_fp16,
    float* local_lse_f32_2,
    int32_t num_queries,
    int32_t num_q_heads,
    int32_t page_size,
    int32_t max_blocks_per_seq,
    int32_t max_union_blocks,
    int32_t group_offset,
    int32_t group_count,
    int32_t out_row_offset,
    int32_t out_row_stride,
    float softmax_scale,
    Sm75Stream stream) {
    if (num_queries < 0 || num_q_heads <= 0 || page_size <= 0 ||
        max_blocks_per_seq <= 0 || max_union_blocks <= 0 || group_offset < 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if constexpr (HEAD_SPLIT) {
        if ((num_q_heads & 1) != 0 || out_row_offset < 0) {
            return SM75_ERR_INVALID_ARG;
        }
    }
    if (num_queries == 0) {
        return SM75_OK;
    }
    if (q_fp16 == nullptr || k_cache_fp8 == nullptr || v_cache_fp8 == nullptr ||
        block_table == nullptr || plan_blocks == nullptr || plan_masks8 == nullptr ||
        plan_counts == nullptr || local_o_fp16 == nullptr) {
        return SM75_ERR_INVALID_ARG;
    }
    if (!is_aligned_16(q_fp16) || !is_aligned_16(local_o_fp16) ||
        !is_aligned_8(k_cache_fp8) || !is_aligned_8(v_cache_fp8)) {
        return SM75_ERR_INVALID_ARG;
    }

    const int32_t total_groups = (num_queries + 3) / 4;
    if (group_offset >= total_groups) {
        return SM75_OK;
    }
    const int32_t rem_groups = total_groups - group_offset;
    const int32_t eff_groups =
        (group_count <= 0 || group_count > rem_groups) ? rem_groups : group_count;
    if (eff_groups <= 0) {
        return SM75_OK;
    }

    int32_t eff_out_offset = 0;
    int32_t eff_out_stride = num_queries;
    if constexpr (HEAD_SPLIT) {
        const int32_t first_row = group_offset * 4;
        if (out_row_offset > first_row) {
            return SM75_ERR_INVALID_ARG;
        }
        const int64_t end_row_64 = static_cast<int64_t>(group_offset + eff_groups) * 4LL;
        const int32_t end_row =
            (end_row_64 < static_cast<int64_t>(num_queries)) ? static_cast<int32_t>(end_row_64) : num_queries;
        const int32_t min_stride = end_row - out_row_offset;
        eff_out_offset = out_row_offset;
        eff_out_stride = (out_row_stride > 0) ? out_row_stride : (num_queries - out_row_offset);
        if (eff_out_stride < min_stride) {
            return SM75_ERR_INVALID_ARG;
        }
    }

    const int32_t num_kv_heads = (num_q_heads + 7) / 8;
    const float eff_scale = (softmax_scale > 0.0f) ? softmax_scale : (1.0f / 16.0f);
    const dim3 grid(static_cast<unsigned int>(eff_groups),
                    static_cast<unsigned int>(num_kv_heads));
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    ensure_qsa_bq4_carveout_once(cu_stream);

    qsa_flash_bq4_g8_bn32_ptx_kernel<HEAD_SPLIT><<<grid, kFlashThreads, 0, cu_stream>>>(
        static_cast<const __half*>(q_fp16),
        static_cast<const uint8_t*>(k_cache_fp8),
        static_cast<const uint8_t*>(v_cache_fp8),
        k_scales,
        v_scales,
        block_table,
        plan_blocks,
        plan_masks8,
        plan_counts,
        static_cast<__half*>(local_o_fp16),
        local_lse_f32_2,
        num_queries,
        num_q_heads,
        num_kv_heads,
        page_size,
        max_blocks_per_seq,
        max_union_blocks,
        group_offset,
        eff_out_offset,
        eff_out_stride,
        eff_scale);
    return (cudaGetLastError() == cudaSuccess) ? SM75_OK : SM75_ERR_CUDA;
}

}  // namespace

extern "C" Sm75Status sm75_qsa_plan_direct_bq4_dcp2(
    const int32_t* sorted_block_indices,
    const int32_t* query_positions,
    int32_t num_queries,
    int32_t top_k_blocks,
    int32_t dcp_rank,
    int32_t* plan_blocks,
    uint8_t* plan_masks8,
    int32_t* plan_counts,
    int32_t max_union_blocks,
    Sm75Stream stream) {
    if (num_queries < 0 || top_k_blocks <= 0 || max_union_blocks <= 0 ||
        dcp_rank < 0 || dcp_rank > 1) {
        return SM75_ERR_INVALID_ARG;
    }
    if (num_queries == 0) {
        return SM75_OK;
    }
    if (sorted_block_indices == nullptr || plan_blocks == nullptr ||
        plan_masks8 == nullptr || plan_counts == nullptr) {
        return SM75_ERR_INVALID_ARG;
    }

    const int32_t num_groups = (num_queries + 3) / 4;
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    ensure_qsa_bq4_carveout_once(cu_stream);
    qsa_plan_direct_bq4_dcp2_kernel<<<static_cast<unsigned int>(num_groups), kPlanThreads, 0, cu_stream>>>(
        sorted_block_indices,
        query_positions,
        num_queries,
        top_k_blocks,
        dcp_rank,
        plan_blocks,
        plan_masks8,
        plan_counts,
        max_union_blocks);
    return (cudaGetLastError() == cudaSuccess) ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_qsa_flash_bq4_g8_bn32_ptx(
    const void* q_fp16,
    const void* k_cache_fp8,
    const void* v_cache_fp8,
    const float* k_scales,
    const float* v_scales,
    const int32_t* block_table,
    const int32_t* plan_blocks,
    const uint8_t* plan_masks8,
    const int32_t* plan_counts,
    void* local_o_fp16,
    float* local_lse_f32_2,
    int32_t num_queries,
    int32_t num_q_heads,
    int32_t page_size,
    int32_t max_blocks_per_seq,
    int32_t max_union_blocks,
    int32_t group_offset,
    int32_t group_count,
    float softmax_scale,
    Sm75Stream stream) {
    return launch_qsa_flash_bq4_impl<false>(
        q_fp16, k_cache_fp8, v_cache_fp8, k_scales, v_scales, block_table,
        plan_blocks, plan_masks8, plan_counts, local_o_fp16, local_lse_f32_2,
        num_queries, num_q_heads, page_size, max_blocks_per_seq, max_union_blocks,
        group_offset, group_count, 0, 0, softmax_scale, stream);
}

extern "C" Sm75Status sm75_qsa_flash_bq4_g8_bn32_headsplit_ptx(
    const void* q_fp16,
    const void* k_cache_fp8,
    const void* v_cache_fp8,
    const float* k_scales,
    const float* v_scales,
    const int32_t* block_table,
    const int32_t* plan_blocks,
    const uint8_t* plan_masks8,
    const int32_t* plan_counts,
    void* local_o_headsplit_fp16,
    float* local_lse_headsplit_f32_2,
    int32_t num_queries,
    int32_t num_q_heads,
    int32_t page_size,
    int32_t max_blocks_per_seq,
    int32_t max_union_blocks,
    int32_t group_offset,
    int32_t group_count,
    int32_t out_row_offset,
    int32_t out_row_stride,
    float softmax_scale,
    Sm75Stream stream) {
    return launch_qsa_flash_bq4_impl<true>(
        q_fp16, k_cache_fp8, v_cache_fp8, k_scales, v_scales, block_table,
        plan_blocks, plan_masks8, plan_counts, local_o_headsplit_fp16, local_lse_headsplit_f32_2,
        num_queries, num_q_heads, page_size, max_blocks_per_seq, max_union_blocks,
        group_offset, group_count, out_row_offset, out_row_stride, softmax_scale, stream);
}
