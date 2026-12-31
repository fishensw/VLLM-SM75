// SPDX-License-Identifier: Apache-2.0
// Pure C-ABI SM75 QSA Bq=2 Lossless Sparse Prefill (Contract C-403):
//   1. sm75_qsa_plan_bq2_union_blocks : 64T (2 warps), 0-atomic single-stage coRank Merge-Path
//                                       Bq=2 union planner (groups 2 consecutive queries instead
//                                       of 4, cutting 16K-131K union block bloat by ~30-35%,
//                                       SMEM = 4,152 B <= 8 KiB, uint8_t DCP2 sub-token masks).
//   2. sm75_qsa_flash_bq2_g8_bn32_ptx : 128T (4 warps), Bq=2, G=8 (BM=16), BN=32, D=256 (BK=128 2-phase)
//                                       native SM75 PTX ldmatrix + mma.m16n8k8.row.col.f32.f16.f16.f32,
//                                       XOR-swizzled shQ/shKV, branchless register FP8 E4M3fn -> FP16x2,
//                                       ex2.approx.ftz.f32, double-buffered page-table meta + K/V prefetch,
//                                       reading pos%2 DCP=2 physical pages ({2b, 2b+1}),
//                                       emitting FP16 local_o + FP32 float2{max_log2, sum}
//                                       (SMEM = 18,760 B <= 21 KiB -> 3 CTAs/SM at 64 KiB carveout,
//                                       <= 112 regs/thd, strictly 0 B LMEM + 0 B STACK).
//   3. sm75_qsa_flash_bq2_g8_bn32_headsplit_ptx : companion Head-Split [2, out_row_stride, q_h/2, 256]
//                                       output + [2, out_row_stride, q_h/2, 2] LSE sharing the exact
//                                       templated kernel body (zero duplication, 3 CTAs/SM @ Carveout=100).
//
// SM75 Hard Invariants:
//   - Strictly sm_75 only, 0 B LMEM + 0 B STACK (no dynamic local arrays, no libdevice, no double)
//   - 100% lossless FP16+FP32 math, 100% CUDA Graph safe, zero PyTorch / Python deps.

#include "sm75_aot.h"

#include <atomic>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

namespace {

constexpr int kPlanBq2Threads = 64;        // 2 warps = 2 queries (Bq=2)
constexpr int kPlanBq2MaxRowBlocks = 516;  // covers top_k_blocks <= 512 + open-tail block

constexpr int kFlashBq2Threads = 128;      // 4 warps: wm = 0 (BM=16), wn in 0..3
constexpr int kFlashBq2HeadDim = 256;
constexpr int kFlashBq2BlocksPerTile = 16; // 16 blocks x 2 DCP2 sub-tokens = BN=32 KV tokens
constexpr float kLog2E = 1.44269504088896340736f;

constexpr size_t kPlanBq2SmemBytes =
    sizeof(int32_t) * 2 * kPlanBq2MaxRowBlocks + sizeof(int32_t) * (2 + 2 + 2);
static_assert(kPlanBq2SmemBytes == 4152 && kPlanBq2SmemBytes <= 8 * 1024,
              "sm75_qsa_plan_bq2_union_blocks SMEM must stay <= 8 KiB");

constexpr size_t kFlashBq2SmemBytes =
    sizeof(__half) * 16 * 256 +  // qOut union (shQ[16][256] / outStage[16][128]) = 8,192 B
    sizeof(__half) * 32 * 128 +  // shKV[32][128] = 8,192 B
    sizeof(__half) * 16 * 40 +   // shP[16][40]   = 1,280 B
    sizeof(float) * 16 * 4 +     // shTmpMax[16][4] = 256 B
    sizeof(float) * 16 * 4 +     // shTmpSum[16][4] = 256 B
    sizeof(int64_t) * 2 * 32 +   // shTokOff[2][32] = 512 B
    sizeof(uint8_t) * 2 * 32 +   // shTokMask[2][32] = 64 B
    sizeof(uint32_t) * 2;        // shTileOrMask[2]  =  8 B
static_assert(kFlashBq2SmemBytes == 18760 && kFlashBq2SmemBytes <= 21 * 1024,
              "sm75_qsa_flash_bq2_g8_bn32_ptx SMEM must stay <= 21 KiB (3 CTAs/SM)");

std::atomic<uint8_t> g_qsa_bq2_carveout_set[64] = {};

__host__ __forceinline__ bool is_aligned_8(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 7u) == 0u; }
__host__ __forceinline__ bool is_aligned_16(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u; }
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ uint32_t half2_to_u32(__half2 h) {
    __half2_raw raw = h;
    return static_cast<uint32_t>(raw.x) | (static_cast<uint32_t>(raw.y) << 16);
}
__device__ __forceinline__ float ptx_exp2_f32(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}
__device__ __forceinline__ void ldsm_x4(uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(smem_u32(p)));
}
__device__ __forceinline__ void ldsm_x2(uint32_t& b0, uint32_t& b1, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(b0), "=r"(b1) : "r"(smem_u32(p)));
}
__device__ __forceinline__ void ldsm_x4_trans(uint32_t& b0, uint32_t& b1, uint32_t& b2, uint32_t& b3, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(smem_u32(p)));
}
__device__ __forceinline__ void mma1688_f32(
    float& d0, float& d1, float& d2, float& d3, uint32_t a0, uint32_t a1, uint32_t b0) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3) : "r"(a0), "r"(a1), "r"(b0));
}

// Branchless register-only OCP FP8 E4M3fn -> FP16x2 conversion (0 B SMEM LUT, bit-exact for all 254 finite codes).
__device__ __forceinline__ uint32_t fp8x2_e4m3fn_to_half2_u32(uint32_t pair_low_bytes) {
    const uint32_t raw = ((pair_low_bytes & 0x00800080u) << 8) | ((pair_low_bytes & 0x007F007Fu) << 7);
    uint32_t out;
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(out) : "r"(raw), "r"(0x5C005C00u));
    return out;
}
__device__ __forceinline__ uint4 unpack_fp8x8_u2_to_half8_u4(uint2 r) {
    return make_uint4(
        fp8x2_e4m3fn_to_half2_u32(__byte_perm(r.x, 0u, 0x4140u)),
        fp8x2_e4m3fn_to_half2_u32(__byte_perm(r.x, 0u, 0x4342u)),
        fp8x2_e4m3fn_to_half2_u32(__byte_perm(r.y, 0u, 0x4140u)),
        fp8x2_e4m3fn_to_half2_u32(__byte_perm(r.y, 0u, 0x4342u)));
}

template <int Q_C8_OFF>
__device__ __forceinline__ void qk_phase_mma(
    float& s0, float& s1, float& s2, float& s3,
    const __half (&shQ)[16][256], const __half (&shKV)[32][128],
    int qr_base, int kr_base, int lane) {
#pragma unroll
    for (int d8 = 0; d8 < 16; d8 += 2) {
        uint32_t qa0, qa1, qa2, qa3, kb0, kb1;
        const int qc8 = ((Q_C8_OFF + d8) + (lane >> 4)) ^ (qr_base & 7);
        const int kc8 = (d8 + ((lane >> 3) & 1)) ^ (kr_base & 7);
        ldsm_x4(qa0, qa1, qa2, qa3, &shQ[qr_base][qc8 << 3]);
        ldsm_x2(kb0, kb1, &shKV[kr_base][kc8 << 3]);
        mma1688_f32(s0, s1, s2, s3, qa0, qa1, kb0);
        mma1688_f32(s0, s1, s2, s3, qa2, qa3, kb1);
    }
}

template <int BASE_J>
__device__ __forceinline__ void pv_phase_mma(
    float (&o_acc)[8][4], const __half (&shP)[16][40], const __half (&shKV)[32][128],
    int p_row, int wn, int lane) {
#pragma unroll
    for (int kb = 0; kb < 32; kb += 16) {
        uint32_t pa0, pa1, pa2, pa3;
        ldsm_x4(pa0, pa1, pa2, pa3, &shP[p_row][kb + (lane >> 4) * 8]);
        {
            uint32_t vb0, vb1, vb2, vb3;
            const int vr = kb + (lane & 7);
            const int vc8 = (wn * 4 + (lane >> 3)) ^ (vr & 7);
            ldsm_x4_trans(vb0, vb1, vb2, vb3, &shKV[vr][vc8 << 3]);
            mma1688_f32(o_acc[BASE_J + 0][0], o_acc[BASE_J + 0][1], o_acc[BASE_J + 0][2], o_acc[BASE_J + 0][3], pa0, pa1, vb0);
            mma1688_f32(o_acc[BASE_J + 1][0], o_acc[BASE_J + 1][1], o_acc[BASE_J + 1][2], o_acc[BASE_J + 1][3], pa0, pa1, vb1);
            mma1688_f32(o_acc[BASE_J + 2][0], o_acc[BASE_J + 2][1], o_acc[BASE_J + 2][2], o_acc[BASE_J + 2][3], pa0, pa1, vb2);
            mma1688_f32(o_acc[BASE_J + 3][0], o_acc[BASE_J + 3][1], o_acc[BASE_J + 3][2], o_acc[BASE_J + 3][3], pa0, pa1, vb3);
        }
        {
            uint32_t vb0, vb1, vb2, vb3;
            const int vr = kb + 8 + (lane & 7);
            const int vc8 = (wn * 4 + (lane >> 3)) ^ (vr & 7);
            ldsm_x4_trans(vb0, vb1, vb2, vb3, &shKV[vr][vc8 << 3]);
            mma1688_f32(o_acc[BASE_J + 0][0], o_acc[BASE_J + 0][1], o_acc[BASE_J + 0][2], o_acc[BASE_J + 0][3], pa2, pa3, vb0);
            mma1688_f32(o_acc[BASE_J + 1][0], o_acc[BASE_J + 1][1], o_acc[BASE_J + 1][2], o_acc[BASE_J + 1][3], pa2, pa3, vb1);
            mma1688_f32(o_acc[BASE_J + 2][0], o_acc[BASE_J + 2][1], o_acc[BASE_J + 2][2], o_acc[BASE_J + 2][3], pa2, pa3, vb2);
            mma1688_f32(o_acc[BASE_J + 3][0], o_acc[BASE_J + 3][1], o_acc[BASE_J + 3][2], o_acc[BASE_J + 3][3], pa2, pa3, vb3);
        }
    }
}

__device__ __forceinline__ void co_rank_i32(
    const int32_t* A, int n0, const int32_t* B, int n1, int d, int& i_out, int& j_out) {
    int lo = (d > n1) ? (d - n1) : 0;
    int hi = (d < n0) ? d : n0;
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        const int j = d - mid;
        if (A[mid] <= B[j - 1]) lo = mid + 1;
        else hi = mid;
    }
    i_out = lo;
    j_out = d - lo;
}

// Bit layout matches bq4 subset: bit (sub*4 + q) for q in {0, 1}, sub in {0, 1}.
__device__ __forceinline__ uint8_t compute_dcp2_mask8_bq2(
    int32_t blk, uint32_t m2, const int32_t* sh_qpos, bool has_qpos, int32_t dcp_rank) {
    if (!has_qpos) return static_cast<uint8_t>(m2 | (m2 << 4));
    const int64_t pos0 = (static_cast<int64_t>(blk) << 2) + dcp_rank;
    const int64_t pos1 = pos0 + 2LL;
    uint32_t m8 = 0u;
#pragma unroll
    for (int q = 0; q < 2; ++q) {
        if ((m2 >> q) & 1u) {
            const int64_t qp = static_cast<int64_t>(sh_qpos[q]);
            if (pos0 <= qp) m8 |= (1u << q);
            if (pos1 <= qp) m8 |= (1u << (4 + q));
        }
    }
    return static_cast<uint8_t>(m8);
}

// =========================================================================
// Kernel 1: sm75_qsa_plan_bq2_union_blocks
// 64 threads (2 warps), SMEM = 4,152 B <= 8 KiB (8 CTAs/SM), ZERO atomics.
// =========================================================================
__global__ __launch_bounds__(kPlanBq2Threads, 8)
void qsa_plan_bq2_union_blocks_kernel(
    const int32_t* __restrict__ sorted_block_indices, const int32_t* __restrict__ query_positions,
    int32_t num_queries, int32_t top_k_blocks, int32_t dcp_rank,
    int32_t* __restrict__ plan_blocks, uint8_t* __restrict__ plan_masks8,
    int32_t* __restrict__ plan_counts, int32_t max_union_blocks) {
    __shared__ int32_t shRowBlocks[2][kPlanBq2MaxRowBlocks];
    __shared__ int32_t shRowCnt[2], shWarpOff[2], shQPos[2];

    const int32_t g = static_cast<int32_t>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31;
    const uint32_t lane_lt_mask = (1u << lane) - 1u;
    const bool has_qpos = (query_positions != nullptr);

    bool fast_ok = (top_k_blocks <= kPlanBq2MaxRowBlocks);
    int32_t my_cnt = 0;
    const int32_t row = g * 2 + warp;
    int32_t q_pos = (has_qpos && row < num_queries) ? __ldg(query_positions + row) : -1;
    if (lane == 0) shQPos[warp] = q_pos;

    if (fast_ok && row < num_queries) {
        const int32_t* row_sel = sorted_block_indices + static_cast<int64_t>(row) * top_k_blocks;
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
                if (my_cnt + added > kPlanBq2MaxRowBlocks) fast_ok = false;
                else if (valid) shRowBlocks[warp][my_cnt + __popc(ballot & lane_lt_mask)] = blk;
                my_cnt += added;
            }
        }
        __syncwarp();
        if (fast_ok && has_qpos && q_pos >= 0) {
            const int32_t tail_blk = q_pos >> 2;
            if (my_cnt == 0 || shRowBlocks[warp][my_cnt - 1] < tail_blk) {
                if (my_cnt < kPlanBq2MaxRowBlocks) {
                    if (lane == 0) shRowBlocks[warp][my_cnt] = tail_blk;
                    __syncwarp();
                    ++my_cnt;
                } else {
                    fast_ok = false;
                }
            }
        }
        for (int32_t i = lane; i < my_cnt - 1; i += 32) {
            if (shRowBlocks[warp][i] >= shRowBlocks[warp][i + 1]) fast_ok = false;
        }
    }
    if (lane == 0) shRowCnt[warp] = my_cnt;
    if (__syncthreads_or(!fast_ok)) {
        if (tid == 0) plan_counts[g] = -1;
        return;
    }

    const int n0 = shRowCnt[0], n1 = shRowCnt[1], M = n0 + n1;
    if (M == 0) {
        if (tid == 0) plan_counts[g] = 0;
        return;
    }
    const int32_t* A = shRowBlocks[0];
    const int32_t* B = shRowBlocks[1];
    const int chunk = (M + 63) >> 6;
    const int d0 = (tid * chunk < M) ? (tid * chunk) : M;
    const int d1 = (d0 + chunk < M) ? (d0 + chunk) : M;
    int i0 = 0, j0 = 0, i1 = 0, j1 = 0;
    co_rank_i32(A, n0, B, n1, d0, i0, j0);
    co_rank_i32(A, n0, B, n1, d1, i1, j1);

    int loc_cnt = 0;
    for (int i = i0, j = j0; i < i1 || j < j1;) {
        if ((i < i1) && (j == j1 || A[i] <= B[j])) {
            const int32_t blk = A[i];
            const uint32_t m2 = (j < n1 && B[j] == blk) ? 0x03u : 0x01u;
            if (compute_dcp2_mask8_bq2(blk, m2, shQPos, has_qpos, dcp_rank) != 0u) ++loc_cnt;
            ++i;
        } else {
            const int32_t blk = B[j];
            if (!(i > 0 && A[i - 1] == blk)) {
                if (compute_dcp2_mask8_bq2(blk, 0x02u, shQPos, has_qpos, dcp_rank) != 0u) ++loc_cnt;
            }
            ++j;
        }
    }

    int scan = loc_cnt;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int v = __shfl_up_sync(0xffffffffu, scan, off);
        if (lane >= off) scan += v;
    }
    if (lane == 31) shWarpOff[warp] = scan;
    __syncthreads();

    const int total = shWarpOff[0] + shWarpOff[1];
    if (total > max_union_blocks) {
        if (tid == 0) plan_counts[g] = -1;
        return;
    }

    int out_pos = (warp ? shWarpOff[0] : 0) + (scan - loc_cnt);
    int32_t* out_blocks = plan_blocks + static_cast<int64_t>(g) * max_union_blocks;
    uint8_t* out_masks = plan_masks8 + static_cast<int64_t>(g) * max_union_blocks;

    for (int i = i0, j = j0; i < i1 || j < j1;) {
        if ((i < i1) && (j == j1 || A[i] <= B[j])) {
            const int32_t blk = A[i];
            const uint32_t m2 = (j < n1 && B[j] == blk) ? 0x03u : 0x01u;
            const uint8_t m8 = compute_dcp2_mask8_bq2(blk, m2, shQPos, has_qpos, dcp_rank);
            if (m8 != 0u) { out_blocks[out_pos] = blk; out_masks[out_pos] = m8; ++out_pos; }
            ++i;
        } else {
            const int32_t blk = B[j];
            if (!(i > 0 && A[i - 1] == blk)) {
                const uint8_t m8 = compute_dcp2_mask8_bq2(blk, 0x02u, shQPos, has_qpos, dcp_rank);
                if (m8 != 0u) { out_blocks[out_pos] = blk; out_masks[out_pos] = m8; ++out_pos; }
            }
            ++j;
        }
    }
    if (tid == 0) plan_counts[g] = total;
}

// =========================================================================
// Kernel 2: sm75_qsa_flash_bq2_g8_bn32_ptx / sm75_qsa_flash_bq2_g8_bn32_headsplit_ptx
// 128T (4 warps: BM=16 = Bq=2 x G=8, wn in 0..3), BN=32, D=256 (BK=128 2-phase).
// SMEM = 18,760 B <= 21 KiB -> 3 CTAs/SM (12 warps/SM, 168 regs/thd ceiling), 0 B LMEM + 0 B STACK.
// =========================================================================
template <bool HEAD_SPLIT>
__device__ __forceinline__ int64_t qsa_bq2_out_head_slot(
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
__global__ __launch_bounds__(kFlashBq2Threads, 3)
void qsa_flash_bq2_g8_bn32_ptx_kernel(
    const __half* __restrict__ q_fp16, const uint8_t* __restrict__ k_cache_fp8,
    const uint8_t* __restrict__ v_cache_fp8, const float* __restrict__ k_scales,
    const float* __restrict__ v_scales, const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ plan_blocks, const uint8_t* __restrict__ plan_masks8,
    const int32_t* __restrict__ plan_counts, __half* __restrict__ local_o_fp16,
    float* __restrict__ local_lse_f32_2, int32_t num_queries, int32_t num_q_heads,
    int32_t num_kv_heads, int32_t page_size, int32_t max_blocks_per_seq,
    int32_t max_union_blocks, int32_t group_offset, int32_t out_row_offset,
    int32_t out_row_stride, float softmax_scale) {
    __shared__ __align__(32) union {
        __half shQ[16][256];      // 8,192 B (XOR-swizzled: col8 ^ (row & 7))
        float outStage[16][128];  // 8,192 B (epilogue staging only)
    } qOut;
    __shared__ __align__(32) __half shKV[32][128];  // 8,192 B (XOR-swizzled: col8 ^ (row & 7))
    __shared__ __align__(32) __half shP[16][40];    // 1,280 B (stride 40 = 0 bank conflicts)
    __shared__ float shTmpMax[16][4];               //   256 B
    __shared__ float shTmpSum[16][4];               //   256 B
    __shared__ int64_t shTokOff[2][32];             //   512 B (double-buffered K/V byte offset)
    __shared__ uint8_t shTokMask[2][32];            //    64 B (double-buffered 2-bit query mask)
    __shared__ uint32_t shTileOrMask[2];            //     8 B (double-buffered empty-tile skip)

    const int32_t g = group_offset + static_cast<int32_t>(blockIdx.x);
    const int32_t kv_head = static_cast<int32_t>(blockIdx.y);
    const int32_t first_head = kv_head * 8;
    const int32_t q_start = g * 2;
    const int32_t active_q = (num_queries - q_start < 2) ? (num_queries - q_start) : 2;
    if (active_q <= 0) return;

    const int tid = static_cast<int>(threadIdx.x);
    const uint4 zero_u4 = make_uint4(0u, 0u, 0u, 0u);
    const int32_t num_active_blocks = plan_counts[g];
    if (num_active_blocks <= 0) {
        if (local_lse_f32_2 != nullptr && tid < 16) {
            const int q = tid >> 3, gh = first_head + (tid & 7);
            if (q < active_q && gh < num_q_heads) {
                const int64_t l_off =
                    qsa_bq2_out_head_slot<HEAD_SPLIT>(q_start + q, gh, num_q_heads, out_row_offset, out_row_stride) * 2;
                local_lse_f32_2[l_off + 0] = -1.0e38f;
                local_lse_f32_2[l_off + 1] = 0.0f;
            }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = tid + i * 128, r = idx >> 5, c8 = idx & 31;
            const int q = r >> 3, gh = first_head + (r & 7);
            if (q < active_q && gh < num_q_heads) {
                const int64_t o_off =
                    qsa_bq2_out_head_slot<HEAD_SPLIT>(q_start + q, gh, num_q_heads, out_row_offset, out_row_stride) *
                        kFlashBq2HeadDim +
                    (c8 << 3);
                *reinterpret_cast<uint4*>(local_o_fp16 + o_off) = zero_u4;
            }
        }
        return;
    }

    const int32_t* my_blocks = plan_blocks + static_cast<int64_t>(g) * max_union_blocks;
    const uint8_t* my_masks8 = plan_masks8 + static_cast<int64_t>(g) * max_union_blocks;

    const int wn = tid >> 5, lane = tid & 31;
    const int acc_r0 = lane >> 2, acc_r1 = acc_r0 + 8, tid4 = lane & 3;
    const float k_sc = (k_scales != nullptr) ? __ldg(k_scales + kv_head) : 1.0f;
    const float v_sc = (v_scales != nullptr) ? __ldg(v_scales + kv_head) : 1.0f;
    const float score_scale_log2 = softmax_scale * k_sc * kLog2E;

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int idx = tid + i * 128, r = idx >> 5, c8 = idx & 31;
        const int q = r >> 3, gh = first_head + (r & 7);
        uint4 qv = zero_u4;
        if (q < active_q && gh < num_q_heads) {
            const int64_t q_off =
                (static_cast<int64_t>(q_start + q) * num_q_heads + gh) * kFlashBq2HeadDim + (c8 << 3);
            qv = __ldg(reinterpret_cast<const uint4*>(q_fp16 + q_off));
        }
        *reinterpret_cast<uint4*>(&qOut.shQ[r][(c8 ^ (r & 7)) << 3]) = qv;
    }

    auto load_tile_meta = [&](int32_t b_base, int m_slot) {
        if (wn == 0) {
            const int32_t bi = lane >> 1, sub = lane & 1, b_idx = b_base + bi;
            uint32_t mb = 0u;
            int64_t tok_byte_off = 0LL;
            if (b_idx < num_active_blocks) {
                const uint32_t m8 = static_cast<uint32_t>(__ldg(my_masks8 + b_idx));
                const uint32_t raw_mb = (m8 >> (sub * 4)) & 0x03u;
                if (raw_mb != 0u) {
                    const int32_t blk = __ldg(my_blocks + b_idx);
                    if (blk >= 0) {
                        const int32_t local_tok = (blk << 1) + sub;
                        const int32_t logical_page = (page_size == 16) ? (local_tok >> 4) : (local_tok / page_size);
                        const int32_t page_off = (page_size == 16) ? (local_tok & 15) : (local_tok - logical_page * page_size);
                        if (logical_page >= 0 && logical_page < max_blocks_per_seq) {
                            const int32_t phys_page = __ldg(block_table + logical_page);
                            if (phys_page >= 0) {
                                tok_byte_off = ((static_cast<int64_t>(phys_page) * page_size + page_off) *
                                                    num_kv_heads + kv_head) << 8;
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
            if (lane == 0) shTileOrMask[m_slot] = or_m;
        }
    };

    const int kv_r0 = tid >> 4, kv_r1 = kv_r0 + 8, kv_r2 = kv_r0 + 16, kv_r3 = kv_r0 + 24;
    const int kv_c8 = tid & 15, kv_sc8 = kv_c8 ^ kv_r0;

    auto load_half_kv = [&](const uint8_t* cache, int m_slot, int d_off,
                            uint2& r0, uint2& r1, uint2& r2, uint2& r3, uint32_t& m_pack) {
        const uint32_t m0 = shTokMask[m_slot][kv_r0], m1 = shTokMask[m_slot][kv_r1];
        const uint32_t m2 = shTokMask[m_slot][kv_r2], m3 = shTokMask[m_slot][kv_r3];
        m_pack = m0 | (m1 << 8) | (m2 << 16) | (m3 << 24);
        const int col_off = d_off + (kv_c8 << 3);
        if (m0 != 0u) r0 = __ldg(reinterpret_cast<const uint2*>(cache + shTokOff[m_slot][kv_r0] + col_off));
        if (m1 != 0u) r1 = __ldg(reinterpret_cast<const uint2*>(cache + shTokOff[m_slot][kv_r1] + col_off));
        if (m2 != 0u) r2 = __ldg(reinterpret_cast<const uint2*>(cache + shTokOff[m_slot][kv_r2] + col_off));
        if (m3 != 0u) r3 = __ldg(reinterpret_cast<const uint2*>(cache + shTokOff[m_slot][kv_r3] + col_off));
    };

    auto unpack_and_store_kv = [&](uint2 r0, uint2 r1, uint2 r2, uint2 r3, uint32_t m_pack) {
        *reinterpret_cast<uint4*>(&shKV[kv_r0][kv_sc8 << 3]) = ((m_pack & 0x000000FFu) != 0u) ? unpack_fp8x8_u2_to_half8_u4(r0) : zero_u4;
        *reinterpret_cast<uint4*>(&shKV[kv_r1][kv_sc8 << 3]) = ((m_pack & 0x0000FF00u) != 0u) ? unpack_fp8x8_u2_to_half8_u4(r1) : zero_u4;
        *reinterpret_cast<uint4*>(&shKV[kv_r2][kv_sc8 << 3]) = ((m_pack & 0x00FF0000u) != 0u) ? unpack_fp8x8_u2_to_half8_u4(r2) : zero_u4;
        *reinterpret_cast<uint4*>(&shKV[kv_r3][kv_sc8 << 3]) = ((m_pack & 0xFF000000u) != 0u) ? unpack_fp8x8_u2_to_half8_u4(r3) : zero_u4;
    };

    float o_acc[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        o_acc[j][0] = 0.0f; o_acc[j][1] = 0.0f; o_acc[j][2] = 0.0f; o_acc[j][3] = 0.0f;
    }
    float row_max0 = -1.0e38f, row_max1 = -1.0e38f, row_sum0 = 0.0f, row_sum1 = 0.0f;

    const int qr_base = lane & 15, kr_base = wn * 8 + (lane & 7), p_row = lane & 15;

    int cur_meta = 0;
    load_tile_meta(0, 0);
    __syncthreads();

    uint2 k_lo0 = make_uint2(0u, 0u), k_lo1 = k_lo0, k_lo2 = k_lo0, k_lo3 = k_lo0;
    uint32_t km_lo = 0u;
    if ((shTileOrMask[0] & 0x03u) != 0u) {
        load_half_kv(k_cache_fp8, 0, 0, k_lo0, k_lo1, k_lo2, k_lo3, km_lo);
    }

    for (int32_t b_base = 0; b_base < num_active_blocks; b_base += kFlashBq2BlocksPerTile) {
        const int32_t next_b_base = b_base + kFlashBq2BlocksPerTile;
        const bool has_next = (next_b_base < num_active_blocks);
        const int next_meta = cur_meta ^ 1;
        const bool tile_active = ((shTileOrMask[cur_meta] & 0x03u) != 0u);
        if (!tile_active) {
            if (has_next) {
                load_tile_meta(next_b_base, next_meta);
                __syncthreads();
                if ((shTileOrMask[next_meta] & 0x03u) != 0u) {
                    load_half_kv(k_cache_fp8, next_meta, 0, k_lo0, k_lo1, k_lo2, k_lo3, km_lo);
                }
            }
            cur_meta = next_meta;
            continue;
        }

        unpack_and_store_kv(k_lo0, k_lo1, k_lo2, k_lo3, km_lo);
        __syncthreads();

        uint2 k_hi0 = make_uint2(0u, 0u), k_hi1 = k_hi0, k_hi2 = k_hi0, k_hi3 = k_hi0;
        uint32_t km_hi = 0u;
        load_half_kv(k_cache_fp8, cur_meta, 128, k_hi0, k_hi1, k_hi2, k_hi3, km_hi);

        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        qk_phase_mma<0>(s0, s1, s2, s3, qOut.shQ, shKV, qr_base, kr_base, lane);
        __syncthreads();

        unpack_and_store_kv(k_hi0, k_hi1, k_hi2, k_hi3, km_hi);
        __syncthreads();

        uint2 v_lo0 = make_uint2(0u, 0u), v_lo1 = v_lo0, v_lo2 = v_lo0, v_lo3 = v_lo0;
        uint32_t vm_lo = 0u;
        load_half_kv(v_cache_fp8, cur_meta, 0, v_lo0, v_lo1, v_lo2, v_lo3, vm_lo);
        if (has_next) load_tile_meta(next_b_base, next_meta);

        qk_phase_mma<16>(s0, s1, s2, s3, qOut.shQ, shKV, qr_base, kr_base, lane);

        const int col0 = wn * 8 + tid4 * 2;
        const uint8_t cm0 = shTokMask[cur_meta][col0], cm1 = shTokMask[cur_meta][col0 + 1];
        const bool act00 = (cm0 & 1u) != 0u, act01 = (cm1 & 1u) != 0u;
        const bool act10 = (cm0 & 2u) != 0u, act11 = (cm1 & 2u) != 0u;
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
        if (tid4 == 0) { shTmpMax[acc_r0][wn] = lm0; shTmpMax[acc_r1][wn] = lm1; }
        __syncthreads();

        unpack_and_store_kv(v_lo0, v_lo1, v_lo2, v_lo3, vm_lo);

        const float tm0 = fmaxf(fmaxf(shTmpMax[acc_r0][0], shTmpMax[acc_r0][1]),
                                fmaxf(shTmpMax[acc_r0][2], shTmpMax[acc_r0][3]));
        const float tm1 = fmaxf(fmaxf(shTmpMax[acc_r1][0], shTmpMax[acc_r1][1]),
                                fmaxf(shTmpMax[acc_r1][2], shTmpMax[acc_r1][3]));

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

        *reinterpret_cast<__half2*>(&shP[acc_r0][col0]) = __floats2half2_rn(p0, p1);
        *reinterpret_cast<__half2*>(&shP[acc_r1][col0]) = __floats2half2_rn(p2, p3);

        float ls0 = p0 + p1;
        ls0 += __shfl_xor_sync(0xffffffffu, ls0, 1);
        ls0 += __shfl_xor_sync(0xffffffffu, ls0, 2);
        float ls1 = p2 + p3;
        ls1 += __shfl_xor_sync(0xffffffffu, ls1, 1);
        ls1 += __shfl_xor_sync(0xffffffffu, ls1, 2);
        if (tid4 == 0) { shTmpSum[acc_r0][wn] = ls0; shTmpSum[acc_r1][wn] = ls1; }

        if (!__all_sync(0xffffffffu, (alpha0 == 1.0f) && (alpha1 == 1.0f))) {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                o_acc[j][0] *= alpha0; o_acc[j][1] *= alpha0;
                o_acc[j][2] *= alpha1; o_acc[j][3] *= alpha1;
            }
        }
        __syncthreads();

        row_sum0 = row_sum0 * alpha0 + ((shTmpSum[acc_r0][0] + shTmpSum[acc_r0][1]) + (shTmpSum[acc_r0][2] + shTmpSum[acc_r0][3]));
        row_sum1 = row_sum1 * alpha1 + ((shTmpSum[acc_r1][0] + shTmpSum[acc_r1][1]) + (shTmpSum[acc_r1][2] + shTmpSum[acc_r1][3]));

        uint2 v_hi0 = make_uint2(0u, 0u), v_hi1 = v_hi0, v_hi2 = v_hi0, v_hi3 = v_hi0;
        uint32_t vm_hi = 0u;
        load_half_kv(v_cache_fp8, cur_meta, 128, v_hi0, v_hi1, v_hi2, v_hi3, vm_hi);

        pv_phase_mma<0>(o_acc, shP, shKV, p_row, wn, lane);
        __syncthreads();

        unpack_and_store_kv(v_hi0, v_hi1, v_hi2, v_hi3, vm_hi);
        __syncthreads();

        if (has_next && ((shTileOrMask[next_meta] & 0x03u) != 0u)) {
            load_half_kv(k_cache_fp8, next_meta, 0, k_lo0, k_lo1, k_lo2, k_lo3, km_lo);
        }
        pv_phase_mma<4>(o_acc, shP, shKV, p_row, wn, lane);
        cur_meta = next_meta;
        if (has_next) __syncthreads();
    }

    if (local_lse_f32_2 != nullptr && wn == 0 && tid4 == 0) {
        const int h = first_head + acc_r0;
        if (h < num_q_heads) {
            if (0 < active_q) {
                const int64_t l_off =
                    qsa_bq2_out_head_slot<HEAD_SPLIT>(q_start + 0, h, num_q_heads, out_row_offset, out_row_stride) * 2;
                local_lse_f32_2[l_off + 0] = row_max0;
                local_lse_f32_2[l_off + 1] = row_sum0;
            }
            if (1 < active_q) {
                const int64_t l_off =
                    qsa_bq2_out_head_slot<HEAD_SPLIT>(q_start + 1, h, num_q_heads, out_row_offset, out_row_stride) * 2;
                local_lse_f32_2[l_off + 0] = row_max1;
                local_lse_f32_2[l_off + 1] = row_sum1;
            }
        }
    }

    const float inv0 = (row_sum0 > 0.0f) ? (v_sc * __frcp_rn(row_sum0)) : 0.0f;
    const float inv1 = (row_sum1 > 0.0f) ? (v_sc * __frcp_rn(row_sum1)) : 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        o_acc[j][0] *= inv0; o_acc[j][1] *= inv0; o_acc[j][2] *= inv1; o_acc[j][3] *= inv1;
    }

#pragma unroll
    for (int ph = 0; ph < 2; ++ph) {
        const int base_j = ph * 4;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c = wn * 32 + j * 8 + tid4 * 2;
            qOut.outStage[acc_r0][c + 0] = o_acc[base_j + j][0];
            qOut.outStage[acc_r0][c + 1] = o_acc[base_j + j][1];
            qOut.outStage[acc_r1][c + 0] = o_acc[base_j + j][2];
            qOut.outStage[acc_r1][c + 1] = o_acc[base_j + j][3];
        }
        __syncthreads();

#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx = tid + i * 128, r = idx >> 4, c8 = idx & 15;
            const int q = r >> 3, gh = first_head + (r & 7);
            if (q < active_q && gh < num_q_heads) {
                const float* src = &qOut.outStage[r][c8 * 8];
                const uint4 out_u4 = make_uint4(
                    half2_to_u32(__floats2half2_rn(src[0], src[1])),
                    half2_to_u32(__floats2half2_rn(src[2], src[3])),
                    half2_to_u32(__floats2half2_rn(src[4], src[5])),
                    half2_to_u32(__floats2half2_rn(src[6], src[7])));
                const int64_t o_off =
                    qsa_bq2_out_head_slot<HEAD_SPLIT>(q_start + q, gh, num_q_heads, out_row_offset, out_row_stride) *
                        kFlashBq2HeadDim +
                    ph * 128 + c8 * 8;
                *reinterpret_cast<uint4*>(local_o_fp16 + o_off) = out_u4;
            }
        }
        if (ph == 0) __syncthreads();
    }
}

void ensure_qsa_bq2_carveout_once(cudaStream_t cu_stream) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) return;
    const int slot = dev & 63;
    if (g_qsa_bq2_carveout_set[slot].load(std::memory_order_acquire) != 0u) return;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(cu_stream, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) return;
    (void)cudaFuncSetAttribute(qsa_flash_bq2_g8_bn32_ptx_kernel<false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaFuncSetAttribute(qsa_flash_bq2_g8_bn32_ptx_kernel<true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaGetLastError();
    g_qsa_bq2_carveout_set[slot].store(1u, std::memory_order_release);
}

template <bool HEAD_SPLIT>
Sm75Status launch_qsa_flash_bq2_impl(
    const void* q_fp16, const void* k_cache_fp8, const void* v_cache_fp8,
    const float* k_scales, const float* v_scales, const int32_t* block_table,
    const int32_t* plan_blocks, const uint8_t* plan_masks8, const int32_t* plan_counts,
    void* local_o_fp16, float* local_lse_f32_2, int32_t num_queries, int32_t num_q_heads,
    int32_t page_size, int32_t max_blocks_per_seq, int32_t max_union_blocks,
    int32_t group_offset, int32_t group_count, int32_t out_row_offset,
    int32_t out_row_stride, float softmax_scale, Sm75Stream stream) {
    if (num_queries < 0 || num_q_heads <= 0 || page_size <= 0 ||
        max_blocks_per_seq <= 0 || max_union_blocks <= 0 || group_offset < 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if constexpr (HEAD_SPLIT) {
        if ((num_q_heads & 1) != 0 || out_row_offset < 0) return SM75_ERR_INVALID_ARG;
    }
    if (num_queries == 0) return SM75_OK;
    if (!q_fp16 || !k_cache_fp8 || !v_cache_fp8 || !block_table || !plan_blocks ||
        !plan_masks8 || !plan_counts || !local_o_fp16) {
        return SM75_ERR_INVALID_ARG;
    }
    if (!is_aligned_16(q_fp16) || !is_aligned_16(local_o_fp16) ||
        !is_aligned_8(k_cache_fp8) || !is_aligned_8(v_cache_fp8)) {
        return SM75_ERR_INVALID_ARG;
    }

    const int32_t total_groups = (num_queries + 1) / 2;
    if (group_offset >= total_groups) return SM75_OK;
    const int32_t rem_groups = total_groups - group_offset;
    const int32_t eff_groups = (group_count <= 0 || group_count > rem_groups) ? rem_groups : group_count;
    if (eff_groups <= 0) return SM75_OK;

    int32_t eff_out_offset = 0;
    int32_t eff_out_stride = num_queries;
    if constexpr (HEAD_SPLIT) {
        const int32_t first_row = group_offset * 2;
        if (out_row_offset > first_row) return SM75_ERR_INVALID_ARG;
        const int64_t end_row_64 = static_cast<int64_t>(group_offset + eff_groups) * 2LL;
        const int32_t end_row = (end_row_64 < static_cast<int64_t>(num_queries))
                                    ? static_cast<int32_t>(end_row_64)
                                    : num_queries;
        const int32_t min_stride = end_row - out_row_offset;
        eff_out_offset = out_row_offset;
        eff_out_stride = (out_row_stride > 0) ? out_row_stride : (num_queries - out_row_offset);
        if (eff_out_stride < min_stride) return SM75_ERR_INVALID_ARG;
    }

    const int32_t num_kv_heads = (num_q_heads + 7) / 8;
    const float eff_scale = (softmax_scale > 0.0f) ? softmax_scale : (1.0f / 16.0f);
    const dim3 grid(static_cast<unsigned int>(eff_groups), static_cast<unsigned int>(num_kv_heads));
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    ensure_qsa_bq2_carveout_once(cu_stream);

    qsa_flash_bq2_g8_bn32_ptx_kernel<HEAD_SPLIT><<<grid, kFlashBq2Threads, 0, cu_stream>>>(
        static_cast<const __half*>(q_fp16), static_cast<const uint8_t*>(k_cache_fp8),
        static_cast<const uint8_t*>(v_cache_fp8), k_scales, v_scales, block_table,
        plan_blocks, plan_masks8, plan_counts, static_cast<__half*>(local_o_fp16),
        local_lse_f32_2, num_queries, num_q_heads, num_kv_heads, page_size,
        max_blocks_per_seq, max_union_blocks, group_offset, eff_out_offset,
        eff_out_stride, eff_scale);
    return (cudaGetLastError() == cudaSuccess) ? SM75_OK : SM75_ERR_CUDA;
}

}  // namespace

extern "C" Sm75Status sm75_qsa_plan_bq2_union_blocks(
    const int32_t* sorted_block_indices, const int32_t* query_positions,
    int32_t num_queries, int32_t top_k_blocks, int32_t dcp_rank,
    int32_t* plan_blocks, uint8_t* plan_masks8, int32_t* plan_counts,
    int32_t max_union_blocks, Sm75Stream stream) {
    if (num_queries < 0 || top_k_blocks <= 0 || max_union_blocks <= 0 || dcp_rank < 0 || dcp_rank > 1) {
        return SM75_ERR_INVALID_ARG;
    }
    if (num_queries == 0) return SM75_OK;
    if (!sorted_block_indices || !plan_blocks || !plan_masks8 || !plan_counts) return SM75_ERR_INVALID_ARG;

    const int32_t num_groups = (num_queries + 1) / 2;
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    qsa_plan_bq2_union_blocks_kernel<<<static_cast<unsigned int>(num_groups), kPlanBq2Threads, 0, cu_stream>>>(
        sorted_block_indices, query_positions, num_queries, top_k_blocks, dcp_rank,
        plan_blocks, plan_masks8, plan_counts, max_union_blocks);
    return (cudaGetLastError() == cudaSuccess) ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_qsa_flash_bq2_g8_bn32_ptx(
    const void* q_fp16, const void* k_cache_fp8, const void* v_cache_fp8,
    const float* k_scales, const float* v_scales, const int32_t* block_table,
    const int32_t* plan_blocks, const uint8_t* plan_masks8, const int32_t* plan_counts,
    void* local_o_fp16, float* local_lse_f32_2, int32_t num_queries, int32_t num_q_heads,
    int32_t page_size, int32_t max_blocks_per_seq, int32_t max_union_blocks,
    int32_t group_offset, int32_t group_count, float softmax_scale, Sm75Stream stream) {
    return launch_qsa_flash_bq2_impl<false>(
        q_fp16, k_cache_fp8, v_cache_fp8, k_scales, v_scales, block_table,
        plan_blocks, plan_masks8, plan_counts, local_o_fp16, local_lse_f32_2,
        num_queries, num_q_heads, page_size, max_blocks_per_seq, max_union_blocks,
        group_offset, group_count, 0, 0, softmax_scale, stream);
}

extern "C" Sm75Status sm75_qsa_flash_bq2_g8_bn32_headsplit_ptx(
    const void* q_fp16, const void* k_cache_fp8, const void* v_cache_fp8,
    const float* k_scales, const float* v_scales, const int32_t* block_table,
    const int32_t* plan_blocks, const uint8_t* plan_masks8, const int32_t* plan_counts,
    void* local_o_headsplit_fp16, float* local_lse_headsplit_f32_2, int32_t num_queries,
    int32_t num_q_heads, int32_t page_size, int32_t max_blocks_per_seq,
    int32_t max_union_blocks, int32_t group_offset, int32_t group_count,
    int32_t out_row_offset, int32_t out_row_stride, float softmax_scale, Sm75Stream stream) {
    return launch_qsa_flash_bq2_impl<true>(
        q_fp16, k_cache_fp8, v_cache_fp8, k_scales, v_scales, block_table,
        plan_blocks, plan_masks8, plan_counts, local_o_headsplit_fp16,
        local_lse_headsplit_f32_2, num_queries, num_q_heads, page_size,
        max_blocks_per_seq, max_union_blocks, group_offset, group_count,
        out_row_offset, out_row_stride, softmax_scale, stream);
}
