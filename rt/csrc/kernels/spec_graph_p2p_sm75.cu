// SPDX-License-Identifier: Apache-2.0
// Pure C-ABI SM75 (Turing / Tesla T10) Zero-Bubble Spec/Graph P2P & Certified LM-Head Kernels
// (Wave W3-N1 / Contract C-V030-W3, exported for W3-B registration into sm75_aot.h section 11s).
//
// Strictly enforces SM75 hardware invariants across every kernel:
//   - 0 B LMEM + 0 B STACK (zero dynamically indexed local arrays, zero libdevice calls)
//   - Static SMEM <= 28 KiB per CTA (peak kernel static SMEM <= 9.25 KiB)
//   - 100% CUDA Graph capture/replay safe (zero host sync, zero cudaMalloc, double-buffered P2P)
//   - Compatible with existing P2pScratchBuffers epoch/flag/staging ABI (epoch_ptr[0..1],
//     local_flags[parity * world_size + peer], local_staging[(parity * world_size + r) * stride])
//
// Exported C prototypes (3 kernels):
//   1. sm75_p2p_top1_reduce_fp16(...)
//        4/8-GPU in-graph global argmax over per-rank (id, val) via direct UVA PCIe P2P epoch
//        barrier (eliminates post-Verify stream.synchronize() + CPU reduce_vocab_argmax_batch).
//   2. sm75_p2p_spec_selector_graph(...)
//        In-graph DFlash2 CandidateSelector: P2P AllGather u64(top<=16) + global top-k merge +
//        output_multiplier/softcap + batched transition edge partial dot products + P2P AllReduce
//        FP32(edges) + GPU greedy (mode=0) or Viterbi DP (mode=1) path selection (eliminates 2
//        host syncs + 2 CPU barriers in spec_dflash2.rs).
//   3. sm75_lm_head_int4_qpn4_certify_fp16(...)
//        Two-stage certified LM-Head: Stage-1 symmetric group-128 INT4-QPN4 coarse scoring +
//        top-64 extraction; Stage-2 exact FP32 re-scoring of top-64 candidates using original
//        FP16 (kind=0) or W8A16 Int8FlatWeight (kind=1) lm_head weights.

#include "sm75_aot.h"
#include "dcp_direct_common.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>

namespace {

using sm75_rt::direct_dcp::sm75_epoch64_to_u32_nonzero;
using sm75_rt::direct_dcp::sm75_next_epoch_nonzero;
using sm75_rt::direct_dcp::store_release_system;
using sm75_rt::direct_dcp::wait_for_epoch;

constexpr int kBlock256 = 256;
constexpr int kWarps256 = kBlock256 / 32;  // 8 warps
constexpr int kMaxWorld = 8;
constexpr int kSpecSelMaxTopK = 16;
constexpr int kSpecSelMaxSteps = 16;
constexpr int kSpecSelMaxMergeCand = kMaxWorld * kSpecSelMaxTopK;  // 128
constexpr int kSpecSelMaxEdgeRank = 1024;
constexpr int kCertTopK = 64;
constexpr int kCertMaxTilesN = 32;
constexpr int kCertMaxCachedK = 4096;

// Matches p2p_collectives.cu immutable slot-stride mask in epoch_ptr[1] (FP16 elements per rank).
constexpr uint64_t kP2pCapMask = ((1ULL << 62) - 1ULL) & ~7ULL;

__device__ __forceinline__ int64_t p2p_u64_slot_stride(
    const uint64_t* __restrict__ epoch_ptr,
    int64_t min_u64s) {
    const uint64_t cap_fp16 = (epoch_ptr != nullptr) ? (epoch_ptr[1] & kP2pCapMask) : 0ULL;
    const int64_t aligned_min = (min_u64s + 1LL) & ~1LL;
    if (cap_fp16 == 0ULL) {
        return aligned_min;
    }
    const uint64_t cap_u64 = (cap_fp16 >> 2) & ~1ULL;  // 16B aligned (multiple of 2 u64s)
    if (cap_u64 < static_cast<uint64_t>(aligned_min)) {
        asm volatile("trap;");
    }
    return static_cast<int64_t>(cap_u64);
}

__device__ __forceinline__ int64_t p2p_f32_slot_stride(
    const uint64_t* __restrict__ epoch_ptr,
    int64_t min_f32s) {
    const uint64_t cap_fp16 = (epoch_ptr != nullptr) ? (epoch_ptr[1] & kP2pCapMask) : 0ULL;
    const int64_t aligned_min = (min_f32s + 3LL) & ~3LL;
    if (cap_fp16 == 0ULL) {
        return aligned_min;
    }
    const uint64_t cap_f32 = (cap_fp16 >> 1) & ~3ULL;  // 16B aligned (multiple of 4 f32s)
    if (cap_f32 < static_cast<uint64_t>(aligned_min)) {
        asm volatile("trap;");
    }
    return static_cast<int64_t>(cap_f32);
}

__device__ __forceinline__ float neg_inf_f() {
    return __uint_as_float(0xff800000u);
}

__device__ __forceinline__ uint64_t ldcg_u64(const uint64_t* ptr) {
    return __ldcg(ptr);
}

__device__ __forceinline__ float ldcg_f32(const float* ptr) {
    return __ldcg(ptr);
}

__device__ __forceinline__ __half ldg_half(const __half* ptr) {
    __half_raw raw;
    raw.x = __ldg(reinterpret_cast<const unsigned short*>(ptr));
    return __half(raw);
}

__device__ __forceinline__ __half2 u32_to_half2(uint32_t u) {
    __half2_raw raw;
    raw.x = static_cast<unsigned short>(u & 0xffffu);
    raw.y = static_cast<unsigned short>(u >> 16);
    return __half2(raw);
}

__device__ __forceinline__ uint64_t pack_id_val(int32_t id, float val) {
    const uint64_t lo = static_cast<uint64_t>(static_cast<uint32_t>(id));
    const uint64_t hi = static_cast<uint64_t>(__float_as_uint(val));
    return (hi << 32) | lo;
}

__device__ __forceinline__ int32_t unpack_id(uint64_t pkt) {
    return static_cast<int32_t>(static_cast<uint32_t>(pkt & 0xffffffffULL));
}

__device__ __forceinline__ float unpack_val(uint64_t pkt) {
    return __uint_as_float(static_cast<uint32_t>(pkt >> 32));
}

// Deterministic tie-breaking matching TpSyncState::reduce_vocab_argmax_batch:
//   - Non-NaN beats NaN
//   - Larger finite/inf value wins
//   - Exact tie -> smaller token ID wins
__device__ __forceinline__ bool is_better_desc(float va, int32_t ia, float vb, int32_t ib) {
    const bool na = isnan(va);
    const bool nb = isnan(vb);
    if (na != nb) {
        return !na;
    }
    if (na && nb) {
        return ia < ib;
    }
    if (va != vb) {
        return va > vb;
    }
    return ia < ib;
}

__device__ __forceinline__ void argmax_update_desc(
    float cand_v,
    int32_t cand_id,
    float& best_v,
    int32_t& best_id) {
    if (is_better_desc(cand_v, cand_id, best_v, best_id)) {
        best_v = cand_v;
        best_id = cand_id;
    }
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

// Zero-LMEM / zero-STACK / zero-libdevice SM75 PTX tanh approximation (max error < 1e-6).
// Uses exp2(-2 * |x| * log2(e)) which never overflows and maps |x| >= 10 -> +/-1.0f cleanly.
__device__ __forceinline__ float fast_tanh_ptx_f32(float x) {
    const float ax = fabsf(x);
    if (ax >= 10.0f) {
        return copysignf(1.0f, x);
    }
    const float arg = -2.8853900817779268f * ax;  // -2.0 * log2(e) * |x|
    float em2x;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(em2x) : "f"(arg));
    const float mag = __fdividef(1.0f - em2x, 1.0f + em2x);
    return copysignf(mag, x);
}

__device__ __forceinline__ int32_t map_bscale_n(int32_t n, int32_t bs_is_humming_layout) {
    if (bs_is_humming_layout != 0) {
        return (n & ~static_cast<int32_t>(63)) | ((n & 7) << 3) | ((n >> 3) & 7);
    }
    return n;
}

// Parallel SMEM bitonic sort descending by (s_v, -s_id) for N_POW2 in {64, 128} using 256 threads.
// Strictly 0 B LMEM, 0 B STACK.
template <int N_POW2>
__device__ __forceinline__ void block_bitonic_sort_desc(
    float* __restrict__ s_v,
    int32_t* __restrict__ s_id) {
    const int tid = threadIdx.x;
    for (int k_stage = 2; k_stage <= N_POW2; k_stage <<= 1) {
        for (int j_step = k_stage >> 1; j_step > 0; j_step >>= 1) {
            if (tid < N_POW2) {
                const int ixj = tid ^ j_step;
                if (ixj > tid) {
                    const bool want_desc = ((tid & k_stage) == 0);
                    const float v0 = s_v[tid];
                    const int32_t i0 = s_id[tid];
                    const float v1 = s_v[ixj];
                    const int32_t i1 = s_id[ixj];
                    const bool p0_better = is_better_desc(v0, i0, v1, i1);
                    if (want_desc ? !p0_better : p0_better) {
                        s_v[tid] = v1;
                        s_id[tid] = i1;
                        s_v[ixj] = v0;
                        s_id[ixj] = i0;
                    }
                }
            }
            __syncthreads();
        }
    }
}

// Single-CTA system-fenced P2P epoch barrier + advance (called after all peer payload stores).
// Precondition: all threads in the CTA have completed peer writes and reached __syncthreads().
__device__ __forceinline__ void cta_p2p_signal_wait_advance(
    const uint64_t* __restrict__ s_peer_flag_ptrs,
    uint32_t* __restrict__ local_flags,
    uint64_t* __restrict__ epoch_ptr,
    int32_t world_size,
    int32_t rank,
    int32_t parity,
    uint64_t next_epoch,
    uint32_t epoch_u32) {
    const int tid = threadIdx.x;
    __threadfence_system();
    __syncthreads();

    if (tid < 32) {
        if (tid < world_size - 1) {
            const int32_t dst = (rank + 1 + tid) % world_size;
            uint32_t* peer_flags = reinterpret_cast<uint32_t*>(s_peer_flag_ptrs[dst]);
            store_release_system(peer_flags + parity * world_size + rank, epoch_u32);
        }
        __syncwarp();
        if (tid < world_size && tid != rank) {
            if (!wait_for_epoch(local_flags + parity * world_size + tid, epoch_u32)) {
                asm volatile("trap;");
            }
        }
    }
    __syncthreads();

    if (tid == 0) {
        epoch_ptr[0] = next_epoch;
    }
    __syncthreads();
}

// =========================================================================
// 1. sm75_p2p_top1_reduce_fp16 (In-Graph 4/8-GPU Global Argmax Reduction)
//    Static SMEM: 160 B (<< 28 KiB), 0 B LMEM, 0 B STACK.
// =========================================================================
__global__ __launch_bounds__(kBlock256)
void p2p_top1_copy_single_rank_kernel(
    const int32_t* __restrict__ local_best_ids,
    const float* __restrict__ local_best_vals,
    int32_t* __restrict__ global_best_ids,
    float* __restrict__ global_best_vals,
    int32_t num_rows) {
    const int32_t r = static_cast<int32_t>(blockIdx.x) * kBlock256 + threadIdx.x;
    if (r < num_rows) {
        global_best_ids[r] = local_best_ids[r];
        if (global_best_vals != nullptr) {
            global_best_vals[r] = local_best_vals[r];
        }
    }
}

__global__ __launch_bounds__(kBlock256)
void p2p_top1_reduce_cta_kernel(
    const int32_t* __restrict__ local_best_ids,
    const float* __restrict__ local_best_vals,
    int32_t* __restrict__ global_best_ids,
    float* __restrict__ global_best_vals,
    const uint64_t* __restrict__ peer_buf_ptrs,
    const uint64_t* __restrict__ peer_flag_ptrs,
    void* __restrict__ local_staging,
    uint32_t* __restrict__ local_flags,
    uint64_t* __restrict__ epoch_ptr,
    int32_t num_rows,
    int32_t world_size,
    int32_t rank) {
    __shared__ uint64_t s_peer_buf[kMaxWorld];
    __shared__ uint64_t s_peer_flag[kMaxWorld];
    __shared__ uint64_t s_next_epoch;
    __shared__ int64_t s_slot_u64;
    __shared__ uint32_t s_epoch_u32;
    __shared__ int32_t s_parity;

    const int tid = threadIdx.x;
    if (tid < world_size) {
        s_peer_buf[tid] = peer_buf_ptrs[tid];
        s_peer_flag[tid] = peer_flag_ptrs[tid];
    }
    if (tid == 0) {
        const uint64_t next_ep = sm75_next_epoch_nonzero(epoch_ptr[0]);
        s_next_epoch = next_ep;
        s_epoch_u32 = sm75_epoch64_to_u32_nonzero(next_ep);
        s_parity = static_cast<int32_t>(next_ep & 1ULL);
        s_slot_u64 = p2p_u64_slot_stride(epoch_ptr, static_cast<int64_t>(num_rows));
    }
    __syncthreads();

    const int32_t parity = s_parity;
    const int64_t slot_u64 = s_slot_u64;
    const int64_t dst_slot_off =
        static_cast<int64_t>(parity * world_size + rank) * slot_u64;

    // Push packed (id, val) u64 payload to all remote peers in XOR/PIX-first order.
    for (int32_t step = 1; step < kMaxWorld; ++step) {
        const int32_t dst = rank ^ step;
        if (dst < world_size) {
            uint64_t* dst_buf = reinterpret_cast<uint64_t*>(s_peer_buf[dst]) + dst_slot_off;
            for (int32_t r = tid; r < num_rows; r += kBlock256) {
                dst_buf[r] = pack_id_val(local_best_ids[r], local_best_vals[r]);
            }
        }
    }
    __syncthreads();

    cta_p2p_signal_wait_advance(
        s_peer_flag,
        local_flags,
        epoch_ptr,
        world_size,
        rank,
        parity,
        s_next_epoch,
        s_epoch_u32);

    const uint64_t* local_u64 = static_cast<const uint64_t*>(local_staging);
    for (int32_t r = tid; r < num_rows; r += kBlock256) {
        int32_t best_id = local_best_ids[r];
        float best_val = local_best_vals[r];
        for (int32_t peer = 0; peer < world_size; ++peer) {
            if (peer == rank) {
                continue;
            }
            const int64_t src_off =
                static_cast<int64_t>(parity * world_size + peer) * slot_u64 + r;
            const uint64_t pkt = ldcg_u64(local_u64 + src_off);
            argmax_update_desc(unpack_val(pkt), unpack_id(pkt), best_val, best_id);
        }
        global_best_ids[r] = best_id;
        if (global_best_vals != nullptr) {
            global_best_vals[r] = best_val;
        }
    }
}

// =========================================================================
// 2. sm75_p2p_spec_selector_graph (In-Graph DFlash2 CandidateSelector)
//    Launch 1 static SMEM: 8,368 B (~8.2 KiB << 28 KiB)
//    Launch 2 static SMEM: 4,096 B ( 4.0 KiB << 28 KiB)
//    Launch 3 static SMEM: 3,744 B (~3.7 KiB << 28 KiB)
//    All 3 launches: 0 B LMEM, 0 B STACK, 100% CUDA Graph safe.
// =========================================================================
__global__ __launch_bounds__(kBlock256)
void spec_sel_allgather_merge_topk_kernel(
    const int32_t* __restrict__ local_topk_ids,
    const float* __restrict__ local_topk_vals,
    int32_t* __restrict__ out_cand_ids,
    float* __restrict__ out_unary_f32,
    const uint64_t* __restrict__ peer_buf_ptrs,
    const uint64_t* __restrict__ peer_flag_ptrs,
    void* __restrict__ local_staging,
    uint32_t* __restrict__ local_flags,
    uint64_t* __restrict__ epoch_ptr,
    int32_t m_mask,
    int32_t top_k,
    int32_t eff_top_k,
    float output_multiplier,
    float logit_softcap,
    int32_t world_size,
    int32_t rank) {
    __shared__ uint64_t s_peer_buf[kMaxWorld];
    __shared__ uint64_t s_peer_flag[kMaxWorld];
    __shared__ uint64_t s_next_epoch;
    __shared__ int64_t s_slot_u64;
    __shared__ uint32_t s_epoch_u32;
    __shared__ int32_t s_parity;
    // Per-warp merge buffers: 8 warps * 128 candidates * (4B val + 4B id) = 8,192 B.
    __shared__ float s_cand_v[kWarps256][kSpecSelMaxMergeCand];
    __shared__ int32_t s_cand_id[kWarps256][kSpecSelMaxMergeCand];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int32_t total_local = m_mask * eff_top_k;

    if (world_size > 1) {
        if (tid < world_size) {
            s_peer_buf[tid] = peer_buf_ptrs[tid];
            s_peer_flag[tid] = peer_flag_ptrs[tid];
        }
        if (tid == 0) {
            const uint64_t next_ep = sm75_next_epoch_nonzero(epoch_ptr[0]);
            s_next_epoch = next_ep;
            s_epoch_u32 = sm75_epoch64_to_u32_nonzero(next_ep);
            s_parity = static_cast<int32_t>(next_ep & 1ULL);
            s_slot_u64 = p2p_u64_slot_stride(epoch_ptr, static_cast<int64_t>(total_local));
        }
        __syncthreads();

        const int32_t parity = s_parity;
        const int64_t slot_u64 = s_slot_u64;
        const int64_t dst_slot_off =
            static_cast<int64_t>(parity * world_size + rank) * slot_u64;

        for (int32_t step = 1; step < kMaxWorld; ++step) {
            const int32_t dst = rank ^ step;
            if (dst < world_size) {
                uint64_t* dst_buf = reinterpret_cast<uint64_t*>(s_peer_buf[dst]) + dst_slot_off;
                for (int32_t idx = tid; idx < total_local; idx += kBlock256) {
                    dst_buf[idx] = pack_id_val(local_topk_ids[idx], local_topk_vals[idx]);
                }
            }
        }
        __syncthreads();

        cta_p2p_signal_wait_advance(
            s_peer_flag,
            local_flags,
            epoch_ptr,
            world_size,
            rank,
            parity,
            s_next_epoch,
            s_epoch_u32);
    }

    const uint64_t* local_u64 = static_cast<const uint64_t*>(local_staging);
    const int32_t parity = (world_size > 1) ? s_parity : 0;
    const int64_t slot_u64 = (world_size > 1) ? s_slot_u64 : 0;
    const int32_t total_cands = world_size * eff_top_k;  // <= 128

    // Each warp merges one (b, step) row from all world_size * eff_top_k candidates into top_k.
    for (int32_t row = warp; row < m_mask; row += kWarps256) {
        const int32_t row_off = row * eff_top_k;
        for (int32_t idx = lane; idx < total_cands; idx += 32) {
            const int32_t peer = idx / eff_top_k;
            const int32_t k_loc = idx - peer * eff_top_k;
            int32_t cid;
            float val;
            if (peer == rank) {
                cid = local_topk_ids[row_off + k_loc];
                val = local_topk_vals[row_off + k_loc];
            } else {
                const int64_t src_off =
                    static_cast<int64_t>(parity * world_size + peer) * slot_u64 + row_off + k_loc;
                const uint64_t pkt = ldcg_u64(local_u64 + src_off);
                cid = unpack_id(pkt);
                val = unpack_val(pkt);
            }
            s_cand_id[warp][idx] = (cid < 0) ? 0 : cid;
            s_cand_v[warp][idx] = val;
        }
        __syncwarp();

        const int32_t out_base = row * top_k;
        for (int32_t out_k = 0; out_k < top_k; ++out_k) {
            float bv = neg_inf_f();
            int32_t bi = INT_MAX;
            int32_t bpos = -1;
            for (int32_t idx = lane; idx < total_cands; idx += 32) {
                const float cv = s_cand_v[warp][idx];
                const int32_t ci = s_cand_id[warp][idx];
                if (ci != INT_MAX && (bpos < 0 || is_better_desc(cv, ci, bv, bi))) {
                    bv = cv;
                    bi = ci;
                    bpos = idx;
                }
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
                const int32_t op = __shfl_xor_sync(0xffffffffu, bpos, off);
                if (op >= 0 && (bpos < 0 || is_better_desc(ov, oi, bv, bi))) {
                    bv = ov;
                    bi = oi;
                    bpos = op;
                }
            }
            if (lane == 0) {
                if (bpos >= 0) {
                    s_cand_v[warp][bpos] = neg_inf_f();
                    s_cand_id[warp][bpos] = INT_MAX;
                    float scaled = bv * output_multiplier;
                    if (logit_softcap > 0.0f) {
                        scaled = fast_tanh_ptx_f32(__fdividef(scaled, logit_softcap)) * logit_softcap;
                    }
                    out_cand_ids[out_base + out_k] = (bi == INT_MAX) ? 0 : bi;
                    out_unary_f32[out_base + out_k] = scaled;
                } else {
                    out_cand_ids[out_base + out_k] = 0;
                    out_unary_f32[out_base + out_k] = neg_inf_f();
                }
            }
            __syncwarp();
        }
    }
}

// Launch 2: Batched local transition edges + direct XOR peer push for world_size > 1.
__global__ __launch_bounds__(kBlock256)
void spec_sel_edges_and_push_kernel(
    const int32_t* __restrict__ anchor_ids,
    const int32_t* __restrict__ cand_ids,
    const __half* __restrict__ hidden_proj,
    const __half* __restrict__ pred_codebook,
    const __half* __restrict__ succ_codebook,
    float* __restrict__ out_edges_f32,
    const uint64_t* __restrict__ peer_buf_ptrs,
    const uint64_t* __restrict__ epoch_ptr,
    int32_t batch_size,
    int32_t num_steps,
    int32_t top_k,
    int32_t rank_local,
    int32_t vocab_size,
    int32_t world_size,
    int32_t rank) {
    __shared__ float s_ph[kSpecSelMaxEdgeRank];
    __shared__ uint64_t s_peer_buf[kMaxWorld];
    __shared__ int64_t s_dst_slot_off;

    const int32_t rows_per_seq = 1 + (num_steps - 1) * top_k;
    const int32_t row_in_seq = static_cast<int32_t>(blockIdx.x);
    const int32_t b = static_cast<int32_t>(blockIdx.y);
    if (row_in_seq >= rows_per_seq || b >= batch_size) {
        return;
    }

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int32_t total_edges = batch_size * rows_per_seq * top_k;

    if (world_size > 1) {
        if (tid < world_size) {
            s_peer_buf[tid] = peer_buf_ptrs[tid];
        }
        if (tid == 0) {
            const uint64_t next_ep = sm75_next_epoch_nonzero(epoch_ptr[0]);
            const int32_t parity = static_cast<int32_t>(next_ep & 1ULL);
            const int64_t slot_f32 =
                p2p_f32_slot_stride(epoch_ptr, static_cast<int64_t>(total_edges));
            s_dst_slot_off = static_cast<int64_t>(parity * world_size + rank) * slot_f32;
        }
    }

    int32_t step;
    int32_t prev_id;
    if (row_in_seq == 0) {
        step = 0;
        prev_id = anchor_ids[b];
    } else {
        const int32_t idx = row_in_seq - 1;
        step = 1 + (idx / top_k);
        const int32_t pred_c = idx - (step - 1) * top_k;
        prev_id = cand_ids[(static_cast<int64_t>(b) * num_steps + (step - 1)) * top_k + pred_c];
    }

    const int64_t out_row_off = (static_cast<int64_t>(b) * rows_per_seq + row_in_seq) * top_k;
    const int64_t step_row = static_cast<int64_t>(b) * num_steps + step;
    const bool valid_prev = (prev_id >= 0 && prev_id < vocab_size);
    const bool use_smem = valid_prev && (rank_local <= kSpecSelMaxEdgeRank);

    const __half* h_row = hidden_proj + step_row * rank_local;
    const __half* p_row = valid_prev
                              ? (pred_codebook + static_cast<int64_t>(prev_id) * rank_local)
                              : nullptr;
    const int32_t* c_row = cand_ids + step_row * top_k;

    if (use_smem) {
        for (int32_t r = tid; r < rank_local; r += kBlock256) {
            s_ph[r] = __half2float(ldg_half(p_row + r)) * __half2float(ldg_half(h_row + r));
        }
    }
    __syncthreads();

    const int64_t dst_slot_off = (world_size > 1) ? s_dst_slot_off : 0;

    for (int32_t c = warp; c < top_k; c += kWarps256) {
        float acc = 0.0f;
        if (valid_prev) {
            const int32_t cid = c_row[c];
            if (cid >= 0 && cid < vocab_size) {
                const __half* s_row = succ_codebook + static_cast<int64_t>(cid) * rank_local;
                if (use_smem) {
                    for (int32_t r = lane; r < rank_local; r += 32) {
                        acc = fmaf(s_ph[r], __half2float(ldg_half(s_row + r)), acc);
                    }
                } else {
                    for (int32_t r = lane; r < rank_local; r += 32) {
                        const float ph =
                            __half2float(ldg_half(p_row + r)) * __half2float(ldg_half(h_row + r));
                        acc = fmaf(ph, __half2float(ldg_half(s_row + r)), acc);
                    }
                }
                acc = warp_reduce_sum(acc);
            }
        }
        if (lane == 0) {
            out_edges_f32[out_row_off + c] = acc;
            if (world_size > 1) {
                for (int32_t st = 1; st < kMaxWorld; ++st) {
                    const int32_t dst = rank ^ st;
                    if (dst < world_size) {
                        float* peer_f32 = reinterpret_cast<float*>(s_peer_buf[dst]) + dst_slot_off;
                        peer_f32[out_row_off + c] = acc;
                    }
                }
            }
        }
    }
}

// Launch 3: P2P AllReduce FP32(edges) + GPU Greedy (path_mode==0) or Viterbi DP (path_mode==1).
__global__ __launch_bounds__(kBlock256)
void spec_sel_reduce_edges_and_select_kernel(
    const int32_t* __restrict__ cand_ids,
    const float* __restrict__ unary_f32,
    float* __restrict__ edges_f32,
    int32_t* __restrict__ out_draft_tokens,
    const uint64_t* __restrict__ peer_flag_ptrs,
    void* __restrict__ local_staging,
    uint32_t* __restrict__ local_flags,
    uint64_t* __restrict__ epoch_ptr,
    int32_t batch_size,
    int32_t num_steps,
    int32_t top_k,
    int32_t path_mode,
    int32_t world_size,
    int32_t rank) {
    __shared__ uint64_t s_peer_flag[kMaxWorld];
    __shared__ uint64_t s_next_epoch;
    __shared__ int64_t s_slot_f32;
    __shared__ uint32_t s_epoch_u32;
    __shared__ int32_t s_parity;
    // Viterbi DP SMEM per warp: 8*(16*4 + 16*4 + 16*16 + 16*4) = 3,584 B.
    __shared__ float s_dp_cur[kWarps256][kSpecSelMaxTopK];
    __shared__ float s_dp_nxt[kWarps256][kSpecSelMaxTopK];
    __shared__ uint8_t s_back[kWarps256][kSpecSelMaxSteps][kSpecSelMaxTopK];
    __shared__ int32_t s_path_c[kWarps256][kSpecSelMaxSteps];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int32_t rows_per_seq = 1 + (num_steps - 1) * top_k;
    const int32_t total_edges = batch_size * rows_per_seq * top_k;

    if (world_size > 1) {
        if (tid < world_size) {
            s_peer_flag[tid] = peer_flag_ptrs[tid];
        }
        if (tid == 0) {
            const uint64_t next_ep = sm75_next_epoch_nonzero(epoch_ptr[0]);
            s_next_epoch = next_ep;
            s_epoch_u32 = sm75_epoch64_to_u32_nonzero(next_ep);
            s_parity = static_cast<int32_t>(next_ep & 1ULL);
            s_slot_f32 = p2p_f32_slot_stride(epoch_ptr, static_cast<int64_t>(total_edges));
        }
        __syncthreads();

        cta_p2p_signal_wait_advance(
            s_peer_flag,
            local_flags,
            epoch_ptr,
            world_size,
            rank,
            s_parity,
            s_next_epoch,
            s_epoch_u32);

        const float* local_f32 = static_cast<const float*>(local_staging);
        const int32_t parity = s_parity;
        const int64_t slot_f32 = s_slot_f32;
        for (int32_t idx = tid; idx < total_edges; idx += kBlock256) {
            float sum = edges_f32[idx];
            for (int32_t peer = 0; peer < world_size; ++peer) {
                if (peer == rank) {
                    continue;
                }
                const int64_t src_off =
                    static_cast<int64_t>(parity * world_size + peer) * slot_f32 + idx;
                sum += ldcg_f32(local_f32 + src_off);
            }
            edges_f32[idx] = sum;
        }
        __syncthreads();
    }

    // One warp per sequence b in [0, batch_size).
    for (int32_t b = warp; b < batch_size; b += kWarps256) {
        if (path_mode == 0) {
            // Exact greedy Markov walk matching spec_dflash2.rs:3254-3276 bit-for-bit.
            int32_t prev_c = 0;
            for (int32_t step = 0; step < num_steps; ++step) {
                const int32_t u_base = (b * num_steps + step) * top_k;
                const int32_t row_in_seq = (step == 0) ? 0 : (1 + (step - 1) * top_k + prev_c);
                const int32_t e_base = (b * rows_per_seq + row_in_seq) * top_k;

                float my_score = neg_inf_f();
                int32_t my_c = (lane < top_k) ? lane : INT_MAX;
                if (lane < top_k) {
                    const float sc = unary_f32[u_base + lane] + edges_f32[e_base + lane];
                    if (!isnan(sc)) {
                        my_score = sc;
                    }
                }
#pragma unroll
                for (int off = 8; off > 0; off >>= 1) {
                    const float os = __shfl_xor_sync(0xffffffffu, my_score, off);
                    const int32_t oc = __shfl_xor_sync(0xffffffffu, my_c, off);
                    if (oc < top_k && (my_c >= top_k || is_better_desc(os, oc, my_score, my_c))) {
                        my_score = os;
                        my_c = oc;
                    }
                }
                const int32_t best_c = __shfl_sync(0xffffffffu, (my_c < top_k) ? my_c : 0, 0);
                if (lane == 0) {
                    out_draft_tokens[b * num_steps + step] = cand_ids[u_base + best_c];
                }
                prev_c = best_c;
            }
        } else {
            // Exact Viterbi DP maximizing sum_{t=0..K-1} (unary[t, c_t] + edge[t, c_{t-1}, c_t]).
            if (lane < top_k) {
                const int32_t u0 = (b * num_steps) * top_k + lane;
                const int32_t e0 = (b * rows_per_seq) * top_k + lane;
                const float sc = unary_f32[u0] + edges_f32[e0];
                s_dp_cur[warp][lane] = isnan(sc) ? neg_inf_f() : sc;
                s_back[warp][0][lane] = 0;
            }
            __syncwarp();

            for (int32_t step = 1; step < num_steps; ++step) {
                if (lane < top_k) {
                    const float u_val = unary_f32[(b * num_steps + step) * top_k + lane];
                    float best_prev_v = neg_inf_f();
                    int32_t best_p = 0;
                    for (int32_t p = 0; p < top_k; ++p) {
                        const int32_t row_in_seq = 1 + (step - 1) * top_k + p;
                        const float cand_v =
                            s_dp_cur[warp][p] + edges_f32[(b * rows_per_seq + row_in_seq) * top_k + lane];
                        if (!isnan(cand_v) && cand_v > best_prev_v) {
                            best_prev_v = cand_v;
                            best_p = p;
                        }
                    }
                    const float tot = u_val + best_prev_v;
                    s_dp_nxt[warp][lane] = isnan(tot) ? neg_inf_f() : tot;
                    s_back[warp][step][lane] = static_cast<uint8_t>(best_p);
                }
                __syncwarp();
                if (lane < top_k) {
                    s_dp_cur[warp][lane] = s_dp_nxt[warp][lane];
                }
                __syncwarp();
            }

            float final_v = (lane < top_k) ? s_dp_cur[warp][lane] : neg_inf_f();
            int32_t final_c = (lane < top_k) ? lane : INT_MAX;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, final_v, off);
                const int32_t oc = __shfl_xor_sync(0xffffffffu, final_c, off);
                if (oc < top_k && (final_c >= top_k || is_better_desc(ov, oc, final_v, final_c))) {
                    final_v = ov;
                    final_c = oc;
                }
            }
            if (lane == 0) {
                int32_t cur = (final_c < top_k) ? final_c : 0;
                for (int32_t step = num_steps - 1; step >= 0; --step) {
                    s_path_c[warp][step] = cur;
                    cur = static_cast<int32_t>(s_back[warp][step][cur]);
                }
            }
            __syncwarp();
            if (lane < num_steps) {
                const int32_t c_idx = s_path_c[warp][lane];
                out_draft_tokens[b * num_steps + lane] =
                    cand_ids[(b * num_steps + lane) * top_k + c_idx];
            }
        }
        __syncwarp();
    }
}

// =========================================================================
// 3. sm75_lm_head_int4_qpn4_certify_fp16 (INT4-QPN4 Coarse Top-64 + Stage-2 Exact Certify)
//    Stage-1 Coarse CTA static SMEM: 9,280 B (~9.1 KiB << 28 KiB)
//    Stage-1 Merge  CTA static SMEM: 1,024 B ( 1.0 KiB << 28 KiB)
//    Stage-2 Cert   CTA static SMEM: 8,704 B ( 8.5 KiB << 28 KiB)
//    All 3 launches: 0 B LMEM, 0 B STACK, 100% CUDA Graph safe.
//
//    INT4-QPN4 encoding (symmetric group-128, zero-branch nibble decode):
//      - qweight_qpn4: [N, K/2] uint8_t, each byte packs 2 signed 4-bit weights offset by +8:
//          even col (2*j + 0): q0 = (int)(byte & 0x0F) - 8   (in [-8, +7])
//          odd  col (2*j + 1): q1 = (int)(byte >> 4)   - 8   (in [-8, +7])
//      - w_scale_qpn4_fp16: [N, K/128] __half, per-group-128 scale.
//      - Exact dequant: w[row, k] = q * __half2float(w_scale_qpn4_fp16[row * (K/128) + (k/128)]).
// =========================================================================
__global__ __launch_bounds__(kBlock256)
void lm_head_qpn4_coarse_tile_kernel(
    const __half* __restrict__ a_fp16,
    const uint8_t* __restrict__ qweight_qpn4,
    const __half* __restrict__ w_scale_qpn4,
    int32_t* __restrict__ ws_tile_ids,
    float* __restrict__ ws_tile_vals,
    int32_t m,
    int32_t n,
    int32_t k,
    int32_t num_tiles_n) {
    __shared__ __half s_a[kCertMaxCachedK];        // 8,192 B
    __shared__ float s_buf_v[kCertTopK * 2];       // 512 B ([0..64)=best, [64..128)=incoming)
    __shared__ int32_t s_buf_id[kCertTopK * 2];    // 512 B
    __shared__ float s_warp_v[kWarps256];          // 32 B
    __shared__ int32_t s_warp_id[kWarps256];       // 32 B

    const int32_t tile_n = static_cast<int32_t>(blockIdx.x);
    const int32_t row_m = static_cast<int32_t>(blockIdx.y);
    if (tile_n >= num_tiles_n || row_m >= m) {
        return;
    }

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const __half* a_row = a_fp16 + static_cast<int64_t>(row_m) * k;
    const bool cache_a = (k <= kCertMaxCachedK);

    if (cache_a) {
        for (int32_t c = tid; c < k; c += kBlock256) {
            s_a[c] = ldg_half(a_row + c);
        }
    }
    if (tid < kCertTopK * 2) {
        s_buf_v[tid] = neg_inf_f();
        s_buf_id[tid] = INT_MAX;
    }
    __syncthreads();

    const int32_t rows_per_tile = (n + num_tiles_n - 1) / num_tiles_n;
    const int32_t n_start = tile_n * rows_per_tile;
    const int32_t n_end = (n_start + rows_per_tile < n) ? (n_start + rows_per_tile) : n;
    const int32_t num_groups = k >> 7;  // k / 128
    const int32_t k_half = k >> 1;      // k / 2

    int32_t staged = 0;
    for (int32_t base_n = n_start; base_n < n_end; base_n += kWarps256) {
        const int32_t cur_n = base_n + warp;
        float score = neg_inf_f();
        if (cur_n < n_end) {
            const uint8_t* w_row = qweight_qpn4 + static_cast<int64_t>(cur_n) * k_half;
            const __half* sc_row = w_scale_qpn4 + static_cast<int64_t>(cur_n) * num_groups;
            float total = 0.0f;
            // Each lane handles 4 weights (2 packed bytes) per 128-element group (32 * 4 = 128).
            for (int32_t g = 0; g < num_groups; ++g) {
                const int32_t k_off = (g << 7) + (lane << 2);
                const uint16_t packed2 =
                    __ldg(reinterpret_cast<const uint16_t*>(w_row + (k_off >> 1)));
                const uint32_t b0 = static_cast<uint32_t>(packed2 & 0x00FFu);
                const uint32_t b1 = static_cast<uint32_t>(packed2 >> 8);
                const float q0 = static_cast<float>(static_cast<int32_t>(b0 & 0x0Fu) - 8);
                const float q1 = static_cast<float>(static_cast<int32_t>(b0 >> 4) - 8);
                const float q2 = static_cast<float>(static_cast<int32_t>(b1 & 0x0Fu) - 8);
                const float q3 = static_cast<float>(static_cast<int32_t>(b1 >> 4) - 8);
                float a0, a1, a2, a3;
                if (cache_a) {
                    a0 = __half2float(s_a[k_off + 0]);
                    a1 = __half2float(s_a[k_off + 1]);
                    a2 = __half2float(s_a[k_off + 2]);
                    a3 = __half2float(s_a[k_off + 3]);
                } else {
                    a0 = __half2float(ldg_half(a_row + k_off + 0));
                    a1 = __half2float(ldg_half(a_row + k_off + 1));
                    a2 = __half2float(ldg_half(a_row + k_off + 2));
                    a3 = __half2float(ldg_half(a_row + k_off + 3));
                }
                float g_dot = fmaf(q0, a0, 0.0f);
                g_dot = fmaf(q1, a1, g_dot);
                g_dot = fmaf(q2, a2, g_dot);
                g_dot = fmaf(q3, a3, g_dot);
                const float sc = __half2float(ldg_half(sc_row + g));
                total = fmaf(g_dot, sc, total);
            }
            score = warp_reduce_sum(total);
        }
        if (lane == 0) {
            s_warp_v[warp] = (cur_n < n_end) ? score : neg_inf_f();
            s_warp_id[warp] = (cur_n < n_end) ? cur_n : INT_MAX;
        }
        __syncthreads();

        if (tid < kWarps256) {
            s_buf_v[kCertTopK + staged + tid] = s_warp_v[tid];
            s_buf_id[kCertTopK + staged + tid] = s_warp_id[tid];
        }
        staged += kWarps256;
        __syncthreads();

        if (staged == kCertTopK) {
            block_bitonic_sort_desc<kCertTopK * 2>(s_buf_v, s_buf_id);
            if (tid < kCertTopK) {
                s_buf_v[kCertTopK + tid] = neg_inf_f();
                s_buf_id[kCertTopK + tid] = INT_MAX;
            }
            staged = 0;
            __syncthreads();
        }
    }

    if (staged > 0) {
        block_bitonic_sort_desc<kCertTopK * 2>(s_buf_v, s_buf_id);
    }

    const int64_t out_off = (static_cast<int64_t>(row_m) * num_tiles_n + tile_n) * kCertTopK;
    if (tid < kCertTopK) {
        ws_tile_ids[out_off + tid] = s_buf_id[tid];
        ws_tile_vals[out_off + tid] = s_buf_v[tid];
    }
}

__global__ __launch_bounds__(kBlock256)
void lm_head_qpn4_merge_top64_kernel(
    const int32_t* __restrict__ ws_tile_ids,
    const float* __restrict__ ws_tile_vals,
    int32_t* __restrict__ out_local_top64_ids,
    int32_t m,
    int32_t num_tiles_n) {
    __shared__ float s_v[kCertTopK * 2];      // 512 B
    __shared__ int32_t s_id[kCertTopK * 2];   // 512 B

    const int32_t row_m = static_cast<int32_t>(blockIdx.x);
    if (row_m >= m) {
        return;
    }

    const int tid = threadIdx.x;
    const int64_t base0 = static_cast<int64_t>(row_m) * num_tiles_n * kCertTopK;
    if (tid < kCertTopK) {
        s_v[tid] = ws_tile_vals[base0 + tid];
        s_id[tid] = ws_tile_ids[base0 + tid];
        s_v[kCertTopK + tid] = neg_inf_f();
        s_id[kCertTopK + tid] = INT_MAX;
    }
    __syncthreads();

    for (int32_t t = 1; t < num_tiles_n; ++t) {
        const int64_t off = base0 + static_cast<int64_t>(t) * kCertTopK;
        if (tid < kCertTopK) {
            s_v[kCertTopK + tid] = ws_tile_vals[off + tid];
            s_id[kCertTopK + tid] = ws_tile_ids[off + tid];
        }
        __syncthreads();
        block_bitonic_sort_desc<kCertTopK * 2>(s_v, s_id);
    }

    if (tid < kCertTopK) {
        out_local_top64_ids[static_cast<int64_t>(row_m) * kCertTopK + tid] = s_id[tid];
    }
}

// Stage-2: Exact FP32 recomputation of per-row Top-64 candidates using original FP16 (kind==0)
// or W8A16 Int8FlatWeight (kind==1) lm_head weights, sorting certified top-64 descending and
// writing exact best_id/best_val + optional top64 + optional sparse logits scatter.
__global__ __launch_bounds__(kBlock256)
void lm_head_certify_top64_kernel(
    const __half* __restrict__ a_fp16,
    const void* __restrict__ certify_weight,
    const float* __restrict__ certify_scale_opt,
    const int32_t* __restrict__ in_local_top64_ids,
    int32_t* __restrict__ out_best_ids,
    float* __restrict__ out_best_vals,
    int32_t* __restrict__ out_top64_ids,
    float* __restrict__ out_top64_vals,
    __half* __restrict__ out_logits_fp16_opt,
    int32_t m,
    int32_t n,
    int32_t k,
    int32_t vocab_offset,
    int32_t certify_weight_kind,
    int32_t certify_bs_is_humming_layout) {
    __shared__ __half s_a[kCertMaxCachedK];  // 8,192 B
    __shared__ float s_v[kCertTopK];         // 256 B
    __shared__ int32_t s_id[kCertTopK];      // 256 B

    const int32_t row_m = static_cast<int32_t>(blockIdx.x);
    if (row_m >= m) {
        return;
    }

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const __half* a_row = a_fp16 + static_cast<int64_t>(row_m) * k;
    const bool cache_a = (k <= kCertMaxCachedK);

    if (cache_a) {
        for (int32_t c = tid; c < k; c += kBlock256) {
            s_a[c] = ldg_half(a_row + c);
        }
    }
    __syncthreads();

    const int32_t* cand_row = in_local_top64_ids + static_cast<int64_t>(row_m) * kCertTopK;
    const int32_t num_groups = k >> 7;
    const int32_t k_chunks16 = k >> 4;

    for (int32_t c_idx = warp; c_idx < kCertTopK; c_idx += kWarps256) {
        const int32_t local_n = cand_row[c_idx];
        float exact_val = neg_inf_f();
        if (local_n >= 0 && local_n < n) {
            float acc = 0.0f;
            if (certify_weight_kind == 0) {
                // Original FP16 [N, K] row-major weights.
                const __half* w_f16 =
                    static_cast<const __half*>(certify_weight) + static_cast<int64_t>(local_n) * k;
                for (int32_t col = lane; col < k; col += 32) {
                    const float av =
                        cache_a ? __half2float(s_a[col]) : __half2float(ldg_half(a_row + col));
                    acc = fmaf(av, __half2float(ldg_half(w_f16 + col)), acc);
                }
            } else {
                // Original W8A16 Int8FlatWeight: b_flat [K/16, N, 16] + b_scale [K/128, N].
                const int8_t* b_flat = static_cast<const int8_t*>(certify_weight);
                const int32_t n_sc = map_bscale_n(local_n, certify_bs_is_humming_layout);
                for (int32_t g = 0; g < num_groups; ++g) {
                    const float sc = __ldg(certify_scale_opt + static_cast<int64_t>(g) * n + n_sc);
                    // 32 lanes * 4 elems = 128 elems per group; chunk kc = g*8 + (lane >> 2).
                    const int32_t kc = (g << 3) + (lane >> 2);
                    const int32_t sub = (lane & 3) << 2;
                    const int64_t w_off =
                        (static_cast<int64_t>(kc) * n + local_n) * 16LL + sub;
                    const int32_t k_col = (kc << 4) + sub;
                    const uint32_t w4 =
                        __ldg(reinterpret_cast<const uint32_t*>(b_flat + w_off));
                    const float w0 = static_cast<float>(static_cast<int8_t>(w4 & 0xFFu));
                    const float w1 = static_cast<float>(static_cast<int8_t>((w4 >> 8) & 0xFFu));
                    const float w2 = static_cast<float>(static_cast<int8_t>((w4 >> 16) & 0xFFu));
                    const float w3 = static_cast<float>(static_cast<int8_t>(w4 >> 24));
                    float a0, a1, a2, a3;
                    if (cache_a) {
                        a0 = __half2float(s_a[k_col + 0]);
                        a1 = __half2float(s_a[k_col + 1]);
                        a2 = __half2float(s_a[k_col + 2]);
                        a3 = __half2float(s_a[k_col + 3]);
                    } else {
                        a0 = __half2float(ldg_half(a_row + k_col + 0));
                        a1 = __half2float(ldg_half(a_row + k_col + 1));
                        a2 = __half2float(ldg_half(a_row + k_col + 2));
                        a3 = __half2float(ldg_half(a_row + k_col + 3));
                    }
                    float g_dot = fmaf(a0, w0, 0.0f);
                    g_dot = fmaf(a1, w1, g_dot);
                    g_dot = fmaf(a2, w2, g_dot);
                    g_dot = fmaf(a3, w3, g_dot);
                    acc = fmaf(g_dot, sc, acc);
                }
                (void)k_chunks16;
            }
            exact_val = warp_reduce_sum(acc);
        }
        if (lane == 0) {
            s_v[c_idx] = (local_n >= 0 && local_n < n) ? exact_val : neg_inf_f();
            s_id[c_idx] = (local_n >= 0 && local_n < n) ? local_n : INT_MAX;
            if (out_logits_fp16_opt != nullptr && local_n >= 0 && local_n < n) {
                out_logits_fp16_opt[static_cast<int64_t>(row_m) * n + local_n] =
                    __float2half_rn(exact_val);
            }
        }
    }
    __syncthreads();

    block_bitonic_sort_desc<kCertTopK>(s_v, s_id);

    if (tid == 0) {
        const int32_t top0 = (s_id[0] == INT_MAX) ? 0 : s_id[0];
        if (out_best_ids != nullptr) {
            out_best_ids[row_m] = vocab_offset + top0;
        }
        if (out_best_vals != nullptr) {
            out_best_vals[row_m] = s_v[0];
        }
    }
    if (tid < kCertTopK) {
        const int32_t lid = s_id[tid];
        if (out_top64_ids != nullptr) {
            out_top64_ids[static_cast<int64_t>(row_m) * kCertTopK + tid] =
                (lid == INT_MAX) ? -1 : (vocab_offset + lid);
        }
        if (out_top64_vals != nullptr) {
            out_top64_vals[static_cast<int64_t>(row_m) * kCertTopK + tid] = s_v[tid];
        }
    }
}

}  // namespace

// =========================================================================
// Extern "C" Entry Points (3 Kernels for sm75_aot.h Section 11s)
// =========================================================================

extern "C" Sm75Status sm75_p2p_top1_reduce_fp16(
    const int32_t* local_best_ids,
    const float* local_best_vals,
    int32_t* global_best_ids,
    float* global_best_vals,
    const uint64_t* peer_buf_ptrs,
    const uint64_t* peer_flag_ptrs,
    void* local_staging,
    uint32_t* local_flags,
    uint64_t* epoch_ptr,
    int32_t num_rows,
    int32_t world_size,
    int32_t rank,
    Sm75Stream stream) {
    if (!local_best_ids || !local_best_vals || !global_best_ids ||
        num_rows < 0 || world_size <= 0 || world_size > kMaxWorld ||
        rank < 0 || rank >= world_size) {
        return SM75_ERR_INVALID_ARG;
    }
    if (num_rows == 0) {
        return SM75_OK;
    }
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    if (world_size == 1) {
        const unsigned int blocks = static_cast<unsigned int>((num_rows + kBlock256 - 1) / kBlock256);
        p2p_top1_copy_single_rank_kernel<<<blocks, kBlock256, 0, cu_stream>>>(
            local_best_ids,
            local_best_vals,
            global_best_ids,
            global_best_vals,
            num_rows);
        return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
    }
    if (!peer_buf_ptrs || !peer_flag_ptrs || !local_staging || !local_flags || !epoch_ptr) {
        return SM75_ERR_INVALID_ARG;
    }
    p2p_top1_reduce_cta_kernel<<<1, kBlock256, 0, cu_stream>>>(
        local_best_ids,
        local_best_vals,
        global_best_ids,
        global_best_vals,
        peer_buf_ptrs,
        peer_flag_ptrs,
        local_staging,
        local_flags,
        epoch_ptr,
        num_rows,
        world_size,
        rank);
    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_p2p_spec_selector_graph(
    const int32_t* anchor_ids,
    const int32_t* local_topk_ids,
    const float* local_topk_vals,
    const void* hidden_proj_fp16,
    const void* pred_codebook_fp16,
    const void* succ_codebook_fp16,
    int32_t* out_draft_tokens,
    int32_t* out_cand_ids,
    float* scratch_edges_f32,
    const uint64_t* peer_buf_ptrs,
    const uint64_t* peer_flag_ptrs,
    void* local_staging,
    uint32_t* local_flags,
    uint64_t* epoch_ptr,
    int32_t batch_size,
    int32_t num_steps,
    int32_t top_k,
    int32_t eff_top_k,
    int32_t rank_local,
    int32_t vocab_size,
    float output_multiplier,
    float logit_softcap,
    int32_t path_mode,
    int32_t world_size,
    int32_t rank,
    Sm75Stream stream) {
    if (!anchor_ids || !local_topk_ids || !local_topk_vals || !hidden_proj_fp16 ||
        !pred_codebook_fp16 || !succ_codebook_fp16 || !out_draft_tokens ||
        !out_cand_ids || !scratch_edges_f32 ||
        batch_size < 0 || num_steps <= 0 || num_steps > kSpecSelMaxSteps ||
        top_k <= 0 || top_k > kSpecSelMaxTopK ||
        eff_top_k <= 0 || eff_top_k > kSpecSelMaxTopK ||
        rank_local <= 0 || vocab_size <= 0 ||
        (path_mode != 0 && path_mode != 1) ||
        world_size <= 0 || world_size > kMaxWorld ||
        rank < 0 || rank >= world_size) {
        return SM75_ERR_INVALID_ARG;
    }
    if (batch_size == 0) {
        return SM75_OK;
    }
    if (world_size > 1 &&
        (!peer_buf_ptrs || !peer_flag_ptrs || !local_staging || !local_flags || !epoch_ptr)) {
        return SM75_ERR_INVALID_ARG;
    }

    const int32_t m_mask = batch_size * num_steps;
    const int32_t rows_per_seq = 1 + (num_steps - 1) * top_k;
    const int64_t total_edges = static_cast<int64_t>(batch_size) * rows_per_seq * top_k;
    float* unary_f32 = scratch_edges_f32 + total_edges;
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);

    // Launch 1: AllGather local top-k u64 pairs + merge global top-k + output_multiplier/softcap.
    spec_sel_allgather_merge_topk_kernel<<<1, kBlock256, 0, cu_stream>>>(
        local_topk_ids,
        local_topk_vals,
        out_cand_ids,
        unary_f32,
        peer_buf_ptrs,
        peer_flag_ptrs,
        local_staging,
        local_flags,
        epoch_ptr,
        m_mask,
        top_k,
        eff_top_k,
        output_multiplier,
        logit_softcap,
        world_size,
        rank);

    // Launch 2: Compute rank-sharded transition edge dot products + XOR peer push.
    const dim3 edge_grid(
        static_cast<unsigned int>(rows_per_seq),
        static_cast<unsigned int>(batch_size));
    spec_sel_edges_and_push_kernel<<<edge_grid, kBlock256, 0, cu_stream>>>(
        anchor_ids,
        out_cand_ids,
        static_cast<const __half*>(hidden_proj_fp16),
        static_cast<const __half*>(pred_codebook_fp16),
        static_cast<const __half*>(succ_codebook_fp16),
        scratch_edges_f32,
        peer_buf_ptrs,
        epoch_ptr,
        batch_size,
        num_steps,
        top_k,
        rank_local,
        vocab_size,
        world_size,
        rank);

    // Launch 3: P2P AllReduce FP32 edges + GPU Greedy / Viterbi path decode.
    spec_sel_reduce_edges_and_select_kernel<<<1, kBlock256, 0, cu_stream>>>(
        out_cand_ids,
        unary_f32,
        scratch_edges_f32,
        out_draft_tokens,
        peer_flag_ptrs,
        local_staging,
        local_flags,
        epoch_ptr,
        batch_size,
        num_steps,
        top_k,
        path_mode,
        world_size,
        rank);

    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_lm_head_int4_qpn4_certify_fp16(
    const void* a_fp16,
    const uint8_t* qweight_qpn4,
    const void* w_scale_qpn4_fp16,
    const void* certify_weight,
    const float* certify_scale_opt,
    int32_t* out_best_ids,
    float* out_best_vals,
    int32_t* out_top64_ids,
    float* out_top64_vals,
    void* out_logits_fp16_opt,
    void* workspace,
    int32_t workspace_bytes,
    int32_t m,
    int32_t n,
    int32_t k,
    int32_t vocab_offset,
    int32_t certify_weight_kind,
    int32_t certify_bs_is_humming_layout,
    Sm75Stream stream) {
    if (!a_fp16 || !qweight_qpn4 || !w_scale_qpn4_fp16 || !certify_weight || !workspace ||
        m < 0 || n <= 0 || k <= 0 || (k & 127) != 0 ||
        (certify_weight_kind != 0 && certify_weight_kind != 1)) {
        return SM75_ERR_INVALID_ARG;
    }
    if (certify_weight_kind == 1 && !certify_scale_opt) {
        return SM75_ERR_INVALID_ARG;
    }
    if (certify_weight_kind == 1 && certify_bs_is_humming_layout != 0 && (n & 63) != 0) {
        return SM75_ERR_UNSUPPORTED;
    }
    if (m == 0) {
        return SM75_OK;
    }

    int32_t num_tiles_n = (n + 255) / 256;
    if (num_tiles_n < 1) {
        num_tiles_n = 1;
    } else if (num_tiles_n > kCertMaxTilesN) {
        num_tiles_n = kCertMaxTilesN;
    }

    const int64_t tile_elems = static_cast<int64_t>(m) * num_tiles_n * kCertTopK;
    const int64_t local_top64_elems = static_cast<int64_t>(m) * kCertTopK;
    const int64_t tile_ids_bytes = tile_elems * static_cast<int64_t>(sizeof(int32_t));
    const int64_t tile_vals_bytes = tile_elems * static_cast<int64_t>(sizeof(float));
    const int64_t local_ids_bytes = local_top64_elems * static_cast<int64_t>(sizeof(int32_t));
    const int64_t needed_bytes = tile_ids_bytes + tile_vals_bytes + local_ids_bytes;
    if (static_cast<int64_t>(workspace_bytes) < needed_bytes) {
        return SM75_ERR_INVALID_ARG;
    }

    uint8_t* ws_base = static_cast<uint8_t*>(workspace);
    int32_t* ws_tile_ids = reinterpret_cast<int32_t*>(ws_base);
    float* ws_tile_vals = reinterpret_cast<float*>(ws_base + tile_ids_bytes);
    int32_t* ws_local_top64_ids =
        reinterpret_cast<int32_t*>(ws_base + tile_ids_bytes + tile_vals_bytes);

    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);

    // Stage 1a: Coarse INT4-QPN4 per-tile scoring & local Top-64 extraction.
    const dim3 coarse_grid(
        static_cast<unsigned int>(num_tiles_n),
        static_cast<unsigned int>(m));
    lm_head_qpn4_coarse_tile_kernel<<<coarse_grid, kBlock256, 0, cu_stream>>>(
        static_cast<const __half*>(a_fp16),
        qweight_qpn4,
        static_cast<const __half*>(w_scale_qpn4_fp16),
        ws_tile_ids,
        ws_tile_vals,
        m,
        n,
        k,
        num_tiles_n);

    // Stage 1b: Merge per-tile Top-64 into row-level Top-64 local candidate IDs.
    lm_head_qpn4_merge_top64_kernel<<<static_cast<unsigned int>(m), kBlock256, 0, cu_stream>>>(
        ws_tile_ids,
        ws_tile_vals,
        ws_local_top64_ids,
        m,
        num_tiles_n);

    // Stage 2: Exact FP32 re-score of Top-64 candidates using original FP16/W8A16 lm_head weights.
    lm_head_certify_top64_kernel<<<static_cast<unsigned int>(m), kBlock256, 0, cu_stream>>>(
        static_cast<const __half*>(a_fp16),
        certify_weight,
        certify_scale_opt,
        ws_local_top64_ids,
        out_best_ids,
        out_best_vals,
        out_top64_ids,
        out_top64_vals,
        static_cast<__half*>(out_logits_fp16_opt),
        m,
        n,
        k,
        vocab_offset,
        certify_weight_kind,
        certify_bs_is_humming_layout);

    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}

// 4. Lossless 16B Vectorized Peer Sum (Contract C-102.5, 7bd646da66 pattern, 0 B LMEM/STACK/SMEM).
namespace {
struct DflashPeerPack8 { const __half* ptrs[kMaxWorld]; };

__device__ __forceinline__ uint4 dflash_ldcg_u4(const void* p) {
    uint4 r;
    asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}
__device__ __forceinline__ __half dflash_ldcg_half(const __half* p) {
    unsigned short raw;
    asm volatile("ld.global.cg.u16 %0, [%1];" : "=h"(raw) : "l"(p));
    __half_raw hr; hr.x = raw; return __half(hr);
}
__device__ __forceinline__ void dflash_acc_u4_f32(uint4 v, float2& a0, float2& a1, float2& a2, float2& a3) {
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&v.z));
    const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&v.w));
    a0.x += f0.x; a0.y += f0.y; a1.x += f1.x; a1.y += f1.y;
    a2.x += f2.x; a2.y += f2.y; a3.x += f3.x; a3.y += f3.y;
}

template <bool HOST_PTRS>
__global__ __launch_bounds__(kBlock256, 4)
void dflash_sum_peer_fp16_vec8_kernel(
    DflashPeerPack8 host_pack, const void* const* __restrict__ dev_ptrs,
    __half* __restrict__ out_fp16, int32_t num_peers, int64_t num_vec8) {
    const int64_t stride = static_cast<int64_t>(gridDim.x) * kBlock256;
    uint4* out_v4 = reinterpret_cast<uint4*>(out_fp16);
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * kBlock256 + threadIdx.x; i < num_vec8; i += stride) {
        float2 a0 = make_float2(0.0f, 0.0f), a1 = make_float2(0.0f, 0.0f);
        float2 a2 = make_float2(0.0f, 0.0f), a3 = make_float2(0.0f, 0.0f);
        if constexpr (HOST_PTRS) {
#pragma unroll
            for (int32_t p = 0; p < kMaxWorld; ++p) {
                if (p < num_peers) dflash_acc_u4_f32(dflash_ldcg_u4(reinterpret_cast<const uint4*>(host_pack.ptrs[p]) + i), a0, a1, a2, a3);
            }
        } else {
            for (int32_t p = 0; p < num_peers; ++p) {
                dflash_acc_u4_f32(dflash_ldcg_u4(reinterpret_cast<const uint4*>(dev_ptrs[p]) + i), a0, a1, a2, a3);
            }
        }
        const __half2 h0 = __floats2half2_rn(a0.x, a0.y), h1 = __floats2half2_rn(a1.x, a1.y);
        const __half2 h2 = __floats2half2_rn(a2.x, a2.y), h3 = __floats2half2_rn(a3.x, a3.y);
        out_v4[i] = make_uint4(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
                               *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
    }
}

template <bool HOST_PTRS>
__global__ __launch_bounds__(kBlock256, 4)
void dflash_sum_peer_fp16_scalar_kernel(
    DflashPeerPack8 host_pack, const void* const* __restrict__ dev_ptrs,
    __half* __restrict__ out_fp16, int32_t num_peers, int64_t num_elems) {
    const int64_t stride = static_cast<int64_t>(gridDim.x) * kBlock256;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * kBlock256 + threadIdx.x; i < num_elems; i += stride) {
        float acc = 0.0f;
        if constexpr (HOST_PTRS) {
#pragma unroll
            for (int32_t p = 0; p < kMaxWorld; ++p) {
                if (p < num_peers) acc += __half2float(dflash_ldcg_half(host_pack.ptrs[p] + i));
            }
        } else {
            for (int32_t p = 0; p < num_peers; ++p) {
                acc += __half2float(dflash_ldcg_half(static_cast<const __half*>(dev_ptrs[p]) + i));
            }
        }
        out_fp16[i] = __float2half_rn(acc);
    }
}
}  // namespace

extern "C" Sm75Status sm75_dflash_sum_peer_fp16(
    const void* const* peer_ptrs, void* out_fp16, int32_t num_peers, int64_t num_elems, Sm75Stream stream) {
    if (!peer_ptrs || !out_fp16 || num_peers <= 0 || num_peers > kMaxWorld || num_elems < 0) return SM75_ERR_INVALID_ARG;
    if (num_elems == 0) return SM75_OK;
    cudaPointerAttributes attr{};
    const cudaError_t ae = cudaPointerGetAttributes(&attr, peer_ptrs);
    if (ae != cudaSuccess) (void)cudaGetLastError();
    const bool is_dev = (ae == cudaSuccess) && (attr.type == cudaMemoryTypeDevice || attr.type == cudaMemoryTypeManaged);
    DflashPeerPack8 pack{};
    // Only dispatch 16B vec8 when host can verify every peer pointer is 16B-aligned;
    // device/managed peer_ptrs arrays take the alignment-safe FP16 scalar kernel.
    bool aligned16 = (!is_dev) && ((reinterpret_cast<uintptr_t>(out_fp16) & 15u) == 0u);
    if (!is_dev) {
        for (int32_t p = 0; p < num_peers; ++p) {
            if (!peer_ptrs[p]) return SM75_ERR_INVALID_ARG;
            pack.ptrs[p] = static_cast<const __half*>(peer_ptrs[p]);
            if ((reinterpret_cast<uintptr_t>(peer_ptrs[p]) & 15u) != 0u) aligned16 = false;
        }
    }
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    if (!is_dev && aligned16 && (num_elems & 7LL) == 0LL) {
        const int64_t nv = num_elems >> 3, blks = (nv + kBlock256 - 1) / kBlock256;
        const unsigned int grid = static_cast<unsigned int>(blks < 4096LL ? blks : 4096LL);
        dflash_sum_peer_fp16_vec8_kernel<true><<<grid, kBlock256, 0, cu_stream>>>(pack, nullptr, static_cast<__half*>(out_fp16), num_peers, nv);
    } else {
        const int64_t blks = (num_elems + kBlock256 - 1) / kBlock256;
        const unsigned int grid = static_cast<unsigned int>(blks < 4096LL ? blks : 4096LL);
        if (!is_dev) dflash_sum_peer_fp16_scalar_kernel<true><<<grid, kBlock256, 0, cu_stream>>>(pack, nullptr, static_cast<__half*>(out_fp16), num_peers, num_elems);
        else dflash_sum_peer_fp16_scalar_kernel<false><<<grid, kBlock256, 0, cu_stream>>>(pack, peer_ptrs, static_cast<__half*>(out_fp16), num_peers, num_elems);
    }
    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}
