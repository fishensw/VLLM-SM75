// SPDX-License-Identifier: Apache-2.0
// Pure C-ABI SM75 Muse-Glimmer Decode 4-in-1 Fused P2P Collective (Contract C-001.3):
//   sm75_p2p_ar_postnorm_res_prenorm_fp16:
//     Direct UVA FP16 AllReduce -> Gemma PostNorm(eps=1e-8) -> residual += normed
//     -> optional next-block Gemma PreNorm(eps=1e-5)
// ZERO FP8/INT8 compression, strictly 0 B LMEM + 0 B STACK, DP2xTP2 island-safe,
// 100% CUDA Graph capture/replay safe, zero PyTorch / Python headers.

#include "sm75_aot.h"
#include "dcp_direct_common.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <mutex>
#include <stdint.h>
#include <string.h>

namespace {

using sm75_rt::direct_dcp::sm75_next_epoch_nonzero;
using sm75_rt::direct_dcp::store_release_system;
using sm75_rt::direct_dcp::wait_for_epoch;

constexpr int kArThreads = 256;
constexpr int kArWarps = kArThreads / 32;

__device__ __forceinline__ __half2 u32_to_half2(uint32_t u) {
    __half2_raw raw;
    raw.x = static_cast<unsigned short>(u & 0xffffu);
    raw.y = static_cast<unsigned short>(u >> 16);
    return __half2(raw);
}

__device__ __forceinline__ uint32_t half2_to_u32(__half2 h) {
    __half2_raw raw = h;
    return static_cast<uint32_t>(raw.x) | (static_cast<uint32_t>(raw.y) << 16);
}

__host__ __forceinline__ bool is_aligned_16_host(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ float block_reduce_sum(float v, float* smem_warps) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    v = warp_reduce_sum(v);
    if (lane == 0) {
        smem_warps[warp] = v;
    }
    __syncthreads();
    float total = 0.0f;
    if (warp == 0) {
        const float wv = (lane < kArWarps) ? smem_warps[lane] : 0.0f;
        total = warp_reduce_sum(wv);
    }
    return total;
}

__device__ __forceinline__ bool is_aligned_16_dev(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u;
}

__device__ __forceinline__ __half ldcg_half(const __half* ptr) {
    __half_raw raw;
    raw.x = __ldcg(reinterpret_cast<const unsigned short*>(ptr));
    return __half(raw);
}

__host__ __forceinline__ unsigned int hier_grid_blocks_x(int64_t work_items) {
    int64_t blocks = (work_items + kArThreads - 1) / kArThreads;
    if (blocks < 1) {
        blocks = 1;
    } else if (blocks > 256) {
        blocks = 256;
    }
    return static_cast<unsigned int>(blocks);
}

}  // namespace

namespace v0210_p2p_muse {

constexpr int kMaxPeers = 8;
constexpr int kMaxInlineRows = 16;          // slots 1..16 for 1-launch per-row CTA barriers
constexpr int kBarrierSlots = 1 + kMaxInlineRows;  // 17 slots (slot 0 = multi-CTA)
constexpr int kBarrierPhases = 2;
constexpr int kMaxSmemF32Hidden = 8192;     // 32 KiB dynamic SMEM cap (Muse H=6656 -> 26 KiB)
constexpr int kMaxGroups = 32;

struct PeerPtrs8 {
    void* p[kMaxPeers];
};

// 128-byte padded flag/epoch line eliminates PCIe cache-line false sharing across GPUs.
struct alignas(128) BarrierLine {
    uint32_t val;
    uint32_t pad[31];
};

struct alignas(128) GroupBarrierMem {
    BarrierLine flags[kBarrierSlots][2][kBarrierPhases][kMaxPeers];
    BarrierLine epoch[kBarrierSlots][kMaxPeers];
};

struct GroupBarrierEntry {
    uint64_t key;
    GroupBarrierMem* host_mem;
    GroupBarrierMem* dev_mem[16];
};

std::mutex g_group_barrier_mu;
GroupBarrierEntry g_group_barriers[kMaxGroups] = {};
int g_num_group_barriers = 0;

__host__ inline bool detect_peer_ptrs_is_host(void* const* peer_ptrs) {
    cudaPointerAttributes attr{};
    const cudaError_t err = cudaPointerGetAttributes(&attr, peer_ptrs);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        return true;
    }
    return (attr.type == cudaMemoryTypeUnregistered || attr.type == cudaMemoryTypeHost);
}

__host__ inline uint64_t pack_group_key(int32_t world_size, const int32_t* dev_ids) {
    uint64_t key = static_cast<uint64_t>(world_size) << 56;
    for (int32_t i = 0; i < world_size; ++i) {
        key |= (static_cast<uint64_t>(dev_ids[i] & 0x7f) << (i * 7));
    }
    return key;
}

__host__ inline Sm75Status resolve_peers_and_barrier(
    void* const* peer_ptrs,
    int32_t rank,
    int32_t world_size,
    PeerPtrs8* out_host_ptrs,
    bool* out_is_host_ptrs,
    GroupBarrierMem** out_dev_barrier) {
    int my_dev = 0;
    if (cudaGetDevice(&my_dev) != cudaSuccess || my_dev < 0) {
        (void)cudaGetLastError();
        my_dev = rank;
    }

    const bool is_host = detect_peer_ptrs_is_host(peer_ptrs);
    *out_is_host_ptrs = is_host;

    int32_t dev_ids[kMaxPeers];
    const int32_t fallback_base = (my_dev / world_size) * world_size;
    for (int32_t i = 0; i < kMaxPeers; ++i) {
        out_host_ptrs->p[i] = nullptr;
        dev_ids[i] = fallback_base + i;
    }

    if (is_host) {
        for (int32_t i = 0; i < world_size; ++i) {
            if (peer_ptrs[i] == nullptr) {
                return SM75_ERR_INVALID_ARG;
            }
            out_host_ptrs->p[i] = peer_ptrs[i];
            cudaPointerAttributes pa{};
            if (cudaPointerGetAttributes(&pa, peer_ptrs[i]) != cudaSuccess || pa.device < 0) {
                (void)cudaGetLastError();
                return SM75_ERR_INVALID_ARG;
            }
            dev_ids[i] = pa.device;
        }
    }

    const uint64_t key = pack_group_key(world_size, dev_ids);
    const int dev_slot = (my_dev >= 0 && my_dev < 16) ? my_dev : 0;

    std::lock_guard<std::mutex> lock(g_group_barrier_mu);
    GroupBarrierEntry* entry = nullptr;
    for (int i = 0; i < g_num_group_barriers; ++i) {
        if (g_group_barriers[i].key == key) {
            entry = &g_group_barriers[i];
            break;
        }
    }

    if (entry != nullptr && entry->dev_mem[dev_slot] != nullptr) {
        *out_dev_barrier = entry->dev_mem[dev_slot];
        return SM75_OK;
    }

    // One-time lazy allocation guarded with Relaxed capture mode so even first-call graph capture succeeds.
    cudaStreamCaptureMode saved_mode = cudaStreamCaptureModeRelaxed;
    const bool exchanged = (cudaThreadExchangeStreamCaptureMode(&saved_mode) == cudaSuccess);
    if (!exchanged) {
        (void)cudaGetLastError();
    }

    Sm75Status st = SM75_OK;
    if (entry == nullptr) {
        if (g_num_group_barriers >= kMaxGroups) {
            st = SM75_ERR_UNSUPPORTED;
        } else {
            void* raw_host = nullptr;
            if (cudaHostAlloc(
                    &raw_host,
                    sizeof(GroupBarrierMem),
                    cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
                raw_host == nullptr) {
                (void)cudaGetLastError();
                st = SM75_ERR_CUDA;
            } else {
                memset(raw_host, 0, sizeof(GroupBarrierMem));
                entry = &g_group_barriers[g_num_group_barriers++];
                entry->key = key;
                entry->host_mem = static_cast<GroupBarrierMem*>(raw_host);
                for (int d = 0; d < 16; ++d) {
                    entry->dev_mem[d] = nullptr;
                }
            }
        }
    }

    if (st == SM75_OK && entry->dev_mem[dev_slot] == nullptr) {
        void* raw_dev = nullptr;
        if (cudaHostGetDevicePointer(&raw_dev, entry->host_mem, 0) != cudaSuccess ||
            raw_dev == nullptr) {
            (void)cudaGetLastError();
            st = SM75_ERR_CUDA;
        } else {
            entry->dev_mem[dev_slot] = static_cast<GroupBarrierMem*>(raw_dev);
        }
    }

    if (exchanged) {
        (void)cudaThreadExchangeStreamCaptureMode(&saved_mode);
    }

    if (st == SM75_OK) {
        *out_dev_barrier = entry->dev_mem[dev_slot];
    }
    return st;
}

__device__ __forceinline__ void warp_group_barrier_phase(
    GroupBarrierMem* b,
    int32_t slot,
    int32_t phase,
    uint32_t ep,
    int32_t world_size,
    int32_t rank,
    bool advance_epoch) {
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
    const int32_t parity = static_cast<int32_t>(ep & 1u);

    __threadfence_system();
    if (lane == 0) {
        store_release_system(&b->flags[slot][parity][phase][rank].val, ep);
    }
    __syncwarp();
    if (lane < world_size && lane != rank) {
        if (!wait_for_epoch(&b->flags[slot][parity][phase][lane].val, ep)) {
            asm volatile("trap;");
        }
    }
    __syncwarp();
    if (advance_epoch && lane == 0) {
        store_release_system(&b->epoch[slot][rank].val, ep);
    }
}

__global__ __launch_bounds__(32)
void v0210_barrier_kernel(
    GroupBarrierMem* b,
    int32_t slot,
    int32_t phase,
    int32_t advance_epoch,
    int32_t world_size,
    int32_t rank) {
    uint32_t cur = 0u;
    if ((threadIdx.x & 31) == 0) {
        cur = sm75_rt::direct_dcp::load_acquire_system(&b->epoch[slot][rank].val);
    }
    cur = __shfl_sync(0xffffffffu, cur, 0);
    const uint32_t ep = sm75_next_epoch_nonzero(cur);
    warp_group_barrier_phase(b, slot, phase, ep, world_size, rank, advance_epoch != 0);
}

__device__ __forceinline__ __half* load_peer_ptr_dev(
    PeerPtrs8 host_ptrs,
    void* const* dev_ptrs,
    bool is_host,
    int32_t p) {
    if (is_host) {
        // Compile-time unrolled mux avoids local array indexing -> strictly 0 B LMEM!
        void* res = host_ptrs.p[0];
        if (p == 1) res = host_ptrs.p[1];
        else if (p == 2) res = host_ptrs.p[2];
        else if (p == 3) res = host_ptrs.p[3];
        else if (p == 4) res = host_ptrs.p[4];
        else if (p == 5) res = host_ptrs.p[5];
        else if (p == 6) res = host_ptrs.p[6];
        else if (p == 7) res = host_ptrs.p[7];
        return static_cast<__half*>(res);
    }
    return static_cast<__half*>(dev_ptrs[p]);
}

template <bool IS_HOST_PTRS>
__global__ __launch_bounds__(kArThreads)
void v0210_publish_local_to_peer_fp16_kernel(
    PeerPtrs8 host_ptrs,
    void* const* dev_ptrs,
    const __half* __restrict__ local_buf,
    int32_t rank,
    int64_t num_elems) {
    __half* my_peer = load_peer_ptr_dev(host_ptrs, dev_ptrs, IS_HOST_PTRS, rank);
    if (my_peer == local_buf) {
        return;
    }
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * kArThreads + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * kArThreads;
    const bool vec8_ok = is_aligned_16_dev(local_buf) && is_aligned_16_dev(my_peer);
    const int64_t vec_n = vec8_ok ? (num_elems >> 3) : 0LL;
    if (vec_n > 0) {
        const uint4* s_v = reinterpret_cast<const uint4*>(local_buf);
        uint4* d_v = reinterpret_cast<uint4*>(my_peer);
        for (int64_t i = tid; i < vec_n; i += stride) {
            d_v[i] = s_v[i];
        }
    }
    const int64_t tail_start = vec_n << 3;
    for (int64_t i = tail_start + tid; i < num_elems; i += stride) {
        my_peer[i] = local_buf[i];
    }
}

// =========================================================================
// Muse-Glimmer Decode 4-in-1 Fused Kernel:
//   Direct UVA FP16 AllReduce -> Gemma PostNorm(eps=1e-8) -> residual += normed
//   -> optional next-block Gemma PreNorm(eps=1e-5) -> pre_out_or_null
//   - Single-launch per-row CTA mode for rows <= 16 (CUDA Graph replay safe!)
//   - 3-stage multi-CTA mode for rows > 16
//   - Dynamic SMEM [hidden_size] FP32 when hidden_size <= 8192 (26 KiB for H=6656)
// =========================================================================
__device__ __forceinline__ float read_ar_elem_balanced(
    PeerPtrs8 host_ptrs,
    void* const* dev_ptrs,
    bool is_host,
    const __half* partial_row,
    int64_t row_off,
    int32_t d,
    int32_t rank,
    int32_t world_size) {
    if (world_size == 1) {
        return __half2float(partial_row[d]);
    }
    const __half* p0 = load_peer_ptr_dev(host_ptrs, dev_ptrs, is_host, 0) + row_off;
    const __half* p1 = load_peer_ptr_dev(host_ptrs, dev_ptrs, is_host, 1) + row_off;
    const float f0 = __half2float((rank == 0) ? partial_row[d] : ldcg_half(p0 + d));
    const float f1 = __half2float((rank == 1) ? partial_row[d] : ldcg_half(p1 + d));
    if (world_size == 2) {
        return f0 + f1;
    }
    const __half* p2 = load_peer_ptr_dev(host_ptrs, dev_ptrs, is_host, 2) + row_off;
    const __half* p3 = load_peer_ptr_dev(host_ptrs, dev_ptrs, is_host, 3) + row_off;
    const float f2 = __half2float((rank == 2) ? partial_row[d] : ldcg_half(p2 + d));
    const float f3 = __half2float((rank == 3) ? partial_row[d] : ldcg_half(p3 + d));
    if (world_size == 4) {
        return (f0 + f1) + (f2 + f3);
    }
    const __half* p4 = load_peer_ptr_dev(host_ptrs, dev_ptrs, is_host, 4) + row_off;
    const __half* p5 = load_peer_ptr_dev(host_ptrs, dev_ptrs, is_host, 5) + row_off;
    const __half* p6 = load_peer_ptr_dev(host_ptrs, dev_ptrs, is_host, 6) + row_off;
    const __half* p7 = load_peer_ptr_dev(host_ptrs, dev_ptrs, is_host, 7) + row_off;
    const float f4 = __half2float((rank == 4) ? partial_row[d] : ldcg_half(p4 + d));
    const float f5 = __half2float((rank == 5) ? partial_row[d] : ldcg_half(p5 + d));
    const float f6 = __half2float((rank == 6) ? partial_row[d] : ldcg_half(p6 + d));
    const float f7 = __half2float((rank == 7) ? partial_row[d] : ldcg_half(p7 + d));
    return ((f0 + f1) + (f2 + f3)) + ((f4 + f5) + (f6 + f7));
}

template <bool IS_HOST_PTRS, bool INLINE_BARRIER, bool USE_SMEM, bool ADD_ONE>
__global__ __launch_bounds__(kArThreads, 2)
void v0210_p2p_muse_ar_postnorm_res_prenorm_kernel(
    PeerPtrs8 host_ptrs,
    void* const* dev_ptrs,
    GroupBarrierMem* barrier,
    const __half* __restrict__ partial_in,
    __half* __restrict__ residual_inout,
    const float* __restrict__ post_w_fp32,
    const float* __restrict__ pre_w_fp32,
    __half* __restrict__ pre_out,
    int32_t rank,
    int32_t world_size,
    int32_t rows,
    int32_t hidden_size,
    float post_eps,
    float pre_eps) {
    extern __shared__ float s_buf[];
    __shared__ float s_warps[kArWarps];
    __shared__ float s_rrms;

    const int32_t r = static_cast<int32_t>(blockIdx.x);
    if (r >= rows) {
        return;
    }

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int64_t row_off = static_cast<int64_t>(r) * hidden_size;
    const __half* partial_row = partial_in + row_off;
    __half* res_row = residual_inout + row_off;

    uint32_t ep = 0u;
    const int32_t b_slot = 1 + r;
    if constexpr (INLINE_BARRIER) {
        if (world_size > 1) {
            __half* my_peer_row = load_peer_ptr_dev(host_ptrs, dev_ptrs, IS_HOST_PTRS, rank) + row_off;
            if (my_peer_row != partial_row) {
                for (int32_t d = tid; d < hidden_size; d += kArThreads) {
                    my_peer_row[d] = partial_row[d];
                }
            }
            __syncthreads();
            if (tid < 32) {
                uint32_t cur = 0u;
                if (tid == 0) {
                    cur = sm75_rt::direct_dcp::load_acquire_system(&barrier->epoch[b_slot][rank].val);
                }
                cur = __shfl_sync(0xffffffffu, cur, 0);
                ep = sm75_next_epoch_nonzero(cur);
                warp_group_barrier_phase(barrier, b_slot, 0, ep, world_size, rank, false);
            }
            __syncthreads();
        }
    }

    // Pass 1: Lossless balanced FP32 AllReduce + PostNorm variance.
    float sq_post = 0.0f;
    for (int32_t d = tid; d < hidden_size; d += kArThreads) {
        const float v = read_ar_elem_balanced(
            host_ptrs, dev_ptrs, IS_HOST_PTRS, partial_row, row_off, d, rank, world_size);
        if constexpr (USE_SMEM) {
            s_buf[d] = v;
        }
        sq_post = fmaf(v, v, sq_post);
    }
    const float total_sq_post = block_reduce_sum(sq_post, s_warps);
    if (tid == 0) {
        s_rrms = rsqrtf(total_sq_post / static_cast<float>(hidden_size) + post_eps);
    }
    __syncthreads();

    const float rrms_post = s_rrms;
    const float w_off = ADD_ONE ? 1.0f : 0.0f;
    const bool do_pre = (pre_w_fp32 != nullptr && pre_out != nullptr);

    // Pass 2: Gemma PostNorm + residual += normed (+ optional PreNorm variance).
    float sq_pre = 0.0f;
    for (int32_t d = tid; d < hidden_size; d += kArThreads) {
        const float ar_v = USE_SMEM
                               ? s_buf[d]
                               : read_ar_elem_balanced(
                                     host_ptrs, dev_ptrs, IS_HOST_PTRS, partial_row,
                                     row_off, d, rank, world_size);
        const float normed = ar_v * rrms_post * (w_off + __ldg(post_w_fp32 + d));
        const float res_f = __half2float(res_row[d]) + normed;
        const __half res_h = __float2half_rn(res_f);
        res_row[d] = res_h;
        if (do_pre) {
            const float r_q = __half2float(res_h);
            if constexpr (USE_SMEM) {
                s_buf[d] = r_q;
            }
            sq_pre = fmaf(r_q, r_q, sq_pre);
        }
    }

    if (do_pre) {
        const float total_sq_pre = block_reduce_sum(sq_pre, s_warps);
        if (tid == 0) {
            s_rrms = rsqrtf(total_sq_pre / static_cast<float>(hidden_size) + pre_eps);
        }
        __syncthreads();

        const float rrms_pre = s_rrms;
        __half* pre_row = pre_out + row_off;
        for (int32_t d = tid; d < hidden_size; d += kArThreads) {
            const float r_q = USE_SMEM ? s_buf[d] : __half2float(res_row[d]);
            pre_row[d] = __float2half_rn(r_q * rrms_pre * (w_off + __ldg(pre_w_fp32 + d)));
        }
    }

    // Exit barrier ensures no peer overwrites its staging buffer on next layer while we still read it.
    if constexpr (INLINE_BARRIER) {
        if (world_size > 1) {
            __syncthreads();
            if (tid < 32) {
                warp_group_barrier_phase(barrier, b_slot, 1, ep, world_size, rank, true);
            }
        }
    }
}

// =========================================================================
// Gate 3 Fast Path: uint4 Posted Push + Double-Buffered Single-Barrier
//                   + 100% Local GDDR6 uint4 Reads + Balanced FP32 Sum
//                   + Gemma PostNorm + ResAdd + Optional PreNorm
// Activated when add_one_offset bit 0x2 is set, world_size > 1, rows <= 16,
// hidden_size % 8 == 0, and all pointers are 16B aligned.
// Staging layout in each peer_ptrs[r] (>= 2 * world_size * 16 * hidden_size FP16):
//   slot(parity, src_rank, row) = ((parity * world_size + src_rank) * 16 + row) * row_vec8 uint4.
// Strictly 0 B LMEM + 0 B STACK, 100% CUDA Graph capture/replay safe.
// =========================================================================
__device__ __forceinline__ void read_local_ar_vec8_balanced(
    const uint4* __restrict__ partial_row_v,
    const uint4* __restrict__ local_base_v,
    int64_t rank_stride_v,
    int32_t i,
    int32_t rank,
    int32_t world_size,
    float& v0, float& v1, float& v2, float& v3,
    float& v4, float& v5, float& v6, float& v7) {
    const uint4 self_v = partial_row_v[i];
    if (world_size == 4) {
        const uint4 r0 = (rank == 0) ? self_v : __ldcg(local_base_v + 0 * rank_stride_v + i);
        const uint4 r1 = (rank == 1) ? self_v : __ldcg(local_base_v + 1 * rank_stride_v + i);
        const uint4 r2 = (rank == 2) ? self_v : __ldcg(local_base_v + 2 * rank_stride_v + i);
        const uint4 r3 = (rank == 3) ? self_v : __ldcg(local_base_v + 3 * rank_stride_v + i);
        {
            const float2 f0 = __half22float2(u32_to_half2(r0.x));
            const float2 f1 = __half22float2(u32_to_half2(r1.x));
            const float2 f2 = __half22float2(u32_to_half2(r2.x));
            const float2 f3 = __half22float2(u32_to_half2(r3.x));
            v0 = (f0.x + f1.x) + (f2.x + f3.x);
            v1 = (f0.y + f1.y) + (f2.y + f3.y);
        }
        {
            const float2 f0 = __half22float2(u32_to_half2(r0.y));
            const float2 f1 = __half22float2(u32_to_half2(r1.y));
            const float2 f2 = __half22float2(u32_to_half2(r2.y));
            const float2 f3 = __half22float2(u32_to_half2(r3.y));
            v2 = (f0.x + f1.x) + (f2.x + f3.x);
            v3 = (f0.y + f1.y) + (f2.y + f3.y);
        }
        {
            const float2 f0 = __half22float2(u32_to_half2(r0.z));
            const float2 f1 = __half22float2(u32_to_half2(r1.z));
            const float2 f2 = __half22float2(u32_to_half2(r2.z));
            const float2 f3 = __half22float2(u32_to_half2(r3.z));
            v4 = (f0.x + f1.x) + (f2.x + f3.x);
            v5 = (f0.y + f1.y) + (f2.y + f3.y);
        }
        {
            const float2 f0 = __half22float2(u32_to_half2(r0.w));
            const float2 f1 = __half22float2(u32_to_half2(r1.w));
            const float2 f2 = __half22float2(u32_to_half2(r2.w));
            const float2 f3 = __half22float2(u32_to_half2(r3.w));
            v6 = (f0.x + f1.x) + (f2.x + f3.x);
            v7 = (f0.y + f1.y) + (f2.y + f3.y);
        }
    } else if (world_size == 2) {
        const uint4 r0 = (rank == 0) ? self_v : __ldcg(local_base_v + 0 * rank_stride_v + i);
        const uint4 r1 = (rank == 1) ? self_v : __ldcg(local_base_v + 1 * rank_stride_v + i);
        {
            const float2 f0 = __half22float2(u32_to_half2(r0.x));
            const float2 f1 = __half22float2(u32_to_half2(r1.x));
            v0 = f0.x + f1.x;
            v1 = f0.y + f1.y;
        }
        {
            const float2 f0 = __half22float2(u32_to_half2(r0.y));
            const float2 f1 = __half22float2(u32_to_half2(r1.y));
            v2 = f0.x + f1.x;
            v3 = f0.y + f1.y;
        }
        {
            const float2 f0 = __half22float2(u32_to_half2(r0.z));
            const float2 f1 = __half22float2(u32_to_half2(r1.z));
            v4 = f0.x + f1.x;
            v5 = f0.y + f1.y;
        }
        {
            const float2 f0 = __half22float2(u32_to_half2(r0.w));
            const float2 f1 = __half22float2(u32_to_half2(r1.w));
            v6 = f0.x + f1.x;
            v7 = f0.y + f1.y;
        }
    } else {
        // world_size == 8: balanced ((f0+f1)+(f2+f3)) + ((f4+f5)+(f6+f7)) in two 4-way halves.
        float a0, a1, a2, a3, a4, a5, a6, a7;
        {
            const uint4 r0 = (rank == 0) ? self_v : __ldcg(local_base_v + 0 * rank_stride_v + i);
            const uint4 r1 = (rank == 1) ? self_v : __ldcg(local_base_v + 1 * rank_stride_v + i);
            const uint4 r2 = (rank == 2) ? self_v : __ldcg(local_base_v + 2 * rank_stride_v + i);
            const uint4 r3 = (rank == 3) ? self_v : __ldcg(local_base_v + 3 * rank_stride_v + i);
            {
                const float2 f0 = __half22float2(u32_to_half2(r0.x));
                const float2 f1 = __half22float2(u32_to_half2(r1.x));
                const float2 f2 = __half22float2(u32_to_half2(r2.x));
                const float2 f3 = __half22float2(u32_to_half2(r3.x));
                a0 = (f0.x + f1.x) + (f2.x + f3.x);
                a1 = (f0.y + f1.y) + (f2.y + f3.y);
            }
            {
                const float2 f0 = __half22float2(u32_to_half2(r0.y));
                const float2 f1 = __half22float2(u32_to_half2(r1.y));
                const float2 f2 = __half22float2(u32_to_half2(r2.y));
                const float2 f3 = __half22float2(u32_to_half2(r3.y));
                a2 = (f0.x + f1.x) + (f2.x + f3.x);
                a3 = (f0.y + f1.y) + (f2.y + f3.y);
            }
            {
                const float2 f0 = __half22float2(u32_to_half2(r0.z));
                const float2 f1 = __half22float2(u32_to_half2(r1.z));
                const float2 f2 = __half22float2(u32_to_half2(r2.z));
                const float2 f3 = __half22float2(u32_to_half2(r3.z));
                a4 = (f0.x + f1.x) + (f2.x + f3.x);
                a5 = (f0.y + f1.y) + (f2.y + f3.y);
            }
            {
                const float2 f0 = __half22float2(u32_to_half2(r0.w));
                const float2 f1 = __half22float2(u32_to_half2(r1.w));
                const float2 f2 = __half22float2(u32_to_half2(r2.w));
                const float2 f3 = __half22float2(u32_to_half2(r3.w));
                a6 = (f0.x + f1.x) + (f2.x + f3.x);
                a7 = (f0.y + f1.y) + (f2.y + f3.y);
            }
        }
        {
            const uint4 r4 = (rank == 4) ? self_v : __ldcg(local_base_v + 4 * rank_stride_v + i);
            const uint4 r5 = (rank == 5) ? self_v : __ldcg(local_base_v + 5 * rank_stride_v + i);
            const uint4 r6 = (rank == 6) ? self_v : __ldcg(local_base_v + 6 * rank_stride_v + i);
            const uint4 r7 = (rank == 7) ? self_v : __ldcg(local_base_v + 7 * rank_stride_v + i);
            {
                const float2 f4 = __half22float2(u32_to_half2(r4.x));
                const float2 f5 = __half22float2(u32_to_half2(r5.x));
                const float2 f6 = __half22float2(u32_to_half2(r6.x));
                const float2 f7 = __half22float2(u32_to_half2(r7.x));
                v0 = a0 + ((f4.x + f5.x) + (f6.x + f7.x));
                v1 = a1 + ((f4.y + f5.y) + (f6.y + f7.y));
            }
            {
                const float2 f4 = __half22float2(u32_to_half2(r4.y));
                const float2 f5 = __half22float2(u32_to_half2(r5.y));
                const float2 f6 = __half22float2(u32_to_half2(r6.y));
                const float2 f7 = __half22float2(u32_to_half2(r7.y));
                v2 = a2 + ((f4.x + f5.x) + (f6.x + f7.x));
                v3 = a3 + ((f4.y + f5.y) + (f6.y + f7.y));
            }
            {
                const float2 f4 = __half22float2(u32_to_half2(r4.z));
                const float2 f5 = __half22float2(u32_to_half2(r5.z));
                const float2 f6 = __half22float2(u32_to_half2(r6.z));
                const float2 f7 = __half22float2(u32_to_half2(r7.z));
                v4 = a4 + ((f4.x + f5.x) + (f6.x + f7.x));
                v5 = a5 + ((f4.y + f5.y) + (f6.y + f7.y));
            }
            {
                const float2 f4 = __half22float2(u32_to_half2(r4.w));
                const float2 f5 = __half22float2(u32_to_half2(r5.w));
                const float2 f6 = __half22float2(u32_to_half2(r6.w));
                const float2 f7 = __half22float2(u32_to_half2(r7.w));
                v6 = a6 + ((f4.x + f5.x) + (f6.x + f7.x));
                v7 = a7 + ((f4.y + f5.y) + (f6.y + f7.y));
            }
        }
    }
}

template <bool IS_HOST_PTRS, bool USE_SMEM, bool ADD_ONE>
__global__ __launch_bounds__(kArThreads, 2)
void v0210_p2p_muse_push_dbuf_ar_postnorm_res_prenorm_kernel(
    PeerPtrs8 host_ptrs,
    void* const* dev_ptrs,
    GroupBarrierMem* barrier,
    const uint4* __restrict__ partial_in_v,
    uint4* __restrict__ residual_inout_v,
    const float4* __restrict__ post_w_f4,
    const float4* __restrict__ pre_w_f4,
    uint4* __restrict__ pre_out_v,
    int32_t rank,
    int32_t world_size,
    int32_t rows,
    int32_t hidden_size,
    float post_eps,
    float pre_eps) {
    extern __shared__ float s_buf[];
    __shared__ float s_warps[kArWarps];
    __shared__ float s_rrms;
    __shared__ uint32_t s_ep;

    const int32_t r = static_cast<int32_t>(blockIdx.x);
    if (r >= rows) {
        return;
    }

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t row_vec8 = hidden_size >> 3;
    const int64_t row_off_v = static_cast<int64_t>(r) * row_vec8;
    const int64_t rank_stride_v = static_cast<int64_t>(kMaxInlineRows) * row_vec8;
    const uint4* partial_row_v = partial_in_v + row_off_v;
    uint4* res_row_v = residual_inout_v + row_off_v;
    const int32_t b_slot = 1 + r;

    if (tid == 0) {
        const uint32_t cur =
            sm75_rt::direct_dcp::load_acquire_system(&barrier->epoch[b_slot][rank].val);
        s_ep = sm75_next_epoch_nonzero(cur);
    }
    __syncthreads();

    const uint32_t ep = s_ep;
    const int64_t parity = static_cast<int64_t>(ep & 1u);

    // Stage 1: 16B uint4 posted push writes to remote peers in XOR order (skip self-copy!).
    const int64_t dst_slot_off_v = (parity * world_size + rank) * rank_stride_v + row_off_v;
    for (int32_t step = 1; step < world_size; ++step) {
        const int32_t dst_rank = rank ^ step;
        uint4* dst_row =
            reinterpret_cast<uint4*>(load_peer_ptr_dev(host_ptrs, dev_ptrs, IS_HOST_PTRS, dst_rank)) +
            dst_slot_off_v;
        for (int32_t i = tid; i < row_vec8; i += kArThreads) {
            dst_row[i] = partial_row_v[i];
        }
    }

    // Stage 2: SINGLE system-scope barrier + advance epoch (double-buffered -> ZERO exit barrier!).
    __syncthreads();
    if (tid < 32) {
        warp_group_barrier_phase(barrier, b_slot, 0, ep, world_size, rank, true);
    }
    __syncthreads();

    // Stage 3: 100% LOCAL GDDR6 uint4 reads + balanced FP32 sum + PostNorm + ResAdd + PreNorm.
    const uint4* local_base_v =
        reinterpret_cast<const uint4*>(load_peer_ptr_dev(host_ptrs, dev_ptrs, IS_HOST_PTRS, rank)) +
        (parity * world_size) * rank_stride_v +
        row_off_v;
    // Planar float4 SMEM layout ([0..row_vec8) lo4, [row_vec8..2*row_vec8) hi4) = 0 bank conflicts!
    float4* s_buf_f4 = reinterpret_cast<float4*>(s_buf);

    // Pass 1: Local balanced FP32 reduction + PostNorm variance.
    float sq_post = 0.0f;
    for (int32_t i = tid; i < row_vec8; i += kArThreads) {
        float v0, v1, v2, v3, v4, v5, v6, v7;
        read_local_ar_vec8_balanced(
            partial_row_v, local_base_v, rank_stride_v, i, rank, world_size,
            v0, v1, v2, v3, v4, v5, v6, v7);
        if constexpr (USE_SMEM) {
            s_buf_f4[i] = make_float4(v0, v1, v2, v3);
            s_buf_f4[row_vec8 + i] = make_float4(v4, v5, v6, v7);
        }
        sq_post = fmaf(v0, v0, sq_post);
        sq_post = fmaf(v1, v1, sq_post);
        sq_post = fmaf(v2, v2, sq_post);
        sq_post = fmaf(v3, v3, sq_post);
        sq_post = fmaf(v4, v4, sq_post);
        sq_post = fmaf(v5, v5, sq_post);
        sq_post = fmaf(v6, v6, sq_post);
        sq_post = fmaf(v7, v7, sq_post);
    }

    const float total_sq_post = block_reduce_sum(sq_post, s_warps);
    if (tid == 0) {
        s_rrms = rsqrtf(total_sq_post / static_cast<float>(hidden_size) + post_eps);
    }
    __syncthreads();

    const float rrms_post = s_rrms;
    const float w_off = ADD_ONE ? 1.0f : 0.0f;
    const bool do_pre = (pre_w_f4 != nullptr && pre_out_v != nullptr);

    // Pass 2: Vectorized Gemma PostNorm + residual += normed (+ optional PreNorm variance).
    float sq_pre = 0.0f;
    for (int32_t i = tid; i < row_vec8; i += kArThreads) {
        float v0, v1, v2, v3, v4, v5, v6, v7;
        if constexpr (USE_SMEM) {
            const float4 lo = s_buf_f4[i];
            const float4 hi = s_buf_f4[row_vec8 + i];
            v0 = lo.x; v1 = lo.y; v2 = lo.z; v3 = lo.w;
            v4 = hi.x; v5 = hi.y; v6 = hi.z; v7 = hi.w;
        } else {
            read_local_ar_vec8_balanced(
                partial_row_v, local_base_v, rank_stride_v, i, rank, world_size,
                v0, v1, v2, v3, v4, v5, v6, v7);
        }

        const float4 pw0 = __ldg(post_w_f4 + (i * 2 + 0));
        const float4 pw1 = __ldg(post_w_f4 + (i * 2 + 1));
        const uint4 res_raw = res_row_v[i];
        const float2 r0 = __half22float2(u32_to_half2(res_raw.x));
        const float2 r1 = __half22float2(u32_to_half2(res_raw.y));
        const float2 r2 = __half22float2(u32_to_half2(res_raw.z));
        const float2 r3 = __half22float2(u32_to_half2(res_raw.w));

        const __half2 rh0 = __floats2half2_rn(
            r0.x + v0 * rrms_post * (w_off + pw0.x),
            r0.y + v1 * rrms_post * (w_off + pw0.y));
        const __half2 rh1 = __floats2half2_rn(
            r1.x + v2 * rrms_post * (w_off + pw0.z),
            r1.y + v3 * rrms_post * (w_off + pw0.w));
        const __half2 rh2 = __floats2half2_rn(
            r2.x + v4 * rrms_post * (w_off + pw1.x),
            r2.y + v5 * rrms_post * (w_off + pw1.y));
        const __half2 rh3 = __floats2half2_rn(
            r3.x + v6 * rrms_post * (w_off + pw1.z),
            r3.y + v7 * rrms_post * (w_off + pw1.w));

        uint4 res_new;
        res_new.x = half2_to_u32(rh0);
        res_new.y = half2_to_u32(rh1);
        res_new.z = half2_to_u32(rh2);
        res_new.w = half2_to_u32(rh3);
        res_row_v[i] = res_new;

        if (do_pre) {
            const float2 q0 = __half22float2(rh0);
            const float2 q1 = __half22float2(rh1);
            const float2 q2 = __half22float2(rh2);
            const float2 q3 = __half22float2(rh3);
            if constexpr (USE_SMEM) {
                s_buf_f4[i] = make_float4(q0.x, q0.y, q1.x, q1.y);
                s_buf_f4[row_vec8 + i] = make_float4(q2.x, q2.y, q3.x, q3.y);
            }
            sq_pre = fmaf(q0.x, q0.x, sq_pre);
            sq_pre = fmaf(q0.y, q0.y, sq_pre);
            sq_pre = fmaf(q1.x, q1.x, sq_pre);
            sq_pre = fmaf(q1.y, q1.y, sq_pre);
            sq_pre = fmaf(q2.x, q2.x, sq_pre);
            sq_pre = fmaf(q2.y, q2.y, sq_pre);
            sq_pre = fmaf(q3.x, q3.x, sq_pre);
            sq_pre = fmaf(q3.y, q3.y, sq_pre);
        }
    }

    if (!do_pre) {
        return;
    }

    const float total_sq_pre = block_reduce_sum(sq_pre, s_warps);
    if (tid == 0) {
        s_rrms = rsqrtf(total_sq_pre / static_cast<float>(hidden_size) + pre_eps);
    }
    __syncthreads();

    // Pass 3: Vectorized next-block Gemma PreNorm -> 16B uint4 store.
    const float rrms_pre = s_rrms;
    uint4* pre_row_v = pre_out_v + row_off_v;
    for (int32_t i = tid; i < row_vec8; i += kArThreads) {
        float q0, q1, q2, q3, q4, q5, q6, q7;
        if constexpr (USE_SMEM) {
            const float4 lo = s_buf_f4[i];
            const float4 hi = s_buf_f4[row_vec8 + i];
            q0 = lo.x; q1 = lo.y; q2 = lo.z; q3 = lo.w;
            q4 = hi.x; q5 = hi.y; q6 = hi.z; q7 = hi.w;
        } else {
            const uint4 rr = res_row_v[i];
            const float2 f0 = __half22float2(u32_to_half2(rr.x));
            const float2 f1 = __half22float2(u32_to_half2(rr.y));
            const float2 f2 = __half22float2(u32_to_half2(rr.z));
            const float2 f3 = __half22float2(u32_to_half2(rr.w));
            q0 = f0.x; q1 = f0.y; q2 = f1.x; q3 = f1.y;
            q4 = f2.x; q5 = f2.y; q6 = f3.x; q7 = f3.y;
        }

        const float4 qw0 = __ldg(pre_w_f4 + (i * 2 + 0));
        const float4 qw1 = __ldg(pre_w_f4 + (i * 2 + 1));
        uint4 out_v;
        out_v.x = half2_to_u32(__floats2half2_rn(
            q0 * rrms_pre * (w_off + qw0.x), q1 * rrms_pre * (w_off + qw0.y)));
        out_v.y = half2_to_u32(__floats2half2_rn(
            q2 * rrms_pre * (w_off + qw0.z), q3 * rrms_pre * (w_off + qw0.w)));
        out_v.z = half2_to_u32(__floats2half2_rn(
            q4 * rrms_pre * (w_off + qw1.x), q5 * rrms_pre * (w_off + qw1.y)));
        out_v.w = half2_to_u32(__floats2half2_rn(
            q6 * rrms_pre * (w_off + qw1.z), q7 * rrms_pre * (w_off + qw1.w)));
        pre_row_v[i] = out_v;
    }
}

}  // namespace v0210_p2p_muse

extern "C" Sm75Status sm75_p2p_ar_postnorm_res_prenorm_fp16(
    void* const* peer_ptrs,
    const void* partial_in,
    void* residual_inout,
    const void* post_w_fp32,
    const void* pre_w_fp32_or_null,
    void* pre_out_or_null,
    int32_t rank,
    int32_t world_size,
    int32_t rows,
    int32_t hidden_size,
    float post_eps,
    float pre_eps,
    int32_t add_one_offset,
    Sm75Stream stream) {
    if (rows < 0 || hidden_size <= 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (world_size != 1 && world_size != 2 && world_size != 4 && world_size != 8) {
        return SM75_ERR_INVALID_ARG;
    }
    if (rank < 0 || rank >= world_size) {
        return SM75_ERR_INVALID_ARG;
    }
    if (rows == 0) {
        return SM75_OK;
    }
    if (partial_in == nullptr || residual_inout == nullptr || post_w_fp32 == nullptr) {
        return SM75_ERR_INVALID_ARG;
    }
    if ((pre_w_fp32_or_null != nullptr) != (pre_out_or_null != nullptr)) {
        return SM75_ERR_INVALID_ARG;
    }
    if (world_size > 1 && peer_ptrs == nullptr) {
        return SM75_ERR_INVALID_ARG;
    }

    v0210_p2p_muse::PeerPtrs8 host_ptrs{};
    bool is_host_ptrs = true;
    v0210_p2p_muse::GroupBarrierMem* barrier = nullptr;
    if (world_size > 1) {
        const Sm75Status st = v0210_p2p_muse::resolve_peers_and_barrier(
            peer_ptrs, rank, world_size, &host_ptrs, &is_host_ptrs, &barrier);
        if (st != SM75_OK) {
            return st;
        }
    }

    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    const bool use_smem = (hidden_size <= v0210_p2p_muse::kMaxSmemF32Hidden);
    const size_t smem_bytes = use_smem ? (static_cast<size_t>(hidden_size) * sizeof(float)) : 0u;
    const bool inline_barrier = (world_size > 1 && rows <= v0210_p2p_muse::kMaxInlineRows);
    const bool add_one = (add_one_offset & 1) != 0;
    const bool push_double_buf = (add_one_offset & 2) != 0;

    // Gate 3 Fast Path: uint4 posted push writes + double-buffered single barrier + 100% local GDDR6 reads.
    bool peer_ptrs_aligned16 = true;
    if (inline_barrier && push_double_buf && is_host_ptrs) {
        for (int32_t p = 0; p < world_size; ++p) {
            if (!is_aligned_16_host(host_ptrs.p[p])) {
                peer_ptrs_aligned16 = false;
                break;
            }
        }
    }
    const bool use_push_dbuf =
        inline_barrier &&
        push_double_buf &&
        ((hidden_size & 7) == 0) &&
        peer_ptrs_aligned16 &&
        is_aligned_16_host(partial_in) &&
        is_aligned_16_host(residual_inout) &&
        is_aligned_16_host(post_w_fp32) &&
        (pre_w_fp32_or_null == nullptr || is_aligned_16_host(pre_w_fp32_or_null)) &&
        (pre_out_or_null == nullptr || is_aligned_16_host(pre_out_or_null));

    const unsigned int grid_rows = static_cast<unsigned int>(rows);

    if (use_push_dbuf) {
#define LAUNCH_MUSE_PUSH_DBUF(HOST_P, SMEM_B, ADD1)                                            \
    v0210_p2p_muse::v0210_p2p_muse_push_dbuf_ar_postnorm_res_prenorm_kernel<HOST_P, SMEM_B, ADD1> \
        <<<grid_rows, kArThreads, smem_bytes, cu_stream>>>(                                    \
            host_ptrs,                                                                         \
            HOST_P ? nullptr : peer_ptrs,                                                      \
            barrier,                                                                           \
            static_cast<const uint4*>(partial_in),                                             \
            static_cast<uint4*>(residual_inout),                                               \
            static_cast<const float4*>(post_w_fp32),                                           \
            static_cast<const float4*>(pre_w_fp32_or_null),                                    \
            static_cast<uint4*>(pre_out_or_null),                                              \
            rank,                                                                              \
            world_size,                                                                        \
            rows,                                                                              \
            hidden_size,                                                                       \
            post_eps,                                                                          \
            pre_eps)

#define DISPATCH_MUSE_PUSH_ADD1(HOST_P, SMEM_B) \
    if (add_one) { LAUNCH_MUSE_PUSH_DBUF(HOST_P, SMEM_B, true); } \
    else { LAUNCH_MUSE_PUSH_DBUF(HOST_P, SMEM_B, false); }

#define DISPATCH_MUSE_PUSH_SMEM(HOST_P) \
    if (use_smem) { DISPATCH_MUSE_PUSH_ADD1(HOST_P, true); } \
    else { DISPATCH_MUSE_PUSH_ADD1(HOST_P, false); }

        if (is_host_ptrs) {
            DISPATCH_MUSE_PUSH_SMEM(true);
        } else {
            DISPATCH_MUSE_PUSH_SMEM(false);
        }

#undef DISPATCH_MUSE_PUSH_SMEM
#undef DISPATCH_MUSE_PUSH_ADD1
#undef LAUNCH_MUSE_PUSH_DBUF

        return (cudaGetLastError() == cudaSuccess) ? SM75_OK : SM75_ERR_CUDA;
    }

    // Multi-CTA path for world_size > 1 and rows > 16: publish + barrier -> fused kernel -> exit barrier.
    if (world_size > 1 && !inline_barrier) {
        const int64_t total_elems = static_cast<int64_t>(rows) * hidden_size;
        const unsigned int copy_blocks = hier_grid_blocks_x((total_elems + 7LL) >> 3);
        if (is_host_ptrs) {
            if (host_ptrs.p[rank] != partial_in) {
                v0210_p2p_muse::v0210_publish_local_to_peer_fp16_kernel<true>
                    <<<copy_blocks, kArThreads, 0, cu_stream>>>(
                        host_ptrs, nullptr, static_cast<const __half*>(partial_in), rank, total_elems);
                if (cudaGetLastError() != cudaSuccess) {
                    return SM75_ERR_CUDA;
                }
            }
        } else {
            v0210_p2p_muse::v0210_publish_local_to_peer_fp16_kernel<false>
                <<<copy_blocks, kArThreads, 0, cu_stream>>>(
                    host_ptrs, peer_ptrs, static_cast<const __half*>(partial_in), rank, total_elems);
            if (cudaGetLastError() != cudaSuccess) {
                return SM75_ERR_CUDA;
            }
        }
        v0210_p2p_muse::v0210_barrier_kernel<<<1, 32, 0, cu_stream>>>(
            barrier, 0, 0, 0, world_size, rank);
        if (cudaGetLastError() != cudaSuccess) {
            return SM75_ERR_CUDA;
        }
    }

#define LAUNCH_MUSE_P2P_FUSED(HOST_P, INL_B, SMEM_B, ADD1)                                    \
    v0210_p2p_muse::v0210_p2p_muse_ar_postnorm_res_prenorm_kernel<HOST_P, INL_B, SMEM_B, ADD1>          \
        <<<grid_rows, kArThreads, smem_bytes, cu_stream>>>(                                   \
            host_ptrs,                                                                        \
            HOST_P ? nullptr : peer_ptrs,                                                     \
            barrier,                                                                          \
            static_cast<const __half*>(partial_in),                                           \
            static_cast<__half*>(residual_inout),                                             \
            static_cast<const float*>(post_w_fp32),                                           \
            static_cast<const float*>(pre_w_fp32_or_null),                                    \
            static_cast<__half*>(pre_out_or_null),                                            \
            rank,                                                                             \
            world_size,                                                                       \
            rows,                                                                             \
            hidden_size,                                                                      \
            post_eps,                                                                         \
            pre_eps)

#define DISPATCH_MUSE_P2P_ADD1(HOST_P, INL_B, SMEM_B) \
    if (add_one) { LAUNCH_MUSE_P2P_FUSED(HOST_P, INL_B, SMEM_B, true); } \
    else { LAUNCH_MUSE_P2P_FUSED(HOST_P, INL_B, SMEM_B, false); }

#define DISPATCH_MUSE_P2P_SMEM(HOST_P, INL_B) \
    if (use_smem) { DISPATCH_MUSE_P2P_ADD1(HOST_P, INL_B, true); } \
    else { DISPATCH_MUSE_P2P_ADD1(HOST_P, INL_B, false); }

    if (is_host_ptrs) {
        if (inline_barrier) {
            DISPATCH_MUSE_P2P_SMEM(true, true);
        } else {
            DISPATCH_MUSE_P2P_SMEM(true, false);
        }
    } else {
        if (inline_barrier) {
            DISPATCH_MUSE_P2P_SMEM(false, true);
        } else {
            DISPATCH_MUSE_P2P_SMEM(false, false);
        }
    }

#undef DISPATCH_MUSE_P2P_SMEM
#undef DISPATCH_MUSE_P2P_ADD1
#undef LAUNCH_MUSE_P2P_FUSED

    if (cudaGetLastError() != cudaSuccess) {
        return SM75_ERR_CUDA;
    }

    if (world_size > 1 && !inline_barrier) {
        v0210_p2p_muse::v0210_barrier_kernel<<<1, 32, 0, cu_stream>>>(
            barrier, 0, 1, 1 /* advance_epoch */, world_size, rank);
        if (cudaGetLastError() != cudaSuccess) {
            return SM75_ERR_CUDA;
        }
    }
    return SM75_OK;
}
