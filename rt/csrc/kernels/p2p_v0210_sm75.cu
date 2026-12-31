// SPDX-License-Identifier: Apache-2.0
// Pure C-ABI SM75 v0.2.1.0 Lossless FP16 Cross-GPU Collectives (Contract C-001):
//   1. sm75_p2p_tp4_direct_rs_push4_fp16 : Balanced FP32 RS + uint4 Push4 AG
//   2. sm75_p2p_hier_pix_node_ar_fp16    : 2-Level PIX + Single-Hop NODE CE-DMA/SM AR
// ZERO FP8/INT8 compression, strictly 0 B LMEM + 0 B STACK, DP2xTP2 island-safe,
// 100% CUDA Graph capture/replay safe, zero PyTorch / Python headers.

#include "sm75_aot.h"
#include "dcp_direct_common.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mutex>
#include <stdint.h>
#include <string.h>

namespace {

using sm75_rt::direct_dcp::sm75_next_epoch_nonzero;
using sm75_rt::direct_dcp::store_release_system;
using sm75_rt::direct_dcp::wait_for_epoch;

constexpr int kArThreads = 256;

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

namespace v0210_p2p {

constexpr int kMaxPeers = 8;
constexpr int kBarrierSlots = 1;            // slot 0 = multi-CTA collective barrier
constexpr int kBarrierPhases = 6;
constexpr int kMaxGroups = 32;
constexpr int kMaxDevices = 32;
constexpr int kDevPeerCacheCap = 64;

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
    GroupBarrierMem* dev_mem[kMaxDevices];
};

struct DevPeerKeyCacheEntry {
    const void* peer_ptrs_dev;
    int32_t my_dev;
    int32_t rank;
    int32_t world_size;
    uint64_t key;
};

std::mutex g_group_barrier_mu;
GroupBarrierEntry g_group_barriers[kMaxGroups] = {};
int g_num_group_barriers = 0;
DevPeerKeyCacheEntry g_dev_peer_key_cache[kDevPeerCacheCap] = {};
int g_num_dev_peer_key_cache = 0;
cudaStream_t g_dev_peer_copy_streams[kMaxDevices] = {};

__host__ inline bool detect_peer_ptrs_is_host(void* const* peer_ptrs) {
    cudaPointerAttributes attr{};
    const cudaError_t err = cudaPointerGetAttributes(&attr, peer_ptrs);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        return true;
    }
    return (attr.type == cudaMemoryTypeUnregistered || attr.type == cudaMemoryTypeHost);
}

// Canonical order-independent group key from sorted physical device IDs so every rank
// in an unaligned or non-contiguous subset (e.g. [1,2], [2,3,4,5], [0,2,4,6]) maps to
// the exact same barrier entry without changing SM75_AOT_ABI_VERSION.
__host__ inline uint64_t pack_group_key(int32_t world_size, const int32_t* dev_ids) {
    int32_t sorted[kMaxPeers];
    for (int32_t i = 0; i < world_size; ++i) {
        sorted[i] = dev_ids[i];
    }
    for (int32_t i = 1; i < world_size; ++i) {
        const int32_t v = sorted[i];
        int32_t j = i - 1;
        while (j >= 0 && sorted[j] > v) {
            sorted[j + 1] = sorted[j];
            --j;
        }
        sorted[j + 1] = v;
    }
    uint64_t key = static_cast<uint64_t>(world_size) << 56;
    for (int32_t i = 0; i < world_size; ++i) {
        key |= (static_cast<uint64_t>(sorted[i] & 0x7f) << (i * 7));
    }
    return key;
}

__host__ inline bool resolve_dev_peer_table_ids(
    void* const* peer_ptrs_dev,
    int32_t my_dev,
    int32_t world_size,
    int32_t* out_dev_ids) {
    if (my_dev < 0 || my_dev >= kMaxDevices || world_size <= 0 || world_size > kMaxPeers) {
        return false;
    }
    cudaStreamCaptureMode saved_mode = cudaStreamCaptureModeRelaxed;
    const bool exchanged = (cudaThreadExchangeStreamCaptureMode(&saved_mode) == cudaSuccess);
    if (!exchanged) {
        (void)cudaGetLastError();
    }

    bool ok = false;
    void* tmp_ptrs[kMaxPeers] = {};
    cudaStream_t helper_stream = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_group_barrier_mu);
        if (g_dev_peer_copy_streams[my_dev] == nullptr) {
            cudaStream_t created = nullptr;
            if (cudaStreamCreateWithFlags(&created, cudaStreamNonBlocking) == cudaSuccess) {
                g_dev_peer_copy_streams[my_dev] = created;
            } else {
                (void)cudaGetLastError();
            }
        }
        helper_stream = g_dev_peer_copy_streams[my_dev];
    }

    if (helper_stream != nullptr &&
        cudaMemcpyAsync(
            tmp_ptrs,
            peer_ptrs_dev,
            static_cast<size_t>(world_size) * sizeof(void*),
            cudaMemcpyDeviceToHost,
            helper_stream) == cudaSuccess &&
        cudaStreamSynchronize(helper_stream) == cudaSuccess) {
        int32_t parsed[kMaxPeers] = {};
        ok = true;
        for (int32_t i = 0; i < world_size; ++i) {
            if (tmp_ptrs[i] == nullptr) {
                ok = false;
                break;
            }
            cudaPointerAttributes pa{};
            if (cudaPointerGetAttributes(&pa, tmp_ptrs[i]) != cudaSuccess || pa.device < 0) {
                (void)cudaGetLastError();
                ok = false;
                break;
            }
            parsed[i] = pa.device;
        }
        if (ok) {
            for (int32_t i = 0; i < world_size; ++i) {
                out_dev_ids[i] = parsed[i];
            }
        }
    } else {
        (void)cudaGetLastError();
    }

    if (exchanged) {
        (void)cudaThreadExchangeStreamCaptureMode(&saved_mode);
    }
    return ok;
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
    // Contiguous-subset-safe fallback base (`my_dev - rank`, never `(my_dev / W) * W` which
    // split unaligned masks like [1,2] or [2,3,4,5] across two barriers and triggered `trap;`).
    const int32_t fallback_base = (my_dev >= rank) ? (my_dev - rank) : 0;
    for (int32_t i = 0; i < kMaxPeers; ++i) {
        out_host_ptrs->p[i] = nullptr;
        dev_ids[i] = fallback_base + i;
    }

    uint64_t key = 0;
    bool has_cached_key = false;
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
        key = pack_group_key(world_size, dev_ids);
    } else {
        {
            std::lock_guard<std::mutex> lock(g_group_barrier_mu);
            for (int i = 0; i < g_num_dev_peer_key_cache; ++i) {
                const DevPeerKeyCacheEntry& c = g_dev_peer_key_cache[i];
                if (c.peer_ptrs_dev == static_cast<const void*>(peer_ptrs) &&
                    c.my_dev == my_dev &&
                    c.rank == rank &&
                    c.world_size == world_size) {
                    key = c.key;
                    has_cached_key = true;
                    break;
                }
            }
        }
        if (!has_cached_key) {
            const bool resolved =
                resolve_dev_peer_table_ids(peer_ptrs, my_dev, world_size, dev_ids);
            key = pack_group_key(world_size, dev_ids);
            if (resolved) {
                std::lock_guard<std::mutex> lock(g_group_barrier_mu);
                bool already = false;
                for (int i = 0; i < g_num_dev_peer_key_cache; ++i) {
                    const DevPeerKeyCacheEntry& c = g_dev_peer_key_cache[i];
                    if (c.peer_ptrs_dev == static_cast<const void*>(peer_ptrs) &&
                        c.my_dev == my_dev &&
                        c.rank == rank &&
                        c.world_size == world_size) {
                        already = true;
                        break;
                    }
                }
                if (!already && g_num_dev_peer_key_cache < kDevPeerCacheCap) {
                    g_dev_peer_key_cache[g_num_dev_peer_key_cache++] = DevPeerKeyCacheEntry{
                        static_cast<const void*>(peer_ptrs), my_dev, rank, world_size, key};
                }
            }
        }
    }

    const int dev_slot = (my_dev >= 0 && my_dev < kMaxDevices) ? my_dev : 0;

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
                for (int d = 0; d < kMaxDevices; ++d) {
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

__host__ __device__ __forceinline__ int64_t shard_stride_aligned8(int64_t num_elems, int32_t n) {
    const int64_t base = (num_elems + n - 1) / n;
    return (base + 7LL) & ~7LL;
}

__host__ __device__ __forceinline__ void shard_bounds(
    int64_t num_elems, int64_t stride, int32_t idx, int64_t& start, int64_t& len) {
    const int64_t s = static_cast<int64_t>(idx) * stride;
    start = (s < num_elems) ? s : num_elems;
    const int64_t e = start + stride;
    const int64_t end = (e < num_elems) ? e : num_elems;
    len = end - start;
}

// Balanced FP32 sum of 4 uint4 (8 FP16s each): (v0 + v1) + (v2 + v3) -> uint4 FP16.
__device__ __forceinline__ uint4 balanced_sum4_u4(uint4 r0, uint4 r1, uint4 r2, uint4 r3) {
    uint4 out;
    {
        const float2 a = __half22float2(u32_to_half2(r0.x));
        const float2 b = __half22float2(u32_to_half2(r1.x));
        const float2 c = __half22float2(u32_to_half2(r2.x));
        const float2 d = __half22float2(u32_to_half2(r3.x));
        out.x = half2_to_u32(__floats2half2_rn((a.x + b.x) + (c.x + d.x), (a.y + b.y) + (c.y + d.y)));
    }
    {
        const float2 a = __half22float2(u32_to_half2(r0.y));
        const float2 b = __half22float2(u32_to_half2(r1.y));
        const float2 c = __half22float2(u32_to_half2(r2.y));
        const float2 d = __half22float2(u32_to_half2(r3.y));
        out.y = half2_to_u32(__floats2half2_rn((a.x + b.x) + (c.x + d.x), (a.y + b.y) + (c.y + d.y)));
    }
    {
        const float2 a = __half22float2(u32_to_half2(r0.z));
        const float2 b = __half22float2(u32_to_half2(r1.z));
        const float2 c = __half22float2(u32_to_half2(r2.z));
        const float2 d = __half22float2(u32_to_half2(r3.z));
        out.z = half2_to_u32(__floats2half2_rn((a.x + b.x) + (c.x + d.x), (a.y + b.y) + (c.y + d.y)));
    }
    {
        const float2 a = __half22float2(u32_to_half2(r0.w));
        const float2 b = __half22float2(u32_to_half2(r1.w));
        const float2 c = __half22float2(u32_to_half2(r2.w));
        const float2 d = __half22float2(u32_to_half2(r3.w));
        out.w = half2_to_u32(__floats2half2_rn((a.x + b.x) + (c.x + d.x), (a.y + b.y) + (c.y + d.y)));
    }
    return out;
}

__device__ __forceinline__ uint4 sum2_u4(uint4 r0, uint4 r1) {
    uint4 out;
    {
        const float2 a = __half22float2(u32_to_half2(r0.x));
        const float2 b = __half22float2(u32_to_half2(r1.x));
        out.x = half2_to_u32(__floats2half2_rn(a.x + b.x, a.y + b.y));
    }
    {
        const float2 a = __half22float2(u32_to_half2(r0.y));
        const float2 b = __half22float2(u32_to_half2(r1.y));
        out.y = half2_to_u32(__floats2half2_rn(a.x + b.x, a.y + b.y));
    }
    {
        const float2 a = __half22float2(u32_to_half2(r0.z));
        const float2 b = __half22float2(u32_to_half2(r1.z));
        out.z = half2_to_u32(__floats2half2_rn(a.x + b.x, a.y + b.y));
    }
    {
        const float2 a = __half22float2(u32_to_half2(r0.w));
        const float2 b = __half22float2(u32_to_half2(r1.w));
        out.w = half2_to_u32(__floats2half2_rn(a.x + b.x, a.y + b.y));
    }
    return out;
}

__device__ __forceinline__ uint4 balanced_sum8_u4(
    uint4 r0, uint4 r1, uint4 r2, uint4 r3,
    uint4 r4, uint4 r5, uint4 r6, uint4 r7) {
    uint4 out;
    {
        const float2 f0 = __half22float2(u32_to_half2(r0.x));
        const float2 f1 = __half22float2(u32_to_half2(r1.x));
        const float2 f2 = __half22float2(u32_to_half2(r2.x));
        const float2 f3 = __half22float2(u32_to_half2(r3.x));
        const float2 f4 = __half22float2(u32_to_half2(r4.x));
        const float2 f5 = __half22float2(u32_to_half2(r5.x));
        const float2 f6 = __half22float2(u32_to_half2(r6.x));
        const float2 f7 = __half22float2(u32_to_half2(r7.x));
        const float sx = ((f0.x + f1.x) + (f2.x + f3.x)) + ((f4.x + f5.x) + (f6.x + f7.x));
        const float sy = ((f0.y + f1.y) + (f2.y + f3.y)) + ((f4.y + f5.y) + (f6.y + f7.y));
        out.x = half2_to_u32(__floats2half2_rn(sx, sy));
    }
    {
        const float2 f0 = __half22float2(u32_to_half2(r0.y));
        const float2 f1 = __half22float2(u32_to_half2(r1.y));
        const float2 f2 = __half22float2(u32_to_half2(r2.y));
        const float2 f3 = __half22float2(u32_to_half2(r3.y));
        const float2 f4 = __half22float2(u32_to_half2(r4.y));
        const float2 f5 = __half22float2(u32_to_half2(r5.y));
        const float2 f6 = __half22float2(u32_to_half2(r6.y));
        const float2 f7 = __half22float2(u32_to_half2(r7.y));
        const float sx = ((f0.x + f1.x) + (f2.x + f3.x)) + ((f4.x + f5.x) + (f6.x + f7.x));
        const float sy = ((f0.y + f1.y) + (f2.y + f3.y)) + ((f4.y + f5.y) + (f6.y + f7.y));
        out.y = half2_to_u32(__floats2half2_rn(sx, sy));
    }
    {
        const float2 f0 = __half22float2(u32_to_half2(r0.z));
        const float2 f1 = __half22float2(u32_to_half2(r1.z));
        const float2 f2 = __half22float2(u32_to_half2(r2.z));
        const float2 f3 = __half22float2(u32_to_half2(r3.z));
        const float2 f4 = __half22float2(u32_to_half2(r4.z));
        const float2 f5 = __half22float2(u32_to_half2(r5.z));
        const float2 f6 = __half22float2(u32_to_half2(r6.z));
        const float2 f7 = __half22float2(u32_to_half2(r7.z));
        const float sx = ((f0.x + f1.x) + (f2.x + f3.x)) + ((f4.x + f5.x) + (f6.x + f7.x));
        const float sy = ((f0.y + f1.y) + (f2.y + f3.y)) + ((f4.y + f5.y) + (f6.y + f7.y));
        out.z = half2_to_u32(__floats2half2_rn(sx, sy));
    }
    {
        const float2 f0 = __half22float2(u32_to_half2(r0.w));
        const float2 f1 = __half22float2(u32_to_half2(r1.w));
        const float2 f2 = __half22float2(u32_to_half2(r2.w));
        const float2 f3 = __half22float2(u32_to_half2(r3.w));
        const float2 f4 = __half22float2(u32_to_half2(r4.w));
        const float2 f5 = __half22float2(u32_to_half2(r5.w));
        const float2 f6 = __half22float2(u32_to_half2(r6.w));
        const float2 f7 = __half22float2(u32_to_half2(r7.w));
        const float sx = ((f0.x + f1.x) + (f2.x + f3.x)) + ((f4.x + f5.x) + (f6.x + f7.x));
        const float sy = ((f0.y + f1.y) + (f2.y + f3.y)) + ((f4.y + f5.y) + (f6.y + f7.y));
        out.w = half2_to_u32(__floats2half2_rn(sx, sy));
    }
    return out;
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

// Stage 1 (Direct RS): Rank r reads shard r across all peers via UVA __ldcg and reduces
// with balanced FP32 tree ((a+b)+(c+d) for TP4), storing into scratch_fp16 (+ local_buf if disjoint).
template <bool IS_HOST_PTRS>
__global__ __launch_bounds__(kArThreads)
void v0210_direct_rs_balanced_fp16_kernel(
    PeerPtrs8 host_ptrs,
    void* const* dev_ptrs,
    __half* local_buf,
    __half* __restrict__ scratch_fp16,
    int32_t rank,
    int32_t world_size,
    int64_t num_elems,
    int64_t shard_stride) {
    int64_t my_start = 0, my_len = 0;
    shard_bounds(num_elems, shard_stride, rank, my_start, my_len);
    if (my_len <= 0) {
        return;
    }

    __half* p0 = load_peer_ptr_dev(host_ptrs, dev_ptrs, IS_HOST_PTRS, 0) + my_start;
    __half* p1 = (world_size > 1) ? (load_peer_ptr_dev(host_ptrs, dev_ptrs, IS_HOST_PTRS, 1) + my_start) : p0;
    __half* p2 = (world_size > 2) ? (load_peer_ptr_dev(host_ptrs, dev_ptrs, IS_HOST_PTRS, 2) + my_start) : p0;
    __half* p3 = (world_size > 3) ? (load_peer_ptr_dev(host_ptrs, dev_ptrs, IS_HOST_PTRS, 3) + my_start) : p0;
    __half* my_peer_base = load_peer_ptr_dev(host_ptrs, dev_ptrs, IS_HOST_PTRS, rank);
    const bool write_local = (local_buf != my_peer_base);
    __half* dst_local = write_local ? (local_buf + my_start) : nullptr;
    __half* dst_scratch = (scratch_fp16 != nullptr) ? scratch_fp16 : dst_local;

    const int64_t tid = static_cast<int64_t>(blockIdx.x) * kArThreads + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * kArThreads;

    bool vec8_ok = is_aligned_16_dev(dst_scratch) &&
                   (!write_local || is_aligned_16_dev(dst_local)) &&
                   is_aligned_16_dev(p0) && is_aligned_16_dev(p1);
    if (world_size >= 4) {
        vec8_ok = vec8_ok && is_aligned_16_dev(p2) && is_aligned_16_dev(p3);
    }
    if (world_size == 8) {
        vec8_ok = vec8_ok &&
                  is_aligned_16_dev(load_peer_ptr_dev(host_ptrs, dev_ptrs, IS_HOST_PTRS, 4) + my_start) &&
                  is_aligned_16_dev(load_peer_ptr_dev(host_ptrs, dev_ptrs, IS_HOST_PTRS, 5) + my_start) &&
                  is_aligned_16_dev(load_peer_ptr_dev(host_ptrs, dev_ptrs, IS_HOST_PTRS, 6) + my_start) &&
                  is_aligned_16_dev(load_peer_ptr_dev(host_ptrs, dev_ptrs, IS_HOST_PTRS, 7) + my_start);
    }

    const int64_t vec_n = vec8_ok ? (my_len >> 3) : 0LL;
    if (vec_n > 0) {
        const uint4* v0 = reinterpret_cast<const uint4*>(p0);
        const uint4* v1 = reinterpret_cast<const uint4*>(p1);
        const uint4* v2 = reinterpret_cast<const uint4*>(p2);
        const uint4* v3 = reinterpret_cast<const uint4*>(p3);
        uint4* ds = reinterpret_cast<uint4*>(dst_scratch);
        uint4* dl = reinterpret_cast<uint4*>(dst_local);
        if (world_size == 4) {
            for (int64_t i = tid; i < vec_n; i += stride) {
                const uint4 a0 = (rank == 0) ? v0[i] : __ldcg(v0 + i);
                const uint4 a1 = (rank == 1) ? v1[i] : __ldcg(v1 + i);
                const uint4 a2 = (rank == 2) ? v2[i] : __ldcg(v2 + i);
                const uint4 a3 = (rank == 3) ? v3[i] : __ldcg(v3 + i);
                const uint4 res = balanced_sum4_u4(a0, a1, a2, a3);
                ds[i] = res;
                if (write_local && dl != ds) {
                    dl[i] = res;
                }
            }
        } else if (world_size == 2) {
            for (int64_t i = tid; i < vec_n; i += stride) {
                const uint4 a0 = (rank == 0) ? v0[i] : __ldcg(v0 + i);
                const uint4 a1 = (rank == 1) ? v1[i] : __ldcg(v1 + i);
                const uint4 res = sum2_u4(a0, a1);
                ds[i] = res;
                if (write_local && dl != ds) {
                    dl[i] = res;
                }
            }
        } else {
            const uint4* v4 = reinterpret_cast<const uint4*>(
                load_peer_ptr_dev(host_ptrs, dev_ptrs, IS_HOST_PTRS, 4) + my_start);
            const uint4* v5 = reinterpret_cast<const uint4*>(
                load_peer_ptr_dev(host_ptrs, dev_ptrs, IS_HOST_PTRS, 5) + my_start);
            const uint4* v6 = reinterpret_cast<const uint4*>(
                load_peer_ptr_dev(host_ptrs, dev_ptrs, IS_HOST_PTRS, 6) + my_start);
            const uint4* v7 = reinterpret_cast<const uint4*>(
                load_peer_ptr_dev(host_ptrs, dev_ptrs, IS_HOST_PTRS, 7) + my_start);
            for (int64_t i = tid; i < vec_n; i += stride) {
                const uint4 a0 = (rank == 0) ? v0[i] : __ldcg(v0 + i);
                const uint4 a1 = (rank == 1) ? v1[i] : __ldcg(v1 + i);
                const uint4 a2 = (rank == 2) ? v2[i] : __ldcg(v2 + i);
                const uint4 a3 = (rank == 3) ? v3[i] : __ldcg(v3 + i);
                const uint4 a4 = (rank == 4) ? v4[i] : __ldcg(v4 + i);
                const uint4 a5 = (rank == 5) ? v5[i] : __ldcg(v5 + i);
                const uint4 a6 = (rank == 6) ? v6[i] : __ldcg(v6 + i);
                const uint4 a7 = (rank == 7) ? v7[i] : __ldcg(v7 + i);
                const uint4 res = balanced_sum8_u4(a0, a1, a2, a3, a4, a5, a6, a7);
                ds[i] = res;
                if (write_local && dl != ds) {
                    dl[i] = res;
                }
            }
        }
    }

    const int64_t tail_start = vec_n << 3;
    for (int64_t i = tail_start + tid; i < my_len; i += stride) {
        float acc = 0.0f;
        if (world_size == 4) {
            const float f0 = __half2float((rank == 0) ? p0[i] : ldcg_half(p0 + i));
            const float f1 = __half2float((rank == 1) ? p1[i] : ldcg_half(p1 + i));
            const float f2 = __half2float((rank == 2) ? p2[i] : ldcg_half(p2 + i));
            const float f3 = __half2float((rank == 3) ? p3[i] : ldcg_half(p3 + i));
            acc = (f0 + f1) + (f2 + f3);
        } else if (world_size == 2) {
            const float f0 = __half2float((rank == 0) ? p0[i] : ldcg_half(p0 + i));
            const float f1 = __half2float((rank == 1) ? p1[i] : ldcg_half(p1 + i));
            acc = f0 + f1;
        } else {
            const float f0 = __half2float((rank == 0) ? p0[i] : ldcg_half(p0 + i));
            const float f1 = __half2float((rank == 1) ? p1[i] : ldcg_half(p1 + i));
            const float f2 = __half2float((rank == 2) ? p2[i] : ldcg_half(p2 + i));
            const float f3 = __half2float((rank == 3) ? p3[i] : ldcg_half(p3 + i));
            const float f4 = __half2float(
                (rank == 4) ? (load_peer_ptr_dev(host_ptrs, dev_ptrs, IS_HOST_PTRS, 4) + my_start)[i]
                            : ldcg_half(load_peer_ptr_dev(host_ptrs, dev_ptrs, IS_HOST_PTRS, 4) + my_start + i));
            const float f5 = __half2float(
                (rank == 5) ? (load_peer_ptr_dev(host_ptrs, dev_ptrs, IS_HOST_PTRS, 5) + my_start)[i]
                            : ldcg_half(load_peer_ptr_dev(host_ptrs, dev_ptrs, IS_HOST_PTRS, 5) + my_start + i));
            const float f6 = __half2float(
                (rank == 6) ? (load_peer_ptr_dev(host_ptrs, dev_ptrs, IS_HOST_PTRS, 6) + my_start)[i]
                            : ldcg_half(load_peer_ptr_dev(host_ptrs, dev_ptrs, IS_HOST_PTRS, 6) + my_start + i));
            const float f7 = __half2float(
                (rank == 7) ? (load_peer_ptr_dev(host_ptrs, dev_ptrs, IS_HOST_PTRS, 7) + my_start)[i]
                            : ldcg_half(load_peer_ptr_dev(host_ptrs, dev_ptrs, IS_HOST_PTRS, 7) + my_start + i));
            acc = ((f0 + f1) + (f2 + f3)) + ((f4 + f5) + (f6 + f7));
        }
        const __half h = __float2half_rn(acc);
        dst_scratch[i] = h;
        if (write_local && dst_local != dst_scratch) {
            dst_local[i] = h;
        }
    }
}

// Stage 2 (Push4 AllGather): Rank r pushes its reduced shard via 16B uint4 posted writes
// to all peers in XOR order.
template <bool IS_HOST_PTRS>
__global__ __launch_bounds__(kArThreads)
void v0210_direct_push4_ag_fp16_kernel(
    PeerPtrs8 host_ptrs,
    void* const* dev_ptrs,
    const __half* local_buf,
    const __half* __restrict__ scratch_fp16,
    int32_t rank,
    int32_t world_size,
    int64_t num_elems,
    int64_t shard_stride) {
    int64_t my_start = 0, my_len = 0;
    shard_bounds(num_elems, shard_stride, rank, my_start, my_len);
    if (my_len <= 0) {
        return;
    }

    const int32_t step = static_cast<int32_t>(blockIdx.y);
    if (step >= world_size) {
        return;
    }
    const int32_t dst_rank = rank ^ step;
    __half* my_peer_base = load_peer_ptr_dev(host_ptrs, dev_ptrs, IS_HOST_PTRS, rank);
    if (dst_rank == rank && local_buf != my_peer_base) {
        // Local output shard was already written directly to local_buf during Stage 1.
        return;
    }

    const __half* src = (scratch_fp16 != nullptr) ? scratch_fp16 : (local_buf + my_start);
    __half* dst = load_peer_ptr_dev(host_ptrs, dev_ptrs, IS_HOST_PTRS, dst_rank) + my_start;

    const int64_t tid = static_cast<int64_t>(blockIdx.x) * kArThreads + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * kArThreads;
    const bool vec8_ok = is_aligned_16_dev(src) && is_aligned_16_dev(dst);
    const int64_t vec_n = vec8_ok ? (my_len >> 3) : 0LL;
    if (vec_n > 0) {
        const uint4* sv = reinterpret_cast<const uint4*>(src);
        uint4* dv = reinterpret_cast<uint4*>(dst);
        for (int64_t i = tid; i < vec_n; i += stride) {
            dv[i] = sv[i];
        }
    }
    const int64_t tail_start = vec_n << 3;
    for (int64_t i = tail_start + tid; i < my_len; i += stride) {
        dst[i] = src[i];
    }
}

// Stage 3 (optional unpack when local_buf != peer_ptrs[rank]): copy peer shards via __ldcg.
template <bool IS_HOST_PTRS>
__global__ __launch_bounds__(kArThreads)
void v0210_unpack_peer_shards_fp16_kernel(
    PeerPtrs8 host_ptrs,
    void* const* dev_ptrs,
    __half* __restrict__ local_buf,
    int32_t my_shard_idx,
    int32_t num_shards,
    int32_t rank,
    int64_t num_elems,
    int64_t shard_stride) {
    const int32_t s = static_cast<int32_t>(blockIdx.y);
    if (s >= num_shards || s == my_shard_idx) {
        return;
    }
    __half* my_peer_base = load_peer_ptr_dev(host_ptrs, dev_ptrs, IS_HOST_PTRS, rank);
    if (my_peer_base == local_buf) {
        return;
    }
    int64_t start = 0, len = 0;
    shard_bounds(num_elems, shard_stride, s, start, len);
    if (len <= 0) {
        return;
    }
    const __half* src = my_peer_base + start;
    __half* dst = local_buf + start;
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * kArThreads + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * kArThreads;
    const bool vec8_ok = is_aligned_16_dev(src) && is_aligned_16_dev(dst);
    const int64_t vec_n = vec8_ok ? (len >> 3) : 0LL;
    if (vec_n > 0) {
        const uint4* sv = reinterpret_cast<const uint4*>(src);
        uint4* dv = reinterpret_cast<uint4*>(dst);
        for (int64_t i = tid; i < vec_n; i += stride) {
            dv[i] = __ldcg(sv + i);
        }
    }
    const int64_t tail_start = vec_n << 3;
    for (int64_t i = tail_start + tid; i < len; i += stride) {
        dst[i] = ldcg_half(src + i);
    }
}

// =========================================================================
// Hierarchical 2-Level PIX + NODE Lossless FP16 Kernels
// =========================================================================
template <bool IS_HOST_PTRS>
__global__ __launch_bounds__(kArThreads)
void v0210_hier_s1_pix_rs_fp16_kernel(
    PeerPtrs8 host_ptrs,
    void* const* dev_ptrs,
    __half* __restrict__ stage_buf,
    int32_t rank,
    int32_t pix,
    int64_t num_elems,
    int64_t slice_stride) {
    const int32_t node_id = rank / pix;
    const int32_t lane_id = rank - node_id * pix;
    int64_t my_start = 0, my_len = 0;
    shard_bounds(num_elems, slice_stride, lane_id, my_start, my_len);
    if (my_len <= 0) {
        return;
    }

    const int32_t base_rank = node_id * pix;
    __half* dst = stage_buf + my_start;
    __half* p0 = load_peer_ptr_dev(host_ptrs, dev_ptrs, IS_HOST_PTRS, base_rank + 0) + my_start;
    __half* p1 = load_peer_ptr_dev(host_ptrs, dev_ptrs, IS_HOST_PTRS, base_rank + 1) + my_start;
    __half* p2 = (pix == 4) ? (load_peer_ptr_dev(host_ptrs, dev_ptrs, IS_HOST_PTRS, base_rank + 2) + my_start) : p0;
    __half* p3 = (pix == 4) ? (load_peer_ptr_dev(host_ptrs, dev_ptrs, IS_HOST_PTRS, base_rank + 3) + my_start) : p0;

    const int64_t tid = static_cast<int64_t>(blockIdx.x) * kArThreads + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * kArThreads;
    bool vec8_ok = is_aligned_16_dev(dst) && is_aligned_16_dev(p0) && is_aligned_16_dev(p1);
    if (pix == 4) {
        vec8_ok = vec8_ok && is_aligned_16_dev(p2) && is_aligned_16_dev(p3);
    }
    const int64_t vec_n = vec8_ok ? (my_len >> 3) : 0LL;
    if (vec_n > 0) {
        const uint4* v0 = reinterpret_cast<const uint4*>(p0);
        const uint4* v1 = reinterpret_cast<const uint4*>(p1);
        uint4* dv = reinterpret_cast<uint4*>(dst);
        if (pix == 2) {
            for (int64_t i = tid; i < vec_n; i += stride) {
                const uint4 a0 = (lane_id == 0) ? v0[i] : __ldcg(v0 + i);
                const uint4 a1 = (lane_id == 1) ? v1[i] : __ldcg(v1 + i);
                dv[i] = sum2_u4(a0, a1);
            }
        } else {
            const uint4* v2 = reinterpret_cast<const uint4*>(p2);
            const uint4* v3 = reinterpret_cast<const uint4*>(p3);
            for (int64_t i = tid; i < vec_n; i += stride) {
                const uint4 a0 = (lane_id == 0) ? v0[i] : __ldcg(v0 + i);
                const uint4 a1 = (lane_id == 1) ? v1[i] : __ldcg(v1 + i);
                const uint4 a2 = (lane_id == 2) ? v2[i] : __ldcg(v2 + i);
                const uint4 a3 = (lane_id == 3) ? v3[i] : __ldcg(v3 + i);
                dv[i] = balanced_sum4_u4(a0, a1, a2, a3);
            }
        }
    }
    const int64_t tail_start = vec_n << 3;
    for (int64_t i = tail_start + tid; i < my_len; i += stride) {
        if (pix == 2) {
            const float f0 = __half2float((lane_id == 0) ? p0[i] : ldcg_half(p0 + i));
            const float f1 = __half2float((lane_id == 1) ? p1[i] : ldcg_half(p1 + i));
            dst[i] = __float2half_rn(f0 + f1);
        } else {
            const float f0 = __half2float((lane_id == 0) ? p0[i] : ldcg_half(p0 + i));
            const float f1 = __half2float((lane_id == 1) ? p1[i] : ldcg_half(p1 + i));
            const float f2 = __half2float((lane_id == 2) ? p2[i] : ldcg_half(p2 + i));
            const float f3 = __half2float((lane_id == 3) ? p3[i] : ldcg_half(p3 + i));
            dst[i] = __float2half_rn((f0 + f1) + (f2 + f3));
        }
    }
}

template <bool IS_HOST_PTRS>
__global__ __launch_bounds__(kArThreads)
void v0210_hier_s2_node_push_fp16_kernel(
    PeerPtrs8 host_ptrs,
    void* const* dev_ptrs,
    const __half* __restrict__ stage_buf,
    int32_t dst_rank,
    int64_t my_start,
    int64_t my_len) {
    if (my_len <= 0) {
        return;
    }
    const __half* src = stage_buf + my_start;
    __half* dst = load_peer_ptr_dev(host_ptrs, dev_ptrs, IS_HOST_PTRS, dst_rank) + my_start;
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * kArThreads + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * kArThreads;
    const bool vec8_ok = is_aligned_16_dev(src) && is_aligned_16_dev(dst);
    const int64_t vec_n = vec8_ok ? (my_len >> 3) : 0LL;
    if (vec_n > 0) {
        const uint4* sv = reinterpret_cast<const uint4*>(src);
        uint4* dv = reinterpret_cast<uint4*>(dst);
        for (int64_t i = tid; i < vec_n; i += stride) {
            dv[i] = sv[i];
        }
    }
    const int64_t tail_start = vec_n << 3;
    for (int64_t i = tail_start + tid; i < my_len; i += stride) {
        dst[i] = src[i];
    }
}

template <bool IS_HOST_PTRS>
__global__ __launch_bounds__(kArThreads)
void v0210_hier_s2_accum_inplace_fp16_kernel(
    PeerPtrs8 host_ptrs,
    void* const* dev_ptrs,
    __half* __restrict__ stage_buf,
    int32_t rank,
    int64_t my_start,
    int64_t my_len) {
    if (my_len <= 0) {
        return;
    }
    __half* dst = stage_buf + my_start;
    const __half* rem = load_peer_ptr_dev(host_ptrs, dev_ptrs, IS_HOST_PTRS, rank) + my_start;
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * kArThreads + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * kArThreads;
    const bool vec8_ok = is_aligned_16_dev(dst) && is_aligned_16_dev(rem);
    const int64_t vec_n = vec8_ok ? (my_len >> 3) : 0LL;
    if (vec_n > 0) {
        uint4* dv = reinterpret_cast<uint4*>(dst);
        const uint4* rv = reinterpret_cast<const uint4*>(rem);
        for (int64_t i = tid; i < vec_n; i += stride) {
            dv[i] = sum2_u4(dv[i], __ldcg(rv + i));
        }
    }
    const int64_t tail_start = vec_n << 3;
    for (int64_t i = tail_start + tid; i < my_len; i += stride) {
        dst[i] = __float2half_rn(__half2float(dst[i]) + __half2float(ldcg_half(rem + i)));
    }
}

// Stage 3: Final cross-NODE FP32 add + intra-PIX broadcast push (zero cross-RC traffic!).
template <bool IS_HOST_PTRS>
__global__ __launch_bounds__(kArThreads)
void v0210_hier_s3_reduce_pix_push_fp16_kernel(
    PeerPtrs8 host_ptrs,
    void* const* dev_ptrs,
    const __half* __restrict__ stage_buf,
    __half* local_buf,
    int32_t rank,
    int32_t pix,
    int64_t my_start,
    int64_t my_len) {
    if (my_len <= 0) {
        return;
    }
    const int32_t node_id = rank / pix;
    const int32_t lane_id = rank - node_id * pix;
    const int32_t base_rank = node_id * pix;

    const __half* src_local = stage_buf + my_start;
    const __half* src_remote = load_peer_ptr_dev(host_ptrs, dev_ptrs, IS_HOST_PTRS, rank) + my_start;
    __half* dst_self = local_buf + my_start;

    const int64_t tid = static_cast<int64_t>(blockIdx.x) * kArThreads + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * kArThreads;

    bool vec8_ok = is_aligned_16_dev(src_local) && is_aligned_16_dev(src_remote) &&
                   is_aligned_16_dev(dst_self);
    for (int32_t step = 1; step < pix; ++step) {
        const int32_t dst_rank = base_rank + (lane_id ^ step);
        vec8_ok = vec8_ok &&
                  is_aligned_16_dev(load_peer_ptr_dev(host_ptrs, dev_ptrs, IS_HOST_PTRS, dst_rank) + my_start);
    }

    const int64_t vec_n = vec8_ok ? (my_len >> 3) : 0LL;
    if (vec_n > 0) {
        const uint4* sl = reinterpret_cast<const uint4*>(src_local);
        const uint4* sr = reinterpret_cast<const uint4*>(src_remote);
        uint4* ds = reinterpret_cast<uint4*>(dst_self);
        for (int64_t i = tid; i < vec_n; i += stride) {
            const uint4 res = sum2_u4(sl[i], __ldcg(sr + i));
            ds[i] = res;
            for (int32_t step = 1; step < pix; ++step) {
                const int32_t dst_rank = base_rank + (lane_id ^ step);
                uint4* dp = reinterpret_cast<uint4*>(
                    load_peer_ptr_dev(host_ptrs, dev_ptrs, IS_HOST_PTRS, dst_rank) + my_start);
                dp[i] = res;
            }
        }
    }
    const int64_t tail_start = vec_n << 3;
    for (int64_t i = tail_start + tid; i < my_len; i += stride) {
        const __half h = __float2half_rn(
            __half2float(src_local[i]) + __half2float(ldcg_half(src_remote + i)));
        dst_self[i] = h;
        for (int32_t step = 1; step < pix; ++step) {
            const int32_t dst_rank = base_rank + (lane_id ^ step);
            __half* dp = load_peer_ptr_dev(host_ptrs, dev_ptrs, IS_HOST_PTRS, dst_rank) + my_start;
            dp[i] = h;
        }
    }
}


}  // namespace v0210_p2p

extern "C" Sm75Status sm75_p2p_tp4_direct_rs_push4_fp16(
    void* const* peer_ptrs,
    void* local_buf,
    void* scratch_fp16,
    int32_t rank,
    int32_t world_size,
    int64_t num_elems,
    Sm75Stream stream) {
    if (num_elems < 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (world_size != 1 && world_size != 2 && world_size != 4 && world_size != 8) {
        return SM75_ERR_INVALID_ARG;
    }
    if (rank < 0 || rank >= world_size) {
        return SM75_ERR_INVALID_ARG;
    }
    if (num_elems == 0 || world_size == 1) {
        return SM75_OK;
    }
    if (peer_ptrs == nullptr || local_buf == nullptr) {
        return SM75_ERR_INVALID_ARG;
    }

    v0210_p2p::PeerPtrs8 host_ptrs{};
    bool is_host_ptrs = true;
    v0210_p2p::GroupBarrierMem* barrier = nullptr;
    const Sm75Status st = v0210_p2p::resolve_peers_and_barrier(
        peer_ptrs, rank, world_size, &host_ptrs, &is_host_ptrs, &barrier);
    if (st != SM75_OK) {
        return st;
    }
    if (is_host_ptrs && host_ptrs.p[rank] == local_buf && scratch_fp16 == nullptr) {
        return SM75_ERR_INVALID_ARG;
    }
    if (!is_host_ptrs && scratch_fp16 == nullptr) {
        return SM75_ERR_INVALID_ARG;
    }

    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    const int64_t shard_stride = v0210_p2p::shard_stride_aligned8(num_elems, world_size);
    const unsigned int full_blocks = hier_grid_blocks_x((num_elems + 7LL) >> 3);
    const unsigned int shard_blocks = hier_grid_blocks_x((shard_stride + 7LL) >> 3);

    // Stage 0: Publish local_buf into peer_ptrs[rank] if distinct, then entry barrier.
    if (is_host_ptrs) {
        if (host_ptrs.p[rank] != local_buf) {
            v0210_p2p::v0210_publish_local_to_peer_fp16_kernel<true>
                <<<full_blocks, kArThreads, 0, cu_stream>>>(
                    host_ptrs, nullptr, static_cast<const __half*>(local_buf), rank, num_elems);
            if (cudaGetLastError() != cudaSuccess) {
                return SM75_ERR_CUDA;
            }
        }
    } else {
        v0210_p2p::v0210_publish_local_to_peer_fp16_kernel<false>
            <<<full_blocks, kArThreads, 0, cu_stream>>>(
                host_ptrs, peer_ptrs, static_cast<const __half*>(local_buf), rank, num_elems);
        if (cudaGetLastError() != cudaSuccess) {
            return SM75_ERR_CUDA;
        }
    }

    v0210_p2p::v0210_barrier_kernel<<<1, 32, 0, cu_stream>>>(
        barrier, 0, 0, 0, world_size, rank);
    if (cudaGetLastError() != cudaSuccess) {
        return SM75_ERR_CUDA;
    }

    // Stage 1: Direct UVA Balanced FP32 ReduceScatter.
    if (is_host_ptrs) {
        v0210_p2p::v0210_direct_rs_balanced_fp16_kernel<true>
            <<<shard_blocks, kArThreads, 0, cu_stream>>>(
                host_ptrs, nullptr, static_cast<__half*>(local_buf),
                static_cast<__half*>(scratch_fp16), rank, world_size, num_elems, shard_stride);
    } else {
        v0210_p2p::v0210_direct_rs_balanced_fp16_kernel<false>
            <<<shard_blocks, kArThreads, 0, cu_stream>>>(
                host_ptrs, peer_ptrs, static_cast<__half*>(local_buf),
                static_cast<__half*>(scratch_fp16), rank, world_size, num_elems, shard_stride);
    }
    if (cudaGetLastError() != cudaSuccess) {
        return SM75_ERR_CUDA;
    }

    v0210_p2p::v0210_barrier_kernel<<<1, 32, 0, cu_stream>>>(
        barrier, 0, 1, 0, world_size, rank);
    if (cudaGetLastError() != cudaSuccess) {
        return SM75_ERR_CUDA;
    }

    // Stage 2: Direct UVA 16B uint4 Push4 AllGather.
    const dim3 push_grid(shard_blocks, static_cast<unsigned int>(world_size));
    if (is_host_ptrs) {
        v0210_p2p::v0210_direct_push4_ag_fp16_kernel<true>
            <<<push_grid, kArThreads, 0, cu_stream>>>(
                host_ptrs, nullptr, static_cast<const __half*>(local_buf),
                static_cast<const __half*>(scratch_fp16), rank, world_size, num_elems, shard_stride);
    } else {
        v0210_p2p::v0210_direct_push4_ag_fp16_kernel<false>
            <<<push_grid, kArThreads, 0, cu_stream>>>(
                host_ptrs, peer_ptrs, static_cast<const __half*>(local_buf),
                static_cast<const __half*>(scratch_fp16), rank, world_size, num_elems, shard_stride);
    }
    if (cudaGetLastError() != cudaSuccess) {
        return SM75_ERR_CUDA;
    }

    v0210_p2p::v0210_barrier_kernel<<<1, 32, 0, cu_stream>>>(
        barrier, 0, 2, 1 /* advance_epoch */, world_size, rank);
    if (cudaGetLastError() != cudaSuccess) {
        return SM75_ERR_CUDA;
    }

    // Stage 3: Unpack remote shards into local_buf if peer_ptrs[rank] != local_buf.
    if (!is_host_ptrs || host_ptrs.p[rank] != local_buf) {
        const dim3 unpack_grid(shard_blocks, static_cast<unsigned int>(world_size));
        if (is_host_ptrs) {
            v0210_p2p::v0210_unpack_peer_shards_fp16_kernel<true>
                <<<unpack_grid, kArThreads, 0, cu_stream>>>(
                    host_ptrs, nullptr, static_cast<__half*>(local_buf),
                    rank, world_size, rank, num_elems, shard_stride);
        } else {
            v0210_p2p::v0210_unpack_peer_shards_fp16_kernel<false>
                <<<unpack_grid, kArThreads, 0, cu_stream>>>(
                    host_ptrs, peer_ptrs, static_cast<__half*>(local_buf),
                    rank, world_size, rank, num_elems, shard_stride);
        }
        if (cudaGetLastError() != cudaSuccess) {
            return SM75_ERR_CUDA;
        }
    }
    return SM75_OK;
}

extern "C" Sm75Status sm75_p2p_hier_pix_node_ar_fp16(
    void* const* peer_ptrs,
    void* local_buf,
    void* stage_buf,
    int32_t rank,
    int32_t world_size,
    int32_t intra_group_size,
    int64_t num_elems,
    Sm75Stream stream) {
    if (num_elems < 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (world_size != 1 && world_size != 2 && world_size != 4 && world_size != 8) {
        return SM75_ERR_INVALID_ARG;
    }
    if (rank < 0 || rank >= world_size) {
        return SM75_ERR_INVALID_ARG;
    }
    if (num_elems == 0 || world_size == 1) {
        return SM75_OK;
    }
    if (peer_ptrs == nullptr || local_buf == nullptr || stage_buf == nullptr) {
        return SM75_ERR_INVALID_ARG;
    }

    const bool valid_hier =
        (world_size == 4 && intra_group_size == 2) ||
        (world_size == 8 && (intra_group_size == 2 || intra_group_size == 4));
    if (!valid_hier) {
        return sm75_p2p_tp4_direct_rs_push4_fp16(
            peer_ptrs, local_buf, stage_buf, rank, world_size, num_elems, stream);
    }

    v0210_p2p::PeerPtrs8 host_ptrs{};
    bool is_host_ptrs = true;
    v0210_p2p::GroupBarrierMem* barrier = nullptr;
    const Sm75Status st = v0210_p2p::resolve_peers_and_barrier(
        peer_ptrs, rank, world_size, &host_ptrs, &is_host_ptrs, &barrier);
    if (st != SM75_OK) {
        return st;
    }

    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    const int32_t pix = intra_group_size;
    const int32_t num_nodes = world_size / pix;
    const int32_t node_id = rank / pix;
    const int32_t lane_id = rank - node_id * pix;
    const int64_t slice_stride = v0210_p2p::shard_stride_aligned8(num_elems, pix);
    int64_t my_start = 0, my_len = 0;
    v0210_p2p::shard_bounds(num_elems, slice_stride, lane_id, my_start, my_len);

    const unsigned int full_blocks = hier_grid_blocks_x((num_elems + 7LL) >> 3);
    const unsigned int slice_blocks = hier_grid_blocks_x((slice_stride + 7LL) >> 3);

    // Stage 0: Publish local_buf -> peer_ptrs[rank] if distinct + Entry Barrier (Phase 0).
    if (is_host_ptrs) {
        if (host_ptrs.p[rank] != local_buf) {
            v0210_p2p::v0210_publish_local_to_peer_fp16_kernel<true>
                <<<full_blocks, kArThreads, 0, cu_stream>>>(
                    host_ptrs, nullptr, static_cast<const __half*>(local_buf), rank, num_elems);
            if (cudaGetLastError() != cudaSuccess) {
                return SM75_ERR_CUDA;
            }
        }
    } else {
        v0210_p2p::v0210_publish_local_to_peer_fp16_kernel<false>
            <<<full_blocks, kArThreads, 0, cu_stream>>>(
                host_ptrs, peer_ptrs, static_cast<const __half*>(local_buf), rank, num_elems);
        if (cudaGetLastError() != cudaSuccess) {
            return SM75_ERR_CUDA;
        }
    }

    v0210_p2p::v0210_barrier_kernel<<<1, 32, 0, cu_stream>>>(
        barrier, 0, 0, 0, world_size, rank);
    if (cudaGetLastError() != cudaSuccess) {
        return SM75_ERR_CUDA;
    }

    // Stage 1: Intra-PIX ReduceScatter into stage_buf[my_start .. my_start + my_len) (ZERO cross-RC!).
    if (is_host_ptrs) {
        v0210_p2p::v0210_hier_s1_pix_rs_fp16_kernel<true>
            <<<slice_blocks, kArThreads, 0, cu_stream>>>(
                host_ptrs, nullptr, static_cast<__half*>(stage_buf),
                rank, pix, num_elems, slice_stride);
    } else {
        v0210_p2p::v0210_hier_s1_pix_rs_fp16_kernel<false>
            <<<slice_blocks, kArThreads, 0, cu_stream>>>(
                host_ptrs, peer_ptrs, static_cast<__half*>(stage_buf),
                rank, pix, num_elems, slice_stride);
    }
    if (cudaGetLastError() != cudaSuccess) {
        return SM75_ERR_CUDA;
    }

    v0210_p2p::v0210_barrier_kernel<<<1, 32, 0, cu_stream>>>(
        barrier, 0, 1, 0, world_size, rank);
    if (cudaGetLastError() != cudaSuccess) {
        return SM75_ERR_CUDA;
    }

    // Stage 2: Cross-NODE exchange (1 hop for num_nodes=2; 2 recursive-doubling hops for num_nodes=4).
    // Uses Copy-Engine DMA (cudaMemcpyAsync) when peer_ptrs is a host array!
    int32_t next_phase = 2;
    if (num_nodes == 4) {
        const int32_t dst_hop1 = (node_id ^ 1) * pix + lane_id;
        if (my_len > 0) {
            if (is_host_ptrs) {
                if (cudaMemcpyAsync(
                        static_cast<__half*>(host_ptrs.p[dst_hop1]) + my_start,
                        static_cast<const __half*>(stage_buf) + my_start,
                        static_cast<size_t>(my_len) * sizeof(__half),
                        cudaMemcpyDeviceToDevice,
                        cu_stream) != cudaSuccess) {
                    return SM75_ERR_CUDA;
                }
            } else {
                v0210_p2p::v0210_hier_s2_node_push_fp16_kernel<false>
                    <<<slice_blocks, kArThreads, 0, cu_stream>>>(
                        host_ptrs, peer_ptrs, static_cast<const __half*>(stage_buf),
                        dst_hop1, my_start, my_len);
                if (cudaGetLastError() != cudaSuccess) {
                    return SM75_ERR_CUDA;
                }
            }
        }
        v0210_p2p::v0210_barrier_kernel<<<1, 32, 0, cu_stream>>>(
            barrier, 0, next_phase++, 0, world_size, rank);
        if (cudaGetLastError() != cudaSuccess) {
            return SM75_ERR_CUDA;
        }
        if (is_host_ptrs) {
            v0210_p2p::v0210_hier_s2_accum_inplace_fp16_kernel<true>
                <<<slice_blocks, kArThreads, 0, cu_stream>>>(
                    host_ptrs, nullptr, static_cast<__half*>(stage_buf), rank, my_start, my_len);
        } else {
            v0210_p2p::v0210_hier_s2_accum_inplace_fp16_kernel<false>
                <<<slice_blocks, kArThreads, 0, cu_stream>>>(
                    host_ptrs, peer_ptrs, static_cast<__half*>(stage_buf), rank, my_start, my_len);
        }
        if (cudaGetLastError() != cudaSuccess) {
            return SM75_ERR_CUDA;
        }
        v0210_p2p::v0210_barrier_kernel<<<1, 32, 0, cu_stream>>>(
            barrier, 0, next_phase++, 0, world_size, rank);
        if (cudaGetLastError() != cudaSuccess) {
            return SM75_ERR_CUDA;
        }
    }

    const int32_t final_xor = (num_nodes == 4) ? 2 : 1;
    const int32_t dst_final = (node_id ^ final_xor) * pix + lane_id;
    if (my_len > 0) {
        if (is_host_ptrs) {
            if (cudaMemcpyAsync(
                    static_cast<__half*>(host_ptrs.p[dst_final]) + my_start,
                    static_cast<const __half*>(stage_buf) + my_start,
                    static_cast<size_t>(my_len) * sizeof(__half),
                    cudaMemcpyDeviceToDevice,
                    cu_stream) != cudaSuccess) {
                return SM75_ERR_CUDA;
            }
        } else {
            v0210_p2p::v0210_hier_s2_node_push_fp16_kernel<false>
                <<<slice_blocks, kArThreads, 0, cu_stream>>>(
                    host_ptrs, peer_ptrs, static_cast<const __half*>(stage_buf),
                    dst_final, my_start, my_len);
            if (cudaGetLastError() != cudaSuccess) {
                return SM75_ERR_CUDA;
            }
        }
    }

    v0210_p2p::v0210_barrier_kernel<<<1, 32, 0, cu_stream>>>(
        barrier, 0, next_phase++, 0, world_size, rank);
    if (cudaGetLastError() != cudaSuccess) {
        return SM75_ERR_CUDA;
    }

    // Stage 3: Cross-NODE FP32 Sum + Intra-PIX Broadcast Push (ZERO cross-RC traffic!).
    if (is_host_ptrs) {
        v0210_p2p::v0210_hier_s3_reduce_pix_push_fp16_kernel<true>
            <<<slice_blocks, kArThreads, 0, cu_stream>>>(
                host_ptrs, nullptr, static_cast<const __half*>(stage_buf),
                static_cast<__half*>(local_buf), rank, pix, my_start, my_len);
    } else {
        v0210_p2p::v0210_hier_s3_reduce_pix_push_fp16_kernel<false>
            <<<slice_blocks, kArThreads, 0, cu_stream>>>(
                host_ptrs, peer_ptrs, static_cast<const __half*>(stage_buf),
                static_cast<__half*>(local_buf), rank, pix, my_start, my_len);
    }
    if (cudaGetLastError() != cudaSuccess) {
        return SM75_ERR_CUDA;
    }

    v0210_p2p::v0210_barrier_kernel<<<1, 32, 0, cu_stream>>>(
        barrier, 0, next_phase, 1 /* advance_epoch */, world_size, rank);
    if (cudaGetLastError() != cudaSuccess) {
        return SM75_ERR_CUDA;
    }

    // Unpack remaining intra-PIX slices if peer_ptrs[rank] != local_buf.
    if (!is_host_ptrs || host_ptrs.p[rank] != local_buf) {
        const dim3 unpack_grid(slice_blocks, static_cast<unsigned int>(pix));
        if (is_host_ptrs) {
            v0210_p2p::v0210_unpack_peer_shards_fp16_kernel<true>
                <<<unpack_grid, kArThreads, 0, cu_stream>>>(
                    host_ptrs, nullptr, static_cast<__half*>(local_buf),
                    lane_id, pix, rank, num_elems, slice_stride);
        } else {
            v0210_p2p::v0210_unpack_peer_shards_fp16_kernel<false>
                <<<unpack_grid, kArThreads, 0, cu_stream>>>(
                    host_ptrs, peer_ptrs, static_cast<__half*>(local_buf),
                    lane_id, pix, rank, num_elems, slice_stride);
        }
        if (cudaGetLastError() != cudaSuccess) {
            return SM75_ERR_CUDA;
        }
    }
    return SM75_OK;
}
