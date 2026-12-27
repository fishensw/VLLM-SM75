// SPDX-License-Identifier: Apache-2.0
// Pure C-ABI SM75 (Turing / Tesla T10) 100% Lossless FP16+FP32 PIX P2P Push4 Collectives
// (Contract C-102.4):
//   1. sm75_p2p_push_reducescatter4_fp16 :
//        16B uint4 posted writes (st.global.wt.v4.u32) -> system release/acquire signal barrier
//        -> balanced FP32 (a+b)+(c+d) local shard reduction -> completion ack barrier.
//   2. sm75_p2p_push_allgather4_fp16 :
//        16B uint4 posted writes (st.global.wt.v4.u32) -> system release/acquire signal barrier
//        -> optional local unpack via __ldcg if local_out_fp16 != peer_out_ptrs[rank].
//
// ZERO lossy INT8/FP8 compression (NEVER FASTLLM_QWEN4_INT8_AR!), strictly 0 B LMEM + 0 B STACK,
// 0 B SMEM, supports host OR device peer pointer arrays, 100% CUDA Graph capture/replay safe.

#include "sm75_aot.h"
#include "dcp_direct_common.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {

using sm75_rt::direct_dcp::kSpinLimit;
using sm75_rt::direct_dcp::load_acquire_system;
using sm75_rt::direct_dcp::peer_rank_step_i32;
using sm75_rt::direct_dcp::store_release_system;

constexpr int kPushThreads = 256;
constexpr int kMaxWorld = 8;

struct PeerBufPtrs8 {
    void* p[kMaxWorld];
};

struct PeerSigPtrs8 {
    uint32_t* p[kMaxWorld];
};

__host__ inline bool detect_is_host_ptr(const void* ptr) {
    cudaPointerAttributes attr{};
    const cudaError_t err = cudaPointerGetAttributes(&attr, ptr);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        return true;
    }
    return (attr.type == cudaMemoryTypeUnregistered || attr.type == cudaMemoryTypeHost);
}

__device__ __forceinline__ bool is_aligned_16_dev(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u;
}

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

__device__ __forceinline__ __half ldcg_half(const __half* ptr) {
    __half_raw raw;
    raw.x = __ldcg(reinterpret_cast<const unsigned short*>(ptr));
    return __half(raw);
}

// 16B write-through posted store bypassing local L2 write-allocate pollution on PCIe P2P writes.
__device__ __forceinline__ void st_global_wt_u4(uint4* dst, uint4 v) {
    asm volatile("st.global.wt.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                 : "memory");
}

__device__ __forceinline__ void st_global_wt_u16(uint16_t* dst, uint16_t v) {
    asm volatile("st.global.wt.u16 [%0], %1;" :: "l"(dst), "h"(v) : "memory");
}

// Compile-time unrolled mux avoids local array indexing -> strictly 0 B LMEM + 0 B STACK!
__device__ __forceinline__ __half* get_peer_buf(
    PeerBufPtrs8 host_p, void* const* dev_p, bool is_host, int32_t idx) {
    if (is_host) {
        void* r = host_p.p[0];
        if (idx == 1) r = host_p.p[1];
        else if (idx == 2) r = host_p.p[2];
        else if (idx == 3) r = host_p.p[3];
        else if (idx == 4) r = host_p.p[4];
        else if (idx == 5) r = host_p.p[5];
        else if (idx == 6) r = host_p.p[6];
        else if (idx == 7) r = host_p.p[7];
        return static_cast<__half*>(r);
    }
    return static_cast<__half*>(dev_p[idx]);
}

__device__ __forceinline__ uint32_t* get_peer_sig(
    PeerSigPtrs8 host_s, uint32_t* const* dev_s, bool is_host, int32_t idx) {
    if (is_host) {
        uint32_t* r = host_s.p[0];
        if (idx == 1) r = host_s.p[1];
        else if (idx == 2) r = host_s.p[2];
        else if (idx == 3) r = host_s.p[3];
        else if (idx == 4) r = host_s.p[4];
        else if (idx == 5) r = host_s.p[5];
        else if (idx == 6) r = host_s.p[6];
        else if (idx == 7) r = host_s.p[7];
        return r;
    }
    return dev_s[idx];
}

// Modular monotonic wait: handles fast peers advancing to tag_done / next step cleanly without deadlock.
__device__ __forceinline__ bool wait_for_tag_ge(const uint32_t* ptr, uint32_t target) {
    for (uint64_t spins = 0; spins < kSpinLimit; ++spins) {
        const uint32_t cur = load_acquire_system(ptr);
        if (cur != 0u && static_cast<int32_t>(cur - target) >= 0) {
            return true;
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        __nanosleep(64u);
#endif
    }
    return false;
}

__host__ __device__ __forceinline__ int64_t calc_rs_shard_stride(int64_t total_elems, int32_t world_size) {
    return (total_elems + world_size - 1) / world_size;
}

__host__ __device__ __forceinline__ void calc_rs_shard_bounds(
    int64_t total_elems, int64_t shard_stride, int32_t r, int64_t& start, int64_t& len) {
    const int64_t s = static_cast<int64_t>(r) * shard_stride;
    start = (s < total_elems) ? s : total_elems;
    const int64_t e = start + shard_stride;
    const int64_t end = (e < total_elems) ? e : total_elems;
    len = end - start;
}

__host__ __forceinline__ unsigned int calc_grid_blocks(int64_t vec_work) {
    int64_t blocks = (vec_work + kPushThreads - 1) / kPushThreads;
    if (blocks < 1) blocks = 1;
    else if (blocks > 256) blocks = 256;
    return static_cast<unsigned int>(blocks);
}

// Balanced FP32 sum of 2/4/8 uint4 (8 FP16s each) -> uint4 FP16 (100% lossless FP32 arithmetic).
__device__ __forceinline__ uint4 sum2_u4_f32(uint4 r0, uint4 r1) {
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

__device__ __forceinline__ uint4 balanced_sum4_u4_f32(uint4 r0, uint4 r1, uint4 r2, uint4 r3) {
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

__device__ __forceinline__ uint4 balanced_sum8_u4_f32(
    uint4 r0, uint4 r1, uint4 r2, uint4 r3,
    uint4 r4, uint4 r5, uint4 r6, uint4 r7) {
    uint4 out;
    {
        const float2 f0 = __half22float2(u32_to_half2(r0.x)), f1 = __half22float2(u32_to_half2(r1.x));
        const float2 f2 = __half22float2(u32_to_half2(r2.x)), f3 = __half22float2(u32_to_half2(r3.x));
        const float2 f4 = __half22float2(u32_to_half2(r4.x)), f5 = __half22float2(u32_to_half2(r5.x));
        const float2 f6 = __half22float2(u32_to_half2(r6.x)), f7 = __half22float2(u32_to_half2(r7.x));
        out.x = half2_to_u32(__floats2half2_rn(
            ((f0.x + f1.x) + (f2.x + f3.x)) + ((f4.x + f5.x) + (f6.x + f7.x)),
            ((f0.y + f1.y) + (f2.y + f3.y)) + ((f4.y + f5.y) + (f6.y + f7.y))));
    }
    {
        const float2 f0 = __half22float2(u32_to_half2(r0.y)), f1 = __half22float2(u32_to_half2(r1.y));
        const float2 f2 = __half22float2(u32_to_half2(r2.y)), f3 = __half22float2(u32_to_half2(r3.y));
        const float2 f4 = __half22float2(u32_to_half2(r4.y)), f5 = __half22float2(u32_to_half2(r5.y));
        const float2 f6 = __half22float2(u32_to_half2(r6.y)), f7 = __half22float2(u32_to_half2(r7.y));
        out.y = half2_to_u32(__floats2half2_rn(
            ((f0.x + f1.x) + (f2.x + f3.x)) + ((f4.x + f5.x) + (f6.x + f7.x)),
            ((f0.y + f1.y) + (f2.y + f3.y)) + ((f4.y + f5.y) + (f6.y + f7.y))));
    }
    {
        const float2 f0 = __half22float2(u32_to_half2(r0.z)), f1 = __half22float2(u32_to_half2(r1.z));
        const float2 f2 = __half22float2(u32_to_half2(r2.z)), f3 = __half22float2(u32_to_half2(r3.z));
        const float2 f4 = __half22float2(u32_to_half2(r4.z)), f5 = __half22float2(u32_to_half2(r5.z));
        const float2 f6 = __half22float2(u32_to_half2(r6.z)), f7 = __half22float2(u32_to_half2(r7.z));
        out.z = half2_to_u32(__floats2half2_rn(
            ((f0.x + f1.x) + (f2.x + f3.x)) + ((f4.x + f5.x) + (f6.x + f7.x)),
            ((f0.y + f1.y) + (f2.y + f3.y)) + ((f4.y + f5.y) + (f6.y + f7.y))));
    }
    {
        const float2 f0 = __half22float2(u32_to_half2(r0.w)), f1 = __half22float2(u32_to_half2(r1.w));
        const float2 f2 = __half22float2(u32_to_half2(r2.w)), f3 = __half22float2(u32_to_half2(r3.w));
        const float2 f4 = __half22float2(u32_to_half2(r4.w)), f5 = __half22float2(u32_to_half2(r5.w));
        const float2 f6 = __half22float2(u32_to_half2(r6.w)), f7 = __half22float2(u32_to_half2(r7.w));
        out.w = half2_to_u32(__floats2half2_rn(
            ((f0.x + f1.x) + (f2.x + f3.x)) + ((f4.x + f5.x) + (f6.x + f7.x)),
            ((f0.y + f1.y) + (f2.y + f3.y)) + ((f4.y + f5.y) + (f6.y + f7.y))));
    }
    return out;
}

__device__ __forceinline__ void copy_push_wt_fp16(
    const __half* __restrict__ src,
    __half* __restrict__ dst,
    int64_t len,
    int64_t tid,
    int64_t stride) {
    const bool vec_ok = is_aligned_16_dev(src) && is_aligned_16_dev(dst);
    const int64_t vec_n = vec_ok ? (len >> 3) : 0LL;
    if (vec_n > 0) {
        const uint4* sv = reinterpret_cast<const uint4*>(src);
        uint4* dv = reinterpret_cast<uint4*>(dst);
        for (int64_t i = tid; i < vec_n; i += stride) {
            st_global_wt_u4(dv + i, __ldg(sv + i));
        }
    }
    const int64_t tail = vec_n << 3;
    const uint16_t* s16 = reinterpret_cast<const uint16_t*>(src);
    uint16_t* d16 = reinterpret_cast<uint16_t*>(dst);
    for (int64_t i = tail + tid; i < len; i += stride) {
        st_global_wt_u16(d16 + i, __ldg(s16 + i));
    }
}

__device__ __forceinline__ void copy_local_fp16(
    const __half* __restrict__ src,
    __half* __restrict__ dst,
    int64_t len,
    int64_t tid,
    int64_t stride,
    bool use_ldcg) {
    if (src == dst || len <= 0) {
        return;
    }
    const bool vec_ok = is_aligned_16_dev(src) && is_aligned_16_dev(dst);
    const int64_t vec_n = vec_ok ? (len >> 3) : 0LL;
    if (vec_n > 0) {
        const uint4* sv = reinterpret_cast<const uint4*>(src);
        uint4* dv = reinterpret_cast<uint4*>(dst);
        for (int64_t i = tid; i < vec_n; i += stride) {
            dv[i] = use_ldcg ? __ldcg(sv + i) : sv[i];
        }
    }
    const int64_t tail = vec_n << 3;
    for (int64_t i = tail + tid; i < len; i += stride) {
        dst[i] = use_ldcg ? ldcg_half(src + i) : src[i];
    }
}

// =========================================================================
// Shared System Release/Acquire Peer Barrier Kernel (1 warp, 0 B SMEM)
// =========================================================================
template <bool IS_HOST_SIG>
__global__ __launch_bounds__(32, 4)
void p2p_push_signal_wait_kernel(
    PeerSigPtrs8 host_sigs,
    uint32_t* const* dev_sigs,
    uint32_t* local_sig,
    uint32_t tag,
    int32_t rank,
    int32_t world_size) {
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
    __threadfence_system();
    __syncwarp();
    if (lane < world_size - 1) {
        const int32_t dst = peer_rank_step_i32(rank, 1 + lane, world_size);
        uint32_t* dst_sig = get_peer_sig(host_sigs, dev_sigs, IS_HOST_SIG, dst);
        store_release_system(dst_sig + rank, tag);
    }
    __syncwarp();
    if (lane < world_size && lane != rank) {
        if (!wait_for_tag_ge(local_sig + lane, tag)) {
            asm volatile("trap;");
        }
    }
}

// =========================================================================
// 1. ReduceScatter4 Kernels (Push Posted-Write + Balanced FP32 Reduce)
// =========================================================================
template <bool IS_HOST_BUF>
__global__ __launch_bounds__(kPushThreads, 2)
void p2p_push_rs_scatter_kernel(
    PeerBufPtrs8 host_stage,
    void* const* dev_stage,
    const __half* __restrict__ local_in,
    int32_t rank,
    int32_t world_size,
    int64_t total_elems,
    int64_t shard_stride) {
    const int32_t step = static_cast<int32_t>(blockIdx.y) + 1;
    if (step >= world_size) {
        return;
    }
    const int32_t dst = peer_rank_step_i32(rank, step, world_size);
    int64_t dst_start = 0, dst_len = 0;
    calc_rs_shard_bounds(total_elems, shard_stride, dst, dst_start, dst_len);
    if (dst_len <= 0) {
        return;
    }
    const __half* src = local_in + dst_start;
    __half* dst_ptr = get_peer_buf(host_stage, dev_stage, IS_HOST_BUF, dst) +
                      static_cast<int64_t>(rank) * shard_stride;
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * kPushThreads + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * kPushThreads;
    copy_push_wt_fp16(src, dst_ptr, dst_len, tid, stride);
}

template <bool IS_HOST_BUF>
__global__ __launch_bounds__(kPushThreads, 2)
void p2p_push_rs_reduce_kernel(
    PeerBufPtrs8 host_stage,
    void* const* dev_stage,
    const __half* __restrict__ local_in,
    __half* __restrict__ local_out,
    int32_t rank,
    int32_t world_size,
    int64_t total_elems,
    int64_t shard_stride) {
    int64_t my_start = 0, my_len = 0;
    calc_rs_shard_bounds(total_elems, shard_stride, rank, my_start, my_len);
    if (my_len <= 0) {
        return;
    }
    const __half* self_src = local_in + my_start;
    const __half* my_stage = get_peer_buf(host_stage, dev_stage, IS_HOST_BUF, rank);
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * kPushThreads + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * kPushThreads;

    const bool vec_ok = is_aligned_16_dev(self_src) && is_aligned_16_dev(local_out) &&
                        is_aligned_16_dev(my_stage) && ((shard_stride & 7LL) == 0LL);
    const int64_t vec_n = vec_ok ? (my_len >> 3) : 0LL;

    if (vec_n > 0) {
        const uint4* v_self = reinterpret_cast<const uint4*>(self_src);
        const uint4* v_stg = reinterpret_cast<const uint4*>(my_stage);
        uint4* v_out = reinterpret_cast<uint4*>(local_out);
        const int64_t s_u4 = shard_stride >> 3;

        if (world_size == 4) {
            for (int64_t i = tid; i < vec_n; i += stride) {
                const uint4 a0 = (rank == 0) ? v_self[i] : __ldcg(v_stg + 0 * s_u4 + i);
                const uint4 a1 = (rank == 1) ? v_self[i] : __ldcg(v_stg + 1 * s_u4 + i);
                const uint4 a2 = (rank == 2) ? v_self[i] : __ldcg(v_stg + 2 * s_u4 + i);
                const uint4 a3 = (rank == 3) ? v_self[i] : __ldcg(v_stg + 3 * s_u4 + i);
                v_out[i] = balanced_sum4_u4_f32(a0, a1, a2, a3);
            }
        } else if (world_size == 2) {
            for (int64_t i = tid; i < vec_n; i += stride) {
                const uint4 a0 = (rank == 0) ? v_self[i] : __ldcg(v_stg + 0 * s_u4 + i);
                const uint4 a1 = (rank == 1) ? v_self[i] : __ldcg(v_stg + 1 * s_u4 + i);
                v_out[i] = sum2_u4_f32(a0, a1);
            }
        } else if (world_size == 8) {
            for (int64_t i = tid; i < vec_n; i += stride) {
                const uint4 a0 = (rank == 0) ? v_self[i] : __ldcg(v_stg + 0 * s_u4 + i);
                const uint4 a1 = (rank == 1) ? v_self[i] : __ldcg(v_stg + 1 * s_u4 + i);
                const uint4 a2 = (rank == 2) ? v_self[i] : __ldcg(v_stg + 2 * s_u4 + i);
                const uint4 a3 = (rank == 3) ? v_self[i] : __ldcg(v_stg + 3 * s_u4 + i);
                const uint4 a4 = (rank == 4) ? v_self[i] : __ldcg(v_stg + 4 * s_u4 + i);
                const uint4 a5 = (rank == 5) ? v_self[i] : __ldcg(v_stg + 5 * s_u4 + i);
                const uint4 a6 = (rank == 6) ? v_self[i] : __ldcg(v_stg + 6 * s_u4 + i);
                const uint4 a7 = (rank == 7) ? v_self[i] : __ldcg(v_stg + 7 * s_u4 + i);
                v_out[i] = balanced_sum8_u4_f32(a0, a1, a2, a3, a4, a5, a6, a7);
            }
        } else {
            for (int64_t i = tid; i < vec_n; i += stride) {
                float2 s0 = make_float2(0.0f, 0.0f), s1 = make_float2(0.0f, 0.0f);
                float2 s2 = make_float2(0.0f, 0.0f), s3 = make_float2(0.0f, 0.0f);
                for (int32_t p = 0; p < world_size; ++p) {
                    const uint4 v = (p == rank) ? v_self[i] : __ldcg(v_stg + p * s_u4 + i);
                    const float2 f0 = __half22float2(u32_to_half2(v.x));
                    const float2 f1 = __half22float2(u32_to_half2(v.y));
                    const float2 f2 = __half22float2(u32_to_half2(v.z));
                    const float2 f3 = __half22float2(u32_to_half2(v.w));
                    s0.x += f0.x; s0.y += f0.y;
                    s1.x += f1.x; s1.y += f1.y;
                    s2.x += f2.x; s2.y += f2.y;
                    s3.x += f3.x; s3.y += f3.y;
                }
                uint4 res;
                res.x = half2_to_u32(__floats2half2_rn(s0.x, s0.y));
                res.y = half2_to_u32(__floats2half2_rn(s1.x, s1.y));
                res.z = half2_to_u32(__floats2half2_rn(s2.x, s2.y));
                res.w = half2_to_u32(__floats2half2_rn(s3.x, s3.y));
                v_out[i] = res;
            }
        }
    }

    const int64_t tail = vec_n << 3;
    for (int64_t i = tail + tid; i < my_len; i += stride) {
        float acc = 0.0f;
        if (world_size == 4) {
            const float f0 = __half2float((rank == 0) ? self_src[i] : ldcg_half(my_stage + 0 * shard_stride + i));
            const float f1 = __half2float((rank == 1) ? self_src[i] : ldcg_half(my_stage + 1 * shard_stride + i));
            const float f2 = __half2float((rank == 2) ? self_src[i] : ldcg_half(my_stage + 2 * shard_stride + i));
            const float f3 = __half2float((rank == 3) ? self_src[i] : ldcg_half(my_stage + 3 * shard_stride + i));
            acc = (f0 + f1) + (f2 + f3);
        } else if (world_size == 2) {
            const float f0 = __half2float((rank == 0) ? self_src[i] : ldcg_half(my_stage + 0 * shard_stride + i));
            const float f1 = __half2float((rank == 1) ? self_src[i] : ldcg_half(my_stage + 1 * shard_stride + i));
            acc = f0 + f1;
        } else {
            for (int32_t p = 0; p < world_size; ++p) {
                acc += __half2float((p == rank) ? self_src[i] : ldcg_half(my_stage + p * shard_stride + i));
            }
        }
        local_out[i] = __float2half_rn(acc);
    }
}

// =========================================================================
// 2. AllGather4 Kernels (Push Posted-Write + Optional Unpack)
// =========================================================================
template <bool IS_HOST_BUF>
__global__ __launch_bounds__(kPushThreads, 2)
void p2p_push_ag_scatter_kernel(
    PeerBufPtrs8 host_out,
    void* const* dev_out,
    const __half* __restrict__ local_shard_in,
    __half* local_out,
    int32_t rank,
    int32_t world_size,
    int64_t shard_elems) {
    const int32_t step = static_cast<int32_t>(blockIdx.y);
    if (step >= world_size) {
        return;
    }
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * kPushThreads + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * kPushThreads;
    const int64_t shard_off = static_cast<int64_t>(rank) * shard_elems;

    if (step == 0) {
        // Local rank slot: write directly into local_out[rank*shard_elems ..] (and peer_out[rank] if distinct).
        copy_local_fp16(local_shard_in, local_out + shard_off, shard_elems, tid, stride, false);
        __half* my_peer_out = get_peer_buf(host_out, dev_out, IS_HOST_BUF, rank);
        if (my_peer_out != local_out) {
            copy_local_fp16(local_shard_in, my_peer_out + shard_off, shard_elems, tid, stride, false);
        }
        return;
    }
    const int32_t dst = peer_rank_step_i32(rank, step, world_size);
    __half* dst_ptr = get_peer_buf(host_out, dev_out, IS_HOST_BUF, dst) + shard_off;
    copy_push_wt_fp16(local_shard_in, dst_ptr, shard_elems, tid, stride);
}

template <bool IS_HOST_BUF>
__global__ __launch_bounds__(kPushThreads, 2)
void p2p_push_ag_unpack_kernel(
    PeerBufPtrs8 host_out,
    void* const* dev_out,
    __half* __restrict__ local_out,
    int32_t rank,
    int32_t world_size,
    int64_t shard_elems) {
    const int32_t peer = static_cast<int32_t>(blockIdx.y);
    if (peer >= world_size || peer == rank) {
        return;
    }
    const __half* my_peer_out = get_peer_buf(host_out, dev_out, IS_HOST_BUF, rank);
    if (my_peer_out == local_out) {
        return;
    }
    const int64_t off = static_cast<int64_t>(peer) * shard_elems;
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * kPushThreads + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * kPushThreads;
    copy_local_fp16(my_peer_out + off, local_out + off, shard_elems, tid, stride, true);
}

__global__ __launch_bounds__(kPushThreads, 2)
void p2p_copy_single_rank_kernel(
    const __half* __restrict__ src,
    __half* __restrict__ dst,
    int64_t num_elems) {
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * kPushThreads + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * kPushThreads;
    copy_local_fp16(src, dst, num_elems, tid, stride, false);
}

// =========================================================================
// 3. Contract C-202: CE-DMA Pair-P2P Lossless FP16+FP32 Reduce, Copy & DCP2
//    (Strictly 0 B LMEM + 0 B STACK, 0 B SMEM, works on local CE-DMA staging
//     buffers and BAR1 UVA peer pointers alike.)
// =========================================================================
__device__ __forceinline__ float p2p_ex2_f32(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ bool p2p_isfinite_f32(float x) {
    return (__float_as_uint(x) & 0x7f800000u) != 0x7f800000u;
}

template <bool HAS_GATE>
__device__ __forceinline__ uint32_t dcp2_pair_merge_h2_u32(
    uint32_t lu, uint32_t ru, uint32_t gu, float wl, float wr) {
    const float2 a = __half22float2(u32_to_half2(lu));
    const float2 b = __half22float2(u32_to_half2(ru));
    float y0 = fmaf(wl, a.x, wr * b.x);
    float y1 = fmaf(wl, a.y, wr * b.y);
    if constexpr (HAS_GATE) {
        const float2 g = __half22float2(u32_to_half2(gu));
        y0 *= __frcp_rn(1.0f + p2p_ex2_f32(-g.x * 1.4426950408889634f));
        y1 *= __frcp_rn(1.0f + p2p_ex2_f32(-g.y * 1.4426950408889634f));
    }
    return half2_to_u32(__floats2half2_rn(y0, y1));
}

__global__ __launch_bounds__(kPushThreads, 2)
void p2p_pair_reduce_fp16_kernel(
    __half* local_dst,
    const __half* peer_src,
    int64_t count) {
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * kPushThreads + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * kPushThreads;
    const bool vec_ok = is_aligned_16_dev(local_dst) && is_aligned_16_dev(peer_src);
    const int64_t vec_n = vec_ok ? (count >> 3) : 0LL;
    if (vec_n > 0) {
        uint4* dv = reinterpret_cast<uint4*>(local_dst);
        const uint4* sv = reinterpret_cast<const uint4*>(peer_src);
        for (int64_t i = tid; i < vec_n; i += stride) {
            dv[i] = sum2_u4_f32(dv[i], __ldcg(sv + i));
        }
    }
    const int64_t tail = vec_n << 3;
    for (int64_t i = tail + tid; i < count; i += stride) {
        const float a = __half2float(local_dst[i]);
        const float b = __half2float(ldcg_half(peer_src + i));
        local_dst[i] = __float2half_rn(a + b);
    }
}

__global__ __launch_bounds__(kPushThreads, 2)
void p2p_pair_copy_fp16_kernel(
    __half* __restrict__ peer_dst,
    const __half* __restrict__ local_src,
    int64_t count) {
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * kPushThreads + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * kPushThreads;
    copy_push_wt_fp16(local_src, peer_dst, count, tid, stride);
}

template <bool HAS_GATE>
__global__ __launch_bounds__(128, 4)
void dcp2_pair_p2p_lse_fp16_gated_kernel(
    const __half* local_o,
    const float* __restrict__ local_lse,
    const __half* __restrict__ peer_o,
    const float* __restrict__ peer_lse,
    const __half* __restrict__ gate_fp16,
    __half* out_fp16,
    int32_t num_queries,
    int32_t num_q_heads,
    int32_t head_dim,
    int32_t group_offset,
    int32_t out_heads) {
    const uint32_t warp = threadIdx.x >> 5;
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
    const uint32_t out_heads_u = static_cast<uint32_t>(out_heads);
    const uint32_t total_items = static_cast<uint32_t>(num_queries) * out_heads_u;
    const uint32_t linear = blockIdx.x * 4u + warp;
    if (linear >= total_items) {
        return;
    }
    const int32_t row = static_cast<int32_t>(linear / out_heads_u);
    const int32_t h_local = static_cast<int32_t>(linear - static_cast<uint32_t>(row) * out_heads_u);
    const int32_t h_global = group_offset + h_local;

    float wl = 0.0f;
    float wr = 0.0f;
    if (lane == 0) {
        const int64_t lo = (static_cast<int64_t>(row) * num_q_heads + h_global) * 2LL;
        const float m0 = __ldg(local_lse + lo);
        const float s0 = __ldg(local_lse + lo + 1LL);
        const float m1 = __ldcg(peer_lse + lo);
        const float s1 = __ldcg(peer_lse + lo + 1LL);
        const bool v0 = (s0 > 0.0f) && p2p_isfinite_f32(m0) && (m0 > -1.0e30f);
        const bool v1 = (s1 > 0.0f) && p2p_isfinite_f32(m1) && (m1 > -1.0e30f);
        if (v0 && v1) {
            const float mx = fmaxf(m0, m1);
            const float a0 = s0 * p2p_ex2_f32(m0 - mx);
            const float a1 = s1 * p2p_ex2_f32(m1 - mx);
            const float dn = a0 + a1;
            if (dn > 0.0f) {
                const float inv = __frcp_rn(dn);
                wl = a0 * inv;
                wr = a1 * inv;
            }
        } else if (v0) {
            wl = 1.0f;
        } else if (v1) {
            wr = 1.0f;
        }
    }
    wl = __shfl_sync(0xffffffffu, wl, 0);
    wr = __shfl_sync(0xffffffffu, wr, 0);

    const int64_t ib = (static_cast<int64_t>(row) * num_q_heads + h_global) * head_dim;
    const int64_t ob = (static_cast<int64_t>(row) * out_heads + h_local) * head_dim;
    const bool vec8 =
        ((head_dim & 7) == 0) &&
        (((reinterpret_cast<uintptr_t>(local_o + ib) |
           reinterpret_cast<uintptr_t>(peer_o + ib) |
           reinterpret_cast<uintptr_t>(out_fp16 + ob) |
           (HAS_GATE ? reinterpret_cast<uintptr_t>(gate_fp16 + ob) : 0u)) &
          15u) == 0u);
    if (vec8) {
        const uint4* olv = reinterpret_cast<const uint4*>(local_o + ib);
        const uint4* orv = reinterpret_cast<const uint4*>(peer_o + ib);
        const uint4* gv = HAS_GATE ? reinterpret_cast<const uint4*>(gate_fp16 + ob) : nullptr;
        uint4* dv = reinterpret_cast<uint4*>(out_fp16 + ob);
        const int32_t vec_n = head_dim >> 3;
        for (int32_t v = lane; v < vec_n; v += 32) {
            const uint4 a = (wl > 0.0f) ? __ldg(olv + v) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 b = (wr > 0.0f) ? __ldcg(orv + v) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 g = HAS_GATE ? __ldg(gv + v) : make_uint4(0u, 0u, 0u, 0u);
            dv[v] = make_uint4(
                dcp2_pair_merge_h2_u32<HAS_GATE>(a.x, b.x, g.x, wl, wr),
                dcp2_pair_merge_h2_u32<HAS_GATE>(a.y, b.y, g.y, wl, wr),
                dcp2_pair_merge_h2_u32<HAS_GATE>(a.z, b.z, g.z, wl, wr),
                dcp2_pair_merge_h2_u32<HAS_GATE>(a.w, b.w, g.w, wl, wr));
        }
    } else {
        for (int32_t d = lane; d < head_dim; d += 32) {
            float y = fmaf(
                wl,
                (wl > 0.0f) ? __half2float(__ldg(local_o + ib + d)) : 0.0f,
                wr * ((wr > 0.0f) ? __half2float(ldcg_half(peer_o + ib + d)) : 0.0f));
            if constexpr (HAS_GATE) {
                y *= __frcp_rn(
                    1.0f + p2p_ex2_f32(-__half2float(__ldg(gate_fp16 + ob + d)) * 1.4426950408889634f));
            }
            out_fp16[ob + d] = __float2half_rn(y);
        }
    }
}

}  // namespace

// =========================================================================
// Exported C-ABI Entry Points (Contract C-102.4, 100% Lossless FP16+FP32)
// =========================================================================

extern "C" Sm75Status sm75_p2p_push_reducescatter4_fp16(
    void* const* peer_stage_ptrs,
    const void* local_in_fp16,
    void* local_shard_out_fp16,
    uint32_t* const* peer_signal_ptrs,
    uint32_t* local_signal_ptr,
    uint32_t step_seq,
    int32_t rank,
    int32_t world_size,
    int64_t total_elems,
    Sm75Stream stream) {
    if (total_elems < 0 || world_size <= 0 || world_size > kMaxWorld ||
        rank < 0 || rank >= world_size) {
        return SM75_ERR_INVALID_ARG;
    }
    if (total_elems == 0) {
        return SM75_OK;
    }
    if (local_in_fp16 == nullptr || local_shard_out_fp16 == nullptr) {
        return SM75_ERR_INVALID_ARG;
    }

    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    if (world_size == 1) {
        if (local_in_fp16 != local_shard_out_fp16) {
            const unsigned int blocks = calc_grid_blocks((total_elems + 7LL) >> 3);
            p2p_copy_single_rank_kernel<<<blocks, kPushThreads, 0, cu_stream>>>(
                static_cast<const __half*>(local_in_fp16),
                static_cast<__half*>(local_shard_out_fp16),
                total_elems);
            return (cudaGetLastError() == cudaSuccess) ? SM75_OK : SM75_ERR_CUDA;
        }
        return SM75_OK;
    }

    if (peer_stage_ptrs == nullptr || peer_signal_ptrs == nullptr || local_signal_ptr == nullptr) {
        return SM75_ERR_INVALID_ARG;
    }

    const bool is_host_buf = detect_is_host_ptr(peer_stage_ptrs);
    const bool is_host_sig = detect_is_host_ptr(peer_signal_ptrs);
    PeerBufPtrs8 host_stage{};
    PeerSigPtrs8 host_sigs{};
    if (is_host_buf) {
        for (int32_t i = 0; i < world_size; ++i) {
            if (peer_stage_ptrs[i] == nullptr) return SM75_ERR_INVALID_ARG;
            host_stage.p[i] = peer_stage_ptrs[i];
        }
    }
    if (is_host_sig) {
        for (int32_t i = 0; i < world_size; ++i) {
            if (peer_signal_ptrs[i] == nullptr) return SM75_ERR_INVALID_ARG;
            host_sigs.p[i] = peer_signal_ptrs[i];
        }
    }

    const int64_t shard_stride = calc_rs_shard_stride(total_elems, world_size);
    const unsigned int shard_blocks = calc_grid_blocks((shard_stride + 7LL) >> 3);
    const dim3 scatter_grid(shard_blocks, static_cast<unsigned int>(world_size - 1));

    // Monotonic non-zero tags: RS uses {4*k+1 (data_ready), 4*k+2 (read_done)}.
    const uint32_t tag_ready = (step_seq << 2) + 1u;
    const uint32_t tag_done = tag_ready + 1u;

    // 1. Posted-write 16B uint4 scatter of each remote shard.
    if (is_host_buf) {
        p2p_push_rs_scatter_kernel<true><<<scatter_grid, kPushThreads, 0, cu_stream>>>(
            host_stage, nullptr, static_cast<const __half*>(local_in_fp16),
            rank, world_size, total_elems, shard_stride);
    } else {
        p2p_push_rs_scatter_kernel<false><<<scatter_grid, kPushThreads, 0, cu_stream>>>(
            host_stage, peer_stage_ptrs, static_cast<const __half*>(local_in_fp16),
            rank, world_size, total_elems, shard_stride);
    }
    if (cudaGetLastError() != cudaSuccess) {
        return SM75_ERR_CUDA;
    }

    // 2. Release/acquire arrival barrier.
    if (is_host_sig) {
        p2p_push_signal_wait_kernel<true><<<1, 32, 0, cu_stream>>>(
            host_sigs, nullptr, local_signal_ptr, tag_ready, rank, world_size);
    } else {
        p2p_push_signal_wait_kernel<false><<<1, 32, 0, cu_stream>>>(
            host_sigs, peer_signal_ptrs, local_signal_ptr, tag_ready, rank, world_size);
    }
    if (cudaGetLastError() != cudaSuccess) {
        return SM75_ERR_CUDA;
    }

    // 3. 100% lossless balanced FP32 (a+b)+(c+d) local shard reduction.
    if (is_host_buf) {
        p2p_push_rs_reduce_kernel<true><<<shard_blocks, kPushThreads, 0, cu_stream>>>(
            host_stage, nullptr, static_cast<const __half*>(local_in_fp16),
            static_cast<__half*>(local_shard_out_fp16), rank, world_size, total_elems, shard_stride);
    } else {
        p2p_push_rs_reduce_kernel<false><<<shard_blocks, kPushThreads, 0, cu_stream>>>(
            host_stage, peer_stage_ptrs, static_cast<const __half*>(local_in_fp16),
            static_cast<__half*>(local_shard_out_fp16), rank, world_size, total_elems, shard_stride);
    }
    if (cudaGetLastError() != cudaSuccess) {
        return SM75_ERR_CUDA;
    }

    // 4. Completion ack barrier so peers cannot overwrite peer_stage_ptrs before local reduce finishes.
    if (is_host_sig) {
        p2p_push_signal_wait_kernel<true><<<1, 32, 0, cu_stream>>>(
            host_sigs, nullptr, local_signal_ptr, tag_done, rank, world_size);
    } else {
        p2p_push_signal_wait_kernel<false><<<1, 32, 0, cu_stream>>>(
            host_sigs, peer_signal_ptrs, local_signal_ptr, tag_done, rank, world_size);
    }
    return (cudaGetLastError() == cudaSuccess) ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_p2p_push_allgather4_fp16(
    void* const* peer_out_ptrs,
    const void* local_shard_in_fp16,
    void* local_out_fp16,
    uint32_t* const* peer_signal_ptrs,
    uint32_t* local_signal_ptr,
    uint32_t step_seq,
    int32_t rank,
    int32_t world_size,
    int64_t shard_elems,
    Sm75Stream stream) {
    if (shard_elems < 0 || world_size <= 0 || world_size > kMaxWorld ||
        rank < 0 || rank >= world_size) {
        return SM75_ERR_INVALID_ARG;
    }
    if (shard_elems == 0) {
        return SM75_OK;
    }
    if (local_shard_in_fp16 == nullptr || local_out_fp16 == nullptr) {
        return SM75_ERR_INVALID_ARG;
    }

    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    if (world_size == 1) {
        if (local_shard_in_fp16 != local_out_fp16) {
            const unsigned int blocks = calc_grid_blocks((shard_elems + 7LL) >> 3);
            p2p_copy_single_rank_kernel<<<blocks, kPushThreads, 0, cu_stream>>>(
                static_cast<const __half*>(local_shard_in_fp16),
                static_cast<__half*>(local_out_fp16),
                shard_elems);
            return (cudaGetLastError() == cudaSuccess) ? SM75_OK : SM75_ERR_CUDA;
        }
        return SM75_OK;
    }

    if (peer_out_ptrs == nullptr || peer_signal_ptrs == nullptr || local_signal_ptr == nullptr) {
        return SM75_ERR_INVALID_ARG;
    }

    const bool is_host_buf = detect_is_host_ptr(peer_out_ptrs);
    const bool is_host_sig = detect_is_host_ptr(peer_signal_ptrs);
    PeerBufPtrs8 host_out{};
    PeerSigPtrs8 host_sigs{};
    if (is_host_buf) {
        for (int32_t i = 0; i < world_size; ++i) {
            if (peer_out_ptrs[i] == nullptr) return SM75_ERR_INVALID_ARG;
            host_out.p[i] = peer_out_ptrs[i];
        }
    }
    if (is_host_sig) {
        for (int32_t i = 0; i < world_size; ++i) {
            if (peer_signal_ptrs[i] == nullptr) return SM75_ERR_INVALID_ARG;
            host_sigs.p[i] = peer_signal_ptrs[i];
        }
    }

    const unsigned int shard_blocks = calc_grid_blocks((shard_elems + 7LL) >> 3);
    const dim3 ag_grid(shard_blocks, static_cast<unsigned int>(world_size));

    // Monotonic non-zero tags: AG uses {4*k+3 (data_ready), 4*k+4 (done)}.
    const uint32_t tag_ready = (step_seq << 2) + 3u;
    uint32_t tag_done = tag_ready + 1u;
    if (tag_done == 0u) {
        tag_done = 2u;
    }

    // 1. Posted-write 16B uint4 broadcast of local shard to every peer's rank slot.
    if (is_host_buf) {
        p2p_push_ag_scatter_kernel<true><<<ag_grid, kPushThreads, 0, cu_stream>>>(
            host_out, nullptr, static_cast<const __half*>(local_shard_in_fp16),
            static_cast<__half*>(local_out_fp16), rank, world_size, shard_elems);
    } else {
        p2p_push_ag_scatter_kernel<false><<<ag_grid, kPushThreads, 0, cu_stream>>>(
            host_out, peer_out_ptrs, static_cast<const __half*>(local_shard_in_fp16),
            static_cast<__half*>(local_out_fp16), rank, world_size, shard_elems);
    }
    if (cudaGetLastError() != cudaSuccess) {
        return SM75_ERR_CUDA;
    }

    // 2. Release/acquire arrival barrier.
    if (is_host_sig) {
        p2p_push_signal_wait_kernel<true><<<1, 32, 0, cu_stream>>>(
            host_sigs, nullptr, local_signal_ptr, tag_ready, rank, world_size);
    } else {
        p2p_push_signal_wait_kernel<false><<<1, 32, 0, cu_stream>>>(
            host_sigs, peer_signal_ptrs, local_signal_ptr, tag_ready, rank, world_size);
    }
    if (cudaGetLastError() != cudaSuccess) {
        return SM75_ERR_CUDA;
    }

    // 3. Unpack peer shards from peer_out_ptrs[rank] into local_out_fp16 if distinct.
    const bool need_unpack = !is_host_buf || (host_out.p[rank] != local_out_fp16);
    if (need_unpack) {
        if (is_host_buf) {
            p2p_push_ag_unpack_kernel<true><<<ag_grid, kPushThreads, 0, cu_stream>>>(
                host_out, nullptr, static_cast<__half*>(local_out_fp16), rank, world_size, shard_elems);
        } else {
            p2p_push_ag_unpack_kernel<false><<<ag_grid, kPushThreads, 0, cu_stream>>>(
                host_out, peer_out_ptrs, static_cast<__half*>(local_out_fp16), rank, world_size, shard_elems);
        }
        if (cudaGetLastError() != cudaSuccess) {
            return SM75_ERR_CUDA;
        }
    }

    // 4. Completion barrier guarantees all peers finished reading peer_out_ptrs before reuse.
    if (is_host_sig) {
        p2p_push_signal_wait_kernel<true><<<1, 32, 0, cu_stream>>>(
            host_sigs, nullptr, local_signal_ptr, tag_done, rank, world_size);
    } else {
        p2p_push_signal_wait_kernel<false><<<1, 32, 0, cu_stream>>>(
            host_sigs, peer_signal_ptrs, local_signal_ptr, tag_done, rank, world_size);
    }
    return (cudaGetLastError() == cudaSuccess) ? SM75_OK : SM75_ERR_CUDA;
}

// =========================================================================
// Exported C-ABI Entry Points (Contract C-202, 100% Lossless FP16+FP32)
// =========================================================================

extern "C" Sm75Status sm75_p2p_pair_reduce_fp16(
    void* local_dst_fp16,
    const void* peer_src_fp16,
    int64_t count,
    Sm75Stream stream) {
    if (count < 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (count == 0) {
        return SM75_OK;
    }
    if (local_dst_fp16 == nullptr || peer_src_fp16 == nullptr) {
        return SM75_ERR_INVALID_ARG;
    }
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    const unsigned int blocks = calc_grid_blocks((count + 7LL) >> 3);
    p2p_pair_reduce_fp16_kernel<<<blocks, kPushThreads, 0, cu_stream>>>(
        static_cast<__half*>(local_dst_fp16),
        static_cast<const __half*>(peer_src_fp16),
        count);
    return (cudaGetLastError() == cudaSuccess) ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_p2p_pair_copy_fp16(
    void* peer_dst_fp16,
    const void* local_src_fp16,
    int64_t count,
    Sm75Stream stream) {
    if (count < 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (count == 0) {
        return SM75_OK;
    }
    if (peer_dst_fp16 == nullptr || local_src_fp16 == nullptr) {
        return SM75_ERR_INVALID_ARG;
    }
    if (peer_dst_fp16 == local_src_fp16) {
        return SM75_OK;
    }
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    const unsigned int blocks = calc_grid_blocks((count + 7LL) >> 3);
    p2p_pair_copy_fp16_kernel<<<blocks, kPushThreads, 0, cu_stream>>>(
        static_cast<__half*>(peer_dst_fp16),
        static_cast<const __half*>(local_src_fp16),
        count);
    return (cudaGetLastError() == cudaSuccess) ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_dcp2_pair_p2p_lse_fp16_gated(
    const void* local_o_fp16,
    const float* local_lse_f32_2,
    const void* peer_o_fp16,
    const float* peer_lse_f32_2,
    const void* gate_fp16,
    void* out_fp16,
    int32_t num_queries,
    int32_t num_q_heads,
    int32_t head_dim,
    int32_t group_offset,
    int32_t group_count,
    Sm75Stream stream) {
    if (num_queries < 0 || num_q_heads <= 0 || head_dim <= 0 || group_offset < 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (num_queries == 0) {
        return SM75_OK;
    }
    if (local_o_fp16 == nullptr || local_lse_f32_2 == nullptr ||
        peer_o_fp16 == nullptr || peer_lse_f32_2 == nullptr ||
        out_fp16 == nullptr) {
        return SM75_ERR_INVALID_ARG;
    }
    if (group_offset >= num_q_heads) {
        return SM75_ERR_INVALID_ARG;
    }
    const int32_t out_heads = (group_count > 0) ? group_count : (num_q_heads - group_offset);
    if (out_heads <= 0 || group_offset + out_heads > num_q_heads) {
        return SM75_ERR_INVALID_ARG;
    }
    const int64_t total_items = static_cast<int64_t>(num_queries) * out_heads;
    if (total_items > 0x7fffffffLL) {
        return SM75_ERR_INVALID_ARG;
    }
    const unsigned int blocks = static_cast<unsigned int>((total_items + 3LL) / 4LL);
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    if (gate_fp16 != nullptr) {
        dcp2_pair_p2p_lse_fp16_gated_kernel<true><<<blocks, 128, 0, cu_stream>>>(
            static_cast<const __half*>(local_o_fp16),
            local_lse_f32_2,
            static_cast<const __half*>(peer_o_fp16),
            peer_lse_f32_2,
            static_cast<const __half*>(gate_fp16),
            static_cast<__half*>(out_fp16),
            num_queries,
            num_q_heads,
            head_dim,
            group_offset,
            out_heads);
    } else {
        dcp2_pair_p2p_lse_fp16_gated_kernel<false><<<blocks, 128, 0, cu_stream>>>(
            static_cast<const __half*>(local_o_fp16),
            local_lse_f32_2,
            static_cast<const __half*>(peer_o_fp16),
            peer_lse_f32_2,
            nullptr,
            static_cast<__half*>(out_fp16),
            num_queries,
            num_q_heads,
            head_dim,
            group_offset,
            out_heads);
    }
    return (cudaGetLastError() == cudaSuccess) ? SM75_OK : SM75_ERR_CUDA;
}
