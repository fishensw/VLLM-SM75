// SPDX-License-Identifier: Apache-2.0
// Pure C-ABI SM75 Lock-Free Direct UVA P2P FP16 AllReduce (+ optional fused Residual + RMSNorm).
// ZERO NCCL, ZERO PyTorch / Python deps, ZERO CPU syncs (100% CUDA Graph replay safe),
// and strictly LOCAL == 0 B.
//
// Protocol (3 lightweight launches per AllReduce, double-buffered via *epoch & 1):
//   1. p2p_push_kernel:
//        Reads next_epoch = epoch[0] + 1, parity = next_epoch & 1.
//        Pushes local_input to peer_buf_ptrs[rank ^ step] at slot (parity, rank)
//        in XOR/PIX-first order (minimizes Switchtec 4052 / PCIe ingress congestion).
//   2. p2p_barrier_advance_kernel (1 block x 32 threads):
//        Issues __threadfence_system(), signals all peers via st.global.release.sys.u32,
//        waits on local_flags[parity, 0..world-1] via ld.global.acquire.sys.u32,
//        then advances epoch[0] = next_epoch (infinite CUDA Graph capture replay!).
//   3. p2p_reduce[_rmsnorm]_kernel:
//        Reads cur_epoch = epoch[0], parity = cur_epoch & 1.
//        Reduces all world_size local staging slices in FP32 -> FP16 output,
//        optionally fusing residual += reduced; output = rmsnorm(residual) * rmsnorm_weight.

#include "sm75_aot.h"
#include "dcp_direct_common.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

using sm75_rt::direct_dcp::sm75_epoch64_to_u32_nonzero;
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

__host__ __forceinline__ bool is_aligned_16(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u;
}

__device__ __forceinline__ bool is_aligned_16_dev(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u;
}

__device__ __forceinline__ __half ldcg_half(const __half* ptr) {
    __half_raw raw;
    raw.x = __ldcg(reinterpret_cast<const unsigned short*>(ptr));
    return __half(raw);
}

// Fixed double-buffer slot stride stored in immutable `epoch_ptr[1]` (FP16 elements per rank slot).
// Bit 63 (`kP2pPerTokCapBit`) signals the extended per-token arena (P1-03: 64 tokens):
//   - `epoch` has 67 u64 entries: `[0]=legacy, [1]=cap|bit63, [2..66)=per-tok 0..63, [66]=f32_scales`
//   - `local_flags` has `(2 + 2 * 65) * world_size` u32 entries:
//       legacy `[0 .. 2*ws)` and disjoint per-tok/scales `[2*ws .. 132*ws)`
//   - `local_staging` has trailing disjoint per-tok/scales arena:
//       `[2*ws*legacy_cap .. 2*ws*(legacy_cap + 131136))` FP16 (64*2048 tokens + 64 FP16 scales tail).
// Lower bits are masked down to a multiple of 8 FP16 (16 B = 4 FP32) so every parity half and rank
// slot stays 16B aligned. Falls back cleanly to `min_elems` for legacy callers with `epoch_ptr[1]==0`.
constexpr uint64_t kP2pPerTokCapBit = (1ULL << 63);
constexpr uint64_t kP2pCapMask = ((1ULL << 62) - 1ULL) & ~7ULL;
constexpr int64_t kPerTokMaxTokens = 64LL;
constexpr int32_t kPerTokHiddenSize = 2048;
constexpr int32_t kPerTokHiddenVec8 = kPerTokHiddenSize >> 3;  // 256 == kArThreads
constexpr int64_t kPerTokScaleReserveFp16 = 64LL;
constexpr int64_t kPerTokArenaSlotFp16 =
    kPerTokMaxTokens * static_cast<int64_t>(kPerTokHiddenSize) + kPerTokScaleReserveFp16;  // 131136
constexpr int64_t kPerTokArenaSlotVec8 = kPerTokArenaSlotFp16 >> 3;  // 16392
constexpr int32_t kPerTokScaleFlagSlot = static_cast<int32_t>(kPerTokMaxTokens);  // slot 64 = f32_scales
constexpr int32_t kPerTokFlagSlots = kPerTokScaleFlagSlot + 1;  // 65: slots 0..63 per-token CTAs, slot 64 f32_scales
constexpr int32_t kPerTokScaleEpochSlot = 2 + kPerTokScaleFlagSlot;  // epoch[66] = f32_scales (67 u64 total)

__device__ __forceinline__ int64_t p2p_fp16_slot_stride(
    const uint64_t* __restrict__ epoch_ptr,
    int64_t min_elems) {
    const uint64_t cap_fp16 = (epoch_ptr != nullptr) ? (epoch_ptr[1] & kP2pCapMask) : 0ULL;
    return (cap_fp16 >= static_cast<uint64_t>(min_elems))
               ? static_cast<int64_t>(cap_fp16)
               : min_elems;
}

__device__ __forceinline__ int64_t p2p_fp32_slot_stride(
    const uint64_t* __restrict__ epoch_ptr,
    int64_t min_elems) {
    const uint64_t cap_fp16 = (epoch_ptr != nullptr) ? (epoch_ptr[1] & kP2pCapMask) : 0ULL;
    const uint64_t cap_fp32 = (cap_fp16 >> 1) & ~3ULL;
    return (cap_fp32 >= static_cast<uint64_t>(min_elems))
               ? static_cast<int64_t>(cap_fp32)
               : min_elems;
}

__device__ __forceinline__ bool p2p_has_per_tok_arena(const uint64_t* __restrict__ epoch_ptr) {
    if (epoch_ptr == nullptr) {
        return false;
    }
    const uint64_t raw1 = epoch_ptr[1];
    return ((raw1 & kP2pPerTokCapBit) != 0ULL) &&
           ((raw1 & kP2pCapMask) >= static_cast<uint64_t>(kPerTokArenaSlotFp16));
}

struct HierSlice {
    int64_t start;
    int64_t len;
};

__host__ __device__ __forceinline__ int64_t hier_slice_stride(int64_t elems, int32_t pix) {
    const int64_t base = (elems + pix - 1) / pix;
    return (base + 7LL) & ~7LL;
}

__host__ __device__ __forceinline__ HierSlice hier_slice_bounds(
    int64_t elems,
    int64_t slice_stride,
    int32_t lane) {
    const int64_t s = static_cast<int64_t>(lane) * slice_stride;
    const int64_t start = (s < elems) ? s : elems;
    const int64_t e = start + slice_stride;
    const int64_t end = (e < elems) ? e : elems;
    return HierSlice{start, end - start};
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

// =========================================================================
// Stage 1: Direct UVA P2P Push to all peers in XOR (PIX-first) order
// =========================================================================
__global__ __launch_bounds__(kArThreads)
void p2p_push_fp16_kernel(
    const __half* __restrict__ local_input,
    const uint64_t* __restrict__ peer_buf_ptrs,
    __half* __restrict__ local_staging,
    const uint64_t* __restrict__ epoch_ptr,
    int64_t elems,
    int32_t world_size,
    int32_t rank) {
    const int32_t step = static_cast<int32_t>(blockIdx.y);
    if (step >= world_size) {
        return;
    }
    const int32_t dst_rank = rank ^ step;
    const uint32_t next_epoch = sm75_next_epoch_nonzero(static_cast<uint32_t>(epoch_ptr[0]));
    const int64_t parity = static_cast<int64_t>(next_epoch & 1u);
    const int64_t slot_stride = p2p_fp16_slot_stride(epoch_ptr, elems);
    const int64_t slot_offset = (parity * world_size + rank) * slot_stride;

    __half* dst_base = (dst_rank == rank)
                           ? local_staging
                           : reinterpret_cast<__half*>(static_cast<uintptr_t>(peer_buf_ptrs[dst_rank]));
    __half* dst = dst_base + slot_offset;

    const int64_t tid = static_cast<int64_t>(blockIdx.x) * kArThreads + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * kArThreads;

    const bool can_vec8 = ((elems & 7LL) == 0LL) &&
                          ((reinterpret_cast<uintptr_t>(local_input) & 15u) == 0u) &&
                          ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u);
    if (can_vec8) {
        const int64_t vec_n = elems >> 3;
        const uint4* src_v = reinterpret_cast<const uint4*>(local_input);
        uint4* dst_v = reinterpret_cast<uint4*>(dst);
        for (int64_t i = tid; i < vec_n; i += stride) {
            dst_v[i] = src_v[i];
        }
    } else {
        for (int64_t i = tid; i < elems; i += stride) {
            dst[i] = local_input[i];
        }
    }
}

// =========================================================================
// Stage 2: System-scope release/acquire P2P barrier + device epoch advance
// =========================================================================
__global__ __launch_bounds__(32)
void p2p_barrier_advance_kernel(
    const uint64_t* __restrict__ peer_flag_ptrs,
    uint32_t* __restrict__ local_flags,
    uint64_t* __restrict__ epoch_ptr,
    int32_t world_size,
    int32_t rank) {
    const int32_t lane = static_cast<int32_t>(threadIdx.x);
    const uint32_t next_epoch = sm75_next_epoch_nonzero(static_cast<uint32_t>(epoch_ptr[0]));
    const int32_t parity = static_cast<int32_t>(next_epoch & 1u);

    // Ensure all Stage 1 P2P writes are globally visible across PCIe/Switchtec.
    __threadfence_system();

    // Signal all peers (including self for flag consistency).
    if (lane < world_size) {
        const int32_t peer = rank ^ lane;
        uint32_t* dst_flags = (peer == rank)
                                  ? local_flags
                                  : reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(peer_flag_ptrs[peer]));
        store_release_system(dst_flags + parity * world_size + rank, next_epoch);
    }
    __syncwarp();

    // Wait for all peers' Stage 1 pushes to arrive in our local_staging.
    if (lane < world_size) {
        const int32_t src_rank = rank ^ lane;
        if (src_rank != rank) {
            if (!wait_for_epoch(local_flags + parity * world_size + src_rank, next_epoch)) {
                asm volatile("trap;");
            }
        }
    }

    __syncwarp();
    if (lane == 0) {
        epoch_ptr[0] = static_cast<uint64_t>(next_epoch);
    }
}

// =========================================================================
// Stage 3a: Pure FP16 AllReduce (rmsnorm_weight == nullptr)
// =========================================================================
__global__ __launch_bounds__(kArThreads)
void p2p_reduce_pure_vec8_kernel(
    const __half* __restrict__ local_staging,
    const uint64_t* __restrict__ epoch_ptr,
    __half* __restrict__ output,
    int64_t elems,
    int32_t world_size) {
    const uint64_t cur_epoch = epoch_ptr[0];
    const int64_t parity = static_cast<int64_t>(cur_epoch & 1ULL);
    const int64_t vec_n = elems >> 3;
    const int64_t slot_stride = p2p_fp16_slot_stride(epoch_ptr, elems);
    const int64_t slot_stride_v = slot_stride >> 3;
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * kArThreads + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * kArThreads;

    const uint4* staging_v = reinterpret_cast<const uint4*>(
        local_staging + parity * world_size * slot_stride);
    uint4* out_v = reinterpret_cast<uint4*>(output);

    for (int64_t i = tid; i < vec_n; i += stride) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
        for (int32_t p = 0; p < world_size; ++p) {
            const uint4 raw = __ldcg(staging_v + static_cast<int64_t>(p) * slot_stride_v + i);
            const float2 f0 = __half22float2(u32_to_half2(raw.x));
            const float2 f1 = __half22float2(u32_to_half2(raw.y));
            const float2 f2 = __half22float2(u32_to_half2(raw.z));
            const float2 f3 = __half22float2(u32_to_half2(raw.w));
            a0 += f0.x;
            a1 += f0.y;
            a2 += f1.x;
            a3 += f1.y;
            a4 += f2.x;
            a5 += f2.y;
            a6 += f3.x;
            a7 += f3.y;
        }
        uint4 res;
        res.x = half2_to_u32(__float22half2_rn(make_float2(a0, a1)));
        res.y = half2_to_u32(__float22half2_rn(make_float2(a2, a3)));
        res.z = half2_to_u32(__float22half2_rn(make_float2(a4, a5)));
        res.w = half2_to_u32(__float22half2_rn(make_float2(a6, a7)));
        out_v[i] = res;
    }
}

__global__ __launch_bounds__(kArThreads)
void p2p_reduce_pure_scalar_kernel(
    const __half* __restrict__ local_staging,
    const uint64_t* __restrict__ epoch_ptr,
    __half* __restrict__ output,
    int64_t elems,
    int32_t world_size) {
    const uint64_t cur_epoch = epoch_ptr[0];
    const int64_t parity = static_cast<int64_t>(cur_epoch & 1ULL);
    const int64_t slot_stride = p2p_fp16_slot_stride(epoch_ptr, elems);
    const __half* base = local_staging + parity * world_size * slot_stride;

    const int64_t tid = static_cast<int64_t>(blockIdx.x) * kArThreads + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * kArThreads;

    for (int64_t i = tid; i < elems; i += stride) {
        float acc = 0.0f;
        for (int32_t p = 0; p < world_size; ++p) {
            acc += __half2float(ldcg_half(base + static_cast<int64_t>(p) * slot_stride + i));
        }
        output[i] = __float2half_rn(acc);
    }
}

// =========================================================================
// Stage 3b: Fused FP16 AllReduce + Residual Add + RMSNorm
//           residual += reduced; out = rmsnorm(residual) * rmsnorm_weight
// =========================================================================
__global__ __launch_bounds__(kArThreads)
void p2p_reduce_residual_rmsnorm_vec8_singlepass_kernel(
    const uint4* __restrict__ local_staging,
    const uint64_t* __restrict__ epoch_ptr,
    uint4* local_residual,
    const uint4* __restrict__ rmsnorm_weight,
    uint4* output,
    int64_t num_tokens,
    int32_t hidden_size,
    int32_t world_size,
    float eps) {
    __shared__ float s_warps[kArWarps];
    __shared__ float s_rrms;

    const int64_t t = static_cast<int64_t>(blockIdx.x);
    if (t >= num_tokens) {
        return;
    }

    const int32_t tid = threadIdx.x;
    const int32_t hidden_vec8 = hidden_size >> 3;
    const int64_t elems = num_tokens * static_cast<int64_t>(hidden_size);
    const int64_t slot_stride_v = p2p_fp16_slot_stride(epoch_ptr, elems) >> 3;
    const uint64_t cur_epoch = epoch_ptr[0];
    const int64_t parity = static_cast<int64_t>(cur_epoch & 1ULL);
    const bool active = (tid < hidden_vec8);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    float sq = 0.0f;

    if (active) {
        const uint4* stage_base = local_staging + parity * world_size * slot_stride_v + t * hidden_vec8;
        for (int32_t p = 0; p < world_size; ++p) {
            const uint4 raw = __ldcg(stage_base + static_cast<int64_t>(p) * slot_stride_v + tid);
            const float2 f0 = __half22float2(u32_to_half2(raw.x));
            const float2 f1 = __half22float2(u32_to_half2(raw.y));
            const float2 f2 = __half22float2(u32_to_half2(raw.z));
            const float2 f3 = __half22float2(u32_to_half2(raw.w));
            a0 += f0.x;
            a1 += f0.y;
            a2 += f1.x;
            a3 += f1.y;
            a4 += f2.x;
            a5 += f2.y;
            a6 += f3.x;
            a7 += f3.y;
        }
        if (local_residual != nullptr) {
            const uint4 rraw = local_residual[t * hidden_vec8 + tid];
            const float2 r0 = __half22float2(u32_to_half2(rraw.x));
            const float2 r1 = __half22float2(u32_to_half2(rraw.y));
            const float2 r2 = __half22float2(u32_to_half2(rraw.z));
            const float2 r3 = __half22float2(u32_to_half2(rraw.w));
            a0 += r0.x;
            a1 += r0.y;
            a2 += r1.x;
            a3 += r1.y;
            a4 += r2.x;
            a5 += r2.y;
            a6 += r3.x;
            a7 += r3.y;

            uint4 rnew;
            rnew.x = half2_to_u32(__float22half2_rn(make_float2(a0, a1)));
            rnew.y = half2_to_u32(__float22half2_rn(make_float2(a2, a3)));
            rnew.z = half2_to_u32(__float22half2_rn(make_float2(a4, a5)));
            rnew.w = half2_to_u32(__float22half2_rn(make_float2(a6, a7)));
            local_residual[t * hidden_vec8 + tid] = rnew;
        }
        sq = a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3 +
             a4 * a4 + a5 * a5 + a6 * a6 + a7 * a7;
    }

    const float total_sq = block_reduce_sum(sq, s_warps);
    if (tid == 0) {
        s_rrms = rsqrtf(total_sq / static_cast<float>(hidden_size) + eps);
    }
    __syncthreads();

    if (active) {
        const float rrms = s_rrms;
        const uint4 wraw = rmsnorm_weight[tid];
        const float2 w0 = __half22float2(u32_to_half2(wraw.x));
        const float2 w1 = __half22float2(u32_to_half2(wraw.y));
        const float2 w2 = __half22float2(u32_to_half2(wraw.z));
        const float2 w3 = __half22float2(u32_to_half2(wraw.w));

        uint4 out_v;
        out_v.x = half2_to_u32(__float22half2_rn(make_float2(a0 * rrms * w0.x, a1 * rrms * w0.y)));
        out_v.y = half2_to_u32(__float22half2_rn(make_float2(a2 * rrms * w1.x, a3 * rrms * w1.y)));
        out_v.z = half2_to_u32(__float22half2_rn(make_float2(a4 * rrms * w2.x, a5 * rrms * w2.y)));
        out_v.w = half2_to_u32(__float22half2_rn(make_float2(a6 * rrms * w3.x, a7 * rrms * w3.y)));
        output[t * hidden_vec8 + tid] = out_v;
    }
}

// Stage 3b (vec8 2-pass for hidden_size > 2048, hidden_size % 8 == 0, e.g. Qwen3.8 H=5120).
__global__ __launch_bounds__(kArThreads)
void p2p_reduce_residual_rmsnorm_vec8_twopass_kernel(
    const uint4* __restrict__ local_staging,
    const uint64_t* __restrict__ epoch_ptr,
    uint4* local_residual,
    const uint4* __restrict__ rmsnorm_weight,
    uint4* output,
    int64_t num_tokens,
    int32_t hidden_size,
    int32_t world_size,
    float eps) {
    __shared__ float s_warps[kArWarps];
    __shared__ float s_rrms;

    const int64_t t = static_cast<int64_t>(blockIdx.x);
    if (t >= num_tokens) {
        return;
    }

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t hidden_vec8 = hidden_size >> 3;
    const int64_t elems = num_tokens * static_cast<int64_t>(hidden_size);
    const int64_t slot_stride_v = p2p_fp16_slot_stride(epoch_ptr, elems) >> 3;
    const uint64_t cur_epoch = epoch_ptr[0];
    const int64_t parity = static_cast<int64_t>(cur_epoch & 1ULL);
    const uint4* stage_base =
        local_staging + parity * static_cast<int64_t>(world_size) * slot_stride_v + t * hidden_vec8;
    uint4* res_row = (local_residual != nullptr) ? (local_residual + t * hidden_vec8) : nullptr;
    uint4* out_row = output + t * hidden_vec8;

    float sq_sum = 0.0f;
    for (int32_t v = tid; v < hidden_vec8; v += kArThreads) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
        for (int32_t p = 0; p < world_size; ++p) {
            const uint4 raw = __ldcg(stage_base + static_cast<int64_t>(p) * slot_stride_v + v);
            const float2 f0 = __half22float2(u32_to_half2(raw.x));
            const float2 f1 = __half22float2(u32_to_half2(raw.y));
            const float2 f2 = __half22float2(u32_to_half2(raw.z));
            const float2 f3 = __half22float2(u32_to_half2(raw.w));
            a0 += f0.x;
            a1 += f0.y;
            a2 += f1.x;
            a3 += f1.y;
            a4 += f2.x;
            a5 += f2.y;
            a6 += f3.x;
            a7 += f3.y;
        }
        if (res_row != nullptr) {
            const uint4 rraw = res_row[v];
            const float2 r0 = __half22float2(u32_to_half2(rraw.x));
            const float2 r1 = __half22float2(u32_to_half2(rraw.y));
            const float2 r2 = __half22float2(u32_to_half2(rraw.z));
            const float2 r3 = __half22float2(u32_to_half2(rraw.w));
            a0 += r0.x;
            a1 += r0.y;
            a2 += r1.x;
            a3 += r1.y;
            a4 += r2.x;
            a5 += r2.y;
            a6 += r3.x;
            a7 += r3.y;
        }
        uint4 packed;
        packed.x = half2_to_u32(__float22half2_rn(make_float2(a0, a1)));
        packed.y = half2_to_u32(__float22half2_rn(make_float2(a2, a3)));
        packed.z = half2_to_u32(__float22half2_rn(make_float2(a4, a5)));
        packed.w = half2_to_u32(__float22half2_rn(make_float2(a6, a7)));
        if (res_row != nullptr) {
            res_row[v] = packed;
        } else {
            out_row[v] = packed;
        }
        sq_sum += a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3 +
                  a4 * a4 + a5 * a5 + a6 * a6 + a7 * a7;
    }

    const float total_sq = block_reduce_sum(sq_sum, s_warps);
    if (tid == 0) {
        s_rrms = rsqrtf(total_sq / static_cast<float>(hidden_size) + eps);
    }
    __syncthreads();

    const float rrms = s_rrms;
    const uint4* norm_src = (res_row != nullptr) ? res_row : out_row;
    for (int32_t v = tid; v < hidden_vec8; v += kArThreads) {
        const uint4 vraw = norm_src[v];
        const uint4 wraw = rmsnorm_weight[v];
        const float2 f0 = __half22float2(u32_to_half2(vraw.x));
        const float2 f1 = __half22float2(u32_to_half2(vraw.y));
        const float2 f2 = __half22float2(u32_to_half2(vraw.z));
        const float2 f3 = __half22float2(u32_to_half2(vraw.w));
        const float2 w0 = __half22float2(u32_to_half2(wraw.x));
        const float2 w1 = __half22float2(u32_to_half2(wraw.y));
        const float2 w2 = __half22float2(u32_to_half2(wraw.z));
        const float2 w3 = __half22float2(u32_to_half2(wraw.w));

        uint4 out_v;
        out_v.x = half2_to_u32(__float22half2_rn(make_float2(f0.x * rrms * w0.x, f0.y * rrms * w0.y)));
        out_v.y = half2_to_u32(__float22half2_rn(make_float2(f1.x * rrms * w1.x, f1.y * rrms * w1.y)));
        out_v.z = half2_to_u32(__float22half2_rn(make_float2(f2.x * rrms * w2.x, f2.y * rrms * w2.y)));
        out_v.w = half2_to_u32(__float22half2_rn(make_float2(f3.x * rrms * w3.x, f3.y * rrms * w3.y)));
        out_row[v] = out_v;
    }
}

__global__ __launch_bounds__(kArThreads)
void p2p_reduce_residual_rmsnorm_kernel(
    const __half* __restrict__ local_staging,
    const uint64_t* __restrict__ epoch_ptr,
    __half* local_residual,
    const __half* __restrict__ rmsnorm_weight,
    __half* output,
    int64_t num_tokens,
    int32_t hidden_size,
    int32_t world_size,
    float eps) {
    __shared__ float s_warps[kArWarps];
    __shared__ float s_rrms;

    const int64_t t = static_cast<int64_t>(blockIdx.x);
    if (t >= num_tokens) {
        return;
    }

    const int tid = threadIdx.x;
    const int64_t elems = num_tokens * static_cast<int64_t>(hidden_size);
    const int64_t slot_stride = p2p_fp16_slot_stride(epoch_ptr, elems);
    const uint64_t cur_epoch = epoch_ptr[0];
    const int64_t parity = static_cast<int64_t>(cur_epoch & 1ULL);
    const __half* stage_base = local_staging + parity * world_size * slot_stride + t * hidden_size;
    __half* res_row = (local_residual != nullptr) ? (local_residual + t * hidden_size) : nullptr;
    __half* out_row = output + t * hidden_size;

    // Pass 1: FP32 AllReduce across ranks + optional residual update + variance sum.
    float sq_sum = 0.0f;
    for (int32_t h = tid; h < hidden_size; h += kArThreads) {
        float acc = 0.0f;
        for (int32_t p = 0; p < world_size; ++p) {
            acc += __half2float(ldcg_half(stage_base + static_cast<int64_t>(p) * slot_stride + h));
        }
        float val = acc;
        if (res_row != nullptr) {
            val += __half2float(res_row[h]);
            res_row[h] = __float2half_rn(val);
        } else {
            out_row[h] = __float2half_rn(val);
        }
        sq_sum += val * val;
    }

    const float total_sq = block_reduce_sum(sq_sum, s_warps);
    if (tid == 0) {
        s_rrms = rsqrtf(total_sq / static_cast<float>(hidden_size) + eps);
    }
    __syncthreads();

    // Pass 2: normalize and scale by rmsnorm_weight.
    const float rrms = s_rrms;
    const __half* norm_src = (res_row != nullptr) ? res_row : out_row;
    for (int32_t h = tid; h < hidden_size; h += kArThreads) {
        const float v = __half2float(norm_src[h]);
        const float w = __half2float(rmsnorm_weight[h]);
        out_row[h] = __float2half_rn(v * rrms * w);
    }
}

// Single-GPU (world_size == 1) fallback with optional fused residual + RMSNorm.
__global__ __launch_bounds__(kArThreads)
void p2p_single_rank_copy_kernel(
    const __half* __restrict__ local_input,
    __half* __restrict__ output,
    int64_t elems) {
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * kArThreads + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * kArThreads;
    for (int64_t i = tid; i < elems; i += stride) {
        output[i] = local_input[i];
    }
}

__global__ __launch_bounds__(kArThreads)
void p2p_single_rank_residual_rmsnorm_kernel(
    const __half* local_input,
    __half* local_residual,
    const __half* __restrict__ rmsnorm_weight,
    __half* output,
    int64_t num_tokens,
    int32_t hidden_size,
    float eps) {
    __shared__ float s_warps[kArWarps];
    __shared__ float s_rrms;

    const int64_t t = static_cast<int64_t>(blockIdx.x);
    if (t >= num_tokens) {
        return;
    }

    const int tid = threadIdx.x;
    const __half* in_row = local_input + t * hidden_size;
    __half* res_row = (local_residual != nullptr) ? (local_residual + t * hidden_size) : nullptr;
    __half* out_row = output + t * hidden_size;

    float sq_sum = 0.0f;
    for (int32_t h = tid; h < hidden_size; h += kArThreads) {
        float val = __half2float(in_row[h]);
        if (res_row != nullptr) {
            val += __half2float(res_row[h]);
            res_row[h] = __float2half_rn(val);
        } else {
            out_row[h] = __float2half_rn(val);
        }
        sq_sum += val * val;
    }

    const float total_sq = block_reduce_sum(sq_sum, s_warps);
    if (tid == 0) {
        s_rrms = rsqrtf(total_sq / static_cast<float>(hidden_size) + eps);
    }
    __syncthreads();

    const float rrms = s_rrms;
    const __half* norm_src = (res_row != nullptr) ? res_row : out_row;
    for (int32_t h = tid; h < hidden_size; h += kArThreads) {
        const float v = __half2float(norm_src[h]);
        const float w = __half2float(rmsnorm_weight[h]);
        out_row[h] = __float2half_rn(v * rrms * w);
    }
}

// =========================================================================
// Wave 2.2a: Single-CTA Fused P2P AllReduce + HC Combine Norm (FP16)
//            Also supports pure 1-CTA decode AllReduce (residual == nullptr)
// =========================================================================
constexpr int64_t kSingleCtaMaxFp16Elems = 32768LL;
constexpr int64_t kSingleCtaMaxFp32Elems = 16384LL;

__device__ __forceinline__ float hc_inj_scale_f32(
    const __half* __restrict__ inj_logits,
    int64_t t,
    int32_t s,
    int32_t hc_count) {
    if (inj_logits == nullptr) {
        return 1.0f;
    }
    const float logit = __half2float(inj_logits[t * hc_count + s]);
    return 2.0f / (1.0f + expf(-logit / static_cast<float>(hc_count)));
}

__device__ __forceinline__ void single_cta_p2p_barrier_advance(
    const uint64_t* __restrict__ peer_flag_ptrs,
    uint32_t* __restrict__ local_flags,
    uint64_t* __restrict__ epoch_ptr,
    uint32_t next_epoch,
    int32_t world_size,
    int32_t rank) {
    const int32_t parity = static_cast<int32_t>(next_epoch & 1u);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);

    // Every thread flushes its own remote PCIe stores to system scope before signaling.
    __threadfence_system();
    __syncthreads();

    if (tid < 32) {
        if (tid < world_size) {
            const int32_t peer = rank ^ tid;
            if (peer != rank) {
                uint32_t* dst_flags =
                    reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(peer_flag_ptrs[peer]));
                store_release_system(dst_flags + parity * world_size + rank, next_epoch);
            }
        }
        __syncwarp();
        if (tid < world_size) {
            const int32_t src_rank = rank ^ tid;
            if (src_rank != rank) {
                if (!wait_for_epoch(local_flags + parity * world_size + src_rank, next_epoch)) {
                    asm volatile("trap;");
                }
            }
        }
        __syncwarp();
    }
    __syncthreads();
    if (tid == 0) {
        epoch_ptr[0] = static_cast<uint64_t>(next_epoch);
    }
}

// Per-token / slot-isolated system-scope barrier + monotonic epoch advance.
// Each independent CTA (or reserved f32_scales slot) owns its own disjoint flag row & epoch slot.
__device__ __forceinline__ void per_tok_p2p_barrier_advance(
    const uint64_t* __restrict__ peer_flag_ptrs,
    uint32_t* __restrict__ local_flags,
    uint64_t* __restrict__ epoch_ptr,
    uint32_t next_epoch,
    int32_t flag_row_off,
    int32_t epoch_slot,
    int32_t world_size,
    int32_t rank) {
    const int32_t tid = static_cast<int32_t>(threadIdx.x);

    // Every thread flushes its own remote PCIe stores to system scope before signaling.
    __threadfence_system();
    __syncthreads();

    if (tid < 32) {
        if (tid < world_size) {
            const int32_t peer = rank ^ tid;
            if (peer != rank) {
                uint32_t* dst_flags =
                    reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(peer_flag_ptrs[peer]));
                store_release_system(dst_flags + flag_row_off + rank, next_epoch);
            }
        }
        __syncwarp();
        if (tid < world_size) {
            const int32_t src_rank = rank ^ tid;
            if (src_rank != rank) {
                if (!wait_for_epoch(local_flags + flag_row_off + src_rank, next_epoch)) {
                    asm volatile("trap;");
                }
            }
        }
    }
    __syncthreads();
    if (tid == 0) {
        epoch_ptr[epoch_slot] = static_cast<uint64_t>(next_epoch);
    }
}

// R1A-6A: Per-token independent multi-CTA pure FP16 AllReduce (1 <= num_tokens <= 16, H == 2048).
// Launches <<<num_tokens, 256>>> so each token executes in parallel on its own SM with zero
// cross-CTA sync, its own epoch[2+t], flag slot [2*ws + (parity*17 + t)*ws], and disjoint
// staging slice inside the per-token arena. Falls back transparently on CTA 0 for legacy tests.
__global__ __launch_bounds__(kArThreads)
void p2p_per_tok_cta_pure_ar_fp16_vec8_kernel(
    const uint4* local_input_v,
    const uint64_t* __restrict__ peer_buf_ptrs,
    const uint64_t* __restrict__ peer_flag_ptrs,
    const uint4* __restrict__ local_staging_v,
    uint32_t* __restrict__ local_flags,
    uint64_t* __restrict__ epoch_ptr,
    uint4* output_v,
    int64_t num_tokens,
    int32_t world_size,
    int32_t rank) {
    const bool per_tok = p2p_has_per_tok_arena(epoch_ptr);
    if (!per_tok && blockIdx.x != 0) {
        return;
    }

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int64_t t_start = per_tok ? static_cast<int64_t>(blockIdx.x) : 0LL;
    const int64_t t_end = per_tok ? (t_start + 1LL) : num_tokens;
    const int32_t epoch_slot = per_tok ? (2 + static_cast<int32_t>(t_start)) : 0;
    const uint32_t next_epoch =
        sm75_next_epoch_nonzero(static_cast<uint32_t>(epoch_ptr[epoch_slot]));
    const int64_t parity = static_cast<int64_t>(next_epoch & 1u);
    const int64_t legacy_cap_v = static_cast<int64_t>((epoch_ptr[1] & kP2pCapMask) >> 3);
    const int64_t rank_stride_v =
        per_tok ? kPerTokArenaSlotVec8
                : (p2p_fp16_slot_stride(epoch_ptr, num_tokens * kPerTokHiddenSize) >> 3);
    const int64_t arena_base_v =
        per_tok ? (2LL * static_cast<int64_t>(world_size) * legacy_cap_v) : 0LL;
    const int64_t parity_base_v =
        arena_base_v + parity * static_cast<int64_t>(world_size) * rank_stride_v;
    const int32_t flag_row_off =
        per_tok
            ? (2 * world_size +
               (static_cast<int32_t>(parity) * kPerTokFlagSlots + static_cast<int32_t>(t_start)) *
                   world_size)
            : (static_cast<int32_t>(parity) * world_size);

    // Stage 1: push token slice directly to remote peers in XOR order (skip self-copy).
    const uint4 self_first = local_input_v[t_start * kPerTokHiddenVec8 + tid];
    for (int32_t step = 1; step < world_size; ++step) {
        const int32_t dst_rank = rank ^ step;
        uint4* dst_v =
            reinterpret_cast<uint4*>(static_cast<uintptr_t>(peer_buf_ptrs[dst_rank])) +
            parity_base_v + static_cast<int64_t>(rank) * rank_stride_v;
        if (per_tok) {
            dst_v[t_start * kPerTokHiddenVec8 + tid] = self_first;
        } else {
            for (int64_t t = t_start; t < t_end; ++t) {
                const int64_t off = t * kPerTokHiddenVec8 + tid;
                dst_v[off] = local_input_v[off];
            }
        }
    }

    // Stage 2: per-token independent system-scope barrier + epoch advance.
    per_tok_p2p_barrier_advance(
        peer_flag_ptrs, local_flags, epoch_ptr, next_epoch,
        flag_row_off, epoch_slot, world_size, rank);

    // Stage 3: reduce local_input + remote staging slices in FP32 -> FP16.
    const uint4* stage_base_v = local_staging_v + parity_base_v;
    for (int64_t t = t_start; t < t_end; ++t) {
        const int64_t tok_off = t * kPerTokHiddenVec8 + tid;
        const uint4 self_raw = per_tok ? self_first : local_input_v[tok_off];
        const float2 s0 = __half22float2(u32_to_half2(self_raw.x));
        const float2 s1 = __half22float2(u32_to_half2(self_raw.y));
        const float2 s2 = __half22float2(u32_to_half2(self_raw.z));
        const float2 s3 = __half22float2(u32_to_half2(self_raw.w));
        float a0 = s0.x, a1 = s0.y, a2 = s1.x, a3 = s1.y;
        float a4 = s2.x, a5 = s2.y, a6 = s3.x, a7 = s3.y;

        for (int32_t p = 0; p < world_size; ++p) {
            if (p == rank) {
                continue;
            }
            const uint4 raw = __ldcg(stage_base_v + static_cast<int64_t>(p) * rank_stride_v + tok_off);
            const float2 f0 = __half22float2(u32_to_half2(raw.x));
            const float2 f1 = __half22float2(u32_to_half2(raw.y));
            const float2 f2 = __half22float2(u32_to_half2(raw.z));
            const float2 f3 = __half22float2(u32_to_half2(raw.w));
            a0 += f0.x;
            a1 += f0.y;
            a2 += f1.x;
            a3 += f1.y;
            a4 += f2.x;
            a5 += f2.y;
            a6 += f3.x;
            a7 += f3.y;
        }
        uint4 res;
        res.x = half2_to_u32(__float22half2_rn(make_float2(a0, a1)));
        res.y = half2_to_u32(__float22half2_rn(make_float2(a2, a3)));
        res.z = half2_to_u32(__float22half2_rn(make_float2(a4, a5)));
        res.w = half2_to_u32(__float22half2_rn(make_float2(a6, a7)));
        output_v[tok_off] = res;
    }
}

// R1A-6A: Per-token independent multi-CTA fused P2P AllReduce + HC Combine Norm
// (1 <= num_tokens <= 16, H == 2048). Launches <<<num_tokens, 256>>> so all T tokens execute
// push, barrier, FP32 reduce, and all 4 HC combine+RMSNorm streams in parallel across T SMs!
__global__ __launch_bounds__(kArThreads)
void p2p_per_tok_cta_hc_combine_norm_fp16_vec8_kernel(
    const uint4* local_input_v,
    uint4* out_ar_v,
    const uint64_t* __restrict__ peer_buf_ptrs,
    const uint64_t* __restrict__ peer_flag_ptrs,
    const uint4* __restrict__ local_staging_v,
    uint32_t* __restrict__ local_flags,
    uint64_t* __restrict__ epoch_ptr,
    const uint4* residual_v,
    const __half* __restrict__ inj_logits,
    const uint4* __restrict__ norm_w_v,
    uint4* out_res_v,
    uint4* __restrict__ out_xn_v,
    int64_t num_tokens,
    int32_t hc_count,
    int32_t world_size,
    int32_t rank,
    float eps) {
    __shared__ float s_warps[kArWarps];
    __shared__ float s_rrms;

    const bool per_tok = p2p_has_per_tok_arena(epoch_ptr);
    if (!per_tok && blockIdx.x != 0) {
        return;
    }

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int64_t t_start = per_tok ? static_cast<int64_t>(blockIdx.x) : 0LL;
    const int64_t t_end = per_tok ? (t_start + 1LL) : num_tokens;
    const int32_t epoch_slot = per_tok ? (2 + static_cast<int32_t>(t_start)) : 0;
    const uint32_t next_epoch =
        sm75_next_epoch_nonzero(static_cast<uint32_t>(epoch_ptr[epoch_slot]));
    const int64_t parity = static_cast<int64_t>(next_epoch & 1u);
    const int64_t legacy_cap_v = static_cast<int64_t>((epoch_ptr[1] & kP2pCapMask) >> 3);
    const int64_t rank_stride_v =
        per_tok ? kPerTokArenaSlotVec8
                : (p2p_fp16_slot_stride(epoch_ptr, num_tokens * kPerTokHiddenSize) >> 3);
    const int64_t arena_base_v =
        per_tok ? (2LL * static_cast<int64_t>(world_size) * legacy_cap_v) : 0LL;
    const int64_t parity_base_v =
        arena_base_v + parity * static_cast<int64_t>(world_size) * rank_stride_v;
    const int32_t flag_row_off =
        per_tok
            ? (2 * world_size +
               (static_cast<int32_t>(parity) * kPerTokFlagSlots + static_cast<int32_t>(t_start)) *
                   world_size)
            : (static_cast<int32_t>(parity) * world_size);

    // Stage 1: push token slice directly to remote peers in XOR order (skip self-copy).
    const uint4 self_first = local_input_v[t_start * kPerTokHiddenVec8 + tid];
    for (int32_t step = 1; step < world_size; ++step) {
        const int32_t dst_rank = rank ^ step;
        uint4* dst_v =
            reinterpret_cast<uint4*>(static_cast<uintptr_t>(peer_buf_ptrs[dst_rank])) +
            parity_base_v + static_cast<int64_t>(rank) * rank_stride_v;
        if (per_tok) {
            dst_v[t_start * kPerTokHiddenVec8 + tid] = self_first;
        } else {
            for (int64_t t = t_start; t < t_end; ++t) {
                const int64_t off = t * kPerTokHiddenVec8 + tid;
                dst_v[off] = local_input_v[off];
            }
        }
    }

    // Stage 2: per-token independent system-scope barrier + epoch advance.
    per_tok_p2p_barrier_advance(
        peer_flag_ptrs, local_flags, epoch_ptr, next_epoch,
        flag_row_off, epoch_slot, world_size, rank);

    // Stage 3: reduce in registers + fused HC combine & (1+w) RMSNorm (all 256 threads active!).
    const uint4* stage_base_v = local_staging_v + parity_base_v;
    const bool do_norm = (out_xn_v != nullptr && norm_w_v != nullptr);

    for (int64_t t = t_start; t < t_end; ++t) {
        const int64_t tok_off = t * kPerTokHiddenVec8 + tid;
        const uint4 self_raw = per_tok ? self_first : local_input_v[tok_off];
        const float2 s0 = __half22float2(u32_to_half2(self_raw.x));
        const float2 s1 = __half22float2(u32_to_half2(self_raw.y));
        const float2 s2 = __half22float2(u32_to_half2(self_raw.z));
        const float2 s3 = __half22float2(u32_to_half2(self_raw.w));
        float a0 = s0.x, a1 = s0.y, a2 = s1.x, a3 = s1.y;
        float a4 = s2.x, a5 = s2.y, a6 = s3.x, a7 = s3.y;

        for (int32_t p = 0; p < world_size; ++p) {
            if (p == rank) {
                continue;
            }
            const uint4 raw = __ldcg(stage_base_v + static_cast<int64_t>(p) * rank_stride_v + tok_off);
            const float2 f0 = __half22float2(u32_to_half2(raw.x));
            const float2 f1 = __half22float2(u32_to_half2(raw.y));
            const float2 f2 = __half22float2(u32_to_half2(raw.z));
            const float2 f3 = __half22float2(u32_to_half2(raw.w));
            a0 += f0.x;
            a1 += f0.y;
            a2 += f1.x;
            a3 += f1.y;
            a4 += f2.x;
            a5 += f2.y;
            a6 += f3.x;
            a7 += f3.y;
        }

        // Round reduced block_out through FP16 for exact parity with separate AR + HC combine.
        const __half2 bh0 = __float22half2_rn(make_float2(a0, a1));
        const __half2 bh1 = __float22half2_rn(make_float2(a2, a3));
        const __half2 bh2 = __float22half2_rn(make_float2(a4, a5));
        const __half2 bh3 = __float22half2_rn(make_float2(a6, a7));
        if (out_ar_v != nullptr) {
            uint4 ar_v;
            ar_v.x = half2_to_u32(bh0);
            ar_v.y = half2_to_u32(bh1);
            ar_v.z = half2_to_u32(bh2);
            ar_v.w = half2_to_u32(bh3);
            out_ar_v[tok_off] = ar_v;
        }
        const float2 bf0 = __half22float2(bh0);
        const float2 bf1 = __half22float2(bh1);
        const float2 bf2 = __half22float2(bh2);
        const float2 bf3 = __half22float2(bh3);

        for (int32_t s = 0; s < hc_count; ++s) {
            const float inj = hc_inj_scale_f32(inj_logits, t, s, hc_count);
            const int64_t ts_off = (t * hc_count + s) * kPerTokHiddenVec8;

            const uint4 rraw = residual_v[ts_off + tid];
            const float2 r0 = __half22float2(u32_to_half2(rraw.x));
            const float2 r1 = __half22float2(u32_to_half2(rraw.y));
            const float2 r2 = __half22float2(u32_to_half2(rraw.z));
            const float2 r3 = __half22float2(u32_to_half2(rraw.w));

            const __half2 rh0 = __float22half2_rn(make_float2(r0.x + inj * bf0.x, r0.y + inj * bf0.y));
            const __half2 rh1 = __float22half2_rn(make_float2(r1.x + inj * bf1.x, r1.y + inj * bf1.y));
            const __half2 rh2 = __float22half2_rn(make_float2(r2.x + inj * bf2.x, r2.y + inj * bf2.y));
            const __half2 rh3 = __float22half2_rn(make_float2(r3.x + inj * bf3.x, r3.y + inj * bf3.y));
            if (out_res_v != nullptr) {
                uint4 res_v;
                res_v.x = half2_to_u32(rh0);
                res_v.y = half2_to_u32(rh1);
                res_v.z = half2_to_u32(rh2);
                res_v.w = half2_to_u32(rh3);
                out_res_v[ts_off + tid] = res_v;
            }
            if (do_norm) {
                const float2 hf0 = __half22float2(rh0);
                const float2 hf1 = __half22float2(rh1);
                const float2 hf2 = __half22float2(rh2);
                const float2 hf3 = __half22float2(rh3);
                const float sq = hf0.x * hf0.x + hf0.y * hf0.y + hf1.x * hf1.x + hf1.y * hf1.y +
                                 hf2.x * hf2.x + hf2.y * hf2.y + hf3.x * hf3.x + hf3.y * hf3.y;
                const float total_sq = block_reduce_sum(sq, s_warps);
                if (tid == 0) {
                    s_rrms = rsqrtf(total_sq / static_cast<float>(kPerTokHiddenSize) + eps);
                }
                __syncthreads();
                const float rrms = s_rrms;
                const uint4 wraw = norm_w_v[static_cast<int64_t>(s) * kPerTokHiddenVec8 + tid];
                const float2 w0 = __half22float2(u32_to_half2(wraw.x));
                const float2 w1 = __half22float2(u32_to_half2(wraw.y));
                const float2 w2 = __half22float2(u32_to_half2(wraw.z));
                const float2 w3 = __half22float2(u32_to_half2(wraw.w));

                uint4 xn_v;
                xn_v.x = half2_to_u32(__float22half2_rn(make_float2(
                    hf0.x * rrms * (1.0f + w0.x), hf0.y * rrms * (1.0f + w0.y))));
                xn_v.y = half2_to_u32(__float22half2_rn(make_float2(
                    hf1.x * rrms * (1.0f + w1.x), hf1.y * rrms * (1.0f + w1.y))));
                xn_v.z = half2_to_u32(__float22half2_rn(make_float2(
                    hf2.x * rrms * (1.0f + w2.x), hf2.y * rrms * (1.0f + w2.y))));
                xn_v.w = half2_to_u32(__float22half2_rn(make_float2(
                    hf3.x * rrms * (1.0f + w3.x), hf3.y * rrms * (1.0f + w3.y))));
                out_xn_v[ts_off + tid] = xn_v;
            }
        }
    }
}

// Single-CTA pure FP16 AllReduce (elems <= 32768, vec8 aligned, skips self-copy).
__global__ __launch_bounds__(kArThreads)
void p2p_single_cta_pure_ar_fp16_vec8_kernel(
    const uint4* local_input_v,
    const uint64_t* __restrict__ peer_buf_ptrs,
    const uint64_t* __restrict__ peer_flag_ptrs,
    const uint4* __restrict__ local_staging_v,
    uint32_t* __restrict__ local_flags,
    uint64_t* __restrict__ epoch_ptr,
    uint4* output_v,
    int64_t elems_vec8,
    int32_t world_size,
    int32_t rank) {
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const uint32_t next_epoch = sm75_next_epoch_nonzero(static_cast<uint32_t>(epoch_ptr[0]));
    const int64_t parity = static_cast<int64_t>(next_epoch & 1u);
    const int64_t slot_stride_v = p2p_fp16_slot_stride(epoch_ptr, elems_vec8 << 3) >> 3;
    const int64_t slot_off_v = (parity * world_size + rank) * slot_stride_v;

    // Stage 1: push directly to remote peers only (skip self-copy).
    for (int32_t step = 1; step < world_size; ++step) {
        const int32_t dst_rank = rank ^ step;
        uint4* dst_v =
            reinterpret_cast<uint4*>(static_cast<uintptr_t>(peer_buf_ptrs[dst_rank])) + slot_off_v;
        for (int64_t i = tid; i < elems_vec8; i += kArThreads) {
            dst_v[i] = local_input_v[i];
        }
    }

    // Stage 2: system-scope barrier + epoch advance.
    single_cta_p2p_barrier_advance(
        peer_flag_ptrs, local_flags, epoch_ptr, next_epoch, world_size, rank);

    // Stage 3: reduce local_input + remote staging slices in FP32 -> FP16.
    const uint4* stage_base_v = local_staging_v + parity * world_size * slot_stride_v;
    for (int64_t i = tid; i < elems_vec8; i += kArThreads) {
        const uint4 self_raw = local_input_v[i];
        const float2 s0 = __half22float2(u32_to_half2(self_raw.x));
        const float2 s1 = __half22float2(u32_to_half2(self_raw.y));
        const float2 s2 = __half22float2(u32_to_half2(self_raw.z));
        const float2 s3 = __half22float2(u32_to_half2(self_raw.w));
        float a0 = s0.x, a1 = s0.y, a2 = s1.x, a3 = s1.y;
        float a4 = s2.x, a5 = s2.y, a6 = s3.x, a7 = s3.y;

        for (int32_t p = 0; p < world_size; ++p) {
            if (p == rank) {
                continue;
            }
            const uint4 raw = __ldcg(stage_base_v + static_cast<int64_t>(p) * slot_stride_v + i);
            const float2 f0 = __half22float2(u32_to_half2(raw.x));
            const float2 f1 = __half22float2(u32_to_half2(raw.y));
            const float2 f2 = __half22float2(u32_to_half2(raw.z));
            const float2 f3 = __half22float2(u32_to_half2(raw.w));
            a0 += f0.x;
            a1 += f0.y;
            a2 += f1.x;
            a3 += f1.y;
            a4 += f2.x;
            a5 += f2.y;
            a6 += f3.x;
            a7 += f3.y;
        }
        uint4 res;
        res.x = half2_to_u32(__float22half2_rn(make_float2(a0, a1)));
        res.y = half2_to_u32(__float22half2_rn(make_float2(a2, a3)));
        res.z = half2_to_u32(__float22half2_rn(make_float2(a4, a5)));
        res.w = half2_to_u32(__float22half2_rn(make_float2(a6, a7)));
        output_v[i] = res;
    }
}

// Single-CTA fused P2P AllReduce + HC Combine Norm (decode fast path:
// elems <= 32768, hidden_size <= 2048, hidden_size % 8 == 0, 16B aligned).
__global__ __launch_bounds__(kArThreads)
void p2p_single_cta_hc_combine_norm_fp16_vec8_kernel(
    const uint4* local_input_v,
    uint4* out_ar_v,
    const uint64_t* __restrict__ peer_buf_ptrs,
    const uint64_t* __restrict__ peer_flag_ptrs,
    const uint4* __restrict__ local_staging_v,
    uint32_t* __restrict__ local_flags,
    uint64_t* __restrict__ epoch_ptr,
    const uint4* residual_v,
    const __half* __restrict__ inj_logits,
    const uint4* __restrict__ norm_w_v,
    uint4* out_res_v,
    uint4* __restrict__ out_xn_v,
    int64_t num_tokens,
    int32_t hidden_size,
    int32_t hc_count,
    int32_t world_size,
    int32_t rank,
    float eps) {
    __shared__ float s_warps[kArWarps];
    __shared__ float s_rrms;

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t hidden_vec8 = hidden_size >> 3;
    const int64_t elems_vec8 = num_tokens * static_cast<int64_t>(hidden_vec8);
    const uint32_t next_epoch = sm75_next_epoch_nonzero(static_cast<uint32_t>(epoch_ptr[0]));
    const int64_t parity = static_cast<int64_t>(next_epoch & 1u);
    const int64_t slot_stride_v = p2p_fp16_slot_stride(epoch_ptr, elems_vec8 << 3) >> 3;
    const int64_t slot_off_v = (parity * world_size + rank) * slot_stride_v;

    // Stage 1: push directly to remote peers only (skip self-copy).
    for (int32_t step = 1; step < world_size; ++step) {
        const int32_t dst_rank = rank ^ step;
        uint4* dst_v =
            reinterpret_cast<uint4*>(static_cast<uintptr_t>(peer_buf_ptrs[dst_rank])) + slot_off_v;
        for (int64_t i = tid; i < elems_vec8; i += kArThreads) {
            dst_v[i] = local_input_v[i];
        }
    }

    // Stage 2: system-scope barrier + epoch advance.
    single_cta_p2p_barrier_advance(
        peer_flag_ptrs, local_flags, epoch_ptr, next_epoch, world_size, rank);

    // Stage 3: per-token reduce in registers + fused HC combine & (1+w) RMSNorm.
    const uint4* stage_base_v = local_staging_v + parity * world_size * slot_stride_v;
    const bool active = (tid < hidden_vec8);
    const bool do_norm = (out_xn_v != nullptr && norm_w_v != nullptr);

    for (int64_t t = 0; t < num_tokens; ++t) {
        float b0x = 0.0f, b0y = 0.0f, b1x = 0.0f, b1y = 0.0f;
        float b2x = 0.0f, b2y = 0.0f, b3x = 0.0f, b3y = 0.0f;
        if (active) {
            const int64_t tok_off = t * hidden_vec8 + tid;
            const uint4 self_raw = local_input_v[tok_off];
            const float2 s0 = __half22float2(u32_to_half2(self_raw.x));
            const float2 s1 = __half22float2(u32_to_half2(self_raw.y));
            const float2 s2 = __half22float2(u32_to_half2(self_raw.z));
            const float2 s3 = __half22float2(u32_to_half2(self_raw.w));
            float a0 = s0.x, a1 = s0.y, a2 = s1.x, a3 = s1.y;
            float a4 = s2.x, a5 = s2.y, a6 = s3.x, a7 = s3.y;

            for (int32_t p = 0; p < world_size; ++p) {
                if (p == rank) {
                    continue;
                }
                const uint4 raw = __ldcg(stage_base_v + static_cast<int64_t>(p) * slot_stride_v + tok_off);
                const float2 f0 = __half22float2(u32_to_half2(raw.x));
                const float2 f1 = __half22float2(u32_to_half2(raw.y));
                const float2 f2 = __half22float2(u32_to_half2(raw.z));
                const float2 f3 = __half22float2(u32_to_half2(raw.w));
                a0 += f0.x;
                a1 += f0.y;
                a2 += f1.x;
                a3 += f1.y;
                a4 += f2.x;
                a5 += f2.y;
                a6 += f3.x;
                a7 += f3.y;
            }

            // Round reduced block_out through FP16 for exact parity with separate AR + HC combine.
            const __half2 bh0 = __float22half2_rn(make_float2(a0, a1));
            const __half2 bh1 = __float22half2_rn(make_float2(a2, a3));
            const __half2 bh2 = __float22half2_rn(make_float2(a4, a5));
            const __half2 bh3 = __float22half2_rn(make_float2(a6, a7));
            if (out_ar_v != nullptr) {
                uint4 ar_v;
                ar_v.x = half2_to_u32(bh0);
                ar_v.y = half2_to_u32(bh1);
                ar_v.z = half2_to_u32(bh2);
                ar_v.w = half2_to_u32(bh3);
                out_ar_v[tok_off] = ar_v;
            }
            const float2 bf0 = __half22float2(bh0);
            const float2 bf1 = __half22float2(bh1);
            const float2 bf2 = __half22float2(bh2);
            const float2 bf3 = __half22float2(bh3);
            b0x = bf0.x;
            b0y = bf0.y;
            b1x = bf1.x;
            b1y = bf1.y;
            b2x = bf2.x;
            b2y = bf2.y;
            b3x = bf3.x;
            b3y = bf3.y;
        }

        for (int32_t s = 0; s < hc_count; ++s) {
            const float inj = hc_inj_scale_f32(inj_logits, t, s, hc_count);
            const int64_t ts_off = (t * hc_count + s) * hidden_vec8;
            float h0x = 0.0f, h0y = 0.0f, h1x = 0.0f, h1y = 0.0f;
            float h2x = 0.0f, h2y = 0.0f, h3x = 0.0f, h3y = 0.0f;
            float sq = 0.0f;

            if (active) {
                const uint4 rraw = residual_v[ts_off + tid];
                const float2 r0 = __half22float2(u32_to_half2(rraw.x));
                const float2 r1 = __half22float2(u32_to_half2(rraw.y));
                const float2 r2 = __half22float2(u32_to_half2(rraw.z));
                const float2 r3 = __half22float2(u32_to_half2(rraw.w));

                const __half2 rh0 = __float22half2_rn(make_float2(r0.x + inj * b0x, r0.y + inj * b0y));
                const __half2 rh1 = __float22half2_rn(make_float2(r1.x + inj * b1x, r1.y + inj * b1y));
                const __half2 rh2 = __float22half2_rn(make_float2(r2.x + inj * b2x, r2.y + inj * b2y));
                const __half2 rh3 = __float22half2_rn(make_float2(r3.x + inj * b3x, r3.y + inj * b3y));
                if (out_res_v != nullptr) {
                    uint4 res_v;
                    res_v.x = half2_to_u32(rh0);
                    res_v.y = half2_to_u32(rh1);
                    res_v.z = half2_to_u32(rh2);
                    res_v.w = half2_to_u32(rh3);
                    out_res_v[ts_off + tid] = res_v;
                }
                if (do_norm) {
                    const float2 hf0 = __half22float2(rh0);
                    const float2 hf1 = __half22float2(rh1);
                    const float2 hf2 = __half22float2(rh2);
                    const float2 hf3 = __half22float2(rh3);
                    h0x = hf0.x;
                    h0y = hf0.y;
                    h1x = hf1.x;
                    h1y = hf1.y;
                    h2x = hf2.x;
                    h2y = hf2.y;
                    h3x = hf3.x;
                    h3y = hf3.y;
                    sq = h0x * h0x + h0y * h0y + h1x * h1x + h1y * h1y +
                         h2x * h2x + h2y * h2y + h3x * h3x + h3y * h3y;
                }
            }

            if (do_norm) {
                const float total_sq = block_reduce_sum(sq, s_warps);
                if (tid == 0) {
                    s_rrms = rsqrtf(total_sq / static_cast<float>(hidden_size) + eps);
                }
                __syncthreads();
                if (active) {
                    const float rrms = s_rrms;
                    const uint4 wraw = norm_w_v[static_cast<int64_t>(s) * hidden_vec8 + tid];
                    const float2 w0 = __half22float2(u32_to_half2(wraw.x));
                    const float2 w1 = __half22float2(u32_to_half2(wraw.y));
                    const float2 w2 = __half22float2(u32_to_half2(wraw.z));
                    const float2 w3 = __half22float2(u32_to_half2(wraw.w));

                    uint4 xn_v;
                    xn_v.x = half2_to_u32(__float22half2_rn(make_float2(
                        h0x * rrms * (1.0f + w0.x), h0y * rrms * (1.0f + w0.y))));
                    xn_v.y = half2_to_u32(__float22half2_rn(make_float2(
                        h1x * rrms * (1.0f + w1.x), h1y * rrms * (1.0f + w1.y))));
                    xn_v.z = half2_to_u32(__float22half2_rn(make_float2(
                        h2x * rrms * (1.0f + w2.x), h2y * rrms * (1.0f + w2.y))));
                    xn_v.w = half2_to_u32(__float22half2_rn(make_float2(
                        h3x * rrms * (1.0f + w3.x), h3y * rrms * (1.0f + w3.y))));
                    out_xn_v[ts_off + tid] = xn_v;
                }
            }
        }
    }
}

// Multi-CTA fallback Stage 3 for P2P AllReduce + HC Combine Norm (handles arbitrary T, H, alignment).
__global__ __launch_bounds__(kArThreads)
void p2p_reduce_hc_combine_norm_kernel(
    const __half* __restrict__ local_staging,
    const uint64_t* __restrict__ epoch_ptr,
    __half* __restrict__ out_ar,
    const __half* residual,
    const __half* __restrict__ inj_logits,
    const __half* __restrict__ norm_w,
    __half* out_res,
    __half* __restrict__ out_xn,
    int64_t num_tokens,
    int32_t hidden_size,
    int32_t hc_count,
    int32_t world_size,
    float eps) {
    __shared__ float s_warps[kArWarps];
    __shared__ float s_rrms;

    const int64_t t = static_cast<int64_t>(blockIdx.x);
    const int32_t s = static_cast<int32_t>(blockIdx.y);
    if (t >= num_tokens || s >= hc_count) {
        return;
    }

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int64_t elems = num_tokens * static_cast<int64_t>(hidden_size);
    const int64_t slot_stride = p2p_fp16_slot_stride(epoch_ptr, elems);
    const uint64_t cur_epoch = epoch_ptr[0];
    const int64_t parity = static_cast<int64_t>(cur_epoch & 1ULL);
    const __half* stage_base = local_staging + parity * world_size * slot_stride + t * hidden_size;

    const int64_t ts_off = (t * hc_count + s) * hidden_size;
    const __half* res_row = residual + ts_off;
    __half* out_res_row = (out_res != nullptr) ? (out_res + ts_off) : nullptr;
    __half* out_ar_row = (out_ar != nullptr && s == 0) ? (out_ar + t * hidden_size) : nullptr;
    const bool do_norm = (out_xn != nullptr && norm_w != nullptr);
    const float inj = hc_inj_scale_f32(inj_logits, t, s, hc_count);

    float sq = 0.0f;
    for (int32_t d = tid; d < hidden_size; d += kArThreads) {
        float acc = 0.0f;
        for (int32_t p = 0; p < world_size; ++p) {
            acc += __half2float(ldcg_half(stage_base + static_cast<int64_t>(p) * slot_stride + d));
        }
        const __half bh = __float2half_rn(acc);
        if (out_ar_row != nullptr) {
            out_ar_row[d] = bh;
        }
        const __half h_res = __float2half_rn(__half2float(res_row[d]) + inj * __half2float(bh));
        if (out_res_row != nullptr) {
            out_res_row[d] = h_res;
        }
        if (do_norm) {
            const float hf = __half2float(h_res);
            sq += hf * hf;
        }
    }

    if (!do_norm) {
        return;
    }

    const float total_sq = block_reduce_sum(sq, s_warps);
    if (tid == 0) {
        s_rrms = rsqrtf(total_sq / static_cast<float>(hidden_size) + eps);
    }
    __syncthreads();

    const float rrms = s_rrms;
    const __half* nw_row = norm_w + static_cast<int64_t>(s) * hidden_size;
    __half* out_xn_row = out_xn + ts_off;
    for (int32_t d = tid; d < hidden_size; d += kArThreads) {
        __half h_res;
        if (out_res_row != nullptr) {
            h_res = out_res_row[d];
        } else {
            float acc = 0.0f;
            for (int32_t p = 0; p < world_size; ++p) {
                acc += __half2float(ldcg_half(stage_base + static_cast<int64_t>(p) * slot_stride + d));
            }
            const __half bh = __float2half_rn(acc);
            h_res = __float2half_rn(__half2float(res_row[d]) + inj * __half2float(bh));
        }
        const float y = __half2float(h_res) * rrms * (1.0f + __half2float(nw_row[d]));
        out_xn_row[d] = __float2half_rn(y);
    }
}

// Single-GPU (world_size == 1) HC Combine Norm (+ optional copy to out_ar).
__global__ __launch_bounds__(kArThreads)
void p2p_single_rank_hc_combine_norm_kernel(
    const __half* local_input,
    __half* out_ar,
    const __half* residual,
    const __half* __restrict__ inj_logits,
    const __half* __restrict__ norm_w,
    __half* out_res,
    __half* __restrict__ out_xn,
    int64_t num_tokens,
    int32_t hidden_size,
    int32_t hc_count,
    float eps) {
    __shared__ float s_warps[kArWarps];
    __shared__ float s_rrms;

    const int64_t t = static_cast<int64_t>(blockIdx.x);
    const int32_t s = static_cast<int32_t>(blockIdx.y);
    if (t >= num_tokens || s >= hc_count) {
        return;
    }

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int64_t ts_off = (t * hc_count + s) * hidden_size;
    const __half* in_row = local_input + t * hidden_size;
    __half* out_ar_row = (out_ar != nullptr && out_ar != local_input && s == 0)
                             ? (out_ar + t * hidden_size)
                             : nullptr;
    const __half* res_row = residual + ts_off;
    __half* out_res_row = (out_res != nullptr) ? (out_res + ts_off) : nullptr;
    const bool do_norm = (out_xn != nullptr && norm_w != nullptr);
    const float inj = hc_inj_scale_f32(inj_logits, t, s, hc_count);

    float sq = 0.0f;
    for (int32_t d = tid; d < hidden_size; d += kArThreads) {
        const __half bh = in_row[d];
        if (out_ar_row != nullptr) {
            out_ar_row[d] = bh;
        }
        const __half h_res = __float2half_rn(__half2float(res_row[d]) + inj * __half2float(bh));
        if (out_res_row != nullptr) {
            out_res_row[d] = h_res;
        }
        if (do_norm) {
            const float hf = __half2float(h_res);
            sq += hf * hf;
        }
    }

    if (!do_norm) {
        return;
    }

    const float total_sq = block_reduce_sum(sq, s_warps);
    if (tid == 0) {
        s_rrms = rsqrtf(total_sq / static_cast<float>(hidden_size) + eps);
    }
    __syncthreads();

    const float rrms = s_rrms;
    const __half* nw_row = norm_w + static_cast<int64_t>(s) * hidden_size;
    __half* out_xn_row = out_xn + ts_off;
    for (int32_t d = tid; d < hidden_size; d += kArThreads) {
        const __half h_res = (out_res_row != nullptr)
                                 ? out_res_row[d]
                                 : __float2half_rn(__half2float(res_row[d]) + inj * __half2float(in_row[d]));
        const float y = __half2float(h_res) * rrms * (1.0f + __half2float(nw_row[d]));
        out_xn_row[d] = __float2half_rn(y);
    }
}

// =========================================================================
// Wave 2.2b: FP32 P2P AllReduce (DFlash2 FP32 hidden state transport)
// =========================================================================
__global__ __launch_bounds__(kArThreads)
void p2p_single_rank_copy_fp32_kernel(
    const float* __restrict__ local_input,
    float* __restrict__ output,
    int64_t elems) {
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * kArThreads + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * kArThreads;
    for (int64_t i = tid; i < elems; i += stride) {
        output[i] = local_input[i];
    }
}

__global__ __launch_bounds__(kArThreads)
void p2p_single_cta_ar_fp32_vec4_kernel(
    const float4* local_input_v,
    float4* output_v,
    const uint64_t* __restrict__ peer_buf_ptrs,
    const uint64_t* __restrict__ peer_flag_ptrs,
    const float4* __restrict__ local_staging_v,
    uint32_t* __restrict__ local_flags,
    uint64_t* __restrict__ epoch_ptr,
    int64_t elems_vec4,
    int32_t world_size,
    int32_t rank) {
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const uint32_t next_epoch = sm75_next_epoch_nonzero(static_cast<uint32_t>(epoch_ptr[0]));
    const int64_t parity = static_cast<int64_t>(next_epoch & 1u);
    const int64_t slot_stride_v = p2p_fp32_slot_stride(epoch_ptr, elems_vec4 << 2) >> 2;
    const int64_t slot_off_v = (parity * world_size + rank) * slot_stride_v;

    for (int32_t step = 1; step < world_size; ++step) {
        const int32_t dst_rank = rank ^ step;
        float4* dst_v =
            reinterpret_cast<float4*>(static_cast<uintptr_t>(peer_buf_ptrs[dst_rank])) + slot_off_v;
        for (int64_t i = tid; i < elems_vec4; i += kArThreads) {
            dst_v[i] = local_input_v[i];
        }
    }

    single_cta_p2p_barrier_advance(
        peer_flag_ptrs, local_flags, epoch_ptr, next_epoch, world_size, rank);

    const float4* stage_base_v = local_staging_v + parity * world_size * slot_stride_v;
    for (int64_t i = tid; i < elems_vec4; i += kArThreads) {
        float4 acc = local_input_v[i];
        for (int32_t p = 0; p < world_size; ++p) {
            if (p == rank) {
                continue;
            }
            const float4 v = __ldcg(stage_base_v + static_cast<int64_t>(p) * slot_stride_v + i);
            acc.x += v.x;
            acc.y += v.y;
            acc.z += v.z;
            acc.w += v.w;
        }
        output_v[i] = acc;
    }
}

__global__ __launch_bounds__(kArThreads)
void p2p_single_cta_ar_fp32_scalar_kernel(
    const float* local_input,
    float* output,
    const uint64_t* __restrict__ peer_buf_ptrs,
    const uint64_t* __restrict__ peer_flag_ptrs,
    const float* __restrict__ local_staging,
    uint32_t* __restrict__ local_flags,
    uint64_t* __restrict__ epoch_ptr,
    int64_t elems,
    int32_t world_size,
    int32_t rank) {
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const uint32_t next_epoch = sm75_next_epoch_nonzero(static_cast<uint32_t>(epoch_ptr[0]));
    const int64_t parity = static_cast<int64_t>(next_epoch & 1u);
    const int64_t slot_stride = p2p_fp32_slot_stride(epoch_ptr, elems);
    const int64_t slot_off = (parity * world_size + rank) * slot_stride;

    for (int32_t step = 1; step < world_size; ++step) {
        const int32_t dst_rank = rank ^ step;
        float* dst =
            reinterpret_cast<float*>(static_cast<uintptr_t>(peer_buf_ptrs[dst_rank])) + slot_off;
        for (int64_t i = tid; i < elems; i += kArThreads) {
            dst[i] = local_input[i];
        }
    }

    single_cta_p2p_barrier_advance(
        peer_flag_ptrs, local_flags, epoch_ptr, next_epoch, world_size, rank);

    const float* stage_base = local_staging + parity * world_size * slot_stride;
    for (int64_t i = tid; i < elems; i += kArThreads) {
        float acc = local_input[i];
        for (int32_t p = 0; p < world_size; ++p) {
            if (p == rank) {
                continue;
            }
            acc += __ldcg(stage_base + static_cast<int64_t>(p) * slot_stride + i);
        }
        output[i] = acc;
    }
}

__global__ __launch_bounds__(kArThreads)
void p2p_push_fp32_kernel(
    const float* __restrict__ local_input,
    const uint64_t* __restrict__ peer_buf_ptrs,
    float* __restrict__ local_staging,
    const uint64_t* __restrict__ epoch_ptr,
    int64_t elems,
    int32_t world_size,
    int32_t rank) {
    const int32_t step = static_cast<int32_t>(blockIdx.y);
    if (step >= world_size) {
        return;
    }
    const int32_t dst_rank = rank ^ step;
    const uint32_t next_epoch = sm75_next_epoch_nonzero(static_cast<uint32_t>(epoch_ptr[0]));
    const int64_t parity = static_cast<int64_t>(next_epoch & 1u);
    const int64_t slot_stride = p2p_fp32_slot_stride(epoch_ptr, elems);
    const int64_t slot_offset = (parity * world_size + rank) * slot_stride;

    float* dst_base = (dst_rank == rank)
                          ? local_staging
                          : reinterpret_cast<float*>(static_cast<uintptr_t>(peer_buf_ptrs[dst_rank]));
    float* dst = dst_base + slot_offset;

    const int64_t tid = static_cast<int64_t>(blockIdx.x) * kArThreads + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * kArThreads;
    const bool can_vec4 = ((elems & 3LL) == 0LL) &&
                          ((reinterpret_cast<uintptr_t>(local_input) & 15u) == 0u) &&
                          ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u);
    if (can_vec4) {
        const int64_t vec_n = elems >> 2;
        const float4* src_v = reinterpret_cast<const float4*>(local_input);
        float4* dst_v = reinterpret_cast<float4*>(dst);
        for (int64_t i = tid; i < vec_n; i += stride) {
            dst_v[i] = src_v[i];
        }
    } else {
        for (int64_t i = tid; i < elems; i += stride) {
            dst[i] = local_input[i];
        }
    }
}

__global__ __launch_bounds__(kArThreads)
void p2p_reduce_fp32_vec4_kernel(
    const float4* __restrict__ local_staging_v,
    const uint64_t* __restrict__ epoch_ptr,
    float4* __restrict__ output_v,
    int64_t elems_vec4,
    int32_t world_size) {
    const uint64_t cur_epoch = epoch_ptr[0];
    const int64_t parity = static_cast<int64_t>(cur_epoch & 1ULL);
    const int64_t slot_stride_v = p2p_fp32_slot_stride(epoch_ptr, elems_vec4 << 2) >> 2;
    const float4* base_v = local_staging_v + parity * world_size * slot_stride_v;
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * kArThreads + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * kArThreads;

    for (int64_t i = tid; i < elems_vec4; i += stride) {
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int32_t p = 0; p < world_size; ++p) {
            const float4 v = __ldcg(base_v + static_cast<int64_t>(p) * slot_stride_v + i);
            acc.x += v.x;
            acc.y += v.y;
            acc.z += v.z;
            acc.w += v.w;
        }
        output_v[i] = acc;
    }
}

__global__ __launch_bounds__(kArThreads)
void p2p_reduce_fp32_scalar_kernel(
    const float* __restrict__ local_staging,
    const uint64_t* __restrict__ epoch_ptr,
    float* __restrict__ output,
    int64_t elems,
    int32_t world_size) {
    const uint64_t cur_epoch = epoch_ptr[0];
    const int64_t parity = static_cast<int64_t>(cur_epoch & 1ULL);
    const int64_t slot_stride = p2p_fp32_slot_stride(epoch_ptr, elems);
    const float* base = local_staging + parity * world_size * slot_stride;
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * kArThreads + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * kArThreads;

    for (int64_t i = tid; i < elems; i += stride) {
        float acc = 0.0f;
        for (int32_t p = 0; p < world_size; ++p) {
            acc += __ldcg(base + static_cast<int64_t>(p) * slot_stride + i);
        }
        output[i] = acc;
    }
}

// =========================================================================
// Wave 2.2c: FP16 P2P AllGather (DCP2/4 Q-head AllGather along dim 1)
//            [num_rows, local_row_elems] -> [num_rows, world_size, local_row_elems]
// =========================================================================
__global__ __launch_bounds__(kArThreads)
void p2p_single_cta_allgather_fp16_vec8_kernel(
    const uint4* __restrict__ local_input_v,
    uint4* __restrict__ output_v,
    const uint64_t* __restrict__ peer_buf_ptrs,
    const uint64_t* __restrict__ peer_flag_ptrs,
    const uint4* __restrict__ local_staging_v,
    uint32_t* __restrict__ local_flags,
    uint64_t* __restrict__ epoch_ptr,
    int64_t num_rows,
    int32_t local_row_vec8,
    int32_t world_size,
    int32_t rank) {
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int64_t local_elems_v = num_rows * static_cast<int64_t>(local_row_vec8);
    const uint32_t next_epoch = sm75_next_epoch_nonzero(static_cast<uint32_t>(epoch_ptr[0]));
    const int64_t parity = static_cast<int64_t>(next_epoch & 1u);
    const int64_t slot_stride_v = p2p_fp16_slot_stride(epoch_ptr, local_elems_v << 3) >> 3;
    const int64_t slot_off_v = (parity * world_size + rank) * slot_stride_v;

    for (int32_t step = 1; step < world_size; ++step) {
        const int32_t dst_rank = rank ^ step;
        uint4* dst_v =
            reinterpret_cast<uint4*>(static_cast<uintptr_t>(peer_buf_ptrs[dst_rank])) + slot_off_v;
        for (int64_t i = tid; i < local_elems_v; i += kArThreads) {
            dst_v[i] = local_input_v[i];
        }
    }

    single_cta_p2p_barrier_advance(
        peer_flag_ptrs, local_flags, epoch_ptr, next_epoch, world_size, rank);

    const uint4* stage_base_v = local_staging_v + parity * world_size * slot_stride_v;
    const int64_t out_row_v = static_cast<int64_t>(world_size) * local_row_vec8;
    for (int64_t i = tid; i < local_elems_v; i += kArThreads) {
        const int64_t row = i / local_row_vec8;
        const int64_t col = i - row * local_row_vec8;
        const int64_t row_base = row * out_row_v;
        for (int32_t p = 0; p < world_size; ++p) {
            const uint4 val = (p == rank)
                                  ? local_input_v[i]
                                  : __ldcg(stage_base_v + static_cast<int64_t>(p) * slot_stride_v + i);
            output_v[row_base + static_cast<int64_t>(p) * local_row_vec8 + col] = val;
        }
    }
}

__global__ __launch_bounds__(kArThreads)
void p2p_single_cta_allgather_fp16_scalar_kernel(
    const __half* __restrict__ local_input,
    __half* __restrict__ output,
    const uint64_t* __restrict__ peer_buf_ptrs,
    const uint64_t* __restrict__ peer_flag_ptrs,
    const __half* __restrict__ local_staging,
    uint32_t* __restrict__ local_flags,
    uint64_t* __restrict__ epoch_ptr,
    int64_t num_rows,
    int32_t local_row_elems,
    int32_t world_size,
    int32_t rank) {
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int64_t local_elems = num_rows * static_cast<int64_t>(local_row_elems);
    // R1A-6A / P1-03: Isolate `dflash2_p2p_allgather_f32_scales` (`local_row_elems == 2`, `<= 64` FP16)
    // onto reserved slot `kPerTokScaleFlagSlot` (`epoch[kPerTokScaleEpochSlot]`, flag row
    // `2*ws + (parity*kPerTokFlagSlots + kPerTokScaleFlagSlot)*ws`, disjoint tail
    // `[kPerTokMaxTokens*2048 .. kPerTokArenaSlotFp16)` of the per-token arena) while keeping
    // `DcpDirectWorkspace` & legacy tests strictly on `epoch[0]` + `[0..2*ws)` flags!
    const bool use_scale_slot = p2p_has_per_tok_arena(epoch_ptr) &&
                                (local_row_elems == 2) &&
                                (local_elems <= kPerTokScaleReserveFp16);
    const int32_t epoch_slot = use_scale_slot ? kPerTokScaleEpochSlot : 0;
    const uint32_t next_epoch =
        sm75_next_epoch_nonzero(static_cast<uint32_t>(epoch_ptr[epoch_slot]));
    const int64_t parity = static_cast<int64_t>(next_epoch & 1u);
    const int64_t legacy_cap = static_cast<int64_t>(epoch_ptr[1] & kP2pCapMask);
    const int64_t rank_stride =
        use_scale_slot ? kPerTokArenaSlotFp16 : p2p_fp16_slot_stride(epoch_ptr, local_elems);
    const int64_t arena_base =
        use_scale_slot ? (2LL * static_cast<int64_t>(world_size) * legacy_cap) : 0LL;
    const int64_t tail_off =
        use_scale_slot ? (kPerTokMaxTokens * static_cast<int64_t>(kPerTokHiddenSize)) : 0LL;
    const int64_t parity_base =
        arena_base + parity * static_cast<int64_t>(world_size) * rank_stride + tail_off;
    const int64_t slot_off = parity_base + static_cast<int64_t>(rank) * rank_stride;
    const int32_t flag_row_off =
        use_scale_slot
            ? (2 * world_size +
               (static_cast<int32_t>(parity) * kPerTokFlagSlots + kPerTokScaleFlagSlot) * world_size)
            : (static_cast<int32_t>(parity) * world_size);

    for (int32_t step = 1; step < world_size; ++step) {
        const int32_t dst_rank = rank ^ step;
        __half* dst =
            reinterpret_cast<__half*>(static_cast<uintptr_t>(peer_buf_ptrs[dst_rank])) + slot_off;
        for (int64_t i = tid; i < local_elems; i += kArThreads) {
            dst[i] = local_input[i];
        }
    }

    per_tok_p2p_barrier_advance(
        peer_flag_ptrs, local_flags, epoch_ptr, next_epoch,
        flag_row_off, epoch_slot, world_size, rank);

    const __half* stage_base = local_staging + parity_base;
    const int64_t out_row = static_cast<int64_t>(world_size) * local_row_elems;
    for (int64_t i = tid; i < local_elems; i += kArThreads) {
        const int64_t row = i / local_row_elems;
        const int64_t col = i - row * local_row_elems;
        const int64_t row_base = row * out_row;
        for (int32_t p = 0; p < world_size; ++p) {
            const __half val =
                (p == rank) ? local_input[i]
                            : ldcg_half(stage_base + static_cast<int64_t>(p) * rank_stride + i);
            output[row_base + static_cast<int64_t>(p) * local_row_elems + col] = val;
        }
    }
}

__global__ __launch_bounds__(kArThreads)
void p2p_allgather_unpack_fp16_vec8_kernel(
    const uint4* __restrict__ local_staging_v,
    const uint64_t* __restrict__ epoch_ptr,
    uint4* __restrict__ output_v,
    int64_t num_rows,
    int32_t local_row_vec8,
    int32_t world_size) {
    const uint64_t cur_epoch = epoch_ptr[0];
    const int64_t parity = static_cast<int64_t>(cur_epoch & 1ULL);
    const int64_t local_elems_v = num_rows * static_cast<int64_t>(local_row_vec8);
    const int64_t slot_stride_v = p2p_fp16_slot_stride(epoch_ptr, local_elems_v << 3) >> 3;
    const uint4* stage_base_v = local_staging_v + parity * world_size * slot_stride_v;
    const int64_t out_row_v = static_cast<int64_t>(world_size) * local_row_vec8;

    const int64_t tid = static_cast<int64_t>(blockIdx.x) * kArThreads + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * kArThreads;
    for (int64_t i = tid; i < local_elems_v; i += stride) {
        const int64_t row = i / local_row_vec8;
        const int64_t col = i - row * local_row_vec8;
        const int64_t row_base = row * out_row_v;
        for (int32_t p = 0; p < world_size; ++p) {
            output_v[row_base + static_cast<int64_t>(p) * local_row_vec8 + col] =
                __ldcg(stage_base_v + static_cast<int64_t>(p) * slot_stride_v + i);
        }
    }
}

__global__ __launch_bounds__(kArThreads)
void p2p_allgather_unpack_fp16_scalar_kernel(
    const __half* __restrict__ local_staging,
    const uint64_t* __restrict__ epoch_ptr,
    __half* __restrict__ output,
    int64_t num_rows,
    int32_t local_row_elems,
    int32_t world_size) {
    const uint64_t cur_epoch = epoch_ptr[0];
    const int64_t parity = static_cast<int64_t>(cur_epoch & 1ULL);
    const int64_t local_elems = num_rows * static_cast<int64_t>(local_row_elems);
    const int64_t slot_stride = p2p_fp16_slot_stride(epoch_ptr, local_elems);
    const __half* stage_base = local_staging + parity * world_size * slot_stride;
    const int64_t out_row = static_cast<int64_t>(world_size) * local_row_elems;

    const int64_t tid = static_cast<int64_t>(blockIdx.x) * kArThreads + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * kArThreads;
    for (int64_t i = tid; i < local_elems; i += stride) {
        const int64_t row = i / local_row_elems;
        const int64_t col = i - row * local_row_elems;
        const int64_t row_base = row * out_row;
        for (int32_t p = 0; p < world_size; ++p) {
            output[row_base + static_cast<int64_t>(p) * local_row_elems + col] =
                ldcg_half(stage_base + static_cast<int64_t>(p) * slot_stride + i);
        }
    }
}

// =========================================================================
// R1A-4A: 2-Stage Hierarchical PIX+NODE Direct UVA P2P AllReduce
//         (Intra-PIX Reduce-Scatter -> Cross-RC Exchange -> Intra-PIX AllGather)
//
// Supported topologies (world_size > pix_group_size):
//   - world_size=4, pix_group_size=2 (4xT10 Switchtec PIX pairs {0,1}, {2,3}):
//       Cross-RC traffic = ONLY 0.5x payload per GPU (6x less than all-to-all,
//       3x less than NCCL Ring across Root Complex!).
//   - world_size=8, pix_group_size=2 (4 PIX pairs):
//       Cross-RC traffic = 1.5x payload per GPU (vs 7x all-to-all).
//   - world_size=8, pix_group_size=4 (2 PIX quads):
//       Cross-RC traffic = ONLY 0.25x payload per GPU!
//
// Staging layout inside local_staging[parity * world_size * slot_stride] (FP16),
// where slot_stride = (epoch[1] & ~7) when >= elems, else elems:
//   Region S1 [0 .. pix * slice_stride):                 intra-PIX recv slots
//   Region S2 [pix * slice_stride .. (pix+num_rc)*s):    cross-RC recv + self S1
//   Region S3 [(pix+num_rc)*s .. (2*pix+num_rc)*s):      contiguous final [0..elems)
//
// Disjoint flag slots inside existing local_flags[parity * world_size + slot]:
//   Stage 1 (intra-PIX RS):  slot = src_rank          (src_rank ^ dst in {1..pix-1})
//   Stage 2 (cross-RC exch): slot = src_rank          (src_rank ^ dst = k*pix, k>=1)
//   Stage 3 (intra-PIX AG):  slot = src_rank ^ pix    (disjoint diagonal slots!)
// Strictly 0 B LMEM, zero CPU syncs, 100% CUDA Graph replay & back-to-back safe.
// =========================================================================

__host__ __forceinline__ bool is_hier_8gpu_topo(
    int32_t world_size,
    int32_t pix_group_size) {
    return (world_size == 8) && (pix_group_size == 2 || pix_group_size == 4);
}

__host__ __forceinline__ bool can_use_hier_pix_node(
    int64_t elems,
    int32_t world_size,
    int32_t pix_group_size) {
    const bool valid_topo =
        (world_size == 4 && pix_group_size == 2) ||
        is_hier_8gpu_topo(world_size, pix_group_size);
    if (!valid_topo) {
        return false;
    }
    // Preserve exact 4xT10 decode fast path (<= 32768 elems uses 1-CTA / per-token CTA);
    // on 8xT10 (pix=4 dual-RC or pix=2 pairs), allow hierarchical PIX+NODE even for unaligned
    // small payloads once the staging fit check passes.
    if (world_size == 4 && elems <= kSingleCtaMaxFp16Elems) {
        return false;
    }
    const int32_t num_rc = world_size / pix_group_size;
    const int64_t slice_stride = hier_slice_stride(elems, pix_group_size);
    const int64_t total_slots = static_cast<int64_t>(2 * pix_group_size + num_rc);
    return (total_slots * slice_stride) <= (static_cast<int64_t>(world_size) * elems);
}

// =========================================================================
// R2-05B: Single-Launch 8-GPU 2-Level PIX+NODE Decode Kernels
//         (Intra-PIX RS -> Cross-NODE 1-to-1 Exchange -> Intra-PIX Broadcast
//          + optional Fused Residual RMSNorm / HC Combine Norm in 1 launch!)
//
// Staging layout per parity for world_size == 8, pix in {2, 4} (pix + num_rc == 6 < 8):
//   Slots [0 .. pix):             Stage 1 intra-PIX RS recv (indexed by sender_lane)
//   Slots [pix .. pix + num_rc):  Stage 2 cross-NODE recv   (indexed by sender_rc_group)
//   Slot  [pix + num_rc] (= 6):   Stage 3 intra-PIX AG recv (contiguous full row / tensor)
//
// Flag slots inside disjoint flag_row_off + [0 .. 7]:
//   Stage 1 (intra-PIX):  slot = src_rank         (g == rc_group, l != my_lane)
//   Stage 2 (cross-NODE): slot = src_rank         (g != rc_group, l == my_lane)
//   Stage 3 (intra-PIX):  slot = src_rank ^ pix   (g == rc_group ^ 1, l != my_lane)
// Strictly 0 B LMEM, __ldcg on all remote reads, 100% CUDA Graph replay safe!
// =========================================================================
__device__ __forceinline__ void cta_hier_s1_barrier(
    const uint64_t* __restrict__ peer_flag_ptrs,
    uint32_t* __restrict__ local_flags,
    uint32_t next_epoch,
    int32_t flag_row_off,
    int32_t rank,
    int32_t pix) {
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t pix_shift = (pix == 4) ? 2 : 1;
    const int32_t rc_group = rank >> pix_shift;
    const int32_t my_lane = rank & (pix - 1);

    __threadfence_system();
    __syncthreads();

    if (tid < 32) {
        if (tid >= 1 && tid < pix) {
            const int32_t peer = (rc_group << pix_shift) + (my_lane ^ tid);
            uint32_t* dst_flags =
                reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(peer_flag_ptrs[peer]));
            store_release_system(dst_flags + flag_row_off + rank, next_epoch);
        }
        __syncwarp();
        if (tid >= 1 && tid < pix) {
            const int32_t src_rank = (rc_group << pix_shift) + (my_lane ^ tid);
            if (!wait_for_epoch(local_flags + flag_row_off + src_rank, next_epoch)) {
                asm volatile("trap;");
            }
        }
        __syncwarp();
    }
    __syncthreads();
}

__device__ __forceinline__ void cta_hier_s2_barrier(
    const uint64_t* __restrict__ peer_flag_ptrs,
    uint32_t* __restrict__ local_flags,
    uint32_t next_epoch,
    int32_t flag_row_off,
    int32_t world_size,
    int32_t rank,
    int32_t pix) {
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t pix_shift = (pix == 4) ? 2 : 1;
    const int32_t rc_group = rank >> pix_shift;
    const int32_t my_lane = rank & (pix - 1);
    const int32_t num_rc = world_size >> pix_shift;

    __threadfence_system();
    __syncthreads();

    if (tid < 32) {
        if (tid >= 1 && tid < num_rc) {
            const int32_t peer = ((rc_group ^ tid) << pix_shift) + my_lane;
            uint32_t* dst_flags =
                reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(peer_flag_ptrs[peer]));
            store_release_system(dst_flags + flag_row_off + rank, next_epoch);
        }
        __syncwarp();
        if (tid >= 1 && tid < num_rc) {
            const int32_t src_rank = ((rc_group ^ tid) << pix_shift) + my_lane;
            if (!wait_for_epoch(local_flags + flag_row_off + src_rank, next_epoch)) {
                asm volatile("trap;");
            }
        }
        __syncwarp();
    }
    __syncthreads();
}

__device__ __forceinline__ void cta_hier_s3_barrier_advance(
    const uint64_t* __restrict__ peer_flag_ptrs,
    uint32_t* __restrict__ local_flags,
    uint64_t* __restrict__ epoch_ptr,
    uint32_t next_epoch,
    int32_t flag_row_off,
    int32_t epoch_slot,
    int32_t rank,
    int32_t pix) {
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t pix_shift = (pix == 4) ? 2 : 1;
    const int32_t rc_group = rank >> pix_shift;
    const int32_t my_lane = rank & (pix - 1);
    const int32_t my_s3_slot = rank ^ pix;

    __threadfence_system();
    __syncthreads();

    if (tid < 32) {
        if (tid >= 1 && tid < pix) {
            const int32_t peer = (rc_group << pix_shift) + (my_lane ^ tid);
            uint32_t* dst_flags =
                reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(peer_flag_ptrs[peer]));
            store_release_system(dst_flags + flag_row_off + my_s3_slot, next_epoch);
        }
        __syncwarp();
        if (tid >= 1 && tid < pix) {
            const int32_t src_rank = (rc_group << pix_shift) + (my_lane ^ tid);
            const int32_t src_s3_slot = src_rank ^ pix;
            if (!wait_for_epoch(local_flags + flag_row_off + src_s3_slot, next_epoch)) {
                asm volatile("trap;");
            }
        }
        __syncwarp();
    }
    __syncthreads();
    if (tid == 0) {
        epoch_ptr[epoch_slot] = static_cast<uint64_t>(next_epoch);
    }
}

// Shared Stages 1-3 for 8-GPU 2-level PIX+NODE per-token CTA kernels (H == 2048, T <= 16).
// Returns this thread's reduced slice by value when `per_tok == true` (zero address-taken stack,
// zero local S2/S3 writes); when `per_tok == false`, populates local slot `pix + num_rc`.
__device__ __forceinline__ uint4 cta_hier_per_tok_stages123_vec8(
    const uint4* local_input_v,
    const uint64_t* __restrict__ peer_buf_ptrs,
    const uint64_t* __restrict__ peer_flag_ptrs,
    uint4* local_staging_v,
    uint32_t* __restrict__ local_flags,
    uint64_t* __restrict__ epoch_ptr,
    bool per_tok,
    int32_t t_start,
    int32_t t_end,
    int32_t epoch_slot,
    uint32_t next_epoch,
    int64_t parity_base_v,
    int64_t rank_stride_v,
    int32_t flag_row_off,
    int32_t world_size,
    int32_t rank,
    int32_t pix) {
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    // Caller precondition `is_hier_8gpu_topo`: world_size == 8, pix in {2, 4} (power-of-two shifts
    // eliminate 5 runtime int32 divisions and cut peak register pressure well below 64 -> 0 B STACK).
    const int32_t pix_shift = (pix == 4) ? 2 : 1;
    const int32_t rc_group = rank >> pix_shift;
    const int32_t my_lane = rank & (pix - 1);
    const int32_t num_rc = world_size >> pix_shift;
    const int32_t slice_shift = 8 - pix_shift;  // kPerTokHiddenVec8 == 256 == (1 << 8)
    const int32_t elem_lane = tid >> slice_shift;
    const int32_t elem_off = tid & ((1 << slice_shift) - 1);
    uint4* stage_base_v = local_staging_v + parity_base_v;

    // Stage 1: Intra-PIX Reduce-Scatter Push (each warp writes contiguously to ONE same-Switch peer!).
    uint4 my_in = make_uint4(0u, 0u, 0u, 0u);
    if (per_tok) {
        my_in = local_input_v[(t_start << 8) + tid];
        if (elem_lane != my_lane) {
            const int32_t dst_rank = (rc_group << pix_shift) + elem_lane;
            uint4* dst_v =
                reinterpret_cast<uint4*>(static_cast<uintptr_t>(peer_buf_ptrs[dst_rank])) +
                parity_base_v + static_cast<int64_t>(my_lane) * rank_stride_v +
                (t_start << 8);
            dst_v[elem_off] = my_in;
        }
    } else if (elem_lane != my_lane) {
        const int32_t dst_rank = (rc_group << pix_shift) + elem_lane;
        uint4* dst_base_v =
            reinterpret_cast<uint4*>(static_cast<uintptr_t>(peer_buf_ptrs[dst_rank])) +
            parity_base_v + static_cast<int64_t>(my_lane) * rank_stride_v;
        for (int32_t t = t_start; t < t_end; ++t) {
            const int32_t tok_base = t << 8;
            dst_base_v[tok_base + elem_off] = local_input_v[tok_base + tid];
        }
    }

    cta_hier_s1_barrier(peer_flag_ptrs, local_flags, next_epoch, flag_row_off, rank, pix);

    // Stage 2: Intra-PIX FP32 Reduce + Cross-NODE Exchange Push (only 1/pix payload crosses RC!).
    uint4 reg_pix_sum = make_uint4(0u, 0u, 0u, 0u);
    if (elem_lane == my_lane) {
        for (int32_t t = t_start; t < t_end; ++t) {
            const int32_t tok_base = t << 8;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
            for (int32_t p = 0; p < pix; ++p) {
                const uint4 raw =
                    (p == my_lane)
                        ? (per_tok ? my_in : local_input_v[tok_base + tid])
                        : __ldcg(stage_base_v + static_cast<int64_t>(p) * rank_stride_v +
                                 tok_base + elem_off);
                {
                    const float2 f = __half22float2(u32_to_half2(raw.x));
                    a0 += f.x;
                    a1 += f.y;
                }
                {
                    const float2 f = __half22float2(u32_to_half2(raw.y));
                    a2 += f.x;
                    a3 += f.y;
                }
                {
                    const float2 f = __half22float2(u32_to_half2(raw.z));
                    a4 += f.x;
                    a5 += f.y;
                }
                {
                    const float2 f = __half22float2(u32_to_half2(raw.w));
                    a6 += f.x;
                    a7 += f.y;
                }
            }
            uint4 pix_sum;
            pix_sum.x = half2_to_u32(__float22half2_rn(make_float2(a0, a1)));
            pix_sum.y = half2_to_u32(__float22half2_rn(make_float2(a2, a3)));
            pix_sum.z = half2_to_u32(__float22half2_rn(make_float2(a4, a5)));
            pix_sum.w = half2_to_u32(__float22half2_rn(make_float2(a6, a7)));

            const int64_t s2_slot_off =
                static_cast<int64_t>(pix + rc_group) * rank_stride_v + tok_base + elem_off;
            for (int32_t step = 1; step < num_rc; ++step) {
                const int32_t dst_rank = ((rc_group ^ step) << pix_shift) + my_lane;
                uint4* dst_v =
                    reinterpret_cast<uint4*>(static_cast<uintptr_t>(peer_buf_ptrs[dst_rank])) +
                    parity_base_v + s2_slot_off;
                dst_v[0] = pix_sum;
            }
            if (per_tok) {
                reg_pix_sum = pix_sum;
            } else {
                stage_base_v[s2_slot_off] = pix_sum;
            }
        }
    }

    cta_hier_s2_barrier(
        peer_flag_ptrs, local_flags, next_epoch, flag_row_off, world_size, rank, pix);

    // Stage 3: Cross-NODE FP32 Reduce + Intra-PIX Broadcast Push.
    uint4 reg_final_out = make_uint4(0u, 0u, 0u, 0u);
    if (elem_lane == my_lane) {
        const int64_t s3_slot_base = static_cast<int64_t>(pix + num_rc) * rank_stride_v;
        for (int32_t t = t_start; t < t_end; ++t) {
            const int32_t tok_base = t << 8;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
            for (int32_t g = 0; g < num_rc; ++g) {
                const int64_t g_off =
                    static_cast<int64_t>(pix + g) * rank_stride_v + tok_base + elem_off;
                const uint4 raw = (g == rc_group && per_tok) ? reg_pix_sum : __ldcg(stage_base_v + g_off);
                {
                    const float2 f = __half22float2(u32_to_half2(raw.x));
                    a0 += f.x;
                    a1 += f.y;
                }
                {
                    const float2 f = __half22float2(u32_to_half2(raw.y));
                    a2 += f.x;
                    a3 += f.y;
                }
                {
                    const float2 f = __half22float2(u32_to_half2(raw.z));
                    a4 += f.x;
                    a5 += f.y;
                }
                {
                    const float2 f = __half22float2(u32_to_half2(raw.w));
                    a6 += f.x;
                    a7 += f.y;
                }
            }
            uint4 final_v;
            final_v.x = half2_to_u32(__float22half2_rn(make_float2(a0, a1)));
            final_v.y = half2_to_u32(__float22half2_rn(make_float2(a2, a3)));
            final_v.z = half2_to_u32(__float22half2_rn(make_float2(a4, a5)));
            final_v.w = half2_to_u32(__float22half2_rn(make_float2(a6, a7)));

            const int64_t dst_off = s3_slot_base + tok_base + tid;
            for (int32_t step = 1; step < pix; ++step) {
                const int32_t dst_rank = (rc_group << pix_shift) + (my_lane ^ step);
                uint4* dst_v =
                    reinterpret_cast<uint4*>(static_cast<uintptr_t>(peer_buf_ptrs[dst_rank])) +
                    parity_base_v + dst_off;
                dst_v[0] = final_v;
            }
            if (per_tok) {
                reg_final_out = final_v;
            } else {
                stage_base_v[dst_off] = final_v;
            }
        }
    }

    cta_hier_s3_barrier_advance(
        peer_flag_ptrs, local_flags, epoch_ptr, next_epoch,
        flag_row_off, epoch_slot, rank, pix);
    return reg_final_out;
}

// 8-GPU 2-Level PIX+NODE Per-Token Multi-CTA Pure FP16 AllReduce (1 <= T <= 16, H == 2048).
__global__ __launch_bounds__(kArThreads, 1)
void p2p_hier_per_tok_cta_pure_ar_fp16_vec8_kernel(
    const uint4* local_input_v,
    const uint64_t* __restrict__ peer_buf_ptrs,
    const uint64_t* __restrict__ peer_flag_ptrs,
    uint4* local_staging_v,
    uint32_t* __restrict__ local_flags,
    uint64_t* __restrict__ epoch_ptr,
    uint4* output_v,
    int64_t num_tokens,
    int32_t world_size,
    int32_t rank,
    int32_t pix) {
    const bool per_tok = p2p_has_per_tok_arena(epoch_ptr);
    if (!per_tok && blockIdx.x != 0) {
        return;
    }

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t t_start = per_tok ? static_cast<int32_t>(blockIdx.x) : 0;
    const int32_t t_end = per_tok ? (t_start + 1) : static_cast<int32_t>(num_tokens);
    const int32_t epoch_slot = per_tok ? (2 + t_start) : 0;
    const uint32_t next_epoch =
        sm75_next_epoch_nonzero(static_cast<uint32_t>(epoch_ptr[epoch_slot]));
    const int32_t parity_i32 = static_cast<int32_t>(next_epoch & 1u);
    const int64_t legacy_cap_v = static_cast<int64_t>((epoch_ptr[1] & kP2pCapMask) >> 3);
    const int64_t rank_stride_v =
        per_tok ? kPerTokArenaSlotVec8
                : (p2p_fp16_slot_stride(epoch_ptr, num_tokens * kPerTokHiddenSize) >> 3);
    const int64_t arena_base_v =
        per_tok ? (2LL * static_cast<int64_t>(world_size) * legacy_cap_v) : 0LL;
    const int64_t parity_base_v =
        arena_base_v + static_cast<int64_t>(parity_i32) * static_cast<int64_t>(world_size) * rank_stride_v;
    const int32_t flag_row_off =
        per_tok
            ? (2 * world_size + (parity_i32 * kPerTokFlagSlots + t_start) * world_size)
            : (parity_i32 * world_size);

    const uint4 reg_final = cta_hier_per_tok_stages123_vec8(
        local_input_v, peer_buf_ptrs, peer_flag_ptrs, local_staging_v, local_flags, epoch_ptr,
        per_tok, t_start, t_end, epoch_slot, next_epoch, parity_base_v, rank_stride_v,
        flag_row_off, world_size, rank, pix);

    const int32_t pix_shift = (pix == 4) ? 2 : 1;
    const int32_t my_lane = rank & (pix - 1);
    const int32_t num_rc = world_size >> pix_shift;
    const int32_t elem_lane = tid >> (8 - pix_shift);
    const uint4* s3_base_v =
        local_staging_v + parity_base_v + static_cast<int64_t>(pix + num_rc) * rank_stride_v;

    for (int32_t t = t_start; t < t_end; ++t) {
        const int32_t tok_off = (t << 8) + tid;
        output_v[tok_off] =
            (per_tok && elem_lane == my_lane) ? reg_final : __ldcg(s3_base_v + tok_off);
    }
}

// 8-GPU 2-Level PIX+NODE Per-Token Multi-CTA Fused AllReduce + Residual + RMSNorm (H == 2048).
__global__ __launch_bounds__(kArThreads, 1)
void p2p_hier_per_tok_cta_residual_rmsnorm_fp16_vec8_kernel(
    const uint4* local_input_v,
    const uint64_t* __restrict__ peer_buf_ptrs,
    const uint64_t* __restrict__ peer_flag_ptrs,
    uint4* local_staging_v,
    uint32_t* __restrict__ local_flags,
    uint64_t* __restrict__ epoch_ptr,
    uint4* local_residual_v,
    const uint4* __restrict__ rmsnorm_weight_v,
    uint4* output_v,
    int64_t num_tokens,
    int32_t world_size,
    int32_t rank,
    int32_t pix,
    float eps) {
    __shared__ float s_warps[kArWarps];
    __shared__ float s_rrms;

    const bool per_tok = p2p_has_per_tok_arena(epoch_ptr);
    if (!per_tok && blockIdx.x != 0) {
        return;
    }

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t t_start = per_tok ? static_cast<int32_t>(blockIdx.x) : 0;
    const int32_t t_end = per_tok ? (t_start + 1) : static_cast<int32_t>(num_tokens);
    const int32_t epoch_slot = per_tok ? (2 + t_start) : 0;
    const uint32_t next_epoch =
        sm75_next_epoch_nonzero(static_cast<uint32_t>(epoch_ptr[epoch_slot]));
    const int32_t parity_i32 = static_cast<int32_t>(next_epoch & 1u);
    const int64_t legacy_cap_v = static_cast<int64_t>((epoch_ptr[1] & kP2pCapMask) >> 3);
    const int64_t rank_stride_v =
        per_tok ? kPerTokArenaSlotVec8
                : (p2p_fp16_slot_stride(epoch_ptr, num_tokens * kPerTokHiddenSize) >> 3);
    const int64_t arena_base_v =
        per_tok ? (2LL * static_cast<int64_t>(world_size) * legacy_cap_v) : 0LL;
    const int64_t parity_base_v =
        arena_base_v + static_cast<int64_t>(parity_i32) * static_cast<int64_t>(world_size) * rank_stride_v;
    const int32_t flag_row_off =
        per_tok
            ? (2 * world_size + (parity_i32 * kPerTokFlagSlots + t_start) * world_size)
            : (parity_i32 * world_size);

    const uint4 reg_final = cta_hier_per_tok_stages123_vec8(
        local_input_v, peer_buf_ptrs, peer_flag_ptrs, local_staging_v, local_flags, epoch_ptr,
        per_tok, t_start, t_end, epoch_slot, next_epoch, parity_base_v, rank_stride_v,
        flag_row_off, world_size, rank, pix);

    const int32_t pix_shift = (pix == 4) ? 2 : 1;
    const int32_t my_lane = rank & (pix - 1);
    const int32_t num_rc = world_size >> pix_shift;
    const int32_t elem_lane = tid >> (8 - pix_shift);
    const uint4* s3_base_v =
        local_staging_v + parity_base_v + static_cast<int64_t>(pix + num_rc) * rank_stride_v;
    const uint4 wraw = rmsnorm_weight_v[tid];
    const float2 w0 = __half22float2(u32_to_half2(wraw.x));
    const float2 w1 = __half22float2(u32_to_half2(wraw.y));
    const float2 w2 = __half22float2(u32_to_half2(wraw.z));
    const float2 w3 = __half22float2(u32_to_half2(wraw.w));

    for (int32_t t = t_start; t < t_end; ++t) {
        const int32_t tok_off = (t << 8) + tid;
        const uint4 braw =
            (per_tok && elem_lane == my_lane) ? reg_final : __ldcg(s3_base_v + tok_off);
        float a0, a1, a2, a3, a4, a5, a6, a7;
        {
            const float2 f = __half22float2(u32_to_half2(braw.x));
            a0 = f.x;
            a1 = f.y;
        }
        {
            const float2 f = __half22float2(u32_to_half2(braw.y));
            a2 = f.x;
            a3 = f.y;
        }
        {
            const float2 f = __half22float2(u32_to_half2(braw.z));
            a4 = f.x;
            a5 = f.y;
        }
        {
            const float2 f = __half22float2(u32_to_half2(braw.w));
            a6 = f.x;
            a7 = f.y;
        }

        if (local_residual_v != nullptr) {
            const uint4 rraw = local_residual_v[tok_off];
            uint4 rnew;
            {
                const float2 r = __half22float2(u32_to_half2(rraw.x));
                a0 += r.x;
                a1 += r.y;
                rnew.x = half2_to_u32(__float22half2_rn(make_float2(a0, a1)));
            }
            {
                const float2 r = __half22float2(u32_to_half2(rraw.y));
                a2 += r.x;
                a3 += r.y;
                rnew.y = half2_to_u32(__float22half2_rn(make_float2(a2, a3)));
            }
            {
                const float2 r = __half22float2(u32_to_half2(rraw.z));
                a4 += r.x;
                a5 += r.y;
                rnew.z = half2_to_u32(__float22half2_rn(make_float2(a4, a5)));
            }
            {
                const float2 r = __half22float2(u32_to_half2(rraw.w));
                a6 += r.x;
                a7 += r.y;
                rnew.w = half2_to_u32(__float22half2_rn(make_float2(a6, a7)));
            }
            local_residual_v[tok_off] = rnew;
        }
        const float sq = a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3 +
                         a4 * a4 + a5 * a5 + a6 * a6 + a7 * a7;
        const float total_sq = block_reduce_sum(sq, s_warps);
        if (tid == 0) {
            s_rrms = rsqrtf(total_sq / static_cast<float>(kPerTokHiddenSize) + eps);
        }
        __syncthreads();
        const float rrms = s_rrms;

        uint4 out_v;
        out_v.x = half2_to_u32(__float22half2_rn(make_float2(a0 * rrms * w0.x, a1 * rrms * w0.y)));
        out_v.y = half2_to_u32(__float22half2_rn(make_float2(a2 * rrms * w1.x, a3 * rrms * w1.y)));
        out_v.z = half2_to_u32(__float22half2_rn(make_float2(a4 * rrms * w2.x, a5 * rrms * w2.y)));
        out_v.w = half2_to_u32(__float22half2_rn(make_float2(a6 * rrms * w3.x, a7 * rrms * w3.y)));
        output_v[tok_off] = out_v;
        if (t + 1 < t_end) {
            __syncthreads();
        }
    }
}

// 8-GPU 2-Level PIX+NODE Per-Token Multi-CTA Fused AllReduce + HC Combine Norm (H == 2048).
__global__ __launch_bounds__(kArThreads, 1)
void p2p_hier_per_tok_cta_hc_combine_norm_fp16_vec8_kernel(
    const uint4* local_input_v,
    uint4* out_ar_v,
    const uint64_t* __restrict__ peer_buf_ptrs,
    const uint64_t* __restrict__ peer_flag_ptrs,
    uint4* local_staging_v,
    uint32_t* __restrict__ local_flags,
    uint64_t* __restrict__ epoch_ptr,
    const uint4* residual_v,
    const __half* __restrict__ inj_logits,
    const uint4* __restrict__ norm_w_v,
    uint4* out_res_v,
    uint4* __restrict__ out_xn_v,
    int64_t num_tokens,
    int32_t hc_count,
    int32_t world_size,
    int32_t rank,
    int32_t pix,
    float eps) {
    __shared__ float s_warps[kArWarps];
    __shared__ float s_rrms;

    const bool per_tok = p2p_has_per_tok_arena(epoch_ptr);
    if (!per_tok && blockIdx.x != 0) {
        return;
    }

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t t_start = per_tok ? static_cast<int32_t>(blockIdx.x) : 0;
    const int32_t t_end = per_tok ? (t_start + 1) : static_cast<int32_t>(num_tokens);
    const int32_t epoch_slot = per_tok ? (2 + t_start) : 0;
    const uint32_t next_epoch =
        sm75_next_epoch_nonzero(static_cast<uint32_t>(epoch_ptr[epoch_slot]));
    const int32_t parity_i32 = static_cast<int32_t>(next_epoch & 1u);
    const int64_t legacy_cap_v = static_cast<int64_t>((epoch_ptr[1] & kP2pCapMask) >> 3);
    const int64_t rank_stride_v =
        per_tok ? kPerTokArenaSlotVec8
                : (p2p_fp16_slot_stride(epoch_ptr, num_tokens * kPerTokHiddenSize) >> 3);
    const int64_t arena_base_v =
        per_tok ? (2LL * static_cast<int64_t>(world_size) * legacy_cap_v) : 0LL;
    const int64_t parity_base_v =
        arena_base_v + static_cast<int64_t>(parity_i32) * static_cast<int64_t>(world_size) * rank_stride_v;
    const int32_t flag_row_off =
        per_tok
            ? (2 * world_size + (parity_i32 * kPerTokFlagSlots + t_start) * world_size)
            : (parity_i32 * world_size);

    const uint4 reg_final = cta_hier_per_tok_stages123_vec8(
        local_input_v, peer_buf_ptrs, peer_flag_ptrs, local_staging_v, local_flags, epoch_ptr,
        per_tok, t_start, t_end, epoch_slot, next_epoch, parity_base_v, rank_stride_v,
        flag_row_off, world_size, rank, pix);

    const int32_t pix_shift = (pix == 4) ? 2 : 1;
    const int32_t my_lane = rank & (pix - 1);
    const int32_t num_rc = world_size >> pix_shift;
    const int32_t elem_lane = tid >> (8 - pix_shift);
    const uint4* s3_base_v =
        local_staging_v + parity_base_v + static_cast<int64_t>(pix + num_rc) * rank_stride_v;
    const bool do_norm = (out_xn_v != nullptr && norm_w_v != nullptr);

    for (int32_t t = t_start; t < t_end; ++t) {
        const int32_t tok_off = (t << 8) + tid;
        const uint4 braw =
            (per_tok && elem_lane == my_lane) ? reg_final : __ldcg(s3_base_v + tok_off);
        if (out_ar_v != nullptr) {
            out_ar_v[tok_off] = braw;
        }
        const float2 bf0 = __half22float2(u32_to_half2(braw.x));
        const float2 bf1 = __half22float2(u32_to_half2(braw.y));
        const float2 bf2 = __half22float2(u32_to_half2(braw.z));
        const float2 bf3 = __half22float2(u32_to_half2(braw.w));

        for (int32_t s = 0; s < hc_count; ++s) {
            const float inj = hc_inj_scale_f32(inj_logits, static_cast<int64_t>(t), s, hc_count);
            const int64_t ts_off = (static_cast<int64_t>(t) * hc_count + s) * kPerTokHiddenVec8;

            const uint4 rraw = residual_v[ts_off + tid];
            __half2 rh0, rh1, rh2, rh3;
            {
                const float2 r = __half22float2(u32_to_half2(rraw.x));
                rh0 = __float22half2_rn(make_float2(r.x + inj * bf0.x, r.y + inj * bf0.y));
            }
            {
                const float2 r = __half22float2(u32_to_half2(rraw.y));
                rh1 = __float22half2_rn(make_float2(r.x + inj * bf1.x, r.y + inj * bf1.y));
            }
            {
                const float2 r = __half22float2(u32_to_half2(rraw.z));
                rh2 = __float22half2_rn(make_float2(r.x + inj * bf2.x, r.y + inj * bf2.y));
            }
            {
                const float2 r = __half22float2(u32_to_half2(rraw.w));
                rh3 = __float22half2_rn(make_float2(r.x + inj * bf3.x, r.y + inj * bf3.y));
            }
            if (out_res_v != nullptr) {
                uint4 res_v;
                res_v.x = half2_to_u32(rh0);
                res_v.y = half2_to_u32(rh1);
                res_v.z = half2_to_u32(rh2);
                res_v.w = half2_to_u32(rh3);
                out_res_v[ts_off + tid] = res_v;
            }
            if (do_norm) {
                const float2 hf0 = __half22float2(rh0);
                const float2 hf1 = __half22float2(rh1);
                const float2 hf2 = __half22float2(rh2);
                const float2 hf3 = __half22float2(rh3);
                const float sq = hf0.x * hf0.x + hf0.y * hf0.y + hf1.x * hf1.x + hf1.y * hf1.y +
                                 hf2.x * hf2.x + hf2.y * hf2.y + hf3.x * hf3.x + hf3.y * hf3.y;
                const float total_sq = block_reduce_sum(sq, s_warps);
                if (tid == 0) {
                    s_rrms = rsqrtf(total_sq / static_cast<float>(kPerTokHiddenSize) + eps);
                }
                __syncthreads();
                const float rrms = s_rrms;
                const uint4 wraw = norm_w_v[static_cast<int64_t>(s) * kPerTokHiddenVec8 + tid];
                uint4 xn_v;
                {
                    const float2 w = __half22float2(u32_to_half2(wraw.x));
                    xn_v.x = half2_to_u32(__float22half2_rn(make_float2(
                        hf0.x * rrms * (1.0f + w.x), hf0.y * rrms * (1.0f + w.y))));
                }
                {
                    const float2 w = __half22float2(u32_to_half2(wraw.y));
                    xn_v.y = half2_to_u32(__float22half2_rn(make_float2(
                        hf1.x * rrms * (1.0f + w.x), hf1.y * rrms * (1.0f + w.y))));
                }
                {
                    const float2 w = __half22float2(u32_to_half2(wraw.z));
                    xn_v.z = half2_to_u32(__float22half2_rn(make_float2(
                        hf2.x * rrms * (1.0f + w.x), hf2.y * rrms * (1.0f + w.y))));
                }
                {
                    const float2 w = __half22float2(u32_to_half2(wraw.w));
                    xn_v.w = half2_to_u32(__float22half2_rn(make_float2(
                        hf3.x * rrms * (1.0f + w.x), hf3.y * rrms * (1.0f + w.y))));
                }
                out_xn_v[ts_off + tid] = xn_v;
                if (s + 1 < hc_count || t + 1 < t_end) {
                    __syncthreads();
                }
            }
        }
    }
}

// Shared Stages 1-3 for 8-GPU 2-level PIX+NODE single-CTA kernels (elems <= 32768, arbitrary H % 8 == 0).
// Populates contiguous `[0..elems_vec8)` in `local_staging_v[parity, pix + num_rc]` (slot 6 < 8).
__device__ __forceinline__ const uint4* cta_hier_single_cta_stages123_vec8(
    const uint4* local_input_v,
    const uint64_t* __restrict__ peer_buf_ptrs,
    const uint64_t* __restrict__ peer_flag_ptrs,
    uint4* local_staging_v,
    uint32_t* __restrict__ local_flags,
    uint64_t* __restrict__ epoch_ptr,
    int64_t elems_vec8,
    int32_t world_size,
    int32_t rank,
    int32_t pix) {
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const uint32_t next_epoch = sm75_next_epoch_nonzero(static_cast<uint32_t>(epoch_ptr[0]));
    const int64_t parity = static_cast<int64_t>(next_epoch & 1u);
    const int64_t slot_stride_v = p2p_fp16_slot_stride(epoch_ptr, elems_vec8 << 3) >> 3;
    const int64_t parity_base_v = parity * static_cast<int64_t>(world_size) * slot_stride_v;
    const int32_t flag_row_off = static_cast<int32_t>(parity) * world_size;

    const int32_t rc_group = rank / pix;
    const int32_t my_lane = rank % pix;
    const int32_t num_rc = world_size / pix;
    const int64_t slice_v = (elems_vec8 + static_cast<int64_t>(pix) - 1LL) / static_cast<int64_t>(pix);
    uint4* stage_base_v = local_staging_v + parity_base_v;

    // Stage 1: Intra-PIX Reduce-Scatter Push.
    for (int32_t step = 1; step < pix; ++step) {
        const int32_t dst_lane = my_lane ^ step;
        const int64_t start = static_cast<int64_t>(dst_lane) * slice_v;
        const int64_t s_clamped = (start < elems_vec8) ? start : elems_vec8;
        const int64_t e = s_clamped + slice_v;
        const int64_t len = ((e < elems_vec8) ? e : elems_vec8) - s_clamped;
        if (len > 0) {
            const int32_t dst_rank = rc_group * pix + dst_lane;
            uint4* dst_v =
                reinterpret_cast<uint4*>(static_cast<uintptr_t>(peer_buf_ptrs[dst_rank])) +
                parity_base_v + static_cast<int64_t>(my_lane) * slot_stride_v;
            for (int64_t i = tid; i < len; i += kArThreads) {
                dst_v[i] = local_input_v[s_clamped + i];
            }
        }
    }

    cta_hier_s1_barrier(peer_flag_ptrs, local_flags, next_epoch, flag_row_off, rank, pix);

    // Stage 2: Intra-PIX FP32 Reduce + Cross-NODE Exchange Push.
    const int64_t my_start_raw = static_cast<int64_t>(my_lane) * slice_v;
    const int64_t my_start = (my_start_raw < elems_vec8) ? my_start_raw : elems_vec8;
    const int64_t my_end_raw = my_start + slice_v;
    const int64_t my_len = ((my_end_raw < elems_vec8) ? my_end_raw : elems_vec8) - my_start;
    const int64_t my_s2_off = static_cast<int64_t>(pix + rc_group) * slot_stride_v;

    if (my_len > 0) {
        for (int64_t i = tid; i < my_len; i += kArThreads) {
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
            for (int32_t p = 0; p < pix; ++p) {
                const uint4 raw =
                    (p == my_lane)
                        ? local_input_v[my_start + i]
                        : __ldcg(stage_base_v + static_cast<int64_t>(p) * slot_stride_v + i);
                const float2 f0 = __half22float2(u32_to_half2(raw.x));
                const float2 f1 = __half22float2(u32_to_half2(raw.y));
                const float2 f2 = __half22float2(u32_to_half2(raw.z));
                const float2 f3 = __half22float2(u32_to_half2(raw.w));
                a0 += f0.x;
                a1 += f0.y;
                a2 += f1.x;
                a3 += f1.y;
                a4 += f2.x;
                a5 += f2.y;
                a6 += f3.x;
                a7 += f3.y;
            }
            uint4 pix_sum;
            pix_sum.x = half2_to_u32(__float22half2_rn(make_float2(a0, a1)));
            pix_sum.y = half2_to_u32(__float22half2_rn(make_float2(a2, a3)));
            pix_sum.z = half2_to_u32(__float22half2_rn(make_float2(a4, a5)));
            pix_sum.w = half2_to_u32(__float22half2_rn(make_float2(a6, a7)));

            for (int32_t step = 1; step < num_rc; ++step) {
                const int32_t dst_rank = (rc_group ^ step) * pix + my_lane;
                uint4* dst_v =
                    reinterpret_cast<uint4*>(static_cast<uintptr_t>(peer_buf_ptrs[dst_rank])) +
                    parity_base_v + my_s2_off;
                dst_v[i] = pix_sum;
            }
            stage_base_v[my_s2_off + i] = pix_sum;
        }
    }

    cta_hier_s2_barrier(
        peer_flag_ptrs, local_flags, next_epoch, flag_row_off, world_size, rank, pix);

    // Stage 3: Cross-NODE FP32 Reduce + Intra-PIX Broadcast Push into contiguous slot `pix + num_rc`.
    const int64_t s3_slot_off = static_cast<int64_t>(pix + num_rc) * slot_stride_v;
    if (my_len > 0) {
        for (int64_t i = tid; i < my_len; i += kArThreads) {
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
            for (int32_t g = 0; g < num_rc; ++g) {
                const uint4 raw =
                    __ldcg(stage_base_v + static_cast<int64_t>(pix + g) * slot_stride_v + i);
                const float2 f0 = __half22float2(u32_to_half2(raw.x));
                const float2 f1 = __half22float2(u32_to_half2(raw.y));
                const float2 f2 = __half22float2(u32_to_half2(raw.z));
                const float2 f3 = __half22float2(u32_to_half2(raw.w));
                a0 += f0.x;
                a1 += f0.y;
                a2 += f1.x;
                a3 += f1.y;
                a4 += f2.x;
                a5 += f2.y;
                a6 += f3.x;
                a7 += f3.y;
            }
            uint4 final_v;
            final_v.x = half2_to_u32(__float22half2_rn(make_float2(a0, a1)));
            final_v.y = half2_to_u32(__float22half2_rn(make_float2(a2, a3)));
            final_v.z = half2_to_u32(__float22half2_rn(make_float2(a4, a5)));
            final_v.w = half2_to_u32(__float22half2_rn(make_float2(a6, a7)));

            for (int32_t step = 1; step < pix; ++step) {
                const int32_t dst_rank = rc_group * pix + (my_lane ^ step);
                uint4* dst_v =
                    reinterpret_cast<uint4*>(static_cast<uintptr_t>(peer_buf_ptrs[dst_rank])) +
                    parity_base_v + s3_slot_off + my_start;
                dst_v[i] = final_v;
            }
            stage_base_v[s3_slot_off + my_start + i] = final_v;
        }
    }

    cta_hier_s3_barrier_advance(
        peer_flag_ptrs, local_flags, epoch_ptr, next_epoch,
        flag_row_off, 0, rank, pix);

    return stage_base_v + s3_slot_off;
}

// 8-GPU 2-Level PIX+NODE Single-CTA Pure FP16 AllReduce (elems <= 32768, vec8 aligned).
__global__ __launch_bounds__(kArThreads)
void p2p_hier_single_cta_pure_ar_fp16_vec8_kernel(
    const uint4* local_input_v,
    const uint64_t* __restrict__ peer_buf_ptrs,
    const uint64_t* __restrict__ peer_flag_ptrs,
    uint4* local_staging_v,
    uint32_t* __restrict__ local_flags,
    uint64_t* __restrict__ epoch_ptr,
    uint4* output_v,
    int64_t elems_vec8,
    int32_t world_size,
    int32_t rank,
    int32_t pix) {
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const uint4* s3_base_v = cta_hier_single_cta_stages123_vec8(
        local_input_v, peer_buf_ptrs, peer_flag_ptrs, local_staging_v, local_flags, epoch_ptr,
        elems_vec8, world_size, rank, pix);
    for (int64_t i = tid; i < elems_vec8; i += kArThreads) {
        output_v[i] = __ldcg(s3_base_v + i);
    }
}

// 8-GPU 2-Level PIX+NODE Single-CTA Fused AllReduce + Residual + RMSNorm (arbitrary H % 8 == 0,
// supports both H <= 2048 1-pass and H > 2048 e.g. Qwen3.8 H=5120 2-pass in 1 kernel launch!).
__global__ __launch_bounds__(kArThreads)
void p2p_hier_single_cta_residual_rmsnorm_fp16_vec8_kernel(
    const uint4* local_input_v,
    const uint64_t* __restrict__ peer_buf_ptrs,
    const uint64_t* __restrict__ peer_flag_ptrs,
    uint4* local_staging_v,
    uint32_t* __restrict__ local_flags,
    uint64_t* __restrict__ epoch_ptr,
    uint4* local_residual_v,
    const uint4* __restrict__ rmsnorm_weight_v,
    uint4* output_v,
    int64_t num_tokens,
    int32_t hidden_size,
    int32_t world_size,
    int32_t rank,
    int32_t pix,
    float eps) {
    __shared__ float s_warps[kArWarps];
    __shared__ float s_rrms;

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t hidden_vec8 = hidden_size >> 3;
    const int64_t elems_vec8 = num_tokens * static_cast<int64_t>(hidden_vec8);
    const uint4* s3_base_v = cta_hier_single_cta_stages123_vec8(
        local_input_v, peer_buf_ptrs, peer_flag_ptrs, local_staging_v, local_flags, epoch_ptr,
        elems_vec8, world_size, rank, pix);

    if (hidden_vec8 <= kArThreads) {
        const bool active = (tid < hidden_vec8);
        for (int64_t t = 0; t < num_tokens; ++t) {
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
            float sq = 0.0f;
            const int64_t tok_off = t * hidden_vec8 + tid;
            if (active) {
                const uint4 raw = __ldcg(s3_base_v + tok_off);
                const float2 f0 = __half22float2(u32_to_half2(raw.x));
                const float2 f1 = __half22float2(u32_to_half2(raw.y));
                const float2 f2 = __half22float2(u32_to_half2(raw.z));
                const float2 f3 = __half22float2(u32_to_half2(raw.w));
                a0 = f0.x;
                a1 = f0.y;
                a2 = f1.x;
                a3 = f1.y;
                a4 = f2.x;
                a5 = f2.y;
                a6 = f3.x;
                a7 = f3.y;
                if (local_residual_v != nullptr) {
                    const uint4 rraw = local_residual_v[tok_off];
                    const float2 r0 = __half22float2(u32_to_half2(rraw.x));
                    const float2 r1 = __half22float2(u32_to_half2(rraw.y));
                    const float2 r2 = __half22float2(u32_to_half2(rraw.z));
                    const float2 r3 = __half22float2(u32_to_half2(rraw.w));
                    a0 += r0.x;
                    a1 += r0.y;
                    a2 += r1.x;
                    a3 += r1.y;
                    a4 += r2.x;
                    a5 += r2.y;
                    a6 += r3.x;
                    a7 += r3.y;
                    uint4 rnew;
                    rnew.x = half2_to_u32(__float22half2_rn(make_float2(a0, a1)));
                    rnew.y = half2_to_u32(__float22half2_rn(make_float2(a2, a3)));
                    rnew.z = half2_to_u32(__float22half2_rn(make_float2(a4, a5)));
                    rnew.w = half2_to_u32(__float22half2_rn(make_float2(a6, a7)));
                    local_residual_v[tok_off] = rnew;
                }
                sq = a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3 +
                     a4 * a4 + a5 * a5 + a6 * a6 + a7 * a7;
            }
            const float total_sq = block_reduce_sum(sq, s_warps);
            if (tid == 0) {
                s_rrms = rsqrtf(total_sq / static_cast<float>(hidden_size) + eps);
            }
            __syncthreads();
            if (active) {
                const float rrms = s_rrms;
                const uint4 wraw = rmsnorm_weight_v[tid];
                const float2 w0 = __half22float2(u32_to_half2(wraw.x));
                const float2 w1 = __half22float2(u32_to_half2(wraw.y));
                const float2 w2 = __half22float2(u32_to_half2(wraw.z));
                const float2 w3 = __half22float2(u32_to_half2(wraw.w));
                uint4 out_v;
                out_v.x = half2_to_u32(__float22half2_rn(make_float2(a0 * rrms * w0.x, a1 * rrms * w0.y)));
                out_v.y = half2_to_u32(__float22half2_rn(make_float2(a2 * rrms * w1.x, a3 * rrms * w1.y)));
                out_v.z = half2_to_u32(__float22half2_rn(make_float2(a4 * rrms * w2.x, a5 * rrms * w2.y)));
                out_v.w = half2_to_u32(__float22half2_rn(make_float2(a6 * rrms * w3.x, a7 * rrms * w3.y)));
                output_v[tok_off] = out_v;
            }
            if (t + 1 < num_tokens) {
                __syncthreads();
            }
        }
    } else {
        // 2-pass path for wide models (e.g. Qwen3.8 H=5120 -> hidden_vec8=640).
        for (int64_t t = 0; t < num_tokens; ++t) {
            const int64_t row_base = t * hidden_vec8;
            float sq = 0.0f;
            for (int32_t h = tid; h < hidden_vec8; h += kArThreads) {
                const uint4 raw = __ldcg(s3_base_v + row_base + h);
                const float2 f0 = __half22float2(u32_to_half2(raw.x));
                const float2 f1 = __half22float2(u32_to_half2(raw.y));
                const float2 f2 = __half22float2(u32_to_half2(raw.z));
                const float2 f3 = __half22float2(u32_to_half2(raw.w));
                float a0 = f0.x, a1 = f0.y, a2 = f1.x, a3 = f1.y;
                float a4 = f2.x, a5 = f2.y, a6 = f3.x, a7 = f3.y;
                if (local_residual_v != nullptr) {
                    const uint4 rraw = local_residual_v[row_base + h];
                    const float2 r0 = __half22float2(u32_to_half2(rraw.x));
                    const float2 r1 = __half22float2(u32_to_half2(rraw.y));
                    const float2 r2 = __half22float2(u32_to_half2(rraw.z));
                    const float2 r3 = __half22float2(u32_to_half2(rraw.w));
                    a0 += r0.x;
                    a1 += r0.y;
                    a2 += r1.x;
                    a3 += r1.y;
                    a4 += r2.x;
                    a5 += r2.y;
                    a6 += r3.x;
                    a7 += r3.y;
                    uint4 rnew;
                    rnew.x = half2_to_u32(__float22half2_rn(make_float2(a0, a1)));
                    rnew.y = half2_to_u32(__float22half2_rn(make_float2(a2, a3)));
                    rnew.z = half2_to_u32(__float22half2_rn(make_float2(a4, a5)));
                    rnew.w = half2_to_u32(__float22half2_rn(make_float2(a6, a7)));
                    local_residual_v[row_base + h] = rnew;
                }
                sq += a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3 +
                      a4 * a4 + a5 * a5 + a6 * a6 + a7 * a7;
            }
            const float total_sq = block_reduce_sum(sq, s_warps);
            if (tid == 0) {
                s_rrms = rsqrtf(total_sq / static_cast<float>(hidden_size) + eps);
            }
            __syncthreads();
            const float rrms = s_rrms;
            for (int32_t h = tid; h < hidden_vec8; h += kArThreads) {
                const uint4 src_raw = (local_residual_v != nullptr)
                                          ? local_residual_v[row_base + h]
                                          : __ldcg(s3_base_v + row_base + h);
                const float2 v0 = __half22float2(u32_to_half2(src_raw.x));
                const float2 v1 = __half22float2(u32_to_half2(src_raw.y));
                const float2 v2 = __half22float2(u32_to_half2(src_raw.z));
                const float2 v3 = __half22float2(u32_to_half2(src_raw.w));
                const uint4 wraw = rmsnorm_weight_v[h];
                const float2 w0 = __half22float2(u32_to_half2(wraw.x));
                const float2 w1 = __half22float2(u32_to_half2(wraw.y));
                const float2 w2 = __half22float2(u32_to_half2(wraw.z));
                const float2 w3 = __half22float2(u32_to_half2(wraw.w));
                uint4 out_v;
                out_v.x = half2_to_u32(__float22half2_rn(make_float2(v0.x * rrms * w0.x, v0.y * rrms * w0.y)));
                out_v.y = half2_to_u32(__float22half2_rn(make_float2(v1.x * rrms * w1.x, v1.y * rrms * w1.y)));
                out_v.z = half2_to_u32(__float22half2_rn(make_float2(v2.x * rrms * w2.x, v2.y * rrms * w2.y)));
                out_v.w = half2_to_u32(__float22half2_rn(make_float2(v3.x * rrms * w3.x, v3.y * rrms * w3.y)));
                output_v[row_base + h] = out_v;
            }
            if (t + 1 < num_tokens) {
                __syncthreads();
            }
        }
    }
}

// 8-GPU 2-Level PIX+NODE Single-CTA Fused AllReduce + HC Combine Norm (elems <= 32768, H % 8 == 0).
__global__ __launch_bounds__(kArThreads, 1)
void p2p_hier_single_cta_hc_combine_norm_fp16_vec8_kernel(
    const uint4* local_input_v,
    uint4* out_ar_v,
    const uint64_t* __restrict__ peer_buf_ptrs,
    const uint64_t* __restrict__ peer_flag_ptrs,
    uint4* local_staging_v,
    uint32_t* __restrict__ local_flags,
    uint64_t* __restrict__ epoch_ptr,
    const uint4* residual_v,
    const __half* __restrict__ inj_logits,
    const uint4* __restrict__ norm_w_v,
    uint4* out_res_v,
    uint4* __restrict__ out_xn_v,
    int64_t num_tokens,
    int32_t hidden_size,
    int32_t hc_count,
    int32_t world_size,
    int32_t rank,
    int32_t pix,
    float eps) {
    __shared__ float s_warps[kArWarps];
    __shared__ float s_rrms;

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t hidden_vec8 = hidden_size >> 3;
    const int64_t elems_vec8 = num_tokens * static_cast<int64_t>(hidden_vec8);
    const uint4* s3_base_v = cta_hier_single_cta_stages123_vec8(
        local_input_v, peer_buf_ptrs, peer_flag_ptrs, local_staging_v, local_flags, epoch_ptr,
        elems_vec8, world_size, rank, pix);

    const bool do_norm = (out_xn_v != nullptr && norm_w_v != nullptr);
    if (hidden_vec8 <= kArThreads) {
        const bool active = (tid < hidden_vec8);
        for (int64_t t = 0; t < num_tokens; ++t) {
            float b0x = 0.0f, b0y = 0.0f, b1x = 0.0f, b1y = 0.0f;
            float b2x = 0.0f, b2y = 0.0f, b3x = 0.0f, b3y = 0.0f;
            if (active) {
                const int64_t tok_off = t * hidden_vec8 + tid;
                const uint4 braw = __ldcg(s3_base_v + tok_off);
                if (out_ar_v != nullptr) {
                    out_ar_v[tok_off] = braw;
                }
                const float2 bf0 = __half22float2(u32_to_half2(braw.x));
                const float2 bf1 = __half22float2(u32_to_half2(braw.y));
                const float2 bf2 = __half22float2(u32_to_half2(braw.z));
                const float2 bf3 = __half22float2(u32_to_half2(braw.w));
                b0x = bf0.x;
                b0y = bf0.y;
                b1x = bf1.x;
                b1y = bf1.y;
                b2x = bf2.x;
                b2y = bf2.y;
                b3x = bf3.x;
                b3y = bf3.y;
            }
            for (int32_t s = 0; s < hc_count; ++s) {
                const float inj = hc_inj_scale_f32(inj_logits, t, s, hc_count);
                const int64_t ts_off = (t * hc_count + s) * hidden_vec8;
                float h0x = 0.0f, h0y = 0.0f, h1x = 0.0f, h1y = 0.0f;
                float h2x = 0.0f, h2y = 0.0f, h3x = 0.0f, h3y = 0.0f;
                float sq = 0.0f;
                if (active) {
                    const uint4 rraw = residual_v[ts_off + tid];
                    const float2 r0 = __half22float2(u32_to_half2(rraw.x));
                    const float2 r1 = __half22float2(u32_to_half2(rraw.y));
                    const float2 r2 = __half22float2(u32_to_half2(rraw.z));
                    const float2 r3 = __half22float2(u32_to_half2(rraw.w));
                    const __half2 rh0 = __float22half2_rn(make_float2(r0.x + inj * b0x, r0.y + inj * b0y));
                    const __half2 rh1 = __float22half2_rn(make_float2(r1.x + inj * b1x, r1.y + inj * b1y));
                    const __half2 rh2 = __float22half2_rn(make_float2(r2.x + inj * b2x, r2.y + inj * b2y));
                    const __half2 rh3 = __float22half2_rn(make_float2(r3.x + inj * b3x, r3.y + inj * b3y));
                    if (out_res_v != nullptr) {
                        uint4 res_v;
                        res_v.x = half2_to_u32(rh0);
                        res_v.y = half2_to_u32(rh1);
                        res_v.z = half2_to_u32(rh2);
                        res_v.w = half2_to_u32(rh3);
                        out_res_v[ts_off + tid] = res_v;
                    }
                    if (do_norm) {
                        const float2 hf0 = __half22float2(rh0);
                        const float2 hf1 = __half22float2(rh1);
                        const float2 hf2 = __half22float2(rh2);
                        const float2 hf3 = __half22float2(rh3);
                        h0x = hf0.x;
                        h0y = hf0.y;
                        h1x = hf1.x;
                        h1y = hf1.y;
                        h2x = hf2.x;
                        h2y = hf2.y;
                        h3x = hf3.x;
                        h3y = hf3.y;
                        sq = h0x * h0x + h0y * h0y + h1x * h1x + h1y * h1y +
                             h2x * h2x + h2y * h2y + h3x * h3x + h3y * h3y;
                    }
                }
                if (do_norm) {
                    const float total_sq = block_reduce_sum(sq, s_warps);
                    if (tid == 0) {
                        s_rrms = rsqrtf(total_sq / static_cast<float>(hidden_size) + eps);
                    }
                    __syncthreads();
                    if (active) {
                        const float rrms = s_rrms;
                        const uint4 wraw = norm_w_v[static_cast<int64_t>(s) * hidden_vec8 + tid];
                        const float2 w0 = __half22float2(u32_to_half2(wraw.x));
                        const float2 w1 = __half22float2(u32_to_half2(wraw.y));
                        const float2 w2 = __half22float2(u32_to_half2(wraw.z));
                        const float2 w3 = __half22float2(u32_to_half2(wraw.w));
                        uint4 xn_v;
                        xn_v.x = half2_to_u32(__float22half2_rn(make_float2(
                            h0x * rrms * (1.0f + w0.x), h0y * rrms * (1.0f + w0.y))));
                        xn_v.y = half2_to_u32(__float22half2_rn(make_float2(
                            h1x * rrms * (1.0f + w1.x), h1y * rrms * (1.0f + w1.y))));
                        xn_v.z = half2_to_u32(__float22half2_rn(make_float2(
                            h2x * rrms * (1.0f + w2.x), h2y * rrms * (1.0f + w2.y))));
                        xn_v.w = half2_to_u32(__float22half2_rn(make_float2(
                            h3x * rrms * (1.0f + w3.x), h3y * rrms * (1.0f + w3.y))));
                        out_xn_v[ts_off + tid] = xn_v;
                    }
                    if (s + 1 < hc_count || t + 1 < num_tokens) {
                        __syncthreads();
                    }
                }
            }
        }
    } else {
        for (int64_t t = 0; t < num_tokens; ++t) {
            const int64_t row_base = t * hidden_vec8;
            if (out_ar_v != nullptr) {
                for (int32_t h = tid; h < hidden_vec8; h += kArThreads) {
                    out_ar_v[row_base + h] = __ldcg(s3_base_v + row_base + h);
                }
            }
            for (int32_t s = 0; s < hc_count; ++s) {
                const float inj = hc_inj_scale_f32(inj_logits, t, s, hc_count);
                const int64_t ts_off = (t * hc_count + s) * hidden_vec8;
                float sq = 0.0f;
                for (int32_t h = tid; h < hidden_vec8; h += kArThreads) {
                    const uint4 braw = __ldcg(s3_base_v + row_base + h);
                    const float2 bf0 = __half22float2(u32_to_half2(braw.x));
                    const float2 bf1 = __half22float2(u32_to_half2(braw.y));
                    const float2 bf2 = __half22float2(u32_to_half2(braw.z));
                    const float2 bf3 = __half22float2(u32_to_half2(braw.w));
                    const uint4 rraw = residual_v[ts_off + h];
                    const float2 r0 = __half22float2(u32_to_half2(rraw.x));
                    const float2 r1 = __half22float2(u32_to_half2(rraw.y));
                    const float2 r2 = __half22float2(u32_to_half2(rraw.z));
                    const float2 r3 = __half22float2(u32_to_half2(rraw.w));
                    const __half2 rh0 = __float22half2_rn(make_float2(r0.x + inj * bf0.x, r0.y + inj * bf0.y));
                    const __half2 rh1 = __float22half2_rn(make_float2(r1.x + inj * bf1.x, r1.y + inj * bf1.y));
                    const __half2 rh2 = __float22half2_rn(make_float2(r2.x + inj * bf2.x, r2.y + inj * bf2.y));
                    const __half2 rh3 = __float22half2_rn(make_float2(r3.x + inj * bf3.x, r3.y + inj * bf3.y));
                    if (out_res_v != nullptr) {
                        uint4 res_v;
                        res_v.x = half2_to_u32(rh0);
                        res_v.y = half2_to_u32(rh1);
                        res_v.z = half2_to_u32(rh2);
                        res_v.w = half2_to_u32(rh3);
                        out_res_v[ts_off + h] = res_v;
                    }
                    if (do_norm) {
                        const float2 hf0 = __half22float2(rh0);
                        const float2 hf1 = __half22float2(rh1);
                        const float2 hf2 = __half22float2(rh2);
                        const float2 hf3 = __half22float2(rh3);
                        sq += hf0.x * hf0.x + hf0.y * hf0.y + hf1.x * hf1.x + hf1.y * hf1.y +
                              hf2.x * hf2.x + hf2.y * hf2.y + hf3.x * hf3.x + hf3.y * hf3.y;
                    }
                }
                if (do_norm) {
                    const float total_sq = block_reduce_sum(sq, s_warps);
                    if (tid == 0) {
                        s_rrms = rsqrtf(total_sq / static_cast<float>(hidden_size) + eps);
                    }
                    __syncthreads();
                    const float rrms = s_rrms;
                    for (int32_t h = tid; h < hidden_vec8; h += kArThreads) {
                        uint4 res_raw;
                        if (out_res_v != nullptr) {
                            res_raw = out_res_v[ts_off + h];
                        } else {
                            const uint4 braw = __ldcg(s3_base_v + row_base + h);
                            const float2 bf0 = __half22float2(u32_to_half2(braw.x));
                            const float2 bf1 = __half22float2(u32_to_half2(braw.y));
                            const float2 bf2 = __half22float2(u32_to_half2(braw.z));
                            const float2 bf3 = __half22float2(u32_to_half2(braw.w));
                            const uint4 rraw = residual_v[ts_off + h];
                            const float2 r0 = __half22float2(u32_to_half2(rraw.x));
                            const float2 r1 = __half22float2(u32_to_half2(rraw.y));
                            const float2 r2 = __half22float2(u32_to_half2(rraw.z));
                            const float2 r3 = __half22float2(u32_to_half2(rraw.w));
                            res_raw.x = half2_to_u32(__float22half2_rn(make_float2(r0.x + inj * bf0.x, r0.y + inj * bf0.y)));
                            res_raw.y = half2_to_u32(__float22half2_rn(make_float2(r1.x + inj * bf1.x, r1.y + inj * bf1.y)));
                            res_raw.z = half2_to_u32(__float22half2_rn(make_float2(r2.x + inj * bf2.x, r2.y + inj * bf2.y)));
                            res_raw.w = half2_to_u32(__float22half2_rn(make_float2(r3.x + inj * bf3.x, r3.y + inj * bf3.y)));
                        }
                        const float2 hf0 = __half22float2(u32_to_half2(res_raw.x));
                        const float2 hf1 = __half22float2(u32_to_half2(res_raw.y));
                        const float2 hf2 = __half22float2(u32_to_half2(res_raw.z));
                        const float2 hf3 = __half22float2(u32_to_half2(res_raw.w));
                        const uint4 wraw = norm_w_v[static_cast<int64_t>(s) * hidden_vec8 + h];
                        const float2 w0 = __half22float2(u32_to_half2(wraw.x));
                        const float2 w1 = __half22float2(u32_to_half2(wraw.y));
                        const float2 w2 = __half22float2(u32_to_half2(wraw.z));
                        const float2 w3 = __half22float2(u32_to_half2(wraw.w));
                        uint4 xn_v;
                        xn_v.x = half2_to_u32(__float22half2_rn(make_float2(
                            hf0.x * rrms * (1.0f + w0.x), hf0.y * rrms * (1.0f + w0.y))));
                        xn_v.y = half2_to_u32(__float22half2_rn(make_float2(
                            hf1.x * rrms * (1.0f + w1.x), hf1.y * rrms * (1.0f + w1.y))));
                        xn_v.z = half2_to_u32(__float22half2_rn(make_float2(
                            hf2.x * rrms * (1.0f + w2.x), hf2.y * rrms * (1.0f + w2.y))));
                        xn_v.w = half2_to_u32(__float22half2_rn(make_float2(
                            hf3.x * rrms * (1.0f + w3.x), hf3.y * rrms * (1.0f + w3.y))));
                        out_xn_v[ts_off + h] = xn_v;
                    }
                    if (s + 1 < hc_count || t + 1 < num_tokens) {
                        __syncthreads();
                    }
                }
            }
        }
    }
}

// Stage 1a: Intra-PIX Reduce-Scatter Push (each rank sends only the slice owned by dst_lane).
__global__ __launch_bounds__(kArThreads)
void p2p_hier_s1_push_fp16_kernel(
    const __half* __restrict__ local_input,
    const uint64_t* __restrict__ peer_buf_ptrs,
    const uint64_t* __restrict__ epoch_ptr,
    int64_t elems,
    int64_t slice_stride,
    int32_t world_size,
    int32_t rank,
    int32_t pix) {
    const int32_t step = static_cast<int32_t>(blockIdx.y) + 1;
    if (step >= pix) {
        return;
    }
    const int32_t rc_group = rank / pix;
    const int32_t my_lane = rank % pix;
    const int32_t dst_lane = my_lane ^ step;
    const int32_t dst_rank = rc_group * pix + dst_lane;
    const HierSlice sl = hier_slice_bounds(elems, slice_stride, dst_lane);
    if (sl.len <= 0) {
        return;
    }

    const uint32_t next_epoch = sm75_next_epoch_nonzero(static_cast<uint32_t>(epoch_ptr[0]));
    const int64_t parity = static_cast<int64_t>(next_epoch & 1u);
    const int64_t slot_stride = p2p_fp16_slot_stride(epoch_ptr, elems);
    const int64_t parity_base = parity * static_cast<int64_t>(world_size) * slot_stride;

    const __half* src = local_input + sl.start;
    __half* dst =
        reinterpret_cast<__half*>(static_cast<uintptr_t>(peer_buf_ptrs[dst_rank])) +
        parity_base + static_cast<int64_t>(my_lane) * slice_stride;

    const int64_t tid = static_cast<int64_t>(blockIdx.x) * kArThreads + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * kArThreads;

    if (is_aligned_16_dev(src) && is_aligned_16_dev(dst)) {
        const int64_t vec_n = sl.len >> 3;
        const uint4* src_v = reinterpret_cast<const uint4*>(src);
        uint4* dst_v = reinterpret_cast<uint4*>(dst);
        for (int64_t i = tid; i < vec_n; i += stride) {
            dst_v[i] = src_v[i];
        }
        const int64_t tail_start = vec_n << 3;
        for (int64_t i = tail_start + tid; i < sl.len; i += stride) {
            dst[i] = src[i];
        }
    } else {
        for (int64_t i = tid; i < sl.len; i += stride) {
            dst[i] = src[i];
        }
    }
}

// Stage 1b: Intra-PIX system-scope fence + signal + wait (does not advance epoch).
__global__ __launch_bounds__(32)
void p2p_hier_s1_barrier_kernel(
    const uint64_t* __restrict__ peer_flag_ptrs,
    uint32_t* __restrict__ local_flags,
    const uint64_t* __restrict__ epoch_ptr,
    int32_t world_size,
    int32_t rank,
    int32_t pix) {
    const int32_t lane = static_cast<int32_t>(threadIdx.x);
    const uint32_t next_epoch = sm75_next_epoch_nonzero(static_cast<uint32_t>(epoch_ptr[0]));
    const int32_t parity = static_cast<int32_t>(next_epoch & 1u);
    const int32_t rc_group = rank / pix;
    const int32_t my_lane = rank % pix;

    __threadfence_system();

    if (lane >= 1 && lane < pix) {
        const int32_t peer = rc_group * pix + (my_lane ^ lane);
        uint32_t* dst_flags =
            reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(peer_flag_ptrs[peer]));
        store_release_system(dst_flags + parity * world_size + rank, next_epoch);
    }
    __syncwarp();
    if (lane >= 1 && lane < pix) {
        const int32_t src_rank = rc_group * pix + (my_lane ^ lane);
        if (!wait_for_epoch(local_flags + parity * world_size + src_rank, next_epoch)) {
            asm volatile("trap;");
        }
    }
    __syncwarp();
}

// Stage 2a: Intra-PIX FP32 Reduce + Cross-RC Exchange Push (ONLY 1/pix of elems crosses RC!).
__global__ __launch_bounds__(kArThreads)
void p2p_hier_s2_reduce_push_fp16_kernel(
    const __half* __restrict__ local_input,
    const uint64_t* __restrict__ peer_buf_ptrs,
    __half* __restrict__ local_staging,
    const uint64_t* __restrict__ epoch_ptr,
    int64_t elems,
    int64_t slice_stride,
    int32_t world_size,
    int32_t rank,
    int32_t pix) {
    const int32_t rc_group = rank / pix;
    const int32_t my_lane = rank % pix;
    const int32_t num_rc = world_size / pix;
    const HierSlice sl = hier_slice_bounds(elems, slice_stride, my_lane);
    if (sl.len <= 0) {
        return;
    }

    const uint32_t next_epoch = sm75_next_epoch_nonzero(static_cast<uint32_t>(epoch_ptr[0]));
    const int64_t parity = static_cast<int64_t>(next_epoch & 1u);
    const int64_t slot_stride = p2p_fp16_slot_stride(epoch_ptr, elems);
    const int64_t parity_base = parity * static_cast<int64_t>(world_size) * slot_stride;
    const int64_t s2_off = static_cast<int64_t>(pix + rc_group) * slice_stride;

    const __half* self_in = local_input + sl.start;
    const __half* s1_base = local_staging + parity_base;
    __half* local_s2 = local_staging + parity_base + s2_off;

    bool can_vec8 = is_aligned_16_dev(self_in) &&
                    is_aligned_16_dev(s1_base) &&
                    is_aligned_16_dev(local_s2);
    if (can_vec8) {
        for (int32_t step = 1; step < num_rc; ++step) {
            const int32_t dst_rank = (rc_group ^ step) * pix + my_lane;
            const __half* dst_p =
                reinterpret_cast<const __half*>(static_cast<uintptr_t>(peer_buf_ptrs[dst_rank])) +
                parity_base + s2_off;
            if (!is_aligned_16_dev(dst_p)) {
                can_vec8 = false;
            }
        }
    }

    const int64_t tid = static_cast<int64_t>(blockIdx.x) * kArThreads + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * kArThreads;

    if (can_vec8) {
        const int64_t vec_n = sl.len >> 3;
        const int64_t slice_stride_v = slice_stride >> 3;
        const uint4* self_in_v = reinterpret_cast<const uint4*>(self_in);
        const uint4* s1_base_v = reinterpret_cast<const uint4*>(s1_base);
        uint4* local_s2_v = reinterpret_cast<uint4*>(local_s2);

        if (pix == 2 && num_rc == 2) {
            // Fast path for 4xT10 Switchtec PIX pairs (hoisted pointers, zero inner loops).
            const uint4* peer_s1_v = s1_base_v + static_cast<int64_t>(my_lane ^ 1) * slice_stride_v;
            const int32_t rc_peer = (rc_group ^ 1) * 2 + my_lane;
            uint4* rc_dst_v = reinterpret_cast<uint4*>(
                reinterpret_cast<__half*>(static_cast<uintptr_t>(peer_buf_ptrs[rc_peer])) +
                parity_base + s2_off);
            for (int64_t i = tid; i < vec_n; i += stride) {
                const uint4 a_raw = self_in_v[i];
                const uint4 b_raw = __ldcg(peer_s1_v + i);
                const float2 a0 = __half22float2(u32_to_half2(a_raw.x));
                const float2 a1 = __half22float2(u32_to_half2(a_raw.y));
                const float2 a2 = __half22float2(u32_to_half2(a_raw.z));
                const float2 a3 = __half22float2(u32_to_half2(a_raw.w));
                const float2 b0 = __half22float2(u32_to_half2(b_raw.x));
                const float2 b1 = __half22float2(u32_to_half2(b_raw.y));
                const float2 b2 = __half22float2(u32_to_half2(b_raw.z));
                const float2 b3 = __half22float2(u32_to_half2(b_raw.w));
                uint4 res;
                res.x = half2_to_u32(__float22half2_rn(make_float2(a0.x + b0.x, a0.y + b0.y)));
                res.y = half2_to_u32(__float22half2_rn(make_float2(a1.x + b1.x, a1.y + b1.y)));
                res.z = half2_to_u32(__float22half2_rn(make_float2(a2.x + b2.x, a2.y + b2.y)));
                res.w = half2_to_u32(__float22half2_rn(make_float2(a3.x + b3.x, a3.y + b3.y)));
                rc_dst_v[i] = res;
                local_s2_v[i] = res;
            }
        } else if (pix == 4 && num_rc == 2) {
            // Fast path for 8xT10 dual-RC 4+4 PIX quads:
            // canonical lane order p=0..3, hoisted single cross-NODE peer pointer (0.25x RC traffic!).
            const uint4* s1_0_v = s1_base_v;
            const uint4* s1_1_v = s1_base_v + slice_stride_v;
            const uint4* s1_2_v = s1_base_v + 2LL * slice_stride_v;
            const uint4* s1_3_v = s1_base_v + 3LL * slice_stride_v;
            const int32_t rc_peer = (rc_group ^ 1) * 4 + my_lane;
            uint4* rc_dst_v = reinterpret_cast<uint4*>(
                reinterpret_cast<__half*>(static_cast<uintptr_t>(peer_buf_ptrs[rc_peer])) +
                parity_base + s2_off);
            for (int64_t i = tid; i < vec_n; i += stride) {
                const uint4 r0 = (my_lane == 0) ? self_in_v[i] : __ldcg(s1_0_v + i);
                const uint4 r1 = (my_lane == 1) ? self_in_v[i] : __ldcg(s1_1_v + i);
                const uint4 r2 = (my_lane == 2) ? self_in_v[i] : __ldcg(s1_2_v + i);
                const uint4 r3 = (my_lane == 3) ? self_in_v[i] : __ldcg(s1_3_v + i);
                const float2 a0 = __half22float2(u32_to_half2(r0.x));
                const float2 a1 = __half22float2(u32_to_half2(r0.y));
                const float2 a2 = __half22float2(u32_to_half2(r0.z));
                const float2 a3 = __half22float2(u32_to_half2(r0.w));
                const float2 b0 = __half22float2(u32_to_half2(r1.x));
                const float2 b1 = __half22float2(u32_to_half2(r1.y));
                const float2 b2 = __half22float2(u32_to_half2(r1.z));
                const float2 b3 = __half22float2(u32_to_half2(r1.w));
                const float2 c0 = __half22float2(u32_to_half2(r2.x));
                const float2 c1 = __half22float2(u32_to_half2(r2.y));
                const float2 c2 = __half22float2(u32_to_half2(r2.z));
                const float2 c3 = __half22float2(u32_to_half2(r2.w));
                const float2 d0 = __half22float2(u32_to_half2(r3.x));
                const float2 d1 = __half22float2(u32_to_half2(r3.y));
                const float2 d2 = __half22float2(u32_to_half2(r3.z));
                const float2 d3 = __half22float2(u32_to_half2(r3.w));
                uint4 res;
                res.x = half2_to_u32(__float22half2_rn(make_float2(
                    ((a0.x + b0.x) + c0.x) + d0.x, ((a0.y + b0.y) + c0.y) + d0.y)));
                res.y = half2_to_u32(__float22half2_rn(make_float2(
                    ((a1.x + b1.x) + c1.x) + d1.x, ((a1.y + b1.y) + c1.y) + d1.y)));
                res.z = half2_to_u32(__float22half2_rn(make_float2(
                    ((a2.x + b2.x) + c2.x) + d2.x, ((a2.y + b2.y) + c2.y) + d2.y)));
                res.w = half2_to_u32(__float22half2_rn(make_float2(
                    ((a3.x + b3.x) + c3.x) + d3.x, ((a3.y + b3.y) + c3.y) + d3.y)));
                rc_dst_v[i] = res;
                local_s2_v[i] = res;
            }
        } else if (pix == 2 && num_rc == 4) {
            // Fast path for 8xT10 Switchtec PIX=2 pairs fallback (hoisted 3 cross-RC pointers).
            const uint4* peer_s1_v = s1_base_v + static_cast<int64_t>(my_lane ^ 1) * slice_stride_v;
            const int32_t rc1 = (rc_group ^ 1) * 2 + my_lane;
            const int32_t rc2 = (rc_group ^ 2) * 2 + my_lane;
            const int32_t rc3 = (rc_group ^ 3) * 2 + my_lane;
            uint4* rc_dst1_v = reinterpret_cast<uint4*>(
                reinterpret_cast<__half*>(static_cast<uintptr_t>(peer_buf_ptrs[rc1])) +
                parity_base + s2_off);
            uint4* rc_dst2_v = reinterpret_cast<uint4*>(
                reinterpret_cast<__half*>(static_cast<uintptr_t>(peer_buf_ptrs[rc2])) +
                parity_base + s2_off);
            uint4* rc_dst3_v = reinterpret_cast<uint4*>(
                reinterpret_cast<__half*>(static_cast<uintptr_t>(peer_buf_ptrs[rc3])) +
                parity_base + s2_off);
            for (int64_t i = tid; i < vec_n; i += stride) {
                const uint4 a_raw = self_in_v[i];
                const uint4 b_raw = __ldcg(peer_s1_v + i);
                const float2 a0 = __half22float2(u32_to_half2(a_raw.x));
                const float2 a1 = __half22float2(u32_to_half2(a_raw.y));
                const float2 a2 = __half22float2(u32_to_half2(a_raw.z));
                const float2 a3 = __half22float2(u32_to_half2(a_raw.w));
                const float2 b0 = __half22float2(u32_to_half2(b_raw.x));
                const float2 b1 = __half22float2(u32_to_half2(b_raw.y));
                const float2 b2 = __half22float2(u32_to_half2(b_raw.z));
                const float2 b3 = __half22float2(u32_to_half2(b_raw.w));
                uint4 res;
                res.x = half2_to_u32(__float22half2_rn(make_float2(a0.x + b0.x, a0.y + b0.y)));
                res.y = half2_to_u32(__float22half2_rn(make_float2(a1.x + b1.x, a1.y + b1.y)));
                res.z = half2_to_u32(__float22half2_rn(make_float2(a2.x + b2.x, a2.y + b2.y)));
                res.w = half2_to_u32(__float22half2_rn(make_float2(a3.x + b3.x, a3.y + b3.y)));
                rc_dst1_v[i] = res;
                rc_dst2_v[i] = res;
                rc_dst3_v[i] = res;
                local_s2_v[i] = res;
            }
        } else {
            // General canonical-order path for arbitrary hierarchical (pix, num_rc).
            for (int64_t i = tid; i < vec_n; i += stride) {
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
                for (int32_t p = 0; p < pix; ++p) {
                    const uint4 raw = (p == my_lane)
                                          ? self_in_v[i]
                                          : __ldcg(s1_base_v + static_cast<int64_t>(p) * slice_stride_v + i);
                    const float2 f0 = __half22float2(u32_to_half2(raw.x));
                    const float2 f1 = __half22float2(u32_to_half2(raw.y));
                    const float2 f2 = __half22float2(u32_to_half2(raw.z));
                    const float2 f3 = __half22float2(u32_to_half2(raw.w));
                    a0 += f0.x;
                    a1 += f0.y;
                    a2 += f1.x;
                    a3 += f1.y;
                    a4 += f2.x;
                    a5 += f2.y;
                    a6 += f3.x;
                    a7 += f3.y;
                }
                uint4 res;
                res.x = half2_to_u32(__float22half2_rn(make_float2(a0, a1)));
                res.y = half2_to_u32(__float22half2_rn(make_float2(a2, a3)));
                res.z = half2_to_u32(__float22half2_rn(make_float2(a4, a5)));
                res.w = half2_to_u32(__float22half2_rn(make_float2(a6, a7)));
                for (int32_t step = 1; step < num_rc; ++step) {
                    const int32_t dst_rank = (rc_group ^ step) * pix + my_lane;
                    uint4* dst_v = reinterpret_cast<uint4*>(
                        reinterpret_cast<__half*>(static_cast<uintptr_t>(peer_buf_ptrs[dst_rank])) +
                        parity_base + s2_off);
                    dst_v[i] = res;
                }
                local_s2_v[i] = res;
            }
        }

        const int64_t tail_start = vec_n << 3;
        for (int64_t i = tail_start + tid; i < sl.len; i += stride) {
            float acc = 0.0f;
            for (int32_t p = 0; p < pix; ++p) {
                const __half h = (p == my_lane)
                                     ? self_in[i]
                                     : ldcg_half(s1_base + static_cast<int64_t>(p) * slice_stride + i);
                acc += __half2float(h);
            }
            const __half out_h = __float2half_rn(acc);
            for (int32_t step = 1; step < num_rc; ++step) {
                const int32_t dst_rank = (rc_group ^ step) * pix + my_lane;
                __half* dst =
                    reinterpret_cast<__half*>(static_cast<uintptr_t>(peer_buf_ptrs[dst_rank])) +
                    parity_base + s2_off;
                dst[i] = out_h;
            }
            local_s2[i] = out_h;
        }
    } else {
        for (int64_t i = tid; i < sl.len; i += stride) {
            float acc = 0.0f;
            for (int32_t p = 0; p < pix; ++p) {
                const __half h = (p == my_lane)
                                     ? self_in[i]
                                     : ldcg_half(s1_base + static_cast<int64_t>(p) * slice_stride + i);
                acc += __half2float(h);
            }
            const __half out_h = __float2half_rn(acc);
            for (int32_t step = 1; step < num_rc; ++step) {
                const int32_t dst_rank = (rc_group ^ step) * pix + my_lane;
                __half* dst =
                    reinterpret_cast<__half*>(static_cast<uintptr_t>(peer_buf_ptrs[dst_rank])) +
                    parity_base + s2_off;
                dst[i] = out_h;
            }
            local_s2[i] = out_h;
        }
    }
}

// Stage 2b: Cross-RC system-scope fence + signal + wait (does not advance epoch).
__global__ __launch_bounds__(32)
void p2p_hier_s2_barrier_kernel(
    const uint64_t* __restrict__ peer_flag_ptrs,
    uint32_t* __restrict__ local_flags,
    const uint64_t* __restrict__ epoch_ptr,
    int32_t world_size,
    int32_t rank,
    int32_t pix) {
    const int32_t lane = static_cast<int32_t>(threadIdx.x);
    const uint32_t next_epoch = sm75_next_epoch_nonzero(static_cast<uint32_t>(epoch_ptr[0]));
    const int32_t parity = static_cast<int32_t>(next_epoch & 1u);
    const int32_t rc_group = rank / pix;
    const int32_t my_lane = rank % pix;
    const int32_t num_rc = world_size / pix;

    __threadfence_system();

    if (lane >= 1 && lane < num_rc) {
        const int32_t peer = (rc_group ^ lane) * pix + my_lane;
        uint32_t* dst_flags =
            reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(peer_flag_ptrs[peer]));
        store_release_system(dst_flags + parity * world_size + rank, next_epoch);
    }
    __syncwarp();
    if (lane >= 1 && lane < num_rc) {
        const int32_t src_rank = (rc_group ^ lane) * pix + my_lane;
        if (!wait_for_epoch(local_flags + parity * world_size + src_rank, next_epoch)) {
            asm volatile("trap;");
        }
    }
    __syncwarp();
}

// Stage 3a: Cross-RC FP32 Reduce + Intra-PIX AllGather Push.
// If `output_self != nullptr` (pure AR), writes self slice directly to `output_self + my_start`;
// otherwise writes self slice into `local_staging`'s contiguous Region S3 for fused Stage 3b norm.
__global__ __launch_bounds__(kArThreads)
void p2p_hier_s3_reduce_push_fp16_kernel(
    const uint64_t* __restrict__ peer_buf_ptrs,
    __half* __restrict__ local_staging,
    const uint64_t* __restrict__ epoch_ptr,
    __half* __restrict__ output_self,
    int64_t elems,
    int64_t slice_stride,
    int32_t world_size,
    int32_t rank,
    int32_t pix) {
    const int32_t rc_group = rank / pix;
    const int32_t my_lane = rank % pix;
    const int32_t num_rc = world_size / pix;
    const HierSlice sl = hier_slice_bounds(elems, slice_stride, my_lane);
    if (sl.len <= 0) {
        return;
    }

    const uint32_t next_epoch = sm75_next_epoch_nonzero(static_cast<uint32_t>(epoch_ptr[0]));
    const int64_t parity = static_cast<int64_t>(next_epoch & 1u);
    const int64_t slot_stride = p2p_fp16_slot_stride(epoch_ptr, elems);
    const int64_t parity_base = parity * static_cast<int64_t>(world_size) * slot_stride;
    const int64_t s2_off = static_cast<int64_t>(pix) * slice_stride;
    const int64_t s3_off = static_cast<int64_t>(pix + num_rc) * slice_stride + sl.start;

    const __half* s2_base = local_staging + parity_base + s2_off;
    __half* self_dst = (output_self != nullptr)
                           ? (output_self + sl.start)
                           : (local_staging + parity_base + s3_off);

    bool can_vec8 = is_aligned_16_dev(s2_base) && is_aligned_16_dev(self_dst);
    if (can_vec8) {
        for (int32_t step = 1; step < pix; ++step) {
            const int32_t dst_rank = rc_group * pix + (my_lane ^ step);
            const __half* dst_p =
                reinterpret_cast<const __half*>(static_cast<uintptr_t>(peer_buf_ptrs[dst_rank])) +
                parity_base + s3_off;
            if (!is_aligned_16_dev(dst_p)) {
                can_vec8 = false;
            }
        }
    }

    const int64_t tid = static_cast<int64_t>(blockIdx.x) * kArThreads + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * kArThreads;

    if (can_vec8) {
        const int64_t vec_n = sl.len >> 3;
        const int64_t slice_stride_v = slice_stride >> 3;
        const uint4* s2_base_v = reinterpret_cast<const uint4*>(s2_base);
        uint4* self_dst_v = reinterpret_cast<uint4*>(self_dst);

        if (pix == 2 && num_rc == 2) {
            // Fast path for 4xT10 Switchtec PIX pairs (canonical g=0 then g=1 order).
            const uint4* s2_g0_v = s2_base_v;
            const uint4* s2_g1_v = s2_base_v + slice_stride_v;
            const int32_t pix_peer = rc_group * 2 + (my_lane ^ 1);
            uint4* pix_dst_v = reinterpret_cast<uint4*>(
                reinterpret_cast<__half*>(static_cast<uintptr_t>(peer_buf_ptrs[pix_peer])) +
                parity_base + s3_off);
            for (int64_t i = tid; i < vec_n; i += stride) {
                const uint4 a_raw = __ldcg(s2_g0_v + i);
                const uint4 b_raw = __ldcg(s2_g1_v + i);
                const float2 a0 = __half22float2(u32_to_half2(a_raw.x));
                const float2 a1 = __half22float2(u32_to_half2(a_raw.y));
                const float2 a2 = __half22float2(u32_to_half2(a_raw.z));
                const float2 a3 = __half22float2(u32_to_half2(a_raw.w));
                const float2 b0 = __half22float2(u32_to_half2(b_raw.x));
                const float2 b1 = __half22float2(u32_to_half2(b_raw.y));
                const float2 b2 = __half22float2(u32_to_half2(b_raw.z));
                const float2 b3 = __half22float2(u32_to_half2(b_raw.w));
                uint4 res;
                res.x = half2_to_u32(__float22half2_rn(make_float2(a0.x + b0.x, a0.y + b0.y)));
                res.y = half2_to_u32(__float22half2_rn(make_float2(a1.x + b1.x, a1.y + b1.y)));
                res.z = half2_to_u32(__float22half2_rn(make_float2(a2.x + b2.x, a2.y + b2.y)));
                res.w = half2_to_u32(__float22half2_rn(make_float2(a3.x + b3.x, a3.y + b3.y)));
                pix_dst_v[i] = res;
                self_dst_v[i] = res;
            }
        } else if (pix == 4 && num_rc == 2) {
            // Fast path for 8xT10 dual-RC 4+4 PIX quads:
            // canonical g=0 then g=1 cross-NODE sum + hoisted 3 intra-PIX broadcast pointers.
            const uint4* s2_g0_v = s2_base_v;
            const uint4* s2_g1_v = s2_base_v + slice_stride_v;
            const int32_t p1 = rc_group * 4 + (my_lane ^ 1);
            const int32_t p2 = rc_group * 4 + (my_lane ^ 2);
            const int32_t p3 = rc_group * 4 + (my_lane ^ 3);
            uint4* pix_dst1_v = reinterpret_cast<uint4*>(
                reinterpret_cast<__half*>(static_cast<uintptr_t>(peer_buf_ptrs[p1])) +
                parity_base + s3_off);
            uint4* pix_dst2_v = reinterpret_cast<uint4*>(
                reinterpret_cast<__half*>(static_cast<uintptr_t>(peer_buf_ptrs[p2])) +
                parity_base + s3_off);
            uint4* pix_dst3_v = reinterpret_cast<uint4*>(
                reinterpret_cast<__half*>(static_cast<uintptr_t>(peer_buf_ptrs[p3])) +
                parity_base + s3_off);
            for (int64_t i = tid; i < vec_n; i += stride) {
                const uint4 a_raw = __ldcg(s2_g0_v + i);
                const uint4 b_raw = __ldcg(s2_g1_v + i);
                const float2 a0 = __half22float2(u32_to_half2(a_raw.x));
                const float2 a1 = __half22float2(u32_to_half2(a_raw.y));
                const float2 a2 = __half22float2(u32_to_half2(a_raw.z));
                const float2 a3 = __half22float2(u32_to_half2(a_raw.w));
                const float2 b0 = __half22float2(u32_to_half2(b_raw.x));
                const float2 b1 = __half22float2(u32_to_half2(b_raw.y));
                const float2 b2 = __half22float2(u32_to_half2(b_raw.z));
                const float2 b3 = __half22float2(u32_to_half2(b_raw.w));
                uint4 res;
                res.x = half2_to_u32(__float22half2_rn(make_float2(a0.x + b0.x, a0.y + b0.y)));
                res.y = half2_to_u32(__float22half2_rn(make_float2(a1.x + b1.x, a1.y + b1.y)));
                res.z = half2_to_u32(__float22half2_rn(make_float2(a2.x + b2.x, a2.y + b2.y)));
                res.w = half2_to_u32(__float22half2_rn(make_float2(a3.x + b3.x, a3.y + b3.y)));
                pix_dst1_v[i] = res;
                pix_dst2_v[i] = res;
                pix_dst3_v[i] = res;
                self_dst_v[i] = res;
            }
        } else if (pix == 2 && num_rc == 4) {
            // Fast path for 8xT10 Switchtec PIX=2 pairs fallback (canonical g=0..3 order).
            const uint4* s2_g0_v = s2_base_v;
            const uint4* s2_g1_v = s2_base_v + slice_stride_v;
            const uint4* s2_g2_v = s2_base_v + 2LL * slice_stride_v;
            const uint4* s2_g3_v = s2_base_v + 3LL * slice_stride_v;
            const int32_t pix_peer = rc_group * 2 + (my_lane ^ 1);
            uint4* pix_dst_v = reinterpret_cast<uint4*>(
                reinterpret_cast<__half*>(static_cast<uintptr_t>(peer_buf_ptrs[pix_peer])) +
                parity_base + s3_off);
            for (int64_t i = tid; i < vec_n; i += stride) {
                const uint4 r0 = __ldcg(s2_g0_v + i);
                const uint4 r1 = __ldcg(s2_g1_v + i);
                const uint4 r2 = __ldcg(s2_g2_v + i);
                const uint4 r3 = __ldcg(s2_g3_v + i);
                const float2 a0 = __half22float2(u32_to_half2(r0.x));
                const float2 a1 = __half22float2(u32_to_half2(r0.y));
                const float2 a2 = __half22float2(u32_to_half2(r0.z));
                const float2 a3 = __half22float2(u32_to_half2(r0.w));
                const float2 b0 = __half22float2(u32_to_half2(r1.x));
                const float2 b1 = __half22float2(u32_to_half2(r1.y));
                const float2 b2 = __half22float2(u32_to_half2(r1.z));
                const float2 b3 = __half22float2(u32_to_half2(r1.w));
                const float2 c0 = __half22float2(u32_to_half2(r2.x));
                const float2 c1 = __half22float2(u32_to_half2(r2.y));
                const float2 c2 = __half22float2(u32_to_half2(r2.z));
                const float2 c3 = __half22float2(u32_to_half2(r2.w));
                const float2 d0 = __half22float2(u32_to_half2(r3.x));
                const float2 d1 = __half22float2(u32_to_half2(r3.y));
                const float2 d2 = __half22float2(u32_to_half2(r3.z));
                const float2 d3 = __half22float2(u32_to_half2(r3.w));
                uint4 res;
                res.x = half2_to_u32(__float22half2_rn(make_float2(
                    ((a0.x + b0.x) + c0.x) + d0.x, ((a0.y + b0.y) + c0.y) + d0.y)));
                res.y = half2_to_u32(__float22half2_rn(make_float2(
                    ((a1.x + b1.x) + c1.x) + d1.x, ((a1.y + b1.y) + c1.y) + d1.y)));
                res.z = half2_to_u32(__float22half2_rn(make_float2(
                    ((a2.x + b2.x) + c2.x) + d2.x, ((a2.y + b2.y) + c2.y) + d2.y)));
                res.w = half2_to_u32(__float22half2_rn(make_float2(
                    ((a3.x + b3.x) + c3.x) + d3.x, ((a3.y + b3.y) + c3.y) + d3.y)));
                pix_dst_v[i] = res;
                self_dst_v[i] = res;
            }
        } else {
            // General canonical-order path for arbitrary hierarchical (pix, num_rc).
            for (int64_t i = tid; i < vec_n; i += stride) {
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
                for (int32_t g = 0; g < num_rc; ++g) {
                    const uint4 raw = __ldcg(s2_base_v + static_cast<int64_t>(g) * slice_stride_v + i);
                    const float2 f0 = __half22float2(u32_to_half2(raw.x));
                    const float2 f1 = __half22float2(u32_to_half2(raw.y));
                    const float2 f2 = __half22float2(u32_to_half2(raw.z));
                    const float2 f3 = __half22float2(u32_to_half2(raw.w));
                    a0 += f0.x;
                    a1 += f0.y;
                    a2 += f1.x;
                    a3 += f1.y;
                    a4 += f2.x;
                    a5 += f2.y;
                    a6 += f3.x;
                    a7 += f3.y;
                }
                uint4 res;
                res.x = half2_to_u32(__float22half2_rn(make_float2(a0, a1)));
                res.y = half2_to_u32(__float22half2_rn(make_float2(a2, a3)));
                res.z = half2_to_u32(__float22half2_rn(make_float2(a4, a5)));
                res.w = half2_to_u32(__float22half2_rn(make_float2(a6, a7)));
                for (int32_t step = 1; step < pix; ++step) {
                    const int32_t dst_rank = rc_group * pix + (my_lane ^ step);
                    uint4* dst_v = reinterpret_cast<uint4*>(
                        reinterpret_cast<__half*>(static_cast<uintptr_t>(peer_buf_ptrs[dst_rank])) +
                        parity_base + s3_off);
                    dst_v[i] = res;
                }
                self_dst_v[i] = res;
            }
        }

        const int64_t tail_start = vec_n << 3;
        for (int64_t i = tail_start + tid; i < sl.len; i += stride) {
            float acc = 0.0f;
            for (int32_t g = 0; g < num_rc; ++g) {
                acc += __half2float(ldcg_half(s2_base + static_cast<int64_t>(g) * slice_stride + i));
            }
            const __half out_h = __float2half_rn(acc);
            for (int32_t step = 1; step < pix; ++step) {
                const int32_t dst_rank = rc_group * pix + (my_lane ^ step);
                __half* dst =
                    reinterpret_cast<__half*>(static_cast<uintptr_t>(peer_buf_ptrs[dst_rank])) +
                    parity_base + s3_off;
                dst[i] = out_h;
            }
            self_dst[i] = out_h;
        }
    } else {
        for (int64_t i = tid; i < sl.len; i += stride) {
            float acc = 0.0f;
            for (int32_t g = 0; g < num_rc; ++g) {
                acc += __half2float(ldcg_half(s2_base + static_cast<int64_t>(g) * slice_stride + i));
            }
            const __half out_h = __float2half_rn(acc);
            for (int32_t step = 1; step < pix; ++step) {
                const int32_t dst_rank = rc_group * pix + (my_lane ^ step);
                __half* dst =
                    reinterpret_cast<__half*>(static_cast<uintptr_t>(peer_buf_ptrs[dst_rank])) +
                    parity_base + s3_off;
                dst[i] = out_h;
            }
            self_dst[i] = out_h;
        }
    }
}

// Stage 3b-sync: Intra-PIX AllGather barrier (using disjoint slot `src_rank ^ pix`) + epoch advance.
__global__ __launch_bounds__(32)
void p2p_hier_s3_barrier_advance_kernel(
    const uint64_t* __restrict__ peer_flag_ptrs,
    uint32_t* __restrict__ local_flags,
    uint64_t* __restrict__ epoch_ptr,
    int32_t world_size,
    int32_t rank,
    int32_t pix) {
    const int32_t lane = static_cast<int32_t>(threadIdx.x);
    const uint32_t next_epoch = sm75_next_epoch_nonzero(static_cast<uint32_t>(epoch_ptr[0]));
    const int32_t parity = static_cast<int32_t>(next_epoch & 1u);
    const int32_t rc_group = rank / pix;
    const int32_t my_lane = rank % pix;
    const int32_t my_s3_slot = rank ^ pix;

    __threadfence_system();

    if (lane >= 1 && lane < pix) {
        const int32_t peer = rc_group * pix + (my_lane ^ lane);
        uint32_t* dst_flags =
            reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(peer_flag_ptrs[peer]));
        store_release_system(dst_flags + parity * world_size + my_s3_slot, next_epoch);
    }
    __syncwarp();
    if (lane >= 1 && lane < pix) {
        const int32_t src_rank = rc_group * pix + (my_lane ^ lane);
        const int32_t src_s3_slot = src_rank ^ pix;
        if (!wait_for_epoch(local_flags + parity * world_size + src_s3_slot, next_epoch)) {
            asm volatile("trap;");
        }
    }
    __syncwarp();
    if (lane == 0) {
        epoch_ptr[0] = static_cast<uint64_t>(next_epoch);
    }
}

// Stage 3c (pure AR): Copy peer-owned slices from Region S3 into `output` (own slice already written!).
__global__ __launch_bounds__(kArThreads)
void p2p_hier_s3_copy_peers_fp16_kernel(
    const __half* __restrict__ local_staging,
    const uint64_t* __restrict__ epoch_ptr,
    __half* __restrict__ output,
    int64_t elems,
    int64_t slice_stride,
    int32_t world_size,
    int32_t rank,
    int32_t pix) {
    const int32_t step = static_cast<int32_t>(blockIdx.y) + 1;
    if (step >= pix) {
        return;
    }
    const int32_t my_lane = rank % pix;
    const int32_t src_lane = my_lane ^ step;
    const HierSlice sl = hier_slice_bounds(elems, slice_stride, src_lane);
    if (sl.len <= 0) {
        return;
    }

    const uint64_t cur_epoch = epoch_ptr[0];
    const int64_t parity = static_cast<int64_t>(cur_epoch & 1ULL);
    const int64_t slot_stride = p2p_fp16_slot_stride(epoch_ptr, elems);
    const int64_t parity_base = parity * static_cast<int64_t>(world_size) * slot_stride;
    const int32_t num_rc = world_size / pix;
    const int64_t s3_off = static_cast<int64_t>(pix + num_rc) * slice_stride + sl.start;

    const __half* src = local_staging + parity_base + s3_off;
    __half* dst = output + sl.start;

    const int64_t tid = static_cast<int64_t>(blockIdx.x) * kArThreads + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * kArThreads;

    if (is_aligned_16_dev(src) && is_aligned_16_dev(dst)) {
        const int64_t vec_n = sl.len >> 3;
        const uint4* src_v = reinterpret_cast<const uint4*>(src);
        uint4* dst_v = reinterpret_cast<uint4*>(dst);
        for (int64_t i = tid; i < vec_n; i += stride) {
            dst_v[i] = __ldcg(src_v + i);
        }
        const int64_t tail_start = vec_n << 3;
        for (int64_t i = tail_start + tid; i < sl.len; i += stride) {
            dst[i] = ldcg_half(src + i);
        }
    } else {
        for (int64_t i = tid; i < sl.len; i += stride) {
            dst[i] = ldcg_half(src + i);
        }
    }
}

// Stage 3c (fused Residual + RMSNorm, vec8 single-pass): reads contiguous reduced Region S3.
__global__ __launch_bounds__(kArThreads)
void p2p_hier_s3_residual_rmsnorm_vec8_kernel(
    const uint4* __restrict__ local_staging_v,
    const uint64_t* __restrict__ epoch_ptr,
    uint4* local_residual_v,
    const uint4* __restrict__ rmsnorm_weight_v,
    uint4* output_v,
    int64_t num_tokens,
    int32_t hidden_size,
    int64_t slice_stride,
    int32_t world_size,
    int32_t pix,
    float eps) {
    __shared__ float s_warps[kArWarps];
    __shared__ float s_rrms;

    const int64_t t = static_cast<int64_t>(blockIdx.x);
    if (t >= num_tokens) {
        return;
    }

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t hidden_vec8 = hidden_size >> 3;
    const int64_t elems = num_tokens * static_cast<int64_t>(hidden_size);
    const int64_t slot_stride_v = p2p_fp16_slot_stride(epoch_ptr, elems) >> 3;
    const uint64_t cur_epoch = epoch_ptr[0];
    const int64_t parity = static_cast<int64_t>(cur_epoch & 1ULL);
    const int32_t num_rc = world_size / pix;
    const int64_t s3_off_v =
        parity * static_cast<int64_t>(world_size) * slot_stride_v +
        static_cast<int64_t>(pix + num_rc) * (slice_stride >> 3);
    const bool active = (tid < hidden_vec8);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    float sq = 0.0f;

    if (active) {
        const uint4 raw = __ldcg(local_staging_v + s3_off_v + t * hidden_vec8 + tid);
        const float2 f0 = __half22float2(u32_to_half2(raw.x));
        const float2 f1 = __half22float2(u32_to_half2(raw.y));
        const float2 f2 = __half22float2(u32_to_half2(raw.z));
        const float2 f3 = __half22float2(u32_to_half2(raw.w));
        a0 = f0.x;
        a1 = f0.y;
        a2 = f1.x;
        a3 = f1.y;
        a4 = f2.x;
        a5 = f2.y;
        a6 = f3.x;
        a7 = f3.y;

        if (local_residual_v != nullptr) {
            const uint4 rraw = local_residual_v[t * hidden_vec8 + tid];
            const float2 r0 = __half22float2(u32_to_half2(rraw.x));
            const float2 r1 = __half22float2(u32_to_half2(rraw.y));
            const float2 r2 = __half22float2(u32_to_half2(rraw.z));
            const float2 r3 = __half22float2(u32_to_half2(rraw.w));
            a0 += r0.x;
            a1 += r0.y;
            a2 += r1.x;
            a3 += r1.y;
            a4 += r2.x;
            a5 += r2.y;
            a6 += r3.x;
            a7 += r3.y;

            uint4 rnew;
            rnew.x = half2_to_u32(__float22half2_rn(make_float2(a0, a1)));
            rnew.y = half2_to_u32(__float22half2_rn(make_float2(a2, a3)));
            rnew.z = half2_to_u32(__float22half2_rn(make_float2(a4, a5)));
            rnew.w = half2_to_u32(__float22half2_rn(make_float2(a6, a7)));
            local_residual_v[t * hidden_vec8 + tid] = rnew;
        }
        sq = a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3 +
             a4 * a4 + a5 * a5 + a6 * a6 + a7 * a7;
    }

    const float total_sq = block_reduce_sum(sq, s_warps);
    if (tid == 0) {
        s_rrms = rsqrtf(total_sq / static_cast<float>(hidden_size) + eps);
    }
    __syncthreads();

    if (active) {
        const float rrms = s_rrms;
        const uint4 wraw = rmsnorm_weight_v[tid];
        const float2 w0 = __half22float2(u32_to_half2(wraw.x));
        const float2 w1 = __half22float2(u32_to_half2(wraw.y));
        const float2 w2 = __half22float2(u32_to_half2(wraw.z));
        const float2 w3 = __half22float2(u32_to_half2(wraw.w));

        uint4 out_v;
        out_v.x = half2_to_u32(__float22half2_rn(make_float2(a0 * rrms * w0.x, a1 * rrms * w0.y)));
        out_v.y = half2_to_u32(__float22half2_rn(make_float2(a2 * rrms * w1.x, a3 * rrms * w1.y)));
        out_v.z = half2_to_u32(__float22half2_rn(make_float2(a4 * rrms * w2.x, a5 * rrms * w2.y)));
        out_v.w = half2_to_u32(__float22half2_rn(make_float2(a6 * rrms * w3.x, a7 * rrms * w3.y)));
        output_v[t * hidden_vec8 + tid] = out_v;
    }
}

// Stage 3c (fused Residual + RMSNorm, vec8 2-pass for hidden_size > 2048, e.g. Qwen3.8 H=5120).
__global__ __launch_bounds__(kArThreads)
void p2p_hier_s3_residual_rmsnorm_vec8_twopass_kernel(
    const uint4* __restrict__ local_staging_v,
    const uint64_t* __restrict__ epoch_ptr,
    uint4* local_residual_v,
    const uint4* __restrict__ rmsnorm_weight_v,
    uint4* output_v,
    int64_t num_tokens,
    int32_t hidden_size,
    int64_t slice_stride,
    int32_t world_size,
    int32_t pix,
    float eps) {
    __shared__ float s_warps[kArWarps];
    __shared__ float s_rrms;

    const int64_t t = static_cast<int64_t>(blockIdx.x);
    if (t >= num_tokens) {
        return;
    }

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t hidden_vec8 = hidden_size >> 3;
    const int64_t elems = num_tokens * static_cast<int64_t>(hidden_size);
    const int64_t slot_stride_v = p2p_fp16_slot_stride(epoch_ptr, elems) >> 3;
    const uint64_t cur_epoch = epoch_ptr[0];
    const int64_t parity = static_cast<int64_t>(cur_epoch & 1ULL);
    const int32_t num_rc = world_size / pix;
    const int64_t s3_off_v =
        parity * static_cast<int64_t>(world_size) * slot_stride_v +
        static_cast<int64_t>(pix + num_rc) * (slice_stride >> 3);

    const uint4* s3_row = local_staging_v + s3_off_v + t * hidden_vec8;
    uint4* res_row = (local_residual_v != nullptr) ? (local_residual_v + t * hidden_vec8) : nullptr;
    uint4* out_row = output_v + t * hidden_vec8;

    float sq_sum = 0.0f;
    for (int32_t v = tid; v < hidden_vec8; v += kArThreads) {
        const uint4 raw = __ldcg(s3_row + v);
        const float2 f0 = __half22float2(u32_to_half2(raw.x));
        const float2 f1 = __half22float2(u32_to_half2(raw.y));
        const float2 f2 = __half22float2(u32_to_half2(raw.z));
        const float2 f3 = __half22float2(u32_to_half2(raw.w));
        float a0 = f0.x, a1 = f0.y, a2 = f1.x, a3 = f1.y;
        float a4 = f2.x, a5 = f2.y, a6 = f3.x, a7 = f3.y;

        if (res_row != nullptr) {
            const uint4 rraw = res_row[v];
            const float2 r0 = __half22float2(u32_to_half2(rraw.x));
            const float2 r1 = __half22float2(u32_to_half2(rraw.y));
            const float2 r2 = __half22float2(u32_to_half2(rraw.z));
            const float2 r3 = __half22float2(u32_to_half2(rraw.w));
            a0 += r0.x;
            a1 += r0.y;
            a2 += r1.x;
            a3 += r1.y;
            a4 += r2.x;
            a5 += r2.y;
            a6 += r3.x;
            a7 += r3.y;
        }
        uint4 packed;
        packed.x = half2_to_u32(__float22half2_rn(make_float2(a0, a1)));
        packed.y = half2_to_u32(__float22half2_rn(make_float2(a2, a3)));
        packed.z = half2_to_u32(__float22half2_rn(make_float2(a4, a5)));
        packed.w = half2_to_u32(__float22half2_rn(make_float2(a6, a7)));
        if (res_row != nullptr) {
            res_row[v] = packed;
        } else {
            out_row[v] = packed;
        }
        sq_sum += a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3 +
                  a4 * a4 + a5 * a5 + a6 * a6 + a7 * a7;
    }

    const float total_sq = block_reduce_sum(sq_sum, s_warps);
    if (tid == 0) {
        s_rrms = rsqrtf(total_sq / static_cast<float>(hidden_size) + eps);
    }
    __syncthreads();

    const float rrms = s_rrms;
    const uint4* norm_src = (res_row != nullptr) ? res_row : out_row;
    for (int32_t v = tid; v < hidden_vec8; v += kArThreads) {
        const uint4 vraw = norm_src[v];
        const uint4 wraw = rmsnorm_weight_v[v];
        const float2 f0 = __half22float2(u32_to_half2(vraw.x));
        const float2 f1 = __half22float2(u32_to_half2(vraw.y));
        const float2 f2 = __half22float2(u32_to_half2(vraw.z));
        const float2 f3 = __half22float2(u32_to_half2(vraw.w));
        const float2 w0 = __half22float2(u32_to_half2(wraw.x));
        const float2 w1 = __half22float2(u32_to_half2(wraw.y));
        const float2 w2 = __half22float2(u32_to_half2(wraw.z));
        const float2 w3 = __half22float2(u32_to_half2(wraw.w));

        uint4 out_v;
        out_v.x = half2_to_u32(__float22half2_rn(make_float2(f0.x * rrms * w0.x, f0.y * rrms * w0.y)));
        out_v.y = half2_to_u32(__float22half2_rn(make_float2(f1.x * rrms * w1.x, f1.y * rrms * w1.y)));
        out_v.z = half2_to_u32(__float22half2_rn(make_float2(f2.x * rrms * w2.x, f2.y * rrms * w2.y)));
        out_v.w = half2_to_u32(__float22half2_rn(make_float2(f3.x * rrms * w3.x, f3.y * rrms * w3.y)));
        out_row[v] = out_v;
    }
}

__global__ __launch_bounds__(kArThreads)
void p2p_hier_s3_residual_rmsnorm_scalar_kernel(
    const __half* __restrict__ local_staging,
    const uint64_t* __restrict__ epoch_ptr,
    __half* local_residual,
    const __half* __restrict__ rmsnorm_weight,
    __half* output,
    int64_t num_tokens,
    int32_t hidden_size,
    int64_t slice_stride,
    int32_t world_size,
    int32_t pix,
    float eps) {
    __shared__ float s_warps[kArWarps];
    __shared__ float s_rrms;

    const int64_t t = static_cast<int64_t>(blockIdx.x);
    if (t >= num_tokens) {
        return;
    }

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int64_t elems = num_tokens * static_cast<int64_t>(hidden_size);
    const int64_t slot_stride = p2p_fp16_slot_stride(epoch_ptr, elems);
    const uint64_t cur_epoch = epoch_ptr[0];
    const int64_t parity = static_cast<int64_t>(cur_epoch & 1ULL);
    const int32_t num_rc = world_size / pix;
    const __half* s3_row = local_staging + parity * static_cast<int64_t>(world_size) * slot_stride +
                           static_cast<int64_t>(pix + num_rc) * slice_stride + t * hidden_size;
    __half* res_row = (local_residual != nullptr) ? (local_residual + t * hidden_size) : nullptr;
    __half* out_row = output + t * hidden_size;

    float sq_sum = 0.0f;
    for (int32_t h = tid; h < hidden_size; h += kArThreads) {
        float val = __half2float(ldcg_half(s3_row + h));
        if (res_row != nullptr) {
            val += __half2float(res_row[h]);
            res_row[h] = __float2half_rn(val);
        } else {
            out_row[h] = __float2half_rn(val);
        }
        sq_sum += val * val;
    }

    const float total_sq = block_reduce_sum(sq_sum, s_warps);
    if (tid == 0) {
        s_rrms = rsqrtf(total_sq / static_cast<float>(hidden_size) + eps);
    }
    __syncthreads();

    const float rrms = s_rrms;
    const __half* norm_src = (res_row != nullptr) ? res_row : out_row;
    for (int32_t h = tid; h < hidden_size; h += kArThreads) {
        const float v = __half2float(norm_src[h]);
        const float w = __half2float(rmsnorm_weight[h]);
        out_row[h] = __float2half_rn(v * rrms * w);
    }
}

// Stage 3c (fused HC Combine + (1+w) RMSNorm, vec8 single-pass): reads contiguous Region S3.
__global__ __launch_bounds__(kArThreads)
void p2p_hier_s3_hc_combine_norm_vec8_kernel(
    const uint4* __restrict__ local_staging_v,
    const uint64_t* __restrict__ epoch_ptr,
    uint4* __restrict__ out_ar_v,
    const uint4* residual_v,
    const __half* __restrict__ inj_logits,
    const uint4* __restrict__ norm_w_v,
    uint4* out_res_v,
    uint4* __restrict__ out_xn_v,
    int64_t num_tokens,
    int32_t hidden_size,
    int32_t hc_count,
    int64_t slice_stride,
    int32_t world_size,
    int32_t pix,
    float eps) {
    __shared__ float s_warps[kArWarps];
    __shared__ float s_rrms;

    const int64_t t = static_cast<int64_t>(blockIdx.x);
    const int32_t s = static_cast<int32_t>(blockIdx.y);
    if (t >= num_tokens || s >= hc_count) {
        return;
    }

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t hidden_vec8 = hidden_size >> 3;
    const int64_t elems = num_tokens * static_cast<int64_t>(hidden_size);
    const int64_t slot_stride_v = p2p_fp16_slot_stride(epoch_ptr, elems) >> 3;
    const uint64_t cur_epoch = epoch_ptr[0];
    const int64_t parity = static_cast<int64_t>(cur_epoch & 1ULL);
    const int32_t num_rc = world_size / pix;
    const int64_t s3_off_v =
        parity * static_cast<int64_t>(world_size) * slot_stride_v +
        static_cast<int64_t>(pix + num_rc) * (slice_stride >> 3);
    const bool active = (tid < hidden_vec8);
    const bool do_norm = (out_xn_v != nullptr && norm_w_v != nullptr);
    const float inj = hc_inj_scale_f32(inj_logits, t, s, hc_count);
    const int64_t ts_off = (t * hc_count + s) * hidden_vec8;

    float h0x = 0.0f, h0y = 0.0f, h1x = 0.0f, h1y = 0.0f;
    float h2x = 0.0f, h2y = 0.0f, h3x = 0.0f, h3y = 0.0f;
    float sq = 0.0f;

    if (active) {
        const int64_t tok_off = t * hidden_vec8 + tid;
        const uint4 braw = __ldcg(local_staging_v + s3_off_v + tok_off);
        if (out_ar_v != nullptr && s == 0) {
            out_ar_v[tok_off] = braw;
        }
        const float2 bf0 = __half22float2(u32_to_half2(braw.x));
        const float2 bf1 = __half22float2(u32_to_half2(braw.y));
        const float2 bf2 = __half22float2(u32_to_half2(braw.z));
        const float2 bf3 = __half22float2(u32_to_half2(braw.w));

        const uint4 rraw = residual_v[ts_off + tid];
        const float2 r0 = __half22float2(u32_to_half2(rraw.x));
        const float2 r1 = __half22float2(u32_to_half2(rraw.y));
        const float2 r2 = __half22float2(u32_to_half2(rraw.z));
        const float2 r3 = __half22float2(u32_to_half2(rraw.w));

        const __half2 rh0 = __float22half2_rn(make_float2(r0.x + inj * bf0.x, r0.y + inj * bf0.y));
        const __half2 rh1 = __float22half2_rn(make_float2(r1.x + inj * bf1.x, r1.y + inj * bf1.y));
        const __half2 rh2 = __float22half2_rn(make_float2(r2.x + inj * bf2.x, r2.y + inj * bf2.y));
        const __half2 rh3 = __float22half2_rn(make_float2(r3.x + inj * bf3.x, r3.y + inj * bf3.y));

        if (out_res_v != nullptr) {
            uint4 res_v;
            res_v.x = half2_to_u32(rh0);
            res_v.y = half2_to_u32(rh1);
            res_v.z = half2_to_u32(rh2);
            res_v.w = half2_to_u32(rh3);
            out_res_v[ts_off + tid] = res_v;
        }
        if (do_norm) {
            const float2 hf0 = __half22float2(rh0);
            const float2 hf1 = __half22float2(rh1);
            const float2 hf2 = __half22float2(rh2);
            const float2 hf3 = __half22float2(rh3);
            h0x = hf0.x;
            h0y = hf0.y;
            h1x = hf1.x;
            h1y = hf1.y;
            h2x = hf2.x;
            h2y = hf2.y;
            h3x = hf3.x;
            h3y = hf3.y;
            sq = h0x * h0x + h0y * h0y + h1x * h1x + h1y * h1y +
                 h2x * h2x + h2y * h2y + h3x * h3x + h3y * h3y;
        }
    }

    if (!do_norm) {
        return;
    }

    const float total_sq = block_reduce_sum(sq, s_warps);
    if (tid == 0) {
        s_rrms = rsqrtf(total_sq / static_cast<float>(hidden_size) + eps);
    }
    __syncthreads();

    if (active) {
        const float rrms = s_rrms;
        const uint4 wraw = norm_w_v[static_cast<int64_t>(s) * hidden_vec8 + tid];
        const float2 w0 = __half22float2(u32_to_half2(wraw.x));
        const float2 w1 = __half22float2(u32_to_half2(wraw.y));
        const float2 w2 = __half22float2(u32_to_half2(wraw.z));
        const float2 w3 = __half22float2(u32_to_half2(wraw.w));

        uint4 xn_v;
        xn_v.x = half2_to_u32(__float22half2_rn(make_float2(
            h0x * rrms * (1.0f + w0.x), h0y * rrms * (1.0f + w0.y))));
        xn_v.y = half2_to_u32(__float22half2_rn(make_float2(
            h1x * rrms * (1.0f + w1.x), h1y * rrms * (1.0f + w1.y))));
        xn_v.z = half2_to_u32(__float22half2_rn(make_float2(
            h2x * rrms * (1.0f + w2.x), h2y * rrms * (1.0f + w2.y))));
        xn_v.w = half2_to_u32(__float22half2_rn(make_float2(
            h3x * rrms * (1.0f + w3.x), h3y * rrms * (1.0f + w3.y))));
        out_xn_v[ts_off + tid] = xn_v;
    }
}

__global__ __launch_bounds__(kArThreads)
void p2p_hier_s3_hc_combine_norm_scalar_kernel(
    const __half* __restrict__ local_staging,
    const uint64_t* __restrict__ epoch_ptr,
    __half* __restrict__ out_ar,
    const __half* residual,
    const __half* __restrict__ inj_logits,
    const __half* __restrict__ norm_w,
    __half* out_res,
    __half* __restrict__ out_xn,
    int64_t num_tokens,
    int32_t hidden_size,
    int32_t hc_count,
    int64_t slice_stride,
    int32_t world_size,
    int32_t pix,
    float eps) {
    __shared__ float s_warps[kArWarps];
    __shared__ float s_rrms;

    const int64_t t = static_cast<int64_t>(blockIdx.x);
    const int32_t s = static_cast<int32_t>(blockIdx.y);
    if (t >= num_tokens || s >= hc_count) {
        return;
    }

    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int64_t elems = num_tokens * static_cast<int64_t>(hidden_size);
    const int64_t slot_stride = p2p_fp16_slot_stride(epoch_ptr, elems);
    const uint64_t cur_epoch = epoch_ptr[0];
    const int64_t parity = static_cast<int64_t>(cur_epoch & 1ULL);
    const int32_t num_rc = world_size / pix;
    const __half* s3_row = local_staging + parity * static_cast<int64_t>(world_size) * slot_stride +
                           static_cast<int64_t>(pix + num_rc) * slice_stride + t * hidden_size;

    const int64_t ts_off = (t * hc_count + s) * hidden_size;
    const __half* res_row = residual + ts_off;
    __half* out_res_row = (out_res != nullptr) ? (out_res + ts_off) : nullptr;
    __half* out_ar_row = (out_ar != nullptr && s == 0) ? (out_ar + t * hidden_size) : nullptr;
    const bool do_norm = (out_xn != nullptr && norm_w != nullptr);
    const float inj = hc_inj_scale_f32(inj_logits, t, s, hc_count);

    float sq = 0.0f;
    for (int32_t d = tid; d < hidden_size; d += kArThreads) {
        const __half bh = ldcg_half(s3_row + d);
        if (out_ar_row != nullptr) {
            out_ar_row[d] = bh;
        }
        const __half h_res = __float2half_rn(__half2float(res_row[d]) + inj * __half2float(bh));
        if (out_res_row != nullptr) {
            out_res_row[d] = h_res;
        }
        if (do_norm) {
            const float hf = __half2float(h_res);
            sq += hf * hf;
        }
    }

    if (!do_norm) {
        return;
    }

    const float total_sq = block_reduce_sum(sq, s_warps);
    if (tid == 0) {
        s_rrms = rsqrtf(total_sq / static_cast<float>(hidden_size) + eps);
    }
    __syncthreads();

    const float rrms = s_rrms;
    const __half* nw_row = norm_w + static_cast<int64_t>(s) * hidden_size;
    __half* out_xn_row = out_xn + ts_off;
    for (int32_t d = tid; d < hidden_size; d += kArThreads) {
        const __half h_res = (out_res_row != nullptr)
                                 ? out_res_row[d]
                                 : __float2half_rn(__half2float(res_row[d]) + inj * __half2float(ldcg_half(s3_row + d)));
        const float y = __half2float(h_res) * rrms * (1.0f + __half2float(nw_row[d]));
        out_xn_row[d] = __float2half_rn(y);
    }
}

// Host launcher for Stages 1-3 + Stage 3 barrier/advance of 2-Stage Hierarchical PIX+NODE P2P.
// When `output_self != nullptr`, writes self slice directly into `output_self` (pure AR);
// otherwise populates contiguous Region S3 inside `local_staging` for fused Stage 3c kernels.
__host__ Sm75Status launch_hier_pix_node_stages123(
    const Sm75P2pAllReduceArgs* args,
    __half* output_self,
    int64_t elems,
    int64_t slice_stride,
    cudaStream_t cu_stream) {
    const int32_t pix = args->pix_group_size;
    const bool likely_vec8 = is_aligned_16(args->local_input) && is_aligned_16(args->local_staging);
    const unsigned int blocks_x = hier_grid_blocks_x(likely_vec8 ? (slice_stride >> 3) : slice_stride);

    // Stage 1: Intra-PIX Reduce-Scatter push + barrier
    const dim3 s1_grid(blocks_x, static_cast<unsigned int>(pix - 1));
    p2p_hier_s1_push_fp16_kernel<<<s1_grid, kArThreads, 0, cu_stream>>>(
        static_cast<const __half*>(args->local_input),
        args->peer_buf_ptrs,
        args->epoch,
        elems,
        slice_stride,
        args->world_size,
        args->rank,
        pix);
    if (cudaGetLastError() != cudaSuccess) {
        return SM75_ERR_CUDA;
    }

    p2p_hier_s1_barrier_kernel<<<1, 32, 0, cu_stream>>>(
        args->peer_flag_ptrs,
        args->local_flags,
        args->epoch,
        args->world_size,
        args->rank,
        pix);
    if (cudaGetLastError() != cudaSuccess) {
        return SM75_ERR_CUDA;
    }

    // Stage 2: Intra-PIX Reduce + Cross-RC Exchange push + barrier (ONLY 1/pix traffic across RC!)
    p2p_hier_s2_reduce_push_fp16_kernel<<<blocks_x, kArThreads, 0, cu_stream>>>(
        static_cast<const __half*>(args->local_input),
        args->peer_buf_ptrs,
        static_cast<__half*>(args->local_staging),
        args->epoch,
        elems,
        slice_stride,
        args->world_size,
        args->rank,
        pix);
    if (cudaGetLastError() != cudaSuccess) {
        return SM75_ERR_CUDA;
    }

    p2p_hier_s2_barrier_kernel<<<1, 32, 0, cu_stream>>>(
        args->peer_flag_ptrs,
        args->local_flags,
        args->epoch,
        args->world_size,
        args->rank,
        pix);
    if (cudaGetLastError() != cudaSuccess) {
        return SM75_ERR_CUDA;
    }

    // Stage 3: Cross-RC Reduce + Intra-PIX AllGather push + disjoint-slot barrier + epoch advance
    p2p_hier_s3_reduce_push_fp16_kernel<<<blocks_x, kArThreads, 0, cu_stream>>>(
        args->peer_buf_ptrs,
        static_cast<__half*>(args->local_staging),
        args->epoch,
        output_self,
        elems,
        slice_stride,
        args->world_size,
        args->rank,
        pix);
    if (cudaGetLastError() != cudaSuccess) {
        return SM75_ERR_CUDA;
    }

    p2p_hier_s3_barrier_advance_kernel<<<1, 32, 0, cu_stream>>>(
        args->peer_flag_ptrs,
        args->local_flags,
        args->epoch,
        args->world_size,
        args->rank,
        pix);
    if (cudaGetLastError() != cudaSuccess) {
        return SM75_ERR_CUDA;
    }
    return SM75_OK;
}

// =========================================================================
// R1A-5A: Prefill Copy-Engine DMA Hierarchical PIX+NODE AllGather & ReduceScatter
//
// Uses hardware Copy Engine (`cudaMemcpyAsync` posted PCIe writes) + lightweight
// 1-warp system-scope barriers + SM75 L1-coherent `__ldcg` local unpack/reduce.
// On 4xT10 (Switchtec PIX=2 pairs {0,1}, {2,3}):
//   - AllGather:     ONLY 1x shard (5 MiB) crosses Root Complex per GPU (3x less than NCCL Ring!).
//   - ReduceScatter: ONLY 1x shard (5 MiB) crosses Root Complex per GPU (3x less than NCCL Ring!).
// Guaranteed 0 B LMEM, zero stale SM75 L1 lines, zero cross-parity races.
// =========================================================================

__global__ __launch_bounds__(32)
void p2p_dma_flat_barrier_kernel(
    const uint64_t* __restrict__ dev_peer_flag_ptrs,
    uint32_t* __restrict__ local_flags,
    uint32_t epoch32,
    int32_t parity,
    int32_t world_size,
    int32_t rank) {
    const int32_t lane = static_cast<int32_t>(threadIdx.x);
    __threadfence_system();

    if (lane >= 1 && lane < world_size) {
        const int32_t peer = rank ^ lane;
        uint32_t* dst_flags =
            reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(dev_peer_flag_ptrs[peer]));
        store_release_system(dst_flags + parity * world_size + rank, epoch32);
    }
    __syncwarp();
    if (lane >= 1 && lane < world_size) {
        const int32_t src_rank = rank ^ lane;
        if (!wait_for_epoch(local_flags + parity * world_size + src_rank, epoch32)) {
            asm volatile("trap;");
        }
    }
    __syncwarp();
}

// Hierarchical DMA AllGather Stage 1 barrier: syncs all cross-RC + intra-PIX peers in 1 warp.
__global__ __launch_bounds__(32)
void p2p_dma_ag_s1_barrier_kernel(
    const uint64_t* __restrict__ dev_peer_flag_ptrs,
    uint32_t* __restrict__ local_flags,
    uint32_t epoch32,
    int32_t parity,
    int32_t world_size,
    int32_t rank,
    int32_t pix) {
    const int32_t lane = static_cast<int32_t>(threadIdx.x);
    const int32_t rc_group = rank / pix;
    const int32_t my_lane = rank % pix;
    const int32_t num_rc = world_size / pix;

    __threadfence_system();

    int32_t peer = -1;
    if (lane >= 1 && lane < num_rc) {
        peer = (rc_group ^ lane) * pix + my_lane;
    } else if (lane >= num_rc && lane < (num_rc + pix - 1)) {
        const int32_t step = lane - num_rc + 1;
        peer = rc_group * pix + (my_lane ^ step);
    }

    if (peer >= 0) {
        uint32_t* dst_flags =
            reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(dev_peer_flag_ptrs[peer]));
        store_release_system(dst_flags + parity * world_size + rank, epoch32);
    }
    __syncwarp();
    if (peer >= 0) {
        if (!wait_for_epoch(local_flags + parity * world_size + peer, epoch32)) {
            asm volatile("trap;");
        }
    }
    __syncwarp();
}

// Hierarchical DMA AllGather Stage 2 barrier: intra-PIX sync on disjoint slot `src_rank ^ pix`.
__global__ __launch_bounds__(32)
void p2p_dma_ag_s2_barrier_kernel(
    const uint64_t* __restrict__ dev_peer_flag_ptrs,
    uint32_t* __restrict__ local_flags,
    uint32_t epoch32,
    int32_t parity,
    int32_t world_size,
    int32_t rank,
    int32_t pix) {
    const int32_t lane = static_cast<int32_t>(threadIdx.x);
    const int32_t rc_group = rank / pix;
    const int32_t my_lane = rank % pix;
    const int32_t my_s2_slot = rank ^ pix;

    __threadfence_system();

    if (lane >= 1 && lane < pix) {
        const int32_t peer = rc_group * pix + (my_lane ^ lane);
        uint32_t* dst_flags =
            reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(dev_peer_flag_ptrs[peer]));
        store_release_system(dst_flags + parity * world_size + my_s2_slot, epoch32);
    }
    __syncwarp();
    if (lane >= 1 && lane < pix) {
        const int32_t src_rank = rc_group * pix + (my_lane ^ lane);
        if (!wait_for_epoch(local_flags + parity * world_size + (src_rank ^ pix), epoch32)) {
            asm volatile("trap;");
        }
    }
    __syncwarp();
}

// SM75 L1-coherent unpack for DMA AllGather: copies self directly from `local_input` and
// all remote shards from `local_staging[parity, p]` via `__ldcg` into contiguous `output`.
__global__ __launch_bounds__(kArThreads)
void p2p_dma_ag_unpack_ldcg_kernel(
    const __half* local_input,
    const __half* __restrict__ local_staging,
    __half* output,
    int64_t shard_elems,
    int64_t slot_stride_elems,
    int32_t parity,
    int32_t world_size,
    int32_t rank) {
    const int32_t p = static_cast<int32_t>(blockIdx.y);
    if (p >= world_size) {
        return;
    }

    __half* dst = output + static_cast<int64_t>(p) * shard_elems;
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * kArThreads + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * kArThreads;

    if (p == rank) {
        if (dst == local_input) {
            return;
        }
        if (is_aligned_16_dev(local_input) && is_aligned_16_dev(dst)) {
            const int64_t vec_n = shard_elems >> 3;
            const uint4* src_v = reinterpret_cast<const uint4*>(local_input);
            uint4* dst_v = reinterpret_cast<uint4*>(dst);
            for (int64_t i = tid; i < vec_n; i += stride) {
                dst_v[i] = src_v[i];
            }
            const int64_t tail_start = vec_n << 3;
            for (int64_t i = tail_start + tid; i < shard_elems; i += stride) {
                dst[i] = local_input[i];
            }
        } else {
            for (int64_t i = tid; i < shard_elems; i += stride) {
                dst[i] = local_input[i];
            }
        }
        return;
    }

    const __half* src =
        local_staging + (static_cast<int64_t>(parity) * world_size + p) * slot_stride_elems;
    if (is_aligned_16_dev(src) && is_aligned_16_dev(dst)) {
        const int64_t vec_n = shard_elems >> 3;
        const uint4* src_v = reinterpret_cast<const uint4*>(src);
        uint4* dst_v = reinterpret_cast<uint4*>(dst);
        for (int64_t i = tid; i < vec_n; i += stride) {
            dst_v[i] = __ldcg(src_v + i);
        }
        const int64_t tail_start = vec_n << 3;
        for (int64_t i = tail_start + tid; i < shard_elems; i += stride) {
            dst[i] = ldcg_half(src + i);
        }
    } else {
        for (int64_t i = tid; i < shard_elems; i += stride) {
            dst[i] = ldcg_half(src + i);
        }
    }
}

// Hierarchical DMA ReduceScatter Stage 1 barrier: intra-PIX peers on slot `src_rank`.
__global__ __launch_bounds__(32)
void p2p_dma_rs_s1_barrier_kernel(
    const uint64_t* __restrict__ dev_peer_flag_ptrs,
    uint32_t* __restrict__ local_flags,
    uint32_t epoch32,
    int32_t parity,
    int32_t world_size,
    int32_t rank,
    int32_t pix) {
    const int32_t lane = static_cast<int32_t>(threadIdx.x);
    const int32_t rc_group = rank / pix;
    const int32_t my_lane = rank % pix;

    __threadfence_system();

    if (lane >= 1 && lane < pix) {
        const int32_t peer = rc_group * pix + (my_lane ^ lane);
        uint32_t* dst_flags =
            reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(dev_peer_flag_ptrs[peer]));
        store_release_system(dst_flags + parity * world_size + rank, epoch32);
    }
    __syncwarp();
    if (lane >= 1 && lane < pix) {
        const int32_t src_rank = rc_group * pix + (my_lane ^ lane);
        if (!wait_for_epoch(local_flags + parity * world_size + src_rank, epoch32)) {
            asm volatile("trap;");
        }
    }
    __syncwarp();
}

// Hierarchical DMA ReduceScatter Stage 2a: local FP32 intra-PIX reduction for all `num_rc`
// owned shards (`g = blockIdx.y`), writing partial sum `P[g]` into `local_staging[parity, g]`.
__global__ __launch_bounds__(kArThreads)
void p2p_dma_rs_s1_reduce_kernel(
    const __half* __restrict__ local_input,
    __half* __restrict__ local_staging,
    int64_t shard_elems,
    int64_t slot_stride_elems,
    int32_t parity,
    int32_t world_size,
    int32_t rank,
    int32_t pix) {
    const int32_t num_rc = world_size / pix;
    const int32_t g = static_cast<int32_t>(blockIdx.y);
    if (g >= num_rc) {
        return;
    }

    const int32_t my_lane = rank % pix;
    const int32_t my_shard = g * pix + my_lane;
    const __half* self_in = local_input + static_cast<int64_t>(my_shard) * shard_elems;
    __half* parity_base =
        local_staging + static_cast<int64_t>(parity) * world_size * slot_stride_elems;
    __half* out_slot = parity_base + static_cast<int64_t>(g) * slot_stride_elems;

    const int64_t tid = static_cast<int64_t>(blockIdx.x) * kArThreads + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * kArThreads;

    if (is_aligned_16_dev(self_in) && is_aligned_16_dev(parity_base) &&
        ((slot_stride_elems & 7LL) == 0LL)) {
        const int64_t vec_n = shard_elems >> 3;
        const int64_t slot_stride_v = slot_stride_elems >> 3;
        const uint4* self_v = reinterpret_cast<const uint4*>(self_in);
        const uint4* base_v = reinterpret_cast<const uint4*>(parity_base);
        uint4* out_v = reinterpret_cast<uint4*>(out_slot);

        if (pix == 2) {
            // Fast path for Switchtec PIX=2 pairs (hoisted pointers, zero inner loop).
            const uint4* peer_v = base_v + static_cast<int64_t>(g) * slot_stride_v;
            for (int64_t i = tid; i < vec_n; i += stride) {
                const uint4 a_raw = self_v[i];
                const uint4 b_raw = __ldcg(peer_v + i);
                const float2 a0 = __half22float2(u32_to_half2(a_raw.x));
                const float2 a1 = __half22float2(u32_to_half2(a_raw.y));
                const float2 a2 = __half22float2(u32_to_half2(a_raw.z));
                const float2 a3 = __half22float2(u32_to_half2(a_raw.w));
                const float2 b0 = __half22float2(u32_to_half2(b_raw.x));
                const float2 b1 = __half22float2(u32_to_half2(b_raw.y));
                const float2 b2 = __half22float2(u32_to_half2(b_raw.z));
                const float2 b3 = __half22float2(u32_to_half2(b_raw.w));
                uint4 res;
                res.x = half2_to_u32(__float22half2_rn(make_float2(a0.x + b0.x, a0.y + b0.y)));
                res.y = half2_to_u32(__float22half2_rn(make_float2(a1.x + b1.x, a1.y + b1.y)));
                res.z = half2_to_u32(__float22half2_rn(make_float2(a2.x + b2.x, a2.y + b2.y)));
                res.w = half2_to_u32(__float22half2_rn(make_float2(a3.x + b3.x, a3.y + b3.y)));
                out_v[i] = res;
            }
        } else {
            // Canonical lane order for PIX=4 quads.
            for (int64_t i = tid; i < vec_n; i += stride) {
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
                for (int32_t p_lane = 0; p_lane < pix; ++p_lane) {
                    uint4 raw;
                    if (p_lane == my_lane) {
                        raw = self_v[i];
                    } else {
                        const int32_t s_idx = (p_lane < my_lane) ? p_lane : (p_lane - 1);
                        const int32_t slot = s_idx * num_rc + g;
                        raw = __ldcg(base_v + static_cast<int64_t>(slot) * slot_stride_v + i);
                    }
                    const float2 f0 = __half22float2(u32_to_half2(raw.x));
                    const float2 f1 = __half22float2(u32_to_half2(raw.y));
                    const float2 f2 = __half22float2(u32_to_half2(raw.z));
                    const float2 f3 = __half22float2(u32_to_half2(raw.w));
                    a0 += f0.x;
                    a1 += f0.y;
                    a2 += f1.x;
                    a3 += f1.y;
                    a4 += f2.x;
                    a5 += f2.y;
                    a6 += f3.x;
                    a7 += f3.y;
                }
                uint4 res;
                res.x = half2_to_u32(__float22half2_rn(make_float2(a0, a1)));
                res.y = half2_to_u32(__float22half2_rn(make_float2(a2, a3)));
                res.z = half2_to_u32(__float22half2_rn(make_float2(a4, a5)));
                res.w = half2_to_u32(__float22half2_rn(make_float2(a6, a7)));
                out_v[i] = res;
            }
        }

        const int64_t tail_start = vec_n << 3;
        for (int64_t i = tail_start + tid; i < shard_elems; i += stride) {
            float acc = 0.0f;
            for (int32_t p_lane = 0; p_lane < pix; ++p_lane) {
                __half h;
                if (p_lane == my_lane) {
                    h = self_in[i];
                } else {
                    const int32_t s_idx = (p_lane < my_lane) ? p_lane : (p_lane - 1);
                    const int32_t slot = s_idx * num_rc + g;
                    h = ldcg_half(parity_base + static_cast<int64_t>(slot) * slot_stride_elems + i);
                }
                acc += __half2float(h);
            }
            out_slot[i] = __float2half_rn(acc);
        }
    } else {
        for (int64_t i = tid; i < shard_elems; i += stride) {
            float acc = 0.0f;
            for (int32_t p_lane = 0; p_lane < pix; ++p_lane) {
                __half h;
                if (p_lane == my_lane) {
                    h = self_in[i];
                } else {
                    const int32_t s_idx = (p_lane < my_lane) ? p_lane : (p_lane - 1);
                    const int32_t slot = s_idx * num_rc + g;
                    h = ldcg_half(parity_base + static_cast<int64_t>(slot) * slot_stride_elems + i);
                }
                acc += __half2float(h);
            }
            out_slot[i] = __float2half_rn(acc);
        }
    }
}

// Hierarchical DMA ReduceScatter Stage 2b barrier: cross-RC peers on slot `src_rank`.
__global__ __launch_bounds__(32)
void p2p_dma_rs_s2_barrier_kernel(
    const uint64_t* __restrict__ dev_peer_flag_ptrs,
    uint32_t* __restrict__ local_flags,
    uint32_t epoch32,
    int32_t parity,
    int32_t world_size,
    int32_t rank,
    int32_t pix) {
    const int32_t lane = static_cast<int32_t>(threadIdx.x);
    const int32_t rc_group = rank / pix;
    const int32_t my_lane = rank % pix;
    const int32_t num_rc = world_size / pix;

    __threadfence_system();

    if (lane >= 1 && lane < num_rc) {
        const int32_t peer = (rc_group ^ lane) * pix + my_lane;
        uint32_t* dst_flags =
            reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(dev_peer_flag_ptrs[peer]));
        store_release_system(dst_flags + parity * world_size + rank, epoch32);
    }
    __syncwarp();
    if (lane >= 1 && lane < num_rc) {
        const int32_t src_rank = (rc_group ^ lane) * pix + my_lane;
        if (!wait_for_epoch(local_flags + parity * world_size + src_rank, epoch32)) {
            asm volatile("trap;");
        }
    }
    __syncwarp();
}

// Hierarchical DMA ReduceScatter Stage 3: final local cross-RC FP32 reduction -> `output`.
__global__ __launch_bounds__(kArThreads)
void p2p_dma_rs_s2_final_reduce_kernel(
    const __half* __restrict__ local_staging,
    __half* __restrict__ output,
    int64_t shard_elems,
    int64_t slot_stride_elems,
    int32_t parity,
    int32_t world_size,
    int32_t rank,
    int32_t pix) {
    const int32_t rc_group = rank / pix;
    const int32_t num_rc = world_size / pix;
    const int32_t rc_recv_base = (pix - 1) * num_rc;
    const __half* parity_base =
        local_staging + static_cast<int64_t>(parity) * world_size * slot_stride_elems;

    const int64_t tid = static_cast<int64_t>(blockIdx.x) * kArThreads + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * kArThreads;

    if (is_aligned_16_dev(parity_base) && is_aligned_16_dev(output) &&
        ((slot_stride_elems & 7LL) == 0LL)) {
        const int64_t vec_n = shard_elems >> 3;
        const int64_t slot_stride_v = slot_stride_elems >> 3;
        const uint4* base_v = reinterpret_cast<const uint4*>(parity_base);
        uint4* out_v = reinterpret_cast<uint4*>(output);

        if (num_rc == 2) {
            // Fast path for 2 RC groups (4xT10 pix=2 or 8xT10 pix=4).
            const uint4* self_s_v = base_v + static_cast<int64_t>(rc_group) * slot_stride_v;
            const uint4* peer_s_v = base_v + static_cast<int64_t>(rc_recv_base) * slot_stride_v;
            for (int64_t i = tid; i < vec_n; i += stride) {
                const uint4 a_raw = __ldcg(self_s_v + i);
                const uint4 b_raw = __ldcg(peer_s_v + i);
                const float2 a0 = __half22float2(u32_to_half2(a_raw.x));
                const float2 a1 = __half22float2(u32_to_half2(a_raw.y));
                const float2 a2 = __half22float2(u32_to_half2(a_raw.z));
                const float2 a3 = __half22float2(u32_to_half2(a_raw.w));
                const float2 b0 = __half22float2(u32_to_half2(b_raw.x));
                const float2 b1 = __half22float2(u32_to_half2(b_raw.y));
                const float2 b2 = __half22float2(u32_to_half2(b_raw.z));
                const float2 b3 = __half22float2(u32_to_half2(b_raw.w));
                uint4 res;
                res.x = half2_to_u32(__float22half2_rn(make_float2(a0.x + b0.x, a0.y + b0.y)));
                res.y = half2_to_u32(__float22half2_rn(make_float2(a1.x + b1.x, a1.y + b1.y)));
                res.z = half2_to_u32(__float22half2_rn(make_float2(a2.x + b2.x, a2.y + b2.y)));
                res.w = half2_to_u32(__float22half2_rn(make_float2(a3.x + b3.x, a3.y + b3.y)));
                out_v[i] = res;
            }
        } else {
            // Canonical RC-group order for 8xT10 (pix=2, num_rc=4).
            for (int64_t i = tid; i < vec_n; i += stride) {
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
                for (int32_t g = 0; g < num_rc; ++g) {
                    const int32_t slot =
                        (g == rc_group) ? rc_group : (rc_recv_base + ((g < rc_group) ? g : (g - 1)));
                    const uint4 raw = __ldcg(base_v + static_cast<int64_t>(slot) * slot_stride_v + i);
                    const float2 f0 = __half22float2(u32_to_half2(raw.x));
                    const float2 f1 = __half22float2(u32_to_half2(raw.y));
                    const float2 f2 = __half22float2(u32_to_half2(raw.z));
                    const float2 f3 = __half22float2(u32_to_half2(raw.w));
                    a0 += f0.x;
                    a1 += f0.y;
                    a2 += f1.x;
                    a3 += f1.y;
                    a4 += f2.x;
                    a5 += f2.y;
                    a6 += f3.x;
                    a7 += f3.y;
                }
                uint4 res;
                res.x = half2_to_u32(__float22half2_rn(make_float2(a0, a1)));
                res.y = half2_to_u32(__float22half2_rn(make_float2(a2, a3)));
                res.z = half2_to_u32(__float22half2_rn(make_float2(a4, a5)));
                res.w = half2_to_u32(__float22half2_rn(make_float2(a6, a7)));
                out_v[i] = res;
            }
        }

        const int64_t tail_start = vec_n << 3;
        for (int64_t i = tail_start + tid; i < shard_elems; i += stride) {
            float acc = 0.0f;
            for (int32_t g = 0; g < num_rc; ++g) {
                const int32_t slot =
                    (g == rc_group) ? rc_group : (rc_recv_base + ((g < rc_group) ? g : (g - 1)));
                acc += __half2float(
                    ldcg_half(parity_base + static_cast<int64_t>(slot) * slot_stride_elems + i));
            }
            output[i] = __float2half_rn(acc);
        }
    } else {
        for (int64_t i = tid; i < shard_elems; i += stride) {
            float acc = 0.0f;
            for (int32_t g = 0; g < num_rc; ++g) {
                const int32_t slot =
                    (g == rc_group) ? rc_group : (rc_recv_base + ((g < rc_group) ? g : (g - 1)));
                acc += __half2float(
                    ldcg_half(parity_base + static_cast<int64_t>(slot) * slot_stride_elems + i));
            }
            output[i] = __float2half_rn(acc);
        }
    }
}

// Flat DMA ReduceScatter local FP32 reduction (for world_size == 2 or flat PIX topologies).
__global__ __launch_bounds__(kArThreads)
void p2p_dma_rs_flat_reduce_kernel(
    const __half* local_input,
    const __half* __restrict__ local_staging,
    __half* output,
    int64_t shard_elems,
    int64_t slot_stride_elems,
    int32_t parity,
    int32_t world_size,
    int32_t rank) {
    const __half* self_in = local_input + static_cast<int64_t>(rank) * shard_elems;
    const __half* parity_base =
        local_staging + static_cast<int64_t>(parity) * world_size * slot_stride_elems;

    const int64_t tid = static_cast<int64_t>(blockIdx.x) * kArThreads + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * kArThreads;

    if (is_aligned_16_dev(self_in) && is_aligned_16_dev(parity_base) && is_aligned_16_dev(output) &&
        ((slot_stride_elems & 7LL) == 0LL)) {
        const int64_t vec_n = shard_elems >> 3;
        const int64_t slot_stride_v = slot_stride_elems >> 3;
        const uint4* self_v = reinterpret_cast<const uint4*>(self_in);
        const uint4* base_v = reinterpret_cast<const uint4*>(parity_base);
        uint4* out_v = reinterpret_cast<uint4*>(output);

        for (int64_t i = tid; i < vec_n; i += stride) {
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
            for (int32_t p = 0; p < world_size; ++p) {
                const uint4 raw =
                    (p == rank) ? self_v[i]
                                : __ldcg(base_v + static_cast<int64_t>(p) * slot_stride_v + i);
                const float2 f0 = __half22float2(u32_to_half2(raw.x));
                const float2 f1 = __half22float2(u32_to_half2(raw.y));
                const float2 f2 = __half22float2(u32_to_half2(raw.z));
                const float2 f3 = __half22float2(u32_to_half2(raw.w));
                a0 += f0.x;
                a1 += f0.y;
                a2 += f1.x;
                a3 += f1.y;
                a4 += f2.x;
                a5 += f2.y;
                a6 += f3.x;
                a7 += f3.y;
            }
            uint4 res;
            res.x = half2_to_u32(__float22half2_rn(make_float2(a0, a1)));
            res.y = half2_to_u32(__float22half2_rn(make_float2(a2, a3)));
            res.z = half2_to_u32(__float22half2_rn(make_float2(a4, a5)));
            res.w = half2_to_u32(__float22half2_rn(make_float2(a6, a7)));
            out_v[i] = res;
        }

        const int64_t tail_start = vec_n << 3;
        for (int64_t i = tail_start + tid; i < shard_elems; i += stride) {
            float acc = 0.0f;
            for (int32_t p = 0; p < world_size; ++p) {
                const __half h =
                    (p == rank) ? self_in[i]
                                : ldcg_half(parity_base + static_cast<int64_t>(p) * slot_stride_elems + i);
                acc += __half2float(h);
            }
            output[i] = __float2half_rn(acc);
        }
    } else {
        for (int64_t i = tid; i < shard_elems; i += stride) {
            float acc = 0.0f;
            for (int32_t p = 0; p < world_size; ++p) {
                const __half h =
                    (p == rank) ? self_in[i]
                                : ldcg_half(parity_base + static_cast<int64_t>(p) * slot_stride_elems + i);
                acc += __half2float(h);
            }
            output[i] = __float2half_rn(acc);
        }
    }
}

// =========================================================================
// P1-01 / P1-02 (v0.2.2): 2-Level PIX+NODE FP32 AllReduce, 2-Level PIX+NODE
// FP16 AllGather, and 1-Block SM UVA Canary (`sm75_p2p_sm_uva_canary`).
// Strictly 0 B LMEM, 0 B STACK, 100% CUDA Graph capture safe.
// =========================================================================

__host__ __device__ __forceinline__ int64_t hier_slice_stride_f32(int64_t elems, int32_t pix) {
    const int64_t base = (elems + pix - 1) / pix;
    return (base + 3LL) & ~3LL;
}

__host__ __forceinline__ bool is_valid_hier_topo(int32_t world_size, int32_t pix_group_size) {
    return (world_size == 4 && pix_group_size == 2) ||
           (world_size == 8 && (pix_group_size == 2 || pix_group_size == 4));
}

__host__ __forceinline__ bool can_use_hier_fp32(
    int64_t elems,
    int32_t world_size,
    int32_t pix_group_size) {
    if (!is_valid_hier_topo(world_size, pix_group_size)) {
        return false;
    }
    const int32_t num_rc = world_size / pix_group_size;
    const int64_t slice_stride = hier_slice_stride_f32(elems, pix_group_size);
    const int64_t total_slots = static_cast<int64_t>(2 * pix_group_size + num_rc);
    return (total_slots * slice_stride) <= (static_cast<int64_t>(world_size) * elems);
}

__device__ __forceinline__ void cta_hier_ag_s1_barrier(
    const uint64_t* __restrict__ peer_flag_ptrs,
    uint32_t* __restrict__ local_flags,
    uint32_t next_epoch,
    int32_t flag_row_off,
    int32_t world_size,
    int32_t rank,
    int32_t pix) {
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t pix_shift = (pix == 4) ? 2 : 1;
    const int32_t rc_group = rank >> pix_shift;
    const int32_t my_lane = rank & (pix - 1);
    const int32_t num_rc = world_size >> pix_shift;

    __threadfence_system();
    __syncthreads();

    if (tid < 32) {
        int32_t peer = -1;
        if (tid >= 1 && tid < num_rc) {
            peer = ((rc_group ^ tid) << pix_shift) + my_lane;
        } else if (tid >= num_rc && tid < (num_rc + pix - 1)) {
            const int32_t step = tid - num_rc + 1;
            peer = (rc_group << pix_shift) + (my_lane ^ step);
        }
        if (peer >= 0) {
            uint32_t* dst_flags =
                reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(peer_flag_ptrs[peer]));
            store_release_system(dst_flags + flag_row_off + rank, next_epoch);
        }
        __syncwarp();
        if (peer >= 0) {
            if (!wait_for_epoch(local_flags + flag_row_off + peer, next_epoch)) {
                asm volatile("trap;");
            }
        }
        __syncwarp();
    }
    __syncthreads();
}

// 2-Level PIX+NODE Single-CTA FP32 AllReduce (1 launch, in-place safe).
__global__ __launch_bounds__(kArThreads, 1)
void p2p_hier_single_cta_ar_fp32_kernel(
    const float* local_input,
    float* output,
    const uint64_t* __restrict__ peer_buf_ptrs,
    const uint64_t* __restrict__ peer_flag_ptrs,
    float* __restrict__ local_staging,
    uint32_t* __restrict__ local_flags,
    uint64_t* __restrict__ epoch_ptr,
    int64_t elems,
    int32_t world_size,
    int32_t rank,
    int32_t pix) {
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t rc_group = rank / pix;
    const int32_t my_lane = rank % pix;
    const int32_t num_rc = world_size / pix;
    const int64_t slice_stride = hier_slice_stride_f32(elems, pix);

    const uint32_t next_epoch = sm75_next_epoch_nonzero(static_cast<uint32_t>(epoch_ptr[0]));
    const int64_t parity = static_cast<int64_t>(next_epoch & 1u);
    const int64_t slot_stride = p2p_fp32_slot_stride(epoch_ptr, elems);
    const int64_t parity_base = parity * static_cast<int64_t>(world_size) * slot_stride;
    const int32_t flag_row_off = static_cast<int32_t>(parity) * world_size;

    // Stage 1: Intra-PIX Reduce-Scatter push.
    for (int32_t step = 1; step < pix; ++step) {
        const int32_t dst_lane = my_lane ^ step;
        const int32_t dst_rank = rc_group * pix + dst_lane;
        const HierSlice sl = hier_slice_bounds(elems, slice_stride, dst_lane);
        if (sl.len > 0) {
            const float* src = local_input + sl.start;
            float* dst =
                reinterpret_cast<float*>(static_cast<uintptr_t>(peer_buf_ptrs[dst_rank])) +
                parity_base + static_cast<int64_t>(my_lane) * slice_stride;
            if (is_aligned_16_dev(src) && is_aligned_16_dev(dst)) {
                const int64_t vn = sl.len >> 2;
                const float4* sv = reinterpret_cast<const float4*>(src);
                float4* dv = reinterpret_cast<float4*>(dst);
                for (int64_t i = tid; i < vn; i += kArThreads) {
                    dv[i] = sv[i];
                }
                for (int64_t i = (vn << 2) + tid; i < sl.len; i += kArThreads) {
                    dst[i] = src[i];
                }
            } else {
                for (int64_t i = tid; i < sl.len; i += kArThreads) {
                    dst[i] = src[i];
                }
            }
        }
    }

    cta_hier_s1_barrier(peer_flag_ptrs, local_flags, next_epoch, flag_row_off, rank, pix);

    // Stage 2: Intra-PIX Reduce + Cross-RC Exchange push (ONLY 1/pix traffic crosses RC!).
    const HierSlice my_sl = hier_slice_bounds(elems, slice_stride, my_lane);
    const int64_t s2_off = static_cast<int64_t>(pix + rc_group) * slice_stride;
    if (my_sl.len > 0) {
        const float* self_in = local_input + my_sl.start;
        const float* s1_base = local_staging + parity_base;
        float* local_s2 = local_staging + parity_base + s2_off;

        for (int64_t i = tid; i < my_sl.len; i += kArThreads) {
            float acc = 0.0f;
            for (int32_t p = 0; p < pix; ++p) {
                acc += (p == my_lane)
                           ? self_in[i]
                           : __ldcg(s1_base + static_cast<int64_t>(p) * slice_stride + i);
            }
            for (int32_t g = 1; g < num_rc; ++g) {
                const int32_t dst_rank = (rc_group ^ g) * pix + my_lane;
                float* dst =
                    reinterpret_cast<float*>(static_cast<uintptr_t>(peer_buf_ptrs[dst_rank])) +
                    parity_base + s2_off;
                dst[i] = acc;
            }
            local_s2[i] = acc;
        }
    }

    cta_hier_s2_barrier(
        peer_flag_ptrs, local_flags, next_epoch, flag_row_off, world_size, rank, pix);

    // Stage 3: Cross-RC Reduce + Intra-PIX AllGather push + direct self output write.
    const int64_t s2_base_off = static_cast<int64_t>(pix) * slice_stride;
    const int64_t s3_base_off = static_cast<int64_t>(pix + num_rc) * slice_stride;
    if (my_sl.len > 0) {
        const float* s2_base = local_staging + parity_base + s2_base_off;
        float* self_out = output + my_sl.start;

        for (int64_t i = tid; i < my_sl.len; i += kArThreads) {
            float acc = 0.0f;
            for (int32_t g = 0; g < num_rc; ++g) {
                acc += __ldcg(s2_base + static_cast<int64_t>(g) * slice_stride + i);
            }
            self_out[i] = acc;
            for (int32_t step = 1; step < pix; ++step) {
                const int32_t dst_rank = rc_group * pix + (my_lane ^ step);
                float* dst =
                    reinterpret_cast<float*>(static_cast<uintptr_t>(peer_buf_ptrs[dst_rank])) +
                    parity_base + s3_base_off + my_sl.start;
                dst[i] = acc;
            }
        }
    }

    cta_hier_s3_barrier_advance(
        peer_flag_ptrs, local_flags, epoch_ptr, next_epoch, flag_row_off, 0, rank, pix);

    // Stage 4: Copy intra-PIX peers' reduced slices into output.
    for (int32_t step = 1; step < pix; ++step) {
        const int32_t src_lane = my_lane ^ step;
        const HierSlice peer_sl = hier_slice_bounds(elems, slice_stride, src_lane);
        if (peer_sl.len > 0) {
            const float* src = local_staging + parity_base + s3_base_off + peer_sl.start;
            float* dst = output + peer_sl.start;
            if (is_aligned_16_dev(src) && is_aligned_16_dev(dst)) {
                const int64_t vn = peer_sl.len >> 2;
                const float4* sv = reinterpret_cast<const float4*>(src);
                float4* dv = reinterpret_cast<float4*>(dst);
                for (int64_t i = tid; i < vn; i += kArThreads) {
                    dv[i] = __ldcg(sv + i);
                }
                for (int64_t i = (vn << 2) + tid; i < peer_sl.len; i += kArThreads) {
                    dst[i] = __ldcg(src + i);
                }
            } else {
                for (int64_t i = tid; i < peer_sl.len; i += kArThreads) {
                    dst[i] = __ldcg(src + i);
                }
            }
        }
    }
}

// Multi-CTA 2-Level PIX+NODE FP32 Stage 1 Push.
__global__ __launch_bounds__(kArThreads)
void p2p_hier_s1_push_fp32_kernel(
    const float* __restrict__ local_input,
    const uint64_t* __restrict__ peer_buf_ptrs,
    const uint64_t* __restrict__ epoch_ptr,
    int64_t elems,
    int64_t slice_stride,
    int32_t world_size,
    int32_t rank,
    int32_t pix) {
    const int32_t step = static_cast<int32_t>(blockIdx.y) + 1;
    if (step >= pix) {
        return;
    }
    const int32_t rc_group = rank / pix;
    const int32_t my_lane = rank % pix;
    const int32_t dst_lane = my_lane ^ step;
    const int32_t dst_rank = rc_group * pix + dst_lane;
    const HierSlice sl = hier_slice_bounds(elems, slice_stride, dst_lane);
    if (sl.len <= 0) {
        return;
    }

    const uint32_t next_epoch = sm75_next_epoch_nonzero(static_cast<uint32_t>(epoch_ptr[0]));
    const int64_t parity = static_cast<int64_t>(next_epoch & 1u);
    const int64_t slot_stride = p2p_fp32_slot_stride(epoch_ptr, elems);
    const int64_t parity_base = parity * static_cast<int64_t>(world_size) * slot_stride;

    const float* src = local_input + sl.start;
    float* dst =
        reinterpret_cast<float*>(static_cast<uintptr_t>(peer_buf_ptrs[dst_rank])) +
        parity_base + static_cast<int64_t>(my_lane) * slice_stride;

    const int64_t tid = static_cast<int64_t>(blockIdx.x) * kArThreads + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * kArThreads;
    if (is_aligned_16_dev(src) && is_aligned_16_dev(dst)) {
        const int64_t vn = sl.len >> 2;
        const float4* sv = reinterpret_cast<const float4*>(src);
        float4* dv = reinterpret_cast<float4*>(dst);
        for (int64_t i = tid; i < vn; i += stride) {
            dv[i] = sv[i];
        }
        for (int64_t i = (vn << 2) + tid; i < sl.len; i += stride) {
            dst[i] = src[i];
        }
    } else {
        for (int64_t i = tid; i < sl.len; i += stride) {
            dst[i] = src[i];
        }
    }
}

// Multi-CTA 2-Level PIX+NODE FP32 Stage 2 Reduce + Cross-RC Push.
__global__ __launch_bounds__(kArThreads)
void p2p_hier_s2_reduce_push_fp32_kernel(
    const float* __restrict__ local_input,
    const uint64_t* __restrict__ peer_buf_ptrs,
    float* __restrict__ local_staging,
    const uint64_t* __restrict__ epoch_ptr,
    int64_t elems,
    int64_t slice_stride,
    int32_t world_size,
    int32_t rank,
    int32_t pix) {
    const int32_t rc_group = rank / pix;
    const int32_t my_lane = rank % pix;
    const int32_t num_rc = world_size / pix;
    const HierSlice sl = hier_slice_bounds(elems, slice_stride, my_lane);
    if (sl.len <= 0) {
        return;
    }

    const uint32_t next_epoch = sm75_next_epoch_nonzero(static_cast<uint32_t>(epoch_ptr[0]));
    const int64_t parity = static_cast<int64_t>(next_epoch & 1u);
    const int64_t slot_stride = p2p_fp32_slot_stride(epoch_ptr, elems);
    const int64_t parity_base = parity * static_cast<int64_t>(world_size) * slot_stride;
    const int64_t s2_off = static_cast<int64_t>(pix + rc_group) * slice_stride;

    const float* self_in = local_input + sl.start;
    const float* s1_base = local_staging + parity_base;
    float* local_s2 = local_staging + parity_base + s2_off;

    const int64_t tid = static_cast<int64_t>(blockIdx.x) * kArThreads + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * kArThreads;

    bool can_vec4 = is_aligned_16_dev(self_in) && is_aligned_16_dev(s1_base) && is_aligned_16_dev(local_s2);
    if (can_vec4) {
        for (int32_t g = 1; g < num_rc; ++g) {
            const int32_t dst_rank = (rc_group ^ g) * pix + my_lane;
            const float* dp =
                reinterpret_cast<const float*>(static_cast<uintptr_t>(peer_buf_ptrs[dst_rank])) +
                parity_base + s2_off;
            if (!is_aligned_16_dev(dp)) {
                can_vec4 = false;
            }
        }
    }

    if (can_vec4) {
        const int64_t vn = sl.len >> 2;
        const int64_t ss_v = slice_stride >> 2;
        const float4* self_v = reinterpret_cast<const float4*>(self_in);
        const float4* s1_v = reinterpret_cast<const float4*>(s1_base);
        float4* loc_v = reinterpret_cast<float4*>(local_s2);
        for (int64_t i = tid; i < vn; i += stride) {
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int32_t p = 0; p < pix; ++p) {
                const float4 v = (p == my_lane) ? self_v[i] : __ldcg(s1_v + static_cast<int64_t>(p) * ss_v + i);
                acc.x += v.x;
                acc.y += v.y;
                acc.z += v.z;
                acc.w += v.w;
            }
            for (int32_t g = 1; g < num_rc; ++g) {
                const int32_t dst_rank = (rc_group ^ g) * pix + my_lane;
                float4* dv = reinterpret_cast<float4*>(
                    reinterpret_cast<float*>(static_cast<uintptr_t>(peer_buf_ptrs[dst_rank])) +
                    parity_base + s2_off);
                dv[i] = acc;
            }
            loc_v[i] = acc;
        }
        for (int64_t i = (vn << 2) + tid; i < sl.len; i += stride) {
            float acc = 0.0f;
            for (int32_t p = 0; p < pix; ++p) {
                acc += (p == my_lane) ? self_in[i] : __ldcg(s1_base + static_cast<int64_t>(p) * slice_stride + i);
            }
            for (int32_t g = 1; g < num_rc; ++g) {
                const int32_t dst_rank = (rc_group ^ g) * pix + my_lane;
                float* d = reinterpret_cast<float*>(static_cast<uintptr_t>(peer_buf_ptrs[dst_rank])) +
                           parity_base + s2_off;
                d[i] = acc;
            }
            local_s2[i] = acc;
        }
    } else {
        for (int64_t i = tid; i < sl.len; i += stride) {
            float acc = 0.0f;
            for (int32_t p = 0; p < pix; ++p) {
                acc += (p == my_lane) ? self_in[i] : __ldcg(s1_base + static_cast<int64_t>(p) * slice_stride + i);
            }
            for (int32_t g = 1; g < num_rc; ++g) {
                const int32_t dst_rank = (rc_group ^ g) * pix + my_lane;
                float* d = reinterpret_cast<float*>(static_cast<uintptr_t>(peer_buf_ptrs[dst_rank])) +
                           parity_base + s2_off;
                d[i] = acc;
            }
            local_s2[i] = acc;
        }
    }
}

// Multi-CTA 2-Level PIX+NODE FP32 Stage 3 Reduce + Intra-PIX AllGather Push.
__global__ __launch_bounds__(kArThreads, 1)
void p2p_hier_s3_reduce_push_fp32_kernel(
    const uint64_t* __restrict__ peer_buf_ptrs,
    const float* __restrict__ local_staging,
    const uint64_t* __restrict__ epoch_ptr,
    float* __restrict__ output,
    int64_t elems,
    int64_t slice_stride,
    int32_t world_size,
    int32_t rank,
    int32_t pix) {
    // Caller precondition `is_valid_hier_topo`: pix in {2, 4} (shifts avoid int32 div -> 0 B STACK).
    const int32_t pix_shift = (pix == 4) ? 2 : 1;
    const int32_t rc_group = rank >> pix_shift;
    const int32_t my_lane = rank & (pix - 1);
    const int32_t num_rc = world_size >> pix_shift;
    const int32_t rc_base = rc_group << pix_shift;
    const HierSlice sl = hier_slice_bounds(elems, slice_stride, my_lane);
    if (sl.len <= 0) {
        return;
    }

    const uint32_t next_epoch = sm75_next_epoch_nonzero(static_cast<uint32_t>(epoch_ptr[0]));
    const int64_t parity = static_cast<int64_t>(next_epoch & 1u);
    const int64_t slot_stride = p2p_fp32_slot_stride(epoch_ptr, elems);
    const int64_t parity_base = parity * static_cast<int64_t>(world_size) * slot_stride;
    const int64_t s2_off = static_cast<int64_t>(pix) * slice_stride;
    const int64_t s3_off = parity_base + static_cast<int64_t>(pix + num_rc) * slice_stride + sl.start;

    const float* s2_base = local_staging + parity_base + s2_off;
    float* self_dst = output + sl.start;

    const int64_t tid = static_cast<int64_t>(blockIdx.x) * kArThreads + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * kArThreads;

    bool can_vec4 = is_aligned_16_dev(s2_base) && is_aligned_16_dev(self_dst);
    if (can_vec4) {
        for (int32_t step = 1; step < pix; ++step) {
            const float* dp =
                reinterpret_cast<const float*>(
                    static_cast<uintptr_t>(peer_buf_ptrs[rc_base + (my_lane ^ step)])) +
                s3_off;
            if (!is_aligned_16_dev(dp)) {
                can_vec4 = false;
            }
        }
    }

    const int64_t vn = can_vec4 ? (sl.len >> 2) : 0LL;
    if (vn > 0) {
        const int64_t ss_v = slice_stride >> 2;
        const float4* s2_v = reinterpret_cast<const float4*>(s2_base);
        float4* out_v = reinterpret_cast<float4*>(self_dst);
        for (int64_t i = tid; i < vn; i += stride) {
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int32_t g = 0; g < num_rc; ++g) {
                const float4 v = __ldcg(s2_v + static_cast<int64_t>(g) * ss_v + i);
                acc.x += v.x;
                acc.y += v.y;
                acc.z += v.z;
                acc.w += v.w;
            }
            out_v[i] = acc;
            for (int32_t step = 1; step < pix; ++step) {
                float4* dv = reinterpret_cast<float4*>(
                    reinterpret_cast<float*>(
                        static_cast<uintptr_t>(peer_buf_ptrs[rc_base + (my_lane ^ step)])) +
                    s3_off);
                dv[i] = acc;
            }
        }
    }

    for (int64_t i = (vn << 2) + tid; i < sl.len; i += stride) {
        float acc = 0.0f;
        for (int32_t g = 0; g < num_rc; ++g) {
            acc += __ldcg(s2_base + static_cast<int64_t>(g) * slice_stride + i);
        }
        self_dst[i] = acc;
        for (int32_t step = 1; step < pix; ++step) {
            float* d =
                reinterpret_cast<float*>(
                    static_cast<uintptr_t>(peer_buf_ptrs[rc_base + (my_lane ^ step)])) +
                s3_off;
            d[i] = acc;
        }
    }
}

// Multi-CTA 2-Level PIX+NODE FP32 Stage 3c: copy peer slices into output.
__global__ __launch_bounds__(kArThreads)
void p2p_hier_s3_copy_peers_fp32_kernel(
    const float* __restrict__ local_staging,
    const uint64_t* __restrict__ epoch_ptr,
    float* __restrict__ output,
    int64_t elems,
    int64_t slice_stride,
    int32_t world_size,
    int32_t rank,
    int32_t pix) {
    const int32_t step = static_cast<int32_t>(blockIdx.y) + 1;
    if (step >= pix) {
        return;
    }
    const int32_t my_lane = rank % pix;
    const int32_t src_lane = my_lane ^ step;
    const HierSlice sl = hier_slice_bounds(elems, slice_stride, src_lane);
    if (sl.len <= 0) {
        return;
    }

    const uint64_t cur_epoch = epoch_ptr[0];
    const int64_t parity = static_cast<int64_t>(cur_epoch & 1ULL);
    const int64_t slot_stride = p2p_fp32_slot_stride(epoch_ptr, elems);
    const int64_t parity_base = parity * static_cast<int64_t>(world_size) * slot_stride;
    const int32_t num_rc = world_size / pix;
    const int64_t s3_off = static_cast<int64_t>(pix + num_rc) * slice_stride + sl.start;

    const float* src = local_staging + parity_base + s3_off;
    float* dst = output + sl.start;

    const int64_t tid = static_cast<int64_t>(blockIdx.x) * kArThreads + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * kArThreads;
    if (is_aligned_16_dev(src) && is_aligned_16_dev(dst)) {
        const int64_t vn = sl.len >> 2;
        const float4* sv = reinterpret_cast<const float4*>(src);
        float4* dv = reinterpret_cast<float4*>(dst);
        for (int64_t i = tid; i < vn; i += stride) {
            dv[i] = __ldcg(sv + i);
        }
        for (int64_t i = (vn << 2) + tid; i < sl.len; i += stride) {
            dst[i] = __ldcg(src + i);
        }
    } else {
        for (int64_t i = tid; i < sl.len; i += stride) {
            dst[i] = __ldcg(src + i);
        }
    }
}

// 2-Level PIX+NODE Single-CTA FP16 AllGather (1 launch, cuts cross-RC traffic by pix x).
// Compile-time VEC8 specialization + power-of-two pix shifts + 32-bit unpack indices -> 0 B STACK.
template <bool VEC8>
__global__ __launch_bounds__(kArThreads, 1)
void p2p_hier_single_cta_allgather_fp16_kernel(
    const __half* __restrict__ local_input,
    __half* __restrict__ output,
    const uint64_t* __restrict__ peer_buf_ptrs,
    const uint64_t* __restrict__ peer_flag_ptrs,
    const __half* __restrict__ local_staging,
    uint32_t* __restrict__ local_flags,
    uint64_t* __restrict__ epoch_ptr,
    int64_t num_rows,
    int32_t local_row_elems,
    int32_t world_size,
    int32_t rank,
    int32_t pix) {
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t local_elems_i32 = static_cast<int32_t>(num_rows) * local_row_elems;
    const int32_t pix_shift = (pix == 4) ? 2 : 1;
    const int32_t rc_group = rank >> pix_shift;
    const int32_t my_lane = rank & (pix - 1);
    const int32_t num_rc = world_size >> pix_shift;
    const int32_t rc_base = rc_group << pix_shift;

    const uint32_t next_epoch = sm75_next_epoch_nonzero(static_cast<uint32_t>(epoch_ptr[0]));
    const int32_t parity_i32 = static_cast<int32_t>(next_epoch & 1u);
    const int64_t slot_stride = p2p_fp16_slot_stride(epoch_ptr, static_cast<int64_t>(local_elems_i32));
    const int64_t parity_base =
        static_cast<int64_t>(parity_i32) * static_cast<int64_t>(world_size) * slot_stride;
    const int64_t my_slot_off = parity_base + static_cast<int64_t>(rank) * slot_stride;
    const int32_t flag_row_off = parity_i32 * world_size;

    const int32_t copy_n = VEC8 ? (local_elems_i32 >> 3) : local_elems_i32;

    // Stage 1: Push local shard to cross-RC lane peers (1/pix of all-to-all RC traffic) + intra-PIX peers.
    for (int32_t g = 1; g < num_rc; ++g) {
        const int32_t dst_rank = ((rc_group ^ g) << pix_shift) + my_lane;
        __half* dst =
            reinterpret_cast<__half*>(static_cast<uintptr_t>(peer_buf_ptrs[dst_rank])) + my_slot_off;
        if constexpr (VEC8) {
            const uint4* sv = reinterpret_cast<const uint4*>(local_input);
            uint4* dv = reinterpret_cast<uint4*>(dst);
            for (int32_t i = tid; i < copy_n; i += kArThreads) {
                dv[i] = sv[i];
            }
        } else {
            for (int32_t i = tid; i < copy_n; i += kArThreads) {
                dst[i] = local_input[i];
            }
        }
    }
    for (int32_t step = 1; step < pix; ++step) {
        const int32_t dst_rank = rc_base + (my_lane ^ step);
        __half* dst =
            reinterpret_cast<__half*>(static_cast<uintptr_t>(peer_buf_ptrs[dst_rank])) + my_slot_off;
        if constexpr (VEC8) {
            const uint4* sv = reinterpret_cast<const uint4*>(local_input);
            uint4* dv = reinterpret_cast<uint4*>(dst);
            for (int32_t i = tid; i < copy_n; i += kArThreads) {
                dv[i] = sv[i];
            }
        } else {
            for (int32_t i = tid; i < copy_n; i += kArThreads) {
                dst[i] = local_input[i];
            }
        }
    }

    cta_hier_ag_s1_barrier(
        peer_flag_ptrs, local_flags, next_epoch, flag_row_off, world_size, rank, pix);

    // Stage 2: Forward received cross-RC shards purely intra-PIX (ZERO additional RC traffic!).
    for (int32_t g = 1; g < num_rc; ++g) {
        const int32_t src_rc = ((rc_group ^ g) << pix_shift) + my_lane;
        const int64_t rc_slot_off = parity_base + static_cast<int64_t>(src_rc) * slot_stride;
        const __half* src = local_staging + rc_slot_off;
        for (int32_t step = 1; step < pix; ++step) {
            const int32_t dst_rank = rc_base + (my_lane ^ step);
            __half* dst =
                reinterpret_cast<__half*>(static_cast<uintptr_t>(peer_buf_ptrs[dst_rank])) +
                rc_slot_off;
            if constexpr (VEC8) {
                const uint4* sv = reinterpret_cast<const uint4*>(src);
                uint4* dv = reinterpret_cast<uint4*>(dst);
                for (int32_t i = tid; i < copy_n; i += kArThreads) {
                    dv[i] = __ldcg(sv + i);
                }
            } else {
                for (int32_t i = tid; i < copy_n; i += kArThreads) {
                    dst[i] = ldcg_half(src + i);
                }
            }
        }
    }

    cta_hier_s3_barrier_advance(
        peer_flag_ptrs, local_flags, epoch_ptr, next_epoch, flag_row_off, 0, rank, pix);

    // Stage 3: Unpack all world_size shards into contiguous [num_rows, world_size, local_row_elems].
    const uint32_t row_len_u =
        static_cast<uint32_t>(VEC8 ? (local_row_elems >> 3) : local_row_elems);
    const uint32_t out_row_u = static_cast<uint32_t>(world_size) * row_len_u;
    if constexpr (VEC8) {
        const int64_t slot_v = slot_stride >> 3;
        const uint4* in_v = reinterpret_cast<const uint4*>(local_input);
        const uint4* stg_v = reinterpret_cast<const uint4*>(local_staging + parity_base);
        uint4* out_v = reinterpret_cast<uint4*>(output);
        for (int32_t i = tid; i < copy_n; i += kArThreads) {
            const uint32_t ui = static_cast<uint32_t>(i);
            const uint32_t row = ui / row_len_u;
            const uint32_t col = ui - row * row_len_u;
            const uint32_t rbase = row * out_row_u;
            for (int32_t p = 0; p < world_size; ++p) {
                const uint4 val =
                    (p == rank) ? in_v[i] : __ldcg(stg_v + static_cast<int64_t>(p) * slot_v + i);
                out_v[rbase + static_cast<uint32_t>(p) * row_len_u + col] = val;
            }
        }
    } else {
        const __half* stg_base = local_staging + parity_base;
        for (int32_t i = tid; i < copy_n; i += kArThreads) {
            const uint32_t ui = static_cast<uint32_t>(i);
            const uint32_t row = ui / row_len_u;
            const uint32_t col = ui - row * row_len_u;
            const uint32_t rbase = row * out_row_u;
            for (int32_t p = 0; p < world_size; ++p) {
                const __half val =
                    (p == rank) ? local_input[i]
                                : ldcg_half(stg_base + static_cast<int64_t>(p) * slot_stride + i);
                output[rbase + static_cast<uint32_t>(p) * row_len_u + col] = val;
            }
        }
    }
}

// Multi-CTA 2-Level PIX+NODE FP16 AllGather Stage 1 Push (self + cross-RC + intra-PIX).
__global__ __launch_bounds__(kArThreads)
void p2p_hier_ag_s1_push_fp16_kernel(
    const __half* __restrict__ local_input,
    const uint64_t* __restrict__ peer_buf_ptrs,
    __half* __restrict__ local_staging,
    const uint64_t* __restrict__ epoch_ptr,
    int64_t local_elems,
    int32_t world_size,
    int32_t rank,
    int32_t pix) {
    const int32_t rc_group = rank / pix;
    const int32_t my_lane = rank % pix;
    const int32_t num_rc = world_size / pix;
    const int32_t target_idx = static_cast<int32_t>(blockIdx.y);
    const int32_t total_targets = 1 + (num_rc - 1) + (pix - 1);
    if (target_idx >= total_targets) {
        return;
    }

    int32_t dst_rank = rank;
    if (target_idx >= 1 && target_idx < num_rc) {
        dst_rank = (rc_group ^ target_idx) * pix + my_lane;
    } else if (target_idx >= num_rc) {
        const int32_t step = target_idx - num_rc + 1;
        dst_rank = rc_group * pix + (my_lane ^ step);
    }

    const uint32_t next_epoch = sm75_next_epoch_nonzero(static_cast<uint32_t>(epoch_ptr[0]));
    const int64_t parity = static_cast<int64_t>(next_epoch & 1u);
    const int64_t slot_stride = p2p_fp16_slot_stride(epoch_ptr, local_elems);
    const int64_t slot_off = (parity * static_cast<int64_t>(world_size) + rank) * slot_stride;

    __half* dst = (dst_rank == rank)
                      ? (local_staging + slot_off)
                      : (reinterpret_cast<__half*>(static_cast<uintptr_t>(peer_buf_ptrs[dst_rank])) +
                         slot_off);

    const int64_t tid = static_cast<int64_t>(blockIdx.x) * kArThreads + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * kArThreads;
    if (((local_elems & 7LL) == 0LL) && is_aligned_16_dev(local_input) && is_aligned_16_dev(dst)) {
        const int64_t vn = local_elems >> 3;
        const uint4* sv = reinterpret_cast<const uint4*>(local_input);
        uint4* dv = reinterpret_cast<uint4*>(dst);
        for (int64_t i = tid; i < vn; i += stride) {
            dv[i] = sv[i];
        }
    } else {
        for (int64_t i = tid; i < local_elems; i += stride) {
            dst[i] = local_input[i];
        }
    }
}

// Multi-CTA 2-Level PIX+NODE FP16 AllGather Stage 1 Barrier (1 warp).
__global__ __launch_bounds__(32)
void p2p_hier_ag_s1_barrier_kernel(
    const uint64_t* __restrict__ peer_flag_ptrs,
    uint32_t* __restrict__ local_flags,
    const uint64_t* __restrict__ epoch_ptr,
    int32_t world_size,
    int32_t rank,
    int32_t pix) {
    const int32_t lane = static_cast<int32_t>(threadIdx.x);
    const uint32_t next_epoch = sm75_next_epoch_nonzero(static_cast<uint32_t>(epoch_ptr[0]));
    const int32_t parity = static_cast<int32_t>(next_epoch & 1u);
    const int32_t rc_group = rank / pix;
    const int32_t my_lane = rank % pix;
    const int32_t num_rc = world_size / pix;

    __threadfence_system();

    int32_t peer = -1;
    if (lane >= 1 && lane < num_rc) {
        peer = (rc_group ^ lane) * pix + my_lane;
    } else if (lane >= num_rc && lane < (num_rc + pix - 1)) {
        const int32_t step = lane - num_rc + 1;
        peer = rc_group * pix + (my_lane ^ step);
    }

    if (peer >= 0) {
        uint32_t* dst_flags =
            reinterpret_cast<uint32_t*>(static_cast<uintptr_t>(peer_flag_ptrs[peer]));
        store_release_system(dst_flags + parity * world_size + rank, next_epoch);
    }
    __syncwarp();
    if (peer >= 0) {
        if (!wait_for_epoch(local_flags + parity * world_size + peer, next_epoch)) {
            asm volatile("trap;");
        }
    }
    __syncwarp();
}

// Multi-CTA 2-Level PIX+NODE FP16 AllGather Stage 2 Intra-PIX Forward.
__global__ __launch_bounds__(kArThreads)
void p2p_hier_ag_s2_fwd_fp16_kernel(
    const uint64_t* __restrict__ peer_buf_ptrs,
    const __half* __restrict__ local_staging,
    const uint64_t* __restrict__ epoch_ptr,
    int64_t local_elems,
    int32_t world_size,
    int32_t rank,
    int32_t pix) {
    const int32_t rc_group = rank / pix;
    const int32_t my_lane = rank % pix;
    const int32_t num_rc = world_size / pix;
    const int32_t pair_idx = static_cast<int32_t>(blockIdx.y);
    const int32_t g_idx = pair_idx / (pix - 1);
    const int32_t step = (pair_idx % (pix - 1)) + 1;
    if (g_idx >= (num_rc - 1)) {
        return;
    }

    const int32_t src_rc = (rc_group ^ (g_idx + 1)) * pix + my_lane;
    const int32_t dst_rank = rc_group * pix + (my_lane ^ step);

    const uint32_t next_epoch = sm75_next_epoch_nonzero(static_cast<uint32_t>(epoch_ptr[0]));
    const int64_t parity = static_cast<int64_t>(next_epoch & 1u);
    const int64_t slot_stride = p2p_fp16_slot_stride(epoch_ptr, local_elems);
    const int64_t slot_off = (parity * static_cast<int64_t>(world_size) + src_rc) * slot_stride;

    const __half* src = local_staging + slot_off;
    __half* dst =
        reinterpret_cast<__half*>(static_cast<uintptr_t>(peer_buf_ptrs[dst_rank])) + slot_off;

    const int64_t tid = static_cast<int64_t>(blockIdx.x) * kArThreads + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * kArThreads;
    if (((local_elems & 7LL) == 0LL) && is_aligned_16_dev(src) && is_aligned_16_dev(dst)) {
        const int64_t vn = local_elems >> 3;
        const uint4* sv = reinterpret_cast<const uint4*>(src);
        uint4* dv = reinterpret_cast<uint4*>(dst);
        for (int64_t i = tid; i < vn; i += stride) {
            dv[i] = __ldcg(sv + i);
        }
    } else {
        for (int64_t i = tid; i < local_elems; i += stride) {
            dst[i] = ldcg_half(src + i);
        }
    }
}

// 1-Block SM UVA Canary kernel: proves real SM-initiated UVA P2P stores traverse PCIe/Switchtec
// (distinct from Copy-Engine DMA `cudaMemcpyPeer`). 0 B SMEM, 0 B LMEM, 0 B STACK.
__global__ __launch_bounds__(32)
void p2p_sm_uva_canary_kernel(uint64_t* remote_dst, uint64_t pattern) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        asm volatile("st.global.wt.u64 [%0], %1;" :: "l"(remote_dst), "l"(pattern) : "memory");
        __threadfence_system();
    }
}

}  // namespace

extern "C" Sm75Status sm75_p2p_allreduce_fp16_residual_rmsnorm(
    const Sm75P2pAllReduceArgs* args, Sm75Stream stream) {
    if (!args || !args->local_input || !args->output) {
        return SM75_ERR_INVALID_ARG;
    }
    if (args->num_tokens < 0 || args->hidden_size <= 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (args->world_size != 1 && args->world_size != 2 &&
        args->world_size != 4 && args->world_size != 8) {
        return SM75_ERR_INVALID_ARG;
    }
    if (args->rank < 0 || args->rank >= args->world_size) {
        return SM75_ERR_INVALID_ARG;
    }
    if (args->num_tokens == 0) {
        return SM75_OK;
    }

    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    const int64_t elems = args->num_tokens * static_cast<int64_t>(args->hidden_size);

    if (args->world_size == 1) {
        if (args->rmsnorm_weight != nullptr) {
            p2p_single_rank_residual_rmsnorm_kernel<<<
                static_cast<unsigned int>(args->num_tokens), kArThreads, 0, cu_stream>>>(
                static_cast<const __half*>(args->local_input),
                static_cast<__half*>(args->local_residual),
                static_cast<const __half*>(args->rmsnorm_weight),
                static_cast<__half*>(args->output),
                args->num_tokens,
                args->hidden_size,
                args->eps);
        } else if (args->local_input != args->output) {
            const int64_t blocks = (elems + kArThreads - 1) / kArThreads;
            const unsigned int grid_x = static_cast<unsigned int>(blocks < 65535 ? blocks : 65535);
            p2p_single_rank_copy_kernel<<<grid_x, kArThreads, 0, cu_stream>>>(
                static_cast<const __half*>(args->local_input),
                static_cast<__half*>(args->output),
                elems);
        }
        return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
    }

    if (!args->peer_buf_ptrs || !args->peer_flag_ptrs ||
        !args->local_staging || !args->local_flags || !args->epoch) {
        return SM75_ERR_INVALID_ARG;
    }

    const bool hier_8gpu = is_hier_8gpu_topo(args->world_size, args->pix_group_size);

    // Fast path 0 (8-GPU 2-level PIX+NODE): Per-token independent multi-CTA decode AllReduce
    // (+ optional fused Residual + RMSNorm) in ONE kernel launch, cutting cross-RC traffic by 75%+.
    if (hier_8gpu &&
        args->num_tokens >= 1 && args->num_tokens <= kPerTokMaxTokens &&
        args->hidden_size == kPerTokHiddenSize &&
        is_aligned_16(args->local_input) && is_aligned_16(args->local_staging) &&
        is_aligned_16(args->output)) {
        if (args->rmsnorm_weight == nullptr) {
            p2p_hier_per_tok_cta_pure_ar_fp16_vec8_kernel<<<
                static_cast<unsigned int>(args->num_tokens), kArThreads, 0, cu_stream>>>(
                static_cast<const uint4*>(args->local_input),
                args->peer_buf_ptrs,
                args->peer_flag_ptrs,
                static_cast<uint4*>(args->local_staging),
                args->local_flags,
                args->epoch,
                static_cast<uint4*>(args->output),
                args->num_tokens,
                args->world_size,
                args->rank,
                args->pix_group_size);
            return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
        }
        if (is_aligned_16(args->rmsnorm_weight) &&
            (args->local_residual == nullptr || is_aligned_16(args->local_residual))) {
            p2p_hier_per_tok_cta_residual_rmsnorm_fp16_vec8_kernel<<<
                static_cast<unsigned int>(args->num_tokens), kArThreads, 0, cu_stream>>>(
                static_cast<const uint4*>(args->local_input),
                args->peer_buf_ptrs,
                args->peer_flag_ptrs,
                static_cast<uint4*>(args->local_staging),
                args->local_flags,
                args->epoch,
                static_cast<uint4*>(args->local_residual),
                static_cast<const uint4*>(args->rmsnorm_weight),
                static_cast<uint4*>(args->output),
                args->num_tokens,
                args->world_size,
                args->rank,
                args->pix_group_size,
                args->eps);
            return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
        }
    }

    // Fast path 1 (8-GPU 2-level PIX+NODE): Single-CTA decode AllReduce (+ optional fused
    // Residual + RMSNorm for arbitrary H % 8 == 0, including Qwen3.8 H=5120).
    if (hier_8gpu && elems <= kSingleCtaMaxFp16Elems && ((elems & 7LL) == 0LL) &&
        is_aligned_16(args->local_input) && is_aligned_16(args->local_staging) &&
        is_aligned_16(args->output)) {
        if (args->rmsnorm_weight == nullptr) {
            p2p_hier_single_cta_pure_ar_fp16_vec8_kernel<<<1, kArThreads, 0, cu_stream>>>(
                static_cast<const uint4*>(args->local_input),
                args->peer_buf_ptrs,
                args->peer_flag_ptrs,
                static_cast<uint4*>(args->local_staging),
                args->local_flags,
                args->epoch,
                static_cast<uint4*>(args->output),
                elems >> 3,
                args->world_size,
                args->rank,
                args->pix_group_size);
            return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
        }
        if (((args->hidden_size & 7) == 0) && is_aligned_16(args->rmsnorm_weight) &&
            (args->local_residual == nullptr || is_aligned_16(args->local_residual))) {
            p2p_hier_single_cta_residual_rmsnorm_fp16_vec8_kernel<<<1, kArThreads, 0, cu_stream>>>(
                static_cast<const uint4*>(args->local_input),
                args->peer_buf_ptrs,
                args->peer_flag_ptrs,
                static_cast<uint4*>(args->local_staging),
                args->local_flags,
                args->epoch,
                static_cast<uint4*>(args->local_residual),
                static_cast<const uint4*>(args->rmsnorm_weight),
                static_cast<uint4*>(args->output),
                args->num_tokens,
                args->hidden_size,
                args->world_size,
                args->rank,
                args->pix_group_size,
                args->eps);
            return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
        }
    }

    // Fast path 0 (4-GPU / 2-GPU / flat): R1A-6A per-token independent multi-CTA pure FP16 decode
    // AllReduce (`1 <= num_tokens <= 16`, `H == 2048`, 16B aligned -> `<<<num_tokens, 256>>>`).
    if (!hier_8gpu && args->rmsnorm_weight == nullptr &&
        args->num_tokens >= 1 && args->num_tokens <= kPerTokMaxTokens &&
        args->hidden_size == kPerTokHiddenSize &&
        is_aligned_16(args->local_input) && is_aligned_16(args->local_staging) &&
        is_aligned_16(args->output)) {
        p2p_per_tok_cta_pure_ar_fp16_vec8_kernel<<<
            static_cast<unsigned int>(args->num_tokens), kArThreads, 0, cu_stream>>>(
            static_cast<const uint4*>(args->local_input),
            args->peer_buf_ptrs,
            args->peer_flag_ptrs,
            static_cast<const uint4*>(args->local_staging),
            args->local_flags,
            args->epoch,
            static_cast<uint4*>(args->output),
            args->num_tokens,
            args->world_size,
            args->rank);
        return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
    }

    // Fast path 1 (4-GPU / 2-GPU / flat): Ultra-low-latency single-CTA pure FP16 decode AllReduce.
    if (!hier_8gpu && args->rmsnorm_weight == nullptr && elems <= kSingleCtaMaxFp16Elems &&
        ((elems & 7LL) == 0LL) &&
        is_aligned_16(args->local_input) && is_aligned_16(args->local_staging) &&
        is_aligned_16(args->output)) {
        p2p_single_cta_pure_ar_fp16_vec8_kernel<<<1, kArThreads, 0, cu_stream>>>(
            static_cast<const uint4*>(args->local_input),
            args->peer_buf_ptrs,
            args->peer_flag_ptrs,
            static_cast<const uint4*>(args->local_staging),
            args->local_flags,
            args->epoch,
            static_cast<uint4*>(args->output),
            elems >> 3,
            args->world_size,
            args->rank);
        return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
    }

    // Fast path 2: 2-Stage Hierarchical PIX+NODE (Intra-PIX RS -> Cross-RC Exchange -> Intra-PIX AG).
    if (can_use_hier_pix_node(elems, args->world_size, args->pix_group_size)) {
        const int32_t pix = args->pix_group_size;
        const int64_t slice_stride = hier_slice_stride(elems, pix);
        __half* output_self =
            (args->rmsnorm_weight == nullptr) ? static_cast<__half*>(args->output) : nullptr;
        const Sm75Status st = launch_hier_pix_node_stages123(
            args, output_self, elems, slice_stride, cu_stream);
        if (st != SM75_OK) {
            return st;
        }

        if (args->rmsnorm_weight != nullptr) {
            const bool can_vec8_aligned =
                ((args->hidden_size % 8) == 0) &&
                is_aligned_16(args->local_staging) &&
                is_aligned_16(args->rmsnorm_weight) &&
                is_aligned_16(args->output) &&
                (args->local_residual == nullptr || is_aligned_16(args->local_residual));
            if (can_vec8_aligned && args->hidden_size <= kArThreads * 8) {
                p2p_hier_s3_residual_rmsnorm_vec8_kernel<<<
                    static_cast<unsigned int>(args->num_tokens), kArThreads, 0, cu_stream>>>(
                    static_cast<const uint4*>(args->local_staging),
                    args->epoch,
                    static_cast<uint4*>(args->local_residual),
                    static_cast<const uint4*>(args->rmsnorm_weight),
                    static_cast<uint4*>(args->output),
                    args->num_tokens,
                    args->hidden_size,
                    slice_stride,
                    args->world_size,
                    pix,
                    args->eps);
            } else if (can_vec8_aligned) {
                p2p_hier_s3_residual_rmsnorm_vec8_twopass_kernel<<<
                    static_cast<unsigned int>(args->num_tokens), kArThreads, 0, cu_stream>>>(
                    static_cast<const uint4*>(args->local_staging),
                    args->epoch,
                    static_cast<uint4*>(args->local_residual),
                    static_cast<const uint4*>(args->rmsnorm_weight),
                    static_cast<uint4*>(args->output),
                    args->num_tokens,
                    args->hidden_size,
                    slice_stride,
                    args->world_size,
                    pix,
                    args->eps);
            } else {
                p2p_hier_s3_residual_rmsnorm_scalar_kernel<<<
                    static_cast<unsigned int>(args->num_tokens), kArThreads, 0, cu_stream>>>(
                    static_cast<const __half*>(args->local_staging),
                    args->epoch,
                    static_cast<__half*>(args->local_residual),
                    static_cast<const __half*>(args->rmsnorm_weight),
                    static_cast<__half*>(args->output),
                    args->num_tokens,
                    args->hidden_size,
                    slice_stride,
                    args->world_size,
                    pix,
                    args->eps);
            }
        } else {
            const bool likely_vec8 = is_aligned_16(args->local_staging) && is_aligned_16(args->output);
            const unsigned int blocks_x =
                hier_grid_blocks_x(likely_vec8 ? (slice_stride >> 3) : slice_stride);
            const dim3 copy_grid(blocks_x, static_cast<unsigned int>(pix - 1));
            p2p_hier_s3_copy_peers_fp16_kernel<<<copy_grid, kArThreads, 0, cu_stream>>>(
                static_cast<const __half*>(args->local_staging),
                args->epoch,
                static_cast<__half*>(args->output),
                elems,
                slice_stride,
                args->world_size,
                args->rank,
                pix);
        }
        return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
    }

    // Fallback path: Flat multi-CTA Direct UVA P2P Push (world_size=2, flat PIX, or small unaligned)
    const bool push_vec8 = ((elems & 7LL) == 0LL) &&
                           is_aligned_16(args->local_input) &&
                           is_aligned_16(args->local_staging);
    const int64_t push_work = push_vec8 ? (elems >> 3) : elems;
    int64_t push_blocks_x = (push_work + kArThreads - 1) / kArThreads;
    if (push_blocks_x < 1) {
        push_blocks_x = 1;
    } else if (push_blocks_x > 256) {
        push_blocks_x = 256;
    }
    const dim3 push_grid(static_cast<unsigned int>(push_blocks_x),
                         static_cast<unsigned int>(args->world_size));
    p2p_push_fp16_kernel<<<push_grid, kArThreads, 0, cu_stream>>>(
        static_cast<const __half*>(args->local_input),
        args->peer_buf_ptrs,
        static_cast<__half*>(args->local_staging),
        args->epoch,
        elems,
        args->world_size,
        args->rank);
    if (cudaGetLastError() != cudaSuccess) {
        return SM75_ERR_CUDA;
    }

    // Stage 2: Lock-free system-scope signal + barrier + device epoch advance
    p2p_barrier_advance_kernel<<<1, 32, 0, cu_stream>>>(
        args->peer_flag_ptrs,
        args->local_flags,
        args->epoch,
        args->world_size,
        args->rank);
    if (cudaGetLastError() != cudaSuccess) {
        return SM75_ERR_CUDA;
    }

    // Stage 3: Local FP32 reduction (+ optional fused Residual + RMSNorm)
    if (args->rmsnorm_weight != nullptr) {
        const bool can_vec8_aligned =
            ((args->hidden_size % 8) == 0) &&
            is_aligned_16(args->local_staging) &&
            is_aligned_16(args->rmsnorm_weight) &&
            is_aligned_16(args->output) &&
            (args->local_residual == nullptr || is_aligned_16(args->local_residual));
        if (can_vec8_aligned && args->hidden_size <= kArThreads * 8) {
            p2p_reduce_residual_rmsnorm_vec8_singlepass_kernel<<<
                static_cast<unsigned int>(args->num_tokens), kArThreads, 0, cu_stream>>>(
                static_cast<const uint4*>(args->local_staging),
                args->epoch,
                static_cast<uint4*>(args->local_residual),
                static_cast<const uint4*>(args->rmsnorm_weight),
                static_cast<uint4*>(args->output),
                args->num_tokens,
                args->hidden_size,
                args->world_size,
                args->eps);
        } else if (can_vec8_aligned) {
            p2p_reduce_residual_rmsnorm_vec8_twopass_kernel<<<
                static_cast<unsigned int>(args->num_tokens), kArThreads, 0, cu_stream>>>(
                static_cast<const uint4*>(args->local_staging),
                args->epoch,
                static_cast<uint4*>(args->local_residual),
                static_cast<const uint4*>(args->rmsnorm_weight),
                static_cast<uint4*>(args->output),
                args->num_tokens,
                args->hidden_size,
                args->world_size,
                args->eps);
        } else {
            p2p_reduce_residual_rmsnorm_kernel<<<
                static_cast<unsigned int>(args->num_tokens), kArThreads, 0, cu_stream>>>(
                static_cast<const __half*>(args->local_staging),
                args->epoch,
                static_cast<__half*>(args->local_residual),
                static_cast<const __half*>(args->rmsnorm_weight),
                static_cast<__half*>(args->output),
                args->num_tokens,
                args->hidden_size,
                args->world_size,
                args->eps);
        }
    } else if (((elems & 7LL) == 0LL) &&
               is_aligned_16(args->local_staging) &&
               is_aligned_16(args->output)) {
        const int64_t vec_n = elems >> 3;
        int64_t red_blocks = (vec_n + kArThreads - 1) / kArThreads;
        if (red_blocks < 1) {
            red_blocks = 1;
        } else if (red_blocks > 65535) {
            red_blocks = 65535;
        }
        p2p_reduce_pure_vec8_kernel<<<static_cast<unsigned int>(red_blocks), kArThreads, 0, cu_stream>>>(
            static_cast<const __half*>(args->local_staging),
            args->epoch,
            static_cast<__half*>(args->output),
            elems,
            args->world_size);
    } else {
        int64_t red_blocks = (elems + kArThreads - 1) / kArThreads;
        if (red_blocks < 1) {
            red_blocks = 1;
        } else if (red_blocks > 65535) {
            red_blocks = 65535;
        }
        p2p_reduce_pure_scalar_kernel<<<static_cast<unsigned int>(red_blocks), kArThreads, 0, cu_stream>>>(
            static_cast<const __half*>(args->local_staging),
            args->epoch,
            static_cast<__half*>(args->output),
            elems,
            args->world_size);
    }

    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_p2p_allreduce_hc_combine_norm_fp16(
    const Sm75P2pAllReduceArgs* p2p_args,
    const void* residual,
    const void* inj_logits,
    const void* norm_w,
    void* out_res,
    void* out_xn,
    int32_t hc_count,
    Sm75Stream stream) {
    if (!p2p_args || !p2p_args->local_input) {
        return SM75_ERR_INVALID_ARG;
    }
    if (p2p_args->num_tokens < 0 || p2p_args->hidden_size <= 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (p2p_args->world_size != 1 && p2p_args->world_size != 2 &&
        p2p_args->world_size != 4 && p2p_args->world_size != 8) {
        return SM75_ERR_INVALID_ARG;
    }
    if (p2p_args->rank < 0 || p2p_args->rank >= p2p_args->world_size) {
        return SM75_ERR_INVALID_ARG;
    }
    if (residual != nullptr) {
        if (hc_count <= 0) {
            return SM75_ERR_INVALID_ARG;
        }
        if (out_xn != nullptr && norm_w == nullptr) {
            return SM75_ERR_INVALID_ARG;
        }
    } else if (p2p_args->output == nullptr) {
        return SM75_ERR_INVALID_ARG;
    }
    if (p2p_args->num_tokens == 0) {
        return SM75_OK;
    }

    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    const int64_t elems = p2p_args->num_tokens * static_cast<int64_t>(p2p_args->hidden_size);

    if (p2p_args->world_size == 1) {
        if (residual != nullptr) {
            const dim3 grid(static_cast<unsigned int>(p2p_args->num_tokens),
                            static_cast<unsigned int>(hc_count));
            p2p_single_rank_hc_combine_norm_kernel<<<grid, kArThreads, 0, cu_stream>>>(
                static_cast<const __half*>(p2p_args->local_input),
                static_cast<__half*>(p2p_args->output),
                static_cast<const __half*>(residual),
                static_cast<const __half*>(inj_logits),
                static_cast<const __half*>(norm_w),
                static_cast<__half*>(out_res),
                static_cast<__half*>(out_xn),
                p2p_args->num_tokens,
                p2p_args->hidden_size,
                hc_count,
                p2p_args->eps);
        } else if (p2p_args->local_input != p2p_args->output) {
            const int64_t blocks = (elems + kArThreads - 1) / kArThreads;
            const unsigned int grid_x = static_cast<unsigned int>(blocks < 65535 ? blocks : 65535);
            p2p_single_rank_copy_kernel<<<grid_x, kArThreads, 0, cu_stream>>>(
                static_cast<const __half*>(p2p_args->local_input),
                static_cast<__half*>(p2p_args->output),
                elems);
        }
        return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
    }

    if (!p2p_args->peer_buf_ptrs || !p2p_args->peer_flag_ptrs ||
        !p2p_args->local_staging || !p2p_args->local_flags || !p2p_args->epoch) {
        return SM75_ERR_INVALID_ARG;
    }

    const bool hier_8gpu = is_hier_8gpu_topo(p2p_args->world_size, p2p_args->pix_group_size);

    // Fast path 0a (8-GPU 2-level PIX+NODE): Per-token independent multi-CTA fused P2P AllReduce
    // + HC Combine Norm (`1 <= num_tokens <= 16`, `H == 2048`, 16B aligned -> `<<<num_tokens, 256>>>`).
    if (hier_8gpu && residual != nullptr &&
        p2p_args->num_tokens >= 1 && p2p_args->num_tokens <= kPerTokMaxTokens &&
        p2p_args->hidden_size == kPerTokHiddenSize &&
        is_aligned_16(p2p_args->local_input) && is_aligned_16(p2p_args->local_staging) &&
        is_aligned_16(residual) &&
        (p2p_args->output == nullptr || is_aligned_16(p2p_args->output)) &&
        (norm_w == nullptr || is_aligned_16(norm_w)) &&
        (out_res == nullptr || is_aligned_16(out_res)) &&
        (out_xn == nullptr || is_aligned_16(out_xn))) {
        p2p_hier_per_tok_cta_hc_combine_norm_fp16_vec8_kernel<<<
            static_cast<unsigned int>(p2p_args->num_tokens), kArThreads, 0, cu_stream>>>(
            static_cast<const uint4*>(p2p_args->local_input),
            static_cast<uint4*>(p2p_args->output),
            p2p_args->peer_buf_ptrs,
            p2p_args->peer_flag_ptrs,
            static_cast<uint4*>(p2p_args->local_staging),
            p2p_args->local_flags,
            p2p_args->epoch,
            static_cast<const uint4*>(residual),
            static_cast<const __half*>(inj_logits),
            static_cast<const uint4*>(norm_w),
            static_cast<uint4*>(out_res),
            static_cast<uint4*>(out_xn),
            p2p_args->num_tokens,
            hc_count,
            p2p_args->world_size,
            p2p_args->rank,
            p2p_args->pix_group_size,
            p2p_args->eps);
        return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
    }

    // Fast path 0b (8-GPU 2-level PIX+NODE): Per-token independent multi-CTA pure FP16 AllReduce.
    if (hier_8gpu && residual == nullptr &&
        p2p_args->num_tokens >= 1 && p2p_args->num_tokens <= kPerTokMaxTokens &&
        p2p_args->hidden_size == kPerTokHiddenSize &&
        is_aligned_16(p2p_args->local_input) && is_aligned_16(p2p_args->local_staging) &&
        is_aligned_16(p2p_args->output)) {
        p2p_hier_per_tok_cta_pure_ar_fp16_vec8_kernel<<<
            static_cast<unsigned int>(p2p_args->num_tokens), kArThreads, 0, cu_stream>>>(
            static_cast<const uint4*>(p2p_args->local_input),
            p2p_args->peer_buf_ptrs,
            p2p_args->peer_flag_ptrs,
            static_cast<uint4*>(p2p_args->local_staging),
            p2p_args->local_flags,
            p2p_args->epoch,
            static_cast<uint4*>(p2p_args->output),
            p2p_args->num_tokens,
            p2p_args->world_size,
            p2p_args->rank,
            p2p_args->pix_group_size);
        return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
    }

    // Fast path 1a (8-GPU 2-level PIX+NODE): Single-CTA fused P2P AllReduce + HC Combine Norm.
    if (hier_8gpu && residual != nullptr && elems <= kSingleCtaMaxFp16Elems &&
        ((p2p_args->hidden_size & 7) == 0) &&
        is_aligned_16(p2p_args->local_input) && is_aligned_16(p2p_args->local_staging) &&
        is_aligned_16(residual) &&
        (p2p_args->output == nullptr || is_aligned_16(p2p_args->output)) &&
        (norm_w == nullptr || is_aligned_16(norm_w)) &&
        (out_res == nullptr || is_aligned_16(out_res)) &&
        (out_xn == nullptr || is_aligned_16(out_xn))) {
        p2p_hier_single_cta_hc_combine_norm_fp16_vec8_kernel<<<1, kArThreads, 0, cu_stream>>>(
            static_cast<const uint4*>(p2p_args->local_input),
            static_cast<uint4*>(p2p_args->output),
            p2p_args->peer_buf_ptrs,
            p2p_args->peer_flag_ptrs,
            static_cast<uint4*>(p2p_args->local_staging),
            p2p_args->local_flags,
            p2p_args->epoch,
            static_cast<const uint4*>(residual),
            static_cast<const __half*>(inj_logits),
            static_cast<const uint4*>(norm_w),
            static_cast<uint4*>(out_res),
            static_cast<uint4*>(out_xn),
            p2p_args->num_tokens,
            p2p_args->hidden_size,
            hc_count,
            p2p_args->world_size,
            p2p_args->rank,
            p2p_args->pix_group_size,
            p2p_args->eps);
        return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
    }

    // Fast path 2a (8-GPU 2-level PIX+NODE): Single-CTA pure FP16 AllReduce.
    if (hier_8gpu && residual == nullptr && elems <= kSingleCtaMaxFp16Elems &&
        ((elems & 7LL) == 0LL) &&
        is_aligned_16(p2p_args->local_input) && is_aligned_16(p2p_args->local_staging) &&
        is_aligned_16(p2p_args->output)) {
        p2p_hier_single_cta_pure_ar_fp16_vec8_kernel<<<1, kArThreads, 0, cu_stream>>>(
            static_cast<const uint4*>(p2p_args->local_input),
            p2p_args->peer_buf_ptrs,
            p2p_args->peer_flag_ptrs,
            static_cast<uint4*>(p2p_args->local_staging),
            p2p_args->local_flags,
            p2p_args->epoch,
            static_cast<uint4*>(p2p_args->output),
            elems >> 3,
            p2p_args->world_size,
            p2p_args->rank,
            p2p_args->pix_group_size);
        return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
    }

    // Fast path 0a (4-GPU / 2-GPU / flat): R1A-6A per-token independent multi-CTA fused P2P AR+HC.
    if (!hier_8gpu && residual != nullptr &&
        p2p_args->num_tokens >= 1 && p2p_args->num_tokens <= kPerTokMaxTokens &&
        p2p_args->hidden_size == kPerTokHiddenSize &&
        is_aligned_16(p2p_args->local_input) && is_aligned_16(p2p_args->local_staging) &&
        is_aligned_16(residual) &&
        (p2p_args->output == nullptr || is_aligned_16(p2p_args->output)) &&
        (norm_w == nullptr || is_aligned_16(norm_w)) &&
        (out_res == nullptr || is_aligned_16(out_res)) &&
        (out_xn == nullptr || is_aligned_16(out_xn))) {
        p2p_per_tok_cta_hc_combine_norm_fp16_vec8_kernel<<<
            static_cast<unsigned int>(p2p_args->num_tokens), kArThreads, 0, cu_stream>>>(
            static_cast<const uint4*>(p2p_args->local_input),
            static_cast<uint4*>(p2p_args->output),
            p2p_args->peer_buf_ptrs,
            p2p_args->peer_flag_ptrs,
            static_cast<const uint4*>(p2p_args->local_staging),
            p2p_args->local_flags,
            p2p_args->epoch,
            static_cast<const uint4*>(residual),
            static_cast<const __half*>(inj_logits),
            static_cast<const uint4*>(norm_w),
            static_cast<uint4*>(out_res),
            static_cast<uint4*>(out_xn),
            p2p_args->num_tokens,
            hc_count,
            p2p_args->world_size,
            p2p_args->rank,
            p2p_args->eps);
        return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
    }

    // Fast path 0b (4-GPU / 2-GPU / flat): R1A-6A per-token independent multi-CTA pure FP16 AR.
    if (!hier_8gpu && residual == nullptr &&
        p2p_args->num_tokens >= 1 && p2p_args->num_tokens <= kPerTokMaxTokens &&
        p2p_args->hidden_size == kPerTokHiddenSize &&
        is_aligned_16(p2p_args->local_input) && is_aligned_16(p2p_args->local_staging) &&
        is_aligned_16(p2p_args->output)) {
        p2p_per_tok_cta_pure_ar_fp16_vec8_kernel<<<
            static_cast<unsigned int>(p2p_args->num_tokens), kArThreads, 0, cu_stream>>>(
            static_cast<const uint4*>(p2p_args->local_input),
            p2p_args->peer_buf_ptrs,
            p2p_args->peer_flag_ptrs,
            static_cast<const uint4*>(p2p_args->local_staging),
            p2p_args->local_flags,
            p2p_args->epoch,
            static_cast<uint4*>(p2p_args->output),
            p2p_args->num_tokens,
            p2p_args->world_size,
            p2p_args->rank);
        return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
    }

    // Fast path 1 (4-GPU / 2-GPU / flat): Single-CTA fused P2P AllReduce + HC Combine Norm.
    if (!hier_8gpu && residual != nullptr && elems <= kSingleCtaMaxFp16Elems &&
        p2p_args->hidden_size <= kArThreads * 8 && (p2p_args->hidden_size % 8) == 0 &&
        is_aligned_16(p2p_args->local_input) && is_aligned_16(p2p_args->local_staging) &&
        is_aligned_16(residual) &&
        (p2p_args->output == nullptr || is_aligned_16(p2p_args->output)) &&
        (norm_w == nullptr || is_aligned_16(norm_w)) &&
        (out_res == nullptr || is_aligned_16(out_res)) &&
        (out_xn == nullptr || is_aligned_16(out_xn))) {
        p2p_single_cta_hc_combine_norm_fp16_vec8_kernel<<<1, kArThreads, 0, cu_stream>>>(
            static_cast<const uint4*>(p2p_args->local_input),
            static_cast<uint4*>(p2p_args->output),
            p2p_args->peer_buf_ptrs,
            p2p_args->peer_flag_ptrs,
            static_cast<const uint4*>(p2p_args->local_staging),
            p2p_args->local_flags,
            p2p_args->epoch,
            static_cast<const uint4*>(residual),
            static_cast<const __half*>(inj_logits),
            static_cast<const uint4*>(norm_w),
            static_cast<uint4*>(out_res),
            static_cast<uint4*>(out_xn),
            p2p_args->num_tokens,
            p2p_args->hidden_size,
            hc_count,
            p2p_args->world_size,
            p2p_args->rank,
            p2p_args->eps);
        return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
    }

    // Fast path 2 (4-GPU / 2-GPU / flat): Single-CTA pure FP16 AllReduce.
    if (!hier_8gpu && residual == nullptr && elems <= kSingleCtaMaxFp16Elems &&
        ((elems & 7LL) == 0LL) &&
        is_aligned_16(p2p_args->local_input) && is_aligned_16(p2p_args->local_staging) &&
        is_aligned_16(p2p_args->output)) {
        p2p_single_cta_pure_ar_fp16_vec8_kernel<<<1, kArThreads, 0, cu_stream>>>(
            static_cast<const uint4*>(p2p_args->local_input),
            p2p_args->peer_buf_ptrs,
            p2p_args->peer_flag_ptrs,
            static_cast<const uint4*>(p2p_args->local_staging),
            p2p_args->local_flags,
            p2p_args->epoch,
            static_cast<uint4*>(p2p_args->output),
            elems >> 3,
            p2p_args->world_size,
            p2p_args->rank);
        return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
    }

    // Fast path 3: 2-Stage Hierarchical PIX+NODE (+ fused vectorized HC Combine Norm).
    if (can_use_hier_pix_node(elems, p2p_args->world_size, p2p_args->pix_group_size)) {
        const int32_t pix = p2p_args->pix_group_size;
        const int64_t slice_stride = hier_slice_stride(elems, pix);
        __half* output_self =
            (residual == nullptr) ? static_cast<__half*>(p2p_args->output) : nullptr;
        const Sm75Status st = launch_hier_pix_node_stages123(
            p2p_args, output_self, elems, slice_stride, cu_stream);
        if (st != SM75_OK) {
            return st;
        }

        if (residual != nullptr) {
            const dim3 grid(static_cast<unsigned int>(p2p_args->num_tokens),
                            static_cast<unsigned int>(hc_count));
            const bool can_vec8_hc =
                ((p2p_args->hidden_size % 8) == 0) &&
                (p2p_args->hidden_size <= kArThreads * 8) &&
                is_aligned_16(p2p_args->local_staging) &&
                is_aligned_16(residual) &&
                (p2p_args->output == nullptr || is_aligned_16(p2p_args->output)) &&
                (norm_w == nullptr || is_aligned_16(norm_w)) &&
                (out_res == nullptr || is_aligned_16(out_res)) &&
                (out_xn == nullptr || is_aligned_16(out_xn));
            if (can_vec8_hc) {
                p2p_hier_s3_hc_combine_norm_vec8_kernel<<<grid, kArThreads, 0, cu_stream>>>(
                    static_cast<const uint4*>(p2p_args->local_staging),
                    p2p_args->epoch,
                    static_cast<uint4*>(p2p_args->output),
                    static_cast<const uint4*>(residual),
                    static_cast<const __half*>(inj_logits),
                    static_cast<const uint4*>(norm_w),
                    static_cast<uint4*>(out_res),
                    static_cast<uint4*>(out_xn),
                    p2p_args->num_tokens,
                    p2p_args->hidden_size,
                    hc_count,
                    slice_stride,
                    p2p_args->world_size,
                    pix,
                    p2p_args->eps);
            } else {
                p2p_hier_s3_hc_combine_norm_scalar_kernel<<<grid, kArThreads, 0, cu_stream>>>(
                    static_cast<const __half*>(p2p_args->local_staging),
                    p2p_args->epoch,
                    static_cast<__half*>(p2p_args->output),
                    static_cast<const __half*>(residual),
                    static_cast<const __half*>(inj_logits),
                    static_cast<const __half*>(norm_w),
                    static_cast<__half*>(out_res),
                    static_cast<__half*>(out_xn),
                    p2p_args->num_tokens,
                    p2p_args->hidden_size,
                    hc_count,
                    slice_stride,
                    p2p_args->world_size,
                    pix,
                    p2p_args->eps);
            }
        } else {
            const bool likely_vec8 =
                is_aligned_16(p2p_args->local_staging) && is_aligned_16(p2p_args->output);
            const unsigned int blocks_x =
                hier_grid_blocks_x(likely_vec8 ? (slice_stride >> 3) : slice_stride);
            const dim3 copy_grid(blocks_x, static_cast<unsigned int>(pix - 1));
            p2p_hier_s3_copy_peers_fp16_kernel<<<copy_grid, kArThreads, 0, cu_stream>>>(
                static_cast<const __half*>(p2p_args->local_staging),
                p2p_args->epoch,
                static_cast<__half*>(p2p_args->output),
                elems,
                slice_stride,
                p2p_args->world_size,
                p2p_args->rank,
                pix);
        }
        return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
    }

    // Multi-CTA fallback (world_size=2, flat PIX, or non-aligned / small unaligned).
    const bool push_vec8 = ((elems & 7LL) == 0LL) &&
                           is_aligned_16(p2p_args->local_input) &&
                           is_aligned_16(p2p_args->local_staging);
    const int64_t push_work = push_vec8 ? (elems >> 3) : elems;
    int64_t push_blocks_x = (push_work + kArThreads - 1) / kArThreads;
    if (push_blocks_x < 1) {
        push_blocks_x = 1;
    } else if (push_blocks_x > 256) {
        push_blocks_x = 256;
    }
    const dim3 push_grid(static_cast<unsigned int>(push_blocks_x),
                         static_cast<unsigned int>(p2p_args->world_size));
    p2p_push_fp16_kernel<<<push_grid, kArThreads, 0, cu_stream>>>(
        static_cast<const __half*>(p2p_args->local_input),
        p2p_args->peer_buf_ptrs,
        static_cast<__half*>(p2p_args->local_staging),
        p2p_args->epoch,
        elems,
        p2p_args->world_size,
        p2p_args->rank);
    if (cudaGetLastError() != cudaSuccess) {
        return SM75_ERR_CUDA;
    }

    p2p_barrier_advance_kernel<<<1, 32, 0, cu_stream>>>(
        p2p_args->peer_flag_ptrs,
        p2p_args->local_flags,
        p2p_args->epoch,
        p2p_args->world_size,
        p2p_args->rank);
    if (cudaGetLastError() != cudaSuccess) {
        return SM75_ERR_CUDA;
    }

    if (residual != nullptr) {
        const dim3 grid(static_cast<unsigned int>(p2p_args->num_tokens),
                        static_cast<unsigned int>(hc_count));
        p2p_reduce_hc_combine_norm_kernel<<<grid, kArThreads, 0, cu_stream>>>(
            static_cast<const __half*>(p2p_args->local_staging),
            p2p_args->epoch,
            static_cast<__half*>(p2p_args->output),
            static_cast<const __half*>(residual),
            static_cast<const __half*>(inj_logits),
            static_cast<const __half*>(norm_w),
            static_cast<__half*>(out_res),
            static_cast<__half*>(out_xn),
            p2p_args->num_tokens,
            p2p_args->hidden_size,
            hc_count,
            p2p_args->world_size,
            p2p_args->eps);
    } else if (((elems & 7LL) == 0LL) &&
               is_aligned_16(p2p_args->local_staging) &&
               is_aligned_16(p2p_args->output)) {
        const int64_t vec_n = elems >> 3;
        int64_t red_blocks = (vec_n + kArThreads - 1) / kArThreads;
        if (red_blocks < 1) {
            red_blocks = 1;
        } else if (red_blocks > 65535) {
            red_blocks = 65535;
        }
        p2p_reduce_pure_vec8_kernel<<<static_cast<unsigned int>(red_blocks), kArThreads, 0, cu_stream>>>(
            static_cast<const __half*>(p2p_args->local_staging),
            p2p_args->epoch,
            static_cast<__half*>(p2p_args->output),
            elems,
            p2p_args->world_size);
    } else {
        int64_t red_blocks = (elems + kArThreads - 1) / kArThreads;
        if (red_blocks < 1) {
            red_blocks = 1;
        } else if (red_blocks > 65535) {
            red_blocks = 65535;
        }
        p2p_reduce_pure_scalar_kernel<<<static_cast<unsigned int>(red_blocks), kArThreads, 0, cu_stream>>>(
            static_cast<const __half*>(p2p_args->local_staging),
            p2p_args->epoch,
            static_cast<__half*>(p2p_args->output),
            elems,
            p2p_args->world_size);
    }
    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}

// Note: When sharing `P2pScratchBuffers::local_staging` (`FP16 [2, world_size, max_elems]`),
// `epoch[1]` holds `max_elems` in FP16 units, so the FP32 per-rank slot cap is `max_elems / 2`
// (`cap_f32 = (epoch[1] >> 1) & ~3ULL`, 16B aligned for `float4`). Callers must ensure `elems <= max_elems / 2`.
extern "C" Sm75Status sm75_p2p_allreduce_fp32_hier(
    const float* local_input,
    float* output,
    const uint64_t* peer_buf_ptrs,
    const uint64_t* peer_flag_ptrs,
    float* local_staging,
    uint32_t* local_flags,
    uint64_t* epoch,
    int64_t elems,
    int32_t world_size,
    int32_t rank,
    int32_t pix_group_size,
    Sm75Stream stream) {
    if (!local_input || !output || elems < 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (world_size != 1 && world_size != 2 && world_size != 4 && world_size != 8) {
        return SM75_ERR_INVALID_ARG;
    }
    if (rank < 0 || rank >= world_size) {
        return SM75_ERR_INVALID_ARG;
    }
    if (elems == 0) {
        return SM75_OK;
    }

    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    if (world_size == 1) {
        if (output != local_input) {
            const int64_t blocks = (elems + kArThreads - 1) / kArThreads;
            const unsigned int grid_x = static_cast<unsigned int>(blocks < 65535 ? blocks : 65535);
            p2p_single_rank_copy_fp32_kernel<<<grid_x, kArThreads, 0, cu_stream>>>(
                local_input, output, elems);
        }
        return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
    }

    if (!peer_buf_ptrs || !peer_flag_ptrs || !local_staging || !local_flags || !epoch) {
        return SM75_ERR_INVALID_ARG;
    }

    const bool hier_ok = can_use_hier_fp32(elems, world_size, pix_group_size);
    const bool hier_8gpu = hier_ok && (world_size == 8);

    // 2-Level PIX+NODE Single-CTA fast path for 8-GPU small payloads.
    if (hier_8gpu && elems <= kSingleCtaMaxFp32Elems) {
        p2p_hier_single_cta_ar_fp32_kernel<<<1, kArThreads, 0, cu_stream>>>(
            local_input,
            output,
            peer_buf_ptrs,
            peer_flag_ptrs,
            local_staging,
            local_flags,
            epoch,
            elems,
            world_size,
            rank,
            pix_group_size);
        return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
    }

    const bool can_vec4 = ((elems & 3LL) == 0LL) &&
                          is_aligned_16(local_input) &&
                          is_aligned_16(output) &&
                          is_aligned_16(local_staging);

    if (elems <= kSingleCtaMaxFp32Elems) {
        if (can_vec4) {
            p2p_single_cta_ar_fp32_vec4_kernel<<<1, kArThreads, 0, cu_stream>>>(
                reinterpret_cast<const float4*>(local_input),
                reinterpret_cast<float4*>(output),
                peer_buf_ptrs,
                peer_flag_ptrs,
                reinterpret_cast<const float4*>(local_staging),
                local_flags,
                epoch,
                elems >> 2,
                world_size,
                rank);
        } else {
            p2p_single_cta_ar_fp32_scalar_kernel<<<1, kArThreads, 0, cu_stream>>>(
                local_input,
                output,
                peer_buf_ptrs,
                peer_flag_ptrs,
                local_staging,
                local_flags,
                epoch,
                elems,
                world_size,
                rank);
        }
        return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
    }

    // 2-Level PIX+NODE Multi-CTA path for 4-GPU PIX=2 & 8-GPU PIX=2/4 large FP32 payloads.
    if (hier_ok) {
        const int32_t pix = pix_group_size;
        const int64_t slice_stride = hier_slice_stride_f32(elems, pix);
        const bool likely_vec4 = is_aligned_16(local_input) && is_aligned_16(local_staging);
        const unsigned int blocks_x =
            hier_grid_blocks_x(likely_vec4 ? (slice_stride >> 2) : slice_stride);

        const dim3 s1_grid(blocks_x, static_cast<unsigned int>(pix - 1));
        p2p_hier_s1_push_fp32_kernel<<<s1_grid, kArThreads, 0, cu_stream>>>(
            local_input, peer_buf_ptrs, epoch, elems, slice_stride, world_size, rank, pix);
        if (cudaGetLastError() != cudaSuccess) {
            return SM75_ERR_CUDA;
        }
        p2p_hier_s1_barrier_kernel<<<1, 32, 0, cu_stream>>>(
            peer_flag_ptrs, local_flags, epoch, world_size, rank, pix);
        if (cudaGetLastError() != cudaSuccess) {
            return SM75_ERR_CUDA;
        }
        p2p_hier_s2_reduce_push_fp32_kernel<<<blocks_x, kArThreads, 0, cu_stream>>>(
            local_input, peer_buf_ptrs, local_staging, epoch, elems, slice_stride, world_size, rank, pix);
        if (cudaGetLastError() != cudaSuccess) {
            return SM75_ERR_CUDA;
        }
        p2p_hier_s2_barrier_kernel<<<1, 32, 0, cu_stream>>>(
            peer_flag_ptrs, local_flags, epoch, world_size, rank, pix);
        if (cudaGetLastError() != cudaSuccess) {
            return SM75_ERR_CUDA;
        }
        p2p_hier_s3_reduce_push_fp32_kernel<<<blocks_x, kArThreads, 0, cu_stream>>>(
            peer_buf_ptrs, local_staging, epoch, output, elems, slice_stride, world_size, rank, pix);
        if (cudaGetLastError() != cudaSuccess) {
            return SM75_ERR_CUDA;
        }
        p2p_hier_s3_barrier_advance_kernel<<<1, 32, 0, cu_stream>>>(
            peer_flag_ptrs, local_flags, epoch, world_size, rank, pix);
        if (cudaGetLastError() != cudaSuccess) {
            return SM75_ERR_CUDA;
        }
        const dim3 copy_grid(blocks_x, static_cast<unsigned int>(pix - 1));
        p2p_hier_s3_copy_peers_fp32_kernel<<<copy_grid, kArThreads, 0, cu_stream>>>(
            local_staging, epoch, output, elems, slice_stride, world_size, rank, pix);
        return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
    }

    const int64_t push_work = can_vec4 ? (elems >> 2) : elems;
    int64_t push_blocks_x = (push_work + kArThreads - 1) / kArThreads;
    if (push_blocks_x < 1) {
        push_blocks_x = 1;
    } else if (push_blocks_x > 256) {
        push_blocks_x = 256;
    }
    const dim3 push_grid(static_cast<unsigned int>(push_blocks_x),
                         static_cast<unsigned int>(world_size));
    p2p_push_fp32_kernel<<<push_grid, kArThreads, 0, cu_stream>>>(
        local_input, peer_buf_ptrs, local_staging, epoch, elems, world_size, rank);
    if (cudaGetLastError() != cudaSuccess) {
        return SM75_ERR_CUDA;
    }

    p2p_barrier_advance_kernel<<<1, 32, 0, cu_stream>>>(
        peer_flag_ptrs, local_flags, epoch, world_size, rank);
    if (cudaGetLastError() != cudaSuccess) {
        return SM75_ERR_CUDA;
    }

    if (can_vec4) {
        const int64_t vec_n = elems >> 2;
        int64_t red_blocks = (vec_n + kArThreads - 1) / kArThreads;
        if (red_blocks < 1) {
            red_blocks = 1;
        } else if (red_blocks > 65535) {
            red_blocks = 65535;
        }
        p2p_reduce_fp32_vec4_kernel<<<static_cast<unsigned int>(red_blocks), kArThreads, 0, cu_stream>>>(
            reinterpret_cast<const float4*>(local_staging),
            epoch,
            reinterpret_cast<float4*>(output),
            vec_n,
            world_size);
    } else {
        int64_t red_blocks = (elems + kArThreads - 1) / kArThreads;
        if (red_blocks < 1) {
            red_blocks = 1;
        } else if (red_blocks > 65535) {
            red_blocks = 65535;
        }
        p2p_reduce_fp32_scalar_kernel<<<static_cast<unsigned int>(red_blocks), kArThreads, 0, cu_stream>>>(
            local_staging, epoch, output, elems, world_size);
    }
    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_p2p_allreduce_fp32(
    const float* local_input,
    float* output,
    const uint64_t* peer_buf_ptrs,
    const uint64_t* peer_flag_ptrs,
    float* local_staging,
    uint32_t* local_flags,
    uint64_t* epoch,
    int64_t elems,
    int32_t world_size,
    int32_t rank,
    Sm75Stream stream) {
    const int32_t default_pix = (world_size == 8) ? 4 : ((world_size == 4) ? 2 : 1);
    return sm75_p2p_allreduce_fp32_hier(
        local_input,
        output,
        peer_buf_ptrs,
        peer_flag_ptrs,
        local_staging,
        local_flags,
        epoch,
        elems,
        world_size,
        rank,
        default_pix,
        stream);
}

extern "C" Sm75Status sm75_p2p_allgather_fp16_hier(
    const void* local_input,
    void* output,
    const uint64_t* peer_buf_ptrs,
    const uint64_t* peer_flag_ptrs,
    void* local_staging,
    uint32_t* local_flags,
    uint64_t* epoch,
    int64_t num_rows,
    int32_t local_row_elems,
    int32_t world_size,
    int32_t rank,
    int32_t pix_group_size,
    Sm75Stream stream) {
    if (!local_input || !output || num_rows < 0 || local_row_elems <= 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (world_size != 1 && world_size != 2 && world_size != 4 && world_size != 8) {
        return SM75_ERR_INVALID_ARG;
    }
    if (rank < 0 || rank >= world_size) {
        return SM75_ERR_INVALID_ARG;
    }
    if (num_rows == 0) {
        return SM75_OK;
    }

    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    const int64_t local_elems = num_rows * static_cast<int64_t>(local_row_elems);

    if (world_size == 1) {
        if (output != local_input) {
            const int64_t blocks = (local_elems + kArThreads - 1) / kArThreads;
            const unsigned int grid_x = static_cast<unsigned int>(blocks < 65535 ? blocks : 65535);
            p2p_single_rank_copy_kernel<<<grid_x, kArThreads, 0, cu_stream>>>(
                static_cast<const __half*>(local_input),
                static_cast<__half*>(output),
                local_elems);
        }
        return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
    }

    if (!peer_buf_ptrs || !peer_flag_ptrs || !local_staging || !local_flags || !epoch) {
        return SM75_ERR_INVALID_ARG;
    }

    const bool can_vec8 = ((local_row_elems & 7) == 0) &&
                          is_aligned_16(local_input) &&
                          is_aligned_16(output) &&
                          is_aligned_16(local_staging);
    // Preserve R1A-6A slot16 fast path for `dflash2_p2p_allgather_f32_scales` (`local_row_elems == 2`).
    const bool is_f32_scale_slot16 =
        (local_row_elems == 2) && (local_elems <= kPerTokScaleReserveFp16);
    const bool hier_ok = !is_f32_scale_slot16 && is_valid_hier_topo(world_size, pix_group_size);
    const bool hier_8gpu = hier_ok && (world_size == 8);

    // 2-Level PIX+NODE Single-CTA fast path for 8-GPU small payloads.
    if (hier_8gpu && local_elems <= kSingleCtaMaxFp16Elems) {
        if (can_vec8) {
            p2p_hier_single_cta_allgather_fp16_kernel<true><<<1, kArThreads, 0, cu_stream>>>(
                static_cast<const __half*>(local_input),
                static_cast<__half*>(output),
                peer_buf_ptrs,
                peer_flag_ptrs,
                static_cast<const __half*>(local_staging),
                local_flags,
                epoch,
                num_rows,
                local_row_elems,
                world_size,
                rank,
                pix_group_size);
        } else {
            p2p_hier_single_cta_allgather_fp16_kernel<false><<<1, kArThreads, 0, cu_stream>>>(
                static_cast<const __half*>(local_input),
                static_cast<__half*>(output),
                peer_buf_ptrs,
                peer_flag_ptrs,
                static_cast<const __half*>(local_staging),
                local_flags,
                epoch,
                num_rows,
                local_row_elems,
                world_size,
                rank,
                pix_group_size);
        }
        return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
    }

    if (local_elems <= kSingleCtaMaxFp16Elems) {
        if (can_vec8) {
            p2p_single_cta_allgather_fp16_vec8_kernel<<<1, kArThreads, 0, cu_stream>>>(
                static_cast<const uint4*>(local_input),
                static_cast<uint4*>(output),
                peer_buf_ptrs,
                peer_flag_ptrs,
                static_cast<const uint4*>(local_staging),
                local_flags,
                epoch,
                num_rows,
                local_row_elems >> 3,
                world_size,
                rank);
        } else {
            p2p_single_cta_allgather_fp16_scalar_kernel<<<1, kArThreads, 0, cu_stream>>>(
                static_cast<const __half*>(local_input),
                static_cast<__half*>(output),
                peer_buf_ptrs,
                peer_flag_ptrs,
                static_cast<const __half*>(local_staging),
                local_flags,
                epoch,
                num_rows,
                local_row_elems,
                world_size,
                rank);
        }
        return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
    }

    // 2-Level PIX+NODE Multi-CTA path (cuts cross-RC AllGather traffic by pix x).
    if (hier_ok) {
        const int32_t pix = pix_group_size;
        const int32_t num_rc = world_size / pix;
        const int64_t push_work = can_vec8 ? (local_elems >> 3) : local_elems;
        const unsigned int blocks_x = hier_grid_blocks_x(push_work);

        const dim3 s1_grid(blocks_x, static_cast<unsigned int>(1 + (num_rc - 1) + (pix - 1)));
        p2p_hier_ag_s1_push_fp16_kernel<<<s1_grid, kArThreads, 0, cu_stream>>>(
            static_cast<const __half*>(local_input),
            peer_buf_ptrs,
            static_cast<__half*>(local_staging),
            epoch,
            local_elems,
            world_size,
            rank,
            pix);
        if (cudaGetLastError() != cudaSuccess) {
            return SM75_ERR_CUDA;
        }
        p2p_hier_ag_s1_barrier_kernel<<<1, 32, 0, cu_stream>>>(
            peer_flag_ptrs, local_flags, epoch, world_size, rank, pix);
        if (cudaGetLastError() != cudaSuccess) {
            return SM75_ERR_CUDA;
        }
        const dim3 s2_grid(blocks_x, static_cast<unsigned int>((num_rc - 1) * (pix - 1)));
        p2p_hier_ag_s2_fwd_fp16_kernel<<<s2_grid, kArThreads, 0, cu_stream>>>(
            peer_buf_ptrs,
            static_cast<const __half*>(local_staging),
            epoch,
            local_elems,
            world_size,
            rank,
            pix);
        if (cudaGetLastError() != cudaSuccess) {
            return SM75_ERR_CUDA;
        }
        p2p_hier_s3_barrier_advance_kernel<<<1, 32, 0, cu_stream>>>(
            peer_flag_ptrs, local_flags, epoch, world_size, rank, pix);
        if (cudaGetLastError() != cudaSuccess) {
            return SM75_ERR_CUDA;
        }
    } else {
        const int64_t push_work = can_vec8 ? (local_elems >> 3) : local_elems;
        int64_t push_blocks_x = (push_work + kArThreads - 1) / kArThreads;
        if (push_blocks_x < 1) {
            push_blocks_x = 1;
        } else if (push_blocks_x > 256) {
            push_blocks_x = 256;
        }
        const dim3 push_grid(static_cast<unsigned int>(push_blocks_x),
                             static_cast<unsigned int>(world_size));
        p2p_push_fp16_kernel<<<push_grid, kArThreads, 0, cu_stream>>>(
            static_cast<const __half*>(local_input),
            peer_buf_ptrs,
            static_cast<__half*>(local_staging),
            epoch,
            local_elems,
            world_size,
            rank);
        if (cudaGetLastError() != cudaSuccess) {
            return SM75_ERR_CUDA;
        }

        p2p_barrier_advance_kernel<<<1, 32, 0, cu_stream>>>(
            peer_flag_ptrs, local_flags, epoch, world_size, rank);
        if (cudaGetLastError() != cudaSuccess) {
            return SM75_ERR_CUDA;
        }
    }

    if (can_vec8) {
        const int64_t vec_n = local_elems >> 3;
        int64_t unpack_blocks = (vec_n + kArThreads - 1) / kArThreads;
        if (unpack_blocks < 1) {
            unpack_blocks = 1;
        } else if (unpack_blocks > 65535) {
            unpack_blocks = 65535;
        }
        p2p_allgather_unpack_fp16_vec8_kernel<<<
            static_cast<unsigned int>(unpack_blocks), kArThreads, 0, cu_stream>>>(
            static_cast<const uint4*>(local_staging),
            epoch,
            static_cast<uint4*>(output),
            num_rows,
            local_row_elems >> 3,
            world_size);
    } else {
        int64_t unpack_blocks = (local_elems + kArThreads - 1) / kArThreads;
        if (unpack_blocks < 1) {
            unpack_blocks = 1;
        } else if (unpack_blocks > 65535) {
            unpack_blocks = 65535;
        }
        p2p_allgather_unpack_fp16_scalar_kernel<<<
            static_cast<unsigned int>(unpack_blocks), kArThreads, 0, cu_stream>>>(
            static_cast<const __half*>(local_staging),
            epoch,
            static_cast<__half*>(output),
            num_rows,
            local_row_elems,
            world_size);
    }
    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_p2p_allgather_fp16(
    const void* local_input,
    void* output,
    const uint64_t* peer_buf_ptrs,
    const uint64_t* peer_flag_ptrs,
    void* local_staging,
    uint32_t* local_flags,
    uint64_t* epoch,
    int64_t num_rows,
    int32_t local_row_elems,
    int32_t world_size,
    int32_t rank,
    Sm75Stream stream) {
    const int32_t default_pix = (world_size == 8) ? 4 : ((world_size == 4) ? 2 : 1);
    return sm75_p2p_allgather_fp16_hier(
        local_input,
        output,
        peer_buf_ptrs,
        peer_flag_ptrs,
        local_staging,
        local_flags,
        epoch,
        num_rows,
        local_row_elems,
        world_size,
        rank,
        default_pix,
        stream);
}

extern "C" Sm75Status sm75_p2p_sm_uva_canary(
    uint64_t* remote_dst,
    uint64_t pattern,
    cudaStream_t stream) {
    if (remote_dst == nullptr) {
        return SM75_ERR_INVALID_ARG;
    }
    p2p_sm_uva_canary_kernel<<<1, 32, 0, stream>>>(remote_dst, pattern);
    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_p2p_dma_allgather_fp16(
    const void* local_input,
    void* output,
    const uint64_t* host_peer_bufs,
    const uint64_t* dev_peer_flag_ptrs,
    void* local_staging,
    uint32_t* local_flags,
    uint64_t epoch_val,
    int64_t shard_elems,
    int64_t slot_stride_elems,
    int32_t world_size,
    int32_t rank,
    int32_t pix_group_size,
    Sm75Stream stream) {
    if (!local_input || !output || shard_elems < 0 || slot_stride_elems < shard_elems) {
        return SM75_ERR_INVALID_ARG;
    }
    if (world_size != 1 && world_size != 2 && world_size != 4 && world_size != 8) {
        return SM75_ERR_INVALID_ARG;
    }
    if (rank < 0 || rank >= world_size) {
        return SM75_ERR_INVALID_ARG;
    }
    if (shard_elems == 0) {
        return SM75_OK;
    }

    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    const size_t copy_bytes = static_cast<size_t>(shard_elems) * sizeof(__half);

    if (world_size == 1) {
        if (output != local_input) {
            if (cudaMemcpyAsync(output, local_input, copy_bytes,
                                cudaMemcpyDeviceToDevice, cu_stream) != cudaSuccess) {
                return SM75_ERR_CUDA;
            }
        }
        return SM75_OK;
    }

    if (!host_peer_bufs || !dev_peer_flag_ptrs || !local_staging || !local_flags ||
        epoch_val == 0ULL) {
        return SM75_ERR_INVALID_ARG;
    }
    for (int32_t p = 0; p < world_size; ++p) {
        if (p != rank && host_peer_bufs[p] == 0ULL) {
            return SM75_ERR_INVALID_ARG;
        }
    }

    const uint32_t epoch32 = sm75_epoch64_to_u32_nonzero(epoch_val);
    const int32_t parity = static_cast<int32_t>(epoch32 & 1u);
    const size_t slot_bytes = static_cast<size_t>(slot_stride_elems) * sizeof(__half);
    const size_t parity_base_bytes =
        static_cast<size_t>(parity) * static_cast<size_t>(world_size) * slot_bytes;

    const bool use_hier =
        (world_size == 4 && pix_group_size == 2) ||
        (world_size == 8 && (pix_group_size == 2 || pix_group_size == 4));

    if (use_hier) {
        const int32_t pix = pix_group_size;
        const int32_t rc_group = rank / pix;
        const int32_t my_lane = rank % pix;
        const int32_t num_rc = world_size / pix;

        // Stage 1: Posted-write Copy-Engine DMA (cross-RC first, then intra-PIX).
        for (int32_t g = 1; g < num_rc; ++g) {
            const int32_t dst_rank = (rc_group ^ g) * pix + my_lane;
            uint8_t* dst_ptr =
                reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(host_peer_bufs[dst_rank])) +
                parity_base_bytes + static_cast<size_t>(rank) * slot_bytes;
            if (cudaMemcpyAsync(dst_ptr, local_input, copy_bytes,
                                cudaMemcpyDeviceToDevice, cu_stream) != cudaSuccess) {
                return SM75_ERR_CUDA;
            }
        }
        for (int32_t step = 1; step < pix; ++step) {
            const int32_t dst_rank = rc_group * pix + (my_lane ^ step);
            uint8_t* dst_ptr =
                reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(host_peer_bufs[dst_rank])) +
                parity_base_bytes + static_cast<size_t>(rank) * slot_bytes;
            if (cudaMemcpyAsync(dst_ptr, local_input, copy_bytes,
                                cudaMemcpyDeviceToDevice, cu_stream) != cudaSuccess) {
                return SM75_ERR_CUDA;
            }
        }

        p2p_dma_ag_s1_barrier_kernel<<<1, 32, 0, cu_stream>>>(
            dev_peer_flag_ptrs, local_flags, epoch32, parity, world_size, rank, pix);
        if (cudaGetLastError() != cudaSuccess) {
            return SM75_ERR_CUDA;
        }

        // Stage 2: Pure intra-PIX DMA forward of cross-RC shards (ZERO extra RC traffic!).
        for (int32_t g = 1; g < num_rc; ++g) {
            const int32_t src_rc = (rc_group ^ g) * pix + my_lane;
            const uint8_t* src_ptr =
                static_cast<const uint8_t*>(local_staging) +
                parity_base_bytes + static_cast<size_t>(src_rc) * slot_bytes;
            for (int32_t step = 1; step < pix; ++step) {
                const int32_t dst_rank = rc_group * pix + (my_lane ^ step);
                uint8_t* dst_ptr =
                    reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(host_peer_bufs[dst_rank])) +
                    parity_base_bytes + static_cast<size_t>(src_rc) * slot_bytes;
                if (cudaMemcpyAsync(dst_ptr, src_ptr, copy_bytes,
                                    cudaMemcpyDeviceToDevice, cu_stream) != cudaSuccess) {
                    return SM75_ERR_CUDA;
                }
            }
        }

        p2p_dma_ag_s2_barrier_kernel<<<1, 32, 0, cu_stream>>>(
            dev_peer_flag_ptrs, local_flags, epoch32, parity, world_size, rank, pix);
        if (cudaGetLastError() != cudaSuccess) {
            return SM75_ERR_CUDA;
        }
    } else {
        // Flat posted-write DMA push for world_size == 2 or flat PIX switches.
        for (int32_t step = 1; step < world_size; ++step) {
            const int32_t dst_rank = rank ^ step;
            uint8_t* dst_ptr =
                reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(host_peer_bufs[dst_rank])) +
                parity_base_bytes + static_cast<size_t>(rank) * slot_bytes;
            if (cudaMemcpyAsync(dst_ptr, local_input, copy_bytes,
                                cudaMemcpyDeviceToDevice, cu_stream) != cudaSuccess) {
                return SM75_ERR_CUDA;
            }
        }

        p2p_dma_flat_barrier_kernel<<<1, 32, 0, cu_stream>>>(
            dev_peer_flag_ptrs, local_flags, epoch32, parity, world_size, rank);
        if (cudaGetLastError() != cudaSuccess) {
            return SM75_ERR_CUDA;
        }
    }

    // Stage 3: SM75 L1-coherent `__ldcg` unpack of all shards into contiguous `output`.
    const bool likely_vec8 =
        is_aligned_16(local_staging) && is_aligned_16(output) && ((slot_stride_elems & 7LL) == 0LL);
    const unsigned int blocks_x =
        hier_grid_blocks_x(likely_vec8 ? ((shard_elems + 7LL) >> 3) : shard_elems);
    const dim3 unpack_grid(blocks_x, static_cast<unsigned int>(world_size));
    p2p_dma_ag_unpack_ldcg_kernel<<<unpack_grid, kArThreads, 0, cu_stream>>>(
        static_cast<const __half*>(local_input),
        static_cast<const __half*>(local_staging),
        static_cast<__half*>(output),
        shard_elems,
        slot_stride_elems,
        parity,
        world_size,
        rank);
    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_p2p_dma_reducescatter_fp16(
    const void* local_input,
    void* output,
    const uint64_t* host_peer_bufs,
    const uint64_t* dev_peer_flag_ptrs,
    void* local_staging,
    uint32_t* local_flags,
    uint64_t epoch_val,
    int64_t shard_elems,
    int64_t slot_stride_elems,
    int32_t world_size,
    int32_t rank,
    int32_t pix_group_size,
    Sm75Stream stream) {
    if (!local_input || !output || shard_elems < 0 || slot_stride_elems < shard_elems) {
        return SM75_ERR_INVALID_ARG;
    }
    if (world_size != 1 && world_size != 2 && world_size != 4 && world_size != 8) {
        return SM75_ERR_INVALID_ARG;
    }
    if (rank < 0 || rank >= world_size) {
        return SM75_ERR_INVALID_ARG;
    }
    if (shard_elems == 0) {
        return SM75_OK;
    }

    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    const size_t copy_bytes = static_cast<size_t>(shard_elems) * sizeof(__half);

    if (world_size == 1) {
        if (output != local_input) {
            if (cudaMemcpyAsync(output, local_input, copy_bytes,
                                cudaMemcpyDeviceToDevice, cu_stream) != cudaSuccess) {
                return SM75_ERR_CUDA;
            }
        }
        return SM75_OK;
    }

    if (!host_peer_bufs || !dev_peer_flag_ptrs || !local_staging || !local_flags ||
        epoch_val == 0ULL) {
        return SM75_ERR_INVALID_ARG;
    }
    for (int32_t p = 0; p < world_size; ++p) {
        if (p != rank && host_peer_bufs[p] == 0ULL) {
            return SM75_ERR_INVALID_ARG;
        }
    }

    const uint32_t epoch32 = sm75_epoch64_to_u32_nonzero(epoch_val);
    const int32_t parity = static_cast<int32_t>(epoch32 & 1u);
    const size_t slot_bytes = static_cast<size_t>(slot_stride_elems) * sizeof(__half);
    const size_t parity_base_bytes =
        static_cast<size_t>(parity) * static_cast<size_t>(world_size) * slot_bytes;
    const bool likely_vec8 =
        is_aligned_16(local_input) && is_aligned_16(local_staging) && is_aligned_16(output) &&
        ((slot_stride_elems & 7LL) == 0LL);
    const unsigned int blocks_x =
        hier_grid_blocks_x(likely_vec8 ? ((shard_elems + 7LL) >> 3) : shard_elems);

    const bool use_hier =
        (world_size == 4 && pix_group_size == 2) ||
        (world_size == 8 && (pix_group_size == 2 || pix_group_size == 4));

    if (use_hier) {
        const int32_t pix = pix_group_size;
        const int32_t rc_group = rank / pix;
        const int32_t my_lane = rank % pix;
        const int32_t num_rc = world_size / pix;

        // Stage 1: Intra-PIX posted-write DMA push of all shards owned by intra-PIX peers.
        for (int32_t step = 1; step < pix; ++step) {
            const int32_t dst_lane = my_lane ^ step;
            const int32_t dst_rank = rc_group * pix + dst_lane;
            const int32_t s_idx = (my_lane < dst_lane) ? my_lane : (my_lane - 1);
            uint8_t* peer_parity_base =
                reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(host_peer_bufs[dst_rank])) +
                parity_base_bytes;
            for (int32_t g = 0; g < num_rc; ++g) {
                const int32_t src_shard = g * pix + dst_lane;
                const int32_t dst_slot = s_idx * num_rc + g;
                const uint8_t* src_ptr =
                    static_cast<const uint8_t*>(local_input) +
                    static_cast<size_t>(src_shard) * copy_bytes;
                uint8_t* dst_ptr =
                    peer_parity_base + static_cast<size_t>(dst_slot) * slot_bytes;
                if (cudaMemcpyAsync(dst_ptr, src_ptr, copy_bytes,
                                    cudaMemcpyDeviceToDevice, cu_stream) != cudaSuccess) {
                    return SM75_ERR_CUDA;
                }
            }
        }

        p2p_dma_rs_s1_barrier_kernel<<<1, 32, 0, cu_stream>>>(
            dev_peer_flag_ptrs, local_flags, epoch32, parity, world_size, rank, pix);
        if (cudaGetLastError() != cudaSuccess) {
            return SM75_ERR_CUDA;
        }

        // Stage 2a: Local FP32 intra-PIX reduction into `local_staging[parity, 0..num_rc-1]`.
        const dim3 s1_red_grid(blocks_x, static_cast<unsigned int>(num_rc));
        p2p_dma_rs_s1_reduce_kernel<<<s1_red_grid, kArThreads, 0, cu_stream>>>(
            static_cast<const __half*>(local_input),
            static_cast<__half*>(local_staging),
            shard_elems,
            slot_stride_elems,
            parity,
            world_size,
            rank,
            pix);
        if (cudaGetLastError() != cudaSuccess) {
            return SM75_ERR_CUDA;
        }

        // Stage 2b: Cross-RC posted-write DMA push (ONLY (num_rc - 1) * shard_elems crosses RC!).
        const int32_t rc_recv_base = (pix - 1) * num_rc;
        const uint8_t* local_parity_base =
            static_cast<const uint8_t*>(local_staging) + parity_base_bytes;
        for (int32_t step = 1; step < num_rc; ++step) {
            const int32_t dst_rc = rc_group ^ step;
            const int32_t dst_rank = dst_rc * pix + my_lane;
            const int32_t r_idx = (rc_group < dst_rc) ? rc_group : (rc_group - 1);
            const int32_t dst_slot = rc_recv_base + r_idx;
            const uint8_t* src_ptr =
                local_parity_base + static_cast<size_t>(dst_rc) * slot_bytes;
            uint8_t* dst_ptr =
                reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(host_peer_bufs[dst_rank])) +
                parity_base_bytes + static_cast<size_t>(dst_slot) * slot_bytes;
            if (cudaMemcpyAsync(dst_ptr, src_ptr, copy_bytes,
                                cudaMemcpyDeviceToDevice, cu_stream) != cudaSuccess) {
                return SM75_ERR_CUDA;
            }
        }

        p2p_dma_rs_s2_barrier_kernel<<<1, 32, 0, cu_stream>>>(
            dev_peer_flag_ptrs, local_flags, epoch32, parity, world_size, rank, pix);
        if (cudaGetLastError() != cudaSuccess) {
            return SM75_ERR_CUDA;
        }

        // Stage 3: Final local cross-RC FP32 reduction -> `output`.
        p2p_dma_rs_s2_final_reduce_kernel<<<blocks_x, kArThreads, 0, cu_stream>>>(
            static_cast<const __half*>(local_staging),
            static_cast<__half*>(output),
            shard_elems,
            slot_stride_elems,
            parity,
            world_size,
            rank,
            pix);
        return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
    }

    // Flat posted-write DMA ReduceScatter for world_size == 2 or flat PIX switches.
    for (int32_t step = 1; step < world_size; ++step) {
        const int32_t dst_rank = rank ^ step;
        const uint8_t* src_ptr =
            static_cast<const uint8_t*>(local_input) +
            static_cast<size_t>(dst_rank) * copy_bytes;
        uint8_t* dst_ptr =
            reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(host_peer_bufs[dst_rank])) +
            parity_base_bytes + static_cast<size_t>(rank) * slot_bytes;
        if (cudaMemcpyAsync(dst_ptr, src_ptr, copy_bytes,
                            cudaMemcpyDeviceToDevice, cu_stream) != cudaSuccess) {
            return SM75_ERR_CUDA;
        }
    }

    p2p_dma_flat_barrier_kernel<<<1, 32, 0, cu_stream>>>(
        dev_peer_flag_ptrs, local_flags, epoch32, parity, world_size, rank);
    if (cudaGetLastError() != cudaSuccess) {
        return SM75_ERR_CUDA;
    }

    p2p_dma_rs_flat_reduce_kernel<<<blocks_x, kArThreads, 0, cu_stream>>>(
        static_cast<const __half*>(local_input),
        static_cast<const __half*>(local_staging),
        static_cast<__half*>(output),
        shard_elems,
        slot_stride_elems,
        parity,
        world_size,
        rank);
    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}
