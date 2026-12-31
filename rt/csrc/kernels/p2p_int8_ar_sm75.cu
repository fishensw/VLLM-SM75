// SPDX-License-Identifier: Apache-2.0
// Pure C-ABI SM75 (Turing / Tesla T10) Opt-In Prefill INT8 Group-128 Compressed Collectives
// (PrecisionMode::Int8Speed — strictly isolated from lossless PrecisionMode::Fp16Quality):
//   1. sm75_ar_quant_fp16_to_int8_g128            : FP16 -> packed [int8_t q[n] | float scale[n/128]]
//   2. sm75_ar_dequant_int8_g128_to_fp16          : packed [q | scale] -> FP16
//   3. sm75_p2p_pair_reduce_int8_g128_to_int8_g128: fused dequant 2x INT8-g128 -> FP32 sum -> INT8-g128
//   4. sm75_p2p_pair_reduce_int8_g128_to_fp16     : fused dequant 2x INT8-g128 -> FP32 sum -> FP16
//   5. sm75_p2p_push_reducescatter4_int8_g128     : BAR1 SP4 quant-on-push RS + balanced FP32 reduce
//   6. sm75_p2p_push_allgather4_int8_g128         : BAR1 SP4 quant-on-push AG + dequant-on-recv unpack
//
// Packed Dual-Section Wire Format (requires (num_elems & 127) == 0, G = num_elems >> 7):
//   - [0 .. num_elems)                  : int8_t q[num_elems] (symmetric [-127, 127], 128B/group)
//   - [num_elems .. num_elems + G * 4)  : float  scale[G]     (amax / 127.0f, 128B offset aligned)
//   - Total = G * 132 B (1.03125 B/elem vs 2.0 B/elem FP16 -> 48.44% PCIe/BAR1 byte reduction).
//
// SM75 Hard Invariants:
//   - Strictly sm_75, STRICT_IEEE_SOURCES safe, 0 B SMEM, 0 B LMEM, 0 B STACK on every kernel.
//   - Zero PyTorch / Python headers, pure LF, SM75_AOT_ABI_VERSION == 1 additive entries.

#include "sm75_aot.h"
#include "dcp_direct_common.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

using sm75_rt::direct_dcp::kSpinLimit;
using sm75_rt::direct_dcp::load_acquire_system;
using sm75_rt::direct_dcp::peer_rank_step_i32;
using sm75_rt::direct_dcp::store_release_system;

constexpr int kArThreads = 256;          // 8 warps = 8 Group128s = 1024 elems / CTA
constexpr int kArWarps = kArThreads / 32;
constexpr int kMaxWorld = 8;
constexpr float kMinQuantAmax = 1e-30f;

struct PeerBufPtrs8 { void* p[kMaxWorld]; };
struct PeerSigPtrs8 { uint32_t* p[kMaxWorld]; };

__host__ inline bool detect_is_host_ptr(const void* ptr) {
    cudaPointerAttributes attr{};
    if (cudaPointerGetAttributes(&attr, ptr) != cudaSuccess) {
        (void)cudaGetLastError();
        return true;
    }
    return (attr.type == cudaMemoryTypeUnregistered || attr.type == cudaMemoryTypeHost);
}

__host__ __device__ __forceinline__ bool is_aligned_16(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u;
}
__host__ __device__ __forceinline__ bool is_aligned_8(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 7u) == 0u;
}
__host__ __device__ __forceinline__ bool is_aligned_4(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 3u) == 0u;
}

__host__ __device__ __forceinline__ int64_t packed_slot_stride_bytes(int64_t shard_elems) {
    return (((shard_elems >> 7) * 132LL) + 15LL) & ~15LL;
}

__host__ __forceinline__ unsigned int calc_group_grid(int64_t num_groups, int64_t max_blocks) {
    int64_t blocks = (num_groups + kArWarps - 1) / kArWarps;
    if (blocks < 1) blocks = 1;
    else if (blocks > max_blocks) blocks = max_blocks;
    return static_cast<unsigned int>(blocks);
}

__host__ __forceinline__ unsigned int calc_copy_grid(int64_t num_elems) {
    int64_t blocks = (((num_elems + 7LL) >> 3) + kArThreads - 1) / kArThreads;
    if (blocks < 1) blocks = 1;
    else if (blocks > 1024) blocks = 1024;
    return static_cast<unsigned int>(blocks);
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

__device__ __forceinline__ void st_global_wt_u4(uint4* dst, uint4 v) {
    asm volatile("st.global.wt.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                 : "memory");
}

__device__ __forceinline__ void st_global_wt_u32(uint32_t* dst, uint32_t v) {
    asm volatile("st.global.wt.u32 [%0], %1;" :: "l"(dst), "r"(v) : "memory");
}

// Compile-time unrolled mux avoids local array indexing -> strictly 0 B LMEM + 0 B STACK.
__device__ __forceinline__ uint8_t* get_peer_buf_u8(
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
        return static_cast<uint8_t*>(r);
    }
    return static_cast<uint8_t*>(dev_p[idx]);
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

__device__ __forceinline__ bool wait_for_tag_ge(const uint32_t* ptr, uint32_t target) {
    for (uint64_t spins = 0; spins < kSpinLimit; ++spins) {
        const uint32_t cur = load_acquire_system(ptr);
        if (cur != 0u && static_cast<int32_t>(cur - target) >= 0) {
            return true;
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 750
        __nanosleep(64u);
#endif
    }
    return false;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return v;
}

// Sanitize non-finite FP32 before symmetric INT8 quant: finite unchanged; NaN->0; +/-Inf->+/-65504.
__device__ __forceinline__ float sanitize_finite_f32(float v) {
    const uint32_t bits = __float_as_uint(v);
    if ((bits & 0x7f800000u) != 0x7f800000u) return v;
    if ((bits & 0x007fffffu) != 0u) return 0.0f;
    return (bits & 0x80000000u) ? -65504.0f : 65504.0f;
}

__device__ __forceinline__ int8_t quantize_f32_to_s8(float v, float inv_scale) {
    int32_t q = __float2int_rn(v * inv_scale);
    if (q > 127) q = 127;
    else if (q < -127) q = -127;
    return static_cast<int8_t>(q);
}

__device__ __forceinline__ uint32_t pack_s8x4(int8_t q0, int8_t q1, int8_t q2, int8_t q3) {
    return (static_cast<uint32_t>(static_cast<uint8_t>(q0)) << 0) |
           (static_cast<uint32_t>(static_cast<uint8_t>(q1)) << 8) |
           (static_cast<uint32_t>(static_cast<uint8_t>(q2)) << 16) |
           (static_cast<uint32_t>(static_cast<uint8_t>(q3)) << 24);
}

__device__ __forceinline__ void unpack_s8x4_f32(
    uint32_t w, float scale, float& v0, float& v1, float& v2, float& v3) {
    v0 = static_cast<float>(static_cast<int8_t>(w & 0xffu)) * scale;
    v1 = static_cast<float>(static_cast<int8_t>((w >> 8) & 0xffu)) * scale;
    v2 = static_cast<float>(static_cast<int8_t>((w >> 16) & 0xffu)) * scale;
    v3 = static_cast<float>(static_cast<int8_t>(w >> 24)) * scale;
}

__device__ __forceinline__ void unpack_s8x4_fma_f32(
    uint32_t w, float scale, float& v0, float& v1, float& v2, float& v3) {
    v0 = fmaf(static_cast<float>(static_cast<int8_t>(w & 0xffu)), scale, v0);
    v1 = fmaf(static_cast<float>(static_cast<int8_t>((w >> 8) & 0xffu)), scale, v1);
    v2 = fmaf(static_cast<float>(static_cast<int8_t>((w >> 16) & 0xffu)), scale, v2);
    v3 = fmaf(static_cast<float>(static_cast<int8_t>(w >> 24)), scale, v3);
}

__device__ __forceinline__ void load_f16x4_f32(
    const __half* base, int64_t idx4, bool aligned8,
    float& v0, float& v1, float& v2, float& v3) {
    if (aligned8) {
        const uint2 raw = __ldg(reinterpret_cast<const uint2*>(base) + idx4);
        const float2 p0 = __half22float2(u32_to_half2(raw.x));
        const float2 p1 = __half22float2(u32_to_half2(raw.y));
        v0 = p0.x; v1 = p0.y; v2 = p1.x; v3 = p1.y;
    } else {
        const __half* p = base + idx4 * 4;
        v0 = __half2float(p[0]); v1 = __half2float(p[1]);
        v2 = __half2float(p[2]); v3 = __half2float(p[3]);
    }
}

__device__ __forceinline__ void store_f32x4_f16(
    __half* base, int64_t idx4, bool aligned8,
    float v0, float v1, float v2, float v3) {
    if (aligned8) {
        uint2 raw;
        raw.x = half2_to_u32(__floats2half2_rn(v0, v1));
        raw.y = half2_to_u32(__floats2half2_rn(v2, v3));
        reinterpret_cast<uint2*>(base)[idx4] = raw;
    } else {
        __half* p = base + idx4 * 4;
        p[0] = __float2half_rn(v0); p[1] = __float2half_rn(v1);
        p[2] = __float2half_rn(v2); p[3] = __float2half_rn(v3);
    }
}

// Warp-collective symmetric Group-128 quantization: returns packed s8x4 per lane + scale.
__device__ __forceinline__ uint32_t warp_quantize_g128_regs(
    float v0, float v1, float v2, float v3, float& out_scale) {
    v0 = sanitize_finite_f32(v0);
    v1 = sanitize_finite_f32(v1);
    v2 = sanitize_finite_f32(v2);
    v3 = sanitize_finite_f32(v3);
    const float local_amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    const float amax = warp_reduce_max(local_amax);
    const bool valid = (amax > kMinQuantAmax) && isfinite(amax);
    out_scale = valid ? (amax / 127.0f) : 0.0f;
    const float inv = valid ? (127.0f / amax) : 0.0f;
    return pack_s8x4(
        quantize_f32_to_s8(v0, inv),
        quantize_f32_to_s8(v1, inv),
        quantize_f32_to_s8(v2, inv),
        quantize_f32_to_s8(v3, inv));
}

// Posted write-through BAR1 push of one Group-128 (uses 8x 16B st.global.wt.v4.u32 when 16B aligned).
__device__ __forceinline__ void warp_push_wt_g128(
    uint8_t* dst_slot_base, int64_t shard_elems, int64_t g, uint32_t q4, float scale, int lane) {
    uint8_t* dst_q = dst_slot_base + (g << 7);
    if (is_aligned_16(dst_slot_base)) {
        const uint32_t w0 = q4;
        const uint32_t w1 = __shfl_down_sync(0xffffffffu, q4, 1);
        const uint32_t w2 = __shfl_down_sync(0xffffffffu, q4, 2);
        const uint32_t w3 = __shfl_down_sync(0xffffffffu, q4, 3);
        if ((lane & 3) == 0) {
            st_global_wt_u4(reinterpret_cast<uint4*>(dst_q) + (lane >> 2), make_uint4(w0, w1, w2, w3));
        }
    } else {
        st_global_wt_u32(reinterpret_cast<uint32_t*>(dst_q) + lane, q4);
    }
    if (lane == 0) {
        st_global_wt_u32(reinterpret_cast<uint32_t*>(dst_slot_base + shard_elems) + g, __float_as_uint(scale));
    }
}

// Load 4 FP32 values for peer p's Group-128 (lossless FP16 for local rank, __ldcg INT8-g128 for peers).
__device__ __forceinline__ void warp_load_rs_peer_g128(
    const uint8_t* my_stage_base, const __half* self_src_fp16,
    int32_t rank, int32_t peer, int64_t shard_elems, int64_t slot_stride_bytes,
    int64_t g, int lane, bool self_al8,
    float& v0, float& v1, float& v2, float& v3) {
    const int64_t idx4 = (g << 5) + lane;
    if (peer == rank) {
        load_f16x4_f32(self_src_fp16, idx4, self_al8, v0, v1, v2, v3);
        return;
    }
    const uint8_t* slot = my_stage_base + static_cast<int64_t>(peer) * slot_stride_bytes;
    const uint32_t* q_u32 = reinterpret_cast<const uint32_t*>(slot);
    const float* s_f32 = reinterpret_cast<const float*>(slot + shard_elems);
    float sc = (lane == 0) ? __ldcg(s_f32 + g) : 0.0f;
    sc = __shfl_sync(0xffffffffu, sc, 0);
    unpack_s8x4_f32(__ldcg(q_u32 + idx4), sc, v0, v1, v2, v3);
}

// =========================================================================
// 1. Standalone Quantize FP16 -> Packed INT8-g128 ([q[n] | scale[n/128]])
// =========================================================================
__global__ __launch_bounds__(kArThreads, 4)
void ar_quant_fp16_to_int8_g128_kernel(
    const __half* __restrict__ in_fp16, uint8_t* __restrict__ out_packed, int64_t num_elems) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const bool al8 = is_aligned_8(in_fp16);
    const int64_t num_groups = num_elems >> 7;
    const int64_t g_step = static_cast<int64_t>(gridDim.x) * kArWarps;
    uint32_t* out_q_u32 = reinterpret_cast<uint32_t*>(out_packed);
    float* out_s_f32 = reinterpret_cast<float*>(out_packed + num_elems);

    for (int64_t g = static_cast<int64_t>(blockIdx.x) * kArWarps + warp; g < num_groups; g += g_step) {
        const int64_t idx4 = (g << 5) + lane;
        float v0, v1, v2, v3, scale = 0.0f;
        load_f16x4_f32(in_fp16, idx4, al8, v0, v1, v2, v3);
        out_q_u32[idx4] = warp_quantize_g128_regs(v0, v1, v2, v3, scale);
        if (lane == 0) out_s_f32[g] = scale;
    }
}

// =========================================================================
// 2. Standalone Dequantize Packed INT8-g128 -> FP16
// =========================================================================
__global__ __launch_bounds__(kArThreads, 4)
void ar_dequant_int8_g128_to_fp16_kernel(
    const uint8_t* __restrict__ in_packed, __half* __restrict__ out_fp16, int64_t num_elems) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const bool al8 = is_aligned_8(out_fp16);
    const int64_t num_groups = num_elems >> 7;
    const int64_t g_step = static_cast<int64_t>(gridDim.x) * kArWarps;
    const uint32_t* in_q_u32 = reinterpret_cast<const uint32_t*>(in_packed);
    const float* in_s_f32 = reinterpret_cast<const float*>(in_packed + num_elems);

    for (int64_t g = static_cast<int64_t>(blockIdx.x) * kArWarps + warp; g < num_groups; g += g_step) {
        const int64_t idx4 = (g << 5) + lane;
        float sc = (lane == 0) ? __ldg(in_s_f32 + g) : 0.0f;
        sc = __shfl_sync(0xffffffffu, sc, 0);
        float v0, v1, v2, v3;
        unpack_s8x4_f32(__ldg(in_q_u32 + idx4), sc, v0, v1, v2, v3);
        store_f32x4_f16(out_fp16, idx4, al8, v0, v1, v2, v3);
    }
}

// =========================================================================
// 3. Fused Pair Reduce: 2x INT8-g128 -> FP32 Sum -> INT8-g128 (alias-safe!)
//    No __restrict__ so out_packed == local_a_packed in-place is 100% legal;
//    warp_reduce_max synchronizes all 32 lanes before any store to out_packed.
// =========================================================================
__global__ __launch_bounds__(kArThreads, 4)
void p2p_pair_reduce_int8_g128_to_int8_kernel(
    const uint8_t* local_a_packed, const uint8_t* peer_b_packed,
    uint8_t* out_packed, int64_t num_elems) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int64_t num_groups = num_elems >> 7;
    const int64_t g_step = static_cast<int64_t>(gridDim.x) * kArWarps;

    const uint32_t* a_q = reinterpret_cast<const uint32_t*>(local_a_packed);
    const float* a_s = reinterpret_cast<const float*>(local_a_packed + num_elems);
    const uint32_t* b_q = reinterpret_cast<const uint32_t*>(peer_b_packed);
    const float* b_s = reinterpret_cast<const float*>(peer_b_packed + num_elems);
    uint32_t* o_q = reinterpret_cast<uint32_t*>(out_packed);
    float* o_s = reinterpret_cast<float*>(out_packed + num_elems);

    for (int64_t g = static_cast<int64_t>(blockIdx.x) * kArWarps + warp; g < num_groups; g += g_step) {
        const int64_t idx4 = (g << 5) + lane;
        float sa = (lane == 0) ? a_s[g] : 0.0f;
        float sb = (lane == 0) ? __ldcg(b_s + g) : 0.0f;
        sa = __shfl_sync(0xffffffffu, sa, 0);
        sb = __shfl_sync(0xffffffffu, sb, 0);
        float v0, v1, v2, v3, scale = 0.0f;
        unpack_s8x4_f32(a_q[idx4], sa, v0, v1, v2, v3);
        unpack_s8x4_fma_f32(__ldcg(b_q + idx4), sb, v0, v1, v2, v3);
        o_q[idx4] = warp_quantize_g128_regs(v0, v1, v2, v3, scale);
        if (lane == 0) o_s[g] = scale;
    }
}

// =========================================================================
// 4. Fused Pair Reduce: 2x INT8-g128 -> FP32 Sum -> FP16
// =========================================================================
__global__ __launch_bounds__(kArThreads, 4)
void p2p_pair_reduce_int8_g128_to_fp16_kernel(
    const uint8_t* local_a_packed, const uint8_t* peer_b_packed,
    __half* __restrict__ out_fp16, int64_t num_elems) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const bool al8 = is_aligned_8(out_fp16);
    const int64_t num_groups = num_elems >> 7;
    const int64_t g_step = static_cast<int64_t>(gridDim.x) * kArWarps;

    const uint32_t* a_q = reinterpret_cast<const uint32_t*>(local_a_packed);
    const float* a_s = reinterpret_cast<const float*>(local_a_packed + num_elems);
    const uint32_t* b_q = reinterpret_cast<const uint32_t*>(peer_b_packed);
    const float* b_s = reinterpret_cast<const float*>(peer_b_packed + num_elems);

    for (int64_t g = static_cast<int64_t>(blockIdx.x) * kArWarps + warp; g < num_groups; g += g_step) {
        const int64_t idx4 = (g << 5) + lane;
        float sa = (lane == 0) ? __ldg(a_s + g) : 0.0f;
        float sb = (lane == 0) ? __ldcg(b_s + g) : 0.0f;
        sa = __shfl_sync(0xffffffffu, sa, 0);
        sb = __shfl_sync(0xffffffffu, sb, 0);
        float v0, v1, v2, v3;
        unpack_s8x4_f32(__ldg(a_q + idx4), sa, v0, v1, v2, v3);
        unpack_s8x4_fma_f32(__ldcg(b_q + idx4), sb, v0, v1, v2, v3);
        store_f32x4_f16(out_fp16, idx4, al8, v0, v1, v2, v3);
    }
}

// =========================================================================
// 5 & 6. BAR1 SP4 Push Collectives (System Barrier + RS4 + AG4 INT8-g128)
// =========================================================================
__global__ __launch_bounds__(kArThreads, 2)
void p2p_copy_single_rank_fp16_kernel(
    const __half* __restrict__ src, __half* __restrict__ dst, int64_t len) {
    const int64_t tid = static_cast<int64_t>(blockIdx.x) * kArThreads + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * kArThreads;
    const int64_t vec_n = (is_aligned_16(src) && is_aligned_16(dst)) ? (len >> 3) : 0LL;
    if (vec_n > 0) {
        const uint4* sv = reinterpret_cast<const uint4*>(src);
        uint4* dv = reinterpret_cast<uint4*>(dst);
        for (int64_t i = tid; i < vec_n; i += stride) dv[i] = sv[i];
    }
    for (int64_t i = (vec_n << 3) + tid; i < len; i += stride) dst[i] = src[i];
}

template <bool IS_HOST_SIG>
__global__ __launch_bounds__(32, 4)
void p2p_push_int8_signal_wait_kernel(
    PeerSigPtrs8 host_sigs, uint32_t* const* dev_sigs, uint32_t* local_sig,
    uint32_t tag, int32_t rank, int32_t world_size) {
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
    __threadfence_system();
    __syncwarp();
    if (lane < world_size - 1) {
        const int32_t dst = peer_rank_step_i32(rank, 1 + lane, world_size);
        store_release_system(get_peer_sig(host_sigs, dev_sigs, IS_HOST_SIG, dst) + rank, tag);
    }
    __syncwarp();
    if (lane < world_size && lane != rank) {
        if (!wait_for_tag_ge(local_sig + lane, tag)) asm volatile("trap;");
    }
}

template <bool IS_HOST_BUF>
__global__ __launch_bounds__(kArThreads, 2)
void p2p_push_rs_scatter_int8_kernel(
    PeerBufPtrs8 host_stage, void* const* dev_stage, const __half* __restrict__ local_in,
    int32_t rank, int32_t world_size, int64_t shard_elems, int64_t slot_stride_bytes) {
    const int32_t step = static_cast<int32_t>(blockIdx.y) + 1;
    if (step >= world_size) return;
    const int32_t dst = peer_rank_step_i32(rank, step, world_size);
    const __half* src = local_in + static_cast<int64_t>(dst) * shard_elems;
    uint8_t* dst_slot = get_peer_buf_u8(host_stage, dev_stage, IS_HOST_BUF, dst) +
                        static_cast<int64_t>(rank) * slot_stride_bytes;
    const bool al8 = is_aligned_8(src);
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int64_t shard_groups = shard_elems >> 7;
    const int64_t g_step = static_cast<int64_t>(gridDim.x) * kArWarps;

    for (int64_t g = static_cast<int64_t>(blockIdx.x) * kArWarps + warp; g < shard_groups; g += g_step) {
        float v0, v1, v2, v3, scale = 0.0f;
        load_f16x4_f32(src, (g << 5) + lane, al8, v0, v1, v2, v3);
        const uint32_t q4 = warp_quantize_g128_regs(v0, v1, v2, v3, scale);
        warp_push_wt_g128(dst_slot, shard_elems, g, q4, scale, lane);
    }
}

template <bool IS_HOST_BUF>
__global__ __launch_bounds__(kArThreads, 2)
void p2p_push_rs_reduce_int8_kernel(
    PeerBufPtrs8 host_stage, void* const* dev_stage, const __half* local_in, __half* local_out,
    int32_t rank, int32_t world_size, int64_t shard_elems, int64_t slot_stride_bytes) {
    const __half* self_src = local_in + static_cast<int64_t>(rank) * shard_elems;
    const uint8_t* my_stage = get_peer_buf_u8(host_stage, dev_stage, IS_HOST_BUF, rank);
    const bool self_al8 = is_aligned_8(self_src);
    const bool out_al8 = is_aligned_8(local_out);
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int64_t shard_groups = shard_elems >> 7;
    const int64_t g_step = static_cast<int64_t>(gridDim.x) * kArWarps;

    for (int64_t g = static_cast<int64_t>(blockIdx.x) * kArWarps + warp; g < shard_groups; g += g_step) {
        const int64_t idx4 = (g << 5) + lane;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        if (world_size == 4) {
            float a0, a1, a2, a3, b0, b1, b2, b3, c0, c1, c2, c3, d0, d1, d2, d3;
            warp_load_rs_peer_g128(my_stage, self_src, rank, 0, shard_elems, slot_stride_bytes, g, lane, self_al8, a0, a1, a2, a3);
            warp_load_rs_peer_g128(my_stage, self_src, rank, 1, shard_elems, slot_stride_bytes, g, lane, self_al8, b0, b1, b2, b3);
            warp_load_rs_peer_g128(my_stage, self_src, rank, 2, shard_elems, slot_stride_bytes, g, lane, self_al8, c0, c1, c2, c3);
            warp_load_rs_peer_g128(my_stage, self_src, rank, 3, shard_elems, slot_stride_bytes, g, lane, self_al8, d0, d1, d2, d3);
            s0 = (a0 + b0) + (c0 + d0); s1 = (a1 + b1) + (c1 + d1);
            s2 = (a2 + b2) + (c2 + d2); s3 = (a3 + b3) + (c3 + d3);
        } else if (world_size == 2) {
            float a0, a1, a2, a3, b0, b1, b2, b3;
            warp_load_rs_peer_g128(my_stage, self_src, rank, 0, shard_elems, slot_stride_bytes, g, lane, self_al8, a0, a1, a2, a3);
            warp_load_rs_peer_g128(my_stage, self_src, rank, 1, shard_elems, slot_stride_bytes, g, lane, self_al8, b0, b1, b2, b3);
            s0 = a0 + b0; s1 = a1 + b1; s2 = a2 + b2; s3 = a3 + b3;
        } else if (world_size == 8) {
            float a0, a1, a2, a3, b0, b1, b2, b3, lo0, lo1, lo2, lo3, hi0, hi1, hi2, hi3;
            warp_load_rs_peer_g128(my_stage, self_src, rank, 0, shard_elems, slot_stride_bytes, g, lane, self_al8, a0, a1, a2, a3);
            warp_load_rs_peer_g128(my_stage, self_src, rank, 1, shard_elems, slot_stride_bytes, g, lane, self_al8, b0, b1, b2, b3);
            lo0 = a0 + b0; lo1 = a1 + b1; lo2 = a2 + b2; lo3 = a3 + b3;
            warp_load_rs_peer_g128(my_stage, self_src, rank, 2, shard_elems, slot_stride_bytes, g, lane, self_al8, a0, a1, a2, a3);
            warp_load_rs_peer_g128(my_stage, self_src, rank, 3, shard_elems, slot_stride_bytes, g, lane, self_al8, b0, b1, b2, b3);
            lo0 += (a0 + b0); lo1 += (a1 + b1); lo2 += (a2 + b2); lo3 += (a3 + b3);
            warp_load_rs_peer_g128(my_stage, self_src, rank, 4, shard_elems, slot_stride_bytes, g, lane, self_al8, a0, a1, a2, a3);
            warp_load_rs_peer_g128(my_stage, self_src, rank, 5, shard_elems, slot_stride_bytes, g, lane, self_al8, b0, b1, b2, b3);
            hi0 = a0 + b0; hi1 = a1 + b1; hi2 = a2 + b2; hi3 = a3 + b3;
            warp_load_rs_peer_g128(my_stage, self_src, rank, 6, shard_elems, slot_stride_bytes, g, lane, self_al8, a0, a1, a2, a3);
            warp_load_rs_peer_g128(my_stage, self_src, rank, 7, shard_elems, slot_stride_bytes, g, lane, self_al8, b0, b1, b2, b3);
            hi0 += (a0 + b0); hi1 += (a1 + b1); hi2 += (a2 + b2); hi3 += (a3 + b3);
            s0 = lo0 + hi0; s1 = lo1 + hi1; s2 = lo2 + hi2; s3 = lo3 + hi3;
        } else {
            for (int32_t p = 0; p < world_size; ++p) {
                float a0, a1, a2, a3;
                warp_load_rs_peer_g128(my_stage, self_src, rank, p, shard_elems, slot_stride_bytes, g, lane, self_al8, a0, a1, a2, a3);
                s0 += a0; s1 += a1; s2 += a2; s3 += a3;
            }
        }
        store_f32x4_f16(local_out, idx4, out_al8, s0, s1, s2, s3);
    }
}

template <bool IS_HOST_BUF>
__global__ __launch_bounds__(kArThreads, 2)
void p2p_push_ag_scatter_int8_kernel(
    PeerBufPtrs8 host_out, void* const* dev_out, const __half* __restrict__ local_shard_in,
    int32_t rank, int32_t world_size, int64_t shard_elems, int64_t slot_stride_bytes) {
    const int32_t step = static_cast<int32_t>(blockIdx.y) + 1;
    if (step >= world_size) return;
    const int32_t dst = peer_rank_step_i32(rank, step, world_size);
    uint8_t* dst_slot = get_peer_buf_u8(host_out, dev_out, IS_HOST_BUF, dst) +
                        static_cast<int64_t>(rank) * slot_stride_bytes;
    const bool al8 = is_aligned_8(local_shard_in);
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int64_t shard_groups = shard_elems >> 7;
    const int64_t g_step = static_cast<int64_t>(gridDim.x) * kArWarps;

    for (int64_t g = static_cast<int64_t>(blockIdx.x) * kArWarps + warp; g < shard_groups; g += g_step) {
        float v0, v1, v2, v3, scale = 0.0f;
        load_f16x4_f32(local_shard_in, (g << 5) + lane, al8, v0, v1, v2, v3);
        const uint32_t q4 = warp_quantize_g128_regs(v0, v1, v2, v3, scale);
        warp_push_wt_g128(dst_slot, shard_elems, g, q4, scale, lane);
    }
}

template <bool IS_HOST_BUF>
__global__ __launch_bounds__(kArThreads, 2)
void p2p_push_ag_unpack_int8_kernel(
    PeerBufPtrs8 host_out, void* const* dev_out, const __half* local_shard_in, __half* local_out,
    int32_t rank, int32_t world_size, int64_t shard_elems, int64_t slot_stride_bytes) {
    const int32_t src_rank = static_cast<int32_t>(blockIdx.y);
    if (src_rank >= world_size) return;
    __half* dst = local_out + static_cast<int64_t>(src_rank) * shard_elems;
    const bool out_al8 = is_aligned_8(dst);
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int64_t shard_groups = shard_elems >> 7;
    const int64_t g_step = static_cast<int64_t>(gridDim.x) * kArWarps;

    if (src_rank == rank) {
        if (local_shard_in == dst) return;
        const bool al8 = is_aligned_8(local_shard_in) && out_al8;
        for (int64_t g = static_cast<int64_t>(blockIdx.x) * kArWarps + warp; g < shard_groups; g += g_step) {
            const int64_t idx4 = (g << 5) + lane;
            if (al8) {
                reinterpret_cast<uint2*>(dst)[idx4] = __ldg(reinterpret_cast<const uint2*>(local_shard_in) + idx4);
            } else {
                const int64_t b = idx4 * 4;
                dst[b + 0] = local_shard_in[b + 0]; dst[b + 1] = local_shard_in[b + 1];
                dst[b + 2] = local_shard_in[b + 2]; dst[b + 3] = local_shard_in[b + 3];
            }
        }
        return;
    }

    const uint8_t* slot = get_peer_buf_u8(host_out, dev_out, IS_HOST_BUF, rank) +
                          static_cast<int64_t>(src_rank) * slot_stride_bytes;
    const uint32_t* q_u32 = reinterpret_cast<const uint32_t*>(slot);
    const float* s_f32 = reinterpret_cast<const float*>(slot + shard_elems);

    for (int64_t g = static_cast<int64_t>(blockIdx.x) * kArWarps + warp; g < shard_groups; g += g_step) {
        const int64_t idx4 = (g << 5) + lane;
        float sc = (lane == 0) ? __ldcg(s_f32 + g) : 0.0f;
        sc = __shfl_sync(0xffffffffu, sc, 0);
        float v0, v1, v2, v3;
        unpack_s8x4_f32(__ldcg(q_u32 + idx4), sc, v0, v1, v2, v3);
        store_f32x4_f16(dst, idx4, out_al8, v0, v1, v2, v3);
    }
}

__host__ inline Sm75Status resolve_push_peers(
    void* const* peer_bufs, uint32_t* const* peer_sigs, int32_t world_size,
    bool& is_host_buf, bool& is_host_sig, PeerBufPtrs8& host_buf, PeerSigPtrs8& host_sig) {
    is_host_buf = detect_is_host_ptr(peer_bufs);
    is_host_sig = detect_is_host_ptr(peer_sigs);
    host_buf = PeerBufPtrs8{};
    host_sig = PeerSigPtrs8{};
    if (is_host_buf) {
        for (int32_t i = 0; i < world_size; ++i) {
            if (peer_bufs[i] == nullptr || !is_aligned_4(peer_bufs[i])) return SM75_ERR_INVALID_ARG;
            host_buf.p[i] = peer_bufs[i];
        }
    }
    if (is_host_sig) {
        for (int32_t i = 0; i < world_size; ++i) {
            if (peer_sigs[i] == nullptr) return SM75_ERR_INVALID_ARG;
            host_sig.p[i] = peer_sigs[i];
        }
    }
    return SM75_OK;
}

__host__ inline Sm75Status launch_push_barrier(
    bool is_host_sig, PeerSigPtrs8 host_sigs, uint32_t* const* dev_sigs,
    uint32_t* local_sig, uint32_t tag, int32_t rank, int32_t world_size, cudaStream_t cu_stream) {
    if (is_host_sig) {
        p2p_push_int8_signal_wait_kernel<true><<<1, 32, 0, cu_stream>>>(
            host_sigs, nullptr, local_sig, tag, rank, world_size);
    } else {
        p2p_push_int8_signal_wait_kernel<false><<<1, 32, 0, cu_stream>>>(
            host_sigs, dev_sigs, local_sig, tag, rank, world_size);
    }
    return (cudaGetLastError() == cudaSuccess) ? SM75_OK : SM75_ERR_CUDA;
}

}  // namespace

// =========================================================================
// Exported C-ABI v1 Entry Points (SM75_AOT_ABI_VERSION == 1)
// =========================================================================

extern "C" Sm75Status sm75_ar_quant_fp16_to_int8_g128(
    const void* in_fp16,
    void*       out_packed,
    int64_t     num_elems,
    Sm75Stream  stream) {
    if (num_elems < 0 || (num_elems & 127LL) != 0LL) return SM75_ERR_INVALID_ARG;
    if (num_elems == 0) return SM75_OK;
    if (in_fp16 == nullptr || out_packed == nullptr ||
        in_fp16 == out_packed || !is_aligned_4(out_packed)) {
        return SM75_ERR_INVALID_ARG;
    }
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    const unsigned int blocks = calc_group_grid(num_elems >> 7, 4096LL);
    ar_quant_fp16_to_int8_g128_kernel<<<blocks, kArThreads, 0, cu_stream>>>(
        static_cast<const __half*>(in_fp16), static_cast<uint8_t*>(out_packed), num_elems);
    return (cudaGetLastError() == cudaSuccess) ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_ar_dequant_int8_g128_to_fp16(
    const void* in_packed,
    void*       out_fp16,
    int64_t     num_elems,
    Sm75Stream  stream) {
    if (num_elems < 0 || (num_elems & 127LL) != 0LL) return SM75_ERR_INVALID_ARG;
    if (num_elems == 0) return SM75_OK;
    if (in_packed == nullptr || out_fp16 == nullptr ||
        in_packed == out_fp16 || !is_aligned_4(in_packed)) {
        return SM75_ERR_INVALID_ARG;
    }
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    const unsigned int blocks = calc_group_grid(num_elems >> 7, 4096LL);
    ar_dequant_int8_g128_to_fp16_kernel<<<blocks, kArThreads, 0, cu_stream>>>(
        static_cast<const uint8_t*>(in_packed), static_cast<__half*>(out_fp16), num_elems);
    return (cudaGetLastError() == cudaSuccess) ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_p2p_pair_reduce_int8_g128_to_int8_g128(
    const void* local_a_packed,
    const void* peer_b_packed,
    void*       out_packed,
    int64_t     num_elems,
    Sm75Stream  stream) {
    if (num_elems < 0 || (num_elems & 127LL) != 0LL) return SM75_ERR_INVALID_ARG;
    if (num_elems == 0) return SM75_OK;
    if (local_a_packed == nullptr || peer_b_packed == nullptr || out_packed == nullptr ||
        !is_aligned_4(local_a_packed) || !is_aligned_4(peer_b_packed) || !is_aligned_4(out_packed)) {
        return SM75_ERR_INVALID_ARG;
    }
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    const unsigned int blocks = calc_group_grid(num_elems >> 7, 4096LL);
    p2p_pair_reduce_int8_g128_to_int8_kernel<<<blocks, kArThreads, 0, cu_stream>>>(
        static_cast<const uint8_t*>(local_a_packed),
        static_cast<const uint8_t*>(peer_b_packed),
        static_cast<uint8_t*>(out_packed),
        num_elems);
    return (cudaGetLastError() == cudaSuccess) ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_p2p_pair_reduce_int8_g128_to_fp16(
    const void* local_a_packed,
    const void* peer_b_packed,
    void*       out_fp16,
    int64_t     num_elems,
    Sm75Stream  stream) {
    if (num_elems < 0 || (num_elems & 127LL) != 0LL) return SM75_ERR_INVALID_ARG;
    if (num_elems == 0) return SM75_OK;
    if (local_a_packed == nullptr || peer_b_packed == nullptr || out_fp16 == nullptr ||
        out_fp16 == local_a_packed || out_fp16 == peer_b_packed ||
        !is_aligned_4(local_a_packed) || !is_aligned_4(peer_b_packed)) {
        return SM75_ERR_INVALID_ARG;
    }
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    const unsigned int blocks = calc_group_grid(num_elems >> 7, 4096LL);
    p2p_pair_reduce_int8_g128_to_fp16_kernel<<<blocks, kArThreads, 0, cu_stream>>>(
        static_cast<const uint8_t*>(local_a_packed),
        static_cast<const uint8_t*>(peer_b_packed),
        static_cast<__half*>(out_fp16),
        num_elems);
    return (cudaGetLastError() == cudaSuccess) ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_p2p_push_reducescatter4_int8_g128(
    void* const*     peer_stage_ptrs,
    const void*      local_in_fp16,
    void*            local_shard_out_fp16,
    uint32_t* const* peer_signal_ptrs,
    uint32_t*        local_signal_ptr,
    uint32_t         step_seq,
    int32_t          rank,
    int32_t          world_size,
    int64_t          total_elems,
    Sm75Stream       stream) {
    if (total_elems < 0 || world_size <= 0 || world_size > kMaxWorld ||
        rank < 0 || rank >= world_size) {
        return SM75_ERR_INVALID_ARG;
    }
    if (total_elems == 0) return SM75_OK;
    if ((total_elems % (static_cast<int64_t>(world_size) * 128LL)) != 0LL) return SM75_ERR_INVALID_ARG;
    if (local_in_fp16 == nullptr || local_shard_out_fp16 == nullptr) return SM75_ERR_INVALID_ARG;

    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    if (world_size == 1) {
        if (local_in_fp16 != local_shard_out_fp16) {
            p2p_copy_single_rank_fp16_kernel<<<calc_copy_grid(total_elems), kArThreads, 0, cu_stream>>>(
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
    bool is_host_buf = true, is_host_sig = true;
    PeerBufPtrs8 host_stage{};
    PeerSigPtrs8 host_sigs{};
    const Sm75Status prc = resolve_push_peers(
        peer_stage_ptrs, peer_signal_ptrs, world_size, is_host_buf, is_host_sig, host_stage, host_sigs);
    if (prc != SM75_OK) return prc;

    const int64_t shard_elems = total_elems / world_size;
    const int64_t slot_stride = packed_slot_stride_bytes(shard_elems);
    const unsigned int shard_blocks = calc_group_grid(shard_elems >> 7, 256LL);
    const dim3 scatter_grid(shard_blocks, static_cast<unsigned int>(world_size - 1));
    const uint32_t tag_ready = (step_seq << 2) + 1u;
    const uint32_t tag_done = tag_ready + 1u;

    // 1. Quantize-on-push BAR1 posted-write scatter of remote shards.
    if (is_host_buf) {
        p2p_push_rs_scatter_int8_kernel<true><<<scatter_grid, kArThreads, 0, cu_stream>>>(
            host_stage, nullptr, static_cast<const __half*>(local_in_fp16),
            rank, world_size, shard_elems, slot_stride);
    } else {
        p2p_push_rs_scatter_int8_kernel<false><<<scatter_grid, kArThreads, 0, cu_stream>>>(
            host_stage, peer_stage_ptrs, static_cast<const __half*>(local_in_fp16),
            rank, world_size, shard_elems, slot_stride);
    }
    if (cudaGetLastError() != cudaSuccess) return SM75_ERR_CUDA;

    // 2. System release/acquire arrival barrier.
    Sm75Status brc = launch_push_barrier(
        is_host_sig, host_sigs, peer_signal_ptrs, local_signal_ptr, tag_ready, rank, world_size, cu_stream);
    if (brc != SM75_OK) return brc;

    // 3. Fused dequant + balanced FP32 (a+b)+(c+d) local shard reduction -> FP16.
    if (is_host_buf) {
        p2p_push_rs_reduce_int8_kernel<true><<<shard_blocks, kArThreads, 0, cu_stream>>>(
            host_stage, nullptr, static_cast<const __half*>(local_in_fp16),
            static_cast<__half*>(local_shard_out_fp16), rank, world_size, shard_elems, slot_stride);
    } else {
        p2p_push_rs_reduce_int8_kernel<false><<<shard_blocks, kArThreads, 0, cu_stream>>>(
            host_stage, peer_stage_ptrs, static_cast<const __half*>(local_in_fp16),
            static_cast<__half*>(local_shard_out_fp16), rank, world_size, shard_elems, slot_stride);
    }
    if (cudaGetLastError() != cudaSuccess) return SM75_ERR_CUDA;

    // 4. Completion ack barrier before peer_stage_ptrs reuse.
    return launch_push_barrier(
        is_host_sig, host_sigs, peer_signal_ptrs, local_signal_ptr, tag_done, rank, world_size, cu_stream);
}

extern "C" Sm75Status sm75_p2p_push_allgather4_int8_g128(
    void* const*     peer_out_ptrs,
    const void*      local_shard_in_fp16,
    void*            local_out_fp16,
    uint32_t* const* peer_signal_ptrs,
    uint32_t*        local_signal_ptr,
    uint32_t         step_seq,
    int32_t          rank,
    int32_t          world_size,
    int64_t          shard_elems,
    Sm75Stream       stream) {
    if (shard_elems < 0 || (shard_elems & 127LL) != 0LL ||
        world_size <= 0 || world_size > kMaxWorld || rank < 0 || rank >= world_size) {
        return SM75_ERR_INVALID_ARG;
    }
    if (shard_elems == 0) return SM75_OK;
    if (local_shard_in_fp16 == nullptr || local_out_fp16 == nullptr) return SM75_ERR_INVALID_ARG;

    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    if (world_size == 1) {
        if (local_shard_in_fp16 != local_out_fp16) {
            p2p_copy_single_rank_fp16_kernel<<<calc_copy_grid(shard_elems), kArThreads, 0, cu_stream>>>(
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
    bool is_host_buf = true, is_host_sig = true;
    PeerBufPtrs8 host_out{};
    PeerSigPtrs8 host_sigs{};
    const Sm75Status prc = resolve_push_peers(
        peer_out_ptrs, peer_signal_ptrs, world_size, is_host_buf, is_host_sig, host_out, host_sigs);
    if (prc != SM75_OK) return prc;
    // Packed INT8-g128 staging MUST NOT alias expanded FP16 local_out_fp16.
    if (is_host_buf && host_out.p[rank] == local_out_fp16) return SM75_ERR_INVALID_ARG;

    const int64_t slot_stride = packed_slot_stride_bytes(shard_elems);
    const unsigned int shard_blocks = calc_group_grid(shard_elems >> 7, 256LL);
    const dim3 scatter_grid(shard_blocks, static_cast<unsigned int>(world_size - 1));
    const dim3 unpack_grid(shard_blocks, static_cast<unsigned int>(world_size));
    const uint32_t tag_ready = (step_seq << 2) + 3u;
    uint32_t tag_done = tag_ready + 1u;
    if (tag_done == 0u) tag_done = 2u;

    // 1. Quantize-on-push BAR1 posted-write broadcast of local shard to remote peers.
    if (is_host_buf) {
        p2p_push_ag_scatter_int8_kernel<true><<<scatter_grid, kArThreads, 0, cu_stream>>>(
            host_out, nullptr, static_cast<const __half*>(local_shard_in_fp16),
            rank, world_size, shard_elems, slot_stride);
    } else {
        p2p_push_ag_scatter_int8_kernel<false><<<scatter_grid, kArThreads, 0, cu_stream>>>(
            host_out, peer_out_ptrs, static_cast<const __half*>(local_shard_in_fp16),
            rank, world_size, shard_elems, slot_stride);
    }
    if (cudaGetLastError() != cudaSuccess) return SM75_ERR_CUDA;

    // 2. System release/acquire arrival barrier.
    Sm75Status brc = launch_push_barrier(
        is_host_sig, host_sigs, peer_signal_ptrs, local_signal_ptr, tag_ready, rank, world_size, cu_stream);
    if (brc != SM75_OK) return brc;

    // 3. Dequant-on-recv unpack of remote peer shards + lossless copy of own shard -> local_out_fp16.
    if (is_host_buf) {
        p2p_push_ag_unpack_int8_kernel<true><<<unpack_grid, kArThreads, 0, cu_stream>>>(
            host_out, nullptr, static_cast<const __half*>(local_shard_in_fp16),
            static_cast<__half*>(local_out_fp16), rank, world_size, shard_elems, slot_stride);
    } else {
        p2p_push_ag_unpack_int8_kernel<false><<<unpack_grid, kArThreads, 0, cu_stream>>>(
            host_out, peer_out_ptrs, static_cast<const __half*>(local_shard_in_fp16),
            static_cast<__half*>(local_out_fp16), rank, world_size, shard_elems, slot_stride);
    }
    if (cudaGetLastError() != cudaSuccess) return SM75_ERR_CUDA;

    // 4. Completion ack barrier before peer_out_ptrs reuse.
    return launch_push_barrier(
        is_host_sig, host_sigs, peer_signal_ptrs, local_signal_ptr, tag_done, rank, world_size, cu_stream);
}
