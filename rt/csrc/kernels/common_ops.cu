// SPDX-License-Identifier: Apache-2.0
// Pure C-ABI SM75 Common Elementwise, RMSNorm, 3D Interleaved MRoPE, and Argmax kernels.
// ZERO PyTorch / Python deps, strictly LOCAL == 0 B, 100% CUDA Graph capture safe.
//
// Notes:
//   - sm75_rmsnorm_fp16 / sm75_fused_add_rmsnorm_fp16 / sm75_qk_rmsnorm_fp16:
//       When add_unit_offset != 0, applies Qwen/Gemma affine (1.0f + weight[i]).
//   - sm75_interleaved_mrope_3d_fp16:
//       pos_ids_3d: [3, num_tokens] (row 0 = T, row 1 = H, row 2 = W)
//       cos_sin_cache: [max_pos, rotary_dim] interleaved (cos_0, sin_0, cos_1, sin_1, ...)
//       Axis selection per rotary pair j in [0, rotary_dim / 2):
//         H if (j % 3 == 1) && (j < 3 * mrope_sec_h)
//         W if (j % 3 == 2) && (j < 3 * mrope_sec_w)
//         T otherwise
//       Applies NeoX rotation to (x[j], x[j + rotary_dim / 2]) in-place on Q and K.

#include "sm75_aot.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <limits.h>
#include <math.h>
#include <math_constants.h>
#include <stdint.h>

namespace {

constexpr int kNormThreads = 256;
constexpr int kNormWarps = kNormThreads / 32;
constexpr int kQkNormThreads = 128;  // 4 warps = 4 (token, head) rows per block
constexpr int kQkNormWarps = kQkNormThreads / 32;
constexpr int kElemThreads = 256;
constexpr int kRopeThreads = 256;
constexpr int kMaxSmemHalfRot = 256;
constexpr int kArgmaxThreads = 512;  // 16 warps per batch row
constexpr int kArgmaxWarps = kArgmaxThreads / 32;
constexpr int kLseThreads = 256;
constexpr int kLseWarps = kLseThreads / 32;

int32_t g_cached_sm_count[64] = {};

inline int32_t resolve_sm_count_cached(cudaStream_t cu_stream) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) {
        return (g_cached_sm_count[0] > 0) ? g_cached_sm_count[0] : 56;
    }
    const int slot = dev & 63;
    if (g_cached_sm_count[slot] > 0) {
        return g_cached_sm_count[slot];
    }
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(cu_stream, &cap_status) == cudaSuccess &&
        cap_status != cudaStreamCaptureStatusNone) {
        return (g_cached_sm_count[0] > 0) ? g_cached_sm_count[0] : 56;
    }
    int sm_count = 0;
    if (cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess &&
        sm_count > 0) {
        g_cached_sm_count[slot] = sm_count;
        return sm_count;
    }
    return (g_cached_sm_count[0] > 0) ? g_cached_sm_count[0] : 56;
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

__device__ __forceinline__ float warp_reduce_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ float block_reduce_sum_256(float v, float* smem_warps) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    v = warp_reduce_sum(v);
    if (lane == 0) {
        smem_warps[warp] = v;
    }
    __syncthreads();
    float total = 0.0f;
    if (warp == 0) {
        const float wv = (lane < kNormWarps) ? smem_warps[lane] : 0.0f;
        total = warp_reduce_sum(wv);
    }
    return total;
}

// Exact online Log-Sum-Exp pair merge: (m_a, l_a) <- merge((m_a, l_a), (m_b, l_b)).
// Preserves exact IEEE-754 semantics for -Inf, +Inf, and NaN-filtered logits.
__device__ __forceinline__ void online_lse_merge(
    float& m_a, float& l_a, float m_b, float l_b) {
    if (l_b == 0.0f && m_b == -CUDART_INF_F) {
        return;
    }
    if (l_a == 0.0f && m_a == -CUDART_INF_F) {
        m_a = m_b;
        l_a = l_b;
        return;
    }
    if (m_a == CUDART_INF_F || m_b == CUDART_INF_F) {
        if (m_a == CUDART_INF_F && m_b == CUDART_INF_F) {
            l_a += l_b;
        } else if (m_b == CUDART_INF_F) {
            m_a = CUDART_INF_F;
            l_a = l_b;
        }
        return;
    }
    if (m_b > m_a) {
        l_a = l_a * expf(m_a - m_b) + l_b;
        m_a = m_b;
    } else {
        l_a = l_a + l_b * expf(m_b - m_a);
    }
}

__device__ __forceinline__ void warp_reduce_online_lse(float& m, float& l) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float om = __shfl_xor_sync(0xffffffffu, m, off);
        const float ol = __shfl_xor_sync(0xffffffffu, l, off);
        online_lse_merge(m, l, om, ol);
    }
}

__device__ __forceinline__ void block_reduce_online_lse_256(
    float& m, float& l, float* s_warps_m, float* s_warps_l) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    warp_reduce_online_lse(m, l);
    if (lane == 0) {
        s_warps_m[warp] = m;
        s_warps_l[warp] = l;
    }
    __syncthreads();
    if (warp == 0) {
        m = (lane < kLseWarps) ? s_warps_m[lane] : -CUDART_INF_F;
        l = (lane < kLseWarps) ? s_warps_l[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float om = __shfl_xor_sync(0xffffffffu, m, off);
            const float ol = __shfl_xor_sync(0xffffffffu, l, off);
            online_lse_merge(m, l, om, ol);
        }
    }
}

__device__ __forceinline__ void online_lse_accum_u4(
    uint4 raw, float& local_max, float& local_sum) {
    const float2 f0 = __half22float2(u32_to_half2(raw.x));
    const float2 f1 = __half22float2(u32_to_half2(raw.y));
    const float2 f2 = __half22float2(u32_to_half2(raw.z));
    const float2 f3 = __half22float2(u32_to_half2(raw.w));

    float m8 = -CUDART_INF_F;
    if (f0.x > m8) m8 = f0.x;
    if (f0.y > m8) m8 = f0.y;
    if (f1.x > m8) m8 = f1.x;
    if (f1.y > m8) m8 = f1.y;
    if (f2.x > m8) m8 = f2.x;
    if (f2.y > m8) m8 = f2.y;
    if (f3.x > m8) m8 = f3.x;
    if (f3.y > m8) m8 = f3.y;

    if (m8 == -CUDART_INF_F) {
        return;
    }
    if (m8 == CUDART_INF_F) {
        float cnt = 0.0f;
        if (f0.x == CUDART_INF_F) cnt += 1.0f;
        if (f0.y == CUDART_INF_F) cnt += 1.0f;
        if (f1.x == CUDART_INF_F) cnt += 1.0f;
        if (f1.y == CUDART_INF_F) cnt += 1.0f;
        if (f2.x == CUDART_INF_F) cnt += 1.0f;
        if (f2.y == CUDART_INF_F) cnt += 1.0f;
        if (f3.x == CUDART_INF_F) cnt += 1.0f;
        if (f3.y == CUDART_INF_F) cnt += 1.0f;
        online_lse_merge(local_max, local_sum, CUDART_INF_F, cnt);
        return;
    }
    if (local_max == CUDART_INF_F) {
        return;
    }
    if (m8 > local_max) {
        local_sum = (local_sum > 0.0f) ? (local_sum * expf(local_max - m8)) : 0.0f;
        local_max = m8;
    }
    if (f0.x <= local_max) local_sum += expf(f0.x - local_max);
    if (f0.y <= local_max) local_sum += expf(f0.y - local_max);
    if (f1.x <= local_max) local_sum += expf(f1.x - local_max);
    if (f1.y <= local_max) local_sum += expf(f1.y - local_max);
    if (f2.x <= local_max) local_sum += expf(f2.x - local_max);
    if (f2.y <= local_max) local_sum += expf(f2.y - local_max);
    if (f3.x <= local_max) local_sum += expf(f3.x - local_max);
    if (f3.y <= local_max) local_sum += expf(f3.y - local_max);
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

__host__ __forceinline__ bool is_aligned_16(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u;
}

// =========================================================================
// 1. RMSNorm FP16 (single-pass uint4 for H <= 2048, 2-pass uint4 / scalar general)
// =========================================================================
template <bool ADD_UNIT>
__global__ __launch_bounds__(kNormThreads)
void rmsnorm_fp16_vec8_singlepass_kernel(
    const uint4* __restrict__ x,
    const uint4* __restrict__ weight,
    uint4* __restrict__ out,
    int64_t num_tokens,
    int32_t hidden_size,
    float eps) {
    __shared__ float s_warps[kNormWarps];
    __shared__ float s_rrms;

    const int64_t t = static_cast<int64_t>(blockIdx.x);
    if (t >= num_tokens) {
        return;
    }

    const int32_t hidden_vec8 = hidden_size >> 3;
    const int32_t tid = threadIdx.x;
    const bool active = (tid < hidden_vec8);

    float2 p0 = make_float2(0.0f, 0.0f);
    float2 p1 = make_float2(0.0f, 0.0f);
    float2 p2 = make_float2(0.0f, 0.0f);
    float2 p3 = make_float2(0.0f, 0.0f);
    float sq = 0.0f;

    if (active) {
        const uint4 raw = x[t * hidden_vec8 + tid];
        p0 = __half22float2(u32_to_half2(raw.x));
        p1 = __half22float2(u32_to_half2(raw.y));
        p2 = __half22float2(u32_to_half2(raw.z));
        p3 = __half22float2(u32_to_half2(raw.w));
        sq = p0.x * p0.x + p0.y * p0.y +
             p1.x * p1.x + p1.y * p1.y +
             p2.x * p2.x + p2.y * p2.y +
             p3.x * p3.x + p3.y * p3.y;
    }

    const float total_sq = block_reduce_sum_256(sq, s_warps);
    if (tid == 0) {
        s_rrms = rsqrtf(total_sq / static_cast<float>(hidden_size) + eps);
    }
    __syncthreads();

    if (active) {
        const float rrms = s_rrms;
        const uint4 wraw = weight[tid];
        const float2 w0 = __half22float2(u32_to_half2(wraw.x));
        const float2 w1 = __half22float2(u32_to_half2(wraw.y));
        const float2 w2 = __half22float2(u32_to_half2(wraw.z));
        const float2 w3 = __half22float2(u32_to_half2(wraw.w));
        const float off = ADD_UNIT ? 1.0f : 0.0f;

        uint4 res;
        res.x = half2_to_u32(__float22half2_rn(make_float2(
            p0.x * rrms * (off + w0.x), p0.y * rrms * (off + w0.y))));
        res.y = half2_to_u32(__float22half2_rn(make_float2(
            p1.x * rrms * (off + w1.x), p1.y * rrms * (off + w1.y))));
        res.z = half2_to_u32(__float22half2_rn(make_float2(
            p2.x * rrms * (off + w2.x), p2.y * rrms * (off + w2.y))));
        res.w = half2_to_u32(__float22half2_rn(make_float2(
            p3.x * rrms * (off + w3.x), p3.y * rrms * (off + w3.y))));
        out[t * hidden_vec8 + tid] = res;
    }
}

template <bool ADD_UNIT>
__global__ __launch_bounds__(kNormThreads)
void rmsnorm_fp16_vec8_twopass_kernel(
    const uint4* __restrict__ x,
    const uint4* __restrict__ weight,
    uint4* __restrict__ out,
    int64_t num_tokens,
    int32_t hidden_size,
    float eps) {
    __shared__ float s_warps[kNormWarps];
    __shared__ float s_rrms;

    const int64_t t = static_cast<int64_t>(blockIdx.x);
    if (t >= num_tokens) {
        return;
    }

    const int32_t hidden_vec8 = hidden_size >> 3;
    const int32_t tid = threadIdx.x;
    const uint4* x_row = x + t * hidden_vec8;
    uint4* out_row = out + t * hidden_vec8;

    float sq = 0.0f;
    for (int32_t i = tid; i < hidden_vec8; i += kNormThreads) {
        const uint4 raw = x_row[i];
        const float2 p0 = __half22float2(u32_to_half2(raw.x));
        const float2 p1 = __half22float2(u32_to_half2(raw.y));
        const float2 p2 = __half22float2(u32_to_half2(raw.z));
        const float2 p3 = __half22float2(u32_to_half2(raw.w));
        sq += p0.x * p0.x + p0.y * p0.y +
              p1.x * p1.x + p1.y * p1.y +
              p2.x * p2.x + p2.y * p2.y +
              p3.x * p3.x + p3.y * p3.y;
    }

    const float total_sq = block_reduce_sum_256(sq, s_warps);
    if (tid == 0) {
        s_rrms = rsqrtf(total_sq / static_cast<float>(hidden_size) + eps);
    }
    __syncthreads();

    const float rrms = s_rrms;
    const float off = ADD_UNIT ? 1.0f : 0.0f;
    for (int32_t i = tid; i < hidden_vec8; i += kNormThreads) {
        const uint4 raw = x_row[i];
        const uint4 wraw = weight[i];
        const float2 p0 = __half22float2(u32_to_half2(raw.x));
        const float2 p1 = __half22float2(u32_to_half2(raw.y));
        const float2 p2 = __half22float2(u32_to_half2(raw.z));
        const float2 p3 = __half22float2(u32_to_half2(raw.w));
        const float2 w0 = __half22float2(u32_to_half2(wraw.x));
        const float2 w1 = __half22float2(u32_to_half2(wraw.y));
        const float2 w2 = __half22float2(u32_to_half2(wraw.z));
        const float2 w3 = __half22float2(u32_to_half2(wraw.w));

        uint4 res;
        res.x = half2_to_u32(__float22half2_rn(make_float2(
            p0.x * rrms * (off + w0.x), p0.y * rrms * (off + w0.y))));
        res.y = half2_to_u32(__float22half2_rn(make_float2(
            p1.x * rrms * (off + w1.x), p1.y * rrms * (off + w1.y))));
        res.z = half2_to_u32(__float22half2_rn(make_float2(
            p2.x * rrms * (off + w2.x), p2.y * rrms * (off + w2.y))));
        res.w = half2_to_u32(__float22half2_rn(make_float2(
            p3.x * rrms * (off + w3.x), p3.y * rrms * (off + w3.y))));
        out_row[i] = res;
    }
}

template <bool ADD_UNIT>
__global__ __launch_bounds__(kNormThreads)
void rmsnorm_fp16_scalar_kernel(
    const __half* __restrict__ x,
    const __half* __restrict__ weight,
    __half* __restrict__ out,
    int64_t num_tokens,
    int32_t hidden_size,
    float eps) {
    __shared__ float s_warps[kNormWarps];
    __shared__ float s_rrms;

    const int64_t t = static_cast<int64_t>(blockIdx.x);
    if (t >= num_tokens) {
        return;
    }

    const int32_t tid = threadIdx.x;
    const __half* x_row = x + t * hidden_size;
    __half* out_row = out + t * hidden_size;

    float sq = 0.0f;
    for (int32_t i = tid; i < hidden_size; i += kNormThreads) {
        const float v = __half2float(x_row[i]);
        sq += v * v;
    }
    const float total_sq = block_reduce_sum_256(sq, s_warps);
    if (tid == 0) {
        s_rrms = rsqrtf(total_sq / static_cast<float>(hidden_size) + eps);
    }
    __syncthreads();

    const float rrms = s_rrms;
    const float off = ADD_UNIT ? 1.0f : 0.0f;
    for (int32_t i = tid; i < hidden_size; i += kNormThreads) {
        const float v = __half2float(x_row[i]);
        const float w = off + __half2float(weight[i]);
        out_row[i] = __float2half_rn(v * rrms * w);
    }
}

// =========================================================================
// 2. Fused Add + RMSNorm FP16
//    residual_inout += x_inout; x_inout = rmsnorm(residual_inout) * weight
// =========================================================================
template <bool ADD_UNIT>
__global__ __launch_bounds__(kNormThreads)
void fused_add_rmsnorm_fp16_vec8_singlepass_kernel(
    uint4* __restrict__ x_inout,
    uint4* __restrict__ residual_inout,
    const uint4* __restrict__ weight,
    int64_t num_tokens,
    int32_t hidden_size,
    float eps) {
    __shared__ float s_warps[kNormWarps];
    __shared__ float s_rrms;

    const int64_t t = static_cast<int64_t>(blockIdx.x);
    if (t >= num_tokens) {
        return;
    }

    const int32_t hidden_vec8 = hidden_size >> 3;
    const int32_t tid = threadIdx.x;
    const bool active = (tid < hidden_vec8);

    float2 z0 = make_float2(0.0f, 0.0f);
    float2 z1 = make_float2(0.0f, 0.0f);
    float2 z2 = make_float2(0.0f, 0.0f);
    float2 z3 = make_float2(0.0f, 0.0f);
    float sq = 0.0f;

    if (active) {
        const uint4 xraw = x_inout[t * hidden_vec8 + tid];
        const uint4 rraw = residual_inout[t * hidden_vec8 + tid];
        const float2 x0 = __half22float2(u32_to_half2(xraw.x));
        const float2 x1 = __half22float2(u32_to_half2(xraw.y));
        const float2 x2 = __half22float2(u32_to_half2(xraw.z));
        const float2 x3 = __half22float2(u32_to_half2(xraw.w));
        const float2 r0 = __half22float2(u32_to_half2(rraw.x));
        const float2 r1 = __half22float2(u32_to_half2(rraw.y));
        const float2 r2 = __half22float2(u32_to_half2(rraw.z));
        const float2 r3 = __half22float2(u32_to_half2(rraw.w));

        z0 = make_float2(r0.x + x0.x, r0.y + x0.y);
        z1 = make_float2(r1.x + x1.x, r1.y + x1.y);
        z2 = make_float2(r2.x + x2.x, r2.y + x2.y);
        z3 = make_float2(r3.x + x3.x, r3.y + x3.y);

        uint4 rnew;
        rnew.x = half2_to_u32(__float22half2_rn(z0));
        rnew.y = half2_to_u32(__float22half2_rn(z1));
        rnew.z = half2_to_u32(__float22half2_rn(z2));
        rnew.w = half2_to_u32(__float22half2_rn(z3));
        residual_inout[t * hidden_vec8 + tid] = rnew;

        sq = z0.x * z0.x + z0.y * z0.y +
             z1.x * z1.x + z1.y * z1.y +
             z2.x * z2.x + z2.y * z2.y +
             z3.x * z3.x + z3.y * z3.y;
    }

    const float total_sq = block_reduce_sum_256(sq, s_warps);
    if (tid == 0) {
        s_rrms = rsqrtf(total_sq / static_cast<float>(hidden_size) + eps);
    }
    __syncthreads();

    if (active) {
        const float rrms = s_rrms;
        const uint4 wraw = weight[tid];
        const float2 w0 = __half22float2(u32_to_half2(wraw.x));
        const float2 w1 = __half22float2(u32_to_half2(wraw.y));
        const float2 w2 = __half22float2(u32_to_half2(wraw.z));
        const float2 w3 = __half22float2(u32_to_half2(wraw.w));
        const float off = ADD_UNIT ? 1.0f : 0.0f;

        uint4 out_v;
        out_v.x = half2_to_u32(__float22half2_rn(make_float2(
            z0.x * rrms * (off + w0.x), z0.y * rrms * (off + w0.y))));
        out_v.y = half2_to_u32(__float22half2_rn(make_float2(
            z1.x * rrms * (off + w1.x), z1.y * rrms * (off + w1.y))));
        out_v.z = half2_to_u32(__float22half2_rn(make_float2(
            z2.x * rrms * (off + w2.x), z2.y * rrms * (off + w2.y))));
        out_v.w = half2_to_u32(__float22half2_rn(make_float2(
            z3.x * rrms * (off + w3.x), z3.y * rrms * (off + w3.y))));
        x_inout[t * hidden_vec8 + tid] = out_v;
    }
}

template <bool ADD_UNIT>
__global__ __launch_bounds__(kNormThreads)
void fused_add_rmsnorm_fp16_vec8_twopass_kernel(
    uint4* __restrict__ x_inout,
    uint4* __restrict__ residual_inout,
    const uint4* __restrict__ weight,
    int64_t num_tokens,
    int32_t hidden_size,
    float eps) {
    __shared__ float s_warps[kNormWarps];
    __shared__ float s_rrms;

    const int64_t t = static_cast<int64_t>(blockIdx.x);
    if (t >= num_tokens) {
        return;
    }

    const int32_t hidden_vec8 = hidden_size >> 3;
    const int32_t tid = threadIdx.x;
    uint4* x_row = x_inout + t * hidden_vec8;
    uint4* r_row = residual_inout + t * hidden_vec8;

    float sq = 0.0f;
    for (int32_t i = tid; i < hidden_vec8; i += kNormThreads) {
        const uint4 xraw = x_row[i];
        const uint4 rraw = r_row[i];
        const float2 x0 = __half22float2(u32_to_half2(xraw.x));
        const float2 x1 = __half22float2(u32_to_half2(xraw.y));
        const float2 x2 = __half22float2(u32_to_half2(xraw.z));
        const float2 x3 = __half22float2(u32_to_half2(xraw.w));
        const float2 r0 = __half22float2(u32_to_half2(rraw.x));
        const float2 r1 = __half22float2(u32_to_half2(rraw.y));
        const float2 r2 = __half22float2(u32_to_half2(rraw.z));
        const float2 r3 = __half22float2(u32_to_half2(rraw.w));

        const float2 z0 = make_float2(r0.x + x0.x, r0.y + x0.y);
        const float2 z1 = make_float2(r1.x + x1.x, r1.y + x1.y);
        const float2 z2 = make_float2(r2.x + x2.x, r2.y + x2.y);
        const float2 z3 = make_float2(r3.x + x3.x, r3.y + x3.y);

        uint4 rnew;
        rnew.x = half2_to_u32(__float22half2_rn(z0));
        rnew.y = half2_to_u32(__float22half2_rn(z1));
        rnew.z = half2_to_u32(__float22half2_rn(z2));
        rnew.w = half2_to_u32(__float22half2_rn(z3));
        r_row[i] = rnew;

        sq += z0.x * z0.x + z0.y * z0.y +
              z1.x * z1.x + z1.y * z1.y +
              z2.x * z2.x + z2.y * z2.y +
              z3.x * z3.x + z3.y * z3.y;
    }

    const float total_sq = block_reduce_sum_256(sq, s_warps);
    if (tid == 0) {
        s_rrms = rsqrtf(total_sq / static_cast<float>(hidden_size) + eps);
    }
    __syncthreads();

    const float rrms = s_rrms;
    const float off = ADD_UNIT ? 1.0f : 0.0f;
    for (int32_t i = tid; i < hidden_vec8; i += kNormThreads) {
        const uint4 rraw = r_row[i];
        const uint4 wraw = weight[i];
        const float2 z0 = __half22float2(u32_to_half2(rraw.x));
        const float2 z1 = __half22float2(u32_to_half2(rraw.y));
        const float2 z2 = __half22float2(u32_to_half2(rraw.z));
        const float2 z3 = __half22float2(u32_to_half2(rraw.w));
        const float2 w0 = __half22float2(u32_to_half2(wraw.x));
        const float2 w1 = __half22float2(u32_to_half2(wraw.y));
        const float2 w2 = __half22float2(u32_to_half2(wraw.z));
        const float2 w3 = __half22float2(u32_to_half2(wraw.w));

        uint4 out_v;
        out_v.x = half2_to_u32(__float22half2_rn(make_float2(
            z0.x * rrms * (off + w0.x), z0.y * rrms * (off + w0.y))));
        out_v.y = half2_to_u32(__float22half2_rn(make_float2(
            z1.x * rrms * (off + w1.x), z1.y * rrms * (off + w1.y))));
        out_v.z = half2_to_u32(__float22half2_rn(make_float2(
            z2.x * rrms * (off + w2.x), z2.y * rrms * (off + w2.y))));
        out_v.w = half2_to_u32(__float22half2_rn(make_float2(
            z3.x * rrms * (off + w3.x), z3.y * rrms * (off + w3.y))));
        x_row[i] = out_v;
    }
}

template <bool ADD_UNIT>
__global__ __launch_bounds__(kNormThreads)
void fused_add_rmsnorm_fp16_scalar_kernel(
    __half* __restrict__ x_inout,
    __half* __restrict__ residual_inout,
    const __half* __restrict__ weight,
    int64_t num_tokens,
    int32_t hidden_size,
    float eps) {
    __shared__ float s_warps[kNormWarps];
    __shared__ float s_rrms;

    const int64_t t = static_cast<int64_t>(blockIdx.x);
    if (t >= num_tokens) {
        return;
    }

    const int32_t tid = threadIdx.x;
    __half* x_row = x_inout + t * hidden_size;
    __half* r_row = residual_inout + t * hidden_size;

    float sq = 0.0f;
    for (int32_t i = tid; i < hidden_size; i += kNormThreads) {
        const float z = __half2float(r_row[i]) + __half2float(x_row[i]);
        r_row[i] = __float2half_rn(z);
        sq += z * z;
    }

    const float total_sq = block_reduce_sum_256(sq, s_warps);
    if (tid == 0) {
        s_rrms = rsqrtf(total_sq / static_cast<float>(hidden_size) + eps);
    }
    __syncthreads();

    const float rrms = s_rrms;
    const float off = ADD_UNIT ? 1.0f : 0.0f;
    for (int32_t i = tid; i < hidden_size; i += kNormThreads) {
        const float z = __half2float(r_row[i]);
        const float w = off + __half2float(weight[i]);
        x_row[i] = __float2half_rn(z * rrms * w);
    }
}

// =========================================================================
// 3. Per-Head QK RMSNorm FP16 (warp-per-head, 0 B SMEM, 0 B LMEM)
// =========================================================================
template <bool ADD_UNIT>
__global__ __launch_bounds__(kQkNormThreads)
void qk_rmsnorm_fp16_d256_kernel(
    uint4* __restrict__ qk_inout,
    const uint4* __restrict__ weight,
    int64_t total_heads,
    float eps) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t row = static_cast<int64_t>(blockIdx.x) * kQkNormWarps + warp;
    if (row >= total_heads) {
        return;
    }

    const uint4 raw = qk_inout[row * 32 + lane];
    const float2 p0 = __half22float2(u32_to_half2(raw.x));
    const float2 p1 = __half22float2(u32_to_half2(raw.y));
    const float2 p2 = __half22float2(u32_to_half2(raw.z));
    const float2 p3 = __half22float2(u32_to_half2(raw.w));

    float sq = p0.x * p0.x + p0.y * p0.y +
               p1.x * p1.x + p1.y * p1.y +
               p2.x * p2.x + p2.y * p2.y +
               p3.x * p3.x + p3.y * p3.y;
    const float total_sq = warp_reduce_sum(sq);
    const float rrms = rsqrtf(total_sq * (1.0f / 256.0f) + eps);

    const uint4 wraw = weight[lane];
    const float2 w0 = __half22float2(u32_to_half2(wraw.x));
    const float2 w1 = __half22float2(u32_to_half2(wraw.y));
    const float2 w2 = __half22float2(u32_to_half2(wraw.z));
    const float2 w3 = __half22float2(u32_to_half2(wraw.w));
    const float off = ADD_UNIT ? 1.0f : 0.0f;

    uint4 res;
    res.x = half2_to_u32(__float22half2_rn(make_float2(
        p0.x * rrms * (off + w0.x), p0.y * rrms * (off + w0.y))));
    res.y = half2_to_u32(__float22half2_rn(make_float2(
        p1.x * rrms * (off + w1.x), p1.y * rrms * (off + w1.y))));
    res.z = half2_to_u32(__float22half2_rn(make_float2(
        p2.x * rrms * (off + w2.x), p2.y * rrms * (off + w2.y))));
    res.w = half2_to_u32(__float22half2_rn(make_float2(
        p3.x * rrms * (off + w3.x), p3.y * rrms * (off + w3.y))));
    qk_inout[row * 32 + lane] = res;
}

template <bool ADD_UNIT>
__global__ __launch_bounds__(kQkNormThreads)
void qk_rmsnorm_fp16_d128_kernel(
    uint2* __restrict__ qk_inout,
    const uint2* __restrict__ weight,
    int64_t total_heads,
    float eps) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t row = static_cast<int64_t>(blockIdx.x) * kQkNormWarps + warp;
    if (row >= total_heads) {
        return;
    }

    const uint2 raw = qk_inout[row * 32 + lane];
    const float2 p0 = __half22float2(u32_to_half2(raw.x));
    const float2 p1 = __half22float2(u32_to_half2(raw.y));

    const float sq = p0.x * p0.x + p0.y * p0.y + p1.x * p1.x + p1.y * p1.y;
    const float total_sq = warp_reduce_sum(sq);
    const float rrms = rsqrtf(total_sq * (1.0f / 128.0f) + eps);

    const uint2 wraw = weight[lane];
    const float2 w0 = __half22float2(u32_to_half2(wraw.x));
    const float2 w1 = __half22float2(u32_to_half2(wraw.y));
    const float off = ADD_UNIT ? 1.0f : 0.0f;

    uint2 res;
    res.x = half2_to_u32(__float22half2_rn(make_float2(
        p0.x * rrms * (off + w0.x), p0.y * rrms * (off + w0.y))));
    res.y = half2_to_u32(__float22half2_rn(make_float2(
        p1.x * rrms * (off + w1.x), p1.y * rrms * (off + w1.y))));
    qk_inout[row * 32 + lane] = res;
}

template <bool ADD_UNIT>
__global__ __launch_bounds__(kQkNormThreads)
void qk_rmsnorm_fp16_general_kernel(
    __half* __restrict__ qk_inout,
    const __half* __restrict__ weight,
    int64_t total_heads,
    int32_t head_dim,
    float eps) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t row = static_cast<int64_t>(blockIdx.x) * kQkNormWarps + warp;
    if (row >= total_heads) {
        return;
    }

    __half* ptr = qk_inout + row * head_dim;
    float sq = 0.0f;
    for (int32_t d = lane; d < head_dim; d += 32) {
        const float v = __half2float(ptr[d]);
        sq += v * v;
    }
    const float total_sq = warp_reduce_sum(sq);
    const float rrms = rsqrtf(total_sq / static_cast<float>(head_dim) + eps);
    const float off = ADD_UNIT ? 1.0f : 0.0f;

    for (int32_t d = lane; d < head_dim; d += 32) {
        const float v = __half2float(ptr[d]);
        const float w = off + __half2float(weight[d]);
        ptr[d] = __float2half_rn(v * rrms * w);
    }
}

// =========================================================================
// 4. SiLU and Mul FP16: gate_up [T, 2 * inter] -> out [T, inter]
// =========================================================================
__global__ __launch_bounds__(kElemThreads)
void silu_and_mul_fp16_vec8_kernel(
    const uint4* __restrict__ gate_up,
    uint4* __restrict__ out,
    int64_t num_tokens,
    int32_t inter_vec8) {
    const int64_t t = static_cast<int64_t>(blockIdx.x);
    const int32_t v = static_cast<int32_t>(blockIdx.y) * kElemThreads + threadIdx.x;
    if (t >= num_tokens || v >= inter_vec8) {
        return;
    }

    const int64_t row_base = t * 2 * inter_vec8;
    const uint4 graw = gate_up[row_base + v];
    const uint4 uraw = gate_up[row_base + inter_vec8 + v];

    const float2 g0 = __half22float2(u32_to_half2(graw.x));
    const float2 g1 = __half22float2(u32_to_half2(graw.y));
    const float2 g2 = __half22float2(u32_to_half2(graw.z));
    const float2 g3 = __half22float2(u32_to_half2(graw.w));

    const float2 u0 = __half22float2(u32_to_half2(uraw.x));
    const float2 u1 = __half22float2(u32_to_half2(uraw.y));
    const float2 u2 = __half22float2(u32_to_half2(uraw.z));
    const float2 u3 = __half22float2(u32_to_half2(uraw.w));

    uint4 res;
    res.x = half2_to_u32(__float22half2_rn(make_float2(silu_f32(g0.x) * u0.x, silu_f32(g0.y) * u0.y)));
    res.y = half2_to_u32(__float22half2_rn(make_float2(silu_f32(g1.x) * u1.x, silu_f32(g1.y) * u1.y)));
    res.z = half2_to_u32(__float22half2_rn(make_float2(silu_f32(g2.x) * u2.x, silu_f32(g2.y) * u2.y)));
    res.w = half2_to_u32(__float22half2_rn(make_float2(silu_f32(g3.x) * u3.x, silu_f32(g3.y) * u3.y)));
    out[t * inter_vec8 + v] = res;
}

__global__ __launch_bounds__(kElemThreads)
void silu_and_mul_fp16_scalar_kernel(
    const __half* __restrict__ gate_up,
    __half* __restrict__ out,
    int64_t num_tokens,
    int32_t inter_size) {
    const int64_t t = static_cast<int64_t>(blockIdx.x);
    const int32_t i = static_cast<int32_t>(blockIdx.y) * kElemThreads + threadIdx.x;
    if (t >= num_tokens || i >= inter_size) {
        return;
    }

    const int64_t row_base = t * 2 * inter_size;
    const float g = __half2float(gate_up[row_base + i]);
    const float u = __half2float(gate_up[row_base + inter_size + i]);
    out[t * inter_size + i] = __float2half_rn(silu_f32(g) * u);
}

// =========================================================================
// 5. 3D Interleaved MRoPE FP16
// =========================================================================
__global__ __launch_bounds__(kRopeThreads)
void interleaved_mrope_3d_fp16_kernel(
    __half* __restrict__ q_inout,
    __half* __restrict__ k_inout,
    const int32_t* __restrict__ pos_ids_3d,
    const float* __restrict__ cos_sin_cache,
    int64_t num_tokens,
    int32_t num_q_heads,
    int32_t num_k_heads,
    int32_t head_dim,
    int32_t rotary_dim,
    int32_t mrope_sec_h,
    int32_t mrope_sec_w) {
    __shared__ float s_cos[kMaxSmemHalfRot];
    __shared__ float s_sin[kMaxSmemHalfRot];

    const int64_t t = static_cast<int64_t>(blockIdx.x);
    if (t >= num_tokens) {
        return;
    }

    const int32_t tid = threadIdx.x;
    const int32_t half_rot = rotary_dim >> 1;
    const int32_t pos_t = pos_ids_3d[t];
    const int32_t pos_h = pos_ids_3d[num_tokens + t];
    const int32_t pos_w = pos_ids_3d[2 * num_tokens + t];
    const bool use_smem = (half_rot <= kMaxSmemHalfRot);

    if (use_smem) {
        for (int32_t j = tid; j < half_rot; j += kRopeThreads) {
            const int32_t mod3 = j % 3;
            const bool is_h = (mod3 == 1) && (j < 3 * mrope_sec_h);
            const bool is_w = (mod3 == 2) && (j < 3 * mrope_sec_w);
            int32_t pos = is_h ? pos_h : (is_w ? pos_w : pos_t);
            if (pos < 0) {
                pos = 0;
            }
            const int64_t cs_off = static_cast<int64_t>(pos) * rotary_dim + static_cast<int64_t>(j) * 2;
            s_cos[j] = cos_sin_cache[cs_off];
            s_sin[j] = cos_sin_cache[cs_off + 1];
        }
        __syncthreads();
    }

    const int32_t q_work = (q_inout != nullptr && num_q_heads > 0) ? (num_q_heads * half_rot) : 0;
    const int32_t k_work = (k_inout != nullptr && num_k_heads > 0) ? (num_k_heads * half_rot) : 0;
    const int32_t total_work = q_work + k_work;

    for (int32_t idx = tid; idx < total_work; idx += kRopeThreads) {
        const bool is_k = (idx >= q_work);
        const int32_t local = is_k ? (idx - q_work) : idx;
        const int32_t head = local / half_rot;
        const int32_t j = local - head * half_rot;

        float c, s;
        if (use_smem) {
            c = s_cos[j];
            s = s_sin[j];
        } else {
            const int32_t mod3 = j % 3;
            const bool is_h = (mod3 == 1) && (j < 3 * mrope_sec_h);
            const bool is_w = (mod3 == 2) && (j < 3 * mrope_sec_w);
            int32_t pos = is_h ? pos_h : (is_w ? pos_w : pos_t);
            if (pos < 0) {
                pos = 0;
            }
            const int64_t cs_off = static_cast<int64_t>(pos) * rotary_dim + static_cast<int64_t>(j) * 2;
            c = cos_sin_cache[cs_off];
            s = cos_sin_cache[cs_off + 1];
        }

        __half* base = is_k
                           ? (k_inout + (t * num_k_heads + head) * head_dim)
                           : (q_inout + (t * num_q_heads + head) * head_dim);
        const float x1 = __half2float(base[j]);
        const float x2 = __half2float(base[j + half_rot]);
        base[j] = __float2half_rn(x1 * c - x2 * s);
        base[j + half_rot] = __float2half_rn(x2 * c + x1 * s);
    }
}

// =========================================================================
// 6. Block-level Warp-Reduced FP16 Argmax (vocab_size = 248320+)
// =========================================================================
__device__ __forceinline__ void argmax_update(
    float val, int32_t idx, float& best_val, int32_t& best_idx) {
    if (val > best_val || (val == best_val && idx < best_idx)) {
        best_val = val;
        best_idx = idx;
    }
}

__global__ __launch_bounds__(kArgmaxThreads)
void argmax_fp16_vec8_kernel(
    const uint4* __restrict__ logits,
    int32_t* __restrict__ out_ids,
    int32_t batch_size,
    int32_t vocab_vec8) {
    __shared__ float s_val[kArgmaxWarps];
    __shared__ int32_t s_idx[kArgmaxWarps];

    const int32_t b = static_cast<int32_t>(blockIdx.x);
    if (b >= batch_size) {
        return;
    }

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const uint4* row = logits + static_cast<int64_t>(b) * vocab_vec8;

    float best_val = -CUDART_INF_F;
    int32_t best_idx = INT_MAX;

    for (int32_t v = tid; v < vocab_vec8; v += kArgmaxThreads) {
        const uint4 raw = row[v];
        const int32_t base_idx = v << 3;
        const float2 f0 = __half22float2(u32_to_half2(raw.x));
        const float2 f1 = __half22float2(u32_to_half2(raw.y));
        const float2 f2 = __half22float2(u32_to_half2(raw.z));
        const float2 f3 = __half22float2(u32_to_half2(raw.w));

        argmax_update(f0.x, base_idx + 0, best_val, best_idx);
        argmax_update(f0.y, base_idx + 1, best_val, best_idx);
        argmax_update(f1.x, base_idx + 2, best_val, best_idx);
        argmax_update(f1.y, base_idx + 3, best_val, best_idx);
        argmax_update(f2.x, base_idx + 4, best_val, best_idx);
        argmax_update(f2.y, base_idx + 5, best_val, best_idx);
        argmax_update(f3.x, base_idx + 6, best_val, best_idx);
        argmax_update(f3.y, base_idx + 7, best_val, best_idx);
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best_val, off);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, best_idx, off);
        argmax_update(ov, oi, best_val, best_idx);
    }

    if (lane == 0) {
        s_val[warp] = best_val;
        s_idx[warp] = best_idx;
    }
    __syncthreads();

    if (warp == 0) {
        float wv = (lane < kArgmaxWarps) ? s_val[lane] : -CUDART_INF_F;
        int32_t wi = (lane < kArgmaxWarps) ? s_idx[lane] : INT_MAX;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, wv, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, wi, off);
            argmax_update(ov, oi, wv, wi);
        }
        if (lane == 0) {
            out_ids[b] = (wi == INT_MAX) ? 0 : wi;
        }
    }
}

__global__ __launch_bounds__(kArgmaxThreads)
void argmax_fp16_scalar_kernel(
    const __half* __restrict__ logits,
    int32_t* __restrict__ out_ids,
    int32_t batch_size,
    int32_t vocab_size) {
    __shared__ float s_val[kArgmaxWarps];
    __shared__ int32_t s_idx[kArgmaxWarps];

    const int32_t b = static_cast<int32_t>(blockIdx.x);
    if (b >= batch_size) {
        return;
    }

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const __half* row = logits + static_cast<int64_t>(b) * vocab_size;

    float best_val = -CUDART_INF_F;
    int32_t best_idx = INT_MAX;

    for (int32_t i = tid; i < vocab_size; i += kArgmaxThreads) {
        argmax_update(__half2float(row[i]), i, best_val, best_idx);
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best_val, off);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, best_idx, off);
        argmax_update(ov, oi, best_val, best_idx);
    }

    if (lane == 0) {
        s_val[warp] = best_val;
        s_idx[warp] = best_idx;
    }
    __syncthreads();

    if (warp == 0) {
        float wv = (lane < kArgmaxWarps) ? s_val[lane] : -CUDART_INF_F;
        int32_t wi = (lane < kArgmaxWarps) ? s_idx[lane] : INT_MAX;
#pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, wv, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, wi, off);
            argmax_update(ov, oi, wv, wi);
        }
        if (lane == 0) {
            out_ids[b] = (wi == INT_MAX) ? 0 : wi;
        }
    }
}

// =========================================================================
// 7. R1-A.3: Strided Row Scatter FP16 (replaces thousands of D2D memcpys)
//    dst[r, dst_col_offset + c] = src[r, c]
// =========================================================================
__global__ __launch_bounds__(kElemThreads)
void copy_strided_rows_fp16_vec8_kernel(
    const uint4* __restrict__ src,
    uint4* __restrict__ dst,
    int64_t num_rows,
    int32_t row_vec8,
    int32_t dst_stride_vec8,
    int32_t dst_col_off_vec8) {
    const int32_t col_start = static_cast<int32_t>(blockIdx.y) * kElemThreads + threadIdx.x;
    const int32_t col_step = static_cast<int32_t>(gridDim.y) * kElemThreads;
    for (int64_t r = static_cast<int64_t>(blockIdx.x);
         r < num_rows;
         r += static_cast<int64_t>(gridDim.x)) {
        const uint4* s_row = src + r * row_vec8;
        uint4* d_row = dst + r * dst_stride_vec8 + dst_col_off_vec8;
        for (int32_t v = col_start; v < row_vec8; v += col_step) {
            d_row[v] = s_row[v];
        }
    }
}

__global__ __launch_bounds__(kElemThreads)
void copy_strided_rows_fp16_scalar_kernel(
    const __half* __restrict__ src,
    __half* __restrict__ dst,
    int64_t num_rows,
    int32_t row_elems,
    int32_t dst_stride_elems,
    int32_t dst_col_offset) {
    const int32_t col_start = static_cast<int32_t>(blockIdx.y) * kElemThreads + threadIdx.x;
    const int32_t col_step = static_cast<int32_t>(gridDim.y) * kElemThreads;
    for (int64_t r = static_cast<int64_t>(blockIdx.x);
         r < num_rows;
         r += static_cast<int64_t>(gridDim.x)) {
        const __half* s_row = src + r * row_elems;
        __half* d_row = dst + r * dst_stride_elems + dst_col_offset;
        for (int32_t c = col_start; c < row_elems; c += col_step) {
            d_row[c] = s_row[c];
        }
    }
}

// =========================================================================
// 8. R1-A.3 / #2006: Single-Pass Fused Online Vocab Row LSE FP16 (0 B LMEM/STACK)
//    out_max[r]     = max_j logits[r, j]
//    out_sum_exp[r] = sum_j exp(logits[r, j] - out_max[r])
//    Upgraded from 2-pass to 1-pass uint4 online LSE + Split-Vocab for num_rows <= 8 (56-SM T10).
// =========================================================================
constexpr int kLseSplitMaxBatch = 8;
constexpr int kLseSplitMaxTotalSplits = 64;
constexpr int kLseSplitMinVocabVec8 = 1024;  // vocab_local >= 8192

// Static device partial LSE workspace (100% CUDA Graph safe, single-stream serial; 512 B total).
__device__ float g_lse_part_max[kLseSplitMaxTotalSplits];
__device__ float g_lse_part_sum[kLseSplitMaxTotalSplits];

// Split-Vocab Stage 1: single-pass fused online max + sum_exp over segment [seg_start, seg_end).
// SMEM = 64 B, 0 B LMEM, 0 B STACK.
__global__ __launch_bounds__(kLseThreads)
void vocab_row_lse_fp16_split_stage1_kernel(
    const uint4* __restrict__ logits,
    int32_t num_rows,
    int32_t vocab_vec8,
    int32_t num_splits) {
    __shared__ float s_warps_m[kLseWarps];
    __shared__ float s_warps_l[kLseWarps];

    const int32_t split_id = static_cast<int32_t>(blockIdx.x);
    const int32_t r = static_cast<int32_t>(blockIdx.y);
    if (split_id >= num_splits || r >= num_rows) {
        return;
    }

    const int tid = threadIdx.x;
    const int32_t seg_start =
        static_cast<int32_t>((static_cast<int64_t>(split_id) * vocab_vec8) / num_splits);
    const int32_t seg_end =
        static_cast<int32_t>((static_cast<int64_t>(split_id + 1) * vocab_vec8) / num_splits);
    const uint4* row = logits + static_cast<int64_t>(r) * vocab_vec8;

    float local_max = -CUDART_INF_F;
    float local_sum = 0.0f;
    for (int32_t v = seg_start + tid; v < seg_end; v += kLseThreads) {
        online_lse_accum_u4(row[v], local_max, local_sum);
    }

    block_reduce_online_lse_256(local_max, local_sum, s_warps_m, s_warps_l);
    if (tid == 0) {
        const int32_t slot = r * num_splits + split_id;
        g_lse_part_max[slot] = local_max;
        g_lse_part_sum[slot] = local_sum;
    }
}

// Split-Vocab Stage 2: 1-warp-per-row exact online merge of num_splits partial LSE pairs.
// SMEM = 0 B, 0 B LMEM, 0 B STACK.
__global__ __launch_bounds__(32)
void vocab_row_lse_fp16_split_merge_kernel(
    float* __restrict__ out_max,
    float* __restrict__ out_sum_exp,
    int32_t num_rows,
    int32_t num_splits) {
    const int32_t r = static_cast<int32_t>(blockIdx.x);
    if (r >= num_rows) {
        return;
    }

    const int lane = threadIdx.x & 31;
    const int32_t base = r * num_splits;
    float m = -CUDART_INF_F;
    float l = 0.0f;
    for (int32_t s = lane; s < num_splits; s += 32) {
        online_lse_merge(m, l, g_lse_part_max[base + s], g_lse_part_sum[base + s]);
    }
    warp_reduce_online_lse(m, l);
    if (lane == 0) {
        out_max[r] = m;
        out_sum_exp[r] = l;
    }
}

// Single-CTA single-pass fused online LSE (uint4, 1 HBM pass instead of 2).
// SMEM = 64 B, 0 B LMEM, 0 B STACK.
__global__ __launch_bounds__(kLseThreads)
void vocab_row_lse_fp16_vec8_kernel(
    const uint4* __restrict__ logits,
    float* __restrict__ out_max,
    float* __restrict__ out_sum_exp,
    int32_t num_rows,
    int32_t vocab_vec8) {
    __shared__ float s_warps_m[kLseWarps];
    __shared__ float s_warps_l[kLseWarps];

    const int32_t r = static_cast<int32_t>(blockIdx.x);
    if (r >= num_rows) {
        return;
    }

    const int tid = threadIdx.x;
    const uint4* row = logits + static_cast<int64_t>(r) * vocab_vec8;

    float local_max = -CUDART_INF_F;
    float local_sum = 0.0f;
    for (int32_t v = tid; v < vocab_vec8; v += kLseThreads) {
        online_lse_accum_u4(row[v], local_max, local_sum);
    }

    block_reduce_online_lse_256(local_max, local_sum, s_warps_m, s_warps_l);
    if (tid == 0) {
        out_max[r] = local_max;
        out_sum_exp[r] = local_sum;
    }
}

// Single-CTA single-pass fused online LSE scalar fallback (0 B LMEM, 0 B STACK).
__global__ __launch_bounds__(kLseThreads)
void vocab_row_lse_fp16_scalar_kernel(
    const __half* __restrict__ logits,
    float* __restrict__ out_max,
    float* __restrict__ out_sum_exp,
    int32_t num_rows,
    int32_t vocab_local) {
    __shared__ float s_warps_m[kLseWarps];
    __shared__ float s_warps_l[kLseWarps];

    const int32_t r = static_cast<int32_t>(blockIdx.x);
    if (r >= num_rows) {
        return;
    }

    const int tid = threadIdx.x;
    const __half* row = logits + static_cast<int64_t>(r) * vocab_local;

    float local_max = -CUDART_INF_F;
    float local_sum = 0.0f;
    for (int32_t j = tid; j < vocab_local; j += kLseThreads) {
        const float v = __half2float(row[j]);
        if (!(v > -CUDART_INF_F)) {
            continue;  // skips NaN and -Inf (matching original Pass 1/Pass 2 semantics)
        }
        if (v == CUDART_INF_F) {
            online_lse_merge(local_max, local_sum, CUDART_INF_F, 1.0f);
        } else if (local_max < CUDART_INF_F) {
            if (v > local_max) {
                local_sum = (local_sum > 0.0f) ? (local_sum * expf(local_max - v)) : 0.0f;
                local_max = v;
            }
            local_sum += expf(v - local_max);
        }
    }

    block_reduce_online_lse_256(local_max, local_sum, s_warps_m, s_warps_l);
    if (tid == 0) {
        out_max[r] = local_max;
        out_sum_exp[r] = local_sum;
    }
}

template <bool ADD_UNIT>
Sm75Status launch_rmsnorm(
    const void* x, const void* weight, void* out,
    int64_t num_tokens, int32_t hidden_size, float eps, cudaStream_t stream) {
    const unsigned int grid = static_cast<unsigned int>(num_tokens);
    if ((hidden_size % 8) == 0 && is_aligned_16(x) && is_aligned_16(weight) && is_aligned_16(out)) {
        if (hidden_size <= kNormThreads * 8) {
            rmsnorm_fp16_vec8_singlepass_kernel<ADD_UNIT><<<grid, kNormThreads, 0, stream>>>(
                static_cast<const uint4*>(x),
                static_cast<const uint4*>(weight),
                static_cast<uint4*>(out),
                num_tokens,
                hidden_size,
                eps);
        } else {
            rmsnorm_fp16_vec8_twopass_kernel<ADD_UNIT><<<grid, kNormThreads, 0, stream>>>(
                static_cast<const uint4*>(x),
                static_cast<const uint4*>(weight),
                static_cast<uint4*>(out),
                num_tokens,
                hidden_size,
                eps);
        }
    } else {
        rmsnorm_fp16_scalar_kernel<ADD_UNIT><<<grid, kNormThreads, 0, stream>>>(
            static_cast<const __half*>(x),
            static_cast<const __half*>(weight),
            static_cast<__half*>(out),
            num_tokens,
            hidden_size,
            eps);
    }
    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}

template <bool ADD_UNIT>
Sm75Status launch_fused_add_rmsnorm(
    void* x_inout, void* residual_inout, const void* weight,
    int64_t num_tokens, int32_t hidden_size, float eps, cudaStream_t stream) {
    const unsigned int grid = static_cast<unsigned int>(num_tokens);
    if ((hidden_size % 8) == 0 &&
        is_aligned_16(x_inout) && is_aligned_16(residual_inout) && is_aligned_16(weight)) {
        if (hidden_size <= kNormThreads * 8) {
            fused_add_rmsnorm_fp16_vec8_singlepass_kernel<ADD_UNIT><<<grid, kNormThreads, 0, stream>>>(
                static_cast<uint4*>(x_inout),
                static_cast<uint4*>(residual_inout),
                static_cast<const uint4*>(weight),
                num_tokens,
                hidden_size,
                eps);
        } else {
            fused_add_rmsnorm_fp16_vec8_twopass_kernel<ADD_UNIT><<<grid, kNormThreads, 0, stream>>>(
                static_cast<uint4*>(x_inout),
                static_cast<uint4*>(residual_inout),
                static_cast<const uint4*>(weight),
                num_tokens,
                hidden_size,
                eps);
        }
    } else {
        fused_add_rmsnorm_fp16_scalar_kernel<ADD_UNIT><<<grid, kNormThreads, 0, stream>>>(
            static_cast<__half*>(x_inout),
            static_cast<__half*>(residual_inout),
            static_cast<const __half*>(weight),
            num_tokens,
            hidden_size,
            eps);
    }
    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}

template <bool ADD_UNIT>
Sm75Status launch_qk_rmsnorm(
    void* qk_inout, const void* weight, int64_t total_heads,
    int32_t head_dim, float eps, cudaStream_t stream) {
    const unsigned int grid = static_cast<unsigned int>((total_heads + kQkNormWarps - 1) / kQkNormWarps);
    if (head_dim == 256 && is_aligned_16(qk_inout) && is_aligned_16(weight)) {
        qk_rmsnorm_fp16_d256_kernel<ADD_UNIT><<<grid, kQkNormThreads, 0, stream>>>(
            static_cast<uint4*>(qk_inout),
            static_cast<const uint4*>(weight),
            total_heads,
            eps);
    } else if (head_dim == 128 &&
               ((reinterpret_cast<uintptr_t>(qk_inout) & 7u) == 0u) &&
               ((reinterpret_cast<uintptr_t>(weight) & 7u) == 0u)) {
        qk_rmsnorm_fp16_d128_kernel<ADD_UNIT><<<grid, kQkNormThreads, 0, stream>>>(
            static_cast<uint2*>(qk_inout),
            static_cast<const uint2*>(weight),
            total_heads,
            eps);
    } else {
        qk_rmsnorm_fp16_general_kernel<ADD_UNIT><<<grid, kQkNormThreads, 0, stream>>>(
            static_cast<__half*>(qk_inout),
            static_cast<const __half*>(weight),
            total_heads,
            head_dim,
            eps);
    }
    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}

}  // namespace

extern "C" Sm75Status sm75_rmsnorm_fp16(
    const void* x, const void* weight, void* out,
    int64_t num_tokens, int32_t hidden_size, float eps, int32_t add_unit_offset,
    Sm75Stream stream) {
    if (!x || !weight || !out || num_tokens < 0 || hidden_size <= 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (num_tokens == 0) {
        return SM75_OK;
    }
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    if (add_unit_offset) {
        return launch_rmsnorm<true>(x, weight, out, num_tokens, hidden_size, eps, cu_stream);
    }
    return launch_rmsnorm<false>(x, weight, out, num_tokens, hidden_size, eps, cu_stream);
}

extern "C" Sm75Status sm75_fused_add_rmsnorm_fp16(
    void* x_inout, void* residual_inout, const void* weight,
    int64_t num_tokens, int32_t hidden_size, float eps, int32_t add_unit_offset,
    Sm75Stream stream) {
    if (!x_inout || !residual_inout || !weight || num_tokens < 0 || hidden_size <= 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (num_tokens == 0) {
        return SM75_OK;
    }
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    if (add_unit_offset) {
        return launch_fused_add_rmsnorm<true>(
            x_inout, residual_inout, weight, num_tokens, hidden_size, eps, cu_stream);
    }
    return launch_fused_add_rmsnorm<false>(
        x_inout, residual_inout, weight, num_tokens, hidden_size, eps, cu_stream);
}

extern "C" Sm75Status sm75_qk_rmsnorm_fp16(
    void* qk_inout, const void* weight, int64_t num_tokens,
    int32_t num_heads, int32_t head_dim, float eps, int32_t add_unit_offset,
    Sm75Stream stream) {
    if (!qk_inout || !weight || num_tokens < 0 || num_heads <= 0 || head_dim <= 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (num_tokens == 0) {
        return SM75_OK;
    }
    const int64_t total_heads = num_tokens * static_cast<int64_t>(num_heads);
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    if (add_unit_offset) {
        return launch_qk_rmsnorm<true>(qk_inout, weight, total_heads, head_dim, eps, cu_stream);
    }
    return launch_qk_rmsnorm<false>(qk_inout, weight, total_heads, head_dim, eps, cu_stream);
}

extern "C" Sm75Status sm75_silu_and_mul_fp16(
    const void* gate_up, void* out, int64_t num_tokens, int32_t inter_size,
    Sm75Stream stream) {
    if (!gate_up || !out || num_tokens < 0 || inter_size <= 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (num_tokens == 0) {
        return SM75_OK;
    }
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    if ((inter_size % 8) == 0 && is_aligned_16(gate_up) && is_aligned_16(out)) {
        const int32_t inter_vec8 = inter_size >> 3;
        const dim3 grid(static_cast<unsigned int>(num_tokens),
                        static_cast<unsigned int>((inter_vec8 + kElemThreads - 1) / kElemThreads));
        silu_and_mul_fp16_vec8_kernel<<<grid, kElemThreads, 0, cu_stream>>>(
            static_cast<const uint4*>(gate_up),
            static_cast<uint4*>(out),
            num_tokens,
            inter_vec8);
    } else {
        const dim3 grid(static_cast<unsigned int>(num_tokens),
                        static_cast<unsigned int>((inter_size + kElemThreads - 1) / kElemThreads));
        silu_and_mul_fp16_scalar_kernel<<<grid, kElemThreads, 0, cu_stream>>>(
            static_cast<const __half*>(gate_up),
            static_cast<__half*>(out),
            num_tokens,
            inter_size);
    }
    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_interleaved_mrope_3d_fp16(
    void* q_inout, void* k_inout, const int32_t* pos_ids_3d,
    const float* cos_sin_cache,
    int64_t num_tokens, int32_t num_q_heads, int32_t num_k_heads,
    int32_t head_dim, int32_t rotary_dim,
    int32_t mrope_sec_t, int32_t mrope_sec_h, int32_t mrope_sec_w,
    Sm75Stream stream) {
    if (!pos_ids_3d || !cos_sin_cache || num_tokens < 0 ||
        num_q_heads < 0 || num_k_heads < 0 || head_dim <= 0 ||
        rotary_dim <= 0 || (rotary_dim % 2) != 0 || rotary_dim > head_dim ||
        mrope_sec_t < 0 || mrope_sec_h < 0 || mrope_sec_w < 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if ((num_q_heads > 0 && !q_inout) || (num_k_heads > 0 && !k_inout)) {
        return SM75_ERR_INVALID_ARG;
    }
    if (num_tokens == 0 || (num_q_heads == 0 && num_k_heads == 0)) {
        return SM75_OK;
    }

    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    interleaved_mrope_3d_fp16_kernel<<<
        static_cast<unsigned int>(num_tokens), kRopeThreads, 0, cu_stream>>>(
        static_cast<__half*>(q_inout),
        static_cast<__half*>(k_inout),
        pos_ids_3d,
        cos_sin_cache,
        num_tokens,
        num_q_heads,
        num_k_heads,
        head_dim,
        rotary_dim,
        mrope_sec_h,
        mrope_sec_w);
    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_argmax_fp16(
    const void* logits, int32_t* out_ids, int32_t batch_size, int32_t vocab_size,
    Sm75Stream stream) {
    if (!logits || !out_ids || batch_size < 0 || vocab_size <= 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (batch_size == 0) {
        return SM75_OK;
    }

    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    const unsigned int grid = static_cast<unsigned int>(batch_size);
    if ((vocab_size % 8) == 0 && is_aligned_16(logits)) {
        argmax_fp16_vec8_kernel<<<grid, kArgmaxThreads, 0, cu_stream>>>(
            static_cast<const uint4*>(logits),
            out_ids,
            batch_size,
            vocab_size >> 3);
    } else {
        argmax_fp16_scalar_kernel<<<grid, kArgmaxThreads, 0, cu_stream>>>(
            static_cast<const __half*>(logits),
            out_ids,
            batch_size,
            vocab_size);
    }
    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_copy_strided_rows_fp16(
    const void* src,
    void* dst,
    int64_t num_rows,
    int32_t row_elems,
    int32_t dst_stride_elems,
    int32_t dst_col_offset,
    Sm75Stream stream) {
    if (!src || !dst || num_rows < 0 || row_elems < 0 ||
        dst_stride_elems <= 0 || dst_col_offset < 0 ||
        static_cast<int64_t>(dst_col_offset) + static_cast<int64_t>(row_elems) >
            static_cast<int64_t>(dst_stride_elems)) {
        return SM75_ERR_INVALID_ARG;
    }
    if (num_rows == 0 || row_elems == 0) {
        return SM75_OK;
    }

    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    const unsigned int grid_x = static_cast<unsigned int>(
        num_rows > 2147483647LL ? 2147483647LL : num_rows);
    const bool can_vec8 =
        ((row_elems % 8) == 0) &&
        ((dst_stride_elems % 8) == 0) &&
        ((dst_col_offset % 8) == 0) &&
        is_aligned_16(src) &&
        is_aligned_16(dst);

    if (can_vec8) {
        const int32_t row_vec8 = row_elems >> 3;
        const int32_t tiles_y = (row_vec8 + kElemThreads - 1) / kElemThreads;
        const unsigned int grid_y = static_cast<unsigned int>(tiles_y > 65535 ? 65535 : tiles_y);
        const dim3 grid(grid_x, grid_y);
        copy_strided_rows_fp16_vec8_kernel<<<grid, kElemThreads, 0, cu_stream>>>(
            static_cast<const uint4*>(src),
            static_cast<uint4*>(dst),
            num_rows,
            row_vec8,
            dst_stride_elems >> 3,
            dst_col_offset >> 3);
    } else {
        const int32_t tiles_y = (row_elems + kElemThreads - 1) / kElemThreads;
        const unsigned int grid_y = static_cast<unsigned int>(tiles_y > 65535 ? 65535 : tiles_y);
        const dim3 grid(grid_x, grid_y);
        copy_strided_rows_fp16_scalar_kernel<<<grid, kElemThreads, 0, cu_stream>>>(
            static_cast<const __half*>(src),
            static_cast<__half*>(dst),
            num_rows,
            row_elems,
            dst_stride_elems,
            dst_col_offset);
    }
    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_vocab_row_lse_fp16(
    const void* logits,
    float* out_max,
    float* out_sum_exp,
    int32_t num_rows,
    int32_t vocab_local,
    Sm75Stream stream) {
    if (!logits || !out_max || !out_sum_exp || num_rows < 0 || vocab_local <= 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (num_rows == 0) {
        return SM75_OK;
    }

    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    if ((vocab_local % 8) == 0 && is_aligned_16(logits)) {
        const int32_t vocab_vec8 = vocab_local >> 3;
        if (num_rows <= kLseSplitMaxBatch && vocab_vec8 >= kLseSplitMinVocabVec8) {
            const int32_t sm_count = resolve_sm_count_cached(cu_stream);
            int32_t num_splits = (sm_count + num_rows - 1) / num_rows;
            const int32_t max_slot_splits = kLseSplitMaxTotalSplits / num_rows;
            if (num_splits > max_slot_splits) {
                num_splits = max_slot_splits;
            }
            const int32_t max_work_splits = vocab_vec8 / kLseThreads;
            if (num_splits > max_work_splits) {
                num_splits = max_work_splits;
            }
            if (num_splits >= 2) {
                const dim3 stage1_grid(static_cast<unsigned int>(num_splits),
                                       static_cast<unsigned int>(num_rows));
                vocab_row_lse_fp16_split_stage1_kernel<<<
                    stage1_grid, kLseThreads, 0, cu_stream>>>(
                    static_cast<const uint4*>(logits),
                    num_rows,
                    vocab_vec8,
                    num_splits);
                if (cudaGetLastError() != cudaSuccess) {
                    return SM75_ERR_CUDA;
                }
                vocab_row_lse_fp16_split_merge_kernel<<<
                    static_cast<unsigned int>(num_rows), 32, 0, cu_stream>>>(
                    out_max,
                    out_sum_exp,
                    num_rows,
                    num_splits);
                return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
            }
        }
        const unsigned int grid = static_cast<unsigned int>(num_rows);
        vocab_row_lse_fp16_vec8_kernel<<<grid, kLseThreads, 0, cu_stream>>>(
            static_cast<const uint4*>(logits),
            out_max,
            out_sum_exp,
            num_rows,
            vocab_vec8);
    } else {
        const unsigned int grid = static_cast<unsigned int>(num_rows);
        vocab_row_lse_fp16_scalar_kernel<<<grid, kLseThreads, 0, cu_stream>>>(
            static_cast<const __half*>(logits),
            out_max,
            out_sum_exp,
            num_rows,
            vocab_local);
    }
    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}
