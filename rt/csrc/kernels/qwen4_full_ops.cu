// SPDX-License-Identifier: Apache-2.0
// Pure C-ABI SM75 Phase 4 Full-Model Glue Kernels for 40L Qwen4-35B-A3B-NVFP4
// and 64L Qwen3.8-27B-FP8 real-weight inference (ZERO PyTorch / Python deps).
// Guaranteed sm_75 only, strictly LOCAL == 0 B on every kernel, 100% CUDA Graph safe.

#include "sm75_aot.h"

#include <climits>
#include <cmath>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

namespace {

constexpr int kBlock256 = 256;
constexpr int kWarps256 = kBlock256 / 32;
constexpr int kBlock128 = 128;
constexpr int kWarps128 = kBlock128 / 32;
constexpr int kMaxRopeSmemHalf = 256;
constexpr int kMaxLocalExperts = 256;
constexpr int kMaxCachedTopK = 32;

__host__ __forceinline__ bool is_aligned_4(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 3u) == 0u;
}

__host__ __forceinline__ bool is_aligned_8(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 7u) == 0u;
}

__host__ __forceinline__ bool is_aligned_16(const void* ptr) {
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

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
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
        const float wv = (lane < kWarps256) ? smem_warps[lane] : 0.0f;
        total = warp_reduce_sum(wv);
    }
    return total;
}

// 256-thread hierarchical warp-prefix inclusive scan (8 warps x 32 lanes, __shfl_up_sync).
// Uses 32 B SMEM (s_warp_sums[8]), strictly 0 B LMEM / 0 B STACK.
__device__ __forceinline__ uint32_t block_inclusive_scan_u32_256(
    uint32_t val,
    uint32_t* s_warp_sums) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    uint32_t x = val;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t n = __shfl_up_sync(0xffffffffu, x, off);
        if (lane >= off) {
            x += n;
        }
    }
    if (lane == 31) {
        s_warp_sums[warp] = x;
    }
    __syncthreads();

    if (warp == 0) {
        uint32_t w = (lane < kWarps256) ? s_warp_sums[lane] : 0u;
#pragma unroll
        for (int off = 1; off < kWarps256; off <<= 1) {
            const uint32_t n = __shfl_up_sync(0xffffffffu, w, off);
            if (lane >= off) {
                w += n;
            }
        }
        if (lane < kWarps256) {
            s_warp_sums[lane] = w;
        }
    }
    __syncthreads();

    const uint32_t warp_off = (warp > 0) ? s_warp_sums[warp - 1] : 0u;
    return x + warp_off;
}

__device__ __forceinline__ void argmax_update(
    float val, int32_t idx, float& best_val, int32_t& best_idx) {
    if (val > best_val || (val == best_val && idx < best_idx)) {
        best_val = val;
        best_idx = idx;
    }
}

// Pure-register FP64 2^x (zero libdevice calls, strictly LOCAL == 0 B, <1e-14 rel err).
__device__ __forceinline__ double exp2_f64_reg(double x) {
    const double nd = rint(x);
    const int64_t n = static_cast<int64_t>(nd);
    const double f = x - nd;
    const double u = f * 0.693147180559945309417232121458176568;
    double p = 1.0 / 39916800.0;
    p = fma(p, u, 1.0 / 3628800.0);
    p = fma(p, u, 1.0 / 362880.0);
    p = fma(p, u, 1.0 / 40320.0);
    p = fma(p, u, 1.0 / 5040.0);
    p = fma(p, u, 1.0 / 720.0);
    p = fma(p, u, 1.0 / 120.0);
    p = fma(p, u, 1.0 / 24.0);
    p = fma(p, u, 1.0 / 6.0);
    p = fma(p, u, 0.5);
    p = fma(p, u, 1.0);
    p = fma(p, u, 1.0);
    if (n < -1022LL) {
        return 0.0;
    }
    if (n > 1023LL) {
        return CUDART_INF;
    }
    const double scale = __longlong_as_double((n + 1023LL) << 52);
    return p * scale;
}

// Pure-register FP64 3-part Cody-Waite + degree-12/13 Taylor sincos.
// Avoids libdevice Payne-Hanek stack/local spills (strictly LOCAL == 0 B) while
// maintaining <1e-8 accuracy up to pos = 10,000,000.
__device__ __forceinline__ void sincos_f64_reg(double angle, float& out_s, float& out_c) {
    constexpr double kInvPiO2 = 0.636619772367581343075535053490057448;
    const double pio2_1 = __longlong_as_double(0x3ff921fb54400000LL);
    const double pio2_2 = __longlong_as_double(0x3dd0b4611a600000LL);
    const double pio2_3 = __longlong_as_double(0x3ba3198a2e037073LL);

    const double kd = rint(angle * kInvPiO2);
    double r = fma(-kd, pio2_1, angle);
    r = fma(-kd, pio2_2, r);
    r = fma(-kd, pio2_3, r);
    const double r2 = r * r;

    double s = 1.0 / 6227020800.0;
    s = fma(r2, s, -1.0 / 39916800.0);
    s = fma(r2, s, 1.0 / 362880.0);
    s = fma(r2, s, -1.0 / 5040.0);
    s = fma(r2, s, 1.0 / 120.0);
    s = fma(r2, s, -1.0 / 6.0);
    s = fma(r * r2, s, r);

    double c = 1.0 / 479001600.0;
    c = fma(r2, c, -1.0 / 3628800.0);
    c = fma(r2, c, 1.0 / 40320.0);
    c = fma(r2, c, -1.0 / 720.0);
    c = fma(r2, c, 1.0 / 24.0);
    c = fma(r2, c, -0.5);
    c = fma(r2, c, 1.0);

    const int q = static_cast<int>(static_cast<int64_t>(kd) & 3LL);
    double res_s, res_c;
    if (q == 0) {
        res_s = s;
        res_c = c;
    } else if (q == 1) {
        res_s = c;
        res_c = -s;
    } else if (q == 2) {
        res_s = -s;
        res_c = -c;
    } else {
        res_s = -c;
        res_c = s;
    }
    out_s = static_cast<float>(res_s);
    out_c = static_cast<float>(res_c);
}

// Exact IEEE FP8 E4M3FN byte -> FP32 decode (handles zero, subnormal, normal, NaN).
__device__ __forceinline__ float fp8_e4m3fn_to_f32_exact(uint8_t b) {
    const uint32_t s_bit = (static_cast<uint32_t>(b) & 0x80u) << 24;
    const uint32_t exp = (static_cast<uint32_t>(b) >> 3) & 0xfu;
    const uint32_t man = static_cast<uint32_t>(b) & 0x7u;
    if (exp == 0u) {
        const float mag = static_cast<float>(man) * (1.0f / 512.0f);
        return __uint_as_float(__float_as_uint(mag) | s_bit);
    }
    if (exp == 15u && man == 7u) {
        return __uint_as_float(0x7fc00000u);
    }
    return __uint_as_float(s_bit | ((exp + 120u) << 23) | (man << 20));
}

// =========================================================================
// 1. sm75_embedding_lookup_hc_fp16
// =========================================================================
__global__ __launch_bounds__(kBlock256)
void embedding_lookup_hc_vec8_kernel(
    const uint4* __restrict__ embed_table,
    const int32_t* __restrict__ token_ids,
    uint4* __restrict__ out_hc_streams,
    int64_t num_tokens,
    int32_t hidden_vec8,
    int32_t hc_count) {
    const int64_t t = static_cast<int64_t>(blockIdx.x);
    const int32_t v = static_cast<int32_t>(blockIdx.y) * kBlock256 + threadIdx.x;
    if (t >= num_tokens || v >= hidden_vec8) {
        return;
    }
    const int32_t tok_id = token_ids[t];
    uint4 val = make_uint4(0u, 0u, 0u, 0u);
    if (tok_id >= 0) {
        val = embed_table[static_cast<int64_t>(tok_id) * hidden_vec8 + v];
    }
    const int64_t out_base = t * hc_count * hidden_vec8 + v;
    for (int32_t s = 0; s < hc_count; ++s) {
        out_hc_streams[out_base + static_cast<int64_t>(s) * hidden_vec8] = val;
    }
}

__global__ __launch_bounds__(kBlock256)
void embedding_lookup_hc_scalar_kernel(
    const __half* __restrict__ embed_table,
    const int32_t* __restrict__ token_ids,
    __half* __restrict__ out_hc_streams,
    int64_t num_tokens,
    int32_t hidden_size,
    int32_t hc_count) {
    const int64_t t = static_cast<int64_t>(blockIdx.x);
    const int32_t d = static_cast<int32_t>(blockIdx.y) * kBlock256 + threadIdx.x;
    if (t >= num_tokens || d >= hidden_size) {
        return;
    }
    const int32_t tok_id = token_ids[t];
    const __half val = (tok_id >= 0)
                           ? embed_table[static_cast<int64_t>(tok_id) * hidden_size + d]
                           : __float2half_rn(0.0f);
    const int64_t out_base = t * hc_count * hidden_size + d;
    for (int32_t s = 0; s < hc_count; ++s) {
        out_hc_streams[out_base + static_cast<int64_t>(s) * hidden_size] = val;
    }
}

// =========================================================================
// 2. sm75_hc_combine_norm_fp16 (exact ops/hc.py _hc_combine_norm_kernel)
// =========================================================================
__global__ __launch_bounds__(kBlock256)
void hc_combine_norm_half2_kernel(
    const __half2* residual,
    const __half2* __restrict__ block_out,
    const __half* __restrict__ inj_logits,
    const __half2* __restrict__ norm_w,
    __half2* out_res,
    __half2* out_xn,
    int64_t num_tokens,
    int32_t hidden_size,
    int32_t hc_count,
    float eps) {
    __shared__ float s_warps[kWarps256];
    __shared__ float s_inj;
    __shared__ float s_rrms;

    const int64_t t = static_cast<int64_t>(blockIdx.x);
    const int32_t s = static_cast<int32_t>(blockIdx.y);
    if (t >= num_tokens || s >= hc_count) {
        return;
    }

    const int tid = threadIdx.x;
    const int32_t half2_n = hidden_size >> 1;
    const int64_t ts_off = (t * hc_count + s) * half2_n;
    const bool do_combine = (block_out != nullptr);
    const bool do_norm = (out_xn != nullptr && norm_w != nullptr);

    if (tid == 0) {
        if (do_combine) {
            if (inj_logits != nullptr) {
                const float logit = __half2float(inj_logits[t * hc_count + s]);
                s_inj = 2.0f / (1.0f + expf(-logit / static_cast<float>(hc_count)));
            } else {
                s_inj = 1.0f;
            }
        } else {
            s_inj = 0.0f;
        }
    }
    __syncthreads();

    const float inj = s_inj;
    const __half2* res_row = residual + ts_off;
    const __half2* blk_row = do_combine ? (block_out + t * half2_n) : nullptr;
    __half2* out_res_row = (out_res != nullptr) ? (out_res + ts_off) : nullptr;
    const bool write_res_copy = (out_res != nullptr && out_res != residual);

    float sq = 0.0f;
    for (int32_t i = tid; i < half2_n; i += kBlock256) {
        __half2 h_res;
        if (do_combine) {
            const float2 rv = __half22float2(res_row[i]);
            const float2 bv = __half22float2(blk_row[i]);
            h_res = __float22half2_rn(make_float2(rv.x + inj * bv.x, rv.y + inj * bv.y));
            if (out_res_row != nullptr) {
                out_res_row[i] = h_res;
            }
        } else {
            h_res = res_row[i];
            if (write_res_copy) {
                out_res_row[i] = h_res;
            }
        }
        if (do_norm) {
            const float2 hf = __half22float2(h_res);
            sq += hf.x * hf.x + hf.y * hf.y;
        }
    }

    if (!do_norm) {
        return;
    }

    const float total_sq = block_reduce_sum_256(sq, s_warps);
    if (tid == 0) {
        s_rrms = rsqrtf(total_sq / static_cast<float>(hidden_size) + eps);
    }
    __syncthreads();

    const float rrms = s_rrms;
    const __half2* nw_row = norm_w + static_cast<int64_t>(s) * half2_n;
    __half2* out_xn_row = out_xn + ts_off;

    for (int32_t i = tid; i < half2_n; i += kBlock256) {
        __half2 h_res;
        if (out_res_row != nullptr) {
            h_res = out_res_row[i];
        } else if (do_combine) {
            const float2 rv = __half22float2(res_row[i]);
            const float2 bv = __half22float2(blk_row[i]);
            h_res = __float22half2_rn(make_float2(rv.x + inj * bv.x, rv.y + inj * bv.y));
        } else {
            h_res = res_row[i];
        }
        const float2 hf = __half22float2(h_res);
        const float2 wf = __half22float2(nw_row[i]);
        out_xn_row[i] = __float22half2_rn(make_float2(
            hf.x * rrms * (1.0f + wf.x),
            hf.y * rrms * (1.0f + wf.y)));
    }
}

__global__ __launch_bounds__(kBlock256)
void hc_combine_norm_scalar_kernel(
    const __half* residual,
    const __half* __restrict__ block_out,
    const __half* __restrict__ inj_logits,
    const __half* __restrict__ norm_w,
    __half* out_res,
    __half* out_xn,
    int64_t num_tokens,
    int32_t hidden_size,
    int32_t hc_count,
    float eps) {
    __shared__ float s_warps[kWarps256];
    __shared__ float s_inj;
    __shared__ float s_rrms;

    const int64_t t = static_cast<int64_t>(blockIdx.x);
    const int32_t s = static_cast<int32_t>(blockIdx.y);
    if (t >= num_tokens || s >= hc_count) {
        return;
    }

    const int tid = threadIdx.x;
    const int64_t ts_off = (t * hc_count + s) * hidden_size;
    const bool do_combine = (block_out != nullptr);
    const bool do_norm = (out_xn != nullptr && norm_w != nullptr);

    if (tid == 0) {
        if (do_combine) {
            if (inj_logits != nullptr) {
                const float logit = __half2float(inj_logits[t * hc_count + s]);
                s_inj = 2.0f / (1.0f + expf(-logit / static_cast<float>(hc_count)));
            } else {
                s_inj = 1.0f;
            }
        } else {
            s_inj = 0.0f;
        }
    }
    __syncthreads();

    const float inj = s_inj;
    const __half* res_row = residual + ts_off;
    const __half* blk_row = do_combine ? (block_out + t * hidden_size) : nullptr;
    __half* out_res_row = (out_res != nullptr) ? (out_res + ts_off) : nullptr;
    const bool write_res_copy = (out_res != nullptr && out_res != residual);

    float sq = 0.0f;
    for (int32_t d = tid; d < hidden_size; d += kBlock256) {
        __half h_res;
        if (do_combine) {
            const float res_val = __half2float(res_row[d]) + inj * __half2float(blk_row[d]);
            h_res = __float2half_rn(res_val);
            if (out_res_row != nullptr) {
                out_res_row[d] = h_res;
            }
        } else {
            h_res = res_row[d];
            if (write_res_copy) {
                out_res_row[d] = h_res;
            }
        }
        if (do_norm) {
            const float hf = __half2float(h_res);
            sq += hf * hf;
        }
    }

    if (!do_norm) {
        return;
    }

    const float total_sq = block_reduce_sum_256(sq, s_warps);
    if (tid == 0) {
        s_rrms = rsqrtf(total_sq / static_cast<float>(hidden_size) + eps);
    }
    __syncthreads();

    const float rrms = s_rrms;
    const __half* nw_row = norm_w + static_cast<int64_t>(s) * hidden_size;
    __half* out_xn_row = out_xn + ts_off;

    for (int32_t d = tid; d < hidden_size; d += kBlock256) {
        __half h_res;
        if (out_res_row != nullptr) {
            h_res = out_res_row[d];
        } else if (do_combine) {
            h_res = __float2half_rn(__half2float(res_row[d]) + inj * __half2float(blk_row[d]));
        } else {
            h_res = res_row[d];
        }
        const float y = __half2float(h_res) * rrms * (1.0f + __half2float(nw_row[d]));
        out_xn_row[d] = __float2half_rn(y);
    }
}

// =========================================================================
// 3. sm75_hc_silu_div_fp16 (exact ops/hc.py _hc_silu_kernel)
// =========================================================================
__global__ __launch_bounds__(kBlock256)
void hc_silu_div_half2_kernel(
    const __half2* x_in,
    __half2* y_out,
    int64_t total_half2,
    float f_hc) {
    const int64_t stride = static_cast<int64_t>(gridDim.x) * kBlock256;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * kBlock256 + threadIdx.x;
         idx < total_half2;
         idx += stride) {
        const float2 p = __half22float2(x_in[idx]);
        const float vx = p.x / f_hc;
        const float vy = p.y / f_hc;
        y_out[idx] = __float22half2_rn(make_float2(silu_f32(vx), silu_f32(vy)));
    }
}

__global__ __launch_bounds__(kBlock256)
void hc_silu_div_scalar_kernel(
    const __half* x_in,
    __half* y_out,
    int64_t total_elems,
    float f_hc) {
    const int64_t stride = static_cast<int64_t>(gridDim.x) * kBlock256;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * kBlock256 + threadIdx.x;
         idx < total_elems;
         idx += stride) {
        const float v = __half2float(x_in[idx]) / f_hc;
        y_out[idx] = __float2half_rn(silu_f32(v));
    }
}

// =========================================================================
// 4. sm75_hc_gate_mix_fp16 (exact ops/hc.py _hc_gate_mix_kernel)
// =========================================================================
__global__ __launch_bounds__(kBlock256)
void hc_gate_mix_half2_kernel(
    const __half2* __restrict__ xn,
    const __half2* __restrict__ gate,
    __half2* __restrict__ block_out,
    int64_t num_tokens,
    int32_t half2_n,
    int32_t hc_count) {
    const int64_t t = static_cast<int64_t>(blockIdx.x);
    const int32_t i = static_cast<int32_t>(blockIdx.y) * kBlock256 + threadIdx.x;
    if (t >= num_tokens || i >= half2_n) {
        return;
    }

    float acc_x = 0.0f;
    float acc_y = 0.0f;
    const int64_t base = t * hc_count * half2_n + i;
    for (int32_t s = 0; s < hc_count; ++s) {
        const int64_t off = base + static_cast<int64_t>(s) * half2_n;
        const float2 g = __half22float2(gate[off]);
        const float2 x = __half22float2(xn[off]);
        acc_x += sigmoid_f32(g.x) * x.x;
        acc_y += sigmoid_f32(g.y) * x.y;
    }
    const float f_hc = static_cast<float>(hc_count);
    block_out[t * half2_n + i] = __float22half2_rn(make_float2(acc_x / f_hc, acc_y / f_hc));
}

__global__ __launch_bounds__(kBlock256)
void hc_gate_mix_scalar_kernel(
    const __half* __restrict__ xn,
    const __half* __restrict__ gate,
    __half* __restrict__ block_out,
    int64_t num_tokens,
    int32_t hidden_size,
    int32_t hc_count) {
    const int64_t t = static_cast<int64_t>(blockIdx.x);
    const int32_t d = static_cast<int32_t>(blockIdx.y) * kBlock256 + threadIdx.x;
    if (t >= num_tokens || d >= hidden_size) {
        return;
    }

    float acc = 0.0f;
    const int64_t base = t * hc_count * hidden_size + d;
    for (int32_t s = 0; s < hc_count; ++s) {
        const int64_t off = base + static_cast<int64_t>(s) * hidden_size;
        acc += sigmoid_f32(__half2float(gate[off])) * __half2float(xn[off]);
    }
    block_out[t * hidden_size + d] = __float2half_rn(acc / static_cast<float>(hc_count));
}

// =========================================================================
// 5. sm75_ple_gate_fp16 (exact common/ops/ple.py _ple_gate_kernel)
// =========================================================================
__global__ __launch_bounds__(kBlock256)
void ple_gate_half2_kernel(
    const __half2* __restrict__ key,
    const __half2* __restrict__ value,
    const __half2* __restrict__ hidden,
    const __half2* __restrict__ norm_key_w,
    const __half2* __restrict__ norm_query_w,
    const __half2* __restrict__ norm_conv_w,
    __half2* gated_out,
    __half2* __restrict__ conv_in_out,
    int64_t num_tokens,
    int32_t hidden_size,
    int32_t hc_count,
    float eps) {
    __shared__ float s_warps0[kWarps256];
    __shared__ float s_warps1[kWarps256];
    __shared__ float s_rrms_k;
    __shared__ float s_rrms_q;
    __shared__ float s_gate;
    __shared__ float s_rrms_g;

    const int64_t t = static_cast<int64_t>(blockIdx.x);
    const int32_t s = static_cast<int32_t>(blockIdx.y);
    if (t >= num_tokens || s >= hc_count) {
        return;
    }

    const int tid = threadIdx.x;
    const int32_t half2_n = hidden_size >> 1;
    const int64_t ts_off = (t * hc_count + s) * half2_n;
    const int64_t s_off = static_cast<int64_t>(s) * half2_n;
    const int64_t v_off = t * half2_n;

    const __half2* k_row = key + ts_off;
    const __half2* q_row = hidden + ts_off;
    const __half2* v_row = value + v_off;
    const __half2* nk_row = norm_key_w + s_off;
    const __half2* nq_row = norm_query_w + s_off;
    const __half2* nc_row = norm_conv_w + s_off;
    __half2* g_row = gated_out + ts_off;
    __half2* ci_row = conv_in_out + ts_off;

    // Pass 1: rrms_k and rrms_q
    float sq_k = 0.0f;
    float sq_q = 0.0f;
    for (int32_t i = tid; i < half2_n; i += kBlock256) {
        const float2 kv = __half22float2(k_row[i]);
        const float2 qv = __half22float2(q_row[i]);
        sq_k += kv.x * kv.x + kv.y * kv.y;
        sq_q += qv.x * qv.x + qv.y * qv.y;
    }
    const float total_sq_k = block_reduce_sum_256(sq_k, s_warps0);
    const float total_sq_q = block_reduce_sum_256(sq_q, s_warps1);
    if (tid == 0) {
        const float f_h = static_cast<float>(hidden_size);
        s_rrms_k = rsqrtf(total_sq_k / f_h + eps);
        s_rrms_q = rsqrtf(total_sq_q / f_h + eps);
    }
    __syncthreads();

    // Pass 2: normalized dot with exact FP16 intermediate rounding
    const float rrms_k = s_rrms_k;
    const float rrms_q = s_rrms_q;
    float dot = 0.0f;
    for (int32_t i = tid; i < half2_n; i += kBlock256) {
        const float2 kv = __half22float2(k_row[i]);
        const float2 qv = __half22float2(q_row[i]);
        const float2 nkv = __half22float2(nk_row[i]);
        const float2 nqv = __half22float2(nq_row[i]);

        const float2 kn = __half22float2(__float22half2_rn(make_float2(
            kv.x * rrms_k * (1.0f + nkv.x),
            kv.y * rrms_k * (1.0f + nkv.y))));
        const float2 qn = __half22float2(__float22half2_rn(make_float2(
            qv.x * rrms_q * (1.0f + nqv.x),
            qv.y * rrms_q * (1.0f + nqv.y))));
        dot += kn.x * qn.x + kn.y * qn.y;
    }
    const float total_dot = block_reduce_sum_256(dot, s_warps0);
    if (tid == 0) {
        const float d_val = total_dot / sqrtf(static_cast<float>(hidden_size));
        const float sign = (d_val > 0.0f) ? 1.0f : ((d_val < 0.0f) ? -1.0f : 0.0f);
        const float mag = sqrtf(fmaxf(fabsf(d_val), 1e-6f));
        s_gate = sigmoid_f32(sign * mag);
    }
    __syncthreads();

    // Pass 3: gated = half(g * value), store gated_out, compute rrms_g
    const float g = s_gate;
    float sq_g = 0.0f;
    for (int32_t i = tid; i < half2_n; i += kBlock256) {
        const float2 vv = __half22float2(v_row[i]);
        const __half2 gh = __float22half2_rn(make_float2(g * vv.x, g * vv.y));
        g_row[i] = gh;
        const float2 gf = __half22float2(gh);
        sq_g += gf.x * gf.x + gf.y * gf.y;
    }
    const float total_sq_g = block_reduce_sum_256(sq_g, s_warps1);
    if (tid == 0) {
        s_rrms_g = rsqrtf(total_sq_g / static_cast<float>(hidden_size) + eps);
    }
    __syncthreads();

    // Pass 4: conv_in = half(float(gated) * rrms_g * (1 + norm_conv_w))
    const float rrms_g = s_rrms_g;
    for (int32_t i = tid; i < half2_n; i += kBlock256) {
        const float2 gf = __half22float2(g_row[i]);
        const float2 ncv = __half22float2(nc_row[i]);
        ci_row[i] = __float22half2_rn(make_float2(
            gf.x * rrms_g * (1.0f + ncv.x),
            gf.y * rrms_g * (1.0f + ncv.y)));
    }
}

__global__ __launch_bounds__(kBlock256)
void ple_gate_scalar_kernel(
    const __half* __restrict__ key,
    const __half* __restrict__ value,
    const __half* __restrict__ hidden,
    const __half* __restrict__ norm_key_w,
    const __half* __restrict__ norm_query_w,
    const __half* __restrict__ norm_conv_w,
    __half* gated_out,
    __half* __restrict__ conv_in_out,
    int64_t num_tokens,
    int32_t hidden_size,
    int32_t hc_count,
    float eps) {
    __shared__ float s_warps0[kWarps256];
    __shared__ float s_warps1[kWarps256];
    __shared__ float s_rrms_k;
    __shared__ float s_rrms_q;
    __shared__ float s_gate;
    __shared__ float s_rrms_g;

    const int64_t t = static_cast<int64_t>(blockIdx.x);
    const int32_t s = static_cast<int32_t>(blockIdx.y);
    if (t >= num_tokens || s >= hc_count) {
        return;
    }

    const int tid = threadIdx.x;
    const int64_t ts_off = (t * hc_count + s) * hidden_size;
    const int64_t s_off = static_cast<int64_t>(s) * hidden_size;
    const int64_t v_off = t * hidden_size;

    const __half* k_row = key + ts_off;
    const __half* q_row = hidden + ts_off;
    const __half* v_row = value + v_off;
    const __half* nk_row = norm_key_w + s_off;
    const __half* nq_row = norm_query_w + s_off;
    const __half* nc_row = norm_conv_w + s_off;
    __half* g_row = gated_out + ts_off;
    __half* ci_row = conv_in_out + ts_off;

    float sq_k = 0.0f;
    float sq_q = 0.0f;
    for (int32_t d = tid; d < hidden_size; d += kBlock256) {
        const float kv = __half2float(k_row[d]);
        const float qv = __half2float(q_row[d]);
        sq_k += kv * kv;
        sq_q += qv * qv;
    }
    const float total_sq_k = block_reduce_sum_256(sq_k, s_warps0);
    const float total_sq_q = block_reduce_sum_256(sq_q, s_warps1);
    if (tid == 0) {
        const float f_h = static_cast<float>(hidden_size);
        s_rrms_k = rsqrtf(total_sq_k / f_h + eps);
        s_rrms_q = rsqrtf(total_sq_q / f_h + eps);
    }
    __syncthreads();

    const float rrms_k = s_rrms_k;
    const float rrms_q = s_rrms_q;
    float dot = 0.0f;
    for (int32_t d = tid; d < hidden_size; d += kBlock256) {
        const float kn = __half2float(__float2half_rn(
            __half2float(k_row[d]) * rrms_k * (1.0f + __half2float(nk_row[d]))));
        const float qn = __half2float(__float2half_rn(
            __half2float(q_row[d]) * rrms_q * (1.0f + __half2float(nq_row[d]))));
        dot += kn * qn;
    }
    const float total_dot = block_reduce_sum_256(dot, s_warps0);
    if (tid == 0) {
        const float d_val = total_dot / sqrtf(static_cast<float>(hidden_size));
        const float sign = (d_val > 0.0f) ? 1.0f : ((d_val < 0.0f) ? -1.0f : 0.0f);
        const float mag = sqrtf(fmaxf(fabsf(d_val), 1e-6f));
        s_gate = sigmoid_f32(sign * mag);
    }
    __syncthreads();

    const float g = s_gate;
    float sq_g = 0.0f;
    for (int32_t d = tid; d < hidden_size; d += kBlock256) {
        const __half gh = __float2half_rn(g * __half2float(v_row[d]));
        g_row[d] = gh;
        const float gf = __half2float(gh);
        sq_g += gf * gf;
    }
    const float total_sq_g = block_reduce_sum_256(sq_g, s_warps1);
    if (tid == 0) {
        s_rrms_g = rsqrtf(total_sq_g / static_cast<float>(hidden_size) + eps);
    }
    __syncthreads();

    const float rrms_g = s_rrms_g;
    for (int32_t d = tid; d < hidden_size; d += kBlock256) {
        const float gf = __half2float(g_row[d]);
        ci_row[d] = __float2half_rn(gf * rrms_g * (1.0f + __half2float(nc_row[d])));
    }
}

// =========================================================================
// 6. sm75_ple_dilated_conv_add_fp16 (decode + prefill with chunked state)
// =========================================================================
__global__ __launch_bounds__(kBlock256)
void ple_dilated_conv_add_decode_kernel(
    const __half* __restrict__ conv_in,
    const __half* __restrict__ conv_w,
    __half* __restrict__ conv_state,
    const __half* __restrict__ gated_in,
    __half* __restrict__ hidden_inout,
    const int32_t* __restrict__ state_indices,
    int32_t num_seqs,
    int32_t channels,
    int32_t kernel_size,
    int32_t dilation) {
    const int32_t s = static_cast<int32_t>(blockIdx.x);
    const int32_t c = static_cast<int32_t>(blockIdx.y) * kBlock256 + threadIdx.x;
    if (s >= num_seqs || c >= channels) {
        return;
    }

    const int32_t state_len = (kernel_size - 1) * dilation;
    const int32_t sidx = (state_indices != nullptr) ? state_indices[s] : s;
    const bool has_state = (conv_state != nullptr) && (sidx >= 0) && (state_len > 0);
    __half* slot_state = has_state
                             ? (conv_state + static_cast<int64_t>(sidx) * state_len * channels)
                             : nullptr;
    const __half* w_row = conv_w + static_cast<int64_t>(c) * kernel_size;
    const int64_t tok_off = static_cast<int64_t>(s) * channels + c;
    const __half x_cur_h = conv_in[tok_off];

    float acc = 0.0f;
    for (int32_t k = 0; k < kernel_size - 1; ++k) {
        const float tap = has_state
                              ? __half2float(slot_state[static_cast<int64_t>(k * dilation) * channels + c])
                              : 0.0f;
        acc += __half2float(w_row[k]) * tap;
    }
    acc += __half2float(w_row[kernel_size - 1]) * __half2float(x_cur_h);

    if (has_state) {
        for (int32_t slot = 0; slot < state_len - 1; ++slot) {
            slot_state[static_cast<int64_t>(slot) * channels + c] =
                slot_state[static_cast<int64_t>(slot + 1) * channels + c];
        }
        slot_state[static_cast<int64_t>(state_len - 1) * channels + c] = x_cur_h;
    }

    const float silu_c = silu_f32(acc);
    const float updated = __half2float(hidden_inout[tok_off]) + __half2float(gated_in[tok_off]) + silu_c;
    hidden_inout[tok_off] = __float2half_rn(updated);
}

template <int FIXED_K>
__global__ __launch_bounds__(kBlock256)
void ple_dilated_conv_add_prefill_kernel(
    const __half* __restrict__ conv_in,
    const __half* __restrict__ conv_w,
    __half* __restrict__ conv_state,
    const __half* __restrict__ gated_in,
    __half* __restrict__ hidden_inout,
    const int32_t* __restrict__ state_indices,
    const int32_t* __restrict__ cu_seqlens,
    int32_t num_tokens,
    int32_t num_seqs,
    int32_t channels,
    int32_t kernel_size,
    int32_t dilation) {
    const int32_t s = static_cast<int32_t>(blockIdx.x);
    const int32_t c = static_cast<int32_t>(blockIdx.y) * kBlock256 + threadIdx.x;
    if (s >= num_seqs || c >= channels) {
        return;
    }

    const int32_t q_start = (cu_seqlens != nullptr) ? cu_seqlens[s] : 0;
    const int32_t q_end = (cu_seqlens != nullptr) ? cu_seqlens[s + 1] : num_tokens;
    const int32_t seq_len = q_end - q_start;
    if (seq_len <= 0) {
        return;
    }

    const int32_t K = (FIXED_K > 0) ? FIXED_K : kernel_size;
    const int32_t state_len = (K - 1) * dilation;
    const int32_t sidx = (state_indices != nullptr) ? state_indices[s] : s;
    const bool has_state = (conv_state != nullptr) && (sidx >= 0) && (state_len > 0);
    __half* slot_state = has_state
                             ? (conv_state + static_cast<int64_t>(sidx) * state_len * channels)
                             : nullptr;
    const __half* w_row = conv_w + static_cast<int64_t>(c) * K;

    if constexpr (FIXED_K == 4) {
        const float w0 = __half2float(w_row[0]);
        const float w1 = __half2float(w_row[1]);
        const float w2 = __half2float(w_row[2]);
        const float w3 = __half2float(w_row[3]);
        const int32_t d1 = dilation;
        const int32_t d2 = 2 * dilation;

        for (int32_t t_rel = 0; t_rel < seq_len; ++t_rel) {
            const int32_t t_abs = q_start + t_rel;
            const int32_t h0 = t_rel;
            const int32_t h1 = t_rel + d1;
            const int32_t h2 = t_rel + d2;

            float x0 = 0.0f;
            if (h0 < state_len) {
                if (has_state) {
                    x0 = __half2float(slot_state[static_cast<int64_t>(h0) * channels + c]);
                }
            } else {
                x0 = __half2float(conv_in[static_cast<int64_t>(q_start + h0 - state_len) * channels + c]);
            }

            float x1 = 0.0f;
            if (h1 < state_len) {
                if (has_state) {
                    x1 = __half2float(slot_state[static_cast<int64_t>(h1) * channels + c]);
                }
            } else {
                x1 = __half2float(conv_in[static_cast<int64_t>(q_start + h1 - state_len) * channels + c]);
            }

            float x2 = 0.0f;
            if (h2 < state_len) {
                if (has_state) {
                    x2 = __half2float(slot_state[static_cast<int64_t>(h2) * channels + c]);
                }
            } else {
                x2 = __half2float(conv_in[static_cast<int64_t>(q_start + h2 - state_len) * channels + c]);
            }

            const int64_t abs_off = static_cast<int64_t>(t_abs) * channels + c;
            const float x3 = __half2float(conv_in[abs_off]);
            const float acc = w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3;
            const float silu_c = silu_f32(acc);
            const float updated = __half2float(hidden_inout[abs_off]) + __half2float(gated_in[abs_off]) + silu_c;
            hidden_inout[abs_off] = __float2half_rn(updated);
        }
    } else {
        for (int32_t t_rel = 0; t_rel < seq_len; ++t_rel) {
            float acc = 0.0f;
            for (int32_t k = 0; k < K; ++k) {
                const int32_t h = t_rel + k * dilation;
                float tap = 0.0f;
                if (h < state_len) {
                    if (has_state) {
                        tap = __half2float(slot_state[static_cast<int64_t>(h) * channels + c]);
                    }
                } else {
                    const int32_t src_t = q_start + (h - state_len);
                    tap = __half2float(conv_in[static_cast<int64_t>(src_t) * channels + c]);
                }
                acc += __half2float(w_row[k]) * tap;
            }
            const int64_t abs_off = static_cast<int64_t>(q_start + t_rel) * channels + c;
            const float silu_c = silu_f32(acc);
            const float updated = __half2float(hidden_inout[abs_off]) + __half2float(gated_in[abs_off]) + silu_c;
            hidden_inout[abs_off] = __float2half_rn(updated);
        }
    }

    // Update conv_state in-place (ascending slot is RAW-safe because m = slot + seq_len > slot).
    if (has_state) {
        for (int32_t slot = 0; slot < state_len; ++slot) {
            const int32_t m = slot + seq_len;
            __half val;
            if (m < state_len) {
                val = slot_state[static_cast<int64_t>(m) * channels + c];
            } else {
                const int32_t src_t = q_start + (m - state_len);
                val = conv_in[static_cast<int64_t>(src_t) * channels + c];
            }
            slot_state[static_cast<int64_t>(slot) * channels + c] = val;
        }
    }
}

// =========================================================================
// 7. sm75_gdn_split_l2norm_fp16 (split [Q, K, V] + L2 norm on Q and K)
// =========================================================================
__global__ __launch_bounds__(kBlock128)
void gdn_split_l2norm_d128_kernel(
    const uint2* __restrict__ conv_qkv,
    uint2* __restrict__ q_out,
    uint2* __restrict__ k_out,
    uint2* __restrict__ v_out,
    int64_t num_tokens,
    int32_t q_heads,
    int32_t v_heads,
    float eps) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t t = static_cast<int64_t>(blockIdx.x);
    const int32_t total_heads = 2 * q_heads + v_heads;
    const int32_t h_slot = static_cast<int32_t>(blockIdx.y) * kWarps128 + warp;
    if (t >= num_tokens || h_slot >= total_heads) {
        return;
    }

    const int64_t src_row = t * total_heads + h_slot;
    const uint2 raw = conv_qkv[src_row * 32 + lane];

    if (h_slot >= 2 * q_heads) {
        const int32_t vh = h_slot - 2 * q_heads;
        v_out[(t * v_heads + vh) * 32 + lane] = raw;
        return;
    }

    const float2 p0 = __half22float2(u32_to_half2(raw.x));
    const float2 p1 = __half22float2(u32_to_half2(raw.y));
    const float sq = p0.x * p0.x + p0.y * p0.y + p1.x * p1.x + p1.y * p1.y;
    const float inv_norm = rsqrtf(warp_reduce_sum(sq) + eps);

    uint2 res;
    res.x = half2_to_u32(__float22half2_rn(make_float2(p0.x * inv_norm, p0.y * inv_norm)));
    res.y = half2_to_u32(__float22half2_rn(make_float2(p1.x * inv_norm, p1.y * inv_norm)));

    if (h_slot < q_heads) {
        q_out[(t * q_heads + h_slot) * 32 + lane] = res;
    } else {
        const int32_t kh = h_slot - q_heads;
        k_out[(t * q_heads + kh) * 32 + lane] = res;
    }
}

__global__ __launch_bounds__(kBlock128)
void gdn_split_l2norm_general_kernel(
    const __half* __restrict__ conv_qkv,
    __half* __restrict__ q_out,
    __half* __restrict__ k_out,
    __half* __restrict__ v_out,
    int64_t num_tokens,
    int32_t q_heads,
    int32_t v_heads,
    int32_t head_dim,
    float eps) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t t = static_cast<int64_t>(blockIdx.x);
    const int32_t total_heads = 2 * q_heads + v_heads;
    const int32_t h_slot = static_cast<int32_t>(blockIdx.y) * kWarps128 + warp;
    if (t >= num_tokens || h_slot >= total_heads) {
        return;
    }

    const __half* src = conv_qkv + (t * total_heads + h_slot) * head_dim;
    if (h_slot >= 2 * q_heads) {
        const int32_t vh = h_slot - 2 * q_heads;
        __half* dst = v_out + (t * v_heads + vh) * head_dim;
        for (int32_t d = lane; d < head_dim; d += 32) {
            dst[d] = src[d];
        }
        return;
    }

    float sq = 0.0f;
    for (int32_t d = lane; d < head_dim; d += 32) {
        const float v = __half2float(src[d]);
        sq += v * v;
    }
    const float inv_norm = rsqrtf(warp_reduce_sum(sq) + eps);
    __half* dst = (h_slot < q_heads)
                      ? (q_out + (t * q_heads + h_slot) * head_dim)
                      : (k_out + (t * q_heads + (h_slot - q_heads)) * head_dim);
    for (int32_t d = lane; d < head_dim; d += 32) {
        dst[d] = __float2half_rn(__half2float(src[d]) * inv_norm);
    }
}

// =========================================================================
// 8. sm75_gdn_rmsnorm_{silu,sigmoid}_gate_fp16 (plain RMSNorm * w[d] * act(z))
// =========================================================================
template <bool USE_SIGMOID>
__global__ __launch_bounds__(kBlock128)
void gdn_rmsnorm_gate_d128_kernel(
    const uint2* o_in,
    const uint2* __restrict__ z_in,
    const uint2* __restrict__ norm_w,
    uint2* out,
    int64_t total_rows,
    float eps) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t row = static_cast<int64_t>(blockIdx.x) * kWarps128 + warp;
    if (row >= total_rows) {
        return;
    }

    const int64_t idx = row * 32 + lane;
    const uint2 oraw = o_in[idx];
    const float2 o0 = __half22float2(u32_to_half2(oraw.x));
    const float2 o1 = __half22float2(u32_to_half2(oraw.y));

    const float sq = o0.x * o0.x + o0.y * o0.y + o1.x * o1.x + o1.y * o1.y;
    const float rrms = rsqrtf(warp_reduce_sum(sq) * (1.0f / 128.0f) + eps);

    const uint2 zraw = z_in[idx];
    const float2 z0 = __half22float2(u32_to_half2(zraw.x));
    const float2 z1 = __half22float2(u32_to_half2(zraw.y));

    const uint2 wraw = norm_w[lane];
    const float2 w0 = __half22float2(u32_to_half2(wraw.x));
    const float2 w1 = __half22float2(u32_to_half2(wraw.y));

    const float g0x = USE_SIGMOID ? sigmoid_f32(z0.x) : silu_f32(z0.x);
    const float g0y = USE_SIGMOID ? sigmoid_f32(z0.y) : silu_f32(z0.y);
    const float g1x = USE_SIGMOID ? sigmoid_f32(z1.x) : silu_f32(z1.x);
    const float g1y = USE_SIGMOID ? sigmoid_f32(z1.y) : silu_f32(z1.y);

    uint2 res;
    res.x = half2_to_u32(__float22half2_rn(make_float2(
        o0.x * rrms * w0.x * g0x,
        o0.y * rrms * w0.y * g0y)));
    res.y = half2_to_u32(__float22half2_rn(make_float2(
        o1.x * rrms * w1.x * g1x,
        o1.y * rrms * w1.y * g1y)));
    out[idx] = res;
}

template <bool USE_SIGMOID>
__global__ __launch_bounds__(kBlock128)
void gdn_rmsnorm_gate_general_kernel(
    const __half* o_in,
    const __half* __restrict__ z_in,
    const __half* __restrict__ norm_w,
    __half* out,
    int64_t total_rows,
    int32_t head_dim,
    float eps) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t row = static_cast<int64_t>(blockIdx.x) * kWarps128 + warp;
    if (row >= total_rows) {
        return;
    }

    const __half* o_row = o_in + row * head_dim;
    const __half* z_row = z_in + row * head_dim;
    __half* out_row = out + row * head_dim;

    float sq = 0.0f;
    for (int32_t d = lane; d < head_dim; d += 32) {
        const float ov = __half2float(o_row[d]);
        sq += ov * ov;
    }
    const float rrms = rsqrtf(warp_reduce_sum(sq) / static_cast<float>(head_dim) + eps);

    for (int32_t d = lane; d < head_dim; d += 32) {
        const float ov = __half2float(o_row[d]);
        const float wv = __half2float(norm_w[d]);
        const float zv = __half2float(z_row[d]);
        const float gv = USE_SIGMOID ? sigmoid_f32(zv) : silu_f32(zv);
        out_row[d] = __float2half_rn(ov * rrms * wv * gv);
    }
}

// =========================================================================
// 9. sm75_qsa_split_qgate_fp16
// =========================================================================
__global__ __launch_bounds__(kBlock128)
void qsa_split_qgate_vec8_kernel(
    const uint4* __restrict__ q_gate_in,
    uint4* __restrict__ q_out,
    uint4* __restrict__ gate_out,
    int64_t num_tokens,
    int32_t num_heads,
    int32_t head_vec8) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t t = static_cast<int64_t>(blockIdx.x);
    const int32_t h = static_cast<int32_t>(blockIdx.y) * kWarps128 + warp;
    if (t >= num_tokens || h >= num_heads) {
        return;
    }

    const int64_t out_row = (t * num_heads + h) * head_vec8;
    const int64_t in_q = (t * num_heads + h) * 2 * head_vec8;
    const int64_t in_g = in_q + head_vec8;

    for (int32_t i = lane; i < head_vec8; i += 32) {
        q_out[out_row + i] = q_gate_in[in_q + i];
        gate_out[out_row + i] = q_gate_in[in_g + i];
    }
}

__global__ __launch_bounds__(kBlock128)
void qsa_split_qgate_scalar_kernel(
    const __half* __restrict__ q_gate_in,
    __half* __restrict__ q_out,
    __half* __restrict__ gate_out,
    int64_t num_tokens,
    int32_t num_heads,
    int32_t head_dim) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t t = static_cast<int64_t>(blockIdx.x);
    const int32_t h = static_cast<int32_t>(blockIdx.y) * kWarps128 + warp;
    if (t >= num_tokens || h >= num_heads) {
        return;
    }

    const int64_t out_row = (t * num_heads + h) * head_dim;
    const int64_t in_q = (t * num_heads + h) * 2 * head_dim;
    const int64_t in_g = in_q + head_dim;

    for (int32_t d = lane; d < head_dim; d += 32) {
        q_out[out_row + d] = q_gate_in[in_q + d];
        gate_out[out_row + d] = q_gate_in[in_g + d];
    }
}

// =========================================================================
// 10. sm75_qsa_neox_partial_rope_fp16 (zero table, up to 1M+ positions, 0 B LMEM)
// =========================================================================
__global__ __launch_bounds__(kBlock256)
void qsa_neox_partial_rope_fp16_kernel(
    __half* __restrict__ q_inout,
    __half* __restrict__ k_inout,
    const int32_t* __restrict__ positions,
    int64_t num_tokens,
    int32_t num_q_heads,
    int32_t num_k_heads,
    int32_t head_dim,
    int32_t half_r,
    double neg_2_log2_theta_over_rot) {
    __shared__ float s_cos[kMaxRopeSmemHalf];
    __shared__ float s_sin[kMaxRopeSmemHalf];

    const int64_t t = static_cast<int64_t>(blockIdx.x);
    if (t >= num_tokens) {
        return;
    }

    const int tid = threadIdx.x;
    const double pos = static_cast<double>(positions[t]);
    const bool use_smem = (half_r <= kMaxRopeSmemHalf);

    if (use_smem) {
        for (int32_t i = tid; i < half_r; i += kBlock256) {
            const double inv_freq = exp2_f64_reg(static_cast<double>(i) * neg_2_log2_theta_over_rot);
            float sv, cv;
            sincos_f64_reg(pos * inv_freq, sv, cv);
            s_sin[i] = sv;
            s_cos[i] = cv;
        }
        __syncthreads();
    }

    const int32_t q_work = (q_inout != nullptr && num_q_heads > 0) ? (num_q_heads * half_r) : 0;
    const int32_t k_work = (k_inout != nullptr && num_k_heads > 0) ? (num_k_heads * half_r) : 0;
    const int32_t total_work = q_work + k_work;

    for (int32_t idx = tid; idx < total_work; idx += kBlock256) {
        const bool is_k = (idx >= q_work);
        const int32_t local = is_k ? (idx - q_work) : idx;
        const int32_t head = local / half_r;
        const int32_t i = local - head * half_r;

        float c, s;
        if (use_smem) {
            c = s_cos[i];
            s = s_sin[i];
        } else {
            const double inv_freq = exp2_f64_reg(static_cast<double>(i) * neg_2_log2_theta_over_rot);
            sincos_f64_reg(pos * inv_freq, s, c);
        }

        __half* base = is_k
                           ? (k_inout + (t * num_k_heads + head) * head_dim)
                           : (q_inout + (t * num_q_heads + head) * head_dim);
        const float x0 = __half2float(base[i]);
        const float x1 = __half2float(base[i + half_r]);
        base[i] = __float2half_rn(x0 * c - x1 * s);
        base[i + half_r] = __float2half_rn(x1 * c + x0 * s);
    }
}

// =========================================================================
// 11. sm75_moe_align_ep_tokens (single-block 256-thread GPU EP token align)
// =========================================================================
__global__ __launch_bounds__(kBlock256)
void moe_align_ep_tokens_kernel(
    const int32_t* __restrict__ topk_ids,
    uint32_t* __restrict__ sorted_ids,
    uint32_t* __restrict__ expert_ids,
    uint32_t* __restrict__ num_tokens_padded,
    int32_t total_routes,
    int32_t expert_start,
    int32_t num_local_experts,
    int32_t block_size) {
    // SMEM: 1,024 + 1,028 + 32 = 2,084 B (< 4 KiB), 0 B LMEM, 0 B STACK.
    __shared__ uint32_t s_counts[kMaxLocalExperts];
    __shared__ uint32_t s_offsets[kMaxLocalExperts + 1];
    __shared__ uint32_t s_warp_sums[kWarps256];

    const int tid = threadIdx.x;
    if (tid < num_local_experts) {
        s_counts[tid] = 0u;
    }
    __syncthreads();

    // Pass 1: count local expert occurrences
    const int32_t expert_end = expert_start + num_local_experts;
    for (int32_t idx = tid; idx < total_routes; idx += kBlock256) {
        const int32_t eid = topk_ids[idx];
        if (eid >= expert_start && eid < expert_end) {
            atomicAdd(&s_counts[eid - expert_start], 1u);
        }
    }
    __syncthreads();

    // Pass 2: 256-thread hierarchical warp-prefix scan + parallel expert_ids assignment
    const uint32_t u_bs = static_cast<uint32_t>(block_size);
    const uint32_t cnt = (tid < num_local_experts) ? s_counts[tid] : 0u;
    const uint32_t n_blks = (cnt > 0u) ? ((cnt + u_bs - 1u) / u_bs) : 0u;
    const uint32_t blk_end = block_inclusive_scan_u32_256(n_blks, s_warp_sums);
    const uint32_t blk_start = blk_end - n_blks;

    if (tid < num_local_experts) {
        s_offsets[tid] = blk_start * u_bs;
        for (uint32_t blk = blk_start; blk < blk_end; ++blk) {
            expert_ids[blk] = static_cast<uint32_t>(tid);
        }
    }
    if (tid == num_local_experts - 1) {
        const uint32_t total_pad = blk_end * u_bs;
        s_offsets[num_local_experts] = total_pad;
        num_tokens_padded[0] = total_pad;
    }
    __syncthreads();

    const uint32_t total_padded = s_offsets[num_local_experts];
    if (total_padded == 0u) {
        return;
    }

    // Parallel sentinel fill + reset counts as atomic write cursors
    const uint32_t sentinel = static_cast<uint32_t>(total_routes);
    for (uint32_t p = static_cast<uint32_t>(tid); p < total_padded; p += static_cast<uint32_t>(kBlock256)) {
        sorted_ids[p] = sentinel;
    }
    if (tid < num_local_experts) {
        s_counts[tid] = 0u;
    }
    __syncthreads();

    // Pass 3: scatter route indices into aligned expert buckets
    for (int32_t idx = tid; idx < total_routes; idx += kBlock256) {
        const int32_t eid = topk_ids[idx];
        if (eid >= expert_start && eid < expert_end) {
            const int32_t le = eid - expert_start;
            const uint32_t pos = s_offsets[le] + atomicAdd(&s_counts[le], 1u);
            sorted_ids[pos] = static_cast<uint32_t>(idx);
        }
    }
}

// =========================================================================
// 12. sm75_moe_scatter_add_shared_fp16
// =========================================================================
__global__ __launch_bounds__(kBlock256)
void moe_scatter_add_shared_half2_kernel(
    const __half2* __restrict__ moe_w2_out,
    const int32_t* __restrict__ topk_ids,
    const __half2* __restrict__ shared_out,
    const __half* __restrict__ shared_gate_logit,
    __half2* __restrict__ out_hidden,
    int64_t num_tokens,
    int32_t top_k,
    int32_t half2_n,
    int32_t expert_start,
    int32_t num_local_experts) {
    __shared__ uint8_t s_is_local[kMaxCachedTopK];
    __shared__ float s_sg;

    const int64_t t = static_cast<int64_t>(blockIdx.x);
    if (t >= num_tokens) {
        return;
    }

    const int tid = threadIdx.x;
    const int32_t expert_end = expert_start + num_local_experts;
    const bool cache_mask = (top_k <= kMaxCachedTopK);
    if (cache_mask && tid < top_k) {
        const int32_t eid = topk_ids[t * top_k + tid];
        s_is_local[tid] = (eid >= expert_start && eid < expert_end) ? 1u : 0u;
    }
    if (tid == 0) {
        if (shared_out != nullptr) {
            s_sg = (shared_gate_logit != nullptr)
                       ? sigmoid_f32(__half2float(shared_gate_logit[t]))
                       : 1.0f;
        } else {
            s_sg = 0.0f;
        }
    }
    __syncthreads();

    const int32_t i = static_cast<int32_t>(blockIdx.y) * kBlock256 + tid;
    if (i >= half2_n) {
        return;
    }

    float acc_x = 0.0f;
    float acc_y = 0.0f;
    const int64_t tok_route_base = t * top_k;
    for (int32_t r = 0; r < top_k; ++r) {
        bool is_loc;
        if (cache_mask) {
            is_loc = (s_is_local[r] != 0u);
        } else {
            const int32_t eid = topk_ids[tok_route_base + r];
            is_loc = (eid >= expert_start && eid < expert_end);
        }
        if (is_loc) {
            const float2 v = __half22float2(moe_w2_out[(tok_route_base + r) * half2_n + i]);
            acc_x += v.x;
            acc_y += v.y;
        }
    }

    if (shared_out != nullptr) {
        const float sg = s_sg;
        const float2 sv = __half22float2(shared_out[t * half2_n + i]);
        acc_x += sg * sv.x;
        acc_y += sg * sv.y;
    }

    out_hidden[t * half2_n + i] = __float22half2_rn(make_float2(acc_x, acc_y));
}

__global__ __launch_bounds__(kBlock256)
void moe_scatter_add_shared_scalar_kernel(
    const __half* __restrict__ moe_w2_out,
    const int32_t* __restrict__ topk_ids,
    const __half* __restrict__ shared_out,
    const __half* __restrict__ shared_gate_logit,
    __half* __restrict__ out_hidden,
    int64_t num_tokens,
    int32_t top_k,
    int32_t hidden_size,
    int32_t expert_start,
    int32_t num_local_experts) {
    __shared__ uint8_t s_is_local[kMaxCachedTopK];
    __shared__ float s_sg;

    const int64_t t = static_cast<int64_t>(blockIdx.x);
    if (t >= num_tokens) {
        return;
    }

    const int tid = threadIdx.x;
    const int32_t expert_end = expert_start + num_local_experts;
    const bool cache_mask = (top_k <= kMaxCachedTopK);
    if (cache_mask && tid < top_k) {
        const int32_t eid = topk_ids[t * top_k + tid];
        s_is_local[tid] = (eid >= expert_start && eid < expert_end) ? 1u : 0u;
    }
    if (tid == 0) {
        if (shared_out != nullptr) {
            s_sg = (shared_gate_logit != nullptr)
                       ? sigmoid_f32(__half2float(shared_gate_logit[t]))
                       : 1.0f;
        } else {
            s_sg = 0.0f;
        }
    }
    __syncthreads();

    const int32_t d = static_cast<int32_t>(blockIdx.y) * kBlock256 + tid;
    if (d >= hidden_size) {
        return;
    }

    float acc = 0.0f;
    const int64_t tok_route_base = t * top_k;
    for (int32_t r = 0; r < top_k; ++r) {
        bool is_loc;
        if (cache_mask) {
            is_loc = (s_is_local[r] != 0u);
        } else {
            const int32_t eid = topk_ids[tok_route_base + r];
            is_loc = (eid >= expert_start && eid < expert_end);
        }
        if (is_loc) {
            acc += __half2float(moe_w2_out[(tok_route_base + r) * hidden_size + d]);
        }
    }

    if (shared_out != nullptr) {
        acc += s_sg * __half2float(shared_out[t * hidden_size + d]);
    }

    out_hidden[t * hidden_size + d] = __float2half_rn(acc);
}

// =========================================================================
// 13. sm75_argmax_with_val_fp16 (1 block of 256 threads per batch row)
// =========================================================================
__global__ __launch_bounds__(kBlock256)
void argmax_with_val_vec8_kernel(
    const uint4* __restrict__ logits,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_vals,
    int32_t batch_size,
    int32_t vocab_vec8,
    int32_t vocab_offset) {
    __shared__ float s_val[kWarps256];
    __shared__ int32_t s_idx[kWarps256];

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

    for (int32_t v = tid; v < vocab_vec8; v += kBlock256) {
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
        float wv = (lane < kWarps256) ? s_val[lane] : -CUDART_INF_F;
        int32_t wi = (lane < kWarps256) ? s_idx[lane] : INT_MAX;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, wv, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, wi, off);
            argmax_update(ov, oi, wv, wi);
        }
        if (lane == 0) {
            out_ids[b] = vocab_offset + ((wi == INT_MAX) ? 0 : wi);
            out_vals[b] = wv;
        }
    }
}

__global__ __launch_bounds__(kBlock256)
void argmax_with_val_scalar_kernel(
    const __half* __restrict__ logits,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_vals,
    int32_t batch_size,
    int32_t vocab_size,
    int32_t vocab_offset) {
    __shared__ float s_val[kWarps256];
    __shared__ int32_t s_idx[kWarps256];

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

    for (int32_t i = tid; i < vocab_size; i += kBlock256) {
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
        float wv = (lane < kWarps256) ? s_val[lane] : -CUDART_INF_F;
        int32_t wi = (lane < kWarps256) ? s_idx[lane] : INT_MAX;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, wv, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, wi, off);
            argmax_update(ov, oi, wv, wi);
        }
        if (lane == 0) {
            out_ids[b] = vocab_offset + ((wi == INT_MAX) ? 0 : wi);
            out_vals[b] = wv;
        }
    }
}

// =========================================================================
// 14. sm75_fp8_dequant_f16 (exact E4M3FN * block scale_inv -> FP16)
// =========================================================================
template <bool SCALE_IS_BF16>
__global__ __launch_bounds__(kBlock256)
void fp8_dequant_f16_vec4_kernel(
    const uint32_t* __restrict__ src_fp8_u32,
    const void* __restrict__ scale_inv,
    uint2* __restrict__ dst_f16_u2,
    int32_t rows,
    int32_t cols_vec4,
    int32_t block_r,
    int32_t block_c,
    int32_t num_c_blocks) {
    const int32_t r = static_cast<int32_t>(blockIdx.x);
    const int32_t c4 = static_cast<int32_t>(blockIdx.y) * kBlock256 + threadIdx.x;
    if (r >= rows || c4 >= cols_vec4) {
        return;
    }

    const int32_t c = c4 << 2;
    const int64_t sc_idx = static_cast<int64_t>(r / block_r) * num_c_blocks + (c / block_c);
    float sc;
    if constexpr (SCALE_IS_BF16) {
        const uint16_t raw = static_cast<const uint16_t*>(scale_inv)[sc_idx];
        sc = __uint_as_float(static_cast<uint32_t>(raw) << 16);
    } else {
        sc = static_cast<const float*>(scale_inv)[sc_idx];
    }

    const int64_t off = static_cast<int64_t>(r) * cols_vec4 + c4;
    const uint32_t packed = src_fp8_u32[off];
    const float v0 = fp8_e4m3fn_to_f32_exact(static_cast<uint8_t>(packed & 0xffu)) * sc;
    const float v1 = fp8_e4m3fn_to_f32_exact(static_cast<uint8_t>((packed >> 8) & 0xffu)) * sc;
    const float v2 = fp8_e4m3fn_to_f32_exact(static_cast<uint8_t>((packed >> 16) & 0xffu)) * sc;
    const float v3 = fp8_e4m3fn_to_f32_exact(static_cast<uint8_t>((packed >> 24) & 0xffu)) * sc;

    uint2 out;
    out.x = half2_to_u32(__float22half2_rn(make_float2(v0, v1)));
    out.y = half2_to_u32(__float22half2_rn(make_float2(v2, v3)));
    dst_f16_u2[off] = out;
}

template <bool SCALE_IS_BF16>
__global__ __launch_bounds__(kBlock256)
void fp8_dequant_f16_scalar_kernel(
    const uint8_t* __restrict__ src_fp8,
    const void* __restrict__ scale_inv,
    __half* __restrict__ dst_f16,
    int32_t rows,
    int32_t cols,
    int32_t block_r,
    int32_t block_c,
    int32_t num_c_blocks) {
    const int32_t r = static_cast<int32_t>(blockIdx.x);
    const int32_t c = static_cast<int32_t>(blockIdx.y) * kBlock256 + threadIdx.x;
    if (r >= rows || c >= cols) {
        return;
    }

    const int64_t sc_idx = static_cast<int64_t>(r / block_r) * num_c_blocks + (c / block_c);
    float sc;
    if constexpr (SCALE_IS_BF16) {
        const uint16_t raw = static_cast<const uint16_t*>(scale_inv)[sc_idx];
        sc = __uint_as_float(static_cast<uint32_t>(raw) << 16);
    } else {
        sc = static_cast<const float*>(scale_inv)[sc_idx];
    }

    const int64_t off = static_cast<int64_t>(r) * cols + c;
    const float v = fp8_e4m3fn_to_f32_exact(src_fp8[off]) * sc;
    dst_f16[off] = __float2half_rn(v);
}

// =========================================================================
// 15. Wave 1.5: Compact Multi-CTA EP MoE Align, Gather, SiLU*Mul & Scatter
// =========================================================================
__global__ __launch_bounds__(kBlock256)
void moe_align_ep_compact_single_cta_kernel(
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    uint32_t* __restrict__ sorted_ids,
    uint32_t* __restrict__ expert_ids,
    uint32_t* __restrict__ num_tokens_padded,
    uint32_t* __restrict__ num_local_routes,
    int32_t* __restrict__ token_compact_slots,
    int32_t* __restrict__ compact_src_tokens,
    float* __restrict__ compact_weights,
    int32_t total_routes,
    int32_t top_k,
    int32_t expert_start,
    int32_t num_local_experts,
    int32_t block_size,
    uint32_t eff_cap) {
    // SMEM: 1,024 + 1,028 + 1,028 + 32 + 32 = 3,144 B (< 4 KiB), 0 B LMEM, 0 B STACK.
    __shared__ uint32_t s_counts[kMaxLocalExperts];
    __shared__ uint32_t s_pad_off[kMaxLocalExperts + 1];
    __shared__ uint32_t s_cmp_off[kMaxLocalExperts + 1];
    __shared__ uint32_t s_warp_sums_a[kWarps256];
    __shared__ uint32_t s_warp_sums_b[kWarps256];

    const int tid = threadIdx.x;
    if (tid < num_local_experts) {
        s_counts[tid] = 0u;
    }
    __syncthreads();

    const int32_t expert_end = expert_start + num_local_experts;
    for (int32_t idx = tid; idx < total_routes; idx += kBlock256) {
        const int32_t eid = topk_ids[idx];
        if (eid >= expert_start && eid < expert_end) {
            atomicAdd(&s_counts[eid - expert_start], 1u);
        }
    }
    __syncthreads();

    // Pass 2: 256-thread hierarchical warp-prefix scans (exact capped compact + block-padded).
    const uint32_t raw_cnt = (tid < num_local_experts) ? s_counts[tid] : 0u;
    const uint32_t raw_inc = block_inclusive_scan_u32_256(raw_cnt, s_warp_sums_a);
    const uint32_t raw_exc = raw_inc - raw_cnt;
    const uint32_t cmp_start = (raw_exc < eff_cap) ? raw_exc : eff_cap;
    const uint32_t cmp_end = (raw_inc < eff_cap) ? raw_inc : eff_cap;
    const uint32_t cap_cnt = cmp_end - cmp_start;

    const uint32_t u_bs = static_cast<uint32_t>(block_size);
    const uint32_t n_blks = (cap_cnt > 0u) ? ((cap_cnt + u_bs - 1u) / u_bs) : 0u;
    const uint32_t blk_end = block_inclusive_scan_u32_256(n_blks, s_warp_sums_b);
    const uint32_t blk_start = blk_end - n_blks;
    const uint32_t pad_start = blk_start * u_bs;
    const uint32_t pad_end = blk_end * u_bs;

    if (tid < num_local_experts) {
        s_pad_off[tid] = pad_start;
        s_cmp_off[tid] = cmp_start;
        for (uint32_t blk = blk_start; blk < blk_end; ++blk) {
            expert_ids[blk] = static_cast<uint32_t>(tid);
        }
        // Fill tail padding slots with sentinel = eff_cap and reset s_counts as write cursors.
        for (uint32_t p = pad_start + cap_cnt; p < pad_end; ++p) {
            sorted_ids[p] = eff_cap;
        }
        s_counts[tid] = 0u;
    }
    if (tid == num_local_experts - 1) {
        s_pad_off[num_local_experts] = pad_end;
        s_cmp_off[num_local_experts] = cmp_end;
        num_tokens_padded[0] = pad_end;
        num_local_routes[0] = cmp_end;
    }
    __syncthreads();

    for (int32_t idx = tid; idx < total_routes; idx += kBlock256) {
        const int32_t eid = topk_ids[idx];
        if (eid >= expert_start && eid < expert_end) {
            const int32_t le = eid - expert_start;
            const uint32_t local_rank = atomicAdd(&s_counts[le], 1u);
            const uint32_t cmp_base = s_cmp_off[le];
            const uint32_t cap_c = s_cmp_off[le + 1] - cmp_base;
            if (local_rank < cap_c) {
                const uint32_t cid = cmp_base + local_rank;
                sorted_ids[s_pad_off[le] + local_rank] = cid;
                token_compact_slots[idx] = static_cast<int32_t>(cid);
                if (compact_src_tokens != nullptr) {
                    compact_src_tokens[cid] = idx / top_k;
                }
                if (compact_weights != nullptr) {
                    compact_weights[cid] = (topk_weights != nullptr) ? topk_weights[idx] : 1.0f;
                }
            } else {
                token_compact_slots[idx] = -1;
            }
        } else {
            token_compact_slots[idx] = -1;
        }
    }
}

// Multi-CTA Stage 1: private SMEM histogram per CTA -> 1 global atomic per expert per CTA.
__global__ __launch_bounds__(kBlock256)
void moe_align_ep_compact_hist_kernel(
    const int32_t* __restrict__ topk_ids,
    uint32_t* __restrict__ ws_counts,
    int32_t total_routes,
    int32_t expert_start,
    int32_t num_local_experts) {
    __shared__ uint32_t s_counts[kMaxLocalExperts];

    const int tid = threadIdx.x;
    if (tid < num_local_experts) {
        s_counts[tid] = 0u;
    }
    __syncthreads();

    const int32_t expert_end = expert_start + num_local_experts;
    const int32_t start = static_cast<int32_t>(blockIdx.x) * kBlock256 + tid;
    const int32_t stride = static_cast<int32_t>(gridDim.x) * kBlock256;
    for (int32_t idx = start; idx < total_routes; idx += stride) {
        const int32_t eid = topk_ids[idx];
        if (eid >= expert_start && eid < expert_end) {
            atomicAdd(&s_counts[eid - expert_start], 1u);
        }
    }
    __syncthreads();

    if (tid < num_local_experts) {
        const uint32_t c = s_counts[tid];
        if (c > 0u) {
            atomicAdd(&ws_counts[tid], c);
        }
    }
}

// Multi-CTA Stage 2: 256-thread warp-prefix scans, expert_ids, tail sentinel fills, reset ws_counts.
__global__ __launch_bounds__(kBlock256)
void moe_align_ep_compact_prefix_kernel(
    uint32_t* __restrict__ ws_counts,
    uint32_t* __restrict__ ws_pad_off,
    uint32_t* __restrict__ ws_cmp_off,
    uint32_t* __restrict__ sorted_ids,
    uint32_t* __restrict__ expert_ids,
    uint32_t* __restrict__ num_tokens_padded,
    uint32_t* __restrict__ num_local_routes,
    int32_t num_local_experts,
    int32_t block_size,
    uint32_t eff_cap) {
    // SMEM: 32 + 32 = 64 B (< 4 KiB), 0 B LMEM, 0 B STACK.
    __shared__ uint32_t s_warp_sums_a[kWarps256];
    __shared__ uint32_t s_warp_sums_b[kWarps256];

    const int tid = threadIdx.x;
    uint32_t raw_cnt = 0u;
    if (tid < num_local_experts) {
        raw_cnt = ws_counts[tid];
        ws_counts[tid] = 0u;
    }

    const uint32_t raw_inc = block_inclusive_scan_u32_256(raw_cnt, s_warp_sums_a);
    const uint32_t raw_exc = raw_inc - raw_cnt;
    const uint32_t cmp_start = (raw_exc < eff_cap) ? raw_exc : eff_cap;
    const uint32_t cmp_end = (raw_inc < eff_cap) ? raw_inc : eff_cap;
    const uint32_t cap_cnt = cmp_end - cmp_start;

    const uint32_t u_bs = static_cast<uint32_t>(block_size);
    const uint32_t n_blks = (cap_cnt > 0u) ? ((cap_cnt + u_bs - 1u) / u_bs) : 0u;
    const uint32_t blk_end = block_inclusive_scan_u32_256(n_blks, s_warp_sums_b);
    const uint32_t blk_start = blk_end - n_blks;
    const uint32_t pad_start = blk_start * u_bs;
    const uint32_t pad_end = blk_end * u_bs;

    if (tid < num_local_experts) {
        ws_pad_off[tid] = pad_start;
        ws_cmp_off[tid] = cmp_start;
        for (uint32_t blk = blk_start; blk < blk_end; ++blk) {
            expert_ids[blk] = static_cast<uint32_t>(tid);
        }
        for (uint32_t p = pad_start + cap_cnt; p < pad_end; ++p) {
            sorted_ids[p] = eff_cap;
        }
    }
    if (tid == num_local_experts - 1) {
        num_tokens_padded[0] = pad_end;
        num_local_routes[0] = cmp_end;
    }
}

// Multi-CTA Stage 3: parallel scatter into compact expert-aligned buckets.
__global__ __launch_bounds__(kBlock256)
void moe_align_ep_compact_scatter_kernel(
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    uint32_t* __restrict__ ws_cursors,
    const uint32_t* __restrict__ ws_pad_off,
    const uint32_t* __restrict__ ws_cmp_off,
    const uint32_t* __restrict__ num_local_routes,
    uint32_t* __restrict__ sorted_ids,
    int32_t* __restrict__ token_compact_slots,
    int32_t* __restrict__ compact_src_tokens,
    float* __restrict__ compact_weights,
    int32_t total_routes,
    int32_t top_k,
    int32_t expert_start,
    int32_t num_local_experts) {
    __shared__ uint32_t s_pad_off[kMaxLocalExperts];
    __shared__ uint32_t s_cmp_off[kMaxLocalExperts + 1];

    const int tid = threadIdx.x;
    if (tid < num_local_experts) {
        s_pad_off[tid] = ws_pad_off[tid];
        s_cmp_off[tid] = ws_cmp_off[tid];
    }
    if (tid == 0) {
        s_cmp_off[num_local_experts] = num_local_routes[0];
    }
    __syncthreads();

    const int32_t expert_end = expert_start + num_local_experts;
    const int32_t start = static_cast<int32_t>(blockIdx.x) * kBlock256 + tid;
    const int32_t stride = static_cast<int32_t>(gridDim.x) * kBlock256;
    for (int32_t idx = start; idx < total_routes; idx += stride) {
        const int32_t eid = topk_ids[idx];
        if (eid >= expert_start && eid < expert_end) {
            const int32_t le = eid - expert_start;
            const uint32_t local_rank = atomicAdd(&ws_cursors[le], 1u);
            const uint32_t cmp_start = s_cmp_off[le];
            const uint32_t cap_cnt = s_cmp_off[le + 1] - cmp_start;
            if (local_rank < cap_cnt) {
                const uint32_t cid = cmp_start + local_rank;
                sorted_ids[s_pad_off[le] + local_rank] = cid;
                token_compact_slots[idx] = static_cast<int32_t>(cid);
                if (compact_src_tokens != nullptr) {
                    compact_src_tokens[cid] = idx / top_k;
                }
                if (compact_weights != nullptr) {
                    compact_weights[cid] = (topk_weights != nullptr) ? topk_weights[idx] : 1.0f;
                }
            } else {
                token_compact_slots[idx] = -1;
            }
        } else {
            token_compact_slots[idx] = -1;
        }
    }
}

__global__ __launch_bounds__(kBlock256)
void moe_gather_compact_vec8_kernel(
    const uint4* __restrict__ x_in,
    const int32_t* __restrict__ compact_src_tokens,
    const uint32_t* __restrict__ num_local_routes,
    uint4* __restrict__ a_compact_out,
    int32_t compact_cap,
    int32_t hidden_vec8) {
    const uint32_t cid = static_cast<uint32_t>(blockIdx.x);
    if (cid >= static_cast<uint32_t>(compact_cap) || cid >= num_local_routes[0]) {
        return;
    }
    const int32_t v = static_cast<int32_t>(blockIdx.y) * kBlock256 + threadIdx.x;
    if (v >= hidden_vec8) {
        return;
    }
    const int32_t src_tok = compact_src_tokens[cid];
    uint4 val = make_uint4(0u, 0u, 0u, 0u);
    if (src_tok >= 0) {
        val = x_in[static_cast<int64_t>(src_tok) * hidden_vec8 + v];
    }
    a_compact_out[static_cast<int64_t>(cid) * hidden_vec8 + v] = val;
}

__global__ __launch_bounds__(kBlock256)
void moe_gather_compact_scalar_kernel(
    const __half* __restrict__ x_in,
    const int32_t* __restrict__ compact_src_tokens,
    const uint32_t* __restrict__ num_local_routes,
    __half* __restrict__ a_compact_out,
    int32_t compact_cap,
    int32_t hidden_size) {
    const uint32_t cid = static_cast<uint32_t>(blockIdx.x);
    if (cid >= static_cast<uint32_t>(compact_cap) || cid >= num_local_routes[0]) {
        return;
    }
    const int32_t d = static_cast<int32_t>(blockIdx.y) * kBlock256 + threadIdx.x;
    if (d >= hidden_size) {
        return;
    }
    const int32_t src_tok = compact_src_tokens[cid];
    a_compact_out[static_cast<int64_t>(cid) * hidden_size + d] =
        (src_tok >= 0) ? x_in[static_cast<int64_t>(src_tok) * hidden_size + d]
                       : __float2half_rn(0.0f);
}

__global__ __launch_bounds__(kBlock256)
void silu_and_mul_compact_vec8_kernel(
    const uint4* __restrict__ gate_up,
    uint4* __restrict__ out,
    const uint32_t* __restrict__ num_local_routes,
    int32_t compact_cap,
    int32_t inter_vec8) {
    const uint32_t cid = static_cast<uint32_t>(blockIdx.x);
    if (cid >= static_cast<uint32_t>(compact_cap) || cid >= num_local_routes[0]) {
        return;
    }
    const int32_t v = static_cast<int32_t>(blockIdx.y) * kBlock256 + threadIdx.x;
    if (v >= inter_vec8) {
        return;
    }
    const int64_t row_base = static_cast<int64_t>(cid) * 2 * inter_vec8;
    const uint4 g = gate_up[row_base + v];
    const uint4 u = gate_up[row_base + inter_vec8 + v];

    const float2 g0 = __half22float2(u32_to_half2(g.x));
    const float2 u0 = __half22float2(u32_to_half2(u.x));
    const float2 g1 = __half22float2(u32_to_half2(g.y));
    const float2 u1 = __half22float2(u32_to_half2(u.y));
    const float2 g2 = __half22float2(u32_to_half2(g.z));
    const float2 u2 = __half22float2(u32_to_half2(u.z));
    const float2 g3 = __half22float2(u32_to_half2(g.w));
    const float2 u3 = __half22float2(u32_to_half2(u.w));

    uint4 res;
    res.x = half2_to_u32(__float22half2_rn(make_float2(silu_f32(g0.x) * u0.x, silu_f32(g0.y) * u0.y)));
    res.y = half2_to_u32(__float22half2_rn(make_float2(silu_f32(g1.x) * u1.x, silu_f32(g1.y) * u1.y)));
    res.z = half2_to_u32(__float22half2_rn(make_float2(silu_f32(g2.x) * u2.x, silu_f32(g2.y) * u2.y)));
    res.w = half2_to_u32(__float22half2_rn(make_float2(silu_f32(g3.x) * u3.x, silu_f32(g3.y) * u3.y)));
    out[static_cast<int64_t>(cid) * inter_vec8 + v] = res;
}

__global__ __launch_bounds__(kBlock256)
void silu_and_mul_compact_scalar_kernel(
    const __half* __restrict__ gate_up,
    __half* __restrict__ out,
    const uint32_t* __restrict__ num_local_routes,
    int32_t compact_cap,
    int32_t inter_size) {
    const uint32_t cid = static_cast<uint32_t>(blockIdx.x);
    if (cid >= static_cast<uint32_t>(compact_cap) || cid >= num_local_routes[0]) {
        return;
    }
    const int32_t d = static_cast<int32_t>(blockIdx.y) * kBlock256 + threadIdx.x;
    if (d >= inter_size) {
        return;
    }
    const int64_t row_base = static_cast<int64_t>(cid) * 2 * inter_size;
    const float g = __half2float(gate_up[row_base + d]);
    const float u = __half2float(gate_up[row_base + inter_size + d]);
    out[static_cast<int64_t>(cid) * inter_size + d] = __float2half_rn(silu_f32(g) * u);
}

__global__ __launch_bounds__(kBlock256)
void moe_scatter_add_compact_half2_kernel(
    const __half2* __restrict__ moe_w2_compact,
    const int32_t* __restrict__ token_compact_slots,
    const __half2* __restrict__ shared_out,
    const __half* __restrict__ shared_gate_logit,
    __half2* __restrict__ out_hidden,
    int64_t num_tokens,
    int32_t top_k,
    int32_t half2_n) {
    __shared__ int32_t s_cids[kMaxCachedTopK];
    __shared__ float s_sg;

    const int64_t t = static_cast<int64_t>(blockIdx.x);
    if (t >= num_tokens) {
        return;
    }

    const int tid = threadIdx.x;
    const bool cache_cids = (top_k <= kMaxCachedTopK);
    if (cache_cids && tid < top_k) {
        s_cids[tid] = token_compact_slots[t * top_k + tid];
    }
    if (tid == 0) {
        if (shared_out != nullptr) {
            s_sg = (shared_gate_logit != nullptr)
                       ? sigmoid_f32(__half2float(shared_gate_logit[t]))
                       : 1.0f;
        } else {
            s_sg = 0.0f;
        }
    }
    __syncthreads();

    const int32_t i = static_cast<int32_t>(blockIdx.y) * kBlock256 + tid;
    if (i >= half2_n) {
        return;
    }

    float acc_x = 0.0f;
    float acc_y = 0.0f;
    const int64_t tok_route_base = t * top_k;
    for (int32_t r = 0; r < top_k; ++r) {
        const int32_t cid = cache_cids ? s_cids[r] : token_compact_slots[tok_route_base + r];
        if (cid >= 0) {
            const float2 v = __half22float2(moe_w2_compact[static_cast<int64_t>(cid) * half2_n + i]);
            acc_x += v.x;
            acc_y += v.y;
        }
    }
    if (shared_out != nullptr) {
        const float sg = s_sg;
        const float2 sv = __half22float2(shared_out[t * half2_n + i]);
        acc_x += sg * sv.x;
        acc_y += sg * sv.y;
    }
    out_hidden[t * half2_n + i] = __float22half2_rn(make_float2(acc_x, acc_y));
}

__global__ __launch_bounds__(kBlock256)
void moe_scatter_add_compact_scalar_kernel(
    const __half* __restrict__ moe_w2_compact,
    const int32_t* __restrict__ token_compact_slots,
    const __half* __restrict__ shared_out,
    const __half* __restrict__ shared_gate_logit,
    __half* __restrict__ out_hidden,
    int64_t num_tokens,
    int32_t top_k,
    int32_t hidden_size) {
    __shared__ int32_t s_cids[kMaxCachedTopK];
    __shared__ float s_sg;

    const int64_t t = static_cast<int64_t>(blockIdx.x);
    if (t >= num_tokens) {
        return;
    }

    const int tid = threadIdx.x;
    const bool cache_cids = (top_k <= kMaxCachedTopK);
    if (cache_cids && tid < top_k) {
        s_cids[tid] = token_compact_slots[t * top_k + tid];
    }
    if (tid == 0) {
        if (shared_out != nullptr) {
            s_sg = (shared_gate_logit != nullptr)
                       ? sigmoid_f32(__half2float(shared_gate_logit[t]))
                       : 1.0f;
        } else {
            s_sg = 0.0f;
        }
    }
    __syncthreads();

    const int32_t d = static_cast<int32_t>(blockIdx.y) * kBlock256 + tid;
    if (d >= hidden_size) {
        return;
    }

    float acc = 0.0f;
    const int64_t tok_route_base = t * top_k;
    for (int32_t r = 0; r < top_k; ++r) {
        const int32_t cid = cache_cids ? s_cids[r] : token_compact_slots[tok_route_base + r];
        if (cid >= 0) {
            acc += __half2float(moe_w2_compact[static_cast<int64_t>(cid) * hidden_size + d]);
        }
    }
    if (shared_out != nullptr) {
        acc += s_sg * __half2float(shared_out[t * hidden_size + d]);
    }
    out_hidden[t * hidden_size + d] = __float2half_rn(acc);
}

// =========================================================================
// 16. Wave 2.3: Warp-Specialized FP16 Decode GEMV (C[M,N] = A[M,K] @ B[N,K]^T)
//     Guaranteed strictly LOCAL == 0 B using named scalar accumulators.
// =========================================================================
__device__ __forceinline__ float dot_u4_fp16(uint4 a, uint4 b) {
    const float2 a0 = __half22float2(u32_to_half2(a.x));
    const float2 b0 = __half22float2(u32_to_half2(b.x));
    const float2 a1 = __half22float2(u32_to_half2(a.y));
    const float2 b1 = __half22float2(u32_to_half2(b.y));
    const float2 a2 = __half22float2(u32_to_half2(a.z));
    const float2 b2 = __half22float2(u32_to_half2(b.z));
    const float2 a3 = __half22float2(u32_to_half2(a.w));
    const float2 b3 = __half22float2(u32_to_half2(b.w));
    float s = a0.x * b0.x;
    s = fmaf(a0.y, b0.y, s);
    s = fmaf(a1.x, b1.x, s);
    s = fmaf(a1.y, b1.y, s);
    s = fmaf(a2.x, b2.x, s);
    s = fmaf(a2.y, b2.y, s);
    s = fmaf(a3.x, b3.x, s);
    s = fmaf(a3.y, b3.y, s);
    return s;
}

// Mode 1: 4 warps/CTA (1 warp per output row), streaming uint4 (e.g. K=2048 GDN/QSA/lm_head).
template <int BM>
__global__ __launch_bounds__(kBlock128)
void fp16_gemv_nt_warp_row_vec8_kernel(
    const uint4* __restrict__ a,
    const uint4* __restrict__ b,
    __half* __restrict__ c,
    int32_t m_chunk,
    int32_t n,
    int32_t k_vec8) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int32_t row = static_cast<int32_t>(blockIdx.x) * kWarps128 + warp;
    if (row >= n) {
        return;
    }

    const uint4* b_row = b + static_cast<int64_t>(row) * k_vec8;
    const uint4* a0 = a;
    const uint4* a1 = (BM >= 2 && m_chunk > 1) ? (a + static_cast<int64_t>(1) * k_vec8) : a;
    const uint4* a2 = (BM >= 4 && m_chunk > 2) ? (a + static_cast<int64_t>(2) * k_vec8) : a;
    const uint4* a3 = (BM >= 4 && m_chunk > 3) ? (a + static_cast<int64_t>(3) * k_vec8) : a;
    const uint4* a4 = (BM >= 8 && m_chunk > 4) ? (a + static_cast<int64_t>(4) * k_vec8) : a;
    const uint4* a5 = (BM >= 8 && m_chunk > 5) ? (a + static_cast<int64_t>(5) * k_vec8) : a;
    const uint4* a6 = (BM >= 8 && m_chunk > 6) ? (a + static_cast<int64_t>(6) * k_vec8) : a;
    const uint4* a7 = (BM >= 8 && m_chunk > 7) ? (a + static_cast<int64_t>(7) * k_vec8) : a;

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;

    for (int32_t kv = lane; kv < k_vec8; kv += 32) {
        const uint4 bv = __ldg(b_row + kv);
        s0 += dot_u4_fp16(__ldg(a0 + kv), bv);
        if constexpr (BM >= 2) {
            s1 += dot_u4_fp16(__ldg(a1 + kv), bv);
        }
        if constexpr (BM >= 4) {
            s2 += dot_u4_fp16(__ldg(a2 + kv), bv);
            s3 += dot_u4_fp16(__ldg(a3 + kv), bv);
        }
        if constexpr (BM >= 8) {
            s4 += dot_u4_fp16(__ldg(a4 + kv), bv);
            s5 += dot_u4_fp16(__ldg(a5 + kv), bv);
            s6 += dot_u4_fp16(__ldg(a6 + kv), bv);
            s7 += dot_u4_fp16(__ldg(a7 + kv), bv);
        }
    }

    s0 = warp_reduce_sum(s0);
    if constexpr (BM >= 2) {
        s1 = warp_reduce_sum(s1);
    }
    if constexpr (BM >= 4) {
        s2 = warp_reduce_sum(s2);
        s3 = warp_reduce_sum(s3);
    }
    if constexpr (BM >= 8) {
        s4 = warp_reduce_sum(s4);
        s5 = warp_reduce_sum(s5);
        s6 = warp_reduce_sum(s6);
        s7 = warp_reduce_sum(s7);
    }

    if (lane == 0) {
        c[static_cast<int64_t>(0) * n + row] = __float2half_rn(s0);
        if constexpr (BM >= 2) {
            if (m_chunk > 1) c[static_cast<int64_t>(1) * n + row] = __float2half_rn(s1);
        }
        if constexpr (BM >= 4) {
            if (m_chunk > 2) c[static_cast<int64_t>(2) * n + row] = __float2half_rn(s2);
            if (m_chunk > 3) c[static_cast<int64_t>(3) * n + row] = __float2half_rn(s3);
        }
        if constexpr (BM >= 8) {
            if (m_chunk > 4) c[static_cast<int64_t>(4) * n + row] = __float2half_rn(s4);
            if (m_chunk > 5) c[static_cast<int64_t>(5) * n + row] = __float2half_rn(s5);
            if (m_chunk > 6) c[static_cast<int64_t>(6) * n + row] = __float2half_rn(s6);
            if (m_chunk > 7) c[static_cast<int64_t>(7) * n + row] = __float2half_rn(s7);
        }
    }
}

// Mode 2: SMEM-cached A, 4 warps/CTA (1 warp per row), for small K <= 512 (e.g. HC up N=8192, K=256).
template <int BM>
__global__ __launch_bounds__(kBlock128)
void fp16_gemv_nt_smem_a_vec8_kernel(
    const uint4* __restrict__ a,
    const uint4* __restrict__ b,
    __half* __restrict__ c,
    int32_t m_chunk,
    int32_t n,
    int32_t k_vec8) {
    // k_vec8 <= 64 (K <= 512) -> BM * 64 * 16 B <= 8 KiB.
    __shared__ uint4 s_a[BM * 64];

    const int tid = threadIdx.x;
    const int total_a = m_chunk * k_vec8;
    for (int i = tid; i < total_a; i += kBlock128) {
        s_a[i] = a[i];
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int32_t row = static_cast<int32_t>(blockIdx.x) * kWarps128 + warp;
    if (row >= n) {
        return;
    }

    const uint4* b_row = b + static_cast<int64_t>(row) * k_vec8;
    const uint4* sa0 = s_a;
    const uint4* sa1 = (BM >= 2 && m_chunk > 1) ? (s_a + 1 * k_vec8) : s_a;
    const uint4* sa2 = (BM >= 4 && m_chunk > 2) ? (s_a + 2 * k_vec8) : s_a;
    const uint4* sa3 = (BM >= 4 && m_chunk > 3) ? (s_a + 3 * k_vec8) : s_a;
    const uint4* sa4 = (BM >= 8 && m_chunk > 4) ? (s_a + 4 * k_vec8) : s_a;
    const uint4* sa5 = (BM >= 8 && m_chunk > 5) ? (s_a + 5 * k_vec8) : s_a;
    const uint4* sa6 = (BM >= 8 && m_chunk > 6) ? (s_a + 6 * k_vec8) : s_a;
    const uint4* sa7 = (BM >= 8 && m_chunk > 7) ? (s_a + 7 * k_vec8) : s_a;

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;

    for (int32_t kv = lane; kv < k_vec8; kv += 32) {
        const uint4 bv = __ldg(b_row + kv);
        s0 += dot_u4_fp16(sa0[kv], bv);
        if constexpr (BM >= 2) {
            s1 += dot_u4_fp16(sa1[kv], bv);
        }
        if constexpr (BM >= 4) {
            s2 += dot_u4_fp16(sa2[kv], bv);
            s3 += dot_u4_fp16(sa3[kv], bv);
        }
        if constexpr (BM >= 8) {
            s4 += dot_u4_fp16(sa4[kv], bv);
            s5 += dot_u4_fp16(sa5[kv], bv);
            s6 += dot_u4_fp16(sa6[kv], bv);
            s7 += dot_u4_fp16(sa7[kv], bv);
        }
    }

    s0 = warp_reduce_sum(s0);
    if constexpr (BM >= 2) {
        s1 = warp_reduce_sum(s1);
    }
    if constexpr (BM >= 4) {
        s2 = warp_reduce_sum(s2);
        s3 = warp_reduce_sum(s3);
    }
    if constexpr (BM >= 8) {
        s4 = warp_reduce_sum(s4);
        s5 = warp_reduce_sum(s5);
        s6 = warp_reduce_sum(s6);
        s7 = warp_reduce_sum(s7);
    }

    if (lane == 0) {
        c[static_cast<int64_t>(0) * n + row] = __float2half_rn(s0);
        if constexpr (BM >= 2) {
            if (m_chunk > 1) c[static_cast<int64_t>(1) * n + row] = __float2half_rn(s1);
        }
        if constexpr (BM >= 4) {
            if (m_chunk > 2) c[static_cast<int64_t>(2) * n + row] = __float2half_rn(s2);
            if (m_chunk > 3) c[static_cast<int64_t>(3) * n + row] = __float2half_rn(s3);
        }
        if constexpr (BM >= 8) {
            if (m_chunk > 4) c[static_cast<int64_t>(4) * n + row] = __float2half_rn(s4);
            if (m_chunk > 5) c[static_cast<int64_t>(5) * n + row] = __float2half_rn(s5);
            if (m_chunk > 6) c[static_cast<int64_t>(6) * n + row] = __float2half_rn(s6);
            if (m_chunk > 7) c[static_cast<int64_t>(7) * n + row] = __float2half_rn(s7);
        }
    }
}

// Mode 3: Cooperative 4-warp (128 threads) split-K per output row for small N <= 512, large K >= 2048
// (e.g. HC down+inj N=260, K=8192 -> 260 CTAs saturate all 40 SMs on Tesla T10).
template <int BM>
__global__ __launch_bounds__(kBlock128)
void fp16_gemv_nt_coop_row_vec8_kernel(
    const uint4* __restrict__ a,
    const uint4* __restrict__ b,
    __half* __restrict__ c,
    int32_t m_chunk,
    int32_t n,
    int32_t k_vec8) {
    __shared__ float s_red[BM * kWarps128];

    const int32_t row = static_cast<int32_t>(blockIdx.x);
    if (row >= n) {
        return;
    }

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const uint4* b_row = b + static_cast<int64_t>(row) * k_vec8;
    const uint4* a0 = a;
    const uint4* a1 = (BM >= 2 && m_chunk > 1) ? (a + static_cast<int64_t>(1) * k_vec8) : a;
    const uint4* a2 = (BM >= 4 && m_chunk > 2) ? (a + static_cast<int64_t>(2) * k_vec8) : a;
    const uint4* a3 = (BM >= 4 && m_chunk > 3) ? (a + static_cast<int64_t>(3) * k_vec8) : a;
    const uint4* a4 = (BM >= 8 && m_chunk > 4) ? (a + static_cast<int64_t>(4) * k_vec8) : a;
    const uint4* a5 = (BM >= 8 && m_chunk > 5) ? (a + static_cast<int64_t>(5) * k_vec8) : a;
    const uint4* a6 = (BM >= 8 && m_chunk > 6) ? (a + static_cast<int64_t>(6) * k_vec8) : a;
    const uint4* a7 = (BM >= 8 && m_chunk > 7) ? (a + static_cast<int64_t>(7) * k_vec8) : a;

    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;

    for (int32_t kv = tid; kv < k_vec8; kv += kBlock128) {
        const uint4 bv = __ldg(b_row + kv);
        s0 += dot_u4_fp16(__ldg(a0 + kv), bv);
        if constexpr (BM >= 2) {
            s1 += dot_u4_fp16(__ldg(a1 + kv), bv);
        }
        if constexpr (BM >= 4) {
            s2 += dot_u4_fp16(__ldg(a2 + kv), bv);
            s3 += dot_u4_fp16(__ldg(a3 + kv), bv);
        }
        if constexpr (BM >= 8) {
            s4 += dot_u4_fp16(__ldg(a4 + kv), bv);
            s5 += dot_u4_fp16(__ldg(a5 + kv), bv);
            s6 += dot_u4_fp16(__ldg(a6 + kv), bv);
            s7 += dot_u4_fp16(__ldg(a7 + kv), bv);
        }
    }

    s0 = warp_reduce_sum(s0);
    if constexpr (BM >= 2) s1 = warp_reduce_sum(s1);
    if constexpr (BM >= 4) {
        s2 = warp_reduce_sum(s2);
        s3 = warp_reduce_sum(s3);
    }
    if constexpr (BM >= 8) {
        s4 = warp_reduce_sum(s4);
        s5 = warp_reduce_sum(s5);
        s6 = warp_reduce_sum(s6);
        s7 = warp_reduce_sum(s7);
    }

    if (lane == 0) {
        s_red[0 * kWarps128 + warp] = s0;
        if constexpr (BM >= 2) s_red[1 * kWarps128 + warp] = s1;
        if constexpr (BM >= 4) {
            s_red[2 * kWarps128 + warp] = s2;
            s_red[3 * kWarps128 + warp] = s3;
        }
        if constexpr (BM >= 8) {
            s_red[4 * kWarps128 + warp] = s4;
            s_red[5 * kWarps128 + warp] = s5;
            s_red[6 * kWarps128 + warp] = s6;
            s_red[7 * kWarps128 + warp] = s7;
        }
    }
    __syncthreads();

    if (tid < m_chunk) {
        const float sum = s_red[tid * kWarps128 + 0] + s_red[tid * kWarps128 + 1] +
                          s_red[tid * kWarps128 + 2] + s_red[tid * kWarps128 + 3];
        c[static_cast<int64_t>(tid) * n + row] = __float2half_rn(sum);
    }
}

__global__ __launch_bounds__(kBlock128)
void fp16_gemv_nt_scalar_kernel(
    const __half* __restrict__ a,
    const __half* __restrict__ b,
    __half* __restrict__ c,
    int32_t m,
    int32_t n,
    int32_t k) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int32_t col = static_cast<int32_t>(blockIdx.x) * kWarps128 + warp;
    const int32_t row = static_cast<int32_t>(blockIdx.y);
    if (col >= n || row >= m) {
        return;
    }
    const __half* a_row = a + static_cast<int64_t>(row) * k;
    const __half* b_row = b + static_cast<int64_t>(col) * k;
    float acc = 0.0f;
    for (int32_t i = lane; i < k; i += 32) {
        acc = fmaf(__half2float(a_row[i]), __half2float(b_row[i]), acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        c[static_cast<int64_t>(row) * n + col] = __float2half_rn(acc);
    }
}

// =========================================================================
// 17. Wave 2.4: Vocab-Parallel Embedding Lookup + HC Stream Replication
// =========================================================================
__global__ __launch_bounds__(kBlock256)
void vocab_parallel_embed_hc_vec8_kernel(
    const uint4* __restrict__ embed_table,
    const int32_t* __restrict__ token_ids,
    uint4* __restrict__ out_hc_streams,
    int64_t num_tokens,
    int32_t hidden_vec8,
    int32_t hc_count,
    int32_t vocab_start,
    int32_t vocab_end) {
    const int64_t t = static_cast<int64_t>(blockIdx.x);
    const int32_t v = static_cast<int32_t>(blockIdx.y) * kBlock256 + threadIdx.x;
    if (t >= num_tokens || v >= hidden_vec8) {
        return;
    }
    const int32_t tok_id = token_ids[t];
    uint4 val = make_uint4(0u, 0u, 0u, 0u);
    if (tok_id >= vocab_start && tok_id < vocab_end) {
        val = embed_table[static_cast<int64_t>(tok_id - vocab_start) * hidden_vec8 + v];
    }
    const int64_t out_base = t * hc_count * hidden_vec8 + v;
    for (int32_t s = 0; s < hc_count; ++s) {
        out_hc_streams[out_base + static_cast<int64_t>(s) * hidden_vec8] = val;
    }
}

__global__ __launch_bounds__(kBlock256)
void vocab_parallel_embed_hc_scalar_kernel(
    const __half* __restrict__ embed_table,
    const int32_t* __restrict__ token_ids,
    __half* __restrict__ out_hc_streams,
    int64_t num_tokens,
    int32_t hidden_size,
    int32_t hc_count,
    int32_t vocab_start,
    int32_t vocab_end) {
    const int64_t t = static_cast<int64_t>(blockIdx.x);
    const int32_t d = static_cast<int32_t>(blockIdx.y) * kBlock256 + threadIdx.x;
    if (t >= num_tokens || d >= hidden_size) {
        return;
    }
    const int32_t tok_id = token_ids[t];
    const __half val = (tok_id >= vocab_start && tok_id < vocab_end)
                           ? embed_table[static_cast<int64_t>(tok_id - vocab_start) * hidden_size + d]
                           : __float2half_rn(0.0f);
    const int64_t out_base = t * hc_count * hidden_size + d;
    for (int32_t s = 0; s < hc_count; ++s) {
        out_hc_streams[out_base + static_cast<int64_t>(s) * hidden_size] = val;
    }
}

// =========================================================================
// 18. Wave 2.5: 2-Pass FP16 Radix Top-K (0 B LMEM) & GPU RepPenalty + Sample
// =========================================================================
constexpr int kMaxRadixTopK = 256;
constexpr int kTopkSplitMaxBatch = 8;
constexpr int kTopkSplitMaxK = 32;
constexpr int kTopkSplitMaxTotalSplits = 64;
constexpr int kTopkSplitMinVocab = 8192;

// Fixed static device buffer for Split-Vocab Top-K (100% CUDA Graph safe, single-stream serial):
//   g_topk_part_key: 64 * 32 * 2 B =  4,096 B
//   g_topk_part_idx: 64 * 32 * 4 B =  8,192 B
//   Total: 12,288 B (12 KiB).
__device__ uint16_t g_topk_part_key[kTopkSplitMaxTotalSplits * kTopkSplitMaxK];
__device__ int32_t g_topk_part_idx[kTopkSplitMaxTotalSplits * kTopkSplitMaxK];

__device__ __forceinline__ uint16_t fp16_bits_to_ordered_u16(uint16_t b) {
    if ((b & 0x7fffu) > 0x7c00u) {
        b = 0xffffu;  // NaN -> key 0x0000 (strictly below -Inf 0x03ff; pack_topk_pair still > 0ULL)
    } else if (b == 0x8000u) {
        b = 0x0000u;  // -0.0 -> +0.0
    }
    return (b & 0x8000u) ? static_cast<uint16_t>(~b) : static_cast<uint16_t>(b ^ 0x8000u);
}

__device__ __forceinline__ uint16_t fp16_to_ordered_u16(__half h) {
    __half_raw r = h;
    return fp16_bits_to_ordered_u16(r.x);
}

// Pack (ordered_u16 key DESC, local_idx ASC) into strictly unique uint64_t (> 0 for valid idx >= 0).
__device__ __forceinline__ uint64_t pack_topk_pair(uint16_t key, int32_t idx) {
    return (static_cast<uint64_t>(key) << 32) |
           static_cast<uint64_t>(~static_cast<uint32_t>(idx));
}

__device__ __forceinline__ uint64_t shfl_xor_u64(uint64_t v, int lane_mask) {
    const uint32_t lo = __shfl_xor_sync(0xffffffffu, static_cast<uint32_t>(v), lane_mask);
    const uint32_t hi = __shfl_xor_sync(0xffffffffu, static_cast<uint32_t>(v >> 32), lane_mask);
    return (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
}

__device__ __forceinline__ uint64_t shfl_idx_u64(uint64_t v, int src_lane) {
    const uint32_t lo = __shfl_sync(0xffffffffu, static_cast<uint32_t>(v), src_lane);
    const uint32_t hi = __shfl_sync(0xffffffffu, static_cast<uint32_t>(v >> 32), src_lane);
    return (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
}

__device__ __forceinline__ uint64_t bitonic_cas_u64(uint64_t v, int stride, bool want_max) {
    const uint64_t other = shfl_xor_u64(v, stride);
    return want_max ? ((v > other) ? v : other) : ((v < other) ? v : other);
}

// Merge a 32-lane bitonic sequence into DESCENDING order (lane 0 largest .. lane 31 smallest).
__device__ __forceinline__ uint64_t warp_bitonic_merge_desc_u64(uint64_t v, int lane) {
    v = bitonic_cas_u64(v, 16, (lane & 16) == 0);
    v = bitonic_cas_u64(v, 8, (lane & 8) == 0);
    v = bitonic_cas_u64(v, 4, (lane & 4) == 0);
    v = bitonic_cas_u64(v, 2, (lane & 2) == 0);
    v = bitonic_cas_u64(v, 1, (lane & 1) == 0);
    return v;
}

// Sort 32 lanes into ASCENDING order (lane 0 smallest .. lane 31 largest).
__device__ __forceinline__ uint64_t warp_bitonic_sort_asc_u64(uint64_t v, int lane) {
    {
        const bool asc = ((lane & 2) == 0);
        v = bitonic_cas_u64(v, 1, ((lane & 1) != 0) == asc);
    }
    {
        const bool asc = ((lane & 4) == 0);
        v = bitonic_cas_u64(v, 2, ((lane & 2) != 0) == asc);
        v = bitonic_cas_u64(v, 1, ((lane & 1) != 0) == asc);
    }
    {
        const bool asc = ((lane & 8) == 0);
        v = bitonic_cas_u64(v, 4, ((lane & 4) != 0) == asc);
        v = bitonic_cas_u64(v, 2, ((lane & 2) != 0) == asc);
        v = bitonic_cas_u64(v, 1, ((lane & 1) != 0) == asc);
    }
    {
        const bool asc = ((lane & 16) == 0);
        v = bitonic_cas_u64(v, 8, ((lane & 8) != 0) == asc);
        v = bitonic_cas_u64(v, 4, ((lane & 4) != 0) == asc);
        v = bitonic_cas_u64(v, 2, ((lane & 2) != 0) == asc);
        v = bitonic_cas_u64(v, 1, ((lane & 1) != 0) == asc);
    }
    v = bitonic_cas_u64(v, 16, (lane & 16) != 0);
    v = bitonic_cas_u64(v, 8, (lane & 8) != 0);
    v = bitonic_cas_u64(v, 4, (lane & 4) != 0);
    v = bitonic_cas_u64(v, 2, (lane & 2) != 0);
    v = bitonic_cas_u64(v, 1, (lane & 1) != 0);
    return v;
}

__device__ __forceinline__ void warp_topk_push(
    uint64_t cand,
    uint64_t& w_top,
    uint64_t& buf,
    uint64_t& thresh,
    int32_t eff_k,
    int lane) {
    const bool beat = (cand > thresh);
    if (__any_sync(0xffffffffu, beat && (buf != 0ULL))) {
        const uint64_t sorted_buf = warp_bitonic_sort_asc_u64(buf, lane);
        w_top = (w_top > sorted_buf) ? w_top : sorted_buf;
        w_top = warp_bitonic_merge_desc_u64(w_top, lane);
        thresh = shfl_idx_u64(w_top, eff_k - 1);
        buf = (cand > thresh) ? cand : 0ULL;
    } else if (beat) {
        buf = cand;
    }
}

// Static device partial buffer for Fallback Split-Vocab Top-K (B <= 8, 32 < K <= 256).
// 32 splits * 256 * 8 B = 64 KiB (100% CUDA Graph safe, single-stream serial).
// Strictly separate from Wave R1-B.2 g_topk_part_{key,idx} (which stays untouched).
constexpr int kTopkFallbackSplitMaxSlots = 32;
constexpr int kTopkFallbackSplitMinVocab = 16384;
__device__ uint64_t g_topk_fb_part[kTopkFallbackSplitMaxSlots * kMaxRadixTopK];

// Sort 32 lanes into ASCENDING (asc=true) or DESCENDING (asc=false) order in registers.
__device__ __forceinline__ uint64_t warp_bitonic_sort_u64(uint64_t v, int lane, bool asc_final) {
    {
        const bool asc = ((lane & 2) == 0);
        v = bitonic_cas_u64(v, 1, ((lane & 1) != 0) == asc);
    }
    {
        const bool asc = ((lane & 4) == 0);
        v = bitonic_cas_u64(v, 2, ((lane & 2) != 0) == asc);
        v = bitonic_cas_u64(v, 1, ((lane & 1) != 0) == asc);
    }
    {
        const bool asc = ((lane & 8) == 0);
        v = bitonic_cas_u64(v, 4, ((lane & 4) != 0) == asc);
        v = bitonic_cas_u64(v, 2, ((lane & 2) != 0) == asc);
        v = bitonic_cas_u64(v, 1, ((lane & 1) != 0) == asc);
    }
    {
        const bool asc = ((lane & 16) == 0);
        v = bitonic_cas_u64(v, 8, ((lane & 8) != 0) == asc);
        v = bitonic_cas_u64(v, 4, ((lane & 4) != 0) == asc);
        v = bitonic_cas_u64(v, 2, ((lane & 2) != 0) == asc);
        v = bitonic_cas_u64(v, 1, ((lane & 1) != 0) == asc);
    }
    v = bitonic_cas_u64(v, 16, ((lane & 16) != 0) == asc_final);
    v = bitonic_cas_u64(v, 8, ((lane & 8) != 0) == asc_final);
    v = bitonic_cas_u64(v, 4, ((lane & 4) != 0) == asc_final);
    v = bitonic_cas_u64(v, 2, ((lane & 2) != 0) == asc_final);
    v = bitonic_cas_u64(v, 1, ((lane & 1) != 0) == asc_final);
    return v;
}

// Merge a 256-element bitonic sequence in SMEM into DESCENDING (desc=true) or ASCENDING (desc=false).
__device__ __forceinline__ void block_bitonic_merge_256(uint64_t* s_arr, bool desc) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
#pragma unroll
    for (int stride = 128; stride >= 32; stride >>= 1) {
        const uint64_t v = s_arr[tid];
        const uint64_t other = s_arr[tid ^ stride];
        __syncthreads();
        const bool want_max = (((tid & stride) != 0) != desc);
        s_arr[tid] = want_max ? ((v > other) ? v : other) : ((v < other) ? v : other);
        __syncthreads();
    }
    uint64_t v = s_arr[tid];
    v = bitonic_cas_u64(v, 16, ((lane & 16) != 0) != desc);
    v = bitonic_cas_u64(v, 8, ((lane & 8) != 0) != desc);
    v = bitonic_cas_u64(v, 4, ((lane & 4) != 0) != desc);
    v = bitonic_cas_u64(v, 2, ((lane & 2) != 0) != desc);
    v = bitonic_cas_u64(v, 1, ((lane & 1) != 0) != desc);
    s_arr[tid] = v;
    __syncthreads();
}

// Full 256-element bitonic sort in SMEM (9 __syncthreads() total, 0 B LMEM / 0 B STACK).
__device__ __forceinline__ void block_bitonic_sort_256(uint64_t* s_arr, bool desc) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    // Stage k = 32: even warps ASC, odd warps DESC (forms 4 bitonic 64-element blocks).
    uint64_t v = warp_bitonic_sort_u64(s_arr[tid], lane, (warp & 1) == 0);
    s_arr[tid] = v;
    __syncthreads();

    // Stage k = 64: blocks [0..63] ASC, [64..127] DESC, [128..191] ASC, [192..255] DESC.
    {
        const uint64_t a = s_arr[tid];
        const uint64_t b = s_arr[tid ^ 32];
        __syncthreads();
        const bool asc = ((tid & 64) == 0);
        const bool want_max = (((tid & 32) != 0) == asc);
        uint64_t u = want_max ? ((a > b) ? a : b) : ((a < b) ? a : b);
        u = bitonic_cas_u64(u, 16, ((lane & 16) != 0) == asc);
        u = bitonic_cas_u64(u, 8, ((lane & 8) != 0) == asc);
        u = bitonic_cas_u64(u, 4, ((lane & 4) != 0) == asc);
        u = bitonic_cas_u64(u, 2, ((lane & 2) != 0) == asc);
        u = bitonic_cas_u64(u, 1, ((lane & 1) != 0) == asc);
        s_arr[tid] = u;
        __syncthreads();
    }

    // Stage k = 128: [0..127] ASC, [128..255] DESC.
    {
        const bool asc = ((tid & 128) == 0);
        {
            const uint64_t a = s_arr[tid];
            const uint64_t b = s_arr[tid ^ 64];
            __syncthreads();
            const bool want_max = (((tid & 64) != 0) == asc);
            s_arr[tid] = want_max ? ((a > b) ? a : b) : ((a < b) ? a : b);
            __syncthreads();
        }
        {
            const uint64_t a = s_arr[tid];
            const uint64_t b = s_arr[tid ^ 32];
            __syncthreads();
            const bool want_max = (((tid & 32) != 0) == asc);
            uint64_t u = want_max ? ((a > b) ? a : b) : ((a < b) ? a : b);
            u = bitonic_cas_u64(u, 16, ((lane & 16) != 0) == asc);
            u = bitonic_cas_u64(u, 8, ((lane & 8) != 0) == asc);
            u = bitonic_cas_u64(u, 4, ((lane & 4) != 0) == asc);
            u = bitonic_cas_u64(u, 2, ((lane & 2) != 0) == asc);
            u = bitonic_cas_u64(u, 1, ((lane & 1) != 0) == asc);
            s_arr[tid] = u;
            __syncthreads();
        }
    }

    // Stage k = 256: merge bitonic [0..255] into requested order.
    block_bitonic_merge_256(s_arr, desc);
}

// Merge unsorted s_buf[0..255] into descending s_top[0..255] via Batcher half-cleaner.
// Does NOT touch s_buf[256..511].
__device__ __forceinline__ void block_topk_merge_buf_into_top_256(
    uint64_t* s_top,
    uint64_t* s_buf) {
    block_bitonic_sort_256(s_buf, false);  // s_buf ascending
    const int tid = threadIdx.x;
    const uint64_t a = s_top[tid];
    const uint64_t b = s_buf[tid];
    s_top[tid] = (a > b) ? a : b;
    __syncthreads();
    block_bitonic_merge_256(s_top, true);  // s_top descending
}

__device__ __forceinline__ void block_topk256_push_and_maybe_flush(
    uint64_t cand,
    bool pass,
    int32_t eff_k,
    uint64_t* s_top,
    uint64_t* s_buf,
    uint32_t* s_meta,
    uint64_t& thresh,
    uint16_t& thresh_key) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const uint32_t wmask = __ballot_sync(0xffffffffu, pass);
    if (wmask != 0u) {
        const uint32_t wcnt = static_cast<uint32_t>(__popc(wmask));
        const uint32_t rank = static_cast<uint32_t>(__popc(wmask & ((1u << lane) - 1u)));
        uint32_t base = 0u;
        if (lane == 0) {
            base = atomicAdd(&s_meta[0], wcnt);
        }
        base = __shfl_sync(0xffffffffu, base, 0);
        if (pass) {
            s_buf[base + rank] = cand;
        }
    }
    __syncthreads();
    const uint32_t cnt = s_meta[0];
    if (cnt >= 256u) {
        const uint32_t rem = cnt - 256u;
        block_topk_merge_buf_into_top_256(s_top, s_buf);
        if (static_cast<uint32_t>(tid) < rem) {
            s_buf[tid] = s_buf[256u + tid];
        }
        if (tid == 0) {
            s_meta[0] = rem;
        }
        __syncthreads();
        thresh = s_top[eff_k - 1];
        thresh_key = static_cast<uint16_t>(thresh >> 32);
    }
}

// #2006 Fast Single-Pass Fallback Top-K over row[seg_start..seg_end) (1 <= eff_k <= 256):
//   - eff_k <= 32: single-pass uint4 scan + warp bitonic top-K + 8-warp merge (2 KiB active SMEM).
//   - 32 < eff_k <= 256: sampled lower-bound pruning + single-pass uint4 scan + SMEM bitonic merge.
// Exact tie-breaking: smaller local_idx wins (bit-identical to Wave R1-B.2 Split-Vocab Top-K).
// Output: s_top[0..eff_k-1] sorted descending (padded with 0ULL for [eff_k..255]).
// Total SMEM: 2,048 + 4,096 + 64 = 6,208 B (<= 8 KiB), strictly 0 B LMEM / 0 B STACK.
__device__ void block_fp16_fast_topk_range(
    const __half* __restrict__ row,
    int32_t seg_start,
    int32_t seg_end,
    int32_t eff_k,
    uint64_t* s_top,    // [256]
    uint64_t* s_buf,    // [512]
    uint32_t* s_meta) { // [16]
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int32_t seg_len = seg_end - seg_start;
    if (seg_len <= 0 || eff_k <= 0) {
        s_top[tid] = 0ULL;
        __syncthreads();
        return;
    }

    const uintptr_t seg_addr = reinterpret_cast<uintptr_t>(row + seg_start);
    const bool can_u4 = ((seg_addr & 1u) == 0u);
    int32_t pre_elems = 0;
    int32_t vec_start = seg_start;
    int32_t vec_count = 0;
    int32_t tail_start = seg_start;
    int32_t tail_elems = seg_len;
    if (can_u4) {
        const uint32_t rem_bytes = static_cast<uint32_t>(seg_addr & 15u);
        pre_elems = (rem_bytes == 0u) ? 0 : static_cast<int32_t>((16u - rem_bytes) >> 1);
        if (pre_elems > seg_len) {
            pre_elems = seg_len;
        }
        vec_start = seg_start + pre_elems;
        vec_count = (seg_end - vec_start) >> 3;
        tail_start = vec_start + (vec_count << 3);
        tail_elems = seg_end - tail_start;
    }

    // Fast Sub-path A: eff_k <= 32 (single-pass uint4 + warp-bitonic registers, zero SMEM atomics).
    if (eff_k <= 32) {
        uint64_t w_top = 0ULL;
        uint64_t buf = 0ULL;
        uint64_t thresh = 0ULL;

        if (can_u4) {
            if (warp == 0 && pre_elems > 0 && lane < pre_elems) {
                const int32_t idx = seg_start + lane;
                buf = pack_topk_pair(fp16_to_ordered_u16(row[idx]), idx);
            }
            const uint4* vec_ptr = reinterpret_cast<const uint4*>(row + vec_start);
            const int32_t padded_vec = ((vec_count + kBlock256 - 1) / kBlock256) * kBlock256;
            for (int32_t vi = tid; vi < padded_vec; vi += kBlock256) {
                const bool valid_v = (vi < vec_count);
                const uint4 v = valid_v ? vec_ptr[vi] : make_uint4(0u, 0u, 0u, 0u);
                const int32_t base_idx = vec_start + (vi << 3);
#pragma unroll 1
                for (int sub = 0; sub < 8; ++sub) {
                    const uint32_t w_u32 =
                        (sub < 4) ? ((sub < 2) ? v.x : v.y) : ((sub < 6) ? v.z : v.w);
                    const uint16_t raw_h =
                        static_cast<uint16_t>((sub & 1) ? (w_u32 >> 16) : (w_u32 & 0xffffu));
                    const uint64_t cand = valid_v
                                              ? pack_topk_pair(fp16_bits_to_ordered_u16(raw_h), base_idx + sub)
                                              : 0ULL;
                    warp_topk_push(cand, w_top, buf, thresh, eff_k, lane);
                }
            }
            if (warp == 0 && tail_elems > 0) {
                const int32_t idx = tail_start + lane;
                const uint64_t tc =
                    (lane < tail_elems) ? pack_topk_pair(fp16_to_ordered_u16(row[idx]), idx) : 0ULL;
                warp_topk_push(tc, w_top, buf, thresh, eff_k, lane);
            }
        } else {
            const int32_t padded_s = ((seg_len + kBlock256 - 1) / kBlock256) * kBlock256;
            for (int32_t off = tid; off < padded_s; off += kBlock256) {
                const int32_t idx = seg_start + off;
                const uint64_t cand =
                    (off < seg_len) ? pack_topk_pair(fp16_to_ordered_u16(row[idx]), idx) : 0ULL;
                warp_topk_push(cand, w_top, buf, thresh, eff_k, lane);
            }
        }

        if (__any_sync(0xffffffffu, buf != 0ULL)) {
            const uint64_t sorted_buf = warp_bitonic_sort_asc_u64(buf, lane);
            w_top = (w_top > sorted_buf) ? w_top : sorted_buf;
            w_top = warp_bitonic_merge_desc_u64(w_top, lane);
        }

        s_top[warp * 32 + lane] = (lane < eff_k) ? w_top : 0ULL;
        __syncthreads();

        if (warp == 0) {
            if (lane >= eff_k) { w_top = 0ULL; }
#pragma unroll
            for (int w = 1; w < kWarps256; ++w) {
                const uint64_t other = s_top[w * 32 + (31 - lane)];
                w_top = (w_top > other) ? w_top : other;
                w_top = warp_bitonic_merge_desc_u64(w_top, lane);
            }
            s_top[lane] = (lane < eff_k) ? w_top : 0ULL;
        }
        __syncthreads();
        if (tid >= eff_k) { s_top[tid] = 0ULL; }
        __syncthreads();
        return;
    }

    // Fast Sub-path B: 32 < eff_k <= 256 (sampled lower-bound pruning + uint4 scan + SMEM bitonic).
    s_top[tid] = 0ULL;
    uint64_t thresh = 0ULL;

    // Sampled lower bound: pick 1 best element from each of 256 strictly disjoint uint4 blocks.
    // By monotonicity, the eff_k-th largest of 256 distinct samples <= true eff_k-th largest.
    if (can_u4 && vec_count >= kBlock256) {
        const uint4* vec_ptr = reinterpret_cast<const uint4*>(row + vec_start);
        const int32_t s_stride = vec_count >> 8;
        const int32_t s_vi = tid * s_stride;
        const uint4 sv = vec_ptr[s_vi];
        const int32_t s_base = vec_start + (s_vi << 3);
        uint64_t best_s = 0ULL;
#pragma unroll 1
        for (int sub = 0; sub < 8; ++sub) {
            const uint32_t w_u32 =
                (sub < 4) ? ((sub < 2) ? sv.x : sv.y) : ((sub < 6) ? sv.z : sv.w);
            const uint16_t raw_h =
                static_cast<uint16_t>((sub & 1) ? (w_u32 >> 16) : (w_u32 & 0xffffu));
            const uint64_t p = pack_topk_pair(fp16_bits_to_ordered_u16(raw_h), s_base + sub);
            if (p > best_s) {
                best_s = p;
            }
        }
        s_buf[tid] = best_s;
        __syncthreads();
        block_bitonic_sort_256(s_buf, true);
        const uint64_t lb = s_buf[eff_k - 1];
        thresh = (lb > 0ULL) ? (lb - 1ULL) : 0ULL;
    }
    if (tid == 0) {
        s_meta[0] = 0u;
    }
    __syncthreads();
    uint16_t thresh_key = static_cast<uint16_t>(thresh >> 32);

    if (can_u4) {
        if (pre_elems > 0) {
            const bool valid = (tid < pre_elems);
            const int32_t idx = seg_start + tid;
            const uint64_t cand = valid ? pack_topk_pair(fp16_to_ordered_u16(row[idx]), idx) : 0ULL;
            const bool pass = valid && (cand > thresh);
            if (__syncthreads_or(pass)) {
                block_topk256_push_and_maybe_flush(
                    cand, pass, eff_k, s_top, s_buf, s_meta, thresh, thresh_key);
            }
        }

        const uint4* vec_ptr = reinterpret_cast<const uint4*>(row + vec_start);
        const int32_t padded_vec = ((vec_count + kBlock256 - 1) / kBlock256) * kBlock256;
        for (int32_t vi = tid; vi < padded_vec; vi += kBlock256) {
            const bool valid_v = (vi < vec_count);
            const uint4 v = valid_v ? vec_ptr[vi] : make_uint4(0u, 0u, 0u, 0u);
            uint16_t max8 = 0u;
            if (valid_v) {
                const uint16_t k0 = fp16_bits_to_ordered_u16(static_cast<uint16_t>(v.x & 0xffffu));
                const uint16_t k1 = fp16_bits_to_ordered_u16(static_cast<uint16_t>(v.x >> 16));
                const uint16_t k2 = fp16_bits_to_ordered_u16(static_cast<uint16_t>(v.y & 0xffffu));
                const uint16_t k3 = fp16_bits_to_ordered_u16(static_cast<uint16_t>(v.y >> 16));
                const uint16_t k4 = fp16_bits_to_ordered_u16(static_cast<uint16_t>(v.z & 0xffffu));
                const uint16_t k5 = fp16_bits_to_ordered_u16(static_cast<uint16_t>(v.z >> 16));
                const uint16_t k6 = fp16_bits_to_ordered_u16(static_cast<uint16_t>(v.w & 0xffffu));
                const uint16_t k7 = fp16_bits_to_ordered_u16(static_cast<uint16_t>(v.w >> 16));
                const uint16_t m01 = (k0 > k1) ? k0 : k1;
                const uint16_t m23 = (k2 > k3) ? k2 : k3;
                const uint16_t m45 = (k4 > k5) ? k4 : k5;
                const uint16_t m67 = (k6 > k7) ? k6 : k7;
                const uint16_t m03 = (m01 > m23) ? m01 : m23;
                const uint16_t m47 = (m45 > m67) ? m45 : m67;
                max8 = (m03 > m47) ? m03 : m47;
            }
            if (__syncthreads_or(valid_v && (max8 >= thresh_key))) {
                const int32_t base_idx = vec_start + (vi << 3);
#pragma unroll 1
                for (int sub = 0; sub < 8; ++sub) {
                    const uint32_t w_u32 =
                        (sub < 4) ? ((sub < 2) ? v.x : v.y) : ((sub < 6) ? v.z : v.w);
                    const uint16_t raw_h =
                        static_cast<uint16_t>((sub & 1) ? (w_u32 >> 16) : (w_u32 & 0xffffu));
                    const uint64_t cand = valid_v
                                              ? pack_topk_pair(fp16_bits_to_ordered_u16(raw_h), base_idx + sub)
                                              : 0ULL;
                    const bool pass = valid_v && (cand > thresh);
                    if (__syncthreads_or(pass)) {
                        block_topk256_push_and_maybe_flush(
                            cand, pass, eff_k, s_top, s_buf, s_meta, thresh, thresh_key);
                    }
                }
            }
        }

        if (tail_elems > 0) {
            const bool valid = (tid < tail_elems);
            const int32_t idx = tail_start + tid;
            const uint64_t cand = valid ? pack_topk_pair(fp16_to_ordered_u16(row[idx]), idx) : 0ULL;
            const bool pass = valid && (cand > thresh);
            if (__syncthreads_or(pass)) {
                block_topk256_push_and_maybe_flush(
                    cand, pass, eff_k, s_top, s_buf, s_meta, thresh, thresh_key);
            }
        }
    } else {
        const int32_t padded_s = ((seg_len + kBlock256 - 1) / kBlock256) * kBlock256;
        for (int32_t off = tid; off < padded_s; off += kBlock256) {
            const bool valid = (off < seg_len);
            const int32_t idx = seg_start + off;
            const uint64_t cand = valid ? pack_topk_pair(fp16_to_ordered_u16(row[idx]), idx) : 0ULL;
            const bool pass = valid && (cand > thresh);
            if (__syncthreads_or(pass)) {
                block_topk256_push_and_maybe_flush(
                    cand, pass, eff_k, s_top, s_buf, s_meta, thresh, thresh_key);
            }
        }
    }

    const uint32_t final_cnt = s_meta[0];
    if (final_cnt > 0u) {
        if (static_cast<uint32_t>(tid) >= final_cnt) {
            s_buf[tid] = 0ULL;
        }
        __syncthreads();
        block_topk_merge_buf_into_top_256(s_top, s_buf);
    }
    if (tid >= eff_k) {
        s_top[tid] = 0ULL;
    }
    __syncthreads();
}

__global__ __launch_bounds__(kBlock256)
void topk_vocab_fp16_kernel(
    const __half* __restrict__ logits,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_vals,
    int32_t batch_size,
    int32_t vocab_size,
    int32_t vocab_offset,
    int32_t top_k) {
    // SMEM: 2,048 + 4,096 + 64 = 6,208 B (<= 8 KiB), 0 B LMEM, 0 B STACK.
    __shared__ uint64_t s_top[kMaxRadixTopK];
    __shared__ uint64_t s_buf[kMaxRadixTopK * 2];
    __shared__ uint32_t s_meta[16];

    const int32_t b = static_cast<int32_t>(blockIdx.x);
    if (b >= batch_size) {
        return;
    }

    const int32_t eff_k = (top_k < vocab_size) ? top_k : vocab_size;
    const __half* row = logits + static_cast<int64_t>(b) * vocab_size;
    block_fp16_fast_topk_range(row, 0, vocab_size, eff_k, s_top, s_buf, s_meta);

    const int tid = threadIdx.x;
    if (tid < top_k) {
        const int64_t dst = static_cast<int64_t>(b) * top_k + tid;
        if (tid < eff_k) {
            const int32_t local_idx =
                static_cast<int32_t>(~static_cast<uint32_t>(s_top[tid] & 0xffffffffULL));
            out_ids[dst] = vocab_offset + local_idx;
            out_vals[dst] = __half2float(row[local_idx]);
        } else {
            out_ids[dst] = vocab_offset;
            out_vals[dst] = -CUDART_INF_F;
        }
    }
}

// #2006 Fallback Split-Vocab Stage 1 for small-batch large-K (B <= 8, 32 < K <= 256).
// SMEM = 6,208 B (<= 8 KiB), 0 B LMEM, 0 B STACK.
__global__ __launch_bounds__(kBlock256)
void topk_vocab_fallback_split_stage1_kernel(
    const __half* __restrict__ logits,
    int32_t batch_size,
    int32_t vocab_size,
    int32_t eff_k,
    int32_t num_splits) {
    __shared__ uint64_t s_top[kMaxRadixTopK];
    __shared__ uint64_t s_buf[kMaxRadixTopK * 2];
    __shared__ uint32_t s_meta[16];

    const int32_t split_id = static_cast<int32_t>(blockIdx.x);
    const int32_t b = static_cast<int32_t>(blockIdx.y);
    if (split_id >= num_splits || b >= batch_size) {
        return;
    }

    const __half* row = logits + static_cast<int64_t>(b) * vocab_size;
    const int32_t seg_start =
        static_cast<int32_t>((static_cast<int64_t>(split_id) * vocab_size) / num_splits);
    const int32_t seg_end =
        static_cast<int32_t>((static_cast<int64_t>(split_id + 1) * vocab_size) / num_splits);

    block_fp16_fast_topk_range(row, seg_start, seg_end, eff_k, s_top, s_buf, s_meta);

    const int tid = threadIdx.x;
    const int32_t out_slot = (b * num_splits + split_id) * kMaxRadixTopK + tid;
    g_topk_fb_part[out_slot] = (tid < eff_k) ? s_top[tid] : 0ULL;
}

// #2006 Fallback Split-Vocab Stage 2: bitonic merge of num_splits sorted Top-256 lists.
// SMEM = 2,048 B (<= 8 KiB), 0 B LMEM, 0 B STACK.
__global__ __launch_bounds__(kBlock256)
void topk_vocab_fallback_split_merge_kernel(
    const __half* __restrict__ logits,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_vals,
    int32_t batch_size,
    int32_t vocab_size,
    int32_t vocab_offset,
    int32_t top_k,
    int32_t num_splits) {
    __shared__ uint64_t s_top[kMaxRadixTopK];

    const int32_t b = static_cast<int32_t>(blockIdx.x);
    if (b >= batch_size) {
        return;
    }

    const int tid = threadIdx.x;
    const int32_t eff_k = (top_k < vocab_size) ? top_k : vocab_size;
    const int32_t base_split = b * num_splits;

    s_top[tid] = g_topk_fb_part[base_split * kMaxRadixTopK + tid];
    __syncthreads();

    for (int32_t s = 1; s < num_splits; ++s) {
        // Reverse read turns descending split s into ascending -> 0 sort steps, 1 bitonic merge.
        const uint64_t other = g_topk_fb_part[(base_split + s) * kMaxRadixTopK + (255 - tid)];
        const uint64_t cur = s_top[tid];
        s_top[tid] = (cur > other) ? cur : other;
        __syncthreads();
        block_bitonic_merge_256(s_top, true);
    }

    if (tid < top_k) {
        const int64_t dst = static_cast<int64_t>(b) * top_k + tid;
        if (tid < eff_k) {
            const int32_t local_idx =
                static_cast<int32_t>(~static_cast<uint32_t>(s_top[tid] & 0xffffffffULL));
            const __half* row = logits + static_cast<int64_t>(b) * vocab_size;
            out_ids[dst] = vocab_offset + local_idx;
            out_vals[dst] = __half2float(row[local_idx]);
        } else {
            out_ids[dst] = vocab_offset;
            out_vals[dst] = -CUDART_INF_F;
        }
    }
}

// Wave R1-B.2 Turbo: Split-Vocab Stage 1 (single-pass uint4 scan + warp bitonic top-K, 0 B LMEM).
// SMEM = 2,048 B. Exact tie-breaking: smaller local_idx wins (bit-identical to radix top-K).
__global__ __launch_bounds__(kBlock256)
void topk_vocab_split_stage1_kernel(
    const __half* __restrict__ logits,
    int32_t batch_size,
    int32_t vocab_size,
    int32_t eff_k,
    int32_t num_splits) {
    __shared__ uint64_t s_warp_top[kWarps256 * 32];

    const int32_t split_id = static_cast<int32_t>(blockIdx.x);
    const int32_t b = static_cast<int32_t>(blockIdx.y);
    if (split_id >= num_splits || b >= batch_size) {
        return;
    }

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const __half* row = logits + static_cast<int64_t>(b) * vocab_size;
    const int32_t seg_start =
        static_cast<int32_t>((static_cast<int64_t>(split_id) * vocab_size) / num_splits);
    const int32_t seg_end =
        static_cast<int32_t>((static_cast<int64_t>(split_id + 1) * vocab_size) / num_splits);

    // Align segment start up to 16-byte boundary for coalesced uint4 (8x FP16) loads.
    const uintptr_t seg_addr = reinterpret_cast<uintptr_t>(row + seg_start);
    const uint32_t rem_bytes = static_cast<uint32_t>(seg_addr & 15u);
    int32_t pre_elems = (rem_bytes == 0u) ? 0 : static_cast<int32_t>((16u - rem_bytes) >> 1);
    if (seg_start + pre_elems > seg_end) {
        pre_elems = seg_end - seg_start;
    }
    const int32_t vec_start = seg_start + pre_elems;
    const int32_t vec_count = (seg_end - vec_start) >> 3;
    const int32_t tail_start = vec_start + (vec_count << 3);
    const int32_t tail_elems = seg_end - tail_start;

    uint64_t w_top = 0ULL;
    uint64_t buf = 0ULL;
    uint64_t thresh = 0ULL;

    // Pre-head unaligned elements (<= 7) enter warp 0's initially empty buf directly.
    if (warp == 0 && pre_elems > 0 && lane < pre_elems) {
        const int32_t idx = seg_start + lane;
        buf = pack_topk_pair(fp16_to_ordered_u16(row[idx]), idx);
    }

    // Single-pass vectorized uint4 scan (warp-uniform trip count via padded_vec).
    const uint4* vec_ptr = reinterpret_cast<const uint4*>(row + vec_start);
    const int32_t padded_vec = ((vec_count + kBlock256 - 1) / kBlock256) * kBlock256;
    for (int32_t vi = tid; vi < padded_vec; vi += kBlock256) {
        const bool valid_v = (vi < vec_count);
        const uint4 v = valid_v ? vec_ptr[vi] : make_uint4(0u, 0u, 0u, 0u);
        const int32_t base_idx = vec_start + (vi << 3);

#pragma unroll 1
        for (int sub = 0; sub < 8; ++sub) {
            const uint32_t w_u32 =
                (sub < 4) ? ((sub < 2) ? v.x : v.y) : ((sub < 6) ? v.z : v.w);
            const uint16_t raw_h =
                static_cast<uint16_t>((sub & 1) ? (w_u32 >> 16) : (w_u32 & 0xffffu));
            const uint64_t cand = valid_v
                                      ? pack_topk_pair(fp16_bits_to_ordered_u16(raw_h), base_idx + sub)
                                      : 0ULL;
            warp_topk_push(cand, w_top, buf, thresh, eff_k, lane);
        }
    }

    // Post-tail unaligned elements (<= 7) handled uniformly by warp 0.
    if (warp == 0 && tail_elems > 0) {
        const int32_t idx = tail_start + lane;
        const uint64_t tc =
            (lane < tail_elems) ? pack_topk_pair(fp16_to_ordered_u16(row[idx]), idx) : 0ULL;
        warp_topk_push(tc, w_top, buf, thresh, eff_k, lane);
    }

    // Final flush of any buffered candidates into w_top.
    if (__any_sync(0xffffffffu, buf != 0ULL)) {
        const uint64_t sorted_buf = warp_bitonic_sort_asc_u64(buf, lane);
        w_top = (w_top > sorted_buf) ? w_top : sorted_buf;
        w_top = warp_bitonic_merge_desc_u64(w_top, lane);
    }

    // Merge all 8 warps' sorted descending Top-K in warp 0 (reverse-order SMEM read -> 0 sort steps).
    s_warp_top[warp * 32 + lane] = (lane < eff_k) ? w_top : 0ULL;
    __syncthreads();

    if (warp == 0) {
        if (lane >= eff_k) {
            w_top = 0ULL;
        }
#pragma unroll
        for (int w = 1; w < kWarps256; ++w) {
            const uint64_t other = s_warp_top[w * 32 + (31 - lane)];
            w_top = (w_top > other) ? w_top : other;
            w_top = warp_bitonic_merge_desc_u64(w_top, lane);
        }
        if (lane < eff_k) {
            const int32_t out_slot = (b * num_splits + split_id) * eff_k + lane;
            g_topk_part_key[out_slot] = static_cast<uint16_t>(w_top >> 32);
            g_topk_part_idx[out_slot] =
                static_cast<int32_t>(~static_cast<uint32_t>(w_top & 0xffffffffULL));
        }
    }
}

// Wave R1-B.2 Turbo: Split-Vocab Stage 2 (merge num_splits * eff_k sorted candidates, 0 B LMEM).
// SMEM = 2,048 B. Writes bit-identical descending out_ids / out_vals.
__global__ __launch_bounds__(kBlock256)
void topk_vocab_split_merge_kernel(
    const __half* __restrict__ logits,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_vals,
    int32_t batch_size,
    int32_t vocab_size,
    int32_t vocab_offset,
    int32_t top_k,
    int32_t num_splits) {
    __shared__ uint64_t s_warp_top[kWarps256 * 32];

    const int32_t b = static_cast<int32_t>(blockIdx.x);
    if (b >= batch_size) {
        return;
    }

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int32_t eff_k = (top_k < vocab_size) ? top_k : vocab_size;
    const int32_t row_part_base = b * num_splits;

    uint64_t w_top = 0ULL;
    bool first = true;
    for (int32_t s = warp; s < num_splits; s += kWarps256) {
        if (first) {
            if (lane < eff_k) {
                const int32_t slot = (row_part_base + s) * eff_k + lane;
                w_top = pack_topk_pair(g_topk_part_key[slot], g_topk_part_idx[slot]);
            } else {
                w_top = 0ULL;
            }
            first = false;
        } else {
            const int r_lane = 31 - lane;
            uint64_t other = 0ULL;
            if (r_lane < eff_k) {
                const int32_t slot = (row_part_base + s) * eff_k + r_lane;
                other = pack_topk_pair(g_topk_part_key[slot], g_topk_part_idx[slot]);
            }
            w_top = (w_top > other) ? w_top : other;
            w_top = warp_bitonic_merge_desc_u64(w_top, lane);
        }
    }

    s_warp_top[warp * 32 + lane] = (lane < eff_k) ? w_top : 0ULL;
    __syncthreads();

    if (warp == 0) {
        if (lane >= eff_k) {
            w_top = 0ULL;
        }
#pragma unroll
        for (int w = 1; w < kWarps256; ++w) {
            const uint64_t other = s_warp_top[w * 32 + (31 - lane)];
            w_top = (w_top > other) ? w_top : other;
            w_top = warp_bitonic_merge_desc_u64(w_top, lane);
        }
        if (lane < top_k) {
            const int64_t dst = static_cast<int64_t>(b) * top_k + lane;
            if (lane < eff_k) {
                const int32_t local_idx =
                    static_cast<int32_t>(~static_cast<uint32_t>(w_top & 0xffffffffULL));
                const __half* row = logits + static_cast<int64_t>(b) * vocab_size;
                out_ids[dst] = vocab_offset + local_idx;
                out_vals[dst] = __half2float(row[local_idx]);
            } else {
                out_ids[dst] = vocab_offset;
                out_vals[dst] = -CUDART_INF_F;
            }
        }
    }
}

__device__ __forceinline__ float splitmix64_uniform01(uint64_t seed) {
    uint64_t z = seed + 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z = z ^ (z >> 31);
    return static_cast<float>(z >> 40) * (1.0f / 16777216.0f);
}

__global__ __launch_bounds__(kBlock256)
void apply_rep_penalty_and_sample_fp16_kernel(
    __half* __restrict__ logits_inout,
    const int32_t* __restrict__ penalty_token_ids,
    const int32_t* __restrict__ penalty_lens,
    const float* __restrict__ rep_penalties,
    const float* __restrict__ temperatures,
    const int32_t* __restrict__ top_ks,
    const float* __restrict__ top_ps,
    const float* __restrict__ min_ps,
    const uint64_t* __restrict__ seeds,
    int32_t* __restrict__ out_token_ids,
    float* __restrict__ out_probs,
    int32_t* __restrict__ out_topk_ids,
    float* __restrict__ out_topk_vals,
    int32_t batch_size,
    int32_t vocab_size,
    int32_t vocab_offset,
    int32_t max_penalty_len,
    int32_t extract_k) {
    // SMEM: 2,048 + 4,096 + 64 = 6,208 B (<= 8 KiB), 0 B LMEM, 0 B STACK.
    __shared__ uint64_t s_top[kMaxRadixTopK];
    __shared__ uint64_t s_buf[kMaxRadixTopK * 2];
    __shared__ uint32_t s_meta[16];

    const int32_t b = static_cast<int32_t>(blockIdx.x);
    if (b >= batch_size) {
        return;
    }

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    __half* row = logits_inout + static_cast<int64_t>(b) * vocab_size;

    // Step 1: Duplicate-safe, race-free repetition penalty in-place over local vocab shard.
    if (penalty_token_ids != nullptr && penalty_lens != nullptr && rep_penalties != nullptr &&
        max_penalty_len > 0) {
        const float rp = rep_penalties[b];
        int32_t plen = penalty_lens[b];
        if (plen > max_penalty_len) {
            plen = max_penalty_len;
        }
        if (rp > 0.0f && rp != 1.0f && plen > 0) {
            const int32_t* p_row = penalty_token_ids + static_cast<int64_t>(b) * max_penalty_len;
            const float inv_rp = 1.0f / rp;
            for (int32_t p = tid; p < plen; p += kBlock256) {
                const int32_t tok = p_row[p];
                const int32_t local = tok - vocab_offset;
                if (local >= 0 && local < vocab_size) {
                    bool dup = false;
                    for (int32_t q = 0; q < p; ++q) {
                        if (p_row[q] == tok) {
                            dup = true;
                            break;
                        }
                    }
                    if (!dup) {
                        float v = __half2float(row[local]);
                        v = (v > 0.0f) ? (v * inv_rp) : (v * rp);
                        row[local] = __float2half_rn(v);
                    }
                }
            }
            __syncthreads();
        }
    }

    const bool do_extract = (out_topk_ids != nullptr && out_topk_vals != nullptr && extract_k > 0);
    const bool do_sample = (out_token_ids != nullptr);
    const float temp = (temperatures != nullptr) ? temperatures[b] : 0.0f;

    int32_t needed_k = 0;
    if (do_extract) {
        needed_k = (extract_k < kMaxRadixTopK) ? extract_k : kMaxRadixTopK;
    }
    int32_t sample_k = 0;
    if (do_sample && temp > 0.0f) {
        const int32_t req_k = (top_ks != nullptr) ? top_ks[b] : 0;
        sample_k = (req_k > 0 && req_k < kMaxRadixTopK) ? req_k : kMaxRadixTopK;
        if (sample_k > needed_k) {
            needed_k = sample_k;
        }
    }

    float* s_sorted_val = reinterpret_cast<float*>(s_buf);
    int32_t* s_sorted_idx = reinterpret_cast<int32_t*>(s_buf + 128);

    if (needed_k > 0) {
        const int32_t eff_k = (needed_k < vocab_size) ? needed_k : vocab_size;
        block_fp16_fast_topk_range(row, 0, vocab_size, eff_k, s_top, s_buf, s_meta);

        int32_t my_idx = 0;
        float my_val = -CUDART_INF_F;
        if (tid < eff_k) {
            my_idx = static_cast<int32_t>(~static_cast<uint32_t>(s_top[tid] & 0xffffffffULL));
            my_val = __half2float(row[my_idx]);
            s_sorted_idx[tid] = my_idx;
            s_sorted_val[tid] = my_val;
        }
        if (do_extract && tid < extract_k) {
            const int64_t dst = static_cast<int64_t>(b) * extract_k + tid;
            if (tid < eff_k) {
                out_topk_ids[dst] = vocab_offset + my_idx;
                out_topk_vals[dst] = my_val;
            } else {
                out_topk_ids[dst] = vocab_offset;
                out_topk_vals[dst] = -CUDART_INF_F;
            }
        }
        __syncthreads();

        if (do_sample) {
            if (temp <= 0.0f) {
                if (tid == 0) {
                    out_token_ids[b] = vocab_offset + ((eff_k > 0) ? s_sorted_idx[0] : 0);
                    if (out_probs != nullptr) {
                        out_probs[b] = 1.0f;
                    }
                }
            } else {
                const int32_t n_cand = (sample_k < eff_k) ? sample_k : eff_k;
                if (n_cand <= 0) {
                    if (tid == 0) {
                        out_token_ids[b] = vocab_offset;
                        if (out_probs != nullptr) {
                            out_probs[b] = 0.0f;
                        }
                    }
                } else {
                    // Parallel expf across all n_cand threads (fused softmax/LSE prep).
                    const float max_v = s_sorted_val[0];
                    const float inv_t = 1.0f / temp;
                    const float my_logit = (tid < n_cand) ? s_sorted_val[tid] : 0.0f;
                    __syncthreads();
                    if (tid < n_cand) {
                        float w = (my_logit == max_v) ? 1.0f : 0.0f;
                        if (my_logit != max_v && max_v > -CUDART_INF_F && max_v < CUDART_INF_F &&
                            my_logit > -CUDART_INF_F && my_logit < CUDART_INF_F) {
                            w = expf((my_logit - max_v) * inv_t);
                        }
                        s_sorted_val[tid] = w;
                    }
                    __syncthreads();

                    if (tid == 0) {
                        const float min_p = (min_ps != nullptr) ? min_ps[b] : 0.0f;
                        const float top_p = (top_ps != nullptr) ? top_ps[b] : 1.0f;
                        float total_w = 0.0f;
                        int32_t kept = 0;
                        for (int32_t i = 0; i < n_cand; ++i) {
                            const float w = s_sorted_val[i];
                            if (i > 0 && min_p > 0.0f && w < min_p) { break; }
                            total_w += w;
                            kept = i + 1;
                        }
                        if (top_p > 0.0f && top_p < 1.0f && kept > 1 && total_w > 0.0f) {
                            const float cutoff = top_p * total_w;
                            float cum = 0.0f;
                            int32_t new_kept = 0;
                            for (int32_t i = 0; i < kept; ++i) {
                                cum += s_sorted_val[i];
                                new_kept = i + 1;
                                if (cum >= cutoff) {
                                    break;
                                }
                            }
                            kept = new_kept;
                            total_w = cum;
                        }

                        const uint64_t seed = (seeds != nullptr) ? seeds[b] : 0ULL;
                        const float u = splitmix64_uniform01(seed);
                        const float target = u * total_w;
                        float acc = 0.0f;
                        int32_t chosen = kept - 1;
                        for (int32_t i = 0; i < kept; ++i) {
                            acc += s_sorted_val[i];
                            if (acc >= target) {
                                chosen = i;
                                break;
                            }
                        }
                        out_token_ids[b] = vocab_offset + s_sorted_idx[chosen];
                        if (out_probs != nullptr) {
                            out_probs[b] = (total_w > 0.0f) ? (s_sorted_val[chosen] / total_w) : 1.0f;
                        }
                    }
                }
            }
        }
        return;
    }

    // Fast path: greedy sample only (single-pass uint4 vectorized argmax).
    if (do_sample) {
        float best_val = -CUDART_INF_F;
        int32_t best_idx = INT_MAX;
        const uintptr_t row_addr = reinterpret_cast<uintptr_t>(row);
        if ((row_addr & 1u) == 0u) {
            const uint32_t rem_bytes = static_cast<uint32_t>(row_addr & 15u);
            int32_t pre_elems = (rem_bytes == 0u) ? 0 : static_cast<int32_t>((16u - rem_bytes) >> 1);
            if (pre_elems > vocab_size) {
                pre_elems = vocab_size;
            }
            if (tid < pre_elems) {
                argmax_update(__half2float(row[tid]), tid, best_val, best_idx);
            }
            const int32_t vec_start = pre_elems;
            const int32_t vec_count = (vocab_size - vec_start) >> 3;
            const uint4* vec_ptr = reinterpret_cast<const uint4*>(row + vec_start);
            for (int32_t v = tid; v < vec_count; v += kBlock256) {
                const uint4 raw = vec_ptr[v];
                const int32_t base_idx = vec_start + (v << 3);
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
            const int32_t tail_start = vec_start + (vec_count << 3);
            if (tail_start + tid < vocab_size) {
                argmax_update(__half2float(row[tail_start + tid]), tail_start + tid, best_val, best_idx);
            }
        } else {
            for (int32_t i = tid; i < vocab_size; i += kBlock256) {
                argmax_update(__half2float(row[i]), i, best_val, best_idx);
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, best_val, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, best_idx, off);
            argmax_update(ov, oi, best_val, best_idx);
        }
        if (lane == 0) {
            s_sorted_val[warp] = best_val;
            s_sorted_idx[warp] = best_idx;
        }
        __syncthreads();
        if (warp == 0) {
            float wv = (lane < kWarps256) ? s_sorted_val[lane] : -CUDART_INF_F;
            int32_t wi = (lane < kWarps256) ? s_sorted_idx[lane] : INT_MAX;
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, wv, off);
                const int32_t oi = __shfl_xor_sync(0xffffffffu, wi, off);
                argmax_update(ov, oi, wv, wi);
            }
            if (lane == 0) {
                out_token_ids[b] = vocab_offset + ((wi == INT_MAX) ? 0 : wi);
                if (out_probs != nullptr) {
                    out_probs[b] = 1.0f;
                }
            }
        }
    }
}

// =========================================================================
// 19. Wave 3.2: Zero-Copy Speculative GDN Conv1d (3+K) & PLE Dilated Conv (9+K)
// =========================================================================
template <bool SILU>
__global__ __launch_bounds__(kBlock256)
void gdn_causal_conv1d_spec_k4_kernel(
    const __half* __restrict__ x_in,
    const __half* __restrict__ weight,
    const __half* __restrict__ bias,
    __half* __restrict__ conv_state,
    const int32_t* __restrict__ state_indices,
    const int32_t* __restrict__ prev_accepted_slots,
    const int32_t* __restrict__ cu_seqlens,
    __half* __restrict__ y_out,
    int32_t num_seqs,
    int32_t tokens_per_seq,
    int32_t channels,
    int32_t state_buf_len) {
    const int32_t s = static_cast<int32_t>(blockIdx.x);
    const int32_t c = static_cast<int32_t>(blockIdx.y) * kBlock256 + threadIdx.x;
    if (s >= num_seqs || c >= channels) {
        return;
    }

    const int32_t q_start = (cu_seqlens != nullptr) ? cu_seqlens[s] : (s * tokens_per_seq);
    const int32_t q_end = (cu_seqlens != nullptr) ? cu_seqlens[s + 1] : ((s + 1) * tokens_per_seq);
    const int32_t seq_len = q_end - q_start;
    if (seq_len <= 0) {
        return;
    }

    const int32_t sidx = (state_indices != nullptr) ? state_indices[s] : s;
    const bool has_state = (conv_state != nullptr) && (sidx >= 0) && (state_buf_len >= 3);
    const int32_t prev_slot = (prev_accepted_slots != nullptr) ? prev_accepted_slots[s] : 0;
    const bool read_prev = has_state && (prev_slot >= 0) && (prev_slot + 3 <= state_buf_len);

    __half* slot_state = has_state
                             ? (conv_state + static_cast<int64_t>(sidx) * state_buf_len * channels)
                             : nullptr;

    // RAW-safe history load into registers before any state writes.
    const __half zero_h = __float2half_rn(0.0f);
    __half r0 = read_prev ? slot_state[static_cast<int64_t>(prev_slot + 0) * channels + c] : zero_h;
    __half r1 = read_prev ? slot_state[static_cast<int64_t>(prev_slot + 1) * channels + c] : zero_h;
    __half r2 = read_prev ? slot_state[static_cast<int64_t>(prev_slot + 2) * channels + c] : zero_h;

    if (has_state) {
        slot_state[static_cast<int64_t>(0) * channels + c] = r1;
        slot_state[static_cast<int64_t>(1) * channels + c] = r2;
    }

    const __half* w_row = weight + static_cast<int64_t>(c) * 4;
    const float w0 = __half2float(w_row[0]);
    const float w1 = __half2float(w_row[1]);
    const float w2 = __half2float(w_row[2]);
    const float w3 = __half2float(w_row[3]);
    const float b_val = (bias != nullptr) ? __half2float(bias[c]) : 0.0f;

    for (int32_t t = 0; t < seq_len; ++t) {
        const int64_t tok_off = static_cast<int64_t>(q_start + t) * channels + c;
        const __half x_h = x_in[tok_off];
        float acc = b_val + __half2float(r0) * w0 + __half2float(r1) * w1 +
                    __half2float(r2) * w2 + __half2float(x_h) * w3;
        if constexpr (SILU) {
            acc = silu_f32(acc);
        }
        y_out[tok_off] = __float2half_rn(acc);
        if (has_state && (2 + t) < state_buf_len) {
            slot_state[static_cast<int64_t>(2 + t) * channels + c] = x_h;
        }
        r0 = r1;
        r1 = r2;
        r2 = x_h;
    }
}

constexpr int kMaxSpecConvStateLen = 16;

template <bool SILU>
__global__ __launch_bounds__(kBlock256)
void gdn_causal_conv1d_spec_gen_kernel(
    const __half* __restrict__ x_in,
    const __half* __restrict__ weight,
    const __half* __restrict__ bias,
    __half* __restrict__ conv_state,
    const int32_t* __restrict__ state_indices,
    const int32_t* __restrict__ prev_accepted_slots,
    const int32_t* __restrict__ cu_seqlens,
    __half* __restrict__ y_out,
    int32_t num_seqs,
    int32_t tokens_per_seq,
    int32_t channels,
    int32_t kernel_size,
    int32_t state_buf_len) {
    __shared__ __half s_hist[kMaxSpecConvStateLen][kBlock256];

    const int32_t s = static_cast<int32_t>(blockIdx.x);
    const int32_t c = static_cast<int32_t>(blockIdx.y) * kBlock256 + threadIdx.x;
    if (s >= num_seqs || c >= channels) {
        return;
    }

    const int32_t q_start = (cu_seqlens != nullptr) ? cu_seqlens[s] : (s * tokens_per_seq);
    const int32_t q_end = (cu_seqlens != nullptr) ? cu_seqlens[s + 1] : ((s + 1) * tokens_per_seq);
    const int32_t seq_len = q_end - q_start;
    if (seq_len <= 0) {
        return;
    }

    const int32_t state_len = kernel_size - 1;
    const int32_t sidx = (state_indices != nullptr) ? state_indices[s] : s;
    const bool has_state = (conv_state != nullptr) && (sidx >= 0) && (state_len > 0) &&
                           (state_buf_len >= state_len);
    const int32_t prev_slot = (prev_accepted_slots != nullptr) ? prev_accepted_slots[s] : 0;
    const bool read_prev = has_state && (prev_slot >= 0) && (prev_slot + state_len <= state_buf_len);
    __half* slot_state = has_state
                             ? (conv_state + static_cast<int64_t>(sidx) * state_buf_len * channels)
                             : nullptr;

    const int tid = threadIdx.x;
    const __half zero_h = __float2half_rn(0.0f);
    for (int32_t j = 0; j < state_len; ++j) {
        s_hist[j][tid] = read_prev
                             ? slot_state[static_cast<int64_t>(prev_slot + j) * channels + c]
                             : zero_h;
    }

    const __half* w_row = weight + static_cast<int64_t>(c) * kernel_size;
    const float b_val = (bias != nullptr) ? __half2float(bias[c]) : 0.0f;

    for (int32_t t = 0; t < seq_len; ++t) {
        float acc = b_val;
        for (int32_t k = 0; k < kernel_size; ++k) {
            const int32_t h = t + k;
            const __half tap = (h < state_len)
                                   ? s_hist[h][tid]
                                   : x_in[static_cast<int64_t>(q_start + (h - state_len)) * channels + c];
            acc += __half2float(tap) * __half2float(w_row[k]);
        }
        if constexpr (SILU) {
            acc = silu_f32(acc);
        }
        y_out[static_cast<int64_t>(q_start + t) * channels + c] = __float2half_rn(acc);
    }

    if (has_state) {
        const int32_t write_len = ((state_len + seq_len - 1) < state_buf_len)
                                      ? (state_len + seq_len - 1)
                                      : state_buf_len;
        for (int32_t j = 0; j < write_len; ++j) {
            const int32_t m = j + 1;
            const __half val = (m < state_len)
                                   ? s_hist[m][tid]
                                   : x_in[static_cast<int64_t>(q_start + (m - state_len)) * channels + c];
            slot_state[static_cast<int64_t>(j) * channels + c] = val;
        }
    }
}

__global__ __launch_bounds__(kBlock256)
void ple_dilated_conv_spec_k4d3_kernel(
    const __half* __restrict__ conv_in,
    const __half* __restrict__ conv_w,
    __half* __restrict__ conv_state,
    const __half* __restrict__ gated_in,
    __half* __restrict__ hidden_inout,
    const int32_t* __restrict__ state_indices,
    const int32_t* __restrict__ prev_accepted_slots,
    const int32_t* __restrict__ cu_seqlens,
    int32_t num_seqs,
    int32_t tokens_per_seq,
    int32_t channels,
    int32_t state_buf_len) {
    const int32_t s = static_cast<int32_t>(blockIdx.x);
    const int32_t c = static_cast<int32_t>(blockIdx.y) * kBlock256 + threadIdx.x;
    if (s >= num_seqs || c >= channels) {
        return;
    }

    const int32_t q_start = (cu_seqlens != nullptr) ? cu_seqlens[s] : (s * tokens_per_seq);
    const int32_t q_end = (cu_seqlens != nullptr) ? cu_seqlens[s + 1] : ((s + 1) * tokens_per_seq);
    const int32_t seq_len = q_end - q_start;
    if (seq_len <= 0) {
        return;
    }

    const int32_t sidx = (state_indices != nullptr) ? state_indices[s] : s;
    const bool has_state = (conv_state != nullptr) && (sidx >= 0) && (state_buf_len >= 9);
    const int32_t prev_slot = (prev_accepted_slots != nullptr) ? prev_accepted_slots[s] : 0;
    const bool read_prev = has_state && (prev_slot >= 0) && (prev_slot + 9 <= state_buf_len);
    __half* slot_state = has_state
                             ? (conv_state + static_cast<int64_t>(sidx) * state_buf_len * channels)
                             : nullptr;

    // RAW-safe 9-slot history load into named scalar registers (0 B LMEM).
    const __half zero_h = __float2half_rn(0.0f);
    __half r0 = read_prev ? slot_state[static_cast<int64_t>(prev_slot + 0) * channels + c] : zero_h;
    __half r1 = read_prev ? slot_state[static_cast<int64_t>(prev_slot + 1) * channels + c] : zero_h;
    __half r2 = read_prev ? slot_state[static_cast<int64_t>(prev_slot + 2) * channels + c] : zero_h;
    __half r3 = read_prev ? slot_state[static_cast<int64_t>(prev_slot + 3) * channels + c] : zero_h;
    __half r4 = read_prev ? slot_state[static_cast<int64_t>(prev_slot + 4) * channels + c] : zero_h;
    __half r5 = read_prev ? slot_state[static_cast<int64_t>(prev_slot + 5) * channels + c] : zero_h;
    __half r6 = read_prev ? slot_state[static_cast<int64_t>(prev_slot + 6) * channels + c] : zero_h;
    __half r7 = read_prev ? slot_state[static_cast<int64_t>(prev_slot + 7) * channels + c] : zero_h;
    __half r8 = read_prev ? slot_state[static_cast<int64_t>(prev_slot + 8) * channels + c] : zero_h;

    if (has_state) {
        slot_state[static_cast<int64_t>(0) * channels + c] = r1;
        slot_state[static_cast<int64_t>(1) * channels + c] = r2;
        slot_state[static_cast<int64_t>(2) * channels + c] = r3;
        slot_state[static_cast<int64_t>(3) * channels + c] = r4;
        slot_state[static_cast<int64_t>(4) * channels + c] = r5;
        slot_state[static_cast<int64_t>(5) * channels + c] = r6;
        slot_state[static_cast<int64_t>(6) * channels + c] = r7;
        slot_state[static_cast<int64_t>(7) * channels + c] = r8;
    }

    const __half* w_row = conv_w + static_cast<int64_t>(c) * 4;
    const float w0 = __half2float(w_row[0]);
    const float w1 = __half2float(w_row[1]);
    const float w2 = __half2float(w_row[2]);
    const float w3 = __half2float(w_row[3]);

    for (int32_t t = 0; t < seq_len; ++t) {
        const int64_t tok_off = static_cast<int64_t>(q_start + t) * channels + c;
        const __half x_h = conv_in[tok_off];
        const float acc = __half2float(r0) * w0 + __half2float(r3) * w1 +
                          __half2float(r6) * w2 + __half2float(x_h) * w3;
        const float updated = __half2float(hidden_inout[tok_off]) +
                              __half2float(gated_in[tok_off]) + silu_f32(acc);
        hidden_inout[tok_off] = __float2half_rn(updated);
        if (has_state && (8 + t) < state_buf_len) {
            slot_state[static_cast<int64_t>(8 + t) * channels + c] = x_h;
        }
        r0 = r1;
        r1 = r2;
        r2 = r3;
        r3 = r4;
        r4 = r5;
        r5 = r6;
        r6 = r7;
        r7 = r8;
        r8 = x_h;
    }
}

__global__ __launch_bounds__(kBlock256)
void ple_dilated_conv_spec_gen_kernel(
    const __half* __restrict__ conv_in,
    const __half* __restrict__ conv_w,
    __half* __restrict__ conv_state,
    const __half* __restrict__ gated_in,
    __half* __restrict__ hidden_inout,
    const int32_t* __restrict__ state_indices,
    const int32_t* __restrict__ prev_accepted_slots,
    const int32_t* __restrict__ cu_seqlens,
    int32_t num_seqs,
    int32_t tokens_per_seq,
    int32_t channels,
    int32_t kernel_size,
    int32_t dilation,
    int32_t state_buf_len) {
    __shared__ __half s_hist[kMaxSpecConvStateLen][kBlock256];

    const int32_t s = static_cast<int32_t>(blockIdx.x);
    const int32_t c = static_cast<int32_t>(blockIdx.y) * kBlock256 + threadIdx.x;
    if (s >= num_seqs || c >= channels) {
        return;
    }

    const int32_t q_start = (cu_seqlens != nullptr) ? cu_seqlens[s] : (s * tokens_per_seq);
    const int32_t q_end = (cu_seqlens != nullptr) ? cu_seqlens[s + 1] : ((s + 1) * tokens_per_seq);
    const int32_t seq_len = q_end - q_start;
    if (seq_len <= 0) {
        return;
    }

    const int32_t state_len = (kernel_size - 1) * dilation;
    const int32_t sidx = (state_indices != nullptr) ? state_indices[s] : s;
    const bool has_state = (conv_state != nullptr) && (sidx >= 0) && (state_len > 0) &&
                           (state_buf_len >= state_len);
    const int32_t prev_slot = (prev_accepted_slots != nullptr) ? prev_accepted_slots[s] : 0;
    const bool read_prev = has_state && (prev_slot >= 0) && (prev_slot + state_len <= state_buf_len);
    __half* slot_state = has_state
                             ? (conv_state + static_cast<int64_t>(sidx) * state_buf_len * channels)
                             : nullptr;

    const int tid = threadIdx.x;
    const __half zero_h = __float2half_rn(0.0f);
    for (int32_t j = 0; j < state_len; ++j) {
        s_hist[j][tid] = read_prev
                             ? slot_state[static_cast<int64_t>(prev_slot + j) * channels + c]
                             : zero_h;
    }

    const __half* w_row = conv_w + static_cast<int64_t>(c) * kernel_size;
    for (int32_t t = 0; t < seq_len; ++t) {
        float acc = 0.0f;
        for (int32_t k = 0; k < kernel_size; ++k) {
            const int32_t h = t + k * dilation;
            const __half tap = (h < state_len)
                                   ? s_hist[h][tid]
                                   : conv_in[static_cast<int64_t>(q_start + (h - state_len)) * channels + c];
            acc += __half2float(w_row[k]) * __half2float(tap);
        }
        const int64_t tok_off = static_cast<int64_t>(q_start + t) * channels + c;
        const float updated = __half2float(hidden_inout[tok_off]) +
                              __half2float(gated_in[tok_off]) + silu_f32(acc);
        hidden_inout[tok_off] = __float2half_rn(updated);
    }

    if (has_state) {
        const int32_t write_len = ((state_len + seq_len - 1) < state_buf_len)
                                      ? (state_len + seq_len - 1)
                                      : state_buf_len;
        for (int32_t j = 0; j < write_len; ++j) {
            const int32_t m = j + 1;
            const __half val = (m < state_len)
                                   ? s_hist[m][tid]
                                   : conv_in[static_cast<int64_t>(q_start + (m - state_len)) * channels + c];
            slot_state[static_cast<int64_t>(j) * channels + c] = val;
        }
    }
}

}  // namespace

// =========================================================================
// Extern "C" ABI v1 Section 10 Entry Points
// =========================================================================

extern "C" Sm75Status sm75_embedding_lookup_hc_fp16(
    const void* embed_table, const int32_t* token_ids, void* out_hc_streams,
    int64_t num_tokens, int32_t hidden_size, int32_t hc_count, Sm75Stream stream) {
    if (!embed_table || !token_ids || !out_hc_streams ||
        num_tokens < 0 || hidden_size <= 0 || hc_count <= 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (num_tokens == 0) {
        return SM75_OK;
    }
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    if ((hidden_size % 8) == 0 && is_aligned_16(embed_table) && is_aligned_16(out_hc_streams)) {
        const int32_t hidden_vec8 = hidden_size / 8;
        const dim3 grid(static_cast<unsigned int>(num_tokens),
                        static_cast<unsigned int>((hidden_vec8 + kBlock256 - 1) / kBlock256));
        embedding_lookup_hc_vec8_kernel<<<grid, kBlock256, 0, cu_stream>>>(
            static_cast<const uint4*>(embed_table),
            token_ids,
            static_cast<uint4*>(out_hc_streams),
            num_tokens,
            hidden_vec8,
            hc_count);
    } else {
        const dim3 grid(static_cast<unsigned int>(num_tokens),
                        static_cast<unsigned int>((hidden_size + kBlock256 - 1) / kBlock256));
        embedding_lookup_hc_scalar_kernel<<<grid, kBlock256, 0, cu_stream>>>(
            static_cast<const __half*>(embed_table),
            token_ids,
            static_cast<__half*>(out_hc_streams),
            num_tokens,
            hidden_size,
            hc_count);
    }
    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}
extern "C" Sm75Status sm75_hc_combine_norm_fp16(
    const void* residual,
    const void* block_out,
    const void* inj_logits,
    const void* norm_w,
    void* out_res,
    void* out_xn,
    int64_t num_tokens, int32_t hidden_size, int32_t hc_count, float eps, Sm75Stream stream) {
    if (!residual || num_tokens < 0 || hidden_size <= 0 || hc_count <= 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (out_xn != nullptr && norm_w == nullptr) {
        return SM75_ERR_INVALID_ARG;
    }
    if (num_tokens == 0 || (out_res == nullptr && out_xn == nullptr)) {
        return SM75_OK;
    }
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    const dim3 grid(static_cast<unsigned int>(num_tokens), static_cast<unsigned int>(hc_count));
    const bool aligned_h2 =
        ((hidden_size % 2) == 0) &&
        is_aligned_4(residual) &&
        (block_out == nullptr || is_aligned_4(block_out)) &&
        (norm_w == nullptr || is_aligned_4(norm_w)) &&
        (out_res == nullptr || is_aligned_4(out_res)) &&
        (out_xn == nullptr || is_aligned_4(out_xn));

    if (aligned_h2) {
        hc_combine_norm_half2_kernel<<<grid, kBlock256, 0, cu_stream>>>(
            static_cast<const __half2*>(residual),
            static_cast<const __half2*>(block_out),
            static_cast<const __half*>(inj_logits),
            static_cast<const __half2*>(norm_w),
            static_cast<__half2*>(out_res),
            static_cast<__half2*>(out_xn),
            num_tokens,
            hidden_size,
            hc_count,
            eps);
    } else {
        hc_combine_norm_scalar_kernel<<<grid, kBlock256, 0, cu_stream>>>(
            static_cast<const __half*>(residual),
            static_cast<const __half*>(block_out),
            static_cast<const __half*>(inj_logits),
            static_cast<const __half*>(norm_w),
            static_cast<__half*>(out_res),
            static_cast<__half*>(out_xn),
            num_tokens,
            hidden_size,
            hc_count,
            eps);
    }
    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}
extern "C" Sm75Status sm75_hc_silu_div_fp16(
    const void* x_in, void* y_out, int64_t num_tokens, int32_t dim,
    int32_t hc_count, Sm75Stream stream) {
    if (!x_in || !y_out || num_tokens < 0 || dim <= 0 || hc_count <= 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (num_tokens == 0) {
        return SM75_OK;
    }
    const int64_t total = num_tokens * static_cast<int64_t>(dim);
    const float f_hc = static_cast<float>(hc_count);
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);

    if ((total % 2) == 0 && is_aligned_4(x_in) && is_aligned_4(y_out)) {
        const int64_t total_h2 = total >> 1;
        const int64_t blocks = (total_h2 + kBlock256 - 1) / kBlock256;
        const unsigned int grid_x = static_cast<unsigned int>(blocks > 65535 ? 65535 : blocks);
        hc_silu_div_half2_kernel<<<grid_x, kBlock256, 0, cu_stream>>>(
            static_cast<const __half2*>(x_in),
            static_cast<__half2*>(y_out),
            total_h2,
            f_hc);
    } else {
        const int64_t blocks = (total + kBlock256 - 1) / kBlock256;
        const unsigned int grid_x = static_cast<unsigned int>(blocks > 65535 ? 65535 : blocks);
        hc_silu_div_scalar_kernel<<<grid_x, kBlock256, 0, cu_stream>>>(
            static_cast<const __half*>(x_in),
            static_cast<__half*>(y_out),
            total,
            f_hc);
    }
    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}
extern "C" Sm75Status sm75_hc_gate_mix_fp16(
    const void* xn, const void* gate, void* block_out,
    int64_t num_tokens, int32_t hidden_size, int32_t hc_count, Sm75Stream stream) {
    if (!xn || !gate || !block_out || num_tokens < 0 || hidden_size <= 0 || hc_count <= 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (num_tokens == 0) {
        return SM75_OK;
    }
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    if ((hidden_size % 2) == 0 && is_aligned_4(xn) && is_aligned_4(gate) && is_aligned_4(block_out)) {
        const int32_t half2_n = hidden_size >> 1;
        const dim3 grid(static_cast<unsigned int>(num_tokens),
                        static_cast<unsigned int>((half2_n + kBlock256 - 1) / kBlock256));
        hc_gate_mix_half2_kernel<<<grid, kBlock256, 0, cu_stream>>>(
            static_cast<const __half2*>(xn),
            static_cast<const __half2*>(gate),
            static_cast<__half2*>(block_out),
            num_tokens,
            half2_n,
            hc_count);
    } else {
        const dim3 grid(static_cast<unsigned int>(num_tokens),
                        static_cast<unsigned int>((hidden_size + kBlock256 - 1) / kBlock256));
        hc_gate_mix_scalar_kernel<<<grid, kBlock256, 0, cu_stream>>>(
            static_cast<const __half*>(xn),
            static_cast<const __half*>(gate),
            static_cast<__half*>(block_out),
            num_tokens,
            hidden_size,
            hc_count);
    }
    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}
extern "C" Sm75Status sm75_ple_gate_fp16(
    const void* key,
    const void* value,
    const void* hidden,
    const void* norm_key_w,
    const void* norm_query_w,
    const void* norm_conv_w,
    void* gated_out,
    void* conv_in_out,
    int64_t num_tokens, int32_t hidden_size, int32_t hc_count, float eps, Sm75Stream stream) {
    if (!key || !value || !hidden || !norm_key_w || !norm_query_w || !norm_conv_w ||
        !gated_out || !conv_in_out || num_tokens < 0 || hidden_size <= 0 || hc_count <= 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (num_tokens == 0) {
        return SM75_OK;
    }
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    const dim3 grid(static_cast<unsigned int>(num_tokens), static_cast<unsigned int>(hc_count));
    const bool aligned_h2 =
        ((hidden_size % 2) == 0) &&
        is_aligned_4(key) && is_aligned_4(value) && is_aligned_4(hidden) &&
        is_aligned_4(norm_key_w) && is_aligned_4(norm_query_w) && is_aligned_4(norm_conv_w) &&
        is_aligned_4(gated_out) && is_aligned_4(conv_in_out);

    if (aligned_h2) {
        ple_gate_half2_kernel<<<grid, kBlock256, 0, cu_stream>>>(
            static_cast<const __half2*>(key),
            static_cast<const __half2*>(value),
            static_cast<const __half2*>(hidden),
            static_cast<const __half2*>(norm_key_w),
            static_cast<const __half2*>(norm_query_w),
            static_cast<const __half2*>(norm_conv_w),
            static_cast<__half2*>(gated_out),
            static_cast<__half2*>(conv_in_out),
            num_tokens,
            hidden_size,
            hc_count,
            eps);
    } else {
        ple_gate_scalar_kernel<<<grid, kBlock256, 0, cu_stream>>>(
            static_cast<const __half*>(key),
            static_cast<const __half*>(value),
            static_cast<const __half*>(hidden),
            static_cast<const __half*>(norm_key_w),
            static_cast<const __half*>(norm_query_w),
            static_cast<const __half*>(norm_conv_w),
            static_cast<__half*>(gated_out),
            static_cast<__half*>(conv_in_out),
            num_tokens,
            hidden_size,
            hc_count,
            eps);
    }
    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}
extern "C" Sm75Status sm75_ple_dilated_conv_add_fp16(
    const void* conv_in,
    const void* conv_w,
    void* conv_state,
    const void* gated_in,
    void* hidden_inout,
    const int32_t* state_indices,
    const int32_t* cu_seqlens,
    int32_t num_tokens, int32_t num_seqs, int32_t channels,
    int32_t kernel_size, int32_t dilation, int32_t is_prefill, Sm75Stream stream) {
    if (!conv_in || !conv_w || !gated_in || !hidden_inout ||
        num_tokens < 0 || num_seqs < 0 || channels <= 0 || kernel_size <= 0 || dilation <= 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (num_tokens == 0 || num_seqs == 0) {
        return SM75_OK;
    }
    if (is_prefill != 0 && num_seqs > 1 && cu_seqlens == nullptr) {
        return SM75_ERR_INVALID_ARG;
    }
    if (is_prefill == 0 && num_seqs != num_tokens) {
        return SM75_ERR_INVALID_ARG;
    }

    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    const dim3 grid(static_cast<unsigned int>(num_seqs),
                    static_cast<unsigned int>((channels + kBlock256 - 1) / kBlock256));

    if (is_prefill == 0) {
        ple_dilated_conv_add_decode_kernel<<<grid, kBlock256, 0, cu_stream>>>(
            static_cast<const __half*>(conv_in),
            static_cast<const __half*>(conv_w),
            static_cast<__half*>(conv_state),
            static_cast<const __half*>(gated_in),
            static_cast<__half*>(hidden_inout),
            state_indices,
            num_seqs,
            channels,
            kernel_size,
            dilation);
    } else if (kernel_size == 4) {
        ple_dilated_conv_add_prefill_kernel<4><<<grid, kBlock256, 0, cu_stream>>>(
            static_cast<const __half*>(conv_in),
            static_cast<const __half*>(conv_w),
            static_cast<__half*>(conv_state),
            static_cast<const __half*>(gated_in),
            static_cast<__half*>(hidden_inout),
            state_indices,
            cu_seqlens,
            num_tokens,
            num_seqs,
            channels,
            kernel_size,
            dilation);
    } else {
        ple_dilated_conv_add_prefill_kernel<0><<<grid, kBlock256, 0, cu_stream>>>(
            static_cast<const __half*>(conv_in),
            static_cast<const __half*>(conv_w),
            static_cast<__half*>(conv_state),
            static_cast<const __half*>(gated_in),
            static_cast<__half*>(hidden_inout),
            state_indices,
            cu_seqlens,
            num_tokens,
            num_seqs,
            channels,
            kernel_size,
            dilation);
    }
    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}
extern "C" Sm75Status sm75_gdn_split_l2norm_fp16(
    const void* conv_qkv, void* q_out, void* k_out, void* v_out,
    int64_t num_tokens, int32_t q_heads, int32_t v_heads, int32_t head_dim,
    float eps, Sm75Stream stream) {
    if (!conv_qkv || !q_out || !k_out || !v_out ||
        num_tokens < 0 || q_heads <= 0 || v_heads <= 0 || head_dim <= 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (num_tokens == 0) {
        return SM75_OK;
    }
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    const int32_t total_heads = 2 * q_heads + v_heads;
    const dim3 grid(static_cast<unsigned int>(num_tokens),
                    static_cast<unsigned int>((total_heads + kWarps128 - 1) / kWarps128));
    if (head_dim == 128 &&
        is_aligned_8(conv_qkv) && is_aligned_8(q_out) && is_aligned_8(k_out) && is_aligned_8(v_out)) {
        gdn_split_l2norm_d128_kernel<<<grid, kBlock128, 0, cu_stream>>>(
            static_cast<const uint2*>(conv_qkv),
            static_cast<uint2*>(q_out),
            static_cast<uint2*>(k_out),
            static_cast<uint2*>(v_out),
            num_tokens,
            q_heads,
            v_heads,
            eps);
    } else {
        gdn_split_l2norm_general_kernel<<<grid, kBlock128, 0, cu_stream>>>(
            static_cast<const __half*>(conv_qkv),
            static_cast<__half*>(q_out),
            static_cast<__half*>(k_out),
            static_cast<__half*>(v_out),
            num_tokens,
            q_heads,
            v_heads,
            head_dim,
            eps);
    }
    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}
template <bool USE_SIGMOID>
static Sm75Status launch_gdn_rmsnorm_gate_fp16(
    const void* o_in, const void* z_in, const void* norm_w, void* out,
    int64_t num_tokens, int32_t v_heads, int32_t head_dim, float eps, Sm75Stream stream) {
    if (!o_in || !z_in || !norm_w || !out ||
        num_tokens < 0 || v_heads <= 0 || head_dim <= 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (num_tokens == 0) {
        return SM75_OK;
    }
    const int64_t total_rows = num_tokens * static_cast<int64_t>(v_heads);
    const unsigned int grid_x = static_cast<unsigned int>((total_rows + kWarps128 - 1) / kWarps128);
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    if (head_dim == 128 &&
        is_aligned_8(o_in) && is_aligned_8(z_in) && is_aligned_8(norm_w) && is_aligned_8(out)) {
        gdn_rmsnorm_gate_d128_kernel<USE_SIGMOID><<<grid_x, kBlock128, 0, cu_stream>>>(
            static_cast<const uint2*>(o_in),
            static_cast<const uint2*>(z_in),
            static_cast<const uint2*>(norm_w),
            static_cast<uint2*>(out),
            total_rows,
            eps);
    } else {
        gdn_rmsnorm_gate_general_kernel<USE_SIGMOID><<<grid_x, kBlock128, 0, cu_stream>>>(
            static_cast<const __half*>(o_in),
            static_cast<const __half*>(z_in),
            static_cast<const __half*>(norm_w),
            static_cast<__half*>(out),
            total_rows,
            head_dim,
            eps);
    }
    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}
extern "C" Sm75Status sm75_gdn_rmsnorm_silu_gate_fp16(
    const void* o_in, const void* z_in, const void* norm_w, void* out,
    int64_t num_tokens, int32_t v_heads, int32_t head_dim, float eps, Sm75Stream stream) {
    return launch_gdn_rmsnorm_gate_fp16<false>(
        o_in, z_in, norm_w, out, num_tokens, v_heads, head_dim, eps, stream);
}

extern "C" Sm75Status sm75_gdn_rmsnorm_sigmoid_gate_fp16(
    const void* o_in, const void* z_in, const void* norm_w, void* out,
    int64_t num_tokens, int32_t v_heads, int32_t head_dim, float eps, Sm75Stream stream) {
    return launch_gdn_rmsnorm_gate_fp16<true>(
        o_in, z_in, norm_w, out, num_tokens, v_heads, head_dim, eps, stream);
}

extern "C" Sm75Status sm75_qsa_split_qgate_fp16(
    const void* q_gate_in, void* q_out, void* gate_out,
    int64_t num_tokens, int32_t num_heads, int32_t head_dim, Sm75Stream stream) {
    if (!q_gate_in || !q_out || !gate_out ||
        num_tokens < 0 || num_heads <= 0 || head_dim <= 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (num_tokens == 0) {
        return SM75_OK;
    }
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    const dim3 grid(static_cast<unsigned int>(num_tokens),
                    static_cast<unsigned int>((num_heads + kWarps128 - 1) / kWarps128));
    if ((head_dim % 8) == 0 &&
        is_aligned_16(q_gate_in) && is_aligned_16(q_out) && is_aligned_16(gate_out)) {
        qsa_split_qgate_vec8_kernel<<<grid, kBlock128, 0, cu_stream>>>(
            static_cast<const uint4*>(q_gate_in),
            static_cast<uint4*>(q_out),
            static_cast<uint4*>(gate_out),
            num_tokens,
            num_heads,
            head_dim / 8);
    } else {
        qsa_split_qgate_scalar_kernel<<<grid, kBlock128, 0, cu_stream>>>(
            static_cast<const __half*>(q_gate_in),
            static_cast<__half*>(q_out),
            static_cast<__half*>(gate_out),
            num_tokens,
            num_heads,
            head_dim);
    }
    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}
extern "C" Sm75Status sm75_qsa_neox_partial_rope_fp16(
    void* q_inout, void* k_inout, const int32_t* positions,
    int64_t num_tokens, int32_t num_q_heads, int32_t num_k_heads,
    int32_t head_dim, int32_t rotary_dim, float rope_theta, Sm75Stream stream) {
    if (!positions || num_tokens < 0 || num_q_heads < 0 || num_k_heads < 0 ||
        head_dim <= 0 || rotary_dim < 0 || rotary_dim > head_dim ||
        (rotary_dim % 2) != 0 || rope_theta <= 0.0f) {
        return SM75_ERR_INVALID_ARG;
    }
    if (num_tokens == 0 || rotary_dim == 0 ||
        ((q_inout == nullptr || num_q_heads == 0) && (k_inout == nullptr || num_k_heads == 0))) {
        return SM75_OK;
    }
    const double neg_2_log2_theta_over_rot =
        -2.0 * std::log2(static_cast<double>(rope_theta)) / static_cast<double>(rotary_dim);
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    const dim3 grid(static_cast<unsigned int>(num_tokens));
    qsa_neox_partial_rope_fp16_kernel<<<grid, kBlock256, 0, cu_stream>>>(
        static_cast<__half*>(q_inout),
        static_cast<__half*>(k_inout),
        positions,
        num_tokens,
        num_q_heads,
        num_k_heads,
        head_dim,
        rotary_dim >> 1,
        neg_2_log2_theta_over_rot);
    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}
extern "C" Sm75Status sm75_moe_align_ep_tokens(
    const int32_t* topk_ids,
    uint32_t* sorted_ids,
    uint32_t* expert_ids,
    uint32_t* num_tokens_padded,
    int32_t num_tokens, int32_t top_k, int32_t expert_start,
    int32_t num_local_experts, int32_t block_size, Sm75Stream stream) {
    if (!sorted_ids || !expert_ids || !num_tokens_padded ||
        num_tokens < 0 || top_k <= 0 ||
        num_local_experts <= 0 || num_local_experts > kMaxLocalExperts || block_size <= 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (num_tokens > 0 && !topk_ids) {
        return SM75_ERR_INVALID_ARG;
    }
    const int32_t total_routes = num_tokens * top_k;
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    moe_align_ep_tokens_kernel<<<1, kBlock256, 0, cu_stream>>>(
        topk_ids,
        sorted_ids,
        expert_ids,
        num_tokens_padded,
        total_routes,
        expert_start,
        num_local_experts,
        block_size);
    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}
extern "C" Sm75Status sm75_moe_scatter_add_shared_fp16(
    const void* moe_w2_out,
    const int32_t* topk_ids,
    const void* shared_out,
    const void* shared_gate_logit,
    void* out_hidden,
    int64_t num_tokens, int32_t top_k, int32_t hidden_size,
    int32_t expert_start, int32_t num_local_experts, Sm75Stream stream) {
    if (!moe_w2_out || !topk_ids || !out_hidden ||
        num_tokens < 0 || top_k <= 0 || hidden_size <= 0 || num_local_experts < 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (num_tokens == 0) {
        return SM75_OK;
    }
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    const bool aligned_h2 =
        ((hidden_size % 2) == 0) &&
        is_aligned_4(moe_w2_out) &&
        (shared_out == nullptr || is_aligned_4(shared_out)) &&
        is_aligned_4(out_hidden);

    if (aligned_h2) {
        const int32_t half2_n = hidden_size >> 1;
        const dim3 grid(static_cast<unsigned int>(num_tokens),
                        static_cast<unsigned int>((half2_n + kBlock256 - 1) / kBlock256));
        moe_scatter_add_shared_half2_kernel<<<grid, kBlock256, 0, cu_stream>>>(
            static_cast<const __half2*>(moe_w2_out),
            topk_ids,
            static_cast<const __half2*>(shared_out),
            static_cast<const __half*>(shared_gate_logit),
            static_cast<__half2*>(out_hidden),
            num_tokens,
            top_k,
            half2_n,
            expert_start,
            num_local_experts);
    } else {
        const dim3 grid(static_cast<unsigned int>(num_tokens),
                        static_cast<unsigned int>((hidden_size + kBlock256 - 1) / kBlock256));
        moe_scatter_add_shared_scalar_kernel<<<grid, kBlock256, 0, cu_stream>>>(
            static_cast<const __half*>(moe_w2_out),
            topk_ids,
            static_cast<const __half*>(shared_out),
            static_cast<const __half*>(shared_gate_logit),
            static_cast<__half*>(out_hidden),
            num_tokens,
            top_k,
            hidden_size,
            expert_start,
            num_local_experts);
    }
    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}
extern "C" Sm75Status sm75_argmax_with_val_fp16(
    const void* logits, int32_t* out_ids, float* out_vals,
    int32_t batch_size, int32_t vocab_size, int32_t vocab_offset, Sm75Stream stream) {
    if (!logits || !out_ids || !out_vals || batch_size < 0 || vocab_size <= 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (batch_size == 0) {
        return SM75_OK;
    }
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    const dim3 grid(static_cast<unsigned int>(batch_size));
    if ((vocab_size % 8) == 0 && is_aligned_16(logits)) {
        argmax_with_val_vec8_kernel<<<grid, kBlock256, 0, cu_stream>>>(
            static_cast<const uint4*>(logits),
            out_ids,
            out_vals,
            batch_size,
            vocab_size / 8,
            vocab_offset);
    } else {
        argmax_with_val_scalar_kernel<<<grid, kBlock256, 0, cu_stream>>>(
            static_cast<const __half*>(logits),
            out_ids,
            out_vals,
            batch_size,
            vocab_size,
            vocab_offset);
    }
    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}
extern "C" Sm75Status sm75_fp8_dequant_f16(
    const uint8_t* src_fp8, const void* scale_inv, int32_t scale_is_bf16,
    void* dst_f16, int32_t rows, int32_t cols, int32_t block_r, int32_t block_c,
    Sm75Stream stream) {
    if (!src_fp8 || !scale_inv || !dst_f16 ||
        rows < 0 || cols < 0 || block_r <= 0 || block_c <= 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (rows == 0 || cols == 0) {
        return SM75_OK;
    }
    const int32_t num_c_blocks = (cols + block_c - 1) / block_c;
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    const bool use_vec4 =
        ((cols % 4) == 0) && ((block_c % 4) == 0) &&
        is_aligned_4(src_fp8) && is_aligned_8(dst_f16);

    if (use_vec4) {
        const int32_t cols_vec4 = cols >> 2;
        const dim3 grid(static_cast<unsigned int>(rows),
                        static_cast<unsigned int>((cols_vec4 + kBlock256 - 1) / kBlock256));
        if (scale_is_bf16 != 0) {
            fp8_dequant_f16_vec4_kernel<true><<<grid, kBlock256, 0, cu_stream>>>(
                reinterpret_cast<const uint32_t*>(src_fp8),
                scale_inv,
                static_cast<uint2*>(dst_f16),
                rows,
                cols_vec4,
                block_r,
                block_c,
                num_c_blocks);
        } else {
            fp8_dequant_f16_vec4_kernel<false><<<grid, kBlock256, 0, cu_stream>>>(
                reinterpret_cast<const uint32_t*>(src_fp8),
                scale_inv,
                static_cast<uint2*>(dst_f16),
                rows,
                cols_vec4,
                block_r,
                block_c,
                num_c_blocks);
        }
    } else {
        const dim3 grid(static_cast<unsigned int>(rows),
                        static_cast<unsigned int>((cols + kBlock256 - 1) / kBlock256));
        if (scale_is_bf16 != 0) {
            fp8_dequant_f16_scalar_kernel<true><<<grid, kBlock256, 0, cu_stream>>>(
                src_fp8,
                scale_inv,
                static_cast<__half*>(dst_f16),
                rows,
                cols,
                block_r,
                block_c,
                num_c_blocks);
        } else {
            fp8_dequant_f16_scalar_kernel<false><<<grid, kBlock256, 0, cu_stream>>>(
                src_fp8,
                scale_inv,
                static_cast<__half*>(dst_f16),
                rows,
                cols,
                block_r,
                block_c,
                num_c_blocks);
        }
    }
    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}

// =========================================================================
// Extern "C" Section 11 Entry Points (Waves 1.5, 2.3-2.5, 3.2)
// =========================================================================

extern "C" Sm75Status sm75_moe_align_ep_compact(
    const int32_t* topk_ids,
    const float* topk_weights,
    uint32_t* sorted_ids,
    uint32_t* expert_ids,
    uint32_t* num_tokens_padded,
    uint32_t* num_local_routes,
    int32_t* token_compact_slots,
    int32_t* compact_src_tokens,
    float* compact_weights,
    uint32_t* workspace,
    int32_t num_tokens,
    int32_t top_k,
    int32_t expert_start,
    int32_t num_local_experts,
    int32_t block_size,
    int32_t compact_cap,
    Sm75Stream stream) {
    if (!sorted_ids || !expert_ids || !num_tokens_padded || !num_local_routes ||
        !token_compact_slots || num_tokens < 0 || top_k <= 0 ||
        num_local_experts <= 0 || num_local_experts > kMaxLocalExperts || block_size <= 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (num_tokens > 0 && !topk_ids) {
        return SM75_ERR_INVALID_ARG;
    }
    const int32_t total_routes = num_tokens * top_k;
    const uint32_t eff_cap = static_cast<uint32_t>((compact_cap > 0) ? compact_cap : total_routes);
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);

    if (workspace == nullptr || total_routes <= 2048) {
        moe_align_ep_compact_single_cta_kernel<<<1, kBlock256, 0, cu_stream>>>(
            topk_ids,
            topk_weights,
            sorted_ids,
            expert_ids,
            num_tokens_padded,
            num_local_routes,
            token_compact_slots,
            compact_src_tokens,
            compact_weights,
            total_routes,
            top_k,
            expert_start,
            num_local_experts,
            block_size,
            eff_cap);
        return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
    }

    uint32_t* ws_counts = workspace;
    uint32_t* ws_pad_off = workspace + num_local_experts;
    uint32_t* ws_cmp_off = workspace + 2 * num_local_experts;

    if (cudaMemsetAsync(ws_counts, 0, static_cast<size_t>(num_local_experts) * sizeof(uint32_t),
                        cu_stream) != cudaSuccess) {
        return SM75_ERR_CUDA;
    }

    int32_t grid_x = (total_routes + 1023) / 1024;
    if (grid_x < 1) {
        grid_x = 1;
    } else if (grid_x > 64) {
        grid_x = 64;
    }

    moe_align_ep_compact_hist_kernel<<<static_cast<unsigned int>(grid_x), kBlock256, 0, cu_stream>>>(
        topk_ids, ws_counts, total_routes, expert_start, num_local_experts);
    if (cudaGetLastError() != cudaSuccess) {
        return SM75_ERR_CUDA;
    }

    moe_align_ep_compact_prefix_kernel<<<1, kBlock256, 0, cu_stream>>>(
        ws_counts,
        ws_pad_off,
        ws_cmp_off,
        sorted_ids,
        expert_ids,
        num_tokens_padded,
        num_local_routes,
        num_local_experts,
        block_size,
        eff_cap);
    if (cudaGetLastError() != cudaSuccess) {
        return SM75_ERR_CUDA;
    }

    moe_align_ep_compact_scatter_kernel<<<
        static_cast<unsigned int>(grid_x), kBlock256, 0, cu_stream>>>(
        topk_ids,
        topk_weights,
        ws_counts,
        ws_pad_off,
        ws_cmp_off,
        num_local_routes,
        sorted_ids,
        token_compact_slots,
        compact_src_tokens,
        compact_weights,
        total_routes,
        top_k,
        expert_start,
        num_local_experts);
    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_moe_gather_compact_fp16(
    const void* x_in,
    const int32_t* compact_src_tokens,
    const uint32_t* num_local_routes,
    void* a_compact_out,
    int32_t compact_cap,
    int32_t hidden_size,
    Sm75Stream stream) {
    if (!x_in || !compact_src_tokens || !num_local_routes || !a_compact_out ||
        compact_cap < 0 || hidden_size <= 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (compact_cap == 0) {
        return SM75_OK;
    }
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    if ((hidden_size % 8) == 0 && is_aligned_16(x_in) && is_aligned_16(a_compact_out)) {
        const int32_t hidden_vec8 = hidden_size >> 3;
        const dim3 grid(static_cast<unsigned int>(compact_cap),
                        static_cast<unsigned int>((hidden_vec8 + kBlock256 - 1) / kBlock256));
        moe_gather_compact_vec8_kernel<<<grid, kBlock256, 0, cu_stream>>>(
            static_cast<const uint4*>(x_in),
            compact_src_tokens,
            num_local_routes,
            static_cast<uint4*>(a_compact_out),
            compact_cap,
            hidden_vec8);
    } else {
        const dim3 grid(static_cast<unsigned int>(compact_cap),
                        static_cast<unsigned int>((hidden_size + kBlock256 - 1) / kBlock256));
        moe_gather_compact_scalar_kernel<<<grid, kBlock256, 0, cu_stream>>>(
            static_cast<const __half*>(x_in),
            compact_src_tokens,
            num_local_routes,
            static_cast<__half*>(a_compact_out),
            compact_cap,
            hidden_size);
    }
    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_silu_and_mul_compact_fp16(
    const void* gate_up,
    void* out,
    const uint32_t* num_local_routes,
    int32_t compact_cap,
    int32_t inter_size,
    Sm75Stream stream) {
    if (!gate_up || !out || !num_local_routes || compact_cap < 0 || inter_size <= 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (compact_cap == 0) {
        return SM75_OK;
    }
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    if ((inter_size % 8) == 0 && is_aligned_16(gate_up) && is_aligned_16(out)) {
        const int32_t inter_vec8 = inter_size >> 3;
        const dim3 grid(static_cast<unsigned int>(compact_cap),
                        static_cast<unsigned int>((inter_vec8 + kBlock256 - 1) / kBlock256));
        silu_and_mul_compact_vec8_kernel<<<grid, kBlock256, 0, cu_stream>>>(
            static_cast<const uint4*>(gate_up),
            static_cast<uint4*>(out),
            num_local_routes,
            compact_cap,
            inter_vec8);
    } else {
        const dim3 grid(static_cast<unsigned int>(compact_cap),
                        static_cast<unsigned int>((inter_size + kBlock256 - 1) / kBlock256));
        silu_and_mul_compact_scalar_kernel<<<grid, kBlock256, 0, cu_stream>>>(
            static_cast<const __half*>(gate_up),
            static_cast<__half*>(out),
            num_local_routes,
            compact_cap,
            inter_size);
    }
    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_moe_scatter_add_compact_fp16(
    const void* moe_w2_compact,
    const int32_t* token_compact_slots,
    const void* shared_out,
    const void* shared_gate_logit,
    void* out_hidden,
    int64_t num_tokens,
    int32_t top_k,
    int32_t hidden_size,
    Sm75Stream stream) {
    if (!moe_w2_compact || !token_compact_slots || !out_hidden ||
        num_tokens < 0 || top_k <= 0 || hidden_size <= 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (num_tokens == 0) {
        return SM75_OK;
    }
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    const bool aligned_h2 =
        ((hidden_size % 2) == 0) &&
        is_aligned_4(moe_w2_compact) &&
        (shared_out == nullptr || is_aligned_4(shared_out)) &&
        is_aligned_4(out_hidden);

    if (aligned_h2) {
        const int32_t half2_n = hidden_size >> 1;
        const dim3 grid(static_cast<unsigned int>(num_tokens),
                        static_cast<unsigned int>((half2_n + kBlock256 - 1) / kBlock256));
        moe_scatter_add_compact_half2_kernel<<<grid, kBlock256, 0, cu_stream>>>(
            static_cast<const __half2*>(moe_w2_compact),
            token_compact_slots,
            static_cast<const __half2*>(shared_out),
            static_cast<const __half*>(shared_gate_logit),
            static_cast<__half2*>(out_hidden),
            num_tokens,
            top_k,
            half2_n);
    } else {
        const dim3 grid(static_cast<unsigned int>(num_tokens),
                        static_cast<unsigned int>((hidden_size + kBlock256 - 1) / kBlock256));
        moe_scatter_add_compact_scalar_kernel<<<grid, kBlock256, 0, cu_stream>>>(
            static_cast<const __half*>(moe_w2_compact),
            token_compact_slots,
            static_cast<const __half*>(shared_out),
            static_cast<const __half*>(shared_gate_logit),
            static_cast<__half*>(out_hidden),
            num_tokens,
            top_k,
            hidden_size);
    }
    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}

template <int BM>
static void launch_fp16_gemv_nt_vec8(
    const uint4* a,
    const uint4* b,
    __half* c,
    int32_t m_chunk,
    int32_t n,
    int32_t k_vec8,
    cudaStream_t cu_stream) {
    if (n <= 512 && k_vec8 >= 256) {
        fp16_gemv_nt_coop_row_vec8_kernel<BM><<<
            static_cast<unsigned int>(n), kBlock128, 0, cu_stream>>>(
            a, b, c, m_chunk, n, k_vec8);
    } else if (k_vec8 <= 64) {
        const unsigned int grid_x = static_cast<unsigned int>((n + kWarps128 - 1) / kWarps128);
        fp16_gemv_nt_smem_a_vec8_kernel<BM><<<grid_x, kBlock128, 0, cu_stream>>>(
            a, b, c, m_chunk, n, k_vec8);
    } else {
        const unsigned int grid_x = static_cast<unsigned int>((n + kWarps128 - 1) / kWarps128);
        fp16_gemv_nt_warp_row_vec8_kernel<BM><<<grid_x, kBlock128, 0, cu_stream>>>(
            a, b, c, m_chunk, n, k_vec8);
    }
}

extern "C" Sm75Status sm75_fp16_gemv_nt(
    const void* a,
    const void* b,
    void* c,
    int32_t m,
    int32_t n,
    int32_t k,
    Sm75Stream stream) {
    if (!a || !b || !c || m < 0 || n < 0 || k < 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (m == 0 || n == 0 || k == 0) {
        return SM75_OK;
    }

    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    if ((k % 8) == 0 && is_aligned_16(a) && is_aligned_16(b)) {
        const int32_t k_vec8 = k >> 3;
        const uint4* a_v = static_cast<const uint4*>(a);
        const uint4* b_v = static_cast<const uint4*>(b);
        __half* c_h = static_cast<__half*>(c);
        for (int32_t m0 = 0; m0 < m; m0 += 8) {
            const int32_t rem = ((m - m0) < 8) ? (m - m0) : 8;
            const uint4* a_sub = a_v + static_cast<int64_t>(m0) * k_vec8;
            __half* c_sub = c_h + static_cast<int64_t>(m0) * n;
            if (rem == 1) {
                launch_fp16_gemv_nt_vec8<1>(a_sub, b_v, c_sub, rem, n, k_vec8, cu_stream);
            } else if (rem == 2) {
                launch_fp16_gemv_nt_vec8<2>(a_sub, b_v, c_sub, rem, n, k_vec8, cu_stream);
            } else if (rem <= 4) {
                launch_fp16_gemv_nt_vec8<4>(a_sub, b_v, c_sub, rem, n, k_vec8, cu_stream);
            } else {
                launch_fp16_gemv_nt_vec8<8>(a_sub, b_v, c_sub, rem, n, k_vec8, cu_stream);
            }
            if (cudaGetLastError() != cudaSuccess) {
                return SM75_ERR_CUDA;
            }
        }
        return SM75_OK;
    }

    const dim3 grid(static_cast<unsigned int>((n + kWarps128 - 1) / kWarps128),
                    static_cast<unsigned int>(m));
    fp16_gemv_nt_scalar_kernel<<<grid, kBlock128, 0, cu_stream>>>(
        static_cast<const __half*>(a),
        static_cast<const __half*>(b),
        static_cast<__half*>(c),
        m,
        n,
        k);
    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_vocab_parallel_embed_hc_fp16(
    const void* embed_table,
    const int32_t* token_ids,
    void* out_hc_streams,
    int64_t num_tokens,
    int32_t hidden_size,
    int32_t hc_count,
    int32_t vocab_start,
    int32_t vocab_end,
    Sm75Stream stream) {
    if (!embed_table || !token_ids || !out_hc_streams ||
        num_tokens < 0 || hidden_size <= 0 || hc_count <= 0 ||
        vocab_start < 0 || vocab_end < vocab_start) {
        return SM75_ERR_INVALID_ARG;
    }
    if (num_tokens == 0) {
        return SM75_OK;
    }
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    if ((hidden_size % 8) == 0 && is_aligned_16(embed_table) && is_aligned_16(out_hc_streams)) {
        const int32_t hidden_vec8 = hidden_size >> 3;
        const dim3 grid(static_cast<unsigned int>(num_tokens),
                        static_cast<unsigned int>((hidden_vec8 + kBlock256 - 1) / kBlock256));
        vocab_parallel_embed_hc_vec8_kernel<<<grid, kBlock256, 0, cu_stream>>>(
            static_cast<const uint4*>(embed_table),
            token_ids,
            static_cast<uint4*>(out_hc_streams),
            num_tokens,
            hidden_vec8,
            hc_count,
            vocab_start,
            vocab_end);
    } else {
        const dim3 grid(static_cast<unsigned int>(num_tokens),
                        static_cast<unsigned int>((hidden_size + kBlock256 - 1) / kBlock256));
        vocab_parallel_embed_hc_scalar_kernel<<<grid, kBlock256, 0, cu_stream>>>(
            static_cast<const __half*>(embed_table),
            token_ids,
            static_cast<__half*>(out_hc_streams),
            num_tokens,
            hidden_size,
            hc_count,
            vocab_start,
            vocab_end);
    }
    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_topk_vocab_fp16(
    const void* logits,
    int32_t* out_ids,
    float* out_vals,
    int32_t batch_size,
    int32_t vocab_size,
    int32_t vocab_offset,
    int32_t top_k,
    Sm75Stream stream) {
    if (!logits || !out_ids || !out_vals || batch_size < 0 || vocab_size <= 0 ||
        top_k <= 0 || top_k > kMaxRadixTopK) {
        return SM75_ERR_INVALID_ARG;
    }
    if (batch_size == 0) {
        return SM75_OK;
    }
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    const bool use_split_vocab =
        (batch_size <= kTopkSplitMaxBatch) &&
        (top_k <= kTopkSplitMaxK) &&
        (vocab_size >= kTopkSplitMinVocab) &&
        ((reinterpret_cast<uintptr_t>(logits) & 1u) == 0u);

    if (use_split_vocab) {
        const int32_t num_splits = (batch_size == 1) ? 32 : ((batch_size <= 4) ? 16 : 8);
        const dim3 stage1_grid(static_cast<unsigned int>(num_splits),
                               static_cast<unsigned int>(batch_size));
        topk_vocab_split_stage1_kernel<<<stage1_grid, kBlock256, 0, cu_stream>>>(
            static_cast<const __half*>(logits),
            batch_size,
            vocab_size,
            top_k,
            num_splits);
        if (cudaGetLastError() != cudaSuccess) {
            return SM75_ERR_CUDA;
        }
        topk_vocab_split_merge_kernel<<<static_cast<unsigned int>(batch_size), kBlock256, 0, cu_stream>>>(
            static_cast<const __half*>(logits),
            out_ids,
            out_vals,
            batch_size,
            vocab_size,
            vocab_offset,
            top_k,
            num_splits);
    } else if (batch_size <= kTopkSplitMaxBatch &&
               top_k > kTopkSplitMaxK &&
               vocab_size >= kTopkFallbackSplitMinVocab &&
               ((reinterpret_cast<uintptr_t>(logits) & 1u) == 0u)) {
        int32_t num_splits = kTopkFallbackSplitMaxSlots / batch_size;
        const int32_t max_len_splits = vocab_size / 2560;
        if (num_splits > max_len_splits) {
            num_splits = max_len_splits;
        }
        if (num_splits >= 2) {
            const dim3 stage1_grid(static_cast<unsigned int>(num_splits),
                                   static_cast<unsigned int>(batch_size));
            topk_vocab_fallback_split_stage1_kernel<<<stage1_grid, kBlock256, 0, cu_stream>>>(
                static_cast<const __half*>(logits),
                batch_size,
                vocab_size,
                top_k,
                num_splits);
            if (cudaGetLastError() != cudaSuccess) {
                return SM75_ERR_CUDA;
            }
            topk_vocab_fallback_split_merge_kernel<<<
                static_cast<unsigned int>(batch_size), kBlock256, 0, cu_stream>>>(
                static_cast<const __half*>(logits),
                out_ids,
                out_vals,
                batch_size,
                vocab_size,
                vocab_offset,
                top_k,
                num_splits);
        } else {
            topk_vocab_fp16_kernel<<<static_cast<unsigned int>(batch_size), kBlock256, 0, cu_stream>>>(
                static_cast<const __half*>(logits),
                out_ids,
                out_vals,
                batch_size,
                vocab_size,
                vocab_offset,
                top_k);
        }
    } else {
        topk_vocab_fp16_kernel<<<static_cast<unsigned int>(batch_size), kBlock256, 0, cu_stream>>>(
            static_cast<const __half*>(logits),
            out_ids,
            out_vals,
            batch_size,
            vocab_size,
            vocab_offset,
            top_k);
    }
    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_apply_rep_penalty_and_sample_fp16(
    void* logits_inout,
    const int32_t* penalty_token_ids,
    const int32_t* penalty_lens,
    const float* rep_penalties,
    const float* temperatures,
    const int32_t* top_ks,
    const float* top_ps,
    const float* min_ps,
    const uint64_t* seeds,
    int32_t* out_token_ids,
    float* out_probs,
    int32_t* out_topk_ids,
    float* out_topk_vals,
    int32_t batch_size,
    int32_t vocab_size,
    int32_t vocab_offset,
    int32_t max_penalty_len,
    int32_t extract_k,
    Sm75Stream stream) {
    if (!logits_inout || batch_size < 0 || vocab_size <= 0 || max_penalty_len < 0 ||
        extract_k < 0 || extract_k > kMaxRadixTopK) {
        return SM75_ERR_INVALID_ARG;
    }
    if (batch_size == 0) {
        return SM75_OK;
    }
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    apply_rep_penalty_and_sample_fp16_kernel<<<
        static_cast<unsigned int>(batch_size), kBlock256, 0, cu_stream>>>(
        static_cast<__half*>(logits_inout),
        penalty_token_ids,
        penalty_lens,
        rep_penalties,
        temperatures,
        top_ks,
        top_ps,
        min_ps,
        seeds,
        out_token_ids,
        out_probs,
        out_topk_ids,
        out_topk_vals,
        batch_size,
        vocab_size,
        vocab_offset,
        max_penalty_len,
        extract_k);
    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_gdn_causal_conv1d_spec_fp16(
    const void* x_in,
    const void* weight,
    const void* bias,
    void* conv_state,
    const int32_t* state_indices,
    const int32_t* prev_accepted_slots,
    const int32_t* cu_seqlens,
    void* y_out,
    int32_t num_seqs,
    int32_t tokens_per_seq,
    int32_t channels,
    int32_t kernel_size,
    int32_t state_buf_len,
    int32_t silu_activation,
    Sm75Stream stream) {
    if (!x_in || !weight || !y_out || num_seqs < 0 || channels <= 0 ||
        kernel_size <= 0 || (kernel_size - 1) > kMaxSpecConvStateLen || state_buf_len < 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (cu_seqlens == nullptr && tokens_per_seq < 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (num_seqs == 0 || (cu_seqlens == nullptr && tokens_per_seq == 0)) {
        return SM75_OK;
    }

    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    const dim3 grid(static_cast<unsigned int>(num_seqs),
                    static_cast<unsigned int>((channels + kBlock256 - 1) / kBlock256));
    if (kernel_size == 4) {
        if (silu_activation != 0) {
            gdn_causal_conv1d_spec_k4_kernel<true><<<grid, kBlock256, 0, cu_stream>>>(
                static_cast<const __half*>(x_in),
                static_cast<const __half*>(weight),
                static_cast<const __half*>(bias),
                static_cast<__half*>(conv_state),
                state_indices,
                prev_accepted_slots,
                cu_seqlens,
                static_cast<__half*>(y_out),
                num_seqs,
                tokens_per_seq,
                channels,
                state_buf_len);
        } else {
            gdn_causal_conv1d_spec_k4_kernel<false><<<grid, kBlock256, 0, cu_stream>>>(
                static_cast<const __half*>(x_in),
                static_cast<const __half*>(weight),
                static_cast<const __half*>(bias),
                static_cast<__half*>(conv_state),
                state_indices,
                prev_accepted_slots,
                cu_seqlens,
                static_cast<__half*>(y_out),
                num_seqs,
                tokens_per_seq,
                channels,
                state_buf_len);
        }
    } else {
        if (silu_activation != 0) {
            gdn_causal_conv1d_spec_gen_kernel<true><<<grid, kBlock256, 0, cu_stream>>>(
                static_cast<const __half*>(x_in),
                static_cast<const __half*>(weight),
                static_cast<const __half*>(bias),
                static_cast<__half*>(conv_state),
                state_indices,
                prev_accepted_slots,
                cu_seqlens,
                static_cast<__half*>(y_out),
                num_seqs,
                tokens_per_seq,
                channels,
                kernel_size,
                state_buf_len);
        } else {
            gdn_causal_conv1d_spec_gen_kernel<false><<<grid, kBlock256, 0, cu_stream>>>(
                static_cast<const __half*>(x_in),
                static_cast<const __half*>(weight),
                static_cast<const __half*>(bias),
                static_cast<__half*>(conv_state),
                state_indices,
                prev_accepted_slots,
                cu_seqlens,
                static_cast<__half*>(y_out),
                num_seqs,
                tokens_per_seq,
                channels,
                kernel_size,
                state_buf_len);
        }
    }
    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_ple_dilated_conv_spec_fp16(
    const void* conv_in,
    const void* conv_w,
    void* conv_state,
    const void* gated_in,
    void* hidden_inout,
    const int32_t* state_indices,
    const int32_t* prev_accepted_slots,
    const int32_t* cu_seqlens,
    int32_t num_seqs,
    int32_t tokens_per_seq,
    int32_t channels,
    int32_t kernel_size,
    int32_t dilation,
    int32_t state_buf_len,
    Sm75Stream stream) {
    if (!conv_in || !conv_w || !gated_in || !hidden_inout ||
        num_seqs < 0 || channels <= 0 || kernel_size <= 0 || dilation <= 0 ||
        ((kernel_size - 1) * dilation) > kMaxSpecConvStateLen || state_buf_len < 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (cu_seqlens == nullptr && tokens_per_seq < 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (num_seqs == 0 || (cu_seqlens == nullptr && tokens_per_seq == 0)) {
        return SM75_OK;
    }

    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    const dim3 grid(static_cast<unsigned int>(num_seqs),
                    static_cast<unsigned int>((channels + kBlock256 - 1) / kBlock256));
    if (kernel_size == 4 && dilation == 3) {
        ple_dilated_conv_spec_k4d3_kernel<<<grid, kBlock256, 0, cu_stream>>>(
            static_cast<const __half*>(conv_in),
            static_cast<const __half*>(conv_w),
            static_cast<__half*>(conv_state),
            static_cast<const __half*>(gated_in),
            static_cast<__half*>(hidden_inout),
            state_indices,
            prev_accepted_slots,
            cu_seqlens,
            num_seqs,
            tokens_per_seq,
            channels,
            state_buf_len);
    } else {
        ple_dilated_conv_spec_gen_kernel<<<grid, kBlock256, 0, cu_stream>>>(
            static_cast<const __half*>(conv_in),
            static_cast<const __half*>(conv_w),
            static_cast<__half*>(conv_state),
            static_cast<const __half*>(gated_in),
            static_cast<__half*>(hidden_inout),
            state_indices,
            prev_accepted_slots,
            cu_seqlens,
            num_seqs,
            tokens_per_seq,
            channels,
            kernel_size,
            dilation,
            state_buf_len);
    }
    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}
