// SPDX-License-Identifier: Apache-2.0
// Pure C-ABI SM75 (Turing / Tesla T10) Fused Prefill HyperConnection Kernels (Contract C-102):
//   1. sm75_hc_stage1_norm_int8_inj_sm75 :
//        Fuses residual combine (hc_streams += inj_prev * block_out) + per-stream (1+w) RMSNorm
//        + DynamicGroup128 INT8 quantization (out_q_int8, out_s_fp32) + factored out_rrms_fp32
//        + w_inj 4 dot products ([rows, 8192] @ [8192, 4] -> out_inj_fp16) directly from live
//        registers (eliminates 80 MB d_xn FP16 write + w_inj cuBLAS re-read).
//   2. sm75_hc_stage2_up_imma_gate_mix_sm75 :
//        Native SM75 130 TOPS INT8 IMMA (mma.sync.aligned.m8n8k16.row.col.satfinite.s32.s8.s8.s32)
//        fusing w_up (Humming flat [K/16, 4*H, 16] + 8x8-permuted w_up_s_fp32) + factored
//        hc_gate_mix using (rrms_fp32, norm_w_fp32, hc_streams_fp16) directly in registers
//        (eliminates 80 MB d_gate write+read).
//
// SM75 Hard Invariants:
//   - Strictly sm_75 PTX (mma.m8n8k16.s8, ex2.approx.ftz.f32, rcp.approx.ftz.f32)
//   - Strictly 0 B LMEM + 0 B STACK (zero dynamically indexed local arrays, zero libdevice calls)
//   - Stage 1 SMEM <= 512 B; Stage 2 SMEM = 13,824 B (13.50 KiB <= 28 KiB -> 2..4 CTAs/SM)
//   - 100% CUDA Graph capture/replay safe, pure LF, zero PyTorch / Python headers.

#include "sm75_aot.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int kHcCount = 4;
constexpr int kStage1Threads = 512;          // 16 warps -> exact 1 warp/group128 for H=2048
constexpr int kStage1Warps = kStage1Threads / 32;
constexpr int kStage2Threads = 128;          // 4 warps (2x2 warp tiling: 16M x 32N per warp)
constexpr int kImmaBM = 32;
constexpr int kImmaBN = 64;
constexpr int kImmaBK = 64;
constexpr int kImmaMaxResK = 256;            // Full Qwen4 bottleneck_dim=256 resident in sA
constexpr int kImmaAStrideU32 = (kImmaMaxResK / 4) + 4;  // 68 u32 = 272 B (conflict-free)
constexpr int kImmaBStrideU32 = (kImmaBK / 4) + 1;       // 17 u32 =  68 B (conflict-free)
constexpr float kLog2E = 1.44269504088896340736f;
constexpr float kMinQuantAmax = 1e-30f;

constexpr size_t kStage2SmemBytes =
    kImmaBM * kImmaAStrideU32 * sizeof(uint32_t) +
    kImmaBN * kImmaBStrideU32 * sizeof(uint32_t) +
    kImmaBM * sizeof(float) +
    kImmaBN * sizeof(float) +
    kImmaBN * sizeof(float) +
    kImmaBM * sizeof(float);
static_assert(kStage2SmemBytes == 13824 && kStage2SmemBytes <= 28 * 1024,
              "HC Stage 2 IMMA SMEM must be 13,824 B <= 28 KiB for >=2 CTAs/SM on SM75");

__host__ __forceinline__ bool is_aligned_16(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u;
}

__host__ __forceinline__ bool is_aligned_8(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 7u) == 0u;
}

__host__ __forceinline__ bool is_aligned_4(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 3u) == 0u;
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

__device__ __forceinline__ __half ldg_half(const __half* ptr) {
    __half_raw raw;
    raw.x = __ldg(reinterpret_cast<const unsigned short*>(ptr));
    return __half(raw);
}

// Pure SM75 PTX sigmoid (0 B LMEM, 0 B STACK, max error < 1e-6).
__device__ __forceinline__ float ptx_sigmoid_f32(float x) {
    const float ax = fabsf(x);
    const float arg = fmaxf(-ax * kLog2E, -120.0f);
    float e, r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(arg));
    const float denom = 1.0f + e;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(denom));
    const float inv = r * fmaf(-denom, r, 2.0f);
    return (x >= 0.0f) ? inv : (e * inv);
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return v;
}

__device__ __forceinline__ float block_reduce_sum_512(float v, float* smem_warps) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    v = warp_reduce_sum(v);
    if (lane == 0) {
        smem_warps[warp] = v;
    }
    __syncthreads();
    float total = 0.0f;
    if (warp == 0) {
        const float wv = (lane < kStage1Warps) ? smem_warps[lane] : 0.0f;
        total = warp_reduce_sum(wv);
    }
    return total;
}

__device__ __forceinline__ float sanitize_finite_f32(float v) {
    const uint32_t bits = __float_as_uint(v);
    if ((bits & 0x7f800000u) != 0x7f800000u) {
        return v;
    }
    if ((bits & 0x007fffffu) != 0u) {
        return 0.0f;
    }
    return (bits & 0x80000000u) ? -65504.0f : 65504.0f;
}

__device__ __forceinline__ int8_t quantize_f32_to_s8(float v, float inv_scale) {
    int32_t q = __float2int_rn(v * inv_scale);
    if (q > 127) {
        q = 127;
    } else if (q < -127) {
        q = -127;
    }
    return static_cast<int8_t>(q);
}

__device__ __forceinline__ uint32_t pack_s8x4(int8_t q0, int8_t q1, int8_t q2, int8_t q3) {
    return (static_cast<uint32_t>(static_cast<uint8_t>(q0)) << 0) |
           (static_cast<uint32_t>(static_cast<uint8_t>(q1)) << 8) |
           (static_cast<uint32_t>(static_cast<uint8_t>(q2)) << 16) |
           (static_cast<uint32_t>(static_cast<uint8_t>(q3)) << 24);
}

template <bool ALIGNED>
__device__ __forceinline__ void load_f16x4_ro(
    const __half* base, int64_t idx4, float& v0, float& v1, float& v2, float& v3) {
    if constexpr (ALIGNED) {
        const uint2 raw = __ldg(reinterpret_cast<const uint2*>(base) + idx4);
        const float2 p0 = __half22float2(u32_to_half2(raw.x));
        const float2 p1 = __half22float2(u32_to_half2(raw.y));
        v0 = p0.x;
        v1 = p0.y;
        v2 = p1.x;
        v3 = p1.y;
    } else {
        const __half* p = base + idx4 * 4;
        v0 = __half2float(ldg_half(p + 0));
        v1 = __half2float(ldg_half(p + 1));
        v2 = __half2float(ldg_half(p + 2));
        v3 = __half2float(ldg_half(p + 3));
    }
}

template <bool ALIGNED>
__device__ __forceinline__ void load_f16x4_h2(
    const __half* base, int64_t idx4, __half2& h0, __half2& h1) {
    if constexpr (ALIGNED) {
        const uint2 raw = reinterpret_cast<const uint2*>(base)[idx4];
        h0 = u32_to_half2(raw.x);
        h1 = u32_to_half2(raw.y);
    } else {
        const __half* p = base + idx4 * 4;
        const __half_raw r0 = p[0], r1 = p[1], r2 = p[2], r3 = p[3];
        __half2_raw p0, p1;
        p0.x = r0.x; p0.y = r1.x;
        p1.x = r2.x; p1.y = r3.x;
        h0 = __half2(p0);
        h1 = __half2(p1);
    }
}

template <bool ALIGNED>
__device__ __forceinline__ void store_f16x4_h2(
    __half* base, int64_t idx4, __half2 h0, __half2 h1) {
    if constexpr (ALIGNED) {
        uint2 raw;
        raw.x = half2_to_u32(h0);
        raw.y = half2_to_u32(h1);
        reinterpret_cast<uint2*>(base)[idx4] = raw;
    } else {
        __half* p = base + idx4 * 4;
        const __half2_raw r0 = h0, r1 = h1;
        __half_raw t;
        t.x = r0.x; p[0] = __half(t);
        t.x = r0.y; p[1] = __half(t);
        t.x = r1.x; p[2] = __half(t);
        t.x = r1.y; p[3] = __half(t);
    }
}

template <bool ALIGNED>
__device__ __forceinline__ void store_s8x4(
    int8_t* base, int64_t idx4, int8_t q0, int8_t q1, int8_t q2, int8_t q3) {
    if constexpr (ALIGNED) {
        reinterpret_cast<uint32_t*>(base)[idx4] = pack_s8x4(q0, q1, q2, q3);
    } else {
        int8_t* p = base + idx4 * 4;
        p[0] = q0;
        p[1] = q1;
        p[2] = q2;
        p[3] = q3;
    }
}

// Warp-collective DynamicGroup128 quantization matching int8_gemv_sm75.cu bit-for-bit.
template <bool ALIGNED_OUT>
__device__ __forceinline__ void warp_quantize_group128_store(
    float v0, float v1, float v2, float v3,
    int8_t* q_out, float* s_out,
    int64_t group_linear_idx, int lane) {
    v0 = sanitize_finite_f32(v0);
    v1 = sanitize_finite_f32(v1);
    v2 = sanitize_finite_f32(v2);
    v3 = sanitize_finite_f32(v3);

    const float local_amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    const float amax = warp_reduce_max(local_amax);
    const bool valid = (amax > kMinQuantAmax) && isfinite(amax);
    const float scale = valid ? (amax * (1.0f / 127.0f)) : 1.0f;
    const float inv = valid ? (127.0f / amax) : 0.0f;

    if (lane == 0) {
        s_out[group_linear_idx] = scale;
    }
    store_s8x4<ALIGNED_OUT>(
        q_out,
        group_linear_idx * 32 + static_cast<int64_t>(lane),
        quantize_f32_to_s8(v0, inv),
        quantize_f32_to_s8(v1, inv),
        quantize_f32_to_s8(v2, inv),
        quantize_f32_to_s8(v3, inv));
}

// Humming involutive 64-column 8x8 scale permutation index (exact match with int8_gemv_sm75.cu).
__device__ __forceinline__ int32_t map_humming_bscale_n(int32_t n) {
    return (n & ~static_cast<int32_t>(63)) | ((n & 7) << 3) | ((n >> 3) & 7);
}

// SM75-exclusive 130 TOPS INT8 IMMA: D[8,8] += A[8,16] * B[16,8] (s8 x s8 -> s32).
__device__ __forceinline__ void mma_m8n8k16_s8_s32(
    int32_t& d0, int32_t& d1, uint32_t a0, uint32_t b0) {
    asm volatile(
        "mma.sync.aligned.m8n8k16.row.col.satfinite.s32.s8.s8.s32 "
        "{%0, %1}, {%2}, {%3}, {%0, %1};\n"
        : "+r"(d0), "+r"(d1)
        : "r"(a0), "r"(b0));
}

// =========================================================================
// 1. Stage 1: Fused Residual Combine + (1+w) RMSNorm + DynamicGroup128 INT8
//             + Factored rrms[rows, 4] + w_inj [4, 4*H] Dot Products
//    1 CTA = 1 row (512 threads = 16 warps):
//      - Single-pass register-resident path for hidden_dim <= 2048 (Qwen4 H=2048):
//        reads block_out ONCE per row, combines & norms all 4 streams in live regs,
//        writes out_q_int8/out_s_fp32/out_rrms_fp32/out_inj_fp16 with ZERO d_xn HBM traffic!
//      - General 2-pass path for hidden_dim > 2048 (any multiple of 128).
//    SMEM: 352 B (<< 28 KiB), 0 B LMEM, 0 B STACK.
// =========================================================================
template <bool ALIGNED, bool SINGLE_PASS>
__global__ __launch_bounds__(kStage1Threads, 2)
void hc_stage1_norm_int8_inj_kernel(
    __half* hc_streams_fp16,
    const __half* __restrict__ block_out_fp16,
    const __half* __restrict__ norm_w_fp16,
    const __half* __restrict__ w_inj_fp16,
    int8_t* __restrict__ out_q_int8,
    float* __restrict__ out_s_fp32,
    float* __restrict__ out_rrms_fp32,
    __half* out_inj_fp16,
    int32_t rows,
    int32_t hidden_dim,
    float eps) {
    __shared__ float s_warps[kStage1Warps];
    __shared__ float s_prev_inj[kHcCount];
    __shared__ float s_inj_red[kHcCount][kStage1Warps];
    __shared__ float s_rrms;

    const int32_t t = static_cast<int32_t>(blockIdx.x);
    if (t >= rows) {
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int32_t num_groups = hidden_dim >> 7;
    const int32_t total_groups = num_groups * kHcCount;
    const bool active_grp = (warp < num_groups);
    const bool do_combine = (block_out_fp16 != nullptr);
    const bool do_inj = (w_inj_fp16 != nullptr && out_inj_fp16 != nullptr);

    // Read previous-block injection logits BEFORE overwriting out_inj_fp16 at epilogue.
    if (tid < kHcCount) {
        if (do_combine) {
            if (out_inj_fp16 != nullptr) {
                const float logit = __half2float(
                    out_inj_fp16[static_cast<int64_t>(t) * kHcCount + tid]);
                s_prev_inj[tid] = 2.0f * ptx_sigmoid_f32(logit * 0.25f);
            } else {
                s_prev_inj[tid] = 1.0f;
            }
        } else {
            s_prev_inj[tid] = 0.0f;
        }
    }
    __syncthreads();

    // SINGLE_PASS (hidden_dim <= 2048): load block_out ONCE into live registers across all 4 streams!
    float bo0 = 0.0f, bo1 = 0.0f, bo2 = 0.0f, bo3 = 0.0f;
    if constexpr (SINGLE_PASS) {
        if (do_combine && active_grp) {
            const int64_t bo_idx4 = (static_cast<int64_t>(t) * num_groups + warp) * 32 + lane;
            load_f16x4_ro<ALIGNED>(block_out_fp16, bo_idx4, bo0, bo1, bo2, bo3);
        }
    }

    float inj0 = 0.0f, inj1 = 0.0f, inj2 = 0.0f, inj3 = 0.0f;
    const int64_t winj_row_idx4 = static_cast<int64_t>(total_groups) * 32;

#pragma unroll
    for (int32_t s = 0; s < kHcCount; ++s) {
        const float pinj = s_prev_inj[s];
        const int64_t ts_g_base = (static_cast<int64_t>(t) * kHcCount + s) * num_groups;
        const int64_t s_g_base = static_cast<int64_t>(s) * num_groups;

        float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
        float sq = 0.0f;
        if constexpr (SINGLE_PASS) {
            if (active_grp) {
                const int64_t ts_idx4 = (ts_g_base + warp) * 32 + lane;
                __half2 hr0, hr1;
                load_f16x4_h2<ALIGNED>(hc_streams_fp16, ts_idx4, hr0, hr1);
                if (do_combine) {
                    const float2 rf0 = __half22float2(hr0);
                    const float2 rf1 = __half22float2(hr1);
                    hr0 = __floats2half2_rn(fmaf(pinj, bo0, rf0.x), fmaf(pinj, bo1, rf0.y));
                    hr1 = __floats2half2_rn(fmaf(pinj, bo2, rf1.x), fmaf(pinj, bo3, rf1.y));
                    store_f16x4_h2<ALIGNED>(hc_streams_fp16, ts_idx4, hr0, hr1);
                }
                const float2 hf0 = __half22float2(hr0);
                const float2 hf1 = __half22float2(hr1);
                r0 = hf0.x; r1 = hf0.y; r2 = hf1.x; r3 = hf1.y;
                sq = fmaf(r0, r0, fmaf(r1, r1, fmaf(r2, r2, r3 * r3)));
            }
        } else {
            for (int32_t g = warp; g < num_groups; g += kStage1Warps) {
                const int64_t ts_idx4 = (ts_g_base + g) * 32 + lane;
                __half2 hr0, hr1;
                load_f16x4_h2<ALIGNED>(hc_streams_fp16, ts_idx4, hr0, hr1);
                if (do_combine) {
                    float u0, u1, u2, u3;
                    const int64_t bo_idx4 = (static_cast<int64_t>(t) * num_groups + g) * 32 + lane;
                    load_f16x4_ro<ALIGNED>(block_out_fp16, bo_idx4, u0, u1, u2, u3);
                    const float2 rf0 = __half22float2(hr0);
                    const float2 rf1 = __half22float2(hr1);
                    hr0 = __floats2half2_rn(fmaf(pinj, u0, rf0.x), fmaf(pinj, u1, rf0.y));
                    hr1 = __floats2half2_rn(fmaf(pinj, u2, rf1.x), fmaf(pinj, u3, rf1.y));
                    store_f16x4_h2<ALIGNED>(hc_streams_fp16, ts_idx4, hr0, hr1);
                }
                const float2 hf0 = __half22float2(hr0);
                const float2 hf1 = __half22float2(hr1);
                sq = fmaf(hf0.x, hf0.x, fmaf(hf0.y, hf0.y, fmaf(hf1.x, hf1.x, fmaf(hf1.y, hf1.y, sq))));
            }
        }

        const float total_sq = block_reduce_sum_512(sq, s_warps);
        if (tid == 0) {
            const float rrms = rsqrtf(total_sq / static_cast<float>(hidden_dim) + eps);
            s_rrms = rrms;
            if (out_rrms_fp32 != nullptr) {
                out_rrms_fp32[static_cast<int64_t>(t) * kHcCount + s] = rrms;
            }
        }
        __syncthreads();

        const float rrms = s_rrms;
        const int32_t g_end = SINGLE_PASS ? (active_grp ? (warp + 1) : 0) : num_groups;
        const int32_t g_step = SINGLE_PASS ? (num_groups + 1) : kStage1Warps;
        for (int32_t g = warp; g < g_end; g += g_step) {
            const int64_t ts_idx4 = (ts_g_base + g) * 32 + lane;
            const int64_t s_idx4 = (s_g_base + g) * 32 + lane;
            float x0 = r0, x1 = r1, x2 = r2, x3 = r3;
            if constexpr (!SINGLE_PASS) {
                __half2 hr0, hr1;
                load_f16x4_h2<ALIGNED>(hc_streams_fp16, ts_idx4, hr0, hr1);
                const float2 hf0 = __half22float2(hr0);
                const float2 hf1 = __half22float2(hr1);
                x0 = hf0.x; x1 = hf0.y; x2 = hf1.x; x3 = hf1.y;
            }
            float w0, w1, w2, w3;
            load_f16x4_ro<ALIGNED>(norm_w_fp16, s_idx4, w0, w1, w2, w3);
            const __half2 xn0 = __floats2half2_rn(x0 * rrms * (1.0f + w0), x1 * rrms * (1.0f + w1));
            const __half2 xn1 = __floats2half2_rn(x2 * rrms * (1.0f + w2), x3 * rrms * (1.0f + w3));
            const float2 qf0 = __half22float2(xn0);
            const float2 qf1 = __half22float2(xn1);

            warp_quantize_group128_store<ALIGNED>(
                qf0.x, qf0.y, qf1.x, qf1.y, out_q_int8, out_s_fp32, ts_g_base + g, lane);

            if (do_inj) {
                float wi0, wi1, wi2, wi3;
                load_f16x4_ro<ALIGNED>(w_inj_fp16, 0 * winj_row_idx4 + s_idx4, wi0, wi1, wi2, wi3);
                inj0 = fmaf(qf0.x, wi0, fmaf(qf0.y, wi1, fmaf(qf1.x, wi2, fmaf(qf1.y, wi3, inj0))));
                load_f16x4_ro<ALIGNED>(w_inj_fp16, 1 * winj_row_idx4 + s_idx4, wi0, wi1, wi2, wi3);
                inj1 = fmaf(qf0.x, wi0, fmaf(qf0.y, wi1, fmaf(qf1.x, wi2, fmaf(qf1.y, wi3, inj1))));
                load_f16x4_ro<ALIGNED>(w_inj_fp16, 2 * winj_row_idx4 + s_idx4, wi0, wi1, wi2, wi3);
                inj2 = fmaf(qf0.x, wi0, fmaf(qf0.y, wi1, fmaf(qf1.x, wi2, fmaf(qf1.y, wi3, inj2))));
                load_f16x4_ro<ALIGNED>(w_inj_fp16, 3 * winj_row_idx4 + s_idx4, wi0, wi1, wi2, wi3);
                inj3 = fmaf(qf0.x, wi0, fmaf(qf0.y, wi1, fmaf(qf1.x, wi2, fmaf(qf1.y, wi3, inj3))));
            }
        }
        __syncthreads();
    }

    if (do_inj) {
        inj0 = warp_reduce_sum(inj0);
        inj1 = warp_reduce_sum(inj1);
        inj2 = warp_reduce_sum(inj2);
        inj3 = warp_reduce_sum(inj3);
        if (lane == 0) {
            s_inj_red[0][warp] = inj0;
            s_inj_red[1][warp] = inj1;
            s_inj_red[2][warp] = inj2;
            s_inj_red[3][warp] = inj3;
        }
        __syncthreads();
        if (warp < kHcCount) {
            float v = (lane < kStage1Warps) ? s_inj_red[warp][lane] : 0.0f;
            v = warp_reduce_sum(v);
            if (lane == 0) {
                out_inj_fp16[static_cast<int64_t>(t) * kHcCount + warp] = __float2half_rn(v);
            }
        }
    }
}

// =========================================================================
// 2. Stage 2: Native SM75 INT8 IMMA (mma.m8n8k16, 130 TOPS) Fused w_up +
//             Factored hc_gate_mix (eliminates 80 MB d_gate write+read!)
//    BM=32, BN=64, BK=64, 4 warps (2x2 warp tiling = 16M x 32N / warp).
//    SMEM = 13,824 B (13.50 KiB <= 28 KiB -> >=2 CTAs/SM), 0 B LMEM, 0 B STACK.
// =========================================================================
template <bool ALIGNED_A>
__device__ __forceinline__ void load_sa_slice64_i8(
    const int8_t* __restrict__ down_q_int8,
    uint32_t (*sA)[kImmaAStrideU32],
    int32_t m0,
    int32_t rows,
    int32_t bottleneck_dim,
    int32_t k0,
    int32_t dst_k_u32,
    int tid) {
    const int r = tid >> 2;   // 0..31
    const int c4 = tid & 3;   // 0..3 (16 bytes = 4 u32 per thread)
    uint32_t w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u;
    if (m0 + r < rows) {
        if constexpr (ALIGNED_A) {
            const int4* a_v4 = reinterpret_cast<const int4*>(down_q_int8);
            const int64_t k_v4 = static_cast<int64_t>(bottleneck_dim) >> 4;
            const int4 v = __ldg(a_v4 + static_cast<int64_t>(m0 + r) * k_v4 + (k0 >> 4) + c4);
            w0 = static_cast<uint32_t>(v.x);
            w1 = static_cast<uint32_t>(v.y);
            w2 = static_cast<uint32_t>(v.z);
            w3 = static_cast<uint32_t>(v.w);
        } else {
            const int8_t* p = down_q_int8 + static_cast<int64_t>(m0 + r) * bottleneck_dim + k0 + c4 * 16;
            w0 = pack_s8x4(__ldg(p + 0), __ldg(p + 1), __ldg(p + 2), __ldg(p + 3));
            w1 = pack_s8x4(__ldg(p + 4), __ldg(p + 5), __ldg(p + 6), __ldg(p + 7));
            w2 = pack_s8x4(__ldg(p + 8), __ldg(p + 9), __ldg(p + 10), __ldg(p + 11));
            w3 = pack_s8x4(__ldg(p + 12), __ldg(p + 13), __ldg(p + 14), __ldg(p + 15));
        }
    }
    const int col_u32 = dst_k_u32 + c4 * 4;
    sA[r][col_u32 + 0] = w0;
    sA[r][col_u32 + 1] = w1;
    sA[r][col_u32 + 2] = w2;
    sA[r][col_u32 + 3] = w3;
}

__device__ __forceinline__ void load_sb_slice64_i8(
    const int4* __restrict__ w_up_v4,
    uint32_t (*sB)[kImmaBStrideU32],
    int32_t h0,
    int32_t hidden_dim,
    int32_t s,
    int32_t k0,
    int tid) {
    const int n_loc = tid & 63;    // 0..63
    const int kc_half = tid >> 6;  // 0 or 1
    const int64_t N_tot = static_cast<int64_t>(hidden_dim) * kHcCount;
    const int32_t n = s * hidden_dim + h0 + n_loc;
    const int32_t kc0 = k0 >> 4;
#pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
        const int kc_loc = kc_half * 2 + sub;
        const int4 w = __ldg(w_up_v4 + static_cast<int64_t>(kc0 + kc_loc) * N_tot + n);
        const int col_u32 = kc_loc * 4;
        sB[n_loc][col_u32 + 0] = static_cast<uint32_t>(w.x);
        sB[n_loc][col_u32 + 1] = static_cast<uint32_t>(w.y);
        sB[n_loc][col_u32 + 2] = static_cast<uint32_t>(w.z);
        sB[n_loc][col_u32 + 3] = static_cast<uint32_t>(w.w);
    }
}

template <bool ALIGNED_A>
__global__ __launch_bounds__(kStage2Threads, 2)
void hc_stage2_up_imma_gate_mix_kernel(
    const int8_t* __restrict__ down_q_int8,
    const float* __restrict__ down_s_fp32,
    const int4* __restrict__ w_up_v4,
    const float* __restrict__ w_up_s_fp32,
    const __half* __restrict__ hc_streams_fp16,
    const float* __restrict__ rrms_fp32,
    const __half* __restrict__ norm_w_fp16,
    __half* __restrict__ out_block_in_fp16,
    int32_t rows,
    int32_t hidden_dim,
    int32_t bottleneck_dim) {
    __shared__ __align__(16) uint32_t sA[kImmaBM][kImmaAStrideU32];
    __shared__ __align__(16) uint32_t sB[kImmaBN][kImmaBStrideU32];
    __shared__ float sAs[kImmaBM];
    __shared__ float sBs[kImmaBN];
    __shared__ float sNw[kImmaBN];
    __shared__ float sRrms[kImmaBM];

    const int tid = static_cast<int>(threadIdx.x);
    const int wp = tid >> 5;
    const int lane = tid & 31;
    const int q = lane >> 2;       // 0..7 (groupID)
    const int t = lane & 3;        // 0..3 (threadID_in_group)
    const int wp_m = wp >> 1;      // 0 or 1
    const int wp_n = wp & 1;       // 0 or 1
    const int m_base_w = wp_m * 16;
    const int n_base_w = wp_n * 32;

    const int32_t h0 = static_cast<int32_t>(blockIdx.x) * kImmaBN;
    if (h0 >= hidden_dim) {
        return;
    }
    const int64_t H64 = static_cast<int64_t>(hidden_dim);
    const int64_t N_tot = H64 * kHcCount;
    const int32_t num_groups = bottleneck_dim >> 7;
    const bool resident_a = (bottleneck_dim <= kImmaMaxResK);

    for (int32_t m0 = static_cast<int32_t>(blockIdx.y) * kImmaBM;
         m0 < rows;
         m0 += static_cast<int32_t>(gridDim.y) * kImmaBM) {
        float mix_acc[2][4][2];
#pragma unroll
        for (int wm = 0; wm < 2; ++wm) {
#pragma unroll
            for (int wn = 0; wn < 4; ++wn) {
                mix_acc[wm][wn][0] = 0.0f;
                mix_acc[wm][wn][1] = 0.0f;
            }
        }

        // Load full down_q_int8 [32, bottleneck_dim] ONCE into sA when bottleneck_dim <= 256!
        if (resident_a) {
            for (int32_t k0 = 0; k0 < bottleneck_dim; k0 += kImmaBK) {
                load_sa_slice64_i8<ALIGNED_A>(
                    down_q_int8, sA, m0, rows, bottleneck_dim, k0, k0 >> 2, tid);
            }
            __syncthreads();
        }

#pragma unroll
        for (int32_t s = 0; s < kHcCount; ++s) {
            // Stage per-stream (1+w) norm weights and factored rrms into SMEM.
            if (tid < kImmaBN) {
                sNw[tid] = 1.0f + __half2float(ldg_half(norm_w_fp16 + s * H64 + h0 + tid));
            }
            if (tid < kImmaBM) {
                const int32_t r_g = m0 + tid;
                sRrms[tid] = (r_g < rows)
                                 ? __ldg(rrms_fp32 + static_cast<int64_t>(r_g) * kHcCount + s)
                                 : 0.0f;
            }

            float gate_acc[2][4][2];
#pragma unroll
            for (int wm = 0; wm < 2; ++wm) {
#pragma unroll
                for (int wn = 0; wn < 4; ++wn) {
                    gate_acc[wm][wn][0] = 0.0f;
                    gate_acc[wm][wn][1] = 0.0f;
                }
            }

            for (int32_t g = 0; g < num_groups; ++g) {
                if (tid < kImmaBM) {
                    const int32_t r_g = m0 + tid;
                    sAs[tid] = (r_g < rows)
                                   ? __ldg(down_s_fp32 + static_cast<int64_t>(r_g) * num_groups + g)
                                   : 0.0f;
                }
                if (tid < kImmaBN) {
                    const int32_t n = s * hidden_dim + h0 + tid;
                    const int32_t n_bs = map_humming_bscale_n(n);
                    sBs[tid] = __ldg(w_up_s_fp32 + static_cast<int64_t>(g) * N_tot + n_bs);
                }

                int32_t i_acc[2][4][2];
#pragma unroll
                for (int wm = 0; wm < 2; ++wm) {
#pragma unroll
                    for (int wn = 0; wn < 4; ++wn) {
                        i_acc[wm][wn][0] = 0;
                        i_acc[wm][wn][1] = 0;
                    }
                }

                // 2 slices of BK=64 cover 1 Group128 (128 K elements = 8 m8n8k16 steps).
#pragma unroll
                for (int half_g = 0; half_g < 2; ++half_g) {
                    const int32_t k0 = g * 128 + half_g * kImmaBK;
                    if (!resident_a) {
                        load_sa_slice64_i8<ALIGNED_A>(
                            down_q_int8, sA, m0, rows, bottleneck_dim, k0, 0, tid);
                    }
                    load_sb_slice64_i8(w_up_v4, sB, h0, hidden_dim, s, k0, tid);
                    __syncthreads();

                    const int sa_k_base = resident_a ? (k0 >> 2) : 0;
#pragma unroll
                    for (int ks = 0; ks < 4; ++ks) {
                        const int sa_col = sa_k_base + ks * 4 + t;
                        const int sb_col = ks * 4 + t;
                        const uint32_t a0 = sA[m_base_w + 0 + q][sa_col];
                        const uint32_t a1 = sA[m_base_w + 8 + q][sa_col];
#pragma unroll
                        for (int wn = 0; wn < 4; ++wn) {
                            const uint32_t b = sB[n_base_w + wn * 8 + q][sb_col];
                            mma_m8n8k16_s8_s32(i_acc[0][wn][0], i_acc[0][wn][1], a0, b);
                            mma_m8n8k16_s8_s32(i_acc[1][wn][0], i_acc[1][wn][1], a1, b);
                        }
                    }
                    // Only the first slice immediately reuses the shared tile.
                    if (half_g == 0) {
                        __syncthreads();
                    }
                }

                // Exact Group128 FP32 dequantization.
#pragma unroll
                for (int wm = 0; wm < 2; ++wm) {
                    const float as_v = sAs[m_base_w + wm * 8 + q];
#pragma unroll
                    for (int wn = 0; wn < 4; ++wn) {
                        const int c0 = n_base_w + wn * 8 + t * 2;
                        gate_acc[wm][wn][0] = fmaf(
                            static_cast<float>(i_acc[wm][wn][0]), as_v * sBs[c0], gate_acc[wm][wn][0]);
                        gate_acc[wm][wn][1] = fmaf(
                            static_cast<float>(i_acc[wm][wn][1]), as_v * sBs[c0 + 1], gate_acc[wm][wn][1]);
                    }
                }
                // Keep the last tile and both group scales live until every warp
                // has consumed them, before any writer starts the next group.
                __syncthreads();
            }

            // Reconstruct xn[r, s, c] from live hc_streams_fp16 * rrms * (1+w) and fuse hc_gate_mix!
#pragma unroll
            for (int wm = 0; wm < 2; ++wm) {
                const int r_loc = m_base_w + wm * 8 + q;
                const int32_t r_g = m0 + r_loc;
                if (r_g < rows) {
                    const float rrms = sRrms[r_loc];
                    const int64_t row_off =
                        (static_cast<int64_t>(r_g) * kHcCount + s) * H64 + h0;
#pragma unroll
                    for (int wn = 0; wn < 4; ++wn) {
                        const int c0 = n_base_w + wn * 8 + t * 2;
                        const __half2 h_raw = __ldg(
                            reinterpret_cast<const __half2*>(hc_streams_fp16 + row_off + c0));
                        const float2 hf = __half22float2(h_raw);
                        const __half2 xn_h2 = __floats2half2_rn(
                            hf.x * rrms * sNw[c0], hf.y * rrms * sNw[c0 + 1]);
                        const float2 xn = __half22float2(xn_h2);
                        const float g0 = __half2float(__float2half_rn(gate_acc[wm][wn][0]));
                        const float g1 = __half2float(__float2half_rn(gate_acc[wm][wn][1]));
                        mix_acc[wm][wn][0] = fmaf(ptx_sigmoid_f32(g0), xn.x, mix_acc[wm][wn][0]);
                        mix_acc[wm][wn][1] = fmaf(ptx_sigmoid_f32(g1), xn.y, mix_acc[wm][wn][1]);
                    }
                }
            }
            __syncthreads();
        }

        // Write final mixed block_in = 0.25f * sum_{s=0..3} sigmoid(gate_s) * xn_s.
#pragma unroll
        for (int wm = 0; wm < 2; ++wm) {
            const int32_t r_g = m0 + m_base_w + wm * 8 + q;
            if (r_g < rows) {
                const int64_t out_row = static_cast<int64_t>(r_g) * H64 + h0;
#pragma unroll
                for (int wn = 0; wn < 4; ++wn) {
                    const int c0 = n_base_w + wn * 8 + t * 2;
                    *reinterpret_cast<__half2*>(out_block_in_fp16 + out_row + c0) =
                        __floats2half2_rn(mix_acc[wm][wn][0] * 0.25f, mix_acc[wm][wn][1] * 0.25f);
                }
            }
        }
        if (m0 + static_cast<int32_t>(gridDim.y) * kImmaBM < rows) {
            __syncthreads();
        }
    }
}

}  // namespace

// =========================================================================
// Exported C-ABI Entry Points (Contract C-102.1)
// =========================================================================

extern "C" Sm75Status sm75_hc_stage1_norm_int8_inj_sm75(
    void* hc_streams_fp16,
    const void* block_out_fp16,
    const void* norm_w_fp32,
    const void* w_inj_fp16,
    int8_t* out_q_int8,
    float* out_s_fp32,
    float* out_rrms_fp32,
    void* out_inj_fp16,
    int32_t rows,
    int32_t hidden_dim,
    float eps,
    Sm75Stream stream) {
    if (rows < 0 || hidden_dim <= 0 || (hidden_dim & 127) != 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (hc_streams_fp16 == nullptr || norm_w_fp32 == nullptr ||
        out_q_int8 == nullptr || out_s_fp32 == nullptr || out_rrms_fp32 == nullptr) {
        return SM75_ERR_INVALID_ARG;
    }
    if (w_inj_fp16 != nullptr && out_inj_fp16 == nullptr) {
        return SM75_ERR_INVALID_ARG;
    }
    if (rows == 0) {
        return SM75_OK;
    }

    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    __half* hc_ptr = static_cast<__half*>(hc_streams_fp16);
    const __half* blk_ptr = static_cast<const __half*>(block_out_fp16);
    const __half* nw_ptr = static_cast<const __half*>(norm_w_fp32);
    const __half* winj_ptr = static_cast<const __half*>(w_inj_fp16);
    __half* inj_out_ptr = static_cast<__half*>(out_inj_fp16);

    const bool aligned =
        is_aligned_8(hc_streams_fp16) && is_aligned_8(norm_w_fp32) && is_aligned_4(out_q_int8) &&
        (block_out_fp16 == nullptr || is_aligned_8(block_out_fp16)) &&
        (w_inj_fp16 == nullptr || is_aligned_8(w_inj_fp16));
    const unsigned int gx = static_cast<unsigned int>(rows);

    if (hidden_dim <= kStage1Warps * 128) {
        if (aligned) {
            hc_stage1_norm_int8_inj_kernel<true, true><<<gx, kStage1Threads, 0, cu_stream>>>(
                hc_ptr, blk_ptr, nw_ptr, winj_ptr, out_q_int8, out_s_fp32, out_rrms_fp32,
                inj_out_ptr, rows, hidden_dim, eps);
        } else {
            hc_stage1_norm_int8_inj_kernel<false, true><<<gx, kStage1Threads, 0, cu_stream>>>(
                hc_ptr, blk_ptr, nw_ptr, winj_ptr, out_q_int8, out_s_fp32, out_rrms_fp32,
                inj_out_ptr, rows, hidden_dim, eps);
        }
    } else {
        if (aligned) {
            hc_stage1_norm_int8_inj_kernel<true, false><<<gx, kStage1Threads, 0, cu_stream>>>(
                hc_ptr, blk_ptr, nw_ptr, winj_ptr, out_q_int8, out_s_fp32, out_rrms_fp32,
                inj_out_ptr, rows, hidden_dim, eps);
        } else {
            hc_stage1_norm_int8_inj_kernel<false, false><<<gx, kStage1Threads, 0, cu_stream>>>(
                hc_ptr, blk_ptr, nw_ptr, winj_ptr, out_q_int8, out_s_fp32, out_rrms_fp32,
                inj_out_ptr, rows, hidden_dim, eps);
        }
    }
    return (cudaGetLastError() == cudaSuccess) ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_hc_stage2_up_imma_gate_mix_sm75(
    const int8_t* down_q_int8,
    const float* down_s_fp32,
    const int8_t* w_up_int8,
    const float* w_up_s_fp32,
    const void* hc_streams_fp16,
    const float* rrms_fp32,
    const void* norm_w_fp32,
    const void* inj_fp16,
    void* out_block_in_fp16,
    int32_t rows,
    int32_t hidden_dim,
    int32_t bottleneck_dim,
    Sm75Stream stream) {
    (void)inj_fp16;
    if (rows < 0 || hidden_dim <= 0 || bottleneck_dim <= 0 ||
        (hidden_dim & 63) != 0 || (bottleneck_dim & 127) != 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (down_q_int8 == nullptr || down_s_fp32 == nullptr ||
        w_up_int8 == nullptr || w_up_s_fp32 == nullptr ||
        hc_streams_fp16 == nullptr || rrms_fp32 == nullptr ||
        norm_w_fp32 == nullptr || out_block_in_fp16 == nullptr) {
        return SM75_ERR_INVALID_ARG;
    }
    if (!is_aligned_16(w_up_int8) || !is_aligned_4(hc_streams_fp16) ||
        !is_aligned_4(out_block_in_fp16)) {
        return SM75_ERR_UNSUPPORTED;
    }
    if (rows == 0) {
        return SM75_OK;
    }

    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    const unsigned int gx = static_cast<unsigned int>(hidden_dim / kImmaBN);
    const int32_t m_blocks = (rows + kImmaBM - 1) / kImmaBM;
    const unsigned int gy = static_cast<unsigned int>(m_blocks <= 65535 ? m_blocks : 65535);
    const dim3 grid(gx, gy);

    if (is_aligned_16(down_q_int8)) {
        hc_stage2_up_imma_gate_mix_kernel<true><<<grid, kStage2Threads, 0, cu_stream>>>(
            down_q_int8,
            down_s_fp32,
            reinterpret_cast<const int4*>(w_up_int8),
            w_up_s_fp32,
            static_cast<const __half*>(hc_streams_fp16),
            rrms_fp32,
            static_cast<const __half*>(norm_w_fp32),
            static_cast<__half*>(out_block_in_fp16),
            rows,
            hidden_dim,
            bottleneck_dim);
    } else {
        hc_stage2_up_imma_gate_mix_kernel<false><<<grid, kStage2Threads, 0, cu_stream>>>(
            down_q_int8,
            down_s_fp32,
            reinterpret_cast<const int4*>(w_up_int8),
            w_up_s_fp32,
            static_cast<const __half*>(hc_streams_fp16),
            rrms_fp32,
            static_cast<const __half*>(norm_w_fp32),
            static_cast<__half*>(out_block_in_fp16),
            rows,
            hidden_dim,
            bottleneck_dim);
    }
    return (cudaGetLastError() == cudaSuccess) ? SM75_OK : SM75_ERR_CUDA;
}
