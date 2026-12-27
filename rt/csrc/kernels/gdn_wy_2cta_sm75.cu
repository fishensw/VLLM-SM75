// SPDX-License-Identifier: Apache-2.0
// Pure C-ABI SM75 (Turing / Tesla T10) 2-CTA/SM Fused WY Prefill for Gated DeltaNet (GDN)
// (Contract C-201.2):
//   1. sm75_gdn_wy_prep_ap_2cta_sm75     (2-phase KD=64 GQA-shared Q/K + exact in-place FP32
//                                         T=(I+A)^{-1}, SMEM = 21,776 B <= 28 KiB, 2 CTAs/SM)
//   2. sm75_gdn_wy_recurrent_o_2cta_sm75 (2-phase KD=64, BV=16, exact FP32 register recurrent
//                                         state S[128,16], SMEM = 21,760 B <= 28 KiB, 2 CTAs/SM,
//                                         grid=(num_seqs*H, ceil(V/16))=96 CTAs on TP4 -> 0 idle SMs)
//
// Mathematical equivalence with rt/csrc/kernels/gdn_wy_sm75.cu & gdn_chunk.cu (BT=64, D=128):
//   A_{r,c}     = beta_r * (k_r . k_c) * exp(g_r - g_c)      (r > c, strict lower)
//   T           = (I + A)^{-1}                                (unit lower, exact FP32 block-16 solve)
//   A_bar_{r,c} = T_{r,c} * beta_c                            (c <= r, stored FP16 [H, T, 64])
//   P_{r,c}     = (q_r . k_c) * exp(g_r - g_c)                (c <= r, stored FP16 [H, T, 64])
//   v_eff       = V - diag(exp(g)) * (K @ S_old^T)            (S in exact FP32 registers)
//   v_new       = A_bar @ v_eff
//   S_next      = S_old * exp(g_last) + K^T @ (v_new * exp(g_last - g))
//   O           = (diag(exp(g)) * (Q @ S_old^T) + P @ v_new) * scale
//
// SM75 Hard Constraints:
//   - Strictly sm_75 PTX (mma.m16n8k8.f32.f16, ldmatrix.m8n8.{x4,x2}[.trans], ex2.approx.ftz.f32)
//   - Strictly 0 B LMEM + 0 B STACK, SMEM <= 28 KiB, __launch_bounds__(256, 2) (50% warp occupancy)
//   - Zero PyTorch / Python headers; 100% CUDA Graph capture/replay safe; pure LF.

#include "sm75_aot.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>

namespace {

constexpr int kBT = 64;
constexpr int kKD = 128;
constexpr int kKDHalf = 64;
constexpr int kBV = 16;
constexpr int kPadK64 = kKDHalf + 8;   // 72 halves (144 B = 36 banks): conflict-free ldmatrix
constexpr int kPadV16 = kBV + 8;       // 24 halves ( 48 B = 12 banks): conflict-free ldmatrix
constexpr int kLdaAP = kBT + 8;        // 72 halves (144 B = 36 banks): conflict-free ldmatrix
constexpr int kLdaF32 = kBT + 4;       // 68 floats (272 B): 16B aligned float4 + conflict-free
constexpr int kLdaX16 = 20;            // 20 floats ( 80 B): 16B aligned float4 + conflict-free

uint8_t g_gdn2cta_carveout_set[64] = {};

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ uint32_t half2_to_u32(half2 h) {
    __half2_raw raw = h;
    return static_cast<uint32_t>(raw.x) | (static_cast<uint32_t>(raw.y) << 16);
}

__device__ __forceinline__ float ptx_exp2_f32(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float ptx_exp_f32(float x) {
    constexpr float kLog2E = 1.44269504088896340736f;
    return ptx_exp2_f32(x * kLog2E);
}

__device__ __forceinline__ void ldsm_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_u32(p)));
}

__device__ __forceinline__ void ldsm_x4_t(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_u32(p)));
}

__device__ __forceinline__ void ldsm_x2_t(uint32_t& r0, uint32_t& r1, const void* p) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];"
        : "=r"(r0), "=r"(r1)
        : "r"(smem_u32(p)));
}

__device__ __forceinline__ void mma1688_f16(
    float* d, uint32_t a0, uint32_t a1, uint32_t b0) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(b0));
}

// Cooperatively load [kBT][64] FP16 half-slice from global (row stride ld) into shared [kBT][72].
__device__ __forceinline__ void load_kd64_tile(
    half* s, const half* __restrict__ g, int64_t ld, int nvalid, int tid) {
    constexpr int kChunks = kKDHalf / 8;  // 8 x uint4 per row (512 total -> 2 per thread)
#pragma unroll
    for (int idx = tid; idx < kBT * kChunks; idx += 256) {
        const int r = idx >> 3;
        const int c = (idx & 7) << 3;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (r < nvalid) {
            v = *reinterpret_cast<const uint4*>(g + static_cast<int64_t>(r) * ld + c);
        }
        *reinterpret_cast<uint4*>(s + r * kPadK64 + c) = v;
    }
}

// Cooperatively load [kBT][kBT] FP16 tile from head-major [H, T, 64] into shared [kBT][72].
__device__ __forceinline__ void load_ap64_tile(
    half* s, const half* __restrict__ g, int nvalid, int tid) {
    constexpr int kChunks = kBT / 8;  // 8 x uint4 per row
#pragma unroll
    for (int idx = tid; idx < kBT * kChunks; idx += 256) {
        const int r = idx >> 3;
        const int c = (idx & 7) << 3;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (r < nvalid) {
            v = *reinterpret_cast<const uint4*>(g + static_cast<int64_t>(r) * kBT + c);
        }
        *reinterpret_cast<uint4*>(s + r * kLdaAP + c) = v;
    }
}

// =========================================================================
// Kernel 1: sm75_gdn_wy_prep_ap_2cta_sm75
// Grid = (nt_grid, Hg), Block = 256 (8 warps), __launch_bounds__(256, 2) -> 2 CTAs/SM!
//
// Exact Shared Memory Accounting (strictly <= 28 KiB):
//   s_main union (21,248 B):
//     - Phase A: sK64[64][72] (9,216 B) + sQ64[64][72] (9,216 B) = 18,432 B
//     - Phase B: sP_stage[64][64] (8,192 B)
//     - Phase C: sT[64][68] FP32 (17,408 B, lower=T, upper=A) + sX[3][16][20] FP32 (3,840 B) = 21,248 B
//   sG[64]    FP32 =   256 B
//   sB[64]    FP32 =   256 B
//   s_meta[4] I32  =    16 B
//   TOTAL          = 21,776 B = 21.27 KiB (strictly <= 28 KiB; 2 CTAs/SM = 42.53 KiB <= 48 KiB!)
// =========================================================================
constexpr size_t kPrep2CtaMainBytes =
    static_cast<size_t>(kBT) * kLdaF32 * sizeof(float) +
    3u * 16u * kLdaX16 * sizeof(float);  // 17,408 + 3,840 = 21,248 B
constexpr size_t kPrep2CtaPhaseABytes =
    2u * static_cast<size_t>(kBT) * kPadK64 * sizeof(half);  // 18,432 B
static_assert(kPrep2CtaPhaseABytes <= kPrep2CtaMainBytes,
              "Phase A sK64+sQ64 must fit inside s_main");
constexpr size_t kPrep2CtaSmemBytes =
    kPrep2CtaMainBytes + 2u * kBT * sizeof(float) + 16u;  // 21,776 B
static_assert(kPrep2CtaSmemBytes == 21776 && kPrep2CtaSmemBytes <= 28 * 1024,
              "prep_ap_2cta SMEM must be 21,776 B <= 28 KiB");

__global__ void __launch_bounds__(256, 2)
gdn_wy_prep_ap_2cta_sm75_kernel(
    const half* __restrict__ q,
    const half* __restrict__ k,
    const float* __restrict__ beta,
    const float* g_in,
    float* g_cumsum_out,
    half* __restrict__ a_bar_out,
    half* __restrict__ p_out,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ chunk_indices,
    int32_t total_tokens,
    int32_t num_seqs,
    int32_t t_fixed,
    int32_t H,
    int32_t Hg) {
    __shared__ __align__(16) union {
        struct {
            half sK64[kBT][kPadK64];
            half sQ64[kBT][kPadK64];
        } qk;
        half sP_stage[kBT][kBT];
        struct {
            float sT[kBT][kLdaF32];
            float sX[3][16][kLdaX16];
        } inv;
    } smem;
    __shared__ __align__(16) float sG[kBT];
    __shared__ __align__(16) float sB[kBT];
    __shared__ int32_t s_meta[4];  // [0]=tok0, [1]=nval, [2]=active, [3]=w0_sum_bits

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wp = tid >> 5;
    const int gq = lane >> 2;
    const int tq = lane & 3;
    const int j = lane >> 3;
    const int i = lane & 7;

    const int i_tg = static_cast<int>(blockIdx.x);
    const int hk = static_cast<int>(blockIdx.y);
    const int group_size = H / Hg;

    if (tid == 0) {
        int32_t bos = 0;
        int32_t tn = 0;
        int32_t it = 0;
        int32_t active = 0;
        if (chunk_indices != nullptr) {
            const int32_t n = chunk_indices[2 * i_tg];
            it = chunk_indices[2 * i_tg + 1];
            if (n >= 0 && n < num_seqs && it >= 0) {
                bos = (cu_seqlens != nullptr) ? cu_seqlens[n] : (n * t_fixed);
                tn = (cu_seqlens != nullptr) ? (cu_seqlens[n + 1] - bos) : t_fixed;
                if (it * kBT < tn) active = 1;
            }
        } else if (cu_seqlens == nullptr) {
            const int32_t nt_seq = (t_fixed + kBT - 1) / kBT;
            const int32_t n = (nt_seq > 0) ? (i_tg / nt_seq) : num_seqs;
            if (n < num_seqs) {
                it = i_tg - n * nt_seq;
                bos = n * t_fixed;
                tn = t_fixed;
                if (it * kBT < tn) active = 1;
            }
        } else if (num_seqs == 1) {
            bos = cu_seqlens[0];
            tn = cu_seqlens[1] - bos;
            it = i_tg;
            if (it * kBT < tn) active = 1;
        } else {
            int32_t acc_chunks = 0;
            for (int32_t n = 0; n < num_seqs; ++n) {
                const int32_t b_n = cu_seqlens[n];
                const int32_t len_n = cu_seqlens[n + 1] - b_n;
                const int32_t ntn = (len_n > 0) ? ((len_n + kBT - 1) / kBT) : 0;
                if (i_tg < acc_chunks + ntn) {
                    bos = b_n;
                    tn = len_n;
                    it = i_tg - acc_chunks;
                    active = 1;
                    break;
                }
                acc_chunks += ntn;
            }
        }
        const int32_t t0 = it * kBT;
        const int32_t rem = tn - t0;
        s_meta[0] = bos + t0;
        s_meta[1] = (rem > kBT) ? kBT : (rem > 0 ? rem : 0);
        s_meta[2] = active;
        s_meta[3] = 0;
    }
    __syncthreads();

    if (s_meta[2] == 0) return;
    const int64_t tok0 = static_cast<int64_t>(s_meta[0]);
    const int nval = s_meta[1];

    const int mi = wp >> 1;      // 0..3 -> rows [16*mi, +16)
    const int nh = wp & 1;       // 0..1 -> cols [32*nh, +32)
    const int mrow = mi * 16;
    const int64_t qk_ld = static_cast<int64_t>(Hg) * kKD;
    const half* k_base = k + (tok0 * Hg + hk) * kKD;
    const half* q_base = q + (tok0 * Hg + hk) * kKD;

    // Step 1: 2-phase KD=64 GQA-shared load of K & Q -> compute BOTH Q@K^T and K@K^T in 1 HBM pass.
    float acc_qk[4][4];
    float acc_kk[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            acc_qk[nt][e] = 0.0f;
            acc_kk[nt][e] = 0.0f;
        }
    }

#pragma unroll
    for (int kd_half = 0; kd_half < 2; ++kd_half) {
        const int k_off = kd_half * kKDHalf;
        load_kd64_tile(&smem.qk.sK64[0][0], k_base + k_off, qk_ld, nval, tid);
        load_kd64_tile(&smem.qk.sQ64[0][0], q_base + k_off, qk_ld, nval, tid);
        __syncthreads();

        if (nh * 32 <= mrow + 15) {
#pragma unroll
            for (int ks = 0; ks < kKDHalf; ks += 16) {
                uint32_t a0, a1, a2, a3;
                uint32_t b[2][4];
#pragma unroll
                for (int np = 0; np < 2; ++np) {
                    ldsm_x4(b[np][0], b[np][1], b[np][2], b[np][3],
                            &smem.qk.sK64[nh * 32 + np * 16 + (j >> 1) * 8 + i][ks + (j & 1) * 8]);
                }
                ldsm_x4(a0, a1, a2, a3,
                        &smem.qk.sQ64[mrow + i + (j & 1) * 8][ks + (j >> 1) * 8]);
#pragma unroll
                for (int np = 0; np < 2; ++np) {
                    mma1688_f16(acc_qk[np * 2 + 0], a0, a1, b[np][0]);
                    mma1688_f16(acc_qk[np * 2 + 1], a0, a1, b[np][2]);
                    mma1688_f16(acc_qk[np * 2 + 0], a2, a3, b[np][1]);
                    mma1688_f16(acc_qk[np * 2 + 1], a2, a3, b[np][3]);
                }
                ldsm_x4(a0, a1, a2, a3,
                        &smem.qk.sK64[mrow + i + (j & 1) * 8][ks + (j >> 1) * 8]);
#pragma unroll
                for (int np = 0; np < 2; ++np) {
                    mma1688_f16(acc_kk[np * 2 + 0], a0, a1, b[np][0]);
                    mma1688_f16(acc_kk[np * 2 + 1], a0, a1, b[np][2]);
                    mma1688_f16(acc_kk[np * 2 + 0], a2, a3, b[np][1]);
                    mma1688_f16(acc_kk[np * 2 + 1], a2, a3, b[np][3]);
                }
            }
        }
        __syncthreads();
    }

    // Step 2: Emit causal gated P[hh, tok, 0..63] (+ optional fused BT=64 inclusive cumsum).
    for (int sub = 0; sub < group_size; ++sub) {
        const int hh = hk * group_size + sub;
        if (tid < kBT) {
            float gv = (tid < nval) ? g_in[(tok0 + tid) * static_cast<int64_t>(H) + hh] : 0.0f;
            if (g_cumsum_out != nullptr) {
#pragma unroll
                for (int off = 1; off < 32; off <<= 1) {
                    const float prev = __shfl_up_sync(0xffffffffu, gv, off);
                    if (lane >= off) gv += prev;
                }
                if (tid == 31) s_meta[3] = __float_as_int(gv);
            }
            sG[tid] = gv;
        }
        __syncthreads();
        if (g_cumsum_out != nullptr && tid < kBT) {
            float gv = sG[tid];
            if (wp == 1) {
                gv += __int_as_float(s_meta[3]);
                sG[tid] = gv;
            }
            if (tid < nval) {
                g_cumsum_out[(tok0 + tid) * static_cast<int64_t>(H) + hh] = gv;
            }
        }
        __syncthreads();

#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
            for (int half_ = 0; half_ < 2; ++half_) {
                const int r = mrow + gq + half_ * 8;
                const int c0 = nh * 32 + nt * 8 + tq * 2;
                const float gr = sG[r];
                const float p0 = (c0 <= r && r < nval)
                                     ? (acc_qk[nt][half_ * 2 + 0] * ptx_exp_f32(gr - sG[c0]))
                                     : 0.0f;
                const float p1 = (c0 + 1 <= r && r < nval)
                                     ? (acc_qk[nt][half_ * 2 + 1] * ptx_exp_f32(gr - sG[c0 + 1]))
                                     : 0.0f;
                *reinterpret_cast<half2*>(&smem.sP_stage[r][c0]) = __floats2half2_rn(p0, p1);
            }
        }
        __syncthreads();

        half* p_dst = p_out + (static_cast<int64_t>(hh) * total_tokens + tok0) * kBT;
#pragma unroll
        for (int idx = tid; idx < kBT * (kBT / 8); idx += 256) {
            const int r = idx >> 3;
            const int c = (idx & 7) << 3;
            if (r < nval) {
                *reinterpret_cast<uint4*>(p_dst + static_cast<int64_t>(r) * kBT + c) =
                    *reinterpret_cast<const uint4*>(&smem.sP_stage[r][c]);
            }
        }
        __syncthreads();
    }

    // Step 3: For each value head hh in group: exact FP32 in-place T = (I + A)^{-1} inside
    // sT[64][68] (diagonal+lower = T, mirror upper blocks = A_{R,C}) + sX[3][16][20],
    // then emit A_bar[hh, tok, c] = fp16(T[r, c] * beta[c]).
    const float* g_src = (g_cumsum_out != nullptr) ? g_cumsum_out : g_in;
    for (int sub = 0; sub < group_size; ++sub) {
        const int hh = hk * group_size + sub;
        if (tid < kBT) {
            const int64_t goff = (tok0 + tid) * static_cast<int64_t>(H) + hh;
            sG[tid] = (tid < nval) ? g_src[goff] : 0.0f;
            sB[tid] = (tid < nval) ? beta[goff] : 0.0f;
        }
        __syncthreads();

        // 3a. Materialize strict lower A_{R,C}: diagonal blocks into sT(R,R), off-diag into sT(C,R).
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int r = mrow + gq + (e >> 1) * 8;
                const int c = nh * 32 + nt * 8 + tq * 2 + (e & 1);
                if (r > c) {
                    const float val = (r < nval)
                                          ? (acc_kk[nt][e] * sB[r] * ptx_exp_f32(sG[r] - sG[c]))
                                          : 0.0f;
                    const int R = r >> 4;
                    const int C = c >> 4;
                    if (R == C) {
                        smem.inv.sT[r][c] = val;
                    } else {
                        smem.inv.sT[(C << 4) | (r & 15)][(R << 4) | (c & 15)] = val;
                    }
                }
            }
        }
        __syncthreads();

        // 3b. Invert the four 16x16 diagonal blocks via exact FP32 forward substitution in registers.
        float col[16];
        if (wp < 2) {
            const int base = (wp * 2 + (lane >> 4)) * 16;
            const int c = lane & 15;
#pragma unroll
            for (int r = 0; r < 16; ++r) {
                float x = (r == c) ? 1.0f : 0.0f;
                if (r > c) {
                    x = -smem.inv.sT[base + r][base + c];
#pragma unroll
                    for (int m = 1; m < r; ++m) {
                        if (m > c) {
                            x -= smem.inv.sT[base + r][base + m] * col[m];
                        }
                    }
                }
                col[r] = x;
            }
        }
        __syncthreads();
        if (wp < 2) {
            const int base = (wp * 2 + (lane >> 4)) * 16;
            const int c = lane & 15;
#pragma unroll
            for (int r = 0; r < 16; ++r) {
                smem.inv.sT[base + r][base + c] = col[r];
            }
        }
        __syncthreads();

        // 3c. Off-diagonal 16x16 blocks by distance d = 1, 2, 3:
        //     X_{R,C} = sum_{M=C}^{R-1} A_{R,M} T_{M,C} -> sX[C], then T_{R,C} = -T_{R,R} X_{R,C}.
        {
            const int c0 = (tid & 3) * 4;
            const int r = (tid >> 2) & 15;
            const int blk = tid >> 6;
#pragma unroll
            for (int d = 1; d < 4; ++d) {
                if (blk < 4 - d) {
                    const int C = blk;
                    const int R = C + d;
                    float4 x = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
                    for (int off = 0; off < d; ++off) {
                        const int M = C + off;
#pragma unroll
                        for (int m = 0; m < 16; ++m) {
                            const float a = smem.inv.sT[16 * M + r][16 * R + m];
                            const float4 t = *reinterpret_cast<const float4*>(
                                &smem.inv.sT[16 * M + m][16 * C + c0]);
                            x.x = fmaf(a, t.x, x.x);
                            x.y = fmaf(a, t.y, x.y);
                            x.z = fmaf(a, t.z, x.z);
                            x.w = fmaf(a, t.w, x.w);
                        }
                    }
                    *reinterpret_cast<float4*>(&smem.inv.sX[blk][r][c0]) = x;
                }
                __syncthreads();
                if (blk < 4 - d) {
                    const int C = blk;
                    const int R = C + d;
                    float4 y = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
                    for (int m = 0; m < 16; ++m) {
                        const float a = smem.inv.sT[16 * R + r][16 * R + m];
                        const float4 t =
                            *reinterpret_cast<const float4*>(&smem.inv.sX[blk][m][c0]);
                        y.x = fmaf(a, t.x, y.x);
                        y.y = fmaf(a, t.y, y.y);
                        y.z = fmaf(a, t.z, y.z);
                        y.w = fmaf(a, t.w, y.w);
                    }
                    *reinterpret_cast<float4*>(&smem.inv.sT[16 * R + r][16 * C + c0]) =
                        make_float4(-y.x, -y.y, -y.z, -y.w);
                }
                __syncthreads();
            }
        }

        // 3d. Scale lower triangle by beta[c] and write coalesced 16B FP16 rows to A_bar[hh, tok, 0..63].
        half* a_dst = a_bar_out + (static_cast<int64_t>(hh) * total_tokens + tok0) * kBT;
#pragma unroll
        for (int idx = tid; idx < kBT * (kBT / 8); idx += 256) {
            const int r = idx >> 3;
            const int c0 = (idx & 7) << 3;
            if (r < nval) {
                const float4 t0 = *reinterpret_cast<const float4*>(&smem.inv.sT[r][c0 + 0]);
                const float4 t1 = *reinterpret_cast<const float4*>(&smem.inv.sT[r][c0 + 4]);
                const float4 b0 = *reinterpret_cast<const float4*>(&sB[c0 + 0]);
                const float4 b1 = *reinterpret_cast<const float4*>(&sB[c0 + 4]);
                const float v0 = (c0 + 0 <= r) ? (t0.x * b0.x) : 0.0f;
                const float v1 = (c0 + 1 <= r) ? (t0.y * b0.y) : 0.0f;
                const float v2 = (c0 + 2 <= r) ? (t0.z * b0.z) : 0.0f;
                const float v3 = (c0 + 3 <= r) ? (t0.w * b0.w) : 0.0f;
                const float v4 = (c0 + 4 <= r) ? (t1.x * b1.x) : 0.0f;
                const float v5 = (c0 + 5 <= r) ? (t1.y * b1.y) : 0.0f;
                const float v6 = (c0 + 6 <= r) ? (t1.z * b1.z) : 0.0f;
                const float v7 = (c0 + 7 <= r) ? (t1.w * b1.w) : 0.0f;
                uint4 packed;
                packed.x = half2_to_u32(__floats2half2_rn(v0, v1));
                packed.y = half2_to_u32(__floats2half2_rn(v2, v3));
                packed.z = half2_to_u32(__floats2half2_rn(v4, v5));
                packed.w = half2_to_u32(__floats2half2_rn(v6, v7));
                *reinterpret_cast<uint4*>(a_dst + static_cast<int64_t>(r) * kBT + c0) = packed;
            }
        }
        __syncthreads();
    }
}

// =========================================================================
// Kernel 2: sm75_gdn_wy_recurrent_o_2cta_sm75
// 2-phase KD=64, BV=16, Grid = (num_seqs * H, ceil(V / 16)), Block = 256 (8 warps).
// __launch_bounds__(256, 2) -> 2 CTAs/SM = 50% warp occupancy!
// On Qwen4 TP4 (H=12, V=128): grid=(12, 8) = 96 CTAs -> fills ALL 56 SMs with 0 idle SMs!
//
// Exact FP32 Register State (NEVER downgraded to FP16 SMEM):
//   8 warps arranged as 4x2 (wm = wp >> 1 in 0..3, wn = wp & 1 in 0..1):
//     S0[4] FP32 = k in [16*wm, +16),      v in [v0 + 8*wn, +8)
//     S1[4] FP32 = k in [64 + 16*wm, +16), v in [v0 + 8*wn, +8)
//   All 8 warps participate at 100% utilization in EVERY phase (1, 2, 3a, 3b, 4a, 4b)!
//
// Exact Shared Memory Accounting (strictly <= 28 KiB):
//   sBuf[64][72]  FP16 =  9,216 B  (K64 -> A_bar -> K64 -> Q64 -> P, disjoint lifetimes!)
//   sS[128][24]   FP16 =  6,144 B  (FP16 TC staging of S_old across Phases 1 & 4)
//   sV[64][24]    FP16 =  3,072 B  (raw V -> v_eff -> v_new_gated)
//   sVn[64][24]   FP16 =  3,072 B  (ungated v_new for P @ v_new)
//   sG[64]        FP32 =    256 B
//   TOTAL              = 21,760 B = 21.25 KiB (strictly <= 28 KiB; 2 CTAs/SM = 42.50 KiB <= 48 KiB!)
// =========================================================================
constexpr size_t kRec2CtaSmemBytes =
    static_cast<size_t>(kBT) * kPadK64 * sizeof(half) +
    static_cast<size_t>(kKD) * kPadV16 * sizeof(half) +
    2u * static_cast<size_t>(kBT) * kPadV16 * sizeof(half) +
    static_cast<size_t>(kBT) * sizeof(float);  // 21,760 B
static_assert(kRec2CtaSmemBytes == 21760 && kRec2CtaSmemBytes <= 28 * 1024,
              "recurrent_o_2cta SMEM must be 21,760 B <= 28 KiB");

__global__ void __launch_bounds__(256, 2)
gdn_wy_recurrent_o_2cta_sm75_kernel(
    const half* __restrict__ q,
    const half* __restrict__ k,
    const half* __restrict__ v,
    const half* __restrict__ a_bar,
    const half* __restrict__ p_mat,
    const float* __restrict__ g_cumsum,
    const float* h_state_in,
    half* __restrict__ out,
    float* h_state_out,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ state_indices,
    float* __restrict__ ckpt_state,
    const int32_t* __restrict__ ckpt_offsets,
    int64_t state_stride_seq,
    float scale,
    int32_t total_tokens,
    int32_t t_fixed,
    int32_t H,
    int32_t Hg,
    int32_t V) {
    __shared__ __align__(16) half sBuf[kBT][kPadK64];
    __shared__ __align__(16) half sS[kKD][kPadV16];
    __shared__ __align__(16) half sV[kBT][kPadV16];
    __shared__ __align__(16) half sVn[kBT][kPadV16];
    __shared__ __align__(16) float sG[kBT];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wp = tid >> 5;   // 0..7
    const int wm = wp >> 1;    // 0..3
    const int wn = wp & 1;     // 0..1
    const int gq = lane >> 2;  // 0..7
    const int tq = lane & 3;   // 0..3
    const int j = lane >> 3;   // 0..3
    const int i = lane & 7;    // 0..7

    const int i_nh = static_cast<int>(blockIdx.x);
    const int n = i_nh / H;
    const int hh = i_nh - n * H;
    const int hk = hh / (H / Hg);
    const int v0 = static_cast<int>(blockIdx.y) * kBV;

    int32_t slot = n;
    if (state_indices != nullptr) {
        slot = state_indices[n];
        if (slot < 0) return;
    }

    int32_t bos = 0;
    int32_t tn = 0;
    if (cu_seqlens != nullptr) {
        bos = cu_seqlens[n];
        tn = cu_seqlens[n + 1] - bos;
    } else {
        bos = n * t_fixed;
        tn = t_fixed;
    }
    const int32_t ntn = (tn > 0) ? ((tn + kBT - 1) / kBT) : 0;

    int32_t i_ckpt = -1;
    if (ckpt_state != nullptr && ckpt_offsets != nullptr) {
        const int32_t oc = ckpt_offsets[n];
        if (oc > 0 && (oc % kBT) == 0 && oc < tn) {
            i_ckpt = oc / kBT;
        }
    }

    const int64_t state_head_base =
        static_cast<int64_t>(slot) * state_stride_seq +
        static_cast<int64_t>(hh) * static_cast<int64_t>(V) * kKD;

    // Exact FP32 register recurrent state S0 (k in 0..63) and S1 (k in 64..127).
    float S0[4];
    float S1[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const int kk0 = wm * 16 + gq + (e >> 1) * 8;
        const int vv = v0 + wn * 8 + tq * 2 + (e & 1);
        float v_lo = 0.0f;
        float v_hi = 0.0f;
        if (h_state_in != nullptr && vv < V) {
            const int64_t row_off = state_head_base + static_cast<int64_t>(vv) * kKD;
            v_lo = h_state_in[row_off + kk0];
            v_hi = h_state_in[row_off + (kKDHalf + kk0)];
        }
        S0[e] = v_lo;
        S1[e] = v_hi;
    }

    const int64_t qk_ld = static_cast<int64_t>(Hg) * kKD;
    const int64_t vo_ld = static_cast<int64_t>(H) * V;
    const int mrow = wm * 16;

    for (int32_t it = 0; it < ntn; ++it) {
        const int32_t t0 = it * kBT;
        const int nval = (tn - t0 < kBT) ? (tn - t0) : kBT;
        const int64_t tok0 = static_cast<int64_t>(bos) + t0;
        const half* k_tok = k + (tok0 * Hg + hk) * kKD;
        const half* q_tok = q + (tok0 * Hg + hk) * kKD;

        // Optional mid-sequence prefix-cache checkpoint export (before chunk it).
        if (it == i_ckpt) {
            float* cp = ckpt_state +
                        (static_cast<int64_t>(i_nh) * static_cast<int64_t>(V)) * kKD;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int kk0 = wm * 16 + gq + (e >> 1) * 8;
                const int vv = v0 + wn * 8 + tq * 2 + (e & 1);
                if (vv < V) {
                    const int64_t row_off = static_cast<int64_t>(vv) * kKD;
                    cp[row_off + kk0] = S0[e];
                    cp[row_off + (kKDHalf + kk0)] = S1[e];
                }
            }
        }

        // Phase 0: Stage S_old -> sS[128][24] FP16, load V -> sV, g -> sG, K[:, 0..63] -> sBuf.
        {
            const int kk0 = wm * 16 + gq;
            const int vloc = wn * 8 + tq * 2;
            *reinterpret_cast<half2*>(&sS[kk0][vloc]) = __floats2half2_rn(S0[0], S0[1]);
            *reinterpret_cast<half2*>(&sS[kk0 + 8][vloc]) = __floats2half2_rn(S0[2], S0[3]);
            *reinterpret_cast<half2*>(&sS[kKDHalf + kk0][vloc]) = __floats2half2_rn(S1[0], S1[1]);
            *reinterpret_cast<half2*>(&sS[kKDHalf + kk0 + 8][vloc]) = __floats2half2_rn(S1[2], S1[3]);
        }
        if (tid < kBT * (kBV / 8)) {
            const int r = tid >> 1;
            const int c = (tid & 1) << 3;
            uint4 raw = make_uint4(0u, 0u, 0u, 0u);
            if (r < nval && (v0 + c) < V) {
                raw = *reinterpret_cast<const uint4*>(
                    v + ((tok0 + r) * H + hh) * static_cast<int64_t>(V) + v0 + c);
            }
            *reinterpret_cast<uint4*>(&sV[r][c]) = raw;
        }
        if (tid < kBT) {
            sG[tid] = (tid < nval) ? g_cumsum[(tok0 + tid) * static_cast<int64_t>(H) + hh] : 0.0f;
        }
        load_kd64_tile(&sBuf[0][0], k_tok, qk_ld, nval, tid);
        __syncthreads();

        // Phase 1: KS = K @ S_old in 2x KD=64 passes, then v_eff = V - exp(g) * KS -> sV.
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int ks = 0; ks < kKDHalf; ks += 16) {
            uint32_t a0, a1, a2, a3, b0, b1;
            ldsm_x4(a0, a1, a2, a3, &sBuf[mrow + i + (j & 1) * 8][ks + (j >> 1) * 8]);
            ldsm_x2_t(b0, b1, &sS[ks + (j & 1) * 8 + i][wn * 8]);
            mma1688_f16(acc, a0, a1, b0);
            mma1688_f16(acc, a2, a3, b1);
        }
        __syncthreads();

        load_kd64_tile(&sBuf[0][0], k_tok + kKDHalf, qk_ld, nval, tid);
        __syncthreads();
#pragma unroll
        for (int ks = 0; ks < kKDHalf; ks += 16) {
            uint32_t a0, a1, a2, a3, b0, b1;
            ldsm_x4(a0, a1, a2, a3, &sBuf[mrow + i + (j & 1) * 8][ks + (j >> 1) * 8]);
            ldsm_x2_t(b0, b1, &sS[kKDHalf + ks + (j & 1) * 8 + i][wn * 8]);
            mma1688_f16(acc, a0, a1, b0);
            mma1688_f16(acc, a2, a3, b1);
        }
#pragma unroll
        for (int half_ = 0; half_ < 2; ++half_) {
            const int t = mrow + gq + half_ * 8;
            const int vloc = wn * 8 + tq * 2;
            float x0 = 0.0f, x1 = 0.0f;
            if (t < nval && (v0 + vloc) < V) {
                const float2 vr = __half22float2(*reinterpret_cast<const half2*>(&sV[t][vloc]));
                const float eg = ptx_exp_f32(sG[t]);
                x0 = fmaf(-eg, acc[half_ * 2 + 0], vr.x);
                x1 = fmaf(-eg, acc[half_ * 2 + 1], vr.y);
            }
            *reinterpret_cast<half2*>(&sV[t][vloc]) = __floats2half2_rn(x0, x1);
        }
        __syncthreads();

        // Phase 2: v_new = A_bar @ v_eff (lower triangular ks <= mrow), emit sVn & gated sV.
        load_ap64_tile(
            &sBuf[0][0], a_bar + (static_cast<int64_t>(hh) * total_tokens + tok0) * kBT, nval, tid);
        __syncthreads();

        acc[0] = 0.0f; acc[1] = 0.0f; acc[2] = 0.0f; acc[3] = 0.0f;
        for (int ks = 0; ks <= mrow; ks += 16) {
            uint32_t a0, a1, a2, a3, b0, b1;
            ldsm_x4(a0, a1, a2, a3, &sBuf[mrow + i + (j & 1) * 8][ks + (j >> 1) * 8]);
            ldsm_x2_t(b0, b1, &sV[ks + (j & 1) * 8 + i][wn * 8]);
            mma1688_f16(acc, a0, a1, b0);
            mma1688_f16(acc, a2, a3, b1);
        }
        __syncthreads();

        const float gl = sG[nval - 1];
#pragma unroll
        for (int half_ = 0; half_ < 2; ++half_) {
            const int t = mrow + gq + half_ * 8;
            const int vloc = wn * 8 + tq * 2;
            float u0 = 0.0f, u1 = 0.0f, g0 = 0.0f, g1 = 0.0f;
            if (t < nval && (v0 + vloc) < V) {
                u0 = acc[half_ * 2 + 0];
                u1 = acc[half_ * 2 + 1];
                const float sc = ptx_exp_f32(gl - sG[t]);
                g0 = u0 * sc;
                g1 = u1 * sc;
            }
            *reinterpret_cast<half2*>(&sVn[t][vloc]) = __floats2half2_rn(u0, u1);
            *reinterpret_cast<half2*>(&sV[t][vloc]) = __floats2half2_rn(g0, g1);
        }
        __syncthreads();

        // Phase 3: State Recurrence S = S * exp(gl) + K^T @ v_new_gated (2x KD=64, 100% warp active).
        const float egl = ptx_exp_f32(gl);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            S0[e] *= egl;
            S1[e] *= egl;
        }
        load_kd64_tile(&sBuf[0][0], k_tok, qk_ld, nval, tid);
        __syncthreads();
#pragma unroll
        for (int ts = 0; ts < kBT; ts += 16) {
            uint32_t a0, a1, a2, a3, b0, b1;
            ldsm_x4_t(a0, a1, a2, a3, &sBuf[ts + (j >> 1) * 8 + i][wm * 16 + (j & 1) * 8]);
            ldsm_x2_t(b0, b1, &sV[ts + (j & 1) * 8 + i][wn * 8]);
            mma1688_f16(S0, a0, a1, b0);
            mma1688_f16(S0, a2, a3, b1);
        }
        __syncthreads();

        load_kd64_tile(&sBuf[0][0], k_tok + kKDHalf, qk_ld, nval, tid);
        __syncthreads();
#pragma unroll
        for (int ts = 0; ts < kBT; ts += 16) {
            uint32_t a0, a1, a2, a3, b0, b1;
            ldsm_x4_t(a0, a1, a2, a3, &sBuf[ts + (j >> 1) * 8 + i][wm * 16 + (j & 1) * 8]);
            ldsm_x2_t(b0, b1, &sV[ts + (j & 1) * 8 + i][wn * 8]);
            mma1688_f16(S1, a0, a1, b0);
            mma1688_f16(S1, a2, a3, b1);
        }
        __syncthreads();

        // Phase 4: Fused Output O = (exp(g) * (Q @ sS) + P @ sVn) * scale -> HBM.
        acc[0] = 0.0f; acc[1] = 0.0f; acc[2] = 0.0f; acc[3] = 0.0f;
        load_kd64_tile(&sBuf[0][0], q_tok, qk_ld, nval, tid);
        __syncthreads();
#pragma unroll
        for (int ks = 0; ks < kKDHalf; ks += 16) {
            uint32_t a0, a1, a2, a3, b0, b1;
            ldsm_x4(a0, a1, a2, a3, &sBuf[mrow + i + (j & 1) * 8][ks + (j >> 1) * 8]);
            ldsm_x2_t(b0, b1, &sS[ks + (j & 1) * 8 + i][wn * 8]);
            mma1688_f16(acc, a0, a1, b0);
            mma1688_f16(acc, a2, a3, b1);
        }
        __syncthreads();

        load_kd64_tile(&sBuf[0][0], q_tok + kKDHalf, qk_ld, nval, tid);
        __syncthreads();
#pragma unroll
        for (int ks = 0; ks < kKDHalf; ks += 16) {
            uint32_t a0, a1, a2, a3, b0, b1;
            ldsm_x4(a0, a1, a2, a3, &sBuf[mrow + i + (j & 1) * 8][ks + (j >> 1) * 8]);
            ldsm_x2_t(b0, b1, &sS[kKDHalf + ks + (j & 1) * 8 + i][wn * 8]);
            mma1688_f16(acc, a0, a1, b0);
            mma1688_f16(acc, a2, a3, b1);
        }
        __syncthreads();

#pragma unroll
        for (int half_ = 0; half_ < 2; ++half_) {
            const int t = mrow + gq + half_ * 8;
            const float eg = ptx_exp_f32(sG[t]);
            acc[half_ * 2 + 0] *= eg;
            acc[half_ * 2 + 1] *= eg;
        }

        load_ap64_tile(
            &sBuf[0][0], p_mat + (static_cast<int64_t>(hh) * total_tokens + tok0) * kBT, nval, tid);
        __syncthreads();
        for (int ss = 0; ss <= mrow; ss += 16) {
            uint32_t a0, a1, a2, a3, b0, b1;
            ldsm_x4(a0, a1, a2, a3, &sBuf[mrow + i + (j & 1) * 8][ss + (j >> 1) * 8]);
            ldsm_x2_t(b0, b1, &sVn[ss + (j & 1) * 8 + i][wn * 8]);
            mma1688_f16(acc, a0, a1, b0);
            mma1688_f16(acc, a2, a3, b1);
        }
#pragma unroll
        for (int half_ = 0; half_ < 2; ++half_) {
            const int t = mrow + gq + half_ * 8;
            const int vv = v0 + wn * 8 + tq * 2;
            if (t < nval && vv < V) {
                const int64_t off = (tok0 + t) * vo_ld + static_cast<int64_t>(hh) * V + vv;
                *reinterpret_cast<half2*>(out + off) = __floats2half2_rn(
                    acc[half_ * 2 + 0] * scale,
                    acc[half_ * 2 + 1] * scale);
            }
        }
        __syncthreads();
    }

    // Epilogue: Write exact FP32 final state S -> h_state_out[slot, hh, v, k].
    if (h_state_out != nullptr) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int kk0 = wm * 16 + gq + (e >> 1) * 8;
            const int vv = v0 + wn * 8 + tq * 2 + (e & 1);
            if (vv < V) {
                const int64_t row_off = state_head_base + static_cast<int64_t>(vv) * kKD;
                h_state_out[row_off + kk0] = S0[e];
                h_state_out[row_off + (kKDHalf + kk0)] = S1[e];
            }
        }
    }
}

void ensure_gdn2cta_carveout_once(cudaStream_t cu_stream) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) return;
    const int slot = dev & 63;
    if (g_gdn2cta_carveout_set[slot] != 0) return;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(cu_stream, &cap) == cudaSuccess &&
        cap != cudaStreamCaptureStatusNone) {
        return;
    }
    (void)cudaFuncSetAttribute(
        gdn_wy_prep_ap_2cta_sm75_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaFuncSetAttribute(
        gdn_wy_recurrent_o_2cta_sm75_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaGetLastError();
    g_gdn2cta_carveout_set[slot] = 1;
}

}  // namespace

extern "C" Sm75Status sm75_gdn_wy_prep_ap_2cta_sm75(
    const void*    q,
    const void*    k,
    const float*   beta,
    const float*   g_in,
    float*         g_cumsum_out,
    void*          a_bar_out,
    void*          p_out,
    const int32_t* cu_seqlens,
    const int32_t* chunk_indices,
    int32_t        total_tokens,
    int32_t        num_seqs,
    int32_t        nt_total,
    int32_t        H,
    int32_t        Hg,
    Sm75Stream     stream) {
    if (total_tokens < 0 || num_seqs <= 0 || H <= 0 || Hg <= 0 || (H % Hg) != 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (total_tokens == 0) {
        return SM75_OK;
    }
    if (q == nullptr || k == nullptr || beta == nullptr || g_in == nullptr ||
        a_bar_out == nullptr || p_out == nullptr) {
        return SM75_ERR_INVALID_ARG;
    }
    if (chunk_indices != nullptr && nt_total <= 0) {
        return SM75_ERR_INVALID_ARG;
    }

    int32_t t_fixed = 0;
    int32_t eff_nt = nt_total;
    if (cu_seqlens == nullptr) {
        if ((total_tokens % num_seqs) != 0) {
            return SM75_ERR_INVALID_ARG;
        }
        t_fixed = total_tokens / num_seqs;
        const int32_t auto_nt = num_seqs * ((t_fixed + kBT - 1) / kBT);
        if (eff_nt <= 0) {
            eff_nt = auto_nt;
        }
    } else if (eff_nt <= 0) {
        eff_nt = (total_tokens + kBT - 1) / kBT + (num_seqs - 1);
    }
    if (eff_nt <= 0) {
        return SM75_OK;
    }

    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    ensure_gdn2cta_carveout_once(cu_stream);
    const dim3 grid(static_cast<unsigned int>(eff_nt), static_cast<unsigned int>(Hg));
    gdn_wy_prep_ap_2cta_sm75_kernel<<<grid, 256, 0, cu_stream>>>(
        static_cast<const half*>(q),
        static_cast<const half*>(k),
        beta,
        g_in,
        g_cumsum_out,
        static_cast<half*>(a_bar_out),
        static_cast<half*>(p_out),
        cu_seqlens,
        chunk_indices,
        total_tokens,
        num_seqs,
        t_fixed,
        H,
        Hg);
    return (cudaGetLastError() == cudaSuccess) ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_gdn_wy_recurrent_o_2cta_sm75(
    const void*    q,
    const void*    k,
    const void*    v,
    const void*    a_bar,
    const void*    p_mat,
    const float*   g_cumsum,
    const float*   h_state_in,
    void*          out,
    float*         h_state_out,
    const int32_t* cu_seqlens,
    const int32_t* state_indices,
    float*         ckpt_state,
    const int32_t* ckpt_offsets,
    int64_t        state_stride_seq,
    float          scale,
    int32_t        total_tokens,
    int32_t        num_seqs,
    int32_t        H,
    int32_t        Hg,
    int32_t        V,
    int32_t        bv_hint,
    Sm75Stream     stream) {
    if (total_tokens < 0 || num_seqs <= 0 || H <= 0 || Hg <= 0 || (H % Hg) != 0 ||
        V <= 0 || (V & 7) != 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (bv_hint != 0 && bv_hint != 16 && bv_hint != 24 && bv_hint != 32) {
        return SM75_ERR_INVALID_ARG;
    }
    if (total_tokens == 0 && h_state_out == nullptr) {
        return SM75_OK;
    }
    if (total_tokens > 0 &&
        (q == nullptr || k == nullptr || v == nullptr || a_bar == nullptr ||
         p_mat == nullptr || g_cumsum == nullptr || out == nullptr)) {
        return SM75_ERR_INVALID_ARG;
    }

    int32_t t_fixed = 0;
    if (cu_seqlens == nullptr) {
        if ((total_tokens % num_seqs) != 0) {
            return SM75_ERR_INVALID_ARG;
        }
        t_fixed = total_tokens / num_seqs;
    }

    const int64_t eff_state_stride =
        (state_stride_seq > 0)
            ? state_stride_seq
            : (static_cast<int64_t>(H) * static_cast<int64_t>(V) * kKD);
    const float eff_scale = (scale > 0.0f) ? scale : (1.0f / sqrtf(static_cast<float>(kKD)));
    const int32_t nh = num_seqs * H;
    const int32_t v_tiles = (V + kBV - 1) / kBV;
    const dim3 grid(static_cast<unsigned int>(nh), static_cast<unsigned int>(v_tiles));
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    ensure_gdn2cta_carveout_once(cu_stream);

    gdn_wy_recurrent_o_2cta_sm75_kernel<<<grid, 256, 0, cu_stream>>>(
        static_cast<const half*>(q),
        static_cast<const half*>(k),
        static_cast<const half*>(v),
        static_cast<const half*>(a_bar),
        static_cast<const half*>(p_mat),
        g_cumsum,
        h_state_in,
        static_cast<half*>(out),
        h_state_out,
        cu_seqlens,
        state_indices,
        ckpt_state,
        ckpt_offsets,
        eff_state_stride,
        eff_scale,
        total_tokens,
        t_fixed,
        H,
        Hg,
        V);
    return (cudaGetLastError() == cudaSuccess) ? SM75_OK : SM75_ERR_CUDA;
}
