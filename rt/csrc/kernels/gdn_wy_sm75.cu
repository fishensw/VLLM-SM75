// SPDX-License-Identifier: Apache-2.0
// SM75 Native Tensor-Core Fused WY Prefill for Gated DeltaNet (GDN):
//   1. sm75_gdn_wy_prep_ap_fp16      (GQA-shared Q/K load per Hg, single-pass A_bar & P, SMEM <= 40 KiB)
//   2. sm75_gdn_wy_recurrent_o_fp16  (Single-pass fused WY recurrence + intra/inter O + h_final,
//                                     ZERO h[NT,H,128,128]/w/u/v_new HBM traffic, SMEM <= 56 KiB,
//                                     dynamic BV=32/24/16 grid scheduling for 56-SM Tesla T10)
//
// Mathematical equivalence with rt/csrc/kernels/gdn_chunk.cu (BT=64, D=128):
//   A_{r,c}     = beta_r * (k_r . k_c) * exp(g_r - g_c)      (r > c, strict lower)
//   T           = (I + A)^{-1}                                (unit lower, FP32 block-16 solve)
//   A_bar_{r,c} = T_{r,c} * beta_c                            (c <= r, stored FP16 [H, T, 64])
//   P_{r,c}     = (q_r . k_c) * exp(g_r - g_c)                (c <= r, stored FP16 [H, T, 64])
//   v_eff       = V - diag(exp(g)) * (K @ S^T)                (S in [K, V] register tile)
//   v_new       = A_bar @ v_eff                               (== T diag(beta) V - T diag(beta e^g) K S^T == u - w S^T)
//   S_next      = S * exp(g_last) + K^T @ (v_new * exp(g_last - g))
//   O           = (diag(exp(g)) * (Q @ S^T) + P @ v_new) * scale
//
// SM75 Hard Constraints:
//   - mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 + ldmatrix.sync.aligned.m8n8.{x4,x2}[.trans]
//   - Strictly 0 B LMEM and 0 B STACK (no dynamic local arrays, no libdevice .func calls)
//   - Inline PTX ex2.approx.ftz.f32 for all exponentials; explicit __launch_bounds__
//   - Zero PyTorch / Python headers; 100% CUDA Graph capture safe.

#include "sm75_aot.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>

namespace {

constexpr int kBT = 64;
constexpr int kKD = 128;
constexpr int kPadH = 8;           // 8 halves (16 B) padding: conflict-free ldmatrix
constexpr int kLdaF32 = kBT + 4;   // 68 floats (272 B): 16B aligned float4 + bank-conflict free
constexpr int kLdaAP = kBT + 8;    // 72 halves (144 B = 36 banks): conflict-free ldmatrix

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

// Cooperatively load [kBT][kKD] FP16 tile from global (row stride ld) into shared [kBT][kKD + kPadH].
template <int NT>
__device__ __forceinline__ void load_kd_tile(
    half* s, const half* __restrict__ g, int64_t ld, int nvalid, int tid) {
    constexpr int kChunks = kKD / 8;  // 16 x uint4 per row
#pragma unroll
    for (int idx = tid; idx < kBT * kChunks; idx += NT) {
        const int r = idx / kChunks;
        const int c = (idx % kChunks) * 8;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (r < nvalid) {
            v = *reinterpret_cast<const uint4*>(g + static_cast<int64_t>(r) * ld + c);
        }
        *reinterpret_cast<uint4*>(s + r * (kKD + kPadH) + c) = v;
    }
}

// Cooperatively load [kBT][kBT] FP16 tile from head-major [H, T, 64] into shared [kBT][kLdaAP].
template <int NT>
__device__ __forceinline__ void load_ap_tile(
    half* s, const half* __restrict__ g, int nvalid, int tid) {
    constexpr int kChunks = kBT / 8;  // 8 x uint4 per row
#pragma unroll
    for (int idx = tid; idx < kBT * kChunks; idx += NT) {
        const int r = idx / kChunks;
        const int c = (idx % kChunks) * 8;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (r < nvalid) {
            v = *reinterpret_cast<const uint4*>(g + static_cast<int64_t>(r) * kBT + c);
        }
        *reinterpret_cast<uint4*>(s + r * kLdaAP + c) = v;
    }
}

// =========================================================================
// Kernel 1: sm75_gdn_wy_prep_ap_fp16
// Grid = (nt_grid, Hg), Block = 256 (8 warps).
// GQA-shared Q and K load per key/query head hk:
//   - Computes Q @ K^T ONCE per (chunk, hk), emits P[hh, tok, 0..63] for all G = H/Hg heads.
//   - Computes K @ K^T ONCE per (chunk, hk), solves T = (I + A)^{-1} and emits
//     A_bar[hh, tok, 0..63] = T * diag(beta) for all G heads.
//   - Optional fused BT=64 inclusive chunk-local cumsum when g_cumsum_out != nullptr.
//
// Exact Shared Memory Accounting (strictly <= 40 KiB):
//   buf0: 17,408 B  (sK[64][136] FP16 -> reused as sA[64][68] FP32)
//   buf1: 17,408 B  (sQ[64][136] FP16 -> reused as sP_stage[64][64] FP16 -> sT[64][68] FP32)
//   sG  :    256 B  (float[64])
//   sB  :    256 B  (float[64])
//   sMeta:    16 B  (int32[4]: tok0, nval, active, w0_sum_bits)
//   TOTAL = 35,344 B = 34.52 KiB (strictly <= 40 KiB, fits in default 48 KiB SM75 static SMEM!)
// =========================================================================
constexpr size_t kPrepApBufBytes = static_cast<size_t>(kBT) * (kKD + kPadH) * sizeof(half);  // 17,408 B
static_assert(kPrepApBufBytes == static_cast<size_t>(kBT) * kLdaF32 * sizeof(float),
              "sK/sQ FP16 buffer and sA/sT FP32 buffer must match exactly (17,408 B)");
constexpr size_t kPrepApSmemBytes = 2 * kPrepApBufBytes + 2 * kBT * sizeof(float) + 16;      // 35,344 B
static_assert(kPrepApSmemBytes <= 40 * 1024, "prep_ap SMEM must stay <= 40 KiB");

__global__ void __launch_bounds__(256, 1)
gdn_wy_prep_ap_sm75_kernel(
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
    __shared__ __align__(16) unsigned char s_buf0[kPrepApBufBytes];
    __shared__ __align__(16) unsigned char s_buf1[kPrepApBufBytes];
    __shared__ __align__(16) float sG[kBT];
    __shared__ __align__(16) float sB[kBT];
    __shared__ int32_t s_meta[4];  // [0]=tok0, [1]=nval, [2]=valid, [3]=w0_sum_bits

    half (*sK)[kKD + kPadH] = reinterpret_cast<half (*)[kKD + kPadH]>(s_buf0);
    half (*sQ)[kKD + kPadH] = reinterpret_cast<half (*)[kKD + kPadH]>(s_buf1);
    half (*sP_stage)[kBT] = reinterpret_cast<half (*)[kBT]>(s_buf1);
    float (*sA)[kLdaF32] = reinterpret_cast<float (*)[kLdaF32]>(s_buf0);
    float (*sT)[kLdaF32] = reinterpret_cast<float (*)[kLdaF32]>(s_buf1);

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
                if (it * kBT < tn) {
                    active = 1;
                }
            }
        } else if (cu_seqlens == nullptr) {
            const int32_t nt_seq = (t_fixed + kBT - 1) / kBT;
            const int32_t n = (nt_seq > 0) ? (i_tg / nt_seq) : num_seqs;
            if (n < num_seqs) {
                it = i_tg - n * nt_seq;
                bos = n * t_fixed;
                tn = t_fixed;
                if (it * kBT < tn) {
                    active = 1;
                }
            }
        } else if (num_seqs == 1) {
            bos = cu_seqlens[0];
            tn = cu_seqlens[1] - bos;
            it = i_tg;
            if (it * kBT < tn) {
                active = 1;
            }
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

    if (s_meta[2] == 0) {
        return;
    }
    const int64_t tok0 = static_cast<int64_t>(s_meta[0]);
    const int nval = s_meta[1];

    // Step 1: Load shared K and Q tiles ONCE for key/query head hk (3x HBM saving on GQA=3).
    const int64_t qk_ld = static_cast<int64_t>(Hg) * kKD;
    load_kd_tile<256>(&sK[0][0], k + (tok0 * Hg + hk) * kKD, qk_ld, nval, tid);
    load_kd_tile<256>(&sQ[0][0], q + (tok0 * Hg + hk) * kKD, qk_ld, nval, tid);
    __syncthreads();

    const int mi = wp >> 1;      // 0..3 -> rows [16*mi, +16)
    const int nh = wp & 1;       // 0..1 -> cols [32*nh, +32)
    const int mrow = mi * 16;

    // Step 2: Compute raw Q @ K^T [64, 64] ONCE in registers (lower triangle nh*32 <= mrow+15).
    float acc_qk[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            acc_qk[nt][e] = 0.0f;
        }
    }
    if (nh * 32 <= mrow + 15) {
#pragma unroll
        for (int ks = 0; ks < kKD; ks += 16) {
            uint32_t a0, a1, a2, a3;
            uint32_t b[2][4];
            ldsm_x4(a0, a1, a2, a3, &sQ[mrow + i + (j & 1) * 8][ks + (j >> 1) * 8]);
#pragma unroll
            for (int np = 0; np < 2; ++np) {
                ldsm_x4(b[np][0], b[np][1], b[np][2], b[np][3],
                        &sK[nh * 32 + np * 16 + (j >> 1) * 8 + i][ks + (j & 1) * 8]);
            }
#pragma unroll
            for (int np = 0; np < 2; ++np) {
                mma1688_f16(acc_qk[np * 2 + 0], a0, a1, b[np][0]);
                mma1688_f16(acc_qk[np * 2 + 1], a0, a1, b[np][2]);
            }
#pragma unroll
            for (int np = 0; np < 2; ++np) {
                mma1688_f16(acc_qk[np * 2 + 0], a2, a3, b[np][1]);
                mma1688_f16(acc_qk[np * 2 + 1], a2, a3, b[np][3]);
            }
        }
    }
    __syncthreads();  // sQ in s_buf1 is now dead; s_buf1 reused as sP_stage[64][64]

    // Step 3: Emit causal gated P[hh, tok, 0..63] for all G value heads sharing hk.
    // If g_cumsum_out != nullptr, compute BT=64 inclusive cumsum in-place during this pass.
    for (int sub = 0; sub < group_size; ++sub) {
        const int hh = hk * group_size + sub;
        if (tid < kBT) {
            float gv = (tid < nval) ? g_in[(tok0 + tid) * static_cast<int64_t>(H) + hh] : 0.0f;
            if (g_cumsum_out != nullptr) {
#pragma unroll
                for (int off = 1; off < 32; off <<= 1) {
                    const float prev = __shfl_up_sync(0xffffffffu, gv, off);
                    if (lane >= off) {
                        gv += prev;
                    }
                }
                if (tid == 31) {
                    s_meta[3] = __float_as_int(gv);
                }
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
                                     ? acc_qk[nt][half_ * 2 + 0] * ptx_exp_f32(gr - sG[c0])
                                     : 0.0f;
                const float p1 = (c0 + 1 <= r && r < nval)
                                     ? acc_qk[nt][half_ * 2 + 1] * ptx_exp_f32(gr - sG[c0 + 1])
                                     : 0.0f;
                *reinterpret_cast<half2*>(&sP_stage[r][c0]) = __floats2half2_rn(p0, p1);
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
                    *reinterpret_cast<const uint4*>(&sP_stage[r][c]);
            }
        }
        __syncthreads();
    }

    // Step 4: Compute raw K @ K^T [64, 64] ONCE in registers (strict lower nh*32 < mrow+15).
    // acc_qk is now dead; compiler reuses its registers for acc_kk.
    float acc_kk[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            acc_kk[nt][e] = 0.0f;
        }
    }
    if (nh * 32 < mrow + 15) {
#pragma unroll
        for (int ks = 0; ks < kKD; ks += 16) {
            uint32_t a0, a1, a2, a3;
            uint32_t b[2][4];
            ldsm_x4(a0, a1, a2, a3, &sK[mrow + i + (j & 1) * 8][ks + (j >> 1) * 8]);
#pragma unroll
            for (int np = 0; np < 2; ++np) {
                ldsm_x4(b[np][0], b[np][1], b[np][2], b[np][3],
                        &sK[nh * 32 + np * 16 + (j >> 1) * 8 + i][ks + (j & 1) * 8]);
            }
#pragma unroll
            for (int np = 0; np < 2; ++np) {
                mma1688_f16(acc_kk[np * 2 + 0], a0, a1, b[np][0]);
                mma1688_f16(acc_kk[np * 2 + 1], a0, a1, b[np][2]);
            }
#pragma unroll
            for (int np = 0; np < 2; ++np) {
                mma1688_f16(acc_kk[np * 2 + 0], a2, a3, b[np][1]);
                mma1688_f16(acc_kk[np * 2 + 1], a2, a3, b[np][3]);
            }
        }
    }
    __syncthreads();  // sK in s_buf0 is now dead; s_buf0=sA[64][68], s_buf1=sT[64][68]

    // Step 5: For each value head hh in group: form A, invert T = (I + A)^{-1} in FP32,
    // and emit A_bar[hh, tok, c] = fp16(T[r, c] * beta[c]) for c <= r.
    const float* g_src = (g_cumsum_out != nullptr) ? g_cumsum_out : g_in;
    for (int sub = 0; sub < group_size; ++sub) {
        const int hh = hk * group_size + sub;
        if (tid < kBT) {
            const int64_t goff = (tok0 + tid) * static_cast<int64_t>(H) + hh;
            sG[tid] = (tid < nval) ? g_src[goff] : 0.0f;
            sB[tid] = (tid < nval) ? beta[goff] : 0.0f;
        }
        __syncthreads();

        // 5a. Materialize strict lower A[r][c] = beta[r] * (k_r . k_c) * exp(g[r] - g[c]).
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int r = mrow + gq + (e >> 1) * 8;
                const int c = nh * 32 + nt * 8 + tq * 2 + (e & 1);
                sA[r][c] = (r > c && r < nval)
                               ? acc_kk[nt][e] * sB[r] * ptx_exp_f32(sG[r] - sG[c])
                               : 0.0f;
            }
        }
        __syncthreads();

        // 5b. Invert the four 16x16 diagonal blocks via exact forward substitution in registers.
        if (wp < 2) {
            const int base = (wp * 2 + (lane >> 4)) * 16;
            const int c = lane & 15;
            float col[16];
#pragma unroll
            for (int r = 0; r < 16; ++r) {
                float x = (r == c) ? 1.0f : 0.0f;
                if (r > c) {
                    x = -sA[base + r][base + c];
#pragma unroll
                    for (int m = 1; m < r; ++m) {
                        if (m > c) {
                            x -= sA[base + r][base + m] * col[m];
                        }
                    }
                }
                col[r] = x;
            }
#pragma unroll
            for (int r = 0; r < 16; ++r) {
                sT[base + r][base + c] = col[r];
            }
        }
        __syncthreads();

        // 5c. Off-diagonal 16x16 blocks by distance d = 1, 2, 3:
        // X = sum_{M=C}^{R-1} A_RM T_MC (staged in upper block (C, R)), then T_RC = -T_RR X.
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
                            const float a = sA[16 * R + r][16 * M + m];
                            const float4 t =
                                *reinterpret_cast<const float4*>(&sT[16 * M + m][16 * C + c0]);
                            x.x = fmaf(a, t.x, x.x);
                            x.y = fmaf(a, t.y, x.y);
                            x.z = fmaf(a, t.z, x.z);
                            x.w = fmaf(a, t.w, x.w);
                        }
                    }
                    *reinterpret_cast<float4*>(&sT[16 * C + r][16 * R + c0]) = x;
                }
                __syncthreads();
                if (blk < 4 - d) {
                    const int C = blk;
                    const int R = C + d;
                    float4 y = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
                    for (int m = 0; m < 16; ++m) {
                        const float a = sT[16 * R + r][16 * R + m];
                        const float4 t =
                            *reinterpret_cast<const float4*>(&sT[16 * C + m][16 * R + c0]);
                        y.x = fmaf(a, t.x, y.x);
                        y.y = fmaf(a, t.y, y.y);
                        y.z = fmaf(a, t.z, y.z);
                        y.w = fmaf(a, t.w, y.w);
                    }
                    *reinterpret_cast<float4*>(&sT[16 * R + r][16 * C + c0]) =
                        make_float4(-y.x, -y.y, -y.z, -y.w);
                }
                __syncthreads();
            }
        }

        // 5d. Scale columns by beta[c] and write coalesced 16B FP16 rows to A_bar[hh, tok, 0..63].
        half* a_dst = a_bar_out + (static_cast<int64_t>(hh) * total_tokens + tok0) * kBT;
#pragma unroll
        for (int idx = tid; idx < kBT * (kBT / 8); idx += 256) {
            const int r = idx >> 3;
            const int c0 = (idx & 7) << 3;
            if (r < nval) {
                const float4 t0 = *reinterpret_cast<const float4*>(&sT[r][c0 + 0]);
                const float4 t1 = *reinterpret_cast<const float4*>(&sT[r][c0 + 4]);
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
// Kernel 2: sm75_gdn_wy_recurrent_o_fp16 (Templated on BV = 16, 24, 32)
// Grid = (num_seqs * H, ceil(V / BV)), Block = 128 (4 warps).
// State S[k][v] (128 x BV) stays strictly in FP32 registers across all chunks!
// ZERO writes of h[NT,H,128,128], w, u, or v_new to HBM!
//
// Exact Shared Memory Accounting (strictly <= 56 KiB, fits in default 48 KiB SMEM!):
//   BV_PAD = (BV == 16) ? 24 : 40  (24->48B=12 banks, 40->80B=20 banks: conflict-free ldmatrix!)
//   sKQ[64][136]  FP16 = 17,408 B  (K during Phases 1-3, overlaid by Q in Phase 4)
//   sS[128][PAD]  FP16 = 10,240 B  (BV=32/24) | 6,144 B (BV=16)
//   sAP[64][72]   FP16 =  9,216 B  (A_bar during Phase 2, overlaid by P in Phase 4)
//   sV[64][PAD]   FP16 =  5,120 B  (BV=32/24) | 3,072 B (BV=16) (raw V -> v_eff -> v_new_gated)
//   sVn[64][PAD]  FP16 =  5,120 B  (BV=32/24) | 3,072 B (BV=16) (ungated v_new for P @ v_new)
//   sG[64]        FP32 =    256 B
//   TOTAL (BV=32/24)   = 47,360 B = 46.25 KiB (strictly <= 56 KiB and <= 48 KiB!)
//   TOTAL (BV=16)      = 39,168 B = 38.25 KiB (strictly <= 56 KiB and <= 48 KiB!)
// =========================================================================
template <int BV>
struct WyBvTraits {
    static constexpr int kNTiles = BV / 8;                   // 2 (BV=16), 3 (BV=24), 4 (BV=32)
    static constexpr int kNPairs = BV / 16;                  // 1 (BV=16), 1 (BV=24), 2 (BV=32)
    static constexpr bool kHasTailN8 = ((BV % 16) != 0);     // true for BV=24
    static constexpr int kPad = (BV == 16) ? 24 : 40;        // 16B aligned + conflict-free ldmatrix
    static constexpr size_t kSmemBytes =
        static_cast<size_t>(kBT) * (kKD + kPadH) * sizeof(half) +
        static_cast<size_t>(kKD) * kPad * sizeof(half) +
        static_cast<size_t>(kBT) * kLdaAP * sizeof(half) +
        2 * static_cast<size_t>(kBT) * kPad * sizeof(half) +
        static_cast<size_t>(kBT) * sizeof(float);
};

static_assert(WyBvTraits<32>::kSmemBytes == 47360 && WyBvTraits<32>::kSmemBytes <= 56 * 1024,
              "BV=32 SMEM must be 47,360 B <= 56 KiB");
static_assert(WyBvTraits<24>::kSmemBytes == 47360 && WyBvTraits<24>::kSmemBytes <= 56 * 1024,
              "BV=24 SMEM must be 47,360 B <= 56 KiB");
static_assert(WyBvTraits<16>::kSmemBytes == 39168 && WyBvTraits<16>::kSmemBytes <= 56 * 1024,
              "BV=16 SMEM must be 39,168 B <= 56 KiB");

// Helper: execute 16-wide K-step MMA acc[BV/8][4] += A(a0..a3) * B(sB[ks..ks+15][0..BV-1]).
template <int BV, int B_STRIDE>
__device__ __forceinline__ void mma_k16_by_bv(
    float (&acc)[BV / 8][4],
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    const half (*sB)[B_STRIDE],
    int ks, int i, int j) {
    constexpr int kNPairs = WyBvTraits<BV>::kNPairs;
    uint32_t b[kNPairs][4];
#pragma unroll
    for (int np = 0; np < kNPairs; ++np) {
        ldsm_x4_t(b[np][0], b[np][1], b[np][2], b[np][3],
                  &sB[ks + (j & 1) * 8 + i][np * 16 + (j >> 1) * 8]);
    }
    uint32_t bt0 = 0u, bt1 = 0u;
    if constexpr (WyBvTraits<BV>::kHasTailN8) {
        ldsm_x2_t(bt0, bt1, &sB[ks + (j & 1) * 8 + i][kNPairs * 16]);
    }
#pragma unroll
    for (int np = 0; np < kNPairs; ++np) {
        mma1688_f16(acc[np * 2 + 0], a0, a1, b[np][0]);
        mma1688_f16(acc[np * 2 + 1], a0, a1, b[np][2]);
    }
    if constexpr (WyBvTraits<BV>::kHasTailN8) {
        mma1688_f16(acc[kNPairs * 2], a0, a1, bt0);
    }
#pragma unroll
    for (int np = 0; np < kNPairs; ++np) {
        mma1688_f16(acc[np * 2 + 0], a2, a3, b[np][1]);
        mma1688_f16(acc[np * 2 + 1], a2, a3, b[np][3]);
    }
    if constexpr (WyBvTraits<BV>::kHasTailN8) {
        mma1688_f16(acc[kNPairs * 2], a2, a3, bt1);
    }
}

template <int BV>
__global__ void __launch_bounds__(128, 1)
gdn_wy_recurrent_o_sm75_kernel(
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
    constexpr int kNTiles = WyBvTraits<BV>::kNTiles;
    constexpr int kNPairs = WyBvTraits<BV>::kNPairs;
    constexpr int kPad = WyBvTraits<BV>::kPad;

    __shared__ __align__(16) half sKQ[kBT][kKD + kPadH];
    __shared__ __align__(16) half sS[kKD][kPad];
    __shared__ __align__(16) half sAP[kBT][kLdaAP];
    __shared__ __align__(16) half sV[kBT][kPad];
    __shared__ __align__(16) half sVn[kBT][kPad];
    __shared__ __align__(16) float sG[kBT];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wp = tid >> 5;
    const int gq = lane >> 2;
    const int tq = lane & 3;
    const int j = lane >> 3;
    const int i = lane & 7;

    const int i_nh = static_cast<int>(blockIdx.x);
    const int n = i_nh / H;
    const int hh = i_nh - n * H;
    const int hk = hh / (H / Hg);
    const int v0 = static_cast<int>(blockIdx.y) * BV;

    int32_t slot = n;
    if (state_indices != nullptr) {
        slot = state_indices[n];
        if (slot < 0) {
            return;
        }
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

    // State S[k][v] (128 x BV) in FP32 MMA accumulators:
    // warp wp owns k in [32*wp, 32*wp + 32) (2 m16-tiles), all kNTiles n8-tiles of v.
    const int64_t state_head_base =
        static_cast<int64_t>(slot) * state_stride_seq +
        static_cast<int64_t>(hh) * static_cast<int64_t>(V) * kKD;

    float S[2][kNTiles][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
        for (int nt = 0; nt < kNTiles; ++nt) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                float val = 0.0f;
                if (h_state_in != nullptr) {
                    const int kk = wp * 32 + mt * 16 + gq + (e >> 1) * 8;
                    const int vv = v0 + nt * 8 + tq * 2 + (e & 1);
                    if (vv < V) {
                        val = h_state_in[state_head_base + static_cast<int64_t>(vv) * kKD + kk];
                    }
                }
                S[mt][nt][e] = val;
            }
        }
    }

    const int64_t qk_ld = static_cast<int64_t>(Hg) * kKD;
    const int64_t vo_ld = static_cast<int64_t>(H) * V;
    const int mrow = wp * 16;

    for (int32_t it = 0; it < ntn; ++it) {
        const int32_t t0 = it * kBT;
        const int nval = (tn - t0 < kBT) ? (tn - t0) : kBT;
        const int64_t tok0 = static_cast<int64_t>(bos) + t0;

        // Optional mid-sequence prefix-cache checkpoint export (before chunk it).
        if (it == i_ckpt) {
            float* cp = ckpt_state +
                        (static_cast<int64_t>(i_nh) * static_cast<int64_t>(V)) * kKD;
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
                for (int nt = 0; nt < kNTiles; ++nt) {
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const int kk = wp * 32 + mt * 16 + gq + (e >> 1) * 8;
                        const int vv = v0 + nt * 8 + tq * 2 + (e & 1);
                        if (vv < V) {
                            cp[static_cast<int64_t>(vv) * kKD + kk] = S[mt][nt][e];
                        }
                    }
                }
            }
        }

        // Phase 0: Stage S -> sS[128][kPad] FP16, load K -> sKQ, A_bar -> sAP, V -> sV, g -> sG.
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
            for (int nt = 0; nt < kNTiles; ++nt) {
                const int kk = wp * 32 + mt * 16 + gq;
                const int vv = nt * 8 + tq * 2;
                *reinterpret_cast<half2*>(&sS[kk][vv]) =
                    __floats2half2_rn(S[mt][nt][0], S[mt][nt][1]);
                *reinterpret_cast<half2*>(&sS[kk + 8][vv]) =
                    __floats2half2_rn(S[mt][nt][2], S[mt][nt][3]);
            }
        }
        load_kd_tile<128>(&sKQ[0][0], k + (tok0 * Hg + hk) * kKD, qk_ld, nval, tid);
        load_ap_tile<128>(
            &sAP[0][0], a_bar + (static_cast<int64_t>(hh) * total_tokens + tok0) * kBT, nval, tid);
        {
            constexpr int kVChunks = BV / 8;  // 2 (BV=16), 3 (BV=24), 4 (BV=32)
#pragma unroll
            for (int idx = tid; idx < kBT * kVChunks; idx += 128) {
                const int r = idx / kVChunks;
                const int c = (idx % kVChunks) * 8;
                uint4 raw = make_uint4(0u, 0u, 0u, 0u);
                if (r < nval && (v0 + c) < V) {
                    raw = *reinterpret_cast<const uint4*>(
                        v + ((tok0 + r) * H + hh) * static_cast<int64_t>(V) + v0 + c);
                }
                *reinterpret_cast<uint4*>(&sV[r][c]) = raw;
            }
        }
        if (tid < kBT) {
            sG[tid] = (tid < nval) ? g_cumsum[(tok0 + tid) * static_cast<int64_t>(H) + hh] : 0.0f;
        }
        __syncthreads();

        // Phase 1: KS = K @ S (64x128 @ 128xBV -> 64xBV), then v_eff = V - exp(g) * KS -> sV.
        float acc[kNTiles][4];
#pragma unroll
        for (int nt = 0; nt < kNTiles; ++nt) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                acc[nt][e] = 0.0f;
            }
        }
#pragma unroll
        for (int ks = 0; ks < kKD; ks += 16) {
            uint32_t a0, a1, a2, a3;
            ldsm_x4(a0, a1, a2, a3, &sKQ[mrow + i + (j & 1) * 8][ks + (j >> 1) * 8]);
            mma_k16_by_bv<BV, kPad>(acc, a0, a1, a2, a3, sS, ks, i, j);
        }
#pragma unroll
        for (int nt = 0; nt < kNTiles; ++nt) {
#pragma unroll
            for (int half_ = 0; half_ < 2; ++half_) {
                const int t = mrow + gq + half_ * 8;
                const int vv = nt * 8 + tq * 2;
                float x0 = 0.0f;
                float x1 = 0.0f;
                if (t < nval && (v0 + vv) < V) {
                    const float2 vr = __half22float2(*reinterpret_cast<const half2*>(&sV[t][vv]));
                    const float eg = ptx_exp_f32(sG[t]);
                    x0 = fmaf(-eg, acc[nt][half_ * 2 + 0], vr.x);
                    x1 = fmaf(-eg, acc[nt][half_ * 2 + 1], vr.y);
                }
                *reinterpret_cast<half2*>(&sV[t][vv]) = __floats2half2_rn(x0, x1);
            }
        }
        __syncthreads();

        // Phase 2: v_new = A_bar @ v_eff (lower triangular: ks <= mrow).
#pragma unroll
        for (int nt = 0; nt < kNTiles; ++nt) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                acc[nt][e] = 0.0f;
            }
        }
        for (int ks = 0; ks <= mrow; ks += 16) {
            uint32_t a0, a1, a2, a3;
            ldsm_x4(a0, a1, a2, a3, &sAP[mrow + i + (j & 1) * 8][ks + (j >> 1) * 8]);
            mma_k16_by_bv<BV, kPad>(acc, a0, a1, a2, a3, sV, ks, i, j);
        }
        __syncthreads();  // all warps finished reading sV (v_eff); safe to write sVn and sV (v_new_gated)

        const float gl = sG[nval - 1];
#pragma unroll
        for (int nt = 0; nt < kNTiles; ++nt) {
#pragma unroll
            for (int half_ = 0; half_ < 2; ++half_) {
                const int t = mrow + gq + half_ * 8;
                const int vv = nt * 8 + tq * 2;
                float u0 = 0.0f, u1 = 0.0f;
                float g0 = 0.0f, g1 = 0.0f;
                if (t < nval && (v0 + vv) < V) {
                    u0 = acc[nt][half_ * 2 + 0];
                    u1 = acc[nt][half_ * 2 + 1];
                    const float sc = ptx_exp_f32(gl - sG[t]);
                    g0 = u0 * sc;
                    g1 = u1 * sc;
                }
                *reinterpret_cast<half2*>(&sVn[t][vv]) = __floats2half2_rn(u0, u1);
                *reinterpret_cast<half2*>(&sV[t][vv]) = __floats2half2_rn(g0, g1);
            }
        }
        __syncthreads();

        // Phase 3: State Recurrence S = S * exp(gl) + K^T @ v_new_gated (128x64 @ 64xBV -> 128xBV).
        const float egl = ptx_exp_f32(gl);
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
            for (int nt = 0; nt < kNTiles; ++nt) {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    S[mt][nt][e] *= egl;
                }
            }
        }
#pragma unroll
        for (int ts = 0; ts < kBT; ts += 16) {
            uint32_t a[2][4];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                ldsm_x4_t(a[mt][0], a[mt][1], a[mt][2], a[mt][3],
                          &sKQ[ts + (j >> 1) * 8 + i][wp * 32 + mt * 16 + (j & 1) * 8]);
            }
            uint32_t b[kNPairs][4];
#pragma unroll
            for (int np = 0; np < kNPairs; ++np) {
                ldsm_x4_t(b[np][0], b[np][1], b[np][2], b[np][3],
                          &sV[ts + (j & 1) * 8 + i][np * 16 + (j >> 1) * 8]);
            }
            uint32_t bt0 = 0u, bt1 = 0u;
            if constexpr (WyBvTraits<BV>::kHasTailN8) {
                ldsm_x2_t(bt0, bt1, &sV[ts + (j & 1) * 8 + i][kNPairs * 16]);
            }
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
                for (int np = 0; np < kNPairs; ++np) {
                    mma1688_f16(S[mt][np * 2 + 0], a[mt][0], a[mt][1], b[np][0]);
                    mma1688_f16(S[mt][np * 2 + 1], a[mt][0], a[mt][1], b[np][2]);
                }
                if constexpr (WyBvTraits<BV>::kHasTailN8) {
                    mma1688_f16(S[mt][kNPairs * 2], a[mt][0], a[mt][1], bt0);
                }
            }
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
                for (int np = 0; np < kNPairs; ++np) {
                    mma1688_f16(S[mt][np * 2 + 0], a[mt][2], a[mt][3], b[np][1]);
                    mma1688_f16(S[mt][np * 2 + 1], a[mt][2], a[mt][3], b[np][3]);
                }
                if constexpr (WyBvTraits<BV>::kHasTailN8) {
                    mma1688_f16(S[mt][kNPairs * 2], a[mt][2], a[mt][3], bt1);
                }
            }
        }
        __syncthreads();  // sKQ (K) and sAP (A_bar) are done; overlay with Q and P

        // Phase 4: Fused Output O = (exp(g) * (Q @ sS) + P @ sVn) * scale -> HBM.
        load_kd_tile<128>(&sKQ[0][0], q + (tok0 * Hg + hk) * kKD, qk_ld, nval, tid);
        load_ap_tile<128>(
            &sAP[0][0], p_mat + (static_cast<int64_t>(hh) * total_tokens + tok0) * kBT, nval, tid);
        __syncthreads();

#pragma unroll
        for (int nt = 0; nt < kNTiles; ++nt) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                acc[nt][e] = 0.0f;
            }
        }
#pragma unroll
        for (int ks = 0; ks < kKD; ks += 16) {
            uint32_t a0, a1, a2, a3;
            ldsm_x4(a0, a1, a2, a3, &sKQ[mrow + i + (j & 1) * 8][ks + (j >> 1) * 8]);
            mma_k16_by_bv<BV, kPad>(acc, a0, a1, a2, a3, sS, ks, i, j);
        }
#pragma unroll
        for (int nt = 0; nt < kNTiles; ++nt) {
#pragma unroll
            for (int half_ = 0; half_ < 2; ++half_) {
                const int t = mrow + gq + half_ * 8;
                const float eg = ptx_exp_f32(sG[t]);
                acc[nt][half_ * 2 + 0] *= eg;
                acc[nt][half_ * 2 + 1] *= eg;
            }
        }
        for (int ss = 0; ss <= mrow; ss += 16) {
            uint32_t a0, a1, a2, a3;
            ldsm_x4(a0, a1, a2, a3, &sAP[mrow + i + (j & 1) * 8][ss + (j >> 1) * 8]);
            mma_k16_by_bv<BV, kPad>(acc, a0, a1, a2, a3, sVn, ss, i, j);
        }
#pragma unroll
        for (int nt = 0; nt < kNTiles; ++nt) {
#pragma unroll
            for (int half_ = 0; half_ < 2; ++half_) {
                const int t = mrow + gq + half_ * 8;
                const int vv = v0 + nt * 8 + tq * 2;
                if (t < nval && vv < V) {
                    const int64_t off = (tok0 + t) * vo_ld + static_cast<int64_t>(hh) * V + vv;
                    *reinterpret_cast<half2*>(out + off) = __floats2half2_rn(
                        acc[nt][half_ * 2 + 0] * scale,
                        acc[nt][half_ * 2 + 1] * scale);
                }
            }
        }
        __syncthreads();
    }

    // Epilogue: Write final FP32 state S -> h_state_out[slot, hh, v, k].
    if (h_state_out != nullptr) {
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
            for (int nt = 0; nt < kNTiles; ++nt) {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int kk = wp * 32 + mt * 16 + gq + (e >> 1) * 8;
                    const int vv = v0 + nt * 8 + tq * 2 + (e & 1);
                    if (vv < V) {
                        h_state_out[state_head_base + static_cast<int64_t>(vv) * kKD + kk] =
                            S[mt][nt][e];
                    }
                }
            }
        }
    }
}

int get_cached_sm_count() {
    static int cached[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        return 56;
    }
    const int idx = dev & 63;
    if (cached[idx] == 0) {
        int sm_count = 56;
        if (cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess ||
            sm_count <= 0) {
            sm_count = 56;
        }
        cached[idx] = sm_count;
    }
    return cached[idx];
}

int select_optimal_bv(int32_t nh, int32_t V, int32_t bv_hint, int num_sms) {
    if (bv_hint == 16 || bv_hint == 24 || bv_hint == 32) {
        return bv_hint;
    }
    // Wave-balanced cost model for SM75 1-CTA/SM (Tesla T10: 56 SMs):
    //   cost(bv) = ceil(nh * ceil(V / bv) / num_sms) * (24 + bv)
    // Picks BV=32 for NH=12 (48 CTAs, 85.7% SMs, 1 wave), BV=24 for NH=8/9 (48/54 CTAs),
    // and BV=16 for NH<=7 (up to 56 CTAs, 100% SMs).
    const int candidates[3] = {32, 24, 16};
    int best_bv = 32;
    int64_t best_cost = (1LL << 60);
    for (int ci = 0; ci < 3; ++ci) {
        const int bv = candidates[ci];
        const int64_t v_tiles = (static_cast<int64_t>(V) + bv - 1) / bv;
        const int64_t ctas = static_cast<int64_t>(nh) * v_tiles;
        const int64_t waves = (ctas + num_sms - 1) / num_sms;
        const int64_t cost = waves * (24 + bv);
        if (cost < best_cost) {
            best_cost = cost;
            best_bv = bv;
        }
    }
    return best_bv;
}

}  // namespace

extern "C" Sm75Status sm75_gdn_wy_prep_ap_fp16(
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
        // Tight CUDA-Graph-safe upper bound without host sync.
        eff_nt = (total_tokens + kBT - 1) / kBT + (num_seqs - 1);
    }
    if (eff_nt <= 0) {
        return SM75_OK;
    }

    const dim3 grid(static_cast<unsigned int>(eff_nt), static_cast<unsigned int>(Hg));
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    gdn_wy_prep_ap_sm75_kernel<<<grid, 256, 0, cu_stream>>>(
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

extern "C" Sm75Status sm75_gdn_wy_recurrent_o_fp16(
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
    const int bv = select_optimal_bv(nh, V, bv_hint, get_cached_sm_count());
    const int32_t v_tiles = (V + bv - 1) / bv;
    const dim3 grid(static_cast<unsigned int>(nh), static_cast<unsigned int>(v_tiles));
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);

    if (bv == 32) {
        gdn_wy_recurrent_o_sm75_kernel<32><<<grid, 128, 0, cu_stream>>>(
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
    } else if (bv == 24) {
        gdn_wy_recurrent_o_sm75_kernel<24><<<grid, 128, 0, cu_stream>>>(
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
    } else {
        gdn_wy_recurrent_o_sm75_kernel<16><<<grid, 128, 0, cu_stream>>>(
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
    }
    return (cudaGetLastError() == cudaSuccess) ? SM75_OK : SM75_ERR_CUDA;
}
