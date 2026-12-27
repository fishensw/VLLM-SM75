// SPDX-License-Identifier: Apache-2.0
// Pure C-ABI SM75 (Turing / Tesla T10) Fused Dense Prefill INT8 Group128 -> FP16 GEMM
// (Contract C-201.3):
//   sm75_dense_prefill_int8_g128_fp16out_sm75:
//     Directly consumes Humming flat Int8Group128 weights [K/16, N, 16] + FP32 [K/128, N] scales
//     (Humming 64-col 8x8 involutive layout by default when (accum_mode & 2) == 0, or raw [K/128, N]
//     when (accum_mode & 2) != 0), performs zero-I2F PRMT+HADD2 INT8->FP16 dequantization in
//     registers + SM75 HMMA m16n8k8, and writes FP16 out_fp16 directly — ZERO 4 B/elem d_c_i32
//     HBM bounce and ZERO activation quantization overhead!
//
// accum_mode:
//   0 = FP32_EXACT (default, Humming 8x8-permuted scales)
//   1 = FP16_PRESCALED (1/512 exact PRMT prescale + 2x HMMA f16 inner group, FP32 cross-group)
//   2 = FP32_EXACT + raw [K/128, N] scales
//   3 = FP16_PRESCALED + raw [K/128, N] scales
//
// SM75 Hard Constraints:
//   - Strictly sm_75 PTX, 0 B LMEM + 0 B STACK, SMEM = 17,408 B (17.00 KiB <= 32 KiB)
//   - Zero PyTorch / Python headers; 100% CUDA Graph capture/replay safe; pure LF.

#include "sm75_aot.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

namespace {

constexpr int kThreads256 = 256;
constexpr int kBM = 64;
constexpr int kBN = 128;
constexpr int kBK = 32;
constexpr int kGroupM = 8;

constexpr size_t kDenseSmemBytes =
    2u * kBM * kBK * sizeof(__half) +            // sA[2][64][32]      =  8,192 B
    2u * 2u * kBN * 4u * sizeof(uint32_t) +      // sB[2][2][128][4]   =  8,192 B
    2u * kBN * sizeof(float);                    // sScale[2][128]     =  1,024 B
static_assert(kDenseSmemBytes == 17408 && kDenseSmemBytes <= 32 * 1024,
              "dense_int8_fused SMEM must be 17,408 B <= 32 KiB");

uint8_t g_dense_carveout_set[64] = {};

__host__ __forceinline__ bool is_aligned_16(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
}

__host__ __forceinline__ bool is_aligned_4(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 3u) == 0u;
}

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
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

__device__ __forceinline__ uint4 ldcs_u4(const void* p) {
    uint4 r;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(p));
    return r;
}

__device__ __forceinline__ void ldsm_x4(
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, const void* ptr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                 : "r"(smem_u32(ptr)));
}

__device__ __forceinline__ void mma1688_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t b0) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(b0));
}

__device__ __forceinline__ void mma1688_f16(
    uint32_t& d0, uint32_t& d1, uint32_t a0, uint32_t a1, uint32_t b0) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 "
        "{%0,%1}, {%2,%3}, {%4}, {%0,%1};\n"
        : "+r"(d0), "+r"(d1)
        : "r"(a0), "r"(a1), "r"(b0));
}

// Humming involutive 64-column 8x8 scale permutation index (exact match with int8_gemv_sm75.cu).
__device__ __forceinline__ int32_t map_bscale_n(int32_t n, int32_t bs_is_humming) {
    if (bs_is_humming != 0) {
        return (n & ~static_cast<int32_t>(63)) | ((n & 7) << 3) | ((n >> 3) & 7);
    }
    return n;
}

// Zero-I2F signed int8x4 -> 2x FP16x2 B-fragment decode (0 ULP exact, 0 subnormals):
//   FP16_ACC == false: exact s / 128.0h (0x4800 -> 8 + u/128 = 9 + s/128; + (-9.0h = 0xC880))
//   FP16_ACC == true : exact s / 512.0h (0x4000 -> 2 + u/512 = 2.25 + s/512; + (-2.25h = 0xC080))
//                      providing 4x extra dynamic range against FP16 inner-group saturation!
template <bool FP16_ACC>
__device__ __forceinline__ void decode_i8_b_frags(
    uint32_t w_lo, uint32_t w_hi, uint32_t pair_sel,
    uint32_t& b_lo, uint32_t& b_hi) {
    const uint32_t packed = __byte_perm(w_lo, w_hi, pair_sel);
    const uint32_t u = packed ^ 0x80808080u;
    constexpr uint32_t kBase = FP16_ACC ? 0x4000u : 0x4800u;
    constexpr uint32_t kNeg = FP16_ACC ? 0xC080C080u : 0xC880C880u;
    const __half2 hneg = u32_to_half2(kNeg);
    b_lo = half2_to_u32(__hadd2(u32_to_half2(__byte_perm(u, kBase, 0x5150u)), hneg));
    b_hi = half2_to_u32(__hadd2(u32_to_half2(__byte_perm(u, kBase, 0x5352u)), hneg));
}

template <typename T, int A, int B, int C>
__device__ __forceinline__ void zero_arr3(T (&arr)[A][B][C]) {
#pragma unroll
    for (int i = 0; i < A; ++i)
#pragma unroll
        for (int j = 0; j < B; ++j)
#pragma unroll
            for (int k = 0; k < C; ++k) arr[i][j][k] = static_cast<T>(0);
}

// =========================================================================
// Fast SM75 WMMA FP16-TC Dense INT8-g128 -> FP16 Kernel (BM=64, BN=128, BK=32)
//   - 2-stage double-buffered sA[2][64][32] & sB[2][2][128][4] + sScale[2][128] = 17.00 KiB SMEM
//   - L2-friendly grouped M/N tile swizzling (kGroupM = 8)
//   - FP16_ACC == true : __launch_bounds__(256, 2) -> 2 CTAs/SM, ~88 regs, 0 B LMEM
//   - FP16_ACC == false: __launch_bounds__(256, 1) -> 0 B LMEM guaranteed
// =========================================================================
template <bool FP16_ACC>
__global__ __launch_bounds__(kThreads256, FP16_ACC ? 2 : 1)
void dense_prefill_int8_g128_bm64_bn128_kernel(
    const __half* __restrict__ x_fp16,
    const uint4* __restrict__ w_int8_u4,
    const float* __restrict__ w_scales_f32,
    __half* __restrict__ out_fp16,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t bs_is_humming,
    int32_t num_m_tiles,
    int32_t num_n_tiles) {
    __shared__ __align__(16) __half sA[2][kBM][kBK];
    __shared__ __align__(16) uint32_t sB[2][2][kBN][4];
    __shared__ __align__(16) float sScale[2][kBN];

    // L2-friendly grouped M/N tile swizzle.
    const int32_t linear_bid = static_cast<int32_t>(blockIdx.x);
    const int32_t tiles_per_grp = kGroupM * num_n_tiles;
    const int32_t grp_id = linear_bid / tiles_per_grp;
    const int32_t first_m_tile = grp_id * kGroupM;
    const int32_t cur_grp_m =
        (first_m_tile + kGroupM <= num_m_tiles) ? kGroupM : (num_m_tiles - first_m_tile);
    const int32_t in_grp = linear_bid - grp_id * tiles_per_grp;
    const int32_t tile_m = first_m_tile + (in_grp % cur_grp_m);
    const int32_t tile_n = in_grp / cur_grp_m;
    if (tile_m >= num_m_tiles || tile_n >= num_n_tiles) return;

    const int32_t mBase = tile_m * kBM;
    const int32_t nBase = tile_n * kBN;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int warpM = warp >> 2;  // 0..1 (32 rows/warp = 2x m16)
    const int warpN = warp & 3;   // 0..3 (32 cols/warp = 4x n8)

    const int ldRowA = tid >> 2;  // 0..63
    const int ldColA = tid & 3;   // 0..3 (8 halves each)
    const int ldSwizA = ldColA ^ ((ldRowA >> 1) & 3);
    const bool validA = (mBase + ldRowA) < M;
    const __half* aPtr = validA
                             ? (x_fp16 + static_cast<int64_t>(mBase + ldRowA) * K + ldColA * 8)
                             : nullptr;

    const int ldKhB = tid >> 7;   // 0..1 (two kc=16 halves per BK=32)
    const int ldColB = tid & 127; // 0..127
    const int32_t nGlobB = nBase + ldColB;
    const bool validB = (nGlobB < N);
    const uint4* wPtr =
        validB ? (w_int8_u4 + static_cast<int64_t>(ldKhB) * N + nGlobB) : nullptr;
    const int64_t wStep = static_cast<int64_t>(N) * 2;

    const bool loadScale = (tid < kBN);
    const int32_t nGlobS = nBase + tid;
    const bool validS = loadScale && (nGlobS < N);
    const int32_t nBsS = validS ? map_bscale_n(nGlobS, bs_is_humming) : 0;
    const float* sPtr = validS ? (w_scales_f32 + nBsS) : nullptr;
    constexpr float kUnpackScale = FP16_ACC ? 512.0f : 128.0f;

    const int rA = lane & 15;
    const int cABit = lane >> 4;
    const int tcCol = lane >> 2;
    const int tcK = lane & 3;
    const int tcWord = tcK >> 1;
    const uint32_t pairSel = (tcK & 1) ? 0x7632u : 0x5410u;
    const int gRow = lane >> 2;
    const int gCol2 = (lane & 3) * 2;

    const int32_t num_k32 = K >> 5;
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

    // Prologue: load k32 = 0 into stage 0 and group 0 scales into sScale[0].
    *reinterpret_cast<uint4*>(&sA[0][ldRowA][ldSwizA * 8]) =
        aPtr ? __ldg(reinterpret_cast<const uint4*>(aPtr)) : zero4;
    *reinterpret_cast<uint4*>(&sB[0][ldKhB][ldColB][0]) = wPtr ? ldcs_u4(wPtr) : zero4;
    if (loadScale) {
        sScale[0][tid] = sPtr ? (__ldg(sPtr) * kUnpackScale) : 0.0f;
    }
    __syncthreads();

    float totF[2][4][4];
    float blkF[FP16_ACC ? 1 : 2][4][4];
    uint32_t blkH[FP16_ACC ? 2 : 1][4][2];
    zero_arr3(totF);
    if constexpr (FP16_ACC) {
        zero_arr3(blkH);
    } else {
        zero_arr3(blkF);
    }

    int stage = 0;
#pragma unroll 1
    for (int32_t k32 = 0; k32 < num_k32; ++k32) {
        const bool hasNext = (k32 + 1 < num_k32);
        const int nxt = stage ^ 1;
        const bool needNextScale = hasNext && (((k32 + 1) & 3) == 0);
        uint4 pA = zero4;
        uint4 pB = zero4;
        float pS = 0.0f;
        if (hasNext) {
            if (aPtr) {
                aPtr += kBK;
                pA = __ldg(reinterpret_cast<const uint4*>(aPtr));
            }
            if (wPtr) {
                wPtr += wStep;
                pB = ldcs_u4(wPtr);
            }
            if (needNextScale && sPtr) {
                sPtr += N;
                pS = __ldg(sPtr) * kUnpackScale;
            }
        }

#pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            uint32_t aF[2][4];
#pragma unroll
            for (int wm = 0; wm < 2; ++wm) {
                const int row = warpM * 32 + wm * 16 + rA;
                const int chunk = (kh * 2 + cABit) ^ ((row >> 1) & 3);
                ldsm_x4(aF[wm][0], aF[wm][1], aF[wm][2], aF[wm][3], &sA[stage][row][chunk * 8]);
            }
#pragma unroll
            for (int wn = 0; wn < 4; ++wn) {
                const int n_row = warpN * 32 + wn * 8 + tcCol;
                const uint32_t w_lo = sB[stage][kh][n_row][tcWord];
                const uint32_t w_hi = sB[stage][kh][n_row][2 + tcWord];
                uint32_t bLo, bHi;
                decode_i8_b_frags<FP16_ACC>(w_lo, w_hi, pairSel, bLo, bHi);
#pragma unroll
                for (int wm = 0; wm < 2; ++wm) {
                    if constexpr (FP16_ACC) {
                        mma1688_f16(blkH[wm][wn][0], blkH[wm][wn][1], aF[wm][0], aF[wm][1], bLo);
                        mma1688_f16(blkH[wm][wn][0], blkH[wm][wn][1], aF[wm][2], aF[wm][3], bHi);
                    } else {
                        mma1688_f32(blkF[wm][wn][0], blkF[wm][wn][1], blkF[wm][wn][2],
                                    blkF[wm][wn][3], aF[wm][0], aF[wm][1], bLo);
                        mma1688_f32(blkF[wm][wn][0], blkF[wm][wn][1], blkF[wm][wn][2],
                                    blkF[wm][wn][3], aF[wm][2], aF[wm][3], bHi);
                    }
                }
            }
        }

        // Group-128 boundary flush into FP32 totF using current group's sScale buffer.
        if ((k32 & 3) == 3) {
            const int scBuf = (k32 >> 2) & 1;
#pragma unroll
            for (int wn = 0; wn < 4; ++wn) {
                const int c_loc = warpN * 32 + wn * 8 + gCol2;
                const float sc0 = sScale[scBuf][c_loc + 0];
                const float sc1 = sScale[scBuf][c_loc + 1];
#pragma unroll
                for (int wm = 0; wm < 2; ++wm) {
                    if constexpr (FP16_ACC) {
                        const float2 f0 = __half22float2(u32_to_half2(blkH[wm][wn][0]));
                        const float2 f1 = __half22float2(u32_to_half2(blkH[wm][wn][1]));
                        totF[wm][wn][0] = fmaf(f0.x, sc0, totF[wm][wn][0]);
                        totF[wm][wn][1] = fmaf(f0.y, sc1, totF[wm][wn][1]);
                        totF[wm][wn][2] = fmaf(f1.x, sc0, totF[wm][wn][2]);
                        totF[wm][wn][3] = fmaf(f1.y, sc1, totF[wm][wn][3]);
                        blkH[wm][wn][0] = 0u;
                        blkH[wm][wn][1] = 0u;
                    } else {
                        totF[wm][wn][0] = fmaf(blkF[wm][wn][0], sc0, totF[wm][wn][0]);
                        totF[wm][wn][1] = fmaf(blkF[wm][wn][1], sc1, totF[wm][wn][1]);
                        totF[wm][wn][2] = fmaf(blkF[wm][wn][2], sc0, totF[wm][wn][2]);
                        totF[wm][wn][3] = fmaf(blkF[wm][wn][3], sc1, totF[wm][wn][3]);
                        blkF[wm][wn][0] = 0.0f;
                        blkF[wm][wn][1] = 0.0f;
                        blkF[wm][wn][2] = 0.0f;
                        blkF[wm][wn][3] = 0.0f;
                    }
                }
            }
        }

        if (hasNext) {
            *reinterpret_cast<uint4*>(&sA[nxt][ldRowA][ldSwizA * 8]) = pA;
            *reinterpret_cast<uint4*>(&sB[nxt][ldKhB][ldColB][0]) = pB;
            if (needNextScale && loadScale) {
                sScale[((k32 + 1) >> 2) & 1][tid] = pS;
            }
            __syncthreads();
            stage = nxt;
        }
    }

    // Direct FP16 epilogue store (ZERO d_c_i32 HBM bounce!).
    const bool even_n = ((N & 1) == 0);
#pragma unroll
    for (int wm = 0; wm < 2; ++wm) {
        const int32_t r0 = mBase + warpM * 32 + wm * 16 + gRow;
        const int32_t r1 = r0 + 8;
        const bool vr0 = (r0 < M);
        const bool vr1 = (r1 < M);
#pragma unroll
        for (int wn = 0; wn < 4; ++wn) {
            const int32_t c0 = nBase + warpN * 32 + wn * 8 + gCol2;
            if (c0 + 1 < N && even_n) {
                if (vr0) {
                    *reinterpret_cast<__half2*>(out_fp16 + static_cast<int64_t>(r0) * N + c0) =
                        __floats2half2_rn(totF[wm][wn][0], totF[wm][wn][1]);
                }
                if (vr1) {
                    *reinterpret_cast<__half2*>(out_fp16 + static_cast<int64_t>(r1) * N + c0) =
                        __floats2half2_rn(totF[wm][wn][2], totF[wm][wn][3]);
                }
            } else if (c0 < N) {
                if (vr0) {
                    out_fp16[static_cast<int64_t>(r0) * N + c0] = __float2half_rn(totF[wm][wn][0]);
                    if (c0 + 1 < N) {
                        out_fp16[static_cast<int64_t>(r0) * N + c0 + 1] =
                            __float2half_rn(totF[wm][wn][1]);
                    }
                }
                if (vr1) {
                    out_fp16[static_cast<int64_t>(r1) * N + c0] = __float2half_rn(totF[wm][wn][2]);
                    if (c0 + 1 < N) {
                        out_fp16[static_cast<int64_t>(r1) * N + c0 + 1] =
                            __float2half_rn(totF[wm][wn][3]);
                    }
                }
            }
        }
    }
}

// Safe byte-aligned fallback when input/weight pointers are not 16B aligned (0 B LMEM, 0 B STACK).
__global__ __launch_bounds__(256, 2)
void dense_prefill_int8_g128_unaligned_kernel(
    const __half* __restrict__ x_fp16,
    const int8_t* __restrict__ w_int8,
    const float* __restrict__ w_scales_f32,
    __half* __restrict__ out_fp16,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t bs_is_humming) {
    const int32_t col = static_cast<int32_t>(blockIdx.x) * 256 + static_cast<int32_t>(threadIdx.x);
    if (col >= N) return;
    const int32_t n_bs = map_bscale_n(col, bs_is_humming);
    const int32_t num_groups = K >> 7;
    const int64_t N64 = static_cast<int64_t>(N);

    for (int32_t row = static_cast<int32_t>(blockIdx.y);
         row < M;
         row += static_cast<int32_t>(gridDim.y)) {
        const __half* x_row = x_fp16 + static_cast<int64_t>(row) * K;
        float acc = 0.0f;
        for (int32_t g = 0; g < num_groups; ++g) {
            float gsum = 0.0f;
            for (int32_t sub = 0; sub < 8; ++sub) {
                const int32_t kc = g * 8 + sub;
                const __half* xb = x_row + kc * 16;
                const int8_t* wb = w_int8 + (static_cast<int64_t>(kc) * N64 + col) * 16;
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    gsum = fmaf(__half2float(xb[j]), static_cast<float>(wb[j]), gsum);
                }
            }
            acc = fmaf(gsum, w_scales_f32[static_cast<int64_t>(g) * N64 + n_bs], acc);
        }
        out_fp16[static_cast<int64_t>(row) * N64 + col] = __float2half_rn(acc);
    }
}

void ensure_dense_carveout_once(cudaStream_t cu_stream) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) return;
    const int slot = dev & 63;
    if (g_dense_carveout_set[slot] != 0) return;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(cu_stream, &cap) == cudaSuccess &&
        cap != cudaStreamCaptureStatusNone) {
        return;
    }
    (void)cudaFuncSetAttribute(
        dense_prefill_int8_g128_bm64_bn128_kernel<false>,
        cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaFuncSetAttribute(
        dense_prefill_int8_g128_bm64_bn128_kernel<true>,
        cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void)cudaGetLastError();
    g_dense_carveout_set[slot] = 1;
}

}  // namespace

extern "C" Sm75Status sm75_dense_prefill_int8_g128_fp16out_sm75(
    const void*   x_fp16,
    const int8_t* w_int8,
    const float*  w_scales_f32,
    void*         out_fp16,
    int32_t       m,
    int32_t       n,
    int32_t       k,
    int32_t       accum_mode,
    Sm75Stream    stream) {
    if (m < 0 || n <= 0 || k <= 0 || (k & 127) != 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (accum_mode < 0 || accum_mode > 3) {
        return SM75_ERR_UNSUPPORTED;
    }
    const int32_t bs_is_humming = ((accum_mode & 2) == 0) ? 1 : 0;
    if (bs_is_humming != 0 && (n & 63) != 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (m == 0) {
        return SM75_OK;
    }
    if (x_fp16 == nullptr || w_int8 == nullptr || w_scales_f32 == nullptr || out_fp16 == nullptr) {
        return SM75_ERR_INVALID_ARG;
    }

    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    const bool fp16_acc = ((accum_mode & 1) != 0);

    if (is_aligned_16(x_fp16) && is_aligned_16(w_int8) &&
        ((n & 1) != 0 || is_aligned_4(out_fp16))) {
        ensure_dense_carveout_once(cu_stream);
        const int32_t num_m_tiles = (m + kBM - 1) / kBM;
        const int32_t num_n_tiles = (n + kBN - 1) / kBN;
        const int64_t total_tiles = static_cast<int64_t>(num_m_tiles) * num_n_tiles;
        if (total_tiles <= 0 || total_tiles > 2147483647LL) {
            return SM75_ERR_UNSUPPORTED;
        }
        const unsigned int grid_x = static_cast<unsigned int>(total_tiles);
        if (fp16_acc) {
            dense_prefill_int8_g128_bm64_bn128_kernel<true><<<grid_x, kThreads256, 0, cu_stream>>>(
                static_cast<const __half*>(x_fp16),
                reinterpret_cast<const uint4*>(w_int8),
                w_scales_f32,
                static_cast<__half*>(out_fp16),
                m, n, k, bs_is_humming, num_m_tiles, num_n_tiles);
        } else {
            dense_prefill_int8_g128_bm64_bn128_kernel<false><<<grid_x, kThreads256, 0, cu_stream>>>(
                static_cast<const __half*>(x_fp16),
                reinterpret_cast<const uint4*>(w_int8),
                w_scales_f32,
                static_cast<__half*>(out_fp16),
                m, n, k, bs_is_humming, num_m_tiles, num_n_tiles);
        }
    } else {
        const unsigned int gx = static_cast<unsigned int>((n + 255) / 256);
        const unsigned int gy = static_cast<unsigned int>(m <= 65535 ? m : 65535);
        dense_prefill_int8_g128_unaligned_kernel<<<dim3(gx, gy), 256, 0, cu_stream>>>(
            static_cast<const __half*>(x_fp16),
            w_int8,
            w_scales_f32,
            static_cast<__half*>(out_fp16),
            m, n, k, bs_is_humming);
    }

    return (cudaGetLastError() == cudaSuccess) ? SM75_OK : SM75_ERR_CUDA;
}
