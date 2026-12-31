// SPDX-License-Identifier: Apache-2.0
// Pure C-ABI SM75 (Turing / Tesla T10) 3-Stage Fused Prefill MoE for Int8Group128
// (Contract C-201.1, Qwen4-35B-A3B-FP8):
//   sm75_moe_prefill_fused_int8_g128_sm75:
//     Stage 1: 0-host-sync SMEM count + triple-bucket tile build (128/64/32 + all-64) + warp scatter
//     Stage 2: Fused GateUp + SwiGLU directly consuming MoeRoutedExperts::Int8Group128
//              w13_int8 [E_local, K/16, 2*inter, 16] + FP32 w13_scales [E_local, K/128, 2*inter]
//              (BM=128 main: 21,008 B SMEM + BM=64/32 tail: 17,424 B SMEM; zero-I2F PRMT dequant)
//     Stage 3: Fused Down BM=64 x BN=128 (L2-banded down_band_n_tiles, 29,700 B SMEM)
//              directly consuming w2_int8 [E_local, inter/16, H, 16] + FP32 w2_scales [E_local, inter/128, H]
//              and accumulating via coalesced red.global.add.noftz.f16x2 directly into pre-filled
//              out_with_shared_fp16 (eliminates d_w2_out & scatter_add HBM traffic!).
//
// accum_mode:
//   0 = FP32_EXACT (default, Humming 8x8-permuted FP32 scales)
//   1 = FP16_PRESCALED (1/512 exact PRMT prescale + 2x HMMA f16 inner group, FP32 cross-group)
//   2 = FP32_EXACT + raw [E_local, K/128, N] scales
//   3 = FP16_PRESCALED + raw [E_local, K/128, N] scales
//
// Strictly sm_75 PTX, 0 B LMEM + 0 B STACK, SMEM <= 30 KiB (<< 48 KiB), zero host sync, pure LF.

#include "sm75_aot.h"

#include <atomic>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

namespace {

constexpr int kMaxLocalExperts = 256;
constexpr int kThreads256 = 256;
constexpr float kLog2E = 1.44269504088896340736f;

constexpr size_t kGateUpBm128SmemBytes =
    2u * 128u * 32u * sizeof(__half) +            // sA[2][128][32]      = 16,384 B
    2u * 2u * 2u * 32u * 4u * sizeof(uint32_t) +  // sB[2][2][2][32][4]  =  4,096 B
    2u * 2u * 32u * sizeof(float) +               // sScale[2][2][32]    =    512 B
    4u * sizeof(int32_t);                         // sMeta[4]            =     16 B
static_assert(kGateUpBm128SmemBytes == 21008 && kGateUpBm128SmemBytes <= 48 * 1024,
              "GateUp BM=128 SMEM must be 21,008 B <= 48 KiB");

constexpr size_t kGateUpTail64SmemBytes =
    2u * 64u * 32u * sizeof(__half) +             // sA[2][64][32]       =  8,192 B
    2u * 2u * 2u * 64u * 4u * sizeof(uint32_t) +  // sB[2][2][2][64][4]  =  8,192 B
    2u * 2u * 64u * sizeof(float) +               // sScale[2][2][64]    =  1,024 B
    4u * sizeof(int32_t);                         // sMeta[4]            =     16 B
static_assert(kGateUpTail64SmemBytes == 17424 && kGateUpTail64SmemBytes <= 48 * 1024,
              "GateUp Tail64/32 SMEM must be 17,424 B <= 48 KiB");

constexpr size_t kDownBm64SmemBytes =
    64u * 128u * sizeof(__half) +                 // sA[64][128]         = 16,384 B
    2u * 2u * 128u * 4u * sizeof(uint32_t) +      // sB[2][2][128][4]    =  8,192 B
    2u * 8u * 64u * sizeof(uint32_t) +            // sEpi[2][8][64]      =  4,096 B
    128u * sizeof(float) +                        // sScale[128]         =    512 B
    64u * sizeof(float) +                         // sScore[64]          =    256 B
    64u * sizeof(int32_t) +                       // sTokRow[64]         =    256 B
    sizeof(int32_t);                              // sWorkIdx            =      4 B
static_assert(kDownBm64SmemBytes == 29700 && kDownBm64SmemBytes <= 48 * 1024,
              "Down BM=64 SMEM must be 29,700 B <= 48 KiB");

std::atomic<int32_t> g_i8_cached_sm_count[64] = {};
std::atomic<uint8_t> g_i8_carveout_set[64] = {};

__host__ __forceinline__ bool is_aligned_16(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
}
__host__ __forceinline__ bool is_aligned_4(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 3u) == 0u;
}
__host__ __forceinline__ size_t align_up_256(size_t n) {
    return (n + 255u) & ~static_cast<size_t>(255u);
}

inline int32_t resolve_sm_count_cached(cudaStream_t cu_stream, int* out_dev) {
    int dev = 0;
    const int32_t sm0 = g_i8_cached_sm_count[0].load(std::memory_order_acquire);
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) {
        if (out_dev) *out_dev = 0;
        return (sm0 > 0) ? sm0 : 56;
    }
    if (out_dev) *out_dev = dev;
    const int slot = dev & 63;
    const int32_t cached = g_i8_cached_sm_count[slot].load(std::memory_order_acquire);
    if (cached > 0) return cached;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(cu_stream, &cap) == cudaSuccess &&
        cap != cudaStreamCaptureStatusNone) {
        return (sm0 > 0) ? sm0 : 56;
    }
    int sms = 0;
    if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sms > 0) {
        g_i8_cached_sm_count[slot].store(sms, std::memory_order_release);
        return sms;
    }
    return (sm0 > 0) ? sm0 : 56;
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
__device__ __forceinline__ void red_add_half2(__half* ptr, __half2 val) {
    const uint32_t bits = half2_to_u32(val);
    asm volatile("red.global.add.noftz.f16x2 [%0], %1;" :: "l"(ptr), "r"(bits) : "memory");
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

// Pure SM75 PTX SwiGLU(g, u) = (g * sigmoid(g)) * u (0 B LMEM, 0 B STACK).
__device__ __forceinline__ float ptx_swiglu_f32(float g, float u) {
    if (g < -88.0f) return 0.0f;
    const float arg = fmaxf(-fabsf(g) * kLog2E, -120.0f);
    float e, r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(arg));
    const float denom = 1.0f + e;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(denom));
    const float inv = r * fmaf(-denom, r, 2.0f);
    return (g * ((g >= 0.0f) ? inv : (e * inv))) * u;
}

// Humming involutive 64-column 8x8 scale permutation index (exact match with int8_gemv_sm75.cu).
__device__ __forceinline__ int32_t map_bscale_n(int32_t n, int32_t bs_is_humming) {
    if (bs_is_humming != 0) {
        return (n & ~static_cast<int32_t>(63)) | ((n & 7) << 3) | ((n >> 3) & 7);
    }
    return n;
}

// Zero-I2F signed int8x4 -> 2x FP16x2 B-fragment decode (0 ULP exact, 0 subnormals):
//   FP16_ACC == false: exact s / 128.0h; FP16_ACC == true: exact s / 512.0h (4x saturation headroom).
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

template <typename T, int A, int B>
__device__ __forceinline__ void zero_arr2(T (&arr)[A][B]) {
#pragma unroll
    for (int i = 0; i < A; ++i)
#pragma unroll
        for (int j = 0; j < B; ++j) arr[i][j] = static_cast<T>(0);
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

template <int WIDTH>
__device__ __forceinline__ int32_t warp_scan_inc_i32(int32_t v, int lane) {
#pragma unroll
    for (int off = 1; off < WIDTH; off <<= 1) {
        const int32_t t = __shfl_up_sync(0xffffffffu, v, off);
        if (lane >= off) v += t;
    }
    return v;
}

__device__ __forceinline__ void load_sa_down128(
    const __half* act_sorted, __half (*sA)[128],
    int32_t curBase, int32_t curM, int32_t inter_size, int32_t k_off, int tid) {
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const int i = tid + s * 256;
        const int r = i >> 4;
        const int c8 = i & 15;
        const int cSwiz = (c8 & 8) | ((c8 & 7) ^ (r & 7));
        *reinterpret_cast<uint4*>(&sA[r][cSwiz * 8]) =
            (r < curM)
                ? ldcs_u4(act_sorted + static_cast<size_t>(curBase + r) * inter_size + k_off + c8 * 8)
                : make_uint4(0u, 0u, 0u, 0u);
    }
}

__device__ __forceinline__ void down_epilogue_red_add_f16x2(
    const float (&totF)[2][4][4],
    uint32_t (*sEpi)[8][64],
    const float* sScore,
    const int32_t* sTokRow,
    __half* out_with_shared,
    int32_t hidden_size,
    int32_t nBase,
    int32_t curM,
    int warpM,
    int warpN,
    int lane,
    int gRow,
    int gCol2) {
    const int barId = warpM + 1;
#pragma unroll
    for (int wm = 0; wm < 2; ++wm) {
#pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int rBase8 = warpM * 32 + wm * 16 + sub * 8;
            const int r = rBase8 + gRow;
            if (r < curM) {
                const float sc = sScore[r];
#pragma unroll
                for (int wn = 0; wn < 4; ++wn) {
                    const __half2 hv = __floats2half2_rn(
                        totF[wm][wn][sub * 2 + 0] * sc,
                        totF[wm][wn][sub * 2 + 1] * sc);
                    const int col2 = warpN * 16 + wn * 4 + gCol2;
                    sEpi[warpM][gRow][col2 ^ ((gRow & 7) << 2)] = half2_to_u32(hv);
                }
            }
            asm volatile("bar.sync %0, 128;" :: "r"(barId) : "memory");
#pragma unroll
            for (int gh = 0; gh < 2; ++gh) {
                const int outLocalR = gh * 4 + warpN;
                const int outR = rBase8 + outLocalR;
                if (outR < curM) {
                    __half* outRow =
                        out_with_shared + static_cast<size_t>(sTokRow[outR]) * hidden_size + nBase;
                    const int sw = (outLocalR & 7) << 2;
                    red_add_half2(outRow + lane * 2, u32_to_half2(sEpi[warpM][outLocalR][lane ^ sw]));
                    red_add_half2(
                        outRow + 64 + lane * 2,
                        u32_to_half2(sEpi[warpM][outLocalR][(32 + lane) ^ sw]));
                }
            }
            if (!(wm == 1 && sub == 1)) {
                asm volatile("bar.sync %0, 128;" :: "r"(barId) : "memory");
            }
        }
    }
}

// =========================================================================
// Stage 1: 0-Host-Sync Count + Triple-Bucket Tile Build (128/64/32) + Scatter
// =========================================================================
__global__ __launch_bounds__(kThreads256, 4)
void moe_i8_count_smem_kernel(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ expert_counts,
    int32_t total_tasks,
    int32_t num_experts_local,
    int32_t expert_offset) {
    __shared__ int32_t s_cnt[kMaxLocalExperts];
    const int tid = static_cast<int>(threadIdx.x);
    s_cnt[tid] = 0;
    __syncthreads();
    const int32_t stride = static_cast<int32_t>(gridDim.x) * kThreads256;
    for (int32_t t = static_cast<int32_t>(blockIdx.x) * kThreads256 + tid;
         t < total_tasks;
         t += stride) {
        const int32_t le = __ldg(&topk_ids[t]) - expert_offset;
        if (static_cast<uint32_t>(le) < static_cast<uint32_t>(num_experts_local)) {
            atomicAdd(&s_cnt[le], 1);
        }
    }
    __syncthreads();
    if (tid < num_experts_local && s_cnt[tid] > 0) {
        atomicAdd(&expert_counts[tid], s_cnt[tid]);
    }
}

__global__ __launch_bounds__(kThreads256, 1)
void moe_i8_build_tiles_triple_kernel(
    const int32_t* __restrict__ expert_counts,
    int32_t* __restrict__ expert_task_starts,
    int32_t* __restrict__ expert_cursors,
    int32_t* __restrict__ te_big, int32_t* __restrict__ ts_big, int32_t* __restrict__ tl_big,
    int32_t* __restrict__ te_32,  int32_t* __restrict__ ts_32,  int32_t* __restrict__ tl_32,
    int32_t* __restrict__ te_64,  int32_t* __restrict__ ts_64,  int32_t* __restrict__ tl_64,
    int32_t* __restrict__ num_blocks_quad,
    int32_t* __restrict__ work_counters,
    int32_t num_experts_local, int32_t max_big, int32_t max_32, int32_t max_64, int32_t n_wc) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31;
    const int32_t c = (tid < num_experts_local) ? expert_counts[tid] : 0;
    const int32_t full128 = c >> 7, rem = c & 127;
    const int32_t n128 = full128 + (rem > 64 ? 1 : 0);
    const int32_t n64 = (rem > 32 && rem <= 64) ? 1 : 0;
    const int32_t n32 = (rem > 0 && rem <= 32) ? 1 : 0;
    const int32_t na64 = (c + 63) >> 6;

    const int32_t sc = warp_scan_inc_i32<32>(c, lane);
    const int32_t s128 = warp_scan_inc_i32<32>(n128, lane);
    const int32_t s64 = warp_scan_inc_i32<32>(n64, lane);
    const int32_t s32 = warp_scan_inc_i32<32>(n32, lane);
    const int32_t sa64 = warp_scan_inc_i32<32>(na64, lane);
    __shared__ int32_t swc[8], sw128[8], sw64[8], sw32[8], swa64[8];
    if (lane == 31) {
        swc[warp] = sc; sw128[warp] = s128; sw64[warp] = s64; sw32[warp] = s32; swa64[warp] = sa64;
    }
    __syncthreads();
    if (warp == 0) {
        const int32_t wc = warp_scan_inc_i32<8>((lane < 8) ? swc[lane] : 0, lane);
        const int32_t w128 = warp_scan_inc_i32<8>((lane < 8) ? sw128[lane] : 0, lane);
        const int32_t w64 = warp_scan_inc_i32<8>((lane < 8) ? sw64[lane] : 0, lane);
        const int32_t w32 = warp_scan_inc_i32<8>((lane < 8) ? sw32[lane] : 0, lane);
        const int32_t wa64 = warp_scan_inc_i32<8>((lane < 8) ? swa64[lane] : 0, lane);
        if (lane < 8) {
            swc[lane] = wc; sw128[lane] = w128; sw64[lane] = w64; sw32[lane] = w32; swa64[lane] = wa64;
        }
    }
    __syncthreads();

    const int32_t tot128 = sw128[7];
    const int32_t task_start = ((warp > 0) ? swc[warp - 1] : 0) + sc - c;
    const int32_t st128 = ((warp > 0) ? sw128[warp - 1] : 0) + s128 - n128;
    const int32_t st64 = tot128 + ((warp > 0) ? sw64[warp - 1] : 0) + s64 - n64;
    const int32_t st32 = ((warp > 0) ? sw32[warp - 1] : 0) + s32 - n32;
    const int32_t st_a64 = ((warp > 0) ? swa64[warp - 1] : 0) + sa64 - na64;

    if (tid < num_experts_local) {
        expert_task_starts[tid] = task_start;
        expert_cursors[tid] = 0;
        for (int32_t b = 0; b < n128; ++b) {
            const int32_t idx = st128 + b;
            if (idx < max_big) {
                te_big[idx] = tid; ts_big[idx] = task_start + b * 128; tl_big[idx] = min(128, c - b * 128);
            }
        }
        if (n64 > 0 && st64 < max_big) {
            te_big[st64] = tid; ts_big[st64] = task_start + full128 * 128; tl_big[st64] = rem;
        }
        if (n32 > 0 && st32 < max_32) {
            te_32[st32] = tid; ts_32[st32] = task_start + full128 * 128; tl_32[st32] = rem;
        }
        for (int32_t b = 0; b < na64; ++b) {
            const int32_t idx = st_a64 + b;
            if (idx < max_64) {
                te_64[idx] = tid; ts_64[idx] = task_start + b * 64; tl_64[idx] = min(64, c - b * 64);
            }
        }
    }
    if (tid == 0) {
        num_blocks_quad[0] = tot128; num_blocks_quad[1] = sw64[7];
        num_blocks_quad[2] = sw32[7]; num_blocks_quad[3] = tot128 + sw64[7];
        num_blocks_quad[4] = swa64[7];
    }
    if (tid < n_wc) work_counters[tid] = 0;
}

__global__ __launch_bounds__(kThreads256, 4)
void moe_i8_scatter_tasks_kernel(
    const int32_t* __restrict__ topk_ids,
    const int32_t* __restrict__ expert_task_starts,
    int32_t* __restrict__ expert_cursors,
    int32_t* __restrict__ sorted_tasks,
    int32_t total_tasks, int32_t num_experts_local, int32_t expert_offset) {
    const int32_t t = static_cast<int32_t>(blockIdx.x) * kThreads256 + threadIdx.x;
    if (t >= total_tasks) return;
    const int32_t le = __ldg(&topk_ids[t]) - expert_offset;
    if (static_cast<uint32_t>(le) >= static_cast<uint32_t>(num_experts_local)) return;
    const unsigned peer = __match_any_sync(__activemask(), le);
    const int leader = __ffs(peer) - 1;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int rank = __popc(peer & ((1u << lane) - 1u));
    int32_t base = (lane == leader) ? atomicAdd(&expert_cursors[le], __popc(peer)) : 0;
    base = __shfl_sync(peer, base, leader);
    sorted_tasks[__ldg(&expert_task_starts[le]) + base + rank] = t;
}

// =========================================================================
// Stage 2A: INT8-g128 GateUp + SwiGLU BM=128 Main (32 Gate + 32 Up cols/CTA)
//   Each warp owns 64 rows (4x m16) x 8 Gate + 8 Up cols -> ZERO SMEM epilogue!
//   SMEM = 21,008 B (20.52 KiB <= 48 KiB), 0 B LMEM + 0 B STACK.
// =========================================================================
template <bool FP16_ACC>
__global__ __launch_bounds__(kThreads256, FP16_ACC ? 2 : 1)
void moe_i8_gateup_bm128_kernel(
    const __half* __restrict__ x_fp16,
    const uint4* __restrict__ w13_u4,
    const float* __restrict__ s13_f32,
    __half* __restrict__ out_act_sorted,
    const int32_t* __restrict__ sorted_tasks,
    const int32_t* __restrict__ te_big,
    const int32_t* __restrict__ ts_big,
    const int32_t* __restrict__ tl_big,
    const int32_t* __restrict__ num_blocks_quad,
    int32_t* __restrict__ work_counter,
    int32_t hidden_size, int32_t inter_size, int32_t top_k, int32_t bs_is_humming) {
    const int32_t n128 = num_blocks_quad[0];
    if (n128 <= 0) return;

    __shared__ __align__(16) __half sA[2][128][32];
    __shared__ __align__(16) uint32_t sB[2][2][2][32][4];
    __shared__ __align__(16) float sScale[2][2][32];
    __shared__ int32_t sMeta[4];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31;
    const int warpM2 = warp >> 2;  // 0..1 (64 rows/warp = 4x m16)
    const int warpN4 = warp & 3;   // 0..3 (8 Gate + 8 Up cols/warp)

    const int ldRowA0 = tid >> 2, ldRowA1 = ldRowA0 + 64, ldColC = tid & 3;
    const int ldSwizA = ldColC ^ ((ldRowA0 >> 1) & 3);
    const bool loadB = (tid < 128);
    const int bKh = tid >> 6;         // 0..1
    const int bGu = (tid >> 5) & 1;   // 0=Gate, 1=Up
    const int bCol = tid & 31;        // 0..31
    const bool loadS = (tid < 64);
    const int sGu = tid >> 5;         // 0..1
    const int sCol = tid & 31;        // 0..31

    const int rA = lane & 15, cABit = lane >> 4;
    const int tcCol = lane >> 2, tcK = lane & 3, tcWord = tcK >> 1;
    const uint32_t pairSel = (tcK & 1) ? 0x7632u : 0x5410u;
    const int gRow = lane >> 2, gPair = 2 * (lane & 3);

    const int32_t n2 = inter_size * 2;
    const int32_t num_k32 = hidden_size >> 5;
    const int32_t num_k16 = hidden_size >> 4;
    const int32_t num_k128 = hidden_size >> 7;
    const int32_t n_chunks32 = inter_size >> 5;
    const size_t exp_w_u4 = static_cast<size_t>(num_k16) * n2;
    const size_t exp_s_elems = static_cast<size_t>(num_k128) * n2;
    const int32_t total_work = n128 * n_chunks32;
    constexpr float kUnpackScale = FP16_ACC ? 512.0f : 128.0f;
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

    while (true) {
        if (tid == 0) {
            const int32_t wi = atomicAdd(work_counter, 1);
            sMeta[0] = wi;
            if (wi < total_work) {
                const int32_t ti = wi / n_chunks32;
                sMeta[1] = ts_big[ti];
                sMeta[2] = tl_big[ti];
                sMeta[3] = te_big[ti];
            }
        }
        __syncthreads();
        const int32_t wi = sMeta[0];
        if (wi >= total_work) break;

        const uint4* wCur = nullptr;
        const float* sCur = nullptr;
        const __half* aPtr0 = nullptr;
        const __half* aPtr1 = nullptr;
        {
            const int32_t ti = wi / n_chunks32, chk = wi - ti * n_chunks32;
            const int32_t mBaseInit = sMeta[1], mLenInit = sMeta[2], expert = sMeta[3];
            const uint4* wExp = w13_u4 + static_cast<size_t>(expert) * exp_w_u4;
            const float* sExp = s13_f32 + static_cast<size_t>(expert) * exp_s_elems;
            if (loadB) {
                const int32_t colGlob = bGu * inter_size + chk * 32 + bCol;
                wCur = wExp + static_cast<size_t>(bKh) * n2 + colGlob;
            }
            if (loadS) {
                const int32_t colGlob = sGu * inter_size + chk * 32 + sCol;
                sCur = sExp + map_bscale_n(colGlob, bs_is_humming);
            }
            const int32_t aRow0 =
                (ldRowA0 < mLenInit) ? (__ldg(&sorted_tasks[mBaseInit + ldRowA0]) / top_k) : -1;
            const int32_t aRow1 =
                (ldRowA1 < mLenInit) ? (__ldg(&sorted_tasks[mBaseInit + ldRowA1]) / top_k) : -1;
            aPtr0 = (aRow0 >= 0) ? (x_fp16 + static_cast<size_t>(aRow0) * hidden_size + ldColC * 8)
                                 : nullptr;
            aPtr1 = (aRow1 >= 0) ? (x_fp16 + static_cast<size_t>(aRow1) * hidden_size + ldColC * 8)
                                 : nullptr;
        }
        const size_t wStep = static_cast<size_t>(n2) * 2;

        *reinterpret_cast<uint4*>(&sA[0][ldRowA0][ldSwizA * 8]) =
            aPtr0 ? __ldg(reinterpret_cast<const uint4*>(aPtr0)) : zero4;
        *reinterpret_cast<uint4*>(&sA[0][ldRowA1][ldSwizA * 8]) =
            aPtr1 ? __ldg(reinterpret_cast<const uint4*>(aPtr1)) : zero4;
        if (loadB) *reinterpret_cast<uint4*>(&sB[0][bKh][bGu][bCol][0]) = ldcs_u4(wCur);
        if (loadS) sScale[0][sGu][sCol] = __ldg(sCur) * kUnpackScale;
        __syncthreads();

        float totGf[4][4], totUf[4][4];
        float blkGf[FP16_ACC ? 1 : 4][4], blkUf[FP16_ACC ? 1 : 4][4];
        uint32_t blkGh[FP16_ACC ? 4 : 1][2], blkUh[FP16_ACC ? 4 : 1][2];
        zero_arr2(totGf); zero_arr2(totUf);
        if constexpr (FP16_ACC) { zero_arr2(blkGh); zero_arr2(blkUh); }
        else { zero_arr2(blkGf); zero_arr2(blkUf); }

        int stage = 0;
#pragma unroll 1
        for (int32_t k32 = 0; k32 < num_k32; ++k32) {
            const bool hasNext = (k32 + 1 < num_k32);
            const int nxt = stage ^ 1;
            const bool needNextScale = hasNext && (((k32 + 1) & 3) == 0);
            uint4 pA = zero4, pB = zero4;
            float pS = 0.0f;
            if (hasNext) {
                if (aPtr0) { aPtr0 += 32; pA = __ldg(reinterpret_cast<const uint4*>(aPtr0)); }
                if (aPtr1) aPtr1 += 32;
                if (loadB) { wCur += wStep; pB = ldcs_u4(wCur); }
                if (needNextScale && loadS) { sCur += n2; pS = __ldg(sCur) * kUnpackScale; }
            }

#pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                const int n_row = warpN4 * 8 + tcCol;
                uint32_t bgLo, bgHi, buLo, buHi;
                decode_i8_b_frags<FP16_ACC>(
                    sB[stage][kh][0][n_row][tcWord], sB[stage][kh][0][n_row][2 + tcWord],
                    pairSel, bgLo, bgHi);
                decode_i8_b_frags<FP16_ACC>(
                    sB[stage][kh][1][n_row][tcWord], sB[stage][kh][1][n_row][2 + tcWord],
                    pairSel, buLo, buHi);
#pragma unroll
                for (int wm = 0; wm < 4; ++wm) {
                    const int row = warpM2 * 64 + wm * 16 + rA;
                    const int chunk = (kh * 2 + cABit) ^ ((row >> 1) & 3);
                    uint32_t a0, a1, a2, a3;
                    ldsm_x4(a0, a1, a2, a3, &sA[stage][row][chunk * 8]);
                    if constexpr (FP16_ACC) {
                        mma1688_f16(blkGh[wm][0], blkGh[wm][1], a0, a1, bgLo);
                        mma1688_f16(blkGh[wm][0], blkGh[wm][1], a2, a3, bgHi);
                        mma1688_f16(blkUh[wm][0], blkUh[wm][1], a0, a1, buLo);
                        mma1688_f16(blkUh[wm][0], blkUh[wm][1], a2, a3, buHi);
                    } else {
                        mma1688_f32(blkGf[wm][0], blkGf[wm][1], blkGf[wm][2], blkGf[wm][3],
                                    a0, a1, bgLo);
                        mma1688_f32(blkGf[wm][0], blkGf[wm][1], blkGf[wm][2], blkGf[wm][3],
                                    a2, a3, bgHi);
                        mma1688_f32(blkUf[wm][0], blkUf[wm][1], blkUf[wm][2], blkUf[wm][3],
                                    a0, a1, buLo);
                        mma1688_f32(blkUf[wm][0], blkUf[wm][1], blkUf[wm][2], blkUf[wm][3],
                                    a2, a3, buHi);
                    }
                }
                if (kh == 0 && hasNext) {
                    *reinterpret_cast<uint4*>(&sA[nxt][ldRowA0][ldSwizA * 8]) = pA;
                    pA = aPtr1 ? __ldg(reinterpret_cast<const uint4*>(aPtr1)) : zero4;
                }
            }

            if ((k32 & 3) == 3) {
                const int scBuf = (k32 >> 2) & 1;
                const int c_loc = warpN4 * 8 + gPair;
                const float sg0 = sScale[scBuf][0][c_loc + 0], sg1 = sScale[scBuf][0][c_loc + 1];
                const float su0 = sScale[scBuf][1][c_loc + 0], su1 = sScale[scBuf][1][c_loc + 1];
#pragma unroll
                for (int wm = 0; wm < 4; ++wm) {
                    if constexpr (FP16_ACC) {
                        const float2 g0 = __half22float2(u32_to_half2(blkGh[wm][0]));
                        const float2 g1 = __half22float2(u32_to_half2(blkGh[wm][1]));
                        const float2 u0 = __half22float2(u32_to_half2(blkUh[wm][0]));
                        const float2 u1 = __half22float2(u32_to_half2(blkUh[wm][1]));
                        totGf[wm][0] = fmaf(g0.x, sg0, totGf[wm][0]);
                        totGf[wm][1] = fmaf(g0.y, sg1, totGf[wm][1]);
                        totGf[wm][2] = fmaf(g1.x, sg0, totGf[wm][2]);
                        totGf[wm][3] = fmaf(g1.y, sg1, totGf[wm][3]);
                        totUf[wm][0] = fmaf(u0.x, su0, totUf[wm][0]);
                        totUf[wm][1] = fmaf(u0.y, su1, totUf[wm][1]);
                        totUf[wm][2] = fmaf(u1.x, su0, totUf[wm][2]);
                        totUf[wm][3] = fmaf(u1.y, su1, totUf[wm][3]);
                        blkGh[wm][0] = 0u; blkGh[wm][1] = 0u;
                        blkUh[wm][0] = 0u; blkUh[wm][1] = 0u;
                    } else {
                        totGf[wm][0] = fmaf(blkGf[wm][0], sg0, totGf[wm][0]);
                        totGf[wm][1] = fmaf(blkGf[wm][1], sg1, totGf[wm][1]);
                        totGf[wm][2] = fmaf(blkGf[wm][2], sg0, totGf[wm][2]);
                        totGf[wm][3] = fmaf(blkGf[wm][3], sg1, totGf[wm][3]);
                        totUf[wm][0] = fmaf(blkUf[wm][0], su0, totUf[wm][0]);
                        totUf[wm][1] = fmaf(blkUf[wm][1], su1, totUf[wm][1]);
                        totUf[wm][2] = fmaf(blkUf[wm][2], su0, totUf[wm][2]);
                        totUf[wm][3] = fmaf(blkUf[wm][3], su1, totUf[wm][3]);
                        blkGf[wm][0] = 0.0f; blkGf[wm][1] = 0.0f;
                        blkGf[wm][2] = 0.0f; blkGf[wm][3] = 0.0f;
                        blkUf[wm][0] = 0.0f; blkUf[wm][1] = 0.0f;
                        blkUf[wm][2] = 0.0f; blkUf[wm][3] = 0.0f;
                    }
                }
            }

            if (hasNext) {
                *reinterpret_cast<uint4*>(&sA[nxt][ldRowA1][ldSwizA * 8]) = pA;
                if (loadB) *reinterpret_cast<uint4*>(&sB[nxt][bKh][bGu][bCol][0]) = pB;
                if (needNextScale && loadS) sScale[((k32 + 1) >> 2) & 1][sGu][sCol] = pS;
                __syncthreads();
                stage = nxt;
            }
        }

        const int32_t wi_e = sMeta[0], chk = wi_e - (wi_e / n_chunks32) * n_chunks32;
        const int32_t mBase = sMeta[1], mLen = sMeta[2];
        const int32_t col = chk * 32 + warpN4 * 8 + gPair;
#pragma unroll
        for (int wm = 0; wm < 4; ++wm) {
            const int32_t r0 = warpM2 * 64 + wm * 16 + gRow, r1 = r0 + 8;
            if (r0 < mLen) {
                *reinterpret_cast<__half2*>(
                    &out_act_sorted[static_cast<size_t>(mBase + r0) * inter_size + col]) =
                    __floats2half2_rn(
                        ptx_swiglu_f32(totGf[wm][0], totUf[wm][0]),
                        ptx_swiglu_f32(totGf[wm][1], totUf[wm][1]));
            }
            if (r1 < mLen) {
                *reinterpret_cast<__half2*>(
                    &out_act_sorted[static_cast<size_t>(mBase + r1) * inter_size + col]) =
                    __floats2half2_rn(
                        ptx_swiglu_f32(totGf[wm][2], totUf[wm][2]),
                        ptx_swiglu_f32(totGf[wm][3], totUf[wm][3]));
            }
        }
        __syncthreads();
    }
}

// =========================================================================
// Stage 2B: INT8-g128 GateUp + SwiGLU Tail BM=64/32 (64 Gate + 64 Up cols/CTA)
//   warpM2=0 computes Gate, warpM2=1 computes Up -> hands off via overlaid sUp[64][64].
//   SMEM = 17,424 B (17.02 KiB <= 48 KiB), 0 B LMEM + 0 B STACK.
// =========================================================================
template <bool FP16_ACC>
__global__ __launch_bounds__(kThreads256, FP16_ACC ? 2 : 1)
void moe_i8_gateup_tail64_32_kernel(
    const __half* __restrict__ x_fp16,
    const uint4* __restrict__ w13_u4,
    const float* __restrict__ s13_f32,
    __half* __restrict__ out_act_sorted,
    const int32_t* __restrict__ sorted_tasks,
    const int32_t* __restrict__ te_big, const int32_t* __restrict__ ts_big, const int32_t* __restrict__ tl_big,
    const int32_t* __restrict__ te_32,  const int32_t* __restrict__ ts_32,  const int32_t* __restrict__ tl_32,
    const int32_t* __restrict__ num_blocks_quad,
    int32_t* __restrict__ work_counter,
    int32_t hidden_size, int32_t inter_size, int32_t top_k, int32_t bs_is_humming) {
    const int32_t n128 = num_blocks_quad[0], n64 = num_blocks_quad[1], n32 = num_blocks_quad[2];
    const int32_t total_tail = n64 + n32;
    if (total_tail <= 0) return;

    __shared__ __align__(16) union {
        struct {
            __half sA[2][64][32];
            uint32_t sB[2][2][2][64][4];
            float sScale[2][2][64];
        } p;
        __half sUp[64][64];
    } smem;
    __shared__ int32_t sMeta[4];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31;
    const int warpM2 = warp >> 2;  // 0=Gate, 1=Up
    const int warpN4 = warp & 3;   // 16 cols/warp (2x n8)

    const int ldRowA0 = tid >> 2, ldColC = tid & 3, ldSwizA = ldColC ^ ((ldRowA0 >> 1) & 3);
    const int bKh = tid >> 7, bGu = (tid >> 6) & 1, bCol = tid & 63;
    const bool loadS = (tid < 128);
    const int sGu = tid >> 6, sCol = tid & 63;

    const int rA = lane & 15, cABit = lane >> 4;
    const int tcCol = lane >> 2, tcK = lane & 3, tcWord = tcK >> 1;
    const uint32_t pairSel = (tcK & 1) ? 0x7632u : 0x5410u;
    const int gRow = lane >> 2, gPair = 2 * (lane & 3);

    const int32_t n2 = inter_size * 2;
    const int32_t num_k32 = hidden_size >> 5;
    const int32_t num_k16 = hidden_size >> 4;
    const int32_t num_k128 = hidden_size >> 7;
    const int32_t n_chunks64 = inter_size >> 6;
    const size_t exp_w_u4 = static_cast<size_t>(num_k16) * n2;
    const size_t exp_s_elems = static_cast<size_t>(num_k128) * n2;
    const int32_t total_work = total_tail * n_chunks64;
    constexpr float kUnpackScale = FP16_ACC ? 512.0f : 128.0f;
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

    while (true) {
        if (tid == 0) {
            const int32_t wi = atomicAdd(work_counter, 1);
            sMeta[0] = wi;
            if (wi < total_work) {
                const int32_t ti = wi / n_chunks64;
                if (ti < n64) {
                    const int32_t bi = n128 + ti;
                    sMeta[1] = ts_big[bi]; sMeta[2] = tl_big[bi]; sMeta[3] = te_big[bi];
                } else {
                    const int32_t i32 = ti - n64;
                    sMeta[1] = ts_32[i32]; sMeta[2] = tl_32[i32]; sMeta[3] = te_32[i32];
                }
            }
        }
        __syncthreads();
        const int32_t wi = sMeta[0];
        if (wi >= total_work) break;

        const int32_t ti = wi / n_chunks64, c64 = wi - ti * n_chunks64;
        const int32_t mBase = sMeta[1], mLen = sMeta[2], expert = sMeta[3];
        const uint4* wExp = w13_u4 + static_cast<size_t>(expert) * exp_w_u4;
        const float* sExp = s13_f32 + static_cast<size_t>(expert) * exp_s_elems;
        const uint4* wCur = wExp + static_cast<size_t>(bKh) * n2 + (bGu * inter_size + c64 * 64 + bCol);
        const float* sCur =
            loadS ? (sExp + map_bscale_n(sGu * inter_size + c64 * 64 + sCol, bs_is_humming))
                  : nullptr;
        const int32_t aRow0 = (ldRowA0 < mLen) ? (__ldg(&sorted_tasks[mBase + ldRowA0]) / top_k) : -1;
        const __half* aPtr0 =
            (aRow0 >= 0) ? (x_fp16 + static_cast<size_t>(aRow0) * hidden_size + ldColC * 8) : nullptr;
        const int active_wm = (mLen > 32) ? 4 : 2;
        const size_t wStep = static_cast<size_t>(n2) * 2;

        *reinterpret_cast<uint4*>(&smem.p.sA[0][ldRowA0][ldSwizA * 8]) =
            aPtr0 ? __ldg(reinterpret_cast<const uint4*>(aPtr0)) : zero4;
        *reinterpret_cast<uint4*>(&smem.p.sB[0][bKh][bGu][bCol][0]) = ldcs_u4(wCur);
        if (loadS) smem.p.sScale[0][sGu][sCol] = __ldg(sCur) * kUnpackScale;
        __syncthreads();

        float totF[4][2][4];
        float blkF[FP16_ACC ? 1 : 4][2][4];
        uint32_t blkH[FP16_ACC ? 4 : 1][2][2];
        zero_arr3(totF);
        if constexpr (FP16_ACC) zero_arr3(blkH); else zero_arr3(blkF);

        int stage = 0;
#pragma unroll 1
        for (int32_t k32 = 0; k32 < num_k32; ++k32) {
            const bool hasNext = (k32 + 1 < num_k32);
            const int nxt = stage ^ 1;
            const bool needNextScale = hasNext && (((k32 + 1) & 3) == 0);
            uint4 pA0 = zero4, pB = zero4;
            float pS = 0.0f;
            if (hasNext) {
                if (aPtr0) { aPtr0 += 32; pA0 = __ldg(reinterpret_cast<const uint4*>(aPtr0)); }
                wCur += wStep;
                pB = ldcs_u4(wCur);
                if (needNextScale && loadS) { sCur += n2; pS = __ldg(sCur) * kUnpackScale; }
            }

#pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                uint32_t bLo[2], bHi[2];
#pragma unroll
                for (int wn = 0; wn < 2; ++wn) {
                    const int n_row = warpN4 * 16 + wn * 8 + tcCol;
                    decode_i8_b_frags<FP16_ACC>(
                        smem.p.sB[stage][kh][warpM2][n_row][tcWord],
                        smem.p.sB[stage][kh][warpM2][n_row][2 + tcWord],
                        pairSel, bLo[wn], bHi[wn]);
                }
#pragma unroll
                for (int wm = 0; wm < 4; ++wm) {
                    if (wm < active_wm) {
                        const int row = wm * 16 + rA;
                        const int chunk = (kh * 2 + cABit) ^ ((row >> 1) & 3);
                        uint32_t a0, a1, a2, a3;
                        ldsm_x4(a0, a1, a2, a3, &smem.p.sA[stage][row][chunk * 8]);
#pragma unroll
                        for (int wn = 0; wn < 2; ++wn) {
                            if constexpr (FP16_ACC) {
                                mma1688_f16(blkH[wm][wn][0], blkH[wm][wn][1], a0, a1, bLo[wn]);
                                mma1688_f16(blkH[wm][wn][0], blkH[wm][wn][1], a2, a3, bHi[wn]);
                            } else {
                                mma1688_f32(blkF[wm][wn][0], blkF[wm][wn][1], blkF[wm][wn][2],
                                            blkF[wm][wn][3], a0, a1, bLo[wn]);
                                mma1688_f32(blkF[wm][wn][0], blkF[wm][wn][1], blkF[wm][wn][2],
                                            blkF[wm][wn][3], a2, a3, bHi[wn]);
                            }
                        }
                    }
                }
            }

            if ((k32 & 3) == 3) {
                const int scBuf = (k32 >> 2) & 1;
#pragma unroll
                for (int wn = 0; wn < 2; ++wn) {
                    const int c_loc = warpN4 * 16 + wn * 8 + gPair;
                    const float sc0 = smem.p.sScale[scBuf][warpM2][c_loc + 0];
                    const float sc1 = smem.p.sScale[scBuf][warpM2][c_loc + 1];
#pragma unroll
                    for (int wm = 0; wm < 4; ++wm) {
                        if (wm < active_wm) {
                            if constexpr (FP16_ACC) {
                                const float2 f0 = __half22float2(u32_to_half2(blkH[wm][wn][0]));
                                const float2 f1 = __half22float2(u32_to_half2(blkH[wm][wn][1]));
                                totF[wm][wn][0] = fmaf(f0.x, sc0, totF[wm][wn][0]);
                                totF[wm][wn][1] = fmaf(f0.y, sc1, totF[wm][wn][1]);
                                totF[wm][wn][2] = fmaf(f1.x, sc0, totF[wm][wn][2]);
                                totF[wm][wn][3] = fmaf(f1.y, sc1, totF[wm][wn][3]);
                                blkH[wm][wn][0] = 0u; blkH[wm][wn][1] = 0u;
                            } else {
                                totF[wm][wn][0] = fmaf(blkF[wm][wn][0], sc0, totF[wm][wn][0]);
                                totF[wm][wn][1] = fmaf(blkF[wm][wn][1], sc1, totF[wm][wn][1]);
                                totF[wm][wn][2] = fmaf(blkF[wm][wn][2], sc0, totF[wm][wn][2]);
                                totF[wm][wn][3] = fmaf(blkF[wm][wn][3], sc1, totF[wm][wn][3]);
                                blkF[wm][wn][0] = 0.0f; blkF[wm][wn][1] = 0.0f;
                                blkF[wm][wn][2] = 0.0f; blkF[wm][wn][3] = 0.0f;
                            }
                        }
                    }
                }
            }

            if (hasNext) {
                *reinterpret_cast<uint4*>(&smem.p.sA[nxt][ldRowA0][ldSwizA * 8]) = pA0;
                *reinterpret_cast<uint4*>(&smem.p.sB[nxt][bKh][bGu][bCol][0]) = pB;
                if (needNextScale && loadS) smem.p.sScale[((k32 + 1) >> 2) & 1][sGu][sCol] = pS;
                __syncthreads();
                stage = nxt;
            }
        }
        __syncthreads();

        if (warpM2 == 1) {
#pragma unroll
            for (int wm = 0; wm < 4; ++wm) {
                if (wm < active_wm) {
                    const int r0 = wm * 16 + gRow, r1 = r0 + 8;
#pragma unroll
                    for (int wn = 0; wn < 2; ++wn) {
                        const int col = warpN4 * 16 + wn * 8 + gPair;
                        *reinterpret_cast<__half2*>(&smem.sUp[r0][col]) =
                            __floats2half2_rn(totF[wm][wn][0], totF[wm][wn][1]);
                        *reinterpret_cast<__half2*>(&smem.sUp[r1][col]) =
                            __floats2half2_rn(totF[wm][wn][2], totF[wm][wn][3]);
                    }
                }
            }
        }
        __syncthreads();

        if (warpM2 == 0) {
            const int32_t colBase = c64 * 64 + warpN4 * 16;
#pragma unroll
            for (int wm = 0; wm < 4; ++wm) {
                if (wm < active_wm) {
#pragma unroll
                    for (int sub = 0; sub < 2; ++sub) {
                        const int r = wm * 16 + gRow + sub * 8;
                        if (r < mLen) {
#pragma unroll
                            for (int wn = 0; wn < 2; ++wn) {
                                const int lc = warpN4 * 16 + wn * 8 + gPair;
                                const int32_t col = colBase + wn * 8 + gPair;
                                const float2 u =
                                    __half22float2(*reinterpret_cast<const __half2*>(&smem.sUp[r][lc]));
                                *reinterpret_cast<__half2*>(
                                    &out_act_sorted[static_cast<size_t>(mBase + r) * inter_size + col]) =
                                    __floats2half2_rn(
                                        ptx_swiglu_f32(totF[wm][wn][sub * 2 + 0], u.x),
                                        ptx_swiglu_f32(totF[wm][wn][sub * 2 + 1], u.y));
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
}

// =========================================================================
// Stage 3: INT8-g128 Fused Down BM=64 x BN=128 (L2-banded, red.add.f16x2)
//   SMEM = 29,700 B (29.00 KiB <= 32 KiB -> 2 CTAs/SM for FP16_ACC), 0 B LMEM + 0 B STACK.
// =========================================================================
template <bool FP16_ACC>
__global__ __launch_bounds__(kThreads256, FP16_ACC ? 2 : 1)
void moe_i8_down_bm64_kernel(
    const __half* __restrict__ act_sorted,
    const uint4* __restrict__ w2_u4,
    const float* __restrict__ s2_f32,
    __half* __restrict__ out_with_shared,
    const int32_t* __restrict__ sorted_tasks,
    const int32_t* __restrict__ te_64,
    const int32_t* __restrict__ ts_64,
    const int32_t* __restrict__ tl_64,
    const int32_t* __restrict__ num_blocks_quad,
    int32_t* __restrict__ work_counter,
    const float* __restrict__ topk_weights,
    int32_t hidden_size, int32_t inter_size, int32_t top_k,
    int32_t band_width, int32_t bs_is_humming) {
    const int32_t total_tiles = num_blocks_quad[4], num_n_tiles = hidden_size >> 7;
    if (total_tiles <= 0 || num_n_tiles <= 0) return;
    const int32_t eff_band =
        (band_width > 0 && band_width < num_n_tiles) ? band_width : num_n_tiles;
    const int32_t num_bands = (num_n_tiles + eff_band - 1) / eff_band;
    const int32_t total_work = num_bands * total_tiles;

    __shared__ __align__(16) __half sA[64][128];
    __shared__ __align__(16) uint32_t sB[2][2][128][4];
    __shared__ __align__(16) uint32_t sEpi[2][8][64];
    __shared__ __align__(16) float sScale[128];
    __shared__ float sScore[64];
    __shared__ int32_t sTokRow[64];
    __shared__ int32_t sWorkIdx;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31;
    const int warpM = warp >> 2, warpN = warp & 3;
    const int bKh = tid >> 7, bCol = tid & 127;
    const bool loadS = (tid < 128);
    const int rA = lane & 15, cABit = lane >> 4;
    const int tcCol = lane >> 2, tcK = lane & 3, tcWord = tcK >> 1;
    const uint32_t pairSel = (tcK & 1) ? 0x7632u : 0x5410u;
    const int gRow = lane >> 2, gCol2 = lane & 3;

    const int32_t num_k16 = inter_size >> 4;
    const int32_t num_k128 = inter_size >> 7;
    const size_t exp_w_u4 = static_cast<size_t>(num_k16) * hidden_size;
    const size_t exp_s_elems = static_cast<size_t>(num_k128) * hidden_size;
    const size_t wStep = static_cast<size_t>(hidden_size) * 2;
    constexpr float kUnpackScale = FP16_ACC ? 512.0f : 128.0f;
    const bool resident_k = (inter_size == 128);

    while (true) {
        if (tid == 0) sWorkIdx = atomicAdd(work_counter, 1);
        __syncthreads();
        const int32_t wi = sWorkIdx;
        if (wi >= total_work) break;

        const int32_t band = wi / total_tiles, tile_idx = wi - band * total_tiles;
        const int32_t nBegin = band * eff_band;
        const int32_t nStop = (nBegin + eff_band < num_n_tiles) ? (nBegin + eff_band) : num_n_tiles;
        const int32_t expert = te_64[tile_idx], curBase = ts_64[tile_idx], curM = tl_64[tile_idx];
        const uint4* wExp = w2_u4 + static_cast<size_t>(expert) * exp_w_u4;
        const float* sExp = s2_f32 + static_cast<size_t>(expert) * exp_s_elems;

        if (tid < 64) {
            if (tid < curM) {
                const int32_t task_id = sorted_tasks[curBase + tid];
                sTokRow[tid] = task_id / top_k;
                sScore[tid] = __ldg(&topk_weights[task_id]);
            } else {
                sTokRow[tid] = -1;
                sScore[tid] = 0.0f;
            }
        }
        if (resident_k) {
            load_sa_down128(act_sorted, sA, curBase, curM, inter_size, 0, tid);
        }

        for (int32_t nTile = nBegin; nTile < nStop; ++nTile) {
            const int32_t nBase = nTile * 128;
            const int32_t nBsS = loadS ? map_bscale_n(nBase + tid, bs_is_humming) : 0;
            float totF[2][4][4];
            zero_arr3(totF);

            for (int32_t kb = 0; kb < num_k128; ++kb) {
                if (!resident_k) {
                    load_sa_down128(act_sorted, sA, curBase, curM, inter_size, kb * 128, tid);
                }
                const int32_t kc_base = kb << 3;
                const uint4* wCur =
                    wExp + static_cast<size_t>(kc_base + bKh) * hidden_size + (nBase + bCol);
                *reinterpret_cast<uint4*>(&sB[0][bKh][bCol][0]) = ldcs_u4(wCur);
                if (loadS) {
                    sScale[tid] =
                        __ldg(&sExp[static_cast<size_t>(kb) * hidden_size + nBsS]) * kUnpackScale;
                }
                __syncthreads();

                float blkF[FP16_ACC ? 1 : 2][4][4];
                uint32_t blkH[FP16_ACC ? 2 : 1][4][2];
                if constexpr (FP16_ACC) zero_arr3(blkH); else zero_arr3(blkF);

                int stage = 0;
#pragma unroll
                for (int ks32 = 0; ks32 < 4; ++ks32) {
                    const bool hasNext = (ks32 < 3);
                    const int nxt = stage ^ 1;
                    uint4 pB = make_uint4(0u, 0u, 0u, 0u);
                    if (hasNext) {
                        wCur += wStep;
                        pB = ldcs_u4(wCur);
                    }
#pragma unroll
                    for (int kh = 0; kh < 2; ++kh) {
                        uint32_t aF[2][4];
#pragma unroll
                        for (int wm = 0; wm < 2; ++wm) {
                            const int row = warpM * 32 + wm * 16 + rA;
                            const int cRaw = ks32 * 4 + kh * 2 + cABit;
                            const int cChunk = (cRaw & 8) | ((cRaw & 7) ^ (row & 7));
                            ldsm_x4(aF[wm][0], aF[wm][1], aF[wm][2], aF[wm][3],
                                    &sA[row][cChunk * 8]);
                        }
#pragma unroll
                        for (int wn = 0; wn < 4; ++wn) {
                            const int n_row = warpN * 32 + wn * 8 + tcCol;
                            uint32_t bLo, bHi;
                            decode_i8_b_frags<FP16_ACC>(
                                sB[stage][kh][n_row][tcWord], sB[stage][kh][n_row][2 + tcWord],
                                pairSel, bLo, bHi);
#pragma unroll
                            for (int wm = 0; wm < 2; ++wm) {
                                if constexpr (FP16_ACC) {
                                    mma1688_f16(blkH[wm][wn][0], blkH[wm][wn][1],
                                                aF[wm][0], aF[wm][1], bLo);
                                    mma1688_f16(blkH[wm][wn][0], blkH[wm][wn][1],
                                                aF[wm][2], aF[wm][3], bHi);
                                } else {
                                    mma1688_f32(blkF[wm][wn][0], blkF[wm][wn][1], blkF[wm][wn][2],
                                                blkF[wm][wn][3], aF[wm][0], aF[wm][1], bLo);
                                    mma1688_f32(blkF[wm][wn][0], blkF[wm][wn][1], blkF[wm][wn][2],
                                                blkF[wm][wn][3], aF[wm][2], aF[wm][3], bHi);
                                }
                            }
                        }
                    }
                    if (hasNext) {
                        *reinterpret_cast<uint4*>(&sB[nxt][bKh][bCol][0]) = pB;
                        __syncthreads();
                        stage = nxt;
                    }
                }

                // Flush group-128 accumulator into FP32 totF.
#pragma unroll
                for (int wn = 0; wn < 4; ++wn) {
                    const int c_loc = warpN * 32 + wn * 8 + gCol2 * 2;
                    const float sc0 = sScale[c_loc + 0];
                    const float sc1 = sScale[c_loc + 1];
#pragma unroll
                    for (int wm = 0; wm < 2; ++wm) {
                        if constexpr (FP16_ACC) {
                            const float2 f0 = __half22float2(u32_to_half2(blkH[wm][wn][0]));
                            const float2 f1 = __half22float2(u32_to_half2(blkH[wm][wn][1]));
                            totF[wm][wn][0] = fmaf(f0.x, sc0, totF[wm][wn][0]);
                            totF[wm][wn][1] = fmaf(f0.y, sc1, totF[wm][wn][1]);
                            totF[wm][wn][2] = fmaf(f1.x, sc0, totF[wm][wn][2]);
                            totF[wm][wn][3] = fmaf(f1.y, sc1, totF[wm][wn][3]);
                        } else {
                            totF[wm][wn][0] = fmaf(blkF[wm][wn][0], sc0, totF[wm][wn][0]);
                            totF[wm][wn][1] = fmaf(blkF[wm][wn][1], sc1, totF[wm][wn][1]);
                            totF[wm][wn][2] = fmaf(blkF[wm][wn][2], sc0, totF[wm][wn][2]);
                            totF[wm][wn][3] = fmaf(blkF[wm][wn][3], sc1, totF[wm][wn][3]);
                        }
                    }
                }
                if (kb + 1 < num_k128) __syncthreads();
            }

            down_epilogue_red_add_f16x2(
                totF, sEpi, sScore, sTokRow, out_with_shared,
                hidden_size, nBase, curM, warpM, warpN, lane, gRow, gCol2);
            __syncthreads();
        }
        __syncthreads();
    }
}

void ensure_i8_moe_carveout_once(int dev, cudaStream_t cu_stream) {
    const int slot = dev & 63;
    if (g_i8_carveout_set[slot].load(std::memory_order_acquire) != 0u) return;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(cu_stream, &cap) == cudaSuccess &&
        cap != cudaStreamCaptureStatusNone) {
        return;
    }
#define SM75_I8_CARVE100(K) \
    (void)cudaFuncSetAttribute(K, cudaFuncAttributePreferredSharedMemoryCarveout, 100)
    SM75_I8_CARVE100(moe_i8_gateup_bm128_kernel<false>);
    SM75_I8_CARVE100(moe_i8_gateup_bm128_kernel<true>);
    SM75_I8_CARVE100(moe_i8_gateup_tail64_32_kernel<false>);
    SM75_I8_CARVE100(moe_i8_gateup_tail64_32_kernel<true>);
    SM75_I8_CARVE100(moe_i8_down_bm64_kernel<false>);
    SM75_I8_CARVE100(moe_i8_down_bm64_kernel<true>);
#undef SM75_I8_CARVE100
    (void)cudaGetLastError();
    g_i8_carveout_set[slot].store(1u, std::memory_order_release);
}

struct MoeI8Ws {
    int32_t *counts, *starts, *cursors, *te_big, *ts_big, *tl_big;
    int32_t *te_32, *ts_32, *tl_32, *te_64, *ts_64, *tl_64, *sorted, *quad, *work;
    __half* act;
    int32_t total_tasks, max_big, max_32, max_64;
};

Sm75Status parse_moe_i8_ws(
    void* workspace, size_t ws_bytes, int32_t num_tokens, int32_t inter_size,
    int32_t E, int32_t top_k, MoeI8Ws& w) {
    const int64_t total_tasks_64 = static_cast<int64_t>(num_tokens) * top_k;
    if (total_tasks_64 > 2147483647LL) return SM75_ERR_UNSUPPORTED;
    w.total_tasks = static_cast<int32_t>(total_tasks_64);
    w.max_big = (w.total_tasks + E * 63 + 63) / 64 + E;
    w.max_32 = E;
    w.max_64 = (w.total_tasks + 63) / 64 + E + 64;
    uint8_t* ws = static_cast<uint8_t*>(workspace);
    size_t off = 0;
    auto bump = [&](size_t bytes) -> void* { void* p = ws + off; off += align_up_256(bytes); return p; };
    const size_t sz_e = static_cast<size_t>(E) * 4u, sz_big = static_cast<size_t>(w.max_big) * 4u;
    const size_t sz_32 = static_cast<size_t>(w.max_32) * 4u, sz_64 = static_cast<size_t>(w.max_64) * 4u;
    w.counts = static_cast<int32_t*>(bump(sz_e)); w.starts = static_cast<int32_t*>(bump(sz_e)); w.cursors = static_cast<int32_t*>(bump(sz_e));
    w.te_big = static_cast<int32_t*>(bump(sz_big)); w.ts_big = static_cast<int32_t*>(bump(sz_big)); w.tl_big = static_cast<int32_t*>(bump(sz_big));
    w.te_32  = static_cast<int32_t*>(bump(sz_32)); w.ts_32  = static_cast<int32_t*>(bump(sz_32)); w.tl_32  = static_cast<int32_t*>(bump(sz_32));
    w.te_64  = static_cast<int32_t*>(bump(sz_64)); w.ts_64  = static_cast<int32_t*>(bump(sz_64)); w.tl_64  = static_cast<int32_t*>(bump(sz_64));
    w.sorted = static_cast<int32_t*>(bump(static_cast<size_t>(w.total_tasks) * 4u));
    w.quad   = static_cast<int32_t*>(bump(32u)); w.work = static_cast<int32_t*>(bump(256u));
    w.act    = static_cast<__half*>(bump(static_cast<size_t>(w.total_tasks) * inter_size * 2u));
    return (ws_bytes < off) ? SM75_ERR_INVALID_ARG : SM75_OK;
}

}  // namespace

extern "C" Sm75Status sm75_moe_prefill_fused_int8_g128_gateup_sm75(
    const void*    x_fp16,
    const int32_t* topk_ids,
    const int8_t*  w13_int8,
    const float*   w13_scales_f32,
    void*          workspace,
    size_t         ws_bytes,
    int32_t        num_tokens,
    int32_t        hidden_size,
    int32_t        inter_size,
    int32_t        num_experts_local,
    int32_t        expert_offset,
    int32_t        top_k,
    int32_t        accum_mode,
    Sm75Stream     stream) {
    if (num_tokens < 0 || hidden_size <= 0 || inter_size <= 0 ||
        num_experts_local <= 0 || expert_offset < 0 || top_k <= 0 || top_k > 32) {
        return SM75_ERR_INVALID_ARG;
    }
    if (accum_mode < 0 || accum_mode > 3) return SM75_ERR_UNSUPPORTED;
    if (num_experts_local > kMaxLocalExperts || (hidden_size & 127) != 0 || (inter_size & 127) != 0) {
        return SM75_ERR_UNSUPPORTED;
    }
    if (num_tokens == 0) return SM75_OK;
    if (!x_fp16 || !topk_ids || !w13_int8 || !w13_scales_f32 || !workspace) return SM75_ERR_INVALID_ARG;
    if (!is_aligned_16(x_fp16) || !is_aligned_16(w13_int8)) return SM75_ERR_INVALID_ARG;

    MoeI8Ws w{};
    const Sm75Status ws_rc = parse_moe_i8_ws(
        workspace, ws_bytes, num_tokens, inter_size, num_experts_local, top_k, w);
    if (ws_rc != SM75_OK) return ws_rc;

    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    int dev = 0;
    const int32_t sm_count = resolve_sm_count_cached(cu_stream, &dev);
    ensure_i8_moe_carveout_once(dev, cu_stream);
    const unsigned int persist_grid = static_cast<unsigned int>(sm_count * 2);
    const int32_t bs_is_humming = ((accum_mode & 2) == 0) ? 1 : 0;
    const bool fp16_acc = ((accum_mode & 1) != 0);

    if (cudaMemsetAsync(w.counts, 0, static_cast<size_t>(num_experts_local) * sizeof(int32_t), cu_stream) !=
        cudaSuccess) {
        return SM75_ERR_CUDA;
    }
    const int32_t cnt_blocks = (w.total_tasks + kThreads256 - 1) / kThreads256;
    const unsigned int cnt_grid = static_cast<unsigned int>(cnt_blocks < 32 ? cnt_blocks : 32);
    moe_i8_count_smem_kernel<<<cnt_grid, kThreads256, 0, cu_stream>>>(
        topk_ids, w.counts, w.total_tasks, num_experts_local, expert_offset);
    moe_i8_build_tiles_triple_kernel<<<1, kThreads256, 0, cu_stream>>>(
        w.counts, w.starts, w.cursors, w.te_big, w.ts_big, w.tl_big,
        w.te_32, w.ts_32, w.tl_32, w.te_64, w.ts_64, w.tl_64,
        w.quad, w.work, num_experts_local, w.max_big, w.max_32, w.max_64, 4);
    const unsigned int scat_grid =
        static_cast<unsigned int>((w.total_tasks + kThreads256 - 1) / kThreads256);
    moe_i8_scatter_tasks_kernel<<<scat_grid, kThreads256, 0, cu_stream>>>(
        topk_ids, w.starts, w.cursors, w.sorted, w.total_tasks, num_experts_local, expert_offset);

    const __half* x_ptr = static_cast<const __half*>(x_fp16);
    const uint4* w13_u4 = reinterpret_cast<const uint4*>(w13_int8);
#define LAUNCH_I8_MOE_GU(ACC)                                                                   \
    moe_i8_gateup_bm128_kernel<ACC><<<persist_grid, kThreads256, 0, cu_stream>>>(               \
        x_ptr, w13_u4, w13_scales_f32, w.act, w.sorted, w.te_big, w.ts_big, w.tl_big,           \
        w.quad, w.work + 0, hidden_size, inter_size, top_k, bs_is_humming);                     \
    moe_i8_gateup_tail64_32_kernel<ACC><<<persist_grid, kThreads256, 0, cu_stream>>>(           \
        x_ptr, w13_u4, w13_scales_f32, w.act, w.sorted, w.te_big, w.ts_big, w.tl_big,           \
        w.te_32, w.ts_32, w.tl_32, w.quad, w.work + 1,                                          \
        hidden_size, inter_size, top_k, bs_is_humming)
    if (fp16_acc) { LAUNCH_I8_MOE_GU(true); } else { LAUNCH_I8_MOE_GU(false); }
#undef LAUNCH_I8_MOE_GU
    return (cudaGetLastError() == cudaSuccess) ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_moe_prefill_fused_int8_g128_down_sm75(
    const float*   topk_weights,
    const int8_t*  w2_int8,
    const float*   w2_scales_f32,
    void*          out_with_shared_fp16,
    void*          workspace,
    size_t         ws_bytes,
    int32_t        num_tokens,
    int32_t        hidden_size,
    int32_t        inter_size,
    int32_t        num_experts_local,
    int32_t        top_k,
    int32_t        accum_mode,
    int32_t        down_band_n_tiles,
    Sm75Stream     stream) {
    if (num_tokens < 0 || hidden_size <= 0 || inter_size <= 0 ||
        num_experts_local <= 0 || top_k <= 0 || top_k > 32) {
        return SM75_ERR_INVALID_ARG;
    }
    if (accum_mode < 0 || accum_mode > 3) return SM75_ERR_UNSUPPORTED;
    if (num_experts_local > kMaxLocalExperts || (hidden_size & 127) != 0 || (inter_size & 127) != 0) {
        return SM75_ERR_UNSUPPORTED;
    }
    if (num_tokens == 0) return SM75_OK;
    if (!topk_weights || !w2_int8 || !w2_scales_f32 || !out_with_shared_fp16 || !workspace) {
        return SM75_ERR_INVALID_ARG;
    }
    if (!is_aligned_16(w2_int8) || !is_aligned_4(out_with_shared_fp16)) return SM75_ERR_INVALID_ARG;

    MoeI8Ws w{};
    const Sm75Status ws_rc = parse_moe_i8_ws(
        workspace, ws_bytes, num_tokens, inter_size, num_experts_local, top_k, w);
    if (ws_rc != SM75_OK) return ws_rc;

    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    int dev = 0;
    const int32_t sm_count = resolve_sm_count_cached(cu_stream, &dev);
    ensure_i8_moe_carveout_once(dev, cu_stream);
    const unsigned int persist_grid = static_cast<unsigned int>(sm_count * 2);
    const int32_t num_down_n_tiles = hidden_size >> 7;
    int32_t eff_band = (down_band_n_tiles > 0) ? down_band_n_tiles : 2;
    if (eff_band > num_down_n_tiles) eff_band = num_down_n_tiles;
    const int32_t bs_is_humming = ((accum_mode & 2) == 0) ? 1 : 0;
    const bool fp16_acc = ((accum_mode & 1) != 0);

    const uint4* w2_u4 = reinterpret_cast<const uint4*>(w2_int8);
    __half* out_ptr = static_cast<__half*>(out_with_shared_fp16);
    if (fp16_acc) {
        moe_i8_down_bm64_kernel<true><<<persist_grid, kThreads256, 0, cu_stream>>>(
            w.act, w2_u4, w2_scales_f32, out_ptr, w.sorted, w.te_64, w.ts_64, w.tl_64,
            w.quad, w.work + 2, topk_weights, hidden_size, inter_size, top_k,
            eff_band, bs_is_humming);
    } else {
        moe_i8_down_bm64_kernel<false><<<persist_grid, kThreads256, 0, cu_stream>>>(
            w.act, w2_u4, w2_scales_f32, out_ptr, w.sorted, w.te_64, w.ts_64, w.tl_64,
            w.quad, w.work + 2, topk_weights, hidden_size, inter_size, top_k,
            eff_band, bs_is_humming);
    }
    return (cudaGetLastError() == cudaSuccess) ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_moe_prefill_fused_int8_g128_sm75(
    const void*    x_fp16,
    const int32_t* topk_ids,
    const float*   topk_weights,
    const int8_t*  w13_int8,
    const float*   w13_scales_f32,
    const int8_t*  w2_int8,
    const float*   w2_scales_f32,
    void*          out_with_shared_fp16,
    void*          workspace,
    size_t         ws_bytes,
    int32_t        num_tokens,
    int32_t        hidden_size,
    int32_t        inter_size,
    int32_t        num_experts_local,
    int32_t        expert_offset,
    int32_t        top_k,
    int32_t        accum_mode,
    int32_t        down_band_n_tiles,
    Sm75Stream     stream) {
    if (num_tokens > 0 && accum_mode >= 0 && accum_mode <= 3 &&
        num_experts_local > 0 && num_experts_local <= kMaxLocalExperts &&
        (hidden_size & 127) == 0 && (inter_size & 127) == 0 &&
        (!topk_weights || !w2_int8 || !w2_scales_f32 || !out_with_shared_fp16 ||
         !is_aligned_16(w2_int8) || !is_aligned_4(out_with_shared_fp16))) {
        return SM75_ERR_INVALID_ARG;
    }
    const Sm75Status rc = sm75_moe_prefill_fused_int8_g128_gateup_sm75(
        x_fp16, topk_ids, w13_int8, w13_scales_f32, workspace, ws_bytes,
        num_tokens, hidden_size, inter_size, num_experts_local, expert_offset, top_k,
        accum_mode, stream);
    if (rc != SM75_OK) return rc;
    return sm75_moe_prefill_fused_int8_g128_down_sm75(
        topk_weights, w2_int8, w2_scales_f32, out_with_shared_fp16, workspace, ws_bytes,
        num_tokens, hidden_size, inter_size, num_experts_local, top_k,
        accum_mode, down_band_n_tiles, stream);
}
