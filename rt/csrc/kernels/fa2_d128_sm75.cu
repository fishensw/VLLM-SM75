// SPDX-License-Identifier: Apache-2.0
// SM75 Native Tensor-Core FlashAttention-2 (D=128) Paged / SWA-Ring Prefill & Split-KV Decode:
//   1. sm75_fa2_d128_paged_prefill_fp16 : mma.sync.aligned.m16n8k8 + ldmatrix.x4[.trans]
//        - BM=64, BN=32, D=128, 4 warps (each warp owns 16 Q rows x full D=128 -> ZERO SMEM S/P!)
//        - Dual K/V SMEM tile sKV[2][32][136] = 17,408 B; total SMEM = 18,208 B (17.78 KiB <= 28 KiB -> 2+ CTAs/SM!)
//        - Reverse LPT causal tile scheduling; SWA-2048 (window_left=2047) & Full Causal (window_left=-1)
//        - Direct SWA Ring indexing (pos % swa_ring_cap) & Paged KV block_table lookup
//        - GQA 16:1 / 8:1 / 4:1 / 2:1 / 1:1; KV dtypes: FP16(0), FP8_E4M3(1), NVFP4_UNIT_1X16(2, 72 B/row)
//        - Optional natural-log FP32 LSE export for DCP2
//   2. sm75_fa2_d128_decode_fp16 : CUDA-Graph-safe SM75 Tensor-Core Split-KV Decode & Verify
//        - Bit-packed max_splits: low 8b = splits (1..128; 56/112 wave-snapped for 56-SM T10), bits [15:8] = verify_m (0/1=decode, 2..16=verify)
//        - Case 1 (eff_verify_m * group_size <= 16): 4 warps split BN=64 KV tokens on m16n8k8 (22.75 KiB SMEM)
//        - Case 2 (eff_verify_m * group_size > 16): BM=64 Q rows x BN=32 dual K/V on m16n8k8 (17.75 KiB SMEM)
//        - Shares 1 single KV read across ALL GQA heads & verify tokens; Stage 2 merge SMEM = 520 B
//        - Supports identical KV formats (FP16 / FP8_E4M3 / NVFP4_UNIT_1X16), SWA Ring & Global Paged
//
// SM75 Hard Constraints:
//   - Strictly 0 B LMEM + 0 B STACK (no dynamic local arrays, no libdevice .func calls)
//   - Pure inline PTX ex2.approx.ftz.f32, lg2.approx.ftz.f32, rcp.approx.ftz.f32 (+1 NR step)
//   - All NVFP4 72B/row reads strictly 4B-aligned (safe on odd rows where 72 % 16 == 8)
//   - 100% CUDA Graph capture/replay safe, zero PyTorch / Python deps.

#include "sm75_aot.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <math_constants.h>
#include <stddef.h>
#include <stdint.h>

namespace {

constexpr int kHeadDim = 128;
constexpr int kPrefillBM = 64;
constexpr int kPrefillBN = 32;
constexpr int kKvPad = 8;
constexpr int kKvStride = kHeadDim + kKvPad;  // 136 halfs = 272 B = 68 banks (conflict-free ldmatrix)
constexpr int kThreads = 128;                 // 4 warps
constexpr int kDecodeQ16BN = 64;              // Case 1 (<=16 Q rows): 4 warps x 16 KV tokens/warp
constexpr int kDecodeQ64BM = 64;              // Case 2 (>16 Q rows): 4 warps x 16 Q rows/warp
constexpr int kDecodeQ64BN = 32;              // Case 2 dual-buffered K & V tile width
constexpr int kDecodeMaxSplits = 128;
constexpr int kDecodeMaxVerifyM = 16;
constexpr int kNvfp4RowBytes = 72;            // 64 B E2M1 nibbles + 8 B FP8 E4M3fn scales (unit scale2=1.0)
constexpr float kLog2E = 1.44269504088896340736f;
constexpr float kLn2 = 0.69314718055994530942f;
constexpr float kNegInfThresh = -1.0e30f;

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

__device__ __forceinline__ float ptx_exp2_f32(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float ptx_log2_f32(float x) {
    float y;
    asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float ptx_rcp_f32(float x) {
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y * fmaf(-x, y, 2.0f);
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return v;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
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

__device__ __forceinline__ void mma1688_f16(
    float* d, uint32_t a0, uint32_t a1, uint32_t b0) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(b0));
}

// Exact OCP FP8 E4M3fn -> FP16 bit conversion (0 B LMEM, maps NaN 0x7F/0xFF -> +0.0h).
__device__ __forceinline__ __half e4m3fn_to_half(uint32_t u) {
    const uint32_t sign = (u >> 7) & 1u;
    const uint32_t exp = (u >> 3) & 0xfu;
    const uint32_t mant = u & 7u;
    uint32_t h_bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            h_bits = sign << 15;
        } else {
            const uint32_t lz = static_cast<uint32_t>(31 - __clz(static_cast<int>(mant)));
            const uint32_t fp16_exp = 6u + lz;
            const uint32_t fp16_mant = ((mant << (3u - lz)) & 7u) << 7;
            h_bits = (sign << 15) | (fp16_exp << 10) | fp16_mant;
        }
    } else if (exp == 15u && mant == 7u) {
        h_bits = 0u;
    } else {
        const uint32_t fp16_exp = exp + 8u;
        const uint32_t fp16_mant = mant << 7;
        h_bits = (sign << 15) | (fp16_exp << 10) | fp16_mant;
    }
    return __ushort_as_half(static_cast<unsigned short>(h_bits));
}

// Decode 2 E2M1 nibbles packed in 1 byte into FP16x2 scaled by FP16x2 scale (exact qsa_sm75_paged match).
__device__ __forceinline__ uint32_t decode_nvfp4_byte_to_h2_u32(uint32_t packed, __half2 scale) {
    constexpr uint32_t kFp16High03 = 0x3e3c3800u;
    constexpr uint32_t kFp16High47 = 0x46444240u;
    const uint32_t sel = ((packed & 7u) << 4) | ((packed & 0x70u) << 8);
    const uint32_t mag = __byte_perm(kFp16High03, kFp16High47, sel) & 0xff00ff00u;
    const uint32_t bits = mag | ((packed & 8u) << 12) | ((packed & 0x80u) << 24);
    return half2_to_u32(__hmul2(scale, u32_to_half2(bits)));
}

__device__ __forceinline__ uint4 decode_nvfp4_u32_to_u4(uint32_t word, __half2 scale) {
    uint4 out;
    out.x = decode_nvfp4_byte_to_h2_u32((word >> 0) & 0xffu, scale);
    out.y = decode_nvfp4_byte_to_h2_u32((word >> 8) & 0xffu, scale);
    out.z = decode_nvfp4_byte_to_h2_u32((word >> 16) & 0xffu, scale);
    out.w = decode_nvfp4_byte_to_h2_u32((word >> 24) & 0xffu, scale);
    return out;
}

__device__ __forceinline__ uint4 decode_fp8_u2_to_u4(uint2 w, const __half* s_lut) {
    uint4 out;
    out.x = half2_to_u32(__halves2half2(s_lut[(w.x >> 0) & 0xffu], s_lut[(w.x >> 8) & 0xffu]));
    out.y = half2_to_u32(__halves2half2(s_lut[(w.x >> 16) & 0xffu], s_lut[(w.x >> 24) & 0xffu]));
    out.z = half2_to_u32(__halves2half2(s_lut[(w.y >> 0) & 0xffu], s_lut[(w.y >> 8) & 0xffu]));
    out.w = half2_to_u32(__halves2half2(s_lut[(w.y >> 16) & 0xffu], s_lut[(w.y >> 24) & 0xffu]));
    return out;
}

// Resolve logical KV token position to flat (tok_slot * num_kv_heads + kv_head) row index, or -1 if OOB.
// Supports:
//   1. is_swa_ring != 0: ring_seq * swa_ring_cap + (kv_pos % swa_ring_cap),
//      where ring_seq = (block_table != nullptr && max_blocks_per_seq == 1) ? block_table[seq_id] : seq_id.
//   2. is_swa_ring == 0 && block_table != nullptr: paged (phys_block * page_size + page_off).
//   3. is_swa_ring == 0 && block_table == nullptr: contiguous varlen (kv_seq_start + kv_pos).
__device__ __forceinline__ int64_t resolve_kv_head_row_idx(
    int kv_pos,
    int seq_id,
    int kv_seq_start,
    int kv_head,
    int num_kv_heads,
    int is_swa_ring,
    int swa_ring_cap,
    int page_size,
    int max_blocks_per_seq,
    const int32_t* __restrict__ block_table) {
    if (kv_pos < 0) {
        return -1;
    }
    int64_t tok_slot = -1;
    if (is_swa_ring != 0) {
        if (swa_ring_cap <= 0) {
            return -1;
        }
        const int ring_seq =
            (block_table != nullptr && max_blocks_per_seq == 1) ? block_table[seq_id] : seq_id;
        if (ring_seq < 0) {
            return -1;
        }
        const int ring_pos =
            ((swa_ring_cap & (swa_ring_cap - 1)) == 0)
                ? (kv_pos & (swa_ring_cap - 1))
                : (kv_pos % swa_ring_cap);
        tok_slot = static_cast<int64_t>(ring_seq) * swa_ring_cap + ring_pos;
    } else if (block_table != nullptr) {
        int logical_block = 0;
        int page_off = 0;
        if (page_size == 16) {
            logical_block = kv_pos >> 4;
            page_off = kv_pos & 15;
        } else {
            logical_block = kv_pos / page_size;
            page_off = kv_pos - logical_block * page_size;
        }
        if (logical_block < 0 || logical_block >= max_blocks_per_seq) {
            return -1;
        }
        const int phys_block =
            block_table[static_cast<int64_t>(seq_id) * max_blocks_per_seq + logical_block];
        if (phys_block < 0) {
            return -1;
        }
        tok_slot = static_cast<int64_t>(phys_block) * page_size + page_off;
    } else {
        tok_slot = static_cast<int64_t>(kv_seq_start + kv_pos);
    }
    return tok_slot * num_kv_heads + kv_head;
}

// Cooperatively resolve N_ROWS (32 or 64) KV row indices into s_kv_row_idx (threads 0..N_ROWS-1).
template <int N_ROWS>
__device__ __forceinline__ void resolve_kv_tile(
    int64_t* s_kv_row_idx,
    int kv_base,
    int tile_len,
    int seq_id,
    int kv_seq_start,
    int kv_head,
    int num_kv_heads,
    int is_swa_ring,
    int swa_ring_cap,
    int page_size,
    int max_blocks_per_seq,
    const int32_t* __restrict__ block_table,
    int tid) {
    if (tid < N_ROWS) {
        s_kv_row_idx[tid] =
            (tid < tile_len)
                ? resolve_kv_head_row_idx(
                      kv_base + tid, seq_id, kv_seq_start, kv_head, num_kv_heads,
                      is_swa_ring, swa_ring_cap, page_size, max_blocks_per_seq, block_table)
                : -1;
    }
}

// Half-warp-per-row (16 lanes x 8 dims = 128 dims) coalesced loader into sKV[N_ROWS][136].
// 128 threads = 8 half-warps -> N_ROWS/8 steps cover all N_ROWS rows.
// Strictly 4B-aligned for NVFP4 (72B/row), 8B-aligned for FP8 (128B/row), 16B-aligned for FP16 (256B/row).
template <int KV_FORMAT, int N_ROWS>
__device__ __forceinline__ void load_kv_tile_d128(
    const void* __restrict__ src_ptr,
    const __half* s_lut,
    const int64_t* s_kv_row_idx,
    __half (*s_dst)[kKvStride],
    int tid) {
    constexpr int kSteps = N_ROWS / 8;
    const int hw = tid >> 4;       // 0..7 half-warp
    const int l16 = tid & 15;      // 0..15 lane within half-warp (8 elems/lane)
    const int d0 = l16 * 8;        // 0, 8, ..., 120
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);

#pragma unroll
    for (int step = 0; step < kSteps; ++step) {
        const int n = step * 8 + hw;
        const int64_t row_idx = s_kv_row_idx[n];
        uint4 val = zero4;
        if (row_idx >= 0) {
            if constexpr (KV_FORMAT == 0) {
                const __half* src =
                    static_cast<const __half*>(src_ptr) + row_idx * kHeadDim + d0;
                val = __ldg(reinterpret_cast<const uint4*>(src));
            } else if constexpr (KV_FORMAT == 1) {
                const uint8_t* src =
                    static_cast<const uint8_t*>(src_ptr) + row_idx * kHeadDim + d0;
                const uint2 raw8 = __ldg(reinterpret_cast<const uint2*>(src));
                val = decode_fp8_u2_to_u4(raw8, s_lut);
            } else {
                // NVFP4_UNIT_1X16: 72 B/row = 64 B nibbles + 8 B FP8 E4M3fn scales (8B-aligned, 4B-safe).
                const uint8_t* row_ptr =
                    static_cast<const uint8_t*>(src_ptr) + row_idx * kNvfp4RowBytes;
                const uint32_t nib_u32 =
                    __ldg(reinterpret_cast<const uint32_t*>(row_ptr + l16 * 4));
                const uint8_t sc_byte = __ldg(row_ptr + 64 + (l16 >> 1));
                const __half2 sc_h2 = __half2half2(s_lut[sc_byte]);
                val = decode_nvfp4_u32_to_u4(nib_u32, sc_h2);
            }
        }
        *reinterpret_cast<uint4*>(&s_dst[n][d0]) = val;
    }
}

// Shared BM=64, BN=32 per-warp m16n8k8 QK + online softmax + PV step (Prefill & Verify Q64).
__device__ __forceinline__ void fa2_d128_q16_kv32_tile_step(
    __half (*sKV)[kPrefillBN][kKvStride], const int64_t* sKvRowIdx,
    const uint32_t (&q_frag)[8][4], float (&o_acc)[16][4], float (&m_val)[2], float (&l_val)[2],
    int kv_base, int tile_len, int q_rows_valid, int row0_local, int row1_local,
    int row0_kv_lo, int row0_kv_hi, int row1_kv_lo, int row1_kv_hi,
    float score_scale, int tq, int j, int i) {
    float s_acc[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        s_acc[nt][0] = s_acc[nt][1] = s_acc[nt][2] = s_acc[nt][3] = 0.0f;
    }
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        uint32_t b[2][4];
#pragma unroll
        for (int np = 0; np < 2; ++np) {
            ldsm_x4(b[np][0], b[np][1], b[np][2], b[np][3],
                    &sKV[0][np * 16 + (j >> 1) * 8 + i][ks * 16 + (j & 1) * 8]);
        }
#pragma unroll
        for (int np = 0; np < 2; ++np) {
            mma1688_f16(s_acc[np * 2 + 0], q_frag[ks][0], q_frag[ks][1], b[np][0]);
            mma1688_f16(s_acc[np * 2 + 1], q_frag[ks][0], q_frag[ks][1], b[np][2]);
        }
#pragma unroll
        for (int np = 0; np < 2; ++np) {
            mma1688_f16(s_acc[np * 2 + 0], q_frag[ks][2], q_frag[ks][3], b[np][1]);
            mma1688_f16(s_acc[np * 2 + 1], q_frag[ks][2], q_frag[ks][3], b[np][3]);
        }
    }

    uint32_t p_frag[4][2];
#pragma unroll
    for (int half_ = 0; half_ < 2; ++half_) {
        const int r_local = (half_ == 0) ? row0_local : row1_local;
        const int kv_lo = (half_ == 0) ? row0_kv_lo : row1_kv_lo;
        const int kv_hi = (half_ == 0) ? row0_kv_hi : row1_kv_hi;
        const bool row_valid = (r_local < q_rows_valid);

        float rmax = -CUDART_INF_F;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int c0 = nt * 8 + tq * 2;
            const int kv0 = kv_base + c0;
            const int kv1 = kv0 + 1;
            const bool v0 = row_valid && (c0 < tile_len) && (sKvRowIdx[c0] >= 0) &&
                            (kv0 >= kv_lo) && (kv0 < kv_hi);
            const bool v1 = row_valid && (c0 + 1 < tile_len) && (sKvRowIdx[c0 + 1] >= 0) &&
                            (kv1 >= kv_lo) && (kv1 < kv_hi);
            const float s0 = v0 ? (s_acc[nt][half_ * 2 + 0] * score_scale) : -CUDART_INF_F;
            const float s1 = v1 ? (s_acc[nt][half_ * 2 + 1] * score_scale) : -CUDART_INF_F;
            s_acc[nt][half_ * 2 + 0] = s0;
            s_acc[nt][half_ * 2 + 1] = s1;
            rmax = fmaxf(rmax, fmaxf(s0, s1));
        }
        rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));
        rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));

        const float new_max = fmaxf(m_val[half_], rmax);
        const bool has_prev = (m_val[half_] > kNegInfThresh);
        const bool has_any = (new_max > kNegInfThresh);
        const float alpha = (has_prev && has_any) ? ptx_exp2_f32(m_val[half_] - new_max) : 0.0f;

        float rsum = 0.0f;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const float s0 = s_acc[nt][half_ * 2 + 0];
            const float s1 = s_acc[nt][half_ * 2 + 1];
            const float p0 = (has_any && s0 > kNegInfThresh) ? ptx_exp2_f32(s0 - new_max) : 0.0f;
            const float p1 = (has_any && s1 > kNegInfThresh) ? ptx_exp2_f32(s1 - new_max) : 0.0f;
            rsum += p0 + p1;
            p_frag[nt][half_] = half2_to_u32(__floats2half2_rn(p0, p1));
        }
        rsum += __shfl_xor_sync(0xffffffffu, rsum, 1);
        rsum += __shfl_xor_sync(0xffffffffu, rsum, 2);

        l_val[half_] = fmaf(l_val[half_], alpha, rsum);
        m_val[half_] = new_max;
#pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            o_acc[nt][half_ * 2 + 0] *= alpha;
            o_acc[nt][half_ * 2 + 1] *= alpha;
        }
    }

#pragma unroll
    for (int ss = 0; ss < 2; ++ss) {
        const uint32_t a0 = p_frag[ss * 2 + 0][0];
        const uint32_t a1 = p_frag[ss * 2 + 0][1];
        const uint32_t a2 = p_frag[ss * 2 + 1][0];
        const uint32_t a3 = p_frag[ss * 2 + 1][1];
#pragma unroll
        for (int np = 0; np < 8; ++np) {
            uint32_t b0, b1, b2, b3;
            ldsm_x4_t(b0, b1, b2, b3,
                      &sKV[1][ss * 16 + (j & 1) * 8 + i][np * 16 + (j >> 1) * 8]);
            mma1688_f16(o_acc[np * 2 + 0], a0, a1, b0);
            mma1688_f16(o_acc[np * 2 + 1], a0, a1, b2);
            mma1688_f16(o_acc[np * 2 + 0], a2, a3, b1);
            mma1688_f16(o_acc[np * 2 + 1], a2, a3, b3);
        }
    }
}

// =========================================================================
// 1. SM75 Native m16n8k8 FlashAttention-2 D=128 Prefill Kernel
//    BM=64, BN=32, D=128, 4 warps (16 Q rows x full D=128 per warp).
//    Exact SMEM: sKV[2][32][136] (17,408 B) + sKvRowIdx[32] (256 B)
//              + sLut[256] (512 B) + sMeta[8] (32 B) = 18,208 B (17.78 KiB <= 28 KiB!)
//    Guaranteed 2+ CTAs/SM, 0 B LMEM, 0 B STACK.
// =========================================================================
constexpr size_t kFa2D128PrefillSmem =
    2 * kPrefillBN * kKvStride * sizeof(__half) +
    kPrefillBN * sizeof(int64_t) +
    256 * sizeof(__half) +
    8 * sizeof(int32_t);
static_assert(kFa2D128PrefillSmem == 18208 && kFa2D128PrefillSmem <= 28 * 1024,
              "FA2 D=128 Prefill SMEM must be 18,208 B <= 28 KiB for >=2 CTAs/SM on SM75");

template <int KV_FORMAT>
__global__ void __launch_bounds__(kThreads, 2)
fa2_d128_paged_prefill_sm75_kernel(
    const __half* __restrict__ q,
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ seq_lens,
    const int32_t* __restrict__ q_cu_seqlens,
    __half* __restrict__ out,
    float* __restrict__ lse_opt,
    int32_t num_seqs,
    int32_t max_q_len,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t page_size,
    int32_t max_blocks_per_seq,
    int32_t window_left,
    int32_t is_swa_ring,
    int32_t swa_ring_cap,
    float softmax_scale) {
    __shared__ __align__(16) __half sKV[2][kPrefillBN][kKvStride];
    __shared__ __align__(16) int64_t sKvRowIdx[kPrefillBN];
    __shared__ __align__(16) __half sLut[KV_FORMAT != 0 ? 256 : 8];
    __shared__ int32_t sMeta[8];  // [0]=q_start, [1]=q_len, [2]=q_b0, [3]=seq_kv, [4]=kv_seq_start, [5]=active

    const int tid = static_cast<int>(threadIdx.x);
    const int wp = tid >> 5;
    const int lane = tid & 31;
    const int gq = lane >> 2;  // 0..7
    const int tq = lane & 3;   // 0..3
    const int j = lane >> 3;   // 0..3
    const int i = lane & 7;    // 0..7

    const int q_head = static_cast<int>(blockIdx.x);
    const int seq_id = static_cast<int>(blockIdx.z);
    if (q_head >= num_q_heads || seq_id >= num_seqs) {
        return;
    }
    const int group_size = num_q_heads / num_kv_heads;
    const int kv_head = q_head / group_size;

    if (tid == 0) {
        int32_t q_start = 0;
        int32_t q_len = 0;
        if (q_cu_seqlens != nullptr) {
            q_start = q_cu_seqlens[seq_id];
            q_len = q_cu_seqlens[seq_id + 1] - q_start;
        } else {
            q_len = max_q_len;
            q_start = seq_id * max_q_len;
        }
        const int32_t nqb = (q_len > 0) ? ((q_len + kPrefillBM - 1) / kPrefillBM) : 0;
        // Reverse LPT scheduling: longest causal rows launch first to avoid tail wave bubbles.
        const int32_t tile_idx = static_cast<int32_t>(blockIdx.y);
        int32_t active = 0;
        int32_t q_b0 = 0;
        if (tile_idx < nqb) {
            const int32_t qb_lpt = nqb - 1 - tile_idx;
            q_b0 = qb_lpt * kPrefillBM;
            active = (q_b0 < q_len) ? 1 : 0;
        }
        int32_t seq_kv = (seq_lens != nullptr) ? seq_lens[seq_id] : q_len;
        if (seq_kv < 0) {
            seq_kv = 0;
        }
        const int32_t kv_seq_start =
            (is_swa_ring == 0 && block_table == nullptr) ? q_start : 0;
        sMeta[0] = q_start;
        sMeta[1] = q_len;
        sMeta[2] = q_b0;
        sMeta[3] = seq_kv;
        sMeta[4] = kv_seq_start;
        sMeta[5] = active;
    }

    if constexpr (KV_FORMAT != 0) {
#pragma unroll
        for (int idx = tid; idx < 256; idx += kThreads) {
            sLut[idx] = e4m3fn_to_half(static_cast<uint32_t>(idx));
        }
    }
    __syncthreads();

    if (sMeta[5] == 0) {
        return;
    }

    const int q_start = sMeta[0];
    const int q_len = sMeta[1];
    const int q_b0 = sMeta[2];
    const int seq_kv = sMeta[3];
    const int kv_seq_start = sMeta[4];
    const int q_rows_valid = min(kPrefillBM, q_len - q_b0);

    // Prologue: load Q[64, 128] into sKV[0..1][32][136] (half-warp per row: 8 rows/step x 8 steps).
    {
        const int hw = tid >> 4;   // 0..7
        const int l16 = tid & 15;  // 0..15 -> d = l16 * 8
        const int d0 = l16 * 8;
        const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
        for (int step = 0; step < 8; ++step) {
            const int r = step * 8 + hw;
            uint4 val = zero4;
            if (r < q_rows_valid) {
                const int64_t q_tok = static_cast<int64_t>(q_start + q_b0 + r);
                const __half* src = q + (q_tok * num_q_heads + q_head) * kHeadDim + d0;
                val = __ldg(reinterpret_cast<const uint4*>(src));
            }
            *reinterpret_cast<uint4*>(&sKV[r >> 5][r & 31][d0]) = val;
        }
    }
    __syncthreads();

    // Load warp's 16 x 128 Q tile permanently into q_frag[8][4] registers.
    uint32_t q_frag[8][4];
    const int q_half = wp >> 1;
    const int q_row_off = (wp & 1) * 16;
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        ldsm_x4(q_frag[ks][0], q_frag[ks][1], q_frag[ks][2], q_frag[ks][3],
                &sKV[q_half][q_row_off + i + (j & 1) * 8][ks * 16 + (j >> 1) * 8]);
    }
    __syncthreads();

    // Initialize O[16, 128] FP32 accumulators (64 regs/thread) and online softmax state.
    float o_acc[16][4];
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            o_acc[nt][e] = 0.0f;
        }
    }
    float m_val[2] = {-CUDART_INF_F, -CUDART_INF_F};
    float l_val[2] = {0.0f, 0.0f};

    // Causal & SWA bounds for this 64-row Q block.
    const float score_scale = softmax_scale * kLog2E;
    const int q_pos_offset = seq_kv - q_len;
    const int q_pos_min = q_pos_offset + q_b0;
    const int q_pos_max = q_pos_offset + q_b0 + q_rows_valid - 1;
    const int ring_floor =
        (is_swa_ring != 0 && swa_ring_cap > 0) ? max(0, seq_kv - swa_ring_cap) : 0;

    int block_kv_max_excl = min(seq_kv, max(0, q_pos_max + 1));
    int block_kv_min = (window_left >= 0) ? max(0, q_pos_min - window_left) : 0;
    block_kv_min = max(block_kv_min, ring_floor);
    if (block_kv_min > block_kv_max_excl) {
        block_kv_min = block_kv_max_excl;
    }

    const int row0_local = wp * 16 + gq;
    const int row1_local = row0_local + 8;
    const int row0_q_pos = q_pos_offset + q_b0 + row0_local;
    const int row1_q_pos = q_pos_offset + q_b0 + row1_local;
    const int row0_kv_hi = min(seq_kv, max(0, row0_q_pos + 1));
    const int row1_kv_hi = min(seq_kv, max(0, row1_q_pos + 1));
    const int row0_kv_lo =
        max(ring_floor, (window_left >= 0) ? max(0, row0_q_pos - window_left) : 0);
    const int row1_kv_lo =
        max(ring_floor, (window_left >= 0) ? max(0, row1_q_pos - window_left) : 0);

    // Main KV-tile loop (BN=32): dual sKV[0](K) / sKV[1](V) shared across all 4 warps!
    for (int kv_base = block_kv_min; kv_base < block_kv_max_excl; kv_base += kPrefillBN) {
        const int tile_len = min(kPrefillBN, block_kv_max_excl - kv_base);

        resolve_kv_tile<kPrefillBN>(
            sKvRowIdx, kv_base, tile_len, seq_id, kv_seq_start, kv_head, num_kv_heads,
            is_swa_ring, swa_ring_cap, page_size, max_blocks_per_seq, block_table, tid);
        __syncthreads();

        load_kv_tile_d128<KV_FORMAT, kPrefillBN>(k_cache, sLut, sKvRowIdx, sKV[0], tid);
        load_kv_tile_d128<KV_FORMAT, kPrefillBN>(v_cache, sLut, sKvRowIdx, sKV[1], tid);
        __syncthreads();

        fa2_d128_q16_kv32_tile_step(
            sKV, sKvRowIdx, q_frag, o_acc, m_val, l_val,
            kv_base, tile_len, q_rows_valid, row0_local, row1_local,
            row0_kv_lo, row0_kv_hi, row1_kv_lo, row1_kv_hi, score_scale, tq, j, i);
        __syncthreads();
    }

    // Epilogue: optional natural-log FP32 LSE export + coalesced FP16 O store via sKV.
    const float inv_l0 = (l_val[0] > 0.0f) ? ptx_rcp_f32(l_val[0]) : 0.0f;
    const float inv_l1 = (l_val[1] > 0.0f) ? ptx_rcp_f32(l_val[1]) : 0.0f;

    if (lse_opt != nullptr && tq == 0) {
        if (row0_local < q_rows_valid) {
            const float lse0 = (l_val[0] > 0.0f)
                                   ? ((m_val[0] + ptx_log2_f32(l_val[0])) * kLn2)
                                   : -CUDART_INF_F;
            lse_opt[static_cast<int64_t>(q_start + q_b0 + row0_local) * num_q_heads + q_head] =
                lse0;
        }
        if (row1_local < q_rows_valid) {
            const float lse1 = (l_val[1] > 0.0f)
                                   ? ((m_val[1] + ptx_log2_f32(l_val[1])) * kLn2)
                                   : -CUDART_INF_F;
            lse_opt[static_cast<int64_t>(q_start + q_b0 + row1_local) * num_q_heads + q_head] =
                lse1;
        }
    }

#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        const int d_loc = nt * 8 + tq * 2;
        *reinterpret_cast<__half2*>(&sKV[q_half][q_row_off + gq][d_loc]) =
            __floats2half2_rn(o_acc[nt][0] * inv_l0, o_acc[nt][1] * inv_l0);
        *reinterpret_cast<__half2*>(&sKV[q_half][q_row_off + gq + 8][d_loc]) =
            __floats2half2_rn(o_acc[nt][2] * inv_l1, o_acc[nt][3] * inv_l1);
    }
    __syncthreads();

    {
        const int hw = tid >> 4;
        const int l16 = tid & 15;
        const int d0 = l16 * 8;
#pragma unroll
        for (int step = 0; step < 8; ++step) {
            const int r = step * 8 + hw;
            if (r < q_rows_valid) {
                const int64_t q_tok = static_cast<int64_t>(q_start + q_b0 + r);
                __half* dst = out + (q_tok * num_q_heads + q_head) * kHeadDim + d0;
                *reinterpret_cast<uint4*>(dst) =
                    *reinterpret_cast<const uint4*>(&sKV[r >> 5][r & 31][d0]);
            }
        }
    }
}

// =========================================================================
// 2. SM75 Tensor-Core Split-KV Decode & Multi-Token Causal Verify (D=128)
//    - Case 1 (total_q_rows <= 16): 4 warps split BN=64 KV tokens via m16n8k8
//        SMEM: sQ[16][136] (4,352 B) + sKV[64][136] (17,408 B)
//            + sKvRowIdx[64] (512 B) + sLut[256] (512 B)
//            + sWarpM[4][16] (256 B) + sWarpL[4][16] (256 B) = 23,296 B (22.75 KiB <= 28 KiB!)
//        Final 4-warp O merge reuses sKV in 2 chunks of 64 dims (16,384 B <= 17,408 B).
//    - Case 2 (total_q_rows > 16): BM=64 Q rows x BN=32 dual-buffered K/V via m16n8k8
//        SMEM: sKV[2][32][136] (17,408 B) + sKvRowIdx[32] (256 B)
//            + sLut[256] (512 B) = 18,176 B (17.75 KiB <= 28 KiB!)
//    Both kernels strictly 0 B LMEM + 0 B STACK, 100% CUDA Graph safe.
// =========================================================================
constexpr size_t kFa2D128TcDecodeQ16Smem =
    16 * kKvStride * sizeof(__half) +
    kDecodeQ16BN * kKvStride * sizeof(__half) +
    kDecodeQ16BN * sizeof(int64_t) +
    256 * sizeof(__half) +
    2 * 4 * 16 * sizeof(float);
static_assert(kFa2D128TcDecodeQ16Smem == 23296 && kFa2D128TcDecodeQ16Smem <= 28 * 1024,
              "FA2 D=128 TC Decode Q16 SMEM must be 23,296 B <= 28 KiB");
static_assert(4 * 16 * 64 * sizeof(float) <= kDecodeQ16BN * kKvStride * sizeof(__half),
              "4-warp 64-dim merge buffer (16,384 B) must fit inside sKV (17,408 B)");

constexpr size_t kFa2D128TcVerifyQ64Smem =
    2 * kDecodeQ64BN * kKvStride * sizeof(__half) +
    kDecodeQ64BN * sizeof(int64_t) +
    256 * sizeof(__half);
static_assert(kFa2D128TcVerifyQ64Smem == 18176 && kFa2D128TcVerifyQ64Smem <= 28 * 1024,
              "FA2 D=128 TC Verify Q64 SMEM must be 18,176 B <= 28 KiB");

__device__ __forceinline__ int64_t decode_flat_q_head(
    int seq_id, int kv_head, int q_idx, int group_size, int eff_verify_m, int num_q_heads) {
    const int tok_idx = q_idx / group_size;
    const int q_head = kv_head * group_size + (q_idx - tok_idx * group_size);
    return (static_cast<int64_t>(seq_id) * eff_verify_m + tok_idx) * num_q_heads + q_head;
}

__device__ __forceinline__ float merge_4warp_scale(
    float (*sWarpM)[16], float (*sWarpL)[16],
    int r_row, int my_wp, float& out_m_tot, float& out_l_tot) {
    const float m0 = sWarpM[0][r_row], m1 = sWarpM[1][r_row];
    const float m2 = sWarpM[2][r_row], m3 = sWarpM[3][r_row];
    const float mt = fmaxf(fmaxf(m0, m1), fmaxf(m2, m3));
    const bool any = (mt > kNegInfThresh);
    const float a0 = (any && m0 > kNegInfThresh) ? ptx_exp2_f32(m0 - mt) : 0.0f;
    const float a1 = (any && m1 > kNegInfThresh) ? ptx_exp2_f32(m1 - mt) : 0.0f;
    const float a2 = (any && m2 > kNegInfThresh) ? ptx_exp2_f32(m2 - mt) : 0.0f;
    const float a3 = (any && m3 > kNegInfThresh) ? ptx_exp2_f32(m3 - mt) : 0.0f;
    const float lt = fmaf(sWarpL[0][r_row], a0,
                     fmaf(sWarpL[1][r_row], a1,
                     fmaf(sWarpL[2][r_row], a2, sWarpL[3][r_row] * a3)));
    out_m_tot = mt;
    out_l_tot = lt;
    const float my_a = (my_wp == 0) ? a0 : ((my_wp == 1) ? a1 : ((my_wp == 2) ? a2 : a3));
    return (lt > 0.0f) ? (my_a * ptx_rcp_f32(lt)) : 0.0f;
}

template <bool SPLIT_MODE, int DIM_OFF>
__device__ __forceinline__ void q16_merge_write_chunk(
    float* sMerge, const float (&o_acc)[16][4], float w_sc0, float w_sc1,
    __half* __restrict__ out_fp16, float* __restrict__ partial_o,
    int seq_id, int kv_head, int split_id, int num_q_heads, int group_size,
    int eff_verify_m, int eff_splits, int total_q_rows, int tid, int wp, int gq, int tq) {
    constexpr int kNtBase = DIM_OFF / 8;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int c = k * 8 + tq * 2;
        *reinterpret_cast<float2*>(&sMerge[(wp * 16 + gq) * 64 + c]) =
            make_float2(o_acc[kNtBase + k][0] * w_sc0, o_acc[kNtBase + k][1] * w_sc0);
        *reinterpret_cast<float2*>(&sMerge[(wp * 16 + gq + 8) * 64 + c]) =
            make_float2(o_acc[kNtBase + k][2] * w_sc1, o_acc[kNtBase + k][3] * w_sc1);
    }
    __syncthreads();
    const int row_grp = tid >> 6, d_loc = tid & 63;
    for (int r = row_grp; r < total_q_rows; r += 2) {
        const float val = sMerge[(0 * 16 + r) * 64 + d_loc] + sMerge[(1 * 16 + r) * 64 + d_loc] +
                          sMerge[(2 * 16 + r) * 64 + d_loc] + sMerge[(3 * 16 + r) * 64 + d_loc];
        const int64_t fqh = decode_flat_q_head(seq_id, kv_head, r, group_size, eff_verify_m, num_q_heads);
        if constexpr (SPLIT_MODE) {
            partial_o[(fqh * eff_splits + split_id) * kHeadDim + DIM_OFF + d_loc] = val;
        } else {
            out_fp16[fqh * kHeadDim + DIM_OFF + d_loc] = __float2half_rn(val);
        }
    }
    __syncthreads();
}

// Case 1: total_q_rows = eff_verify_m * group_size <= 16 (e.g. TP4/TP2 Plain Decode & M=2 Verify).
template <int KV_FORMAT, bool SPLIT_MODE>
__global__ void __launch_bounds__(kThreads, 2)
fa2_d128_tc_decode_q16_sm75_kernel(
    const __half* __restrict__ q, const void* __restrict__ k_cache, const void* __restrict__ v_cache,
    const int32_t* __restrict__ block_table, const int32_t* __restrict__ seq_lens,
    __half* __restrict__ out_fp16, float* __restrict__ lse_opt,
    float* __restrict__ partial_o, float* __restrict__ partial_lse,
    int32_t num_seqs, int32_t num_q_heads, int32_t num_kv_heads, int32_t group_size,
    int32_t eff_verify_m, int32_t page_size, int32_t max_blocks_per_seq,
    int32_t window_left, int32_t is_swa_ring, int32_t swa_ring_cap,
    float softmax_scale, int32_t eff_splits) {
    __shared__ __align__(16) __half sQ[16][kKvStride];
    __shared__ __align__(16) __half sKV[kDecodeQ16BN][kKvStride];
    __shared__ __align__(16) int64_t sKvRowIdx[kDecodeQ16BN];
    __shared__ __align__(16) __half sLut[KV_FORMAT != 0 ? 256 : 8];
    __shared__ float sWarpM[4][16];
    __shared__ float sWarpL[4][16];

    const int seq_id = static_cast<int>(blockIdx.x);
    const int kv_head = static_cast<int>(blockIdx.y);
    const int split_id = static_cast<int>(blockIdx.z);
    if (seq_id >= num_seqs || kv_head >= num_kv_heads) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int wp = tid >> 5, lane = tid & 31, gq = lane >> 2, tq = lane & 3, j = lane >> 3, i = lane & 7;
    const int total_q_rows = eff_verify_m * group_size;

    const int seq_kv = max(0, seq_lens[seq_id]);
    const int ring_floor = (is_swa_ring != 0 && swa_ring_cap > 0) ? max(0, seq_kv - swa_ring_cap) : 0;
    const int cta_kv_hi = seq_kv;
    int cta_kv_lo = max(ring_floor, (window_left >= 0) ? max(0, seq_kv - eff_verify_m - window_left) : 0);
    if (cta_kv_lo > cta_kv_hi) cta_kv_lo = cta_kv_hi;
    const int total_kv = cta_kv_hi - cta_kv_lo;

    int split_start = cta_kv_lo, split_end = cta_kv_hi;
    if constexpr (SPLIT_MODE) {
        const int num_tiles = (total_kv + kDecodeQ16BN - 1) / kDecodeQ16BN;
        const int active_splits = (total_kv > 0) ? min(eff_splits, num_tiles) : 0;
        if (split_id >= active_splits) {
            if (tid < total_q_rows) {
                const int64_t fqh = decode_flat_q_head(seq_id, kv_head, tid, group_size, eff_verify_m, num_q_heads);
                partial_lse[fqh * eff_splits + split_id] = -CUDART_INF_F;
            }
            return;
        }
        const int t_base = num_tiles / active_splits;
        const int t_rem = num_tiles - t_base * active_splits;
        const int t_start = split_id * t_base + min(split_id, t_rem);
        const int t_end = t_start + t_base + (split_id < t_rem ? 1 : 0);
        split_start = cta_kv_lo + t_start * kDecodeQ16BN;
        split_end = min(cta_kv_hi, cta_kv_lo + t_end * kDecodeQ16BN);
    }

    if constexpr (KV_FORMAT != 0) {
#pragma unroll
        for (int idx = tid; idx < 256; idx += kThreads) sLut[idx] = e4m3fn_to_half(static_cast<uint32_t>(idx));
    }

    // Load <= 16 Q rows once into sQ[16][136] (coalesced uint4).
    {
        const int hw = tid >> 4, d0 = (tid & 15) * 8;
        const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
        for (int step = 0; step < 2; ++step) {
            const int r = step * 8 + hw;
            uint4 val = zero4;
            if (r < total_q_rows) {
                const int64_t fqh = decode_flat_q_head(seq_id, kv_head, r, group_size, eff_verify_m, num_q_heads);
                val = __ldg(reinterpret_cast<const uint4*>(q + fqh * kHeadDim + d0));
            }
            *reinterpret_cast<uint4*>(&sQ[r][d0]) = val;
        }
    }

    if (split_start < split_end) {
        resolve_kv_tile<kDecodeQ16BN>(
            sKvRowIdx, split_start, min(kDecodeQ16BN, split_end - split_start),
            seq_id, 0, kv_head, num_kv_heads, is_swa_ring, swa_ring_cap,
            page_size, max_blocks_per_seq, block_table, tid);
    }
    __syncthreads();

    const int row0_q_pos = seq_kv - eff_verify_m + ((gq < total_q_rows) ? (gq / group_size) : 0);
    const int row1_q_pos = seq_kv - eff_verify_m + ((gq + 8 < total_q_rows) ? ((gq + 8) / group_size) : 0);
    const int row0_kv_hi = min(seq_kv, max(0, row0_q_pos + 1));
    const int row1_kv_hi = min(seq_kv, max(0, row1_q_pos + 1));
    const int row0_kv_lo = max(ring_floor, (window_left >= 0) ? max(0, row0_q_pos - window_left) : 0);
    const int row1_kv_lo = max(ring_floor, (window_left >= 0) ? max(0, row1_q_pos - window_left) : 0);

    float o_acc[16][4];
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        o_acc[nt][0] = o_acc[nt][1] = o_acc[nt][2] = o_acc[nt][3] = 0.0f;
    }
    float m_val[2] = {-CUDART_INF_F, -CUDART_INF_F};
    float l_val[2] = {0.0f, 0.0f};
    const float score_scale = softmax_scale * kLog2E;

    // Main KV-tile loop: BN=64 (16 KV tokens/warp), 100% SM75 m16n8k8 Tensor Cores!
    for (int kv_base = split_start; kv_base < split_end; kv_base += kDecodeQ16BN) {
        const int tile_len = min(kDecodeQ16BN, split_end - kv_base);

        load_kv_tile_d128<KV_FORMAT, kDecodeQ16BN>(k_cache, sLut, sKvRowIdx, sKV, tid);
        __syncthreads();

        float s_acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            uint32_t qa0, qa1, qa2, qa3, kb0, kb1, kb2, kb3;
            ldsm_x4(qa0, qa1, qa2, qa3, &sQ[i + (j & 1) * 8][ks * 16 + (j >> 1) * 8]);
            ldsm_x4(kb0, kb1, kb2, kb3, &sKV[wp * 16 + (j >> 1) * 8 + i][ks * 16 + (j & 1) * 8]);
            mma1688_f16(s_acc[0], qa0, qa1, kb0);
            mma1688_f16(s_acc[1], qa0, qa1, kb2);
            mma1688_f16(s_acc[0], qa2, qa3, kb1);
            mma1688_f16(s_acc[1], qa2, qa3, kb3);
        }

        uint32_t p_frag[2][2];
#pragma unroll
        for (int half_ = 0; half_ < 2; ++half_) {
            const int r_local = gq + half_ * 8;
            const int kv_lo = (half_ == 0) ? row0_kv_lo : row1_kv_lo;
            const int kv_hi = (half_ == 0) ? row0_kv_hi : row1_kv_hi;
            const bool row_valid = (r_local < total_q_rows);

            float rmax = -CUDART_INF_F;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int c_w = wp * 16 + nt * 8 + tq * 2;
                const int kv0 = kv_base + c_w, kv1 = kv0 + 1;
                const bool v0 = row_valid && (c_w < tile_len) && (sKvRowIdx[c_w] >= 0) && (kv0 >= kv_lo) && (kv0 < kv_hi);
                const bool v1 = row_valid && (c_w + 1 < tile_len) && (sKvRowIdx[c_w + 1] >= 0) && (kv1 >= kv_lo) && (kv1 < kv_hi);
                const float s0 = v0 ? (s_acc[nt][half_ * 2 + 0] * score_scale) : -CUDART_INF_F;
                const float s1 = v1 ? (s_acc[nt][half_ * 2 + 1] * score_scale) : -CUDART_INF_F;
                s_acc[nt][half_ * 2 + 0] = s0;
                s_acc[nt][half_ * 2 + 1] = s1;
                rmax = fmaxf(rmax, fmaxf(s0, s1));
            }
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 1));
            rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, 2));

            const float new_max = fmaxf(m_val[half_], rmax);
            const bool has_prev = (m_val[half_] > kNegInfThresh), has_any = (new_max > kNegInfThresh);
            const float alpha = (has_prev && has_any) ? ptx_exp2_f32(m_val[half_] - new_max) : 0.0f;

            float rsum = 0.0f;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const float s0 = s_acc[nt][half_ * 2 + 0], s1 = s_acc[nt][half_ * 2 + 1];
                const float p0 = (has_any && s0 > kNegInfThresh) ? ptx_exp2_f32(s0 - new_max) : 0.0f;
                const float p1 = (has_any && s1 > kNegInfThresh) ? ptx_exp2_f32(s1 - new_max) : 0.0f;
                rsum += p0 + p1;
                p_frag[nt][half_] = half2_to_u32(__floats2half2_rn(p0, p1));
            }
            rsum += __shfl_xor_sync(0xffffffffu, rsum, 1);
            rsum += __shfl_xor_sync(0xffffffffu, rsum, 2);

            l_val[half_] = fmaf(l_val[half_], alpha, rsum);
            m_val[half_] = new_max;
#pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                o_acc[nt][half_ * 2 + 0] *= alpha;
                o_acc[nt][half_ * 2 + 1] *= alpha;
            }
        }
        __syncthreads();

        load_kv_tile_d128<KV_FORMAT, kDecodeQ16BN>(v_cache, sLut, sKvRowIdx, sKV, tid);
        __syncthreads();

        {
            const uint32_t a0 = p_frag[0][0], a1 = p_frag[0][1], a2 = p_frag[1][0], a3 = p_frag[1][1];
#pragma unroll
            for (int np = 0; np < 8; ++np) {
                uint32_t b0, b1, b2, b3;
                ldsm_x4_t(b0, b1, b2, b3, &sKV[wp * 16 + (j & 1) * 8 + i][np * 16 + (j >> 1) * 8]);
                mma1688_f16(o_acc[np * 2 + 0], a0, a1, b0);
                mma1688_f16(o_acc[np * 2 + 1], a0, a1, b2);
                mma1688_f16(o_acc[np * 2 + 0], a2, a3, b1);
                mma1688_f16(o_acc[np * 2 + 1], a2, a3, b3);
            }
        }

        const int next_kv = kv_base + kDecodeQ16BN;
        if (next_kv < split_end) {
            resolve_kv_tile<kDecodeQ16BN>(
                sKvRowIdx, next_kv, min(kDecodeQ16BN, split_end - next_kv),
                seq_id, 0, kv_head, num_kv_heads, is_swa_ring, swa_ring_cap,
                page_size, max_blocks_per_seq, block_table, tid);
        }
        __syncthreads();
    }

    // Final 4-warp online-softmax merge (runs ONCE per split, reuses sKV in 2x64-dim chunks!).
    if (tq == 0) {
        sWarpM[wp][gq] = m_val[0]; sWarpM[wp][gq + 8] = m_val[1];
        sWarpL[wp][gq] = l_val[0]; sWarpL[wp][gq + 8] = l_val[1];
    }
    __syncthreads();

    float mt0, lt0, mt1, lt1;
    const float w_sc0 = merge_4warp_scale(sWarpM, sWarpL, gq, wp, mt0, lt0);
    const float w_sc1 = merge_4warp_scale(sWarpM, sWarpL, gq + 8, wp, mt1, lt1);
    float* sMerge = reinterpret_cast<float*>(&sKV[0][0]);

    q16_merge_write_chunk<SPLIT_MODE, 0>(
        sMerge, o_acc, w_sc0, w_sc1, out_fp16, partial_o, seq_id, kv_head, split_id,
        num_q_heads, group_size, eff_verify_m, eff_splits, total_q_rows, tid, wp, gq, tq);
    q16_merge_write_chunk<SPLIT_MODE, 64>(
        sMerge, o_acc, w_sc0, w_sc1, out_fp16, partial_o, seq_id, kv_head, split_id,
        num_q_heads, group_size, eff_verify_m, eff_splits, total_q_rows, tid, wp, gq, tq);

    if (wp == 0 && tq == 0) {
#pragma unroll
        for (int half_ = 0; half_ < 2; ++half_) {
            const int r_row = gq + half_ * 8;
            if (r_row < total_q_rows) {
                const int64_t fqh = decode_flat_q_head(seq_id, kv_head, r_row, group_size, eff_verify_m, num_q_heads);
                const float mt = (half_ == 0) ? mt0 : mt1, lt = (half_ == 0) ? lt0 : lt1;
                const float lse = (lt > 0.0f) ? ((mt + ptx_log2_f32(lt)) * kLn2) : -CUDART_INF_F;
                if constexpr (SPLIT_MODE) {
                    partial_lse[fqh * eff_splits + split_id] = lse;
                } else if (lse_opt != nullptr) {
                    lse_opt[fqh] = lse;
                }
            }
        }
    }
}

// Case 2: total_q_rows = eff_verify_m * group_size > 16 (DFlash-2 Verify M=3..16 -> 1 KV read / 64 Q rows!).
template <int KV_FORMAT, bool SPLIT_MODE>
__global__ void __launch_bounds__(kThreads, 2)
fa2_d128_tc_verify_q64_sm75_kernel(
    const __half* __restrict__ q, const void* __restrict__ k_cache, const void* __restrict__ v_cache,
    const int32_t* __restrict__ block_table, const int32_t* __restrict__ seq_lens,
    __half* __restrict__ out_fp16, float* __restrict__ lse_opt,
    float* __restrict__ partial_o, float* __restrict__ partial_lse,
    int32_t num_seqs, int32_t num_q_heads, int32_t num_kv_heads, int32_t group_size,
    int32_t q_blocks, int32_t eff_verify_m, int32_t page_size, int32_t max_blocks_per_seq,
    int32_t window_left, int32_t is_swa_ring, int32_t swa_ring_cap,
    float softmax_scale, int32_t eff_splits) {
    __shared__ __align__(16) __half sKV[2][kDecodeQ64BN][kKvStride];
    __shared__ __align__(16) int64_t sKvRowIdx[kDecodeQ64BN];
    __shared__ __align__(16) __half sLut[KV_FORMAT != 0 ? 256 : 8];

    const int seq_id = static_cast<int>(blockIdx.x);
    const int kv_q_idx = static_cast<int>(blockIdx.y);
    const int split_id = static_cast<int>(blockIdx.z);
    if (seq_id >= num_seqs) return;
    const int kv_head = kv_q_idx / q_blocks, q_blk = kv_q_idx - kv_head * q_blocks;
    if (kv_head >= num_kv_heads) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int wp = tid >> 5, lane = tid & 31, gq = lane >> 2, tq = lane & 3, j = lane >> 3, i = lane & 7;
    const int total_q_rows = eff_verify_m * group_size;
    const int q_row_base = q_blk * kDecodeQ64BM;
    const int q_rows_valid = min(kDecodeQ64BM, total_q_rows - q_row_base);
    if (q_rows_valid <= 0) return;

    const int seq_kv = max(0, seq_lens[seq_id]);
    const int ring_floor = (is_swa_ring != 0 && swa_ring_cap > 0) ? max(0, seq_kv - swa_ring_cap) : 0;
    const int cta_q_pos_min = seq_kv - eff_verify_m + (q_row_base / group_size);
    const int cta_q_pos_max = seq_kv - eff_verify_m + ((q_row_base + q_rows_valid - 1) / group_size);
    const int cta_kv_hi = min(seq_kv, max(0, cta_q_pos_max + 1));
    int cta_kv_lo = max(ring_floor, (window_left >= 0) ? max(0, cta_q_pos_min - window_left) : 0);
    if (cta_kv_lo > cta_kv_hi) cta_kv_lo = cta_kv_hi;
    const int total_kv = cta_kv_hi - cta_kv_lo;

    int split_start = cta_kv_lo, split_end = cta_kv_hi;
    if constexpr (SPLIT_MODE) {
        const int num_tiles = (total_kv + kDecodeQ64BN - 1) / kDecodeQ64BN;
        const int active_splits = (total_kv > 0) ? min(eff_splits, num_tiles) : 0;
        if (split_id >= active_splits) {
            if (tid < q_rows_valid) {
                const int64_t fqh = decode_flat_q_head(seq_id, kv_head, q_row_base + tid, group_size, eff_verify_m, num_q_heads);
                partial_lse[fqh * eff_splits + split_id] = -CUDART_INF_F;
            }
            return;
        }
        const int t_base = num_tiles / active_splits;
        const int t_rem = num_tiles - t_base * active_splits;
        const int t_start = split_id * t_base + min(split_id, t_rem);
        const int t_end = t_start + t_base + (split_id < t_rem ? 1 : 0);
        split_start = cta_kv_lo + t_start * kDecodeQ64BN;
        split_end = min(cta_kv_hi, cta_kv_lo + t_end * kDecodeQ64BN);
    }

    if constexpr (KV_FORMAT != 0) {
#pragma unroll
        for (int idx = tid; idx < 256; idx += kThreads) sLut[idx] = e4m3fn_to_half(static_cast<uint32_t>(idx));
    }

    // Prologue: load Q[64, 128] into sKV[0..1][32][136], then permanently into q_frag[8][4].
    {
        const int hw = tid >> 4, d0 = (tid & 15) * 8;
        const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
        for (int step = 0; step < 8; ++step) {
            const int r = step * 8 + hw;
            uint4 val = zero4;
            if (r < q_rows_valid) {
                const int64_t fqh = decode_flat_q_head(seq_id, kv_head, q_row_base + r, group_size, eff_verify_m, num_q_heads);
                val = __ldg(reinterpret_cast<const uint4*>(q + fqh * kHeadDim + d0));
            }
            *reinterpret_cast<uint4*>(&sKV[r >> 5][r & 31][d0]) = val;
        }
    }
    __syncthreads();

    uint32_t q_frag[8][4];
    const int q_half = wp >> 1, q_row_off = (wp & 1) * 16;
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        ldsm_x4(q_frag[ks][0], q_frag[ks][1], q_frag[ks][2], q_frag[ks][3],
                &sKV[q_half][q_row_off + i + (j & 1) * 8][ks * 16 + (j >> 1) * 8]);
    }
    __syncthreads();

    float o_acc[16][4];
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        o_acc[nt][0] = o_acc[nt][1] = o_acc[nt][2] = o_acc[nt][3] = 0.0f;
    }
    float m_val[2] = {-CUDART_INF_F, -CUDART_INF_F};
    float l_val[2] = {0.0f, 0.0f};
    const float score_scale = softmax_scale * kLog2E;

    const int row0_local = wp * 16 + gq, row1_local = row0_local + 8;
    const int tok0 = (row0_local < q_rows_valid) ? ((q_row_base + row0_local) / group_size) : 0;
    const int tok1 = (row1_local < q_rows_valid) ? ((q_row_base + row1_local) / group_size) : 0;
    const int row0_q_pos = seq_kv - eff_verify_m + tok0, row1_q_pos = seq_kv - eff_verify_m + tok1;
    const int row0_kv_hi = min(seq_kv, max(0, row0_q_pos + 1));
    const int row1_kv_hi = min(seq_kv, max(0, row1_q_pos + 1));
    const int row0_kv_lo = max(ring_floor, (window_left >= 0) ? max(0, row0_q_pos - window_left) : 0);
    const int row1_kv_lo = max(ring_floor, (window_left >= 0) ? max(0, row1_q_pos - window_left) : 0);

    // Main KV-tile loop: BN=32 dual-buffered K & V shared across all 64 Q rows!
    for (int kv_base = split_start; kv_base < split_end; kv_base += kDecodeQ64BN) {
        const int tile_len = min(kDecodeQ64BN, split_end - kv_base);
        resolve_kv_tile<kDecodeQ64BN>(
            sKvRowIdx, kv_base, tile_len, seq_id, 0, kv_head, num_kv_heads,
            is_swa_ring, swa_ring_cap, page_size, max_blocks_per_seq, block_table, tid);
        __syncthreads();

        load_kv_tile_d128<KV_FORMAT, kDecodeQ64BN>(k_cache, sLut, sKvRowIdx, sKV[0], tid);
        load_kv_tile_d128<KV_FORMAT, kDecodeQ64BN>(v_cache, sLut, sKvRowIdx, sKV[1], tid);
        __syncthreads();

        fa2_d128_q16_kv32_tile_step(
            sKV, sKvRowIdx, q_frag, o_acc, m_val, l_val, kv_base, tile_len, q_rows_valid,
            row0_local, row1_local, row0_kv_lo, row0_kv_hi, row1_kv_lo, row1_kv_hi,
            score_scale, tq, j, i);
        __syncthreads();
    }

    const float inv_l0 = (l_val[0] > 0.0f) ? ptx_rcp_f32(l_val[0]) : 0.0f;
    const float inv_l1 = (l_val[1] > 0.0f) ? ptx_rcp_f32(l_val[1]) : 0.0f;

    if constexpr (SPLIT_MODE) {
#pragma unroll
        for (int half_ = 0; half_ < 2; ++half_) {
            const int r_loc = (half_ == 0) ? row0_local : row1_local;
            if (r_loc < q_rows_valid) {
                const int64_t fqh = decode_flat_q_head(seq_id, kv_head, q_row_base + r_loc, group_size, eff_verify_m, num_q_heads);
                const int64_t slot = fqh * eff_splits + split_id;
                const float inv_l = (half_ == 0) ? inv_l0 : inv_l1;
#pragma unroll
                for (int nt = 0; nt < 16; ++nt) {
                    *reinterpret_cast<float2*>(partial_o + slot * kHeadDim + nt * 8 + tq * 2) =
                        make_float2(o_acc[nt][half_ * 2 + 0] * inv_l, o_acc[nt][half_ * 2 + 1] * inv_l);
                }
                if (tq == 0) {
                    partial_lse[slot] = (l_val[half_] > 0.0f)
                                            ? ((m_val[half_] + ptx_log2_f32(l_val[half_])) * kLn2)
                                            : -CUDART_INF_F;
                }
            }
        }
    } else {
        if (lse_opt != nullptr && tq == 0) {
#pragma unroll
            for (int half_ = 0; half_ < 2; ++half_) {
                const int r_loc = (half_ == 0) ? row0_local : row1_local;
                if (r_loc < q_rows_valid) {
                    const int64_t fqh = decode_flat_q_head(seq_id, kv_head, q_row_base + r_loc, group_size, eff_verify_m, num_q_heads);
                    lse_opt[fqh] = (l_val[half_] > 0.0f)
                                       ? ((m_val[half_] + ptx_log2_f32(l_val[half_])) * kLn2)
                                       : -CUDART_INF_F;
                }
            }
        }
#pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            const int d_loc = nt * 8 + tq * 2;
            *reinterpret_cast<__half2*>(&sKV[q_half][q_row_off + gq][d_loc]) =
                __floats2half2_rn(o_acc[nt][0] * inv_l0, o_acc[nt][1] * inv_l0);
            *reinterpret_cast<__half2*>(&sKV[q_half][q_row_off + gq + 8][d_loc]) =
                __floats2half2_rn(o_acc[nt][2] * inv_l1, o_acc[nt][3] * inv_l1);
        }
        __syncthreads();
        const int hw = tid >> 4, d0 = (tid & 15) * 8;
#pragma unroll
        for (int step = 0; step < 8; ++step) {
            const int r = step * 8 + hw;
            if (r < q_rows_valid) {
                const int64_t fqh = decode_flat_q_head(seq_id, kv_head, q_row_base + r, group_size, eff_verify_m, num_q_heads);
                *reinterpret_cast<uint4*>(out_fp16 + fqh * kHeadDim + d0) =
                    *reinterpret_cast<const uint4*>(&sKV[r >> 5][r & 31][d0]);
            }
        }
    }
}

// Stage 2 Split-KV Merge Kernel (128 threads = 1 thread per head_dim d in 0..127).
// Supports up to kDecodeMaxSplits=128 (56-SM 1-wave=56 / 2-wave=112). Pure inline PTX (0 B LMEM, 0 B STACK, 520 B SMEM).
__global__ void __launch_bounds__(kThreads, 4)
fa2_d128_decode_merge_sm75_kernel(
    const float* __restrict__ partial_o,
    const float* __restrict__ partial_lse,
    __half* __restrict__ out_fp16,
    float* __restrict__ lse_opt,
    int32_t num_seqs,
    int32_t num_q_heads,
    int32_t eff_splits) {
    __shared__ float s_w[kDecodeMaxSplits];
    __shared__ float s_max_lse;
    __shared__ float s_denom;

    const int seq_id = static_cast<int>(blockIdx.x);
    const int q_head = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(threadIdx.x);
    if (seq_id >= num_seqs || q_head >= num_q_heads) {
        return;
    }

    const int64_t base_slot =
        (static_cast<int64_t>(seq_id) * num_q_heads + q_head) * eff_splits;

    if (d < 32) {
        const float l0 = (d < eff_splits) ? partial_lse[base_slot + d] : -CUDART_INF_F;
        const float l1 = (d + 32 < eff_splits) ? partial_lse[base_slot + d + 32] : -CUDART_INF_F;
        const float l2 = (d + 64 < eff_splits) ? partial_lse[base_slot + d + 64] : -CUDART_INF_F;
        const float l3 = (d + 96 < eff_splits) ? partial_lse[base_slot + d + 96] : -CUDART_INF_F;
        const float max_lse = warp_reduce_max(fmaxf(fmaxf(l0, l1), fmaxf(l2, l3)));
        const bool has_any = (max_lse > kNegInfThresh);
        const float w0 = (d < eff_splits && has_any && l0 > kNegInfThresh)
                             ? ptx_exp2_f32((l0 - max_lse) * kLog2E)
                             : 0.0f;
        const float w1 = (d + 32 < eff_splits && has_any && l1 > kNegInfThresh)
                             ? ptx_exp2_f32((l1 - max_lse) * kLog2E)
                             : 0.0f;
        const float w2 = (d + 64 < eff_splits && has_any && l2 > kNegInfThresh)
                             ? ptx_exp2_f32((l2 - max_lse) * kLog2E)
                             : 0.0f;
        const float w3 = (d + 96 < eff_splits && has_any && l3 > kNegInfThresh)
                             ? ptx_exp2_f32((l3 - max_lse) * kLog2E)
                             : 0.0f;
        if (d < eff_splits) s_w[d] = w0;
        if (d + 32 < eff_splits) s_w[d + 32] = w1;
        if (d + 64 < eff_splits) s_w[d + 64] = w2;
        if (d + 96 < eff_splits) s_w[d + 96] = w3;
        const float denom = warp_reduce_sum((w0 + w1) + (w2 + w3));
        if (d == 0) {
            s_max_lse = max_lse;
            s_denom = denom;
        }
    }
    __syncthreads();

    const float denom = s_denom;
    float acc = 0.0f;
    if (denom > 0.0f) {
        for (int s = 0; s < eff_splits; ++s) {
            const float w = s_w[s];
            if (w > 0.0f) {
                acc = fmaf(partial_o[(base_slot + s) * kHeadDim + d], w, acc);
            }
        }
        acc *= ptx_rcp_f32(denom);
    }

    out_fp16[(static_cast<int64_t>(seq_id) * num_q_heads + q_head) * kHeadDim + d] =
        __float2half_rn(acc);
    if (d == 0 && lse_opt != nullptr) {
        const bool has_any = (s_max_lse > kNegInfThresh) && (denom > 0.0f);
        lse_opt[static_cast<int64_t>(seq_id) * num_q_heads + q_head] =
            has_any ? (s_max_lse + ptx_log2_f32(denom) * kLn2) : -CUDART_INF_F;
    }
}

}  // namespace

extern "C" Sm75Status sm75_fa2_d128_paged_prefill_fp16(
    const void*    q,
    const void*    k_cache,
    const void*    v_cache,
    const int32_t* block_table,
    const int32_t* seq_lens,
    const int32_t* q_cu_seqlens,
    void*          out,
    float*         lse_opt,
    int32_t        num_seqs,
    int32_t        max_q_len,
    int32_t        num_q_heads,
    int32_t        num_kv_heads,
    int32_t        page_size,
    int32_t        max_blocks_per_seq,
    int32_t        window_left,
    int32_t        kv_dtype,
    int32_t        is_swa_ring,
    int32_t        swa_ring_cap,
    float          softmax_scale,
    Sm75Stream     stream) {
    if (num_seqs < 0 || max_q_len < 0 || num_q_heads <= 0 || num_kv_heads <= 0 ||
        (num_q_heads % num_kv_heads) != 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (kv_dtype != SM75_QSA_KV_FP16 &&
        kv_dtype != SM75_QSA_KV_FP8 &&
        kv_dtype != SM75_QSA_KV_NVFP4) {
        return SM75_ERR_UNSUPPORTED;
    }
    if (num_seqs == 0 || max_q_len == 0) {
        return SM75_OK;
    }
    if (q == nullptr || k_cache == nullptr || v_cache == nullptr || out == nullptr) {
        return SM75_ERR_INVALID_ARG;
    }
    if (is_swa_ring != 0) {
        if (swa_ring_cap <= 0 || max_q_len > swa_ring_cap) {
            return SM75_ERR_INVALID_ARG;
        }
    } else if (block_table != nullptr) {
        if (seq_lens == nullptr || page_size <= 0 || max_blocks_per_seq <= 0) {
            return SM75_ERR_INVALID_ARG;
        }
    }

    const float eff_scale =
        (softmax_scale > 0.0f) ? softmax_scale : (1.0f / sqrtf(static_cast<float>(kHeadDim)));
    const int32_t num_q_blocks = (max_q_len + kPrefillBM - 1) / kPrefillBM;
    const dim3 grid(static_cast<unsigned int>(num_q_heads), static_cast<unsigned int>(num_q_blocks),
                    static_cast<unsigned int>(num_seqs));
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
#define LAUNCH_PREFILL(FMT)                                                                       \
    fa2_d128_paged_prefill_sm75_kernel<FMT><<<grid, kThreads, 0, cu_stream>>>(                    \
        static_cast<const __half*>(q), k_cache, v_cache, block_table, seq_lens, q_cu_seqlens,     \
        static_cast<__half*>(out), lse_opt, num_seqs, max_q_len, num_q_heads, num_kv_heads,       \
        page_size, max_blocks_per_seq, window_left, is_swa_ring, swa_ring_cap, eff_scale)
    if (kv_dtype == SM75_QSA_KV_FP16) { LAUNCH_PREFILL(0); }
    else if (kv_dtype == SM75_QSA_KV_FP8) { LAUNCH_PREFILL(1); }
    else { LAUNCH_PREFILL(2); }
#undef LAUNCH_PREFILL
    return (cudaGetLastError() == cudaSuccess) ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_fa2_d128_decode_fp16(
    const void*    q,
    const void*    k_cache,
    const void*    v_cache,
    const int32_t* block_table,
    const int32_t* seq_lens,
    void*          out,
    float*         lse_opt,
    void*          split_scratch,
    int32_t        num_seqs,
    int32_t        num_q_heads,
    int32_t        num_kv_heads,
    int32_t        page_size,
    int32_t        max_blocks_per_seq,
    int32_t        window_left,
    int32_t        kv_dtype,
    int32_t        is_swa_ring,
    int32_t        swa_ring_cap,
    float          softmax_scale,
    int32_t        max_splits,
    Sm75Stream     stream) {
    if (num_seqs < 0 || num_q_heads <= 0 || num_kv_heads <= 0 ||
        (num_q_heads % num_kv_heads) != 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (kv_dtype != SM75_QSA_KV_FP16 &&
        kv_dtype != SM75_QSA_KV_FP8 &&
        kv_dtype != SM75_QSA_KV_NVFP4) {
        return SM75_ERR_UNSUPPORTED;
    }
    if (num_seqs == 0) {
        return SM75_OK;
    }
    if (q == nullptr || k_cache == nullptr || v_cache == nullptr ||
        seq_lens == nullptr || out == nullptr) {
        return SM75_ERR_INVALID_ARG;
    }
    const int32_t raw_splits = (max_splits > 0) ? (max_splits & 0xFF) : 1;
    const int32_t raw_verify_m = (max_splits > 0) ? ((max_splits >> 8) & 0xFF) : 0;
    if (raw_verify_m > kDecodeMaxVerifyM) {
        return SM75_ERR_INVALID_ARG;
    }
    const int32_t eff_verify_m = (raw_verify_m >= 2) ? raw_verify_m : 1;

    if (is_swa_ring != 0) {
        if (swa_ring_cap <= 0 || eff_verify_m > swa_ring_cap) {
            return SM75_ERR_INVALID_ARG;
        }
    } else if (block_table != nullptr) {
        if (page_size <= 0 || max_blocks_per_seq <= 0) {
            return SM75_ERR_INVALID_ARG;
        }
    }

    const float eff_scale =
        (softmax_scale > 0.0f) ? softmax_scale : (1.0f / sqrtf(static_cast<float>(kHeadDim)));
    const int32_t group_size = num_q_heads / num_kv_heads;
    const int32_t total_q_rows = eff_verify_m * group_size;
    int32_t eff_splits = (split_scratch != nullptr && raw_splits > 1) ? raw_splits : 1;
    if (eff_splits > kDecodeMaxSplits) {
        eff_splits = kDecodeMaxSplits;
    }

    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    const int32_t flat_tokens = num_seqs * eff_verify_m;
    const bool split_mode = (eff_splits > 1);
    float* partial_o = split_mode ? static_cast<float*>(split_scratch) : nullptr;
    float* partial_lse =
        split_mode ? (partial_o + static_cast<int64_t>(flat_tokens) * num_q_heads * eff_splits * kHeadDim)
                   : nullptr;
    __half* out_direct = split_mode ? nullptr : static_cast<__half*>(out);
    float* lse_direct = split_mode ? nullptr : lse_opt;

    if (total_q_rows <= 16) {
        const dim3 grid(
            static_cast<unsigned int>(num_seqs),
            static_cast<unsigned int>(num_kv_heads),
            static_cast<unsigned int>(eff_splits));
#define LAUNCH_TC_Q16(FMT, SPL)                                                                   \
    fa2_d128_tc_decode_q16_sm75_kernel<FMT, SPL><<<grid, kThreads, 0, cu_stream>>>(               \
        static_cast<const __half*>(q), k_cache, v_cache, block_table, seq_lens,                   \
        out_direct, lse_direct, partial_o, partial_lse,                                           \
        num_seqs, num_q_heads, num_kv_heads, group_size, eff_verify_m,                            \
        page_size, max_blocks_per_seq, window_left, is_swa_ring, swa_ring_cap,                    \
        eff_scale, eff_splits)
        if (split_mode) {
            if (kv_dtype == SM75_QSA_KV_FP16) { LAUNCH_TC_Q16(0, true); }
            else if (kv_dtype == SM75_QSA_KV_FP8) { LAUNCH_TC_Q16(1, true); }
            else { LAUNCH_TC_Q16(2, true); }
        } else {
            if (kv_dtype == SM75_QSA_KV_FP16) { LAUNCH_TC_Q16(0, false); }
            else if (kv_dtype == SM75_QSA_KV_FP8) { LAUNCH_TC_Q16(1, false); }
            else { LAUNCH_TC_Q16(2, false); }
        }
#undef LAUNCH_TC_Q16
    } else {
        const int32_t q_blocks = (total_q_rows + kDecodeQ64BM - 1) / kDecodeQ64BM;
        const dim3 grid(
            static_cast<unsigned int>(num_seqs),
            static_cast<unsigned int>(num_kv_heads * q_blocks),
            static_cast<unsigned int>(eff_splits));
#define LAUNCH_TC_Q64(FMT, SPL)                                                                   \
    fa2_d128_tc_verify_q64_sm75_kernel<FMT, SPL><<<grid, kThreads, 0, cu_stream>>>(               \
        static_cast<const __half*>(q), k_cache, v_cache, block_table, seq_lens,                   \
        out_direct, lse_direct, partial_o, partial_lse,                                           \
        num_seqs, num_q_heads, num_kv_heads, group_size, q_blocks, eff_verify_m,                  \
        page_size, max_blocks_per_seq, window_left, is_swa_ring, swa_ring_cap,                    \
        eff_scale, eff_splits)
        if (split_mode) {
            if (kv_dtype == SM75_QSA_KV_FP16) { LAUNCH_TC_Q64(0, true); }
            else if (kv_dtype == SM75_QSA_KV_FP8) { LAUNCH_TC_Q64(1, true); }
            else { LAUNCH_TC_Q64(2, true); }
        } else {
            if (kv_dtype == SM75_QSA_KV_FP16) { LAUNCH_TC_Q64(0, false); }
            else if (kv_dtype == SM75_QSA_KV_FP8) { LAUNCH_TC_Q64(1, false); }
            else { LAUNCH_TC_Q64(2, false); }
        }
#undef LAUNCH_TC_Q64
    }
    if (cudaGetLastError() != cudaSuccess) {
        return SM75_ERR_CUDA;
    }

    if (split_mode) {
        const dim3 merge_grid(
            static_cast<unsigned int>(flat_tokens),
            static_cast<unsigned int>(num_q_heads));
        fa2_d128_decode_merge_sm75_kernel<<<merge_grid, kThreads, 0, cu_stream>>>(
            partial_o, partial_lse, static_cast<__half*>(out), lse_opt,
            flat_tokens, num_q_heads, eff_splits);
        return (cudaGetLastError() == cudaSuccess) ? SM75_OK : SM75_ERR_CUDA;
    }
    return SM75_OK;
}
