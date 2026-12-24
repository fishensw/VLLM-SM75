// SPDX-License-Identifier: Apache-2.0
// Pure C-ABI SM75 (Turing / Tesla T10) 2-Graph MTP4 Super-Graph Kernels (§11s):
//   1. sm75_mtp_advance_draft_step  : In-graph autoregressive step advance for K-1 MTP draft steps
//                                     (writes draft_token_id, advances pos/kv_len/ring_pos/kv_slot,
//                                     copies next_hidden -> cur_hidden; 0 B SMEM, 0 B LMEM/STACK).
//   2. sm75_mtp_sync_compact        : Compact only the B accepted anchor rows from target hidden/preds
//                                     and update persistent per-slot MTP KV cursors (0 B SMEM).
//   3. sm75_lm_head_hot_vocab_nvfp4 : Transposed m16n8k8 (32N x 8M) Hot-Vocab NVFP4 Draft LM Head
//                                     (81,920 hot tokens -> ~177 MB vs 716 MB full head, 8.50 KiB SMEM)
//                                     with fused 2-stage argmax + hot_to_global_ids inverse mapping.
//
// SM75 Hard Invariants:
//   - Strictly <= 1,500 LOC, pure LF
//   - Strictly sm_75 PTX (mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32)
//   - Strictly 0 B LMEM + 0 B STACK (no dynamically indexed local arrays, no libdevice calls)
//   - SMEM <= 28 KiB (max 8,704 B = 8.50 KiB -> >= 4 CTAs/SM on Tesla T10 64 KiB SMEM)
//   - 100% CUDA Graph capture/replay safe (zero host sync, zero alloc, zero blocking queries)

#include "sm75_aot.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <limits.h>
#include <stddef.h>
#include <stdint.h>

namespace {

constexpr int kMtpAuxThreads = 256;
constexpr int kHotVocabThreads = 128;  // 4 warps/CTA
constexpr int kHotVocabWarps = kHotVocabThreads / 32;
constexpr int kHotVocabTileK = 512;
constexpr int kHotVocabTileU4 = kHotVocabTileK / 8;  // 64 uint4s (512 FP16 elems)
// Row stride 68 uint4s => (68 * 4) mod 32 = 16 banks: 0-bank-conflict LDS.128 across g=0..7, t=0..3.
constexpr int kHotVocabSaStride = 68;
constexpr int kHotVocabRedStride = 33;  // +1 float pad -> 0-bank-conflict epilogue reads.

__host__ __forceinline__ bool is_aligned_4(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 3u) == 0u;
}

__host__ __forceinline__ bool is_aligned_16(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u;
}

__host__ __forceinline__ size_t align_up_16(size_t n) {
    return (n + 15u) & ~static_cast<size_t>(15u);
}

__device__ __forceinline__ float neg_inf_f32() {
    return __int_as_float(static_cast<int>(0xff800000u));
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

__device__ __forceinline__ uint4 ldcs_u4(const uint4* ptr) {
    uint4 v;
    asm("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint32_t ldcs_u32(const uint32_t* ptr) {
    uint32_t v;
    asm("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint32_t load_u32_bytes_cs(const uint8_t* ptr) {
    const uint32_t b0 = static_cast<uint32_t>(__ldg(ptr + 0));
    const uint32_t b1 = static_cast<uint32_t>(__ldg(ptr + 1));
    const uint32_t b2 = static_cast<uint32_t>(__ldg(ptr + 2));
    const uint32_t b3 = static_cast<uint32_t>(__ldg(ptr + 3));
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

// Exact re-biased FP8 E4M3FN byte -> FP16x2 representing (fp8_val * 2^-8), 0 ULP error.
// Maps NaN (0x7F / 0xFF) to +0.0h, matching skinny_moe_nvfp4_sm75.cu and Humming NVFP4.
__device__ __forceinline__ __half2 fp8_e4m3_to_h2_div256(uint32_t b) {
    const uint32_t mag = b & 0x7fu;
    const uint32_t f16 = (mag == 0x7fu) ? 0u : (((b & 0x80u) << 8) | (mag << 7));
    return u32_to_half2(f16 | (f16 << 16));
}

// Decode 2 E2M1 4-bit nibbles (lo=even k, hi=odd k) into FP16x2 scaled by 2^+8, then multiply by
// re-biased FP8 scale (scale * 2^-8) via IEEE-754 __hmul2 (subnormal-preserving, 0 ULP).
__device__ __forceinline__ uint32_t decode_nvfp4_byte_scaled_h2(
    uint32_t packed_byte,
    __half2 scale_div256_h2) {
    constexpr uint32_t kE2m1High03 = 0x5e5c5800u;
    constexpr uint32_t kE2m1High47 = 0x66646260u;
    const uint32_t sel = ((packed_byte & 7u) << 4) | ((packed_byte & 0x70u) << 8);
    const uint32_t mag = __byte_perm(kE2m1High03, kE2m1High47, sel) & 0xff00ff00u;
    const uint32_t e2m1_x256 = mag | ((packed_byte & 8u) << 12) | ((packed_byte & 0x80u) << 24);
    return half2_to_u32(__hmul2(u32_to_half2(e2m1_x256), scale_div256_h2));
}

// SM75 native Tensor Core MMA: D[16,8] += A[16,8] * B[8,8], A row-major, B col-major, FP32 accum.
__device__ __forceinline__ void mma_m16n8k8_f16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t b0) {
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(b0));
}

// Accumulate 16 rows x 32 K (2 NVFP4 groups of 16) against 8 tokens via 4x m16n8k8 using the
// K-bijection k = 8*t + 2*b + p (t = lane&3, b = 0..3, p = 0..1).
__device__ __forceinline__ void nvfp4_mma_16x8x32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t w_lo, uint32_t w_hi,
    __half2 sc_lo, __half2 sc_hi,
    uint4 x_vec) {
    {
        const uint32_t a0 = decode_nvfp4_byte_scaled_h2((w_lo >> 0) & 0xffu, sc_lo);
        const uint32_t a1 = decode_nvfp4_byte_scaled_h2((w_hi >> 0) & 0xffu, sc_hi);
        mma_m16n8k8_f16_f32(d0, d1, d2, d3, a0, a1, x_vec.x);
    }
    {
        const uint32_t a0 = decode_nvfp4_byte_scaled_h2((w_lo >> 8) & 0xffu, sc_lo);
        const uint32_t a1 = decode_nvfp4_byte_scaled_h2((w_hi >> 8) & 0xffu, sc_hi);
        mma_m16n8k8_f16_f32(d0, d1, d2, d3, a0, a1, x_vec.y);
    }
    {
        const uint32_t a0 = decode_nvfp4_byte_scaled_h2((w_lo >> 16) & 0xffu, sc_lo);
        const uint32_t a1 = decode_nvfp4_byte_scaled_h2((w_hi >> 16) & 0xffu, sc_hi);
        mma_m16n8k8_f16_f32(d0, d1, d2, d3, a0, a1, x_vec.z);
    }
    {
        const uint32_t a0 = decode_nvfp4_byte_scaled_h2((w_lo >> 24) & 0xffu, sc_lo);
        const uint32_t a1 = decode_nvfp4_byte_scaled_h2((w_hi >> 24) & 0xffu, sc_hi);
        mma_m16n8k8_f16_f32(d0, d1, d2, d3, a0, a1, x_vec.w);
    }
}

__device__ __forceinline__ void copy_hidden_row_coop(
    const __half* __restrict__ src_row,
    __half* __restrict__ dst_row,
    int32_t hidden_elems,
    bool aligned_u4) {
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    if (aligned_u4) {
        const int32_t n_u4 = hidden_elems >> 3;
        const uint4* src_u4 = reinterpret_cast<const uint4*>(src_row);
        uint4* dst_u4 = reinterpret_cast<uint4*>(dst_row);
        for (int32_t i = tid; i < n_u4; i += kMtpAuxThreads) {
            dst_u4[i] = ldcs_u4(src_u4 + i);
        }
    } else {
        for (int32_t i = tid; i < hidden_elems; i += kMtpAuxThreads) {
            dst_row[i] = __ldg(src_row + i);
        }
    }
}

// =========================================================================
// 1. In-Graph Autoregressive MTP Draft Step Advance (0 B SMEM, 0 B LMEM)
// =========================================================================
template <bool ADVANCE_NEXT, bool ALIGNED_U4>
__global__ __launch_bounds__(kMtpAuxThreads, 4)
void mtp_advance_draft_step_kernel(
    const int32_t* __restrict__ step_token_ids,
    int32_t* __restrict__ draft_tokens_out,
    int32_t* __restrict__ cur_token_ids,
    int32_t* __restrict__ cur_positions,
    int32_t* __restrict__ cur_kv_lens,
    int32_t* __restrict__ cur_ring_pos,
    int64_t* __restrict__ cur_kv_slots,
    const int32_t* __restrict__ seq_slots,
    const __half* __restrict__ next_hidden_in,
    __half* __restrict__ cur_hidden_out,
    int32_t num_spec_tokens,
    int32_t step_idx,
    int32_t window_tokens,
    int32_t hidden_elems) {
    const int32_t b = static_cast<int32_t>(blockIdx.x);
    if (threadIdx.x == 0) {
        const int32_t tok = step_token_ids[b];
        draft_tokens_out[static_cast<int64_t>(b) * num_spec_tokens + step_idx] = tok;
        if constexpr (ADVANCE_NEXT) {
            cur_token_ids[b] = tok;
            cur_positions[b] = cur_positions[b] + 1;

            int32_t next_ring = cur_ring_pos[b] + 1;
            if (next_ring < 0 || next_ring >= window_tokens) {
                next_ring = 0;
            }
            cur_ring_pos[b] = next_ring;

            const int32_t slot = seq_slots[b];
            if (slot < 0) {
                cur_kv_slots[b] = -1;
            } else {
                cur_kv_slots[b] =
                    static_cast<int64_t>(slot) * static_cast<int64_t>(window_tokens) +
                    static_cast<int64_t>(next_ring);
            }

            int32_t next_len = cur_kv_lens[b] + 1;
            if (next_len > window_tokens) {
                next_len = window_tokens;
            }
            if (next_len < 1) {
                next_len = 1;
            }
            cur_kv_lens[b] = next_len;
        }
    }

    if constexpr (ADVANCE_NEXT) {
        if (hidden_elems > 0 && next_hidden_in != nullptr &&
            cur_hidden_out != nullptr && next_hidden_in != cur_hidden_out) {
            const int64_t row_off = static_cast<int64_t>(b) * hidden_elems;
            copy_hidden_row_coop(
                next_hidden_in + row_off,
                cur_hidden_out + row_off,
                hidden_elems,
                ALIGNED_U4);
        }
    }
}

// =========================================================================
// 2. Accepted-Suffix Sync & Anchor Row Compaction (0 B SMEM, 0 B LMEM)
// =========================================================================
template <bool ALIGNED_U4>
__global__ __launch_bounds__(kMtpAuxThreads, 4)
void mtp_sync_compact_kernel(
    const __half* __restrict__ target_hidden,
    const int32_t* __restrict__ target_pred_tokens,
    const int32_t* __restrict__ row_offsets,
    const int32_t* __restrict__ accepted_lens,
    const int32_t* __restrict__ seq_slots,
    const int32_t* __restrict__ start_positions,
    int32_t* __restrict__ slot_kv_lens_inout,
    int32_t* __restrict__ slot_ring_pos_inout,
    __half* __restrict__ compact_hidden_out,
    int32_t* __restrict__ anchor_tokens_out,
    int32_t* __restrict__ out_positions,
    int32_t* __restrict__ out_kv_lens,
    int32_t* __restrict__ out_ring_pos,
    int64_t* __restrict__ out_kv_slots,
    int32_t total_target_rows,
    int32_t max_seq_slots,
    int32_t window_tokens,
    int32_t hidden_elems,
    int32_t max_preserved_drafts) {
    const int32_t b = static_cast<int32_t>(blockIdx.x);
    const int32_t row_off = row_offsets[b];
    int32_t acc = accepted_lens[b];
    if (acc < 0) {
        acc = 0;
    }
    int32_t anchor_row = row_off + acc;
    if (anchor_row < 0) {
        anchor_row = 0;
    } else if (anchor_row >= total_target_rows) {
        anchor_row = total_target_rows - 1;
    }

    if (threadIdx.x == 0) {
        int32_t slot = seq_slots[b];
        if (slot < 0) {
            if (anchor_tokens_out != nullptr && target_pred_tokens != nullptr) {
                anchor_tokens_out[b] = target_pred_tokens[anchor_row];
            }
            out_positions[b] = start_positions[b] + acc + 1;
            out_ring_pos[b] = 0;
            out_kv_slots[b] = -1;
            out_kv_lens[b] = 0;
        } else {
            if (slot >= max_seq_slots) {
                slot = slot % max_seq_slots;
            }

            int32_t prev_len = slot_kv_lens_inout[slot];
            if (prev_len < 0) {
                prev_len = 0;
            } else if (prev_len > window_tokens) {
                prev_len = window_tokens;
            }

            int32_t prev_ring = slot_ring_pos_inout[slot];
            if (prev_ring < 0 || prev_ring >= window_tokens) {
                prev_ring = prev_len % window_tokens;
            }

            int32_t delta_kv = 0;
            if (max_preserved_drafts >= 0) {
                const int32_t preserved = (acc < max_preserved_drafts) ? acc : max_preserved_drafts;
                delta_kv = 1 + preserved;
            }

            int32_t base_len = prev_len + delta_kv;
            if (base_len > window_tokens) {
                base_len = window_tokens;
            }
            int32_t base_ring = prev_ring + delta_kv;
            if (base_ring >= window_tokens) {
                base_ring = base_ring % window_tokens;
            }

            slot_kv_lens_inout[slot] = base_len;
            slot_ring_pos_inout[slot] = base_ring;

            if (anchor_tokens_out != nullptr && target_pred_tokens != nullptr) {
                anchor_tokens_out[b] = target_pred_tokens[anchor_row];
            }
            out_positions[b] = start_positions[b] + acc + 1;
            out_ring_pos[b] = base_ring;
            out_kv_slots[b] =
                static_cast<int64_t>(slot) * static_cast<int64_t>(window_tokens) +
                static_cast<int64_t>(base_ring);
            int32_t vis0 = base_len + 1;
            if (vis0 > window_tokens) {
                vis0 = window_tokens;
            }
            out_kv_lens[b] = vis0;
        }
    }

    if (hidden_elems > 0 && target_hidden != nullptr && compact_hidden_out != nullptr) {
        const int64_t src_off = static_cast<int64_t>(anchor_row) * hidden_elems;
        const int64_t dst_off = static_cast<int64_t>(b) * hidden_elems;
        copy_hidden_row_coop(
            target_hidden + src_off,
            compact_hidden_out + dst_off,
            hidden_elems,
            ALIGNED_U4);
    }
}

// =========================================================================
// 3. Hot-Vocab NVFP4 Draft LM Head (Transposed m16n8k8, 32N x 8M, 8.50 KiB SMEM)
//    Supports both VEC4-packed NVFP4 (w_is_vec4 != 0) and row-major NVFP4 (w_is_vec4 == 0),
//    optional FP16 logits write, and fused 2-stage argmax + hot_to_global_ids inverse mapping.
// =========================================================================
union HotVocabSharedBuf {
    uint4 s_a[8][kHotVocabSaStride];             // 8 * 68 * 16 = 8,704 B (8.50 KiB)
    float s_red[kHotVocabWarps][8][kHotVocabRedStride];  // 4 * 8 * 33 * 4 = 4,224 B
};

static_assert(sizeof(HotVocabSharedBuf) <= 28 * 1024, "HotVocabSharedBuf exceeds 28 KiB SM75 limit");

template <bool ALIGNED_X>
__device__ __forceinline__ uint4 load_x_u4_elem(
    const __half* __restrict__ x_row,
    int32_t ku) {
    if constexpr (ALIGNED_X) {
        return __ldg(reinterpret_cast<const uint4*>(x_row) + ku);
    } else {
        const uint16_t* h = reinterpret_cast<const uint16_t*>(x_row) + (ku << 3);
        const uint32_t w0 = static_cast<uint32_t>(__ldg(h + 0)) | (static_cast<uint32_t>(__ldg(h + 1)) << 16);
        const uint32_t w1 = static_cast<uint32_t>(__ldg(h + 2)) | (static_cast<uint32_t>(__ldg(h + 3)) << 16);
        const uint32_t w2 = static_cast<uint32_t>(__ldg(h + 4)) | (static_cast<uint32_t>(__ldg(h + 5)) << 16);
        const uint32_t w3 = static_cast<uint32_t>(__ldg(h + 6)) | (static_cast<uint32_t>(__ldg(h + 7)) << 16);
        return make_uint4(w0, w1, w2, w3);
    }
}

template <bool W_VEC4, bool ALIGNED_W, bool ALIGNED_X, bool DO_ARGMAX>
__global__ __launch_bounds__(kHotVocabThreads, 4)
void lm_head_hot_vocab_nvfp4_kernel(
    const __half* __restrict__ x_fp16,
    const uint8_t* __restrict__ w_hot_nvfp4,
    const uint8_t* __restrict__ w_hot_scale,
    const float* __restrict__ w_scale2,
    const int32_t* __restrict__ hot_to_global_ids,
    __half* __restrict__ logits_out_fp16,
    float* __restrict__ stage1_vals,
    int32_t* __restrict__ stage1_ids,
    int32_t* __restrict__ direct_token_ids,
    float* __restrict__ direct_max_vals,
    int32_t M,
    int32_t hot_vocab_size,
    int32_t K,
    int32_t vocab_offset) {
    __shared__ __align__(16) HotVocabSharedBuf sh;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;  // 0..7
    const int t = lane & 3;   // 0..3

    const int32_t tile_n = static_cast<int32_t>(blockIdx.x);
    const int32_t n_base = tile_n << 5;  // 32 rows/CTA
    const int32_t m_base = static_cast<int32_t>(blockIdx.y) << 3;
    int32_t m_chunk = M - m_base;
    if (m_chunk > 8) {
        m_chunk = 8;
    }
    if (m_chunk <= 0 || n_base >= hot_vocab_size) {
        return;
    }

    const int32_t k_u4_total = K >> 3;
    const int32_t k_tiles = K >> 5;
    const uint4 zero_u4 = make_uint4(0u, 0u, 0u, 0u);

    // Precompute weight pointers/bounds once outside the K-loop.
    const uint4* w_vec4_base = nullptr;
    const uint32_t* s_vec4_base = nullptr;
    const int32_t s_lane_off = ((t >> 1) << 3) | g;

    const int32_t row_a0 = n_base + g;
    const int32_t row_a1 = row_a0 + 8;
    const int32_t row_b0 = row_a0 + 16;
    const int32_t row_b1 = row_a0 + 24;
    const int64_t k_bytes = static_cast<int64_t>(K) >> 1;
    const int64_t k_u32 = k_bytes >> 2;
    const int64_t num_g = static_cast<int64_t>(K) >> 4;

    if constexpr (W_VEC4) {
        const int64_t tile_base = static_cast<int64_t>(tile_n) * k_tiles;
        w_vec4_base = reinterpret_cast<const uint4*>(w_hot_nvfp4) + tile_base * 32;
        s_vec4_base = reinterpret_cast<const uint32_t*>(w_hot_scale) + tile_base * 16;
    }

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;

    for (int32_t k_base = 0; k_base < K; k_base += kHotVocabTileK) {
        const int32_t k_u4_base = k_base >> 3;
        const int32_t k_rem_u4 = k_u4_total - k_u4_base;
        const int32_t tile_u4_cnt = (k_rem_u4 < kHotVocabTileU4) ? k_rem_u4 : kHotVocabTileU4;
        const int32_t k_tile_start = k_base >> 5;
        const int32_t tile_kt_cnt = tile_u4_cnt >> 2;

        // Cooperative load of [m_chunk, tile_u4_cnt] FP16 activations into conflict-free s_a.
#pragma unroll
        for (int32_t idx = tid; idx < 8 * kHotVocabTileU4; idx += kHotVocabThreads) {
            const int32_t lm = idx >> 6;   // 0..7
            const int32_t ku = idx & 63;   // 0..63
            uint4 v = zero_u4;
            if (lm < m_chunk && ku < tile_u4_cnt) {
                const __half* x_row =
                    x_fp16 + static_cast<int64_t>(m_base + lm) * K + k_base;
                v = load_x_u4_elem<ALIGNED_X>(x_row, ku);
            }
            sh.s_a[lm][ku] = v;
        }
        __syncthreads();

        for (int32_t kt_loc = warp; kt_loc < tile_kt_cnt; kt_loc += kHotVocabWarps) {
            const int32_t kt = k_tile_start + kt_loc;
            const uint4 x_vec = sh.s_a[g][kt_loc * 4 + t];

            uint4 w;
            __half2 sc_a0, sc_a1, sc_b0, sc_b1;
            if constexpr (W_VEC4) {
                w = ldcs_u4(w_vec4_base + static_cast<int64_t>(kt) * 32 + lane);
                const uint32_t sc4 = ldcs_u32(s_vec4_base + static_cast<int64_t>(kt) * 16 + s_lane_off);
                sc_a0 = fp8_e4m3_to_h2_div256((sc4 >> 0) & 0xffu);
                sc_a1 = fp8_e4m3_to_h2_div256((sc4 >> 8) & 0xffu);
                sc_b0 = fp8_e4m3_to_h2_div256((sc4 >> 16) & 0xffu);
                sc_b1 = fp8_e4m3_to_h2_div256((sc4 >> 24) & 0xffu);
            } else {
                const int64_t g_col = static_cast<int64_t>(kt) * 2 + (t >> 1);
                if constexpr (ALIGNED_W) {
                    const uint32_t* w_u32 = reinterpret_cast<const uint32_t*>(w_hot_nvfp4);
                    const int64_t col_u32 = static_cast<int64_t>(kt) * 4 + t;
                    w.x = (row_a0 < hot_vocab_size) ? ldcs_u32(w_u32 + static_cast<int64_t>(row_a0) * k_u32 + col_u32) : 0u;
                    w.y = (row_a1 < hot_vocab_size) ? ldcs_u32(w_u32 + static_cast<int64_t>(row_a1) * k_u32 + col_u32) : 0u;
                    w.z = (row_b0 < hot_vocab_size) ? ldcs_u32(w_u32 + static_cast<int64_t>(row_b0) * k_u32 + col_u32) : 0u;
                    w.w = (row_b1 < hot_vocab_size) ? ldcs_u32(w_u32 + static_cast<int64_t>(row_b1) * k_u32 + col_u32) : 0u;
                } else {
                    const int64_t col_byte = static_cast<int64_t>(kt) * 16 + static_cast<int64_t>(t) * 4;
                    w.x = (row_a0 < hot_vocab_size) ? load_u32_bytes_cs(w_hot_nvfp4 + static_cast<int64_t>(row_a0) * k_bytes + col_byte) : 0u;
                    w.y = (row_a1 < hot_vocab_size) ? load_u32_bytes_cs(w_hot_nvfp4 + static_cast<int64_t>(row_a1) * k_bytes + col_byte) : 0u;
                    w.z = (row_b0 < hot_vocab_size) ? load_u32_bytes_cs(w_hot_nvfp4 + static_cast<int64_t>(row_b0) * k_bytes + col_byte) : 0u;
                    w.w = (row_b1 < hot_vocab_size) ? load_u32_bytes_cs(w_hot_nvfp4 + static_cast<int64_t>(row_b1) * k_bytes + col_byte) : 0u;
                }
                const uint32_t s0 = (row_a0 < hot_vocab_size) ? static_cast<uint32_t>(__ldg(w_hot_scale + static_cast<int64_t>(row_a0) * num_g + g_col)) : 0u;
                const uint32_t s1 = (row_a1 < hot_vocab_size) ? static_cast<uint32_t>(__ldg(w_hot_scale + static_cast<int64_t>(row_a1) * num_g + g_col)) : 0u;
                const uint32_t s2 = (row_b0 < hot_vocab_size) ? static_cast<uint32_t>(__ldg(w_hot_scale + static_cast<int64_t>(row_b0) * num_g + g_col)) : 0u;
                const uint32_t s3 = (row_b1 < hot_vocab_size) ? static_cast<uint32_t>(__ldg(w_hot_scale + static_cast<int64_t>(row_b1) * num_g + g_col)) : 0u;
                sc_a0 = fp8_e4m3_to_h2_div256(s0);
                sc_a1 = fp8_e4m3_to_h2_div256(s1);
                sc_b0 = fp8_e4m3_to_h2_div256(s2);
                sc_b1 = fp8_e4m3_to_h2_div256(s3);
            }

            nvfp4_mma_16x8x32(a0, a1, a2, a3, w.x, w.y, sc_a0, sc_a1, x_vec);
            nvfp4_mma_16x8x32(b0, b1, b2, b3, w.z, w.w, sc_b0, sc_b1, x_vec);
        }
        __syncthreads();
    }

    // Store each Split-K warp's partial [8, 32] tile into shared union s_red.
    const int m0 = t * 2;
    const int m1 = m0 + 1;
    sh.s_red[warp][m0][g]      = a0;
    sh.s_red[warp][m0][g + 8]  = a2;
    sh.s_red[warp][m0][g + 16] = b0;
    sh.s_red[warp][m0][g + 24] = b2;
    sh.s_red[warp][m1][g]      = a1;
    sh.s_red[warp][m1][g + 8]  = a3;
    sh.s_red[warp][m1][g + 16] = b1;
    sh.s_red[warp][m1][g + 24] = b3;
    __syncthreads();

    const float scale2 = (w_scale2 != nullptr) ? __ldg(w_scale2) : 1.0f;
    const int32_t col = n_base + lane;
    const int32_t grid_x = static_cast<int32_t>(gridDim.x);

    // Each warp owns 2 rows (lm = warp and lm = warp + 4), uniform across all 32 lanes.
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int lm = warp + pass * 4;
        if (lm < m_chunk) {
            const int32_t m_global = m_base + lm;
            float val = neg_inf_f32();
            int32_t gid = INT32_MAX;

            if (col < hot_vocab_size) {
                val = ((sh.s_red[0][lm][lane] + sh.s_red[1][lm][lane]) +
                       (sh.s_red[2][lm][lane] + sh.s_red[3][lm][lane])) *
                      scale2;
                if (logits_out_fp16 != nullptr) {
                    logits_out_fp16[static_cast<int64_t>(m_global) * hot_vocab_size + col] =
                        __float2half_rn(val);
                }
                if constexpr (DO_ARGMAX) {
                    if (val != val) {
                        val = neg_inf_f32();
                    }
                    gid = (hot_to_global_ids != nullptr)
                              ? __ldg(hot_to_global_ids + col)
                              : (vocab_offset + col);
                }
            }

            if constexpr (DO_ARGMAX) {
#pragma unroll
                for (int offset = 16; offset > 0; offset >>= 1) {
                    const float other_val = __shfl_down_sync(0xffffffffu, val, offset);
                    const int32_t other_gid = __shfl_down_sync(0xffffffffu, gid, offset);
                    if (other_val > val || (other_val == val && other_gid < gid)) {
                        val = other_val;
                        gid = other_gid;
                    }
                }
                if (lane == 0) {
                    if (stage1_vals != nullptr) {
                        const int64_t dst = static_cast<int64_t>(m_global) * grid_x + tile_n;
                        stage1_vals[dst] = val;
                        stage1_ids[dst] = gid;
                    } else {
                        if (gid == INT32_MAX) {
                            gid = (hot_to_global_ids != nullptr) ? __ldg(hot_to_global_ids) : vocab_offset;
                        }
                        if (direct_token_ids != nullptr) {
                            direct_token_ids[m_global] = gid;
                        }
                        if (direct_max_vals != nullptr) {
                            direct_max_vals[m_global] = val;
                        }
                    }
                }
            }
        }
    }
}

// Stage-2 argmax reduction across CTA tiles (64 B SMEM, 0 B LMEM/STACK).
__global__ __launch_bounds__(kMtpAuxThreads, 4)
void hot_vocab_argmax_reduce_kernel(
    const float* __restrict__ stage1_vals,
    const int32_t* __restrict__ stage1_ids,
    const int32_t* __restrict__ hot_to_global_ids,
    int32_t* __restrict__ out_token_ids,
    float* __restrict__ out_max_vals,
    int32_t num_tiles,
    int32_t vocab_offset) {
    __shared__ float s_vals[8];
    __shared__ int32_t s_ids[8];

    const int32_t m = static_cast<int32_t>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int64_t base = static_cast<int64_t>(m) * num_tiles;
    float best_val = neg_inf_f32();
    int32_t best_id = INT32_MAX;

    for (int32_t i = tid; i < num_tiles; i += kMtpAuxThreads) {
        float v = __ldg(stage1_vals + base + i);
        const int32_t id = __ldg(stage1_ids + base + i);
        if (v != v) {
            v = neg_inf_f32();
        }
        if (v > best_val || (v == best_val && id < best_id)) {
            best_val = v;
            best_id = id;
        }
    }

#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, best_val, offset);
        const int32_t oid = __shfl_down_sync(0xffffffffu, best_id, offset);
        if (ov > best_val || (ov == best_val && oid < best_id)) {
            best_val = ov;
            best_id = oid;
        }
    }
    if (lane == 0) {
        s_vals[warp] = best_val;
        s_ids[warp] = best_id;
    }
    __syncthreads();

    if (warp == 0) {
        float wv = (lane < 8) ? s_vals[lane] : neg_inf_f32();
        int32_t wid = (lane < 8) ? s_ids[lane] : INT32_MAX;
#pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, wv, offset);
            const int32_t oid = __shfl_down_sync(0xffffffffu, wid, offset);
            if (ov > wv || (ov == wv && oid < wid)) {
                wv = ov;
                wid = oid;
            }
        }
        if (lane == 0) {
            if (wid == INT32_MAX) {
                wid = (hot_to_global_ids != nullptr) ? __ldg(hot_to_global_ids) : vocab_offset;
            }
            if (out_token_ids != nullptr) {
                out_token_ids[m] = wid;
            }
            if (out_max_vals != nullptr) {
                out_max_vals[m] = wv;
            }
        }
    }
}

// Fallback Stage-2 argmax scanning FP16 logits when workspace == nullptr (64 B SMEM).
__global__ __launch_bounds__(kMtpAuxThreads, 4)
void hot_vocab_argmax_from_logits_kernel(
    const __half* __restrict__ logits_fp16,
    const int32_t* __restrict__ hot_to_global_ids,
    int32_t* __restrict__ out_token_ids,
    float* __restrict__ out_max_vals,
    int32_t hot_vocab_size,
    int32_t vocab_offset) {
    __shared__ float s_vals[8];
    __shared__ int32_t s_ids[8];

    const int32_t m = static_cast<int32_t>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const __half* row = logits_fp16 + static_cast<int64_t>(m) * hot_vocab_size;
    float best_val = neg_inf_f32();
    int32_t best_id = INT32_MAX;

    for (int32_t col = tid; col < hot_vocab_size; col += kMtpAuxThreads) {
        float v = __half2float(__ldg(row + col));
        if (v != v) {
            v = neg_inf_f32();
        }
        const int32_t id = (hot_to_global_ids != nullptr)
                               ? __ldg(hot_to_global_ids + col)
                               : (vocab_offset + col);
        if (v > best_val || (v == best_val && id < best_id)) {
            best_val = v;
            best_id = id;
        }
    }

#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, best_val, offset);
        const int32_t oid = __shfl_down_sync(0xffffffffu, best_id, offset);
        if (ov > best_val || (ov == best_val && oid < best_id)) {
            best_val = ov;
            best_id = oid;
        }
    }
    if (lane == 0) {
        s_vals[warp] = best_val;
        s_ids[warp] = best_id;
    }
    __syncthreads();

    if (warp == 0) {
        float wv = (lane < 8) ? s_vals[lane] : neg_inf_f32();
        int32_t wid = (lane < 8) ? s_ids[lane] : INT32_MAX;
#pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, wv, offset);
            const int32_t oid = __shfl_down_sync(0xffffffffu, wid, offset);
            if (ov > wv || (ov == wv && oid < wid)) {
                wv = ov;
                wid = oid;
            }
        }
        if (lane == 0) {
            if (wid == INT32_MAX) {
                wid = (hot_to_global_ids != nullptr) ? __ldg(hot_to_global_ids) : vocab_offset;
            }
            if (out_token_ids != nullptr) {
                out_token_ids[m] = wid;
            }
            if (out_max_vals != nullptr) {
                out_max_vals[m] = wv;
            }
        }
    }
}

template <bool W_VEC4, bool ALIGNED_W, bool DO_ARGMAX>
void launch_hot_vocab_aligned_dispatch(
    const dim3& grid,
    cudaStream_t cu_stream,
    const __half* x_fp16,
    const uint8_t* w_hot_nvfp4,
    const uint8_t* w_hot_scale,
    const float* w_scale2,
    const int32_t* hot_to_global_ids,
    __half* logits_out_fp16,
    float* stage1_vals,
    int32_t* stage1_ids,
    int32_t* direct_token_ids,
    float* direct_max_vals,
    int32_t M,
    int32_t hot_vocab_size,
    int32_t K,
    int32_t vocab_offset,
    bool aligned_x) {
    if (aligned_x) {
        lm_head_hot_vocab_nvfp4_kernel<W_VEC4, ALIGNED_W, true, DO_ARGMAX>
            <<<grid, kHotVocabThreads, 0, cu_stream>>>(
                x_fp16, w_hot_nvfp4, w_hot_scale, w_scale2, hot_to_global_ids,
                logits_out_fp16, stage1_vals, stage1_ids, direct_token_ids, direct_max_vals,
                M, hot_vocab_size, K, vocab_offset);
    } else {
        lm_head_hot_vocab_nvfp4_kernel<W_VEC4, ALIGNED_W, false, DO_ARGMAX>
            <<<grid, kHotVocabThreads, 0, cu_stream>>>(
                x_fp16, w_hot_nvfp4, w_hot_scale, w_scale2, hot_to_global_ids,
                logits_out_fp16, stage1_vals, stage1_ids, direct_token_ids, direct_max_vals,
                M, hot_vocab_size, K, vocab_offset);
    }
}

}  // namespace

extern "C" Sm75Status sm75_mtp_advance_draft_step(
    const int32_t* step_token_ids,
    int32_t*       draft_tokens_out,
    int32_t*       cur_token_ids,
    int32_t*       cur_positions,
    int32_t*       cur_kv_lens,
    int32_t*       cur_ring_pos,
    int64_t*       cur_kv_slots,
    const int32_t* seq_slots,
    const void*    next_hidden_in,
    void*          cur_hidden_out,
    int32_t        batch_size,
    int32_t        num_spec_tokens,
    int32_t        step_idx,
    int32_t        window_tokens,
    int32_t        hidden_elems,
    Sm75Stream     stream) {
    if (batch_size < 0 || num_spec_tokens <= 0 || step_idx < 0 ||
        step_idx >= num_spec_tokens || window_tokens <= 0 || hidden_elems < 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (batch_size == 0) {
        return SM75_OK;
    }
    if (step_token_ids == nullptr || draft_tokens_out == nullptr) {
        return SM75_ERR_INVALID_ARG;
    }

    const bool advance_next = (step_idx + 1 < num_spec_tokens);
    if (advance_next) {
        if (cur_token_ids == nullptr || cur_positions == nullptr ||
            cur_kv_lens == nullptr || cur_ring_pos == nullptr ||
            cur_kv_slots == nullptr || seq_slots == nullptr) {
            return SM75_ERR_INVALID_ARG;
        }
        if (hidden_elems > 0 && (next_hidden_in == nullptr || cur_hidden_out == nullptr)) {
            return SM75_ERR_INVALID_ARG;
        }
    }

    const dim3 grid(static_cast<unsigned int>(batch_size));
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    const bool aligned_u4 = advance_next && (hidden_elems > 0) &&
                            ((hidden_elems & 7) == 0) &&
                            is_aligned_16(next_hidden_in) &&
                            is_aligned_16(cur_hidden_out);

    if (advance_next) {
        if (aligned_u4) {
            mtp_advance_draft_step_kernel<true, true><<<grid, kMtpAuxThreads, 0, cu_stream>>>(
                step_token_ids, draft_tokens_out, cur_token_ids, cur_positions,
                cur_kv_lens, cur_ring_pos, cur_kv_slots, seq_slots,
                static_cast<const __half*>(next_hidden_in),
                static_cast<__half*>(cur_hidden_out),
                num_spec_tokens, step_idx, window_tokens, hidden_elems);
        } else {
            mtp_advance_draft_step_kernel<true, false><<<grid, kMtpAuxThreads, 0, cu_stream>>>(
                step_token_ids, draft_tokens_out, cur_token_ids, cur_positions,
                cur_kv_lens, cur_ring_pos, cur_kv_slots, seq_slots,
                static_cast<const __half*>(next_hidden_in),
                static_cast<__half*>(cur_hidden_out),
                num_spec_tokens, step_idx, window_tokens, hidden_elems);
        }
    } else {
        mtp_advance_draft_step_kernel<false, false><<<grid, kMtpAuxThreads, 0, cu_stream>>>(
            step_token_ids, draft_tokens_out, cur_token_ids, cur_positions,
            cur_kv_lens, cur_ring_pos, cur_kv_slots, seq_slots,
            static_cast<const __half*>(next_hidden_in),
            static_cast<__half*>(cur_hidden_out),
            num_spec_tokens, step_idx, window_tokens, hidden_elems);
    }
    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_mtp_sync_compact(
    const void*    target_hidden,
    const int32_t* target_pred_tokens,
    const int32_t* row_offsets,
    const int32_t* accepted_lens,
    const int32_t* seq_slots,
    const int32_t* start_positions,
    int32_t*       slot_kv_lens_inout,
    int32_t*       slot_ring_pos_inout,
    void*          compact_hidden_out,
    int32_t*       anchor_tokens_out,
    int32_t*       out_positions,
    int32_t*       out_kv_lens,
    int32_t*       out_ring_pos,
    int64_t*       out_kv_slots,
    int32_t        batch_size,
    int32_t        total_target_rows,
    int32_t        max_seq_slots,
    int32_t        window_tokens,
    int32_t        hidden_elems,
    int32_t        max_preserved_drafts,
    Sm75Stream     stream) {
    if (batch_size < 0 || total_target_rows < 0 || max_seq_slots <= 0 ||
        window_tokens <= 0 || hidden_elems < 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (batch_size == 0) {
        return SM75_OK;
    }
    if (total_target_rows == 0 || row_offsets == nullptr || accepted_lens == nullptr ||
        seq_slots == nullptr || start_positions == nullptr ||
        slot_kv_lens_inout == nullptr || slot_ring_pos_inout == nullptr ||
        out_positions == nullptr || out_kv_lens == nullptr ||
        out_ring_pos == nullptr || out_kv_slots == nullptr) {
        return SM75_ERR_INVALID_ARG;
    }
    if (hidden_elems > 0 && (target_hidden == nullptr || compact_hidden_out == nullptr)) {
        return SM75_ERR_INVALID_ARG;
    }

    const dim3 grid(static_cast<unsigned int>(batch_size));
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    const bool aligned_u4 = (hidden_elems > 0) && ((hidden_elems & 7) == 0) &&
                            is_aligned_16(target_hidden) &&
                            is_aligned_16(compact_hidden_out);

    if (aligned_u4) {
        mtp_sync_compact_kernel<true><<<grid, kMtpAuxThreads, 0, cu_stream>>>(
            static_cast<const __half*>(target_hidden),
            target_pred_tokens, row_offsets, accepted_lens, seq_slots, start_positions,
            slot_kv_lens_inout, slot_ring_pos_inout,
            static_cast<__half*>(compact_hidden_out),
            anchor_tokens_out, out_positions, out_kv_lens, out_ring_pos, out_kv_slots,
            total_target_rows, max_seq_slots, window_tokens, hidden_elems, max_preserved_drafts);
    } else {
        mtp_sync_compact_kernel<false><<<grid, kMtpAuxThreads, 0, cu_stream>>>(
            static_cast<const __half*>(target_hidden),
            target_pred_tokens, row_offsets, accepted_lens, seq_slots, start_positions,
            slot_kv_lens_inout, slot_ring_pos_inout,
            static_cast<__half*>(compact_hidden_out),
            anchor_tokens_out, out_positions, out_kv_lens, out_ring_pos, out_kv_slots,
            total_target_rows, max_seq_slots, window_tokens, hidden_elems, max_preserved_drafts);
    }
    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_lm_head_hot_vocab_nvfp4(
    const void*    x_fp16,
    const void*    w_hot_nvfp4,
    const void*    w_hot_scale,
    const float*   w_scale2,
    const int32_t* hot_to_global_ids,
    void*          logits_out_fp16,
    int32_t*       out_token_ids,
    float*         out_max_vals,
    void*          workspace,
    size_t         workspace_bytes,
    int32_t        M,
    int32_t        hot_vocab_size,
    int32_t        K,
    int32_t        vocab_offset,
    int32_t        w_is_vec4,
    Sm75Stream     stream) {
    if (M < 0 || hot_vocab_size <= 0 || K <= 0 || (K % 32) != 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (M == 0) {
        return SM75_OK;
    }
    if (x_fp16 == nullptr || w_hot_nvfp4 == nullptr || w_hot_scale == nullptr) {
        return SM75_ERR_INVALID_ARG;
    }
    const bool want_argmax = (out_token_ids != nullptr || out_max_vals != nullptr);
    if (logits_out_fp16 == nullptr && !want_argmax) {
        return SM75_ERR_INVALID_ARG;
    }
    if (w_is_vec4 != 0) {
        if ((hot_vocab_size % 32) != 0 || !is_aligned_16(w_hot_nvfp4) || !is_aligned_4(w_hot_scale)) {
            return SM75_ERR_INVALID_ARG;
        }
    }

    const int32_t grid_x = (hot_vocab_size + 31) >> 5;
    const int32_t grid_y = (M + 7) >> 3;
    const dim3 grid(static_cast<unsigned int>(grid_x), static_cast<unsigned int>(grid_y));
    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);

    float* stage1_vals = nullptr;
    int32_t* stage1_ids = nullptr;
    bool fused_stage1_argmax = false;
    bool fallback_logits_argmax = false;

    if (want_argmax) {
        if (grid_x == 1) {
            fused_stage1_argmax = true;
        } else {
            const size_t n_stage1 = static_cast<size_t>(M) * static_cast<size_t>(grid_x);
            const size_t vals_bytes = align_up_16(n_stage1 * sizeof(float));
            const size_t ids_bytes = n_stage1 * sizeof(int32_t);
            if (workspace != nullptr && is_aligned_4(workspace) &&
                workspace_bytes >= vals_bytes + ids_bytes) {
                stage1_vals = static_cast<float*>(workspace);
                stage1_ids = reinterpret_cast<int32_t*>(
                    static_cast<uint8_t*>(workspace) + vals_bytes);
                fused_stage1_argmax = true;
            } else if (logits_out_fp16 != nullptr) {
                fallback_logits_argmax = true;
            } else {
                return SM75_ERR_INVALID_ARG;
            }
        }
    }

    const bool aligned_x = is_aligned_16(x_fp16);
    const bool aligned_w = is_aligned_4(w_hot_nvfp4);

    if (w_is_vec4 != 0) {
        if (fused_stage1_argmax) {
            launch_hot_vocab_aligned_dispatch<true, true, true>(
                grid, cu_stream,
                static_cast<const __half*>(x_fp16),
                static_cast<const uint8_t*>(w_hot_nvfp4),
                static_cast<const uint8_t*>(w_hot_scale),
                w_scale2, hot_to_global_ids,
                static_cast<__half*>(logits_out_fp16),
                stage1_vals, stage1_ids, out_token_ids, out_max_vals,
                M, hot_vocab_size, K, vocab_offset, aligned_x);
        } else {
            launch_hot_vocab_aligned_dispatch<true, true, false>(
                grid, cu_stream,
                static_cast<const __half*>(x_fp16),
                static_cast<const uint8_t*>(w_hot_nvfp4),
                static_cast<const uint8_t*>(w_hot_scale),
                w_scale2, hot_to_global_ids,
                static_cast<__half*>(logits_out_fp16),
                nullptr, nullptr, nullptr, nullptr,
                M, hot_vocab_size, K, vocab_offset, aligned_x);
        }
    } else if (aligned_w) {
        if (fused_stage1_argmax) {
            launch_hot_vocab_aligned_dispatch<false, true, true>(
                grid, cu_stream,
                static_cast<const __half*>(x_fp16),
                static_cast<const uint8_t*>(w_hot_nvfp4),
                static_cast<const uint8_t*>(w_hot_scale),
                w_scale2, hot_to_global_ids,
                static_cast<__half*>(logits_out_fp16),
                stage1_vals, stage1_ids, out_token_ids, out_max_vals,
                M, hot_vocab_size, K, vocab_offset, aligned_x);
        } else {
            launch_hot_vocab_aligned_dispatch<false, true, false>(
                grid, cu_stream,
                static_cast<const __half*>(x_fp16),
                static_cast<const uint8_t*>(w_hot_nvfp4),
                static_cast<const uint8_t*>(w_hot_scale),
                w_scale2, hot_to_global_ids,
                static_cast<__half*>(logits_out_fp16),
                nullptr, nullptr, nullptr, nullptr,
                M, hot_vocab_size, K, vocab_offset, aligned_x);
        }
    } else {
        if (fused_stage1_argmax) {
            launch_hot_vocab_aligned_dispatch<false, false, true>(
                grid, cu_stream,
                static_cast<const __half*>(x_fp16),
                static_cast<const uint8_t*>(w_hot_nvfp4),
                static_cast<const uint8_t*>(w_hot_scale),
                w_scale2, hot_to_global_ids,
                static_cast<__half*>(logits_out_fp16),
                stage1_vals, stage1_ids, out_token_ids, out_max_vals,
                M, hot_vocab_size, K, vocab_offset, aligned_x);
        } else {
            launch_hot_vocab_aligned_dispatch<false, false, false>(
                grid, cu_stream,
                static_cast<const __half*>(x_fp16),
                static_cast<const uint8_t*>(w_hot_nvfp4),
                static_cast<const uint8_t*>(w_hot_scale),
                w_scale2, hot_to_global_ids,
                static_cast<__half*>(logits_out_fp16),
                nullptr, nullptr, nullptr, nullptr,
                M, hot_vocab_size, K, vocab_offset, aligned_x);
        }
    }

    if (fused_stage1_argmax && grid_x > 1) {
        hot_vocab_argmax_reduce_kernel<<<static_cast<unsigned int>(M), kMtpAuxThreads, 0, cu_stream>>>(
            stage1_vals, stage1_ids, hot_to_global_ids,
            out_token_ids, out_max_vals, grid_x, vocab_offset);
    } else if (fallback_logits_argmax) {
        hot_vocab_argmax_from_logits_kernel<<<static_cast<unsigned int>(M), kMtpAuxThreads, 0, cu_stream>>>(
            static_cast<const __half*>(logits_out_fp16),
            hot_to_global_ids, out_token_ids, out_max_vals,
            hot_vocab_size, vocab_offset);
    }

    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}
