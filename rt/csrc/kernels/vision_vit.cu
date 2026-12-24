// SPDX-License-Identifier: Apache-2.0
// Pure C-ABI SM75 Vision ViT Helper Kernels (8-Image Multimodal, Section 9 of sm75_aot.h).
// ZERO PyTorch / Python headers, ZERO dynamic cudaMalloc, strictly LOCAL == 0 B & STACK == 0 B.
//
// Kernels:
//   1. sm75_vit_pos_embed_bilinear_fp16:
//        Exact Qwen-VL fast_pos_embed_interpolate bilinear interpolation over
//        pos_table [table_grid_h, table_grid_w, hidden_size] FP16 into spatial-merge
//        ordered patches (t, h/merge, w/merge, merge, merge) + residual add to patch_in.
//   2. sm75_vit_rope_2d_fp16:
//        In-place 2D ViT rotary position embeddings on Q and K [total_patches, num_heads, head_dim]
//        (head_dim=72, num_heads=16 for Qwen4/Qwen3.8 ViT) using cos_sin_2d [total_patches, head_dim]
//        stored in interleaved (cos_0, sin_0, cos_1, sin_1, ...) layout with NeoX half-split
//        rotation on (x[j], x[j + head_dim/2]) in FP32 math -> FP16 store.
//   3. sm75_vit_deepstack_inject_fp16:
//        Scatters visual_embeds [num_visual_tokens, hidden_size] into hidden_inout[idx, :]
//        via FP32 residual add -> FP16 store, skipping negative / masked HC-SP indices safely.
//   4. sm75_vit_layernorm_fp16:
//        Exact centered two-pass FP32 LayerNorm with optional affine weight & bias
//        (supports out==x aliasing, single-pass H<=2048 vec8 for H=1152, two-pass vec8
//        for post-shuffle DeepStack H=4608, and scalar fallback).
//   5. sm75_vit_bias_act_fp16:
//        In-place FP16 optional 1D bias broadcast add fused with activation
//        (0=identity, 1=gelu_pytorch_tanh, 2=gelu_exact / erf).

#include "sm75_aot.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int kVitPosThreads = 256;
constexpr int kVitRopeThreads = 256;
constexpr int kVitInjectThreads = 256;
constexpr int kVitNormThreads = 256;
constexpr int kVitNormWarps = kVitNormThreads / 32;
constexpr int kVitElemThreads = 256;
constexpr int kMaxVitRopeHalfDim = 256;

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

__host__ __forceinline__ bool is_aligned_16(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u;
}

__device__ __forceinline__ uint32_t bilinear_add_half2(
    uint32_t in_u32,
    uint32_t u00,
    uint32_t u01,
    uint32_t u10,
    uint32_t u11,
    float w00,
    float w01,
    float w10,
    float w11) {
    const float2 pin = __half22float2(u32_to_half2(in_u32));
    const float2 f00 = __half22float2(u32_to_half2(u00));
    const float2 f01 = __half22float2(u32_to_half2(u01));
    const float2 f10 = __half22float2(u32_to_half2(u10));
    const float2 f11 = __half22float2(u32_to_half2(u11));
    const float pos0 = w00 * f00.x + w01 * f01.x + w10 * f10.x + w11 * f11.x;
    const float pos1 = w00 * f00.y + w01 * f01.y + w10 * f10.y + w11 * f11.y;
    return half2_to_u32(__float22half2_rn(make_float2(pin.x + pos0, pin.y + pos1)));
}

__device__ __forceinline__ uint32_t add_half2_f32(uint32_t a_u32, uint32_t b_u32) {
    const float2 fa = __half22float2(u32_to_half2(a_u32));
    const float2 fb = __half22float2(u32_to_half2(b_u32));
    return half2_to_u32(__float22half2_rn(make_float2(fa.x + fb.x, fa.y + fb.y)));
}

struct BilinearPatchMeta {
    int32_t row00;
    int32_t row01;
    int32_t row10;
    int32_t row11;
    float w00;
    float w01;
    float w10;
    float w11;
    int32_t valid;
};

__device__ __forceinline__ BilinearPatchMeta resolve_patch_bilinear_meta(
    int32_t patch_idx,
    const int32_t* __restrict__ grid_thw,
    int32_t num_images,
    int32_t table_grid_h,
    int32_t table_grid_w,
    int32_t spatial_merge_size) {
    BilinearPatchMeta meta;
    meta.row00 = 0;
    meta.row01 = 0;
    meta.row10 = 0;
    meta.row11 = 0;
    meta.w00 = 0.0f;
    meta.w01 = 0.0f;
    meta.w10 = 0.0f;
    meta.w11 = 0.0f;
    meta.valid = 0;

    int64_t acc = 0;
    int32_t found_h = 0;
    int32_t found_w = 0;
    int32_t found_local = 0;
    const int64_t p64 = static_cast<int64_t>(patch_idx);

    for (int32_t img = 0; img < num_images; ++img) {
        const int32_t t = grid_thw[img * 3 + 0];
        const int32_t h = grid_thw[img * 3 + 1];
        const int32_t w = grid_thw[img * 3 + 2];
        if (t <= 0 || h <= 0 || w <= 0) {
            continue;
        }
        const int64_t img_patches =
            static_cast<int64_t>(t) * static_cast<int64_t>(h) * static_cast<int64_t>(w);
        if (p64 < acc + img_patches) {
            found_h = h;
            found_w = w;
            found_local = static_cast<int32_t>(p64 - acc);
            meta.valid = 1;
            break;
        }
        acc += img_patches;
    }

    if (!meta.valid) {
        return meta;
    }

    const int32_t frame_patches = found_h * found_w;
    const int32_t frame_patch = found_local - (found_local / frame_patches) * frame_patches;

    int32_t r = 0;
    int32_t c = 0;
    if (spatial_merge_size > 1 &&
        (found_h % spatial_merge_size) == 0 &&
        (found_w % spatial_merge_size) == 0) {
        // Spatial-merge window ordering: (h / merge, w / merge, merge, merge).
        const int32_t m = spatial_merge_size;
        const int32_t block_area = m * m;
        const int32_t num_bw = found_w / m;
        const int32_t block_idx = frame_patch / block_area;
        const int32_t intra_idx = frame_patch - block_idx * block_area;
        const int32_t bh = block_idx / num_bw;
        const int32_t bw = block_idx - bh * num_bw;
        const int32_t mh = intra_idx / m;
        const int32_t mw = intra_idx - mh * m;
        r = bh * m + mh;
        c = bw * m + mw;
    } else {
        r = frame_patch / found_w;
        c = frame_patch - r * found_w;
    }

    float y_norm = 0.0f;
    if (found_h > 1 && table_grid_h > 1) {
        const float max_y = static_cast<float>(table_grid_h - 1);
        if (r >= found_h - 1) {
            y_norm = max_y;
        } else {
            y_norm = static_cast<float>(r) * max_y / static_cast<float>(found_h - 1);
            if (y_norm < 0.0f) y_norm = 0.0f;
            if (y_norm > max_y) y_norm = max_y;
        }
    }

    float x_norm = 0.0f;
    if (found_w > 1 && table_grid_w > 1) {
        const float max_x = static_cast<float>(table_grid_w - 1);
        if (c >= found_w - 1) {
            x_norm = max_x;
        } else {
            x_norm = static_cast<float>(c) * max_x / static_cast<float>(found_w - 1);
            if (x_norm < 0.0f) x_norm = 0.0f;
            if (x_norm > max_x) x_norm = max_x;
        }
    }

    int32_t y0 = static_cast<int32_t>(floorf(y_norm));
    int32_t x0 = static_cast<int32_t>(floorf(x_norm));
    if (y0 < 0) y0 = 0;
    if (y0 >= table_grid_h) y0 = table_grid_h - 1;
    if (x0 < 0) x0 = 0;
    if (x0 >= table_grid_w) x0 = table_grid_w - 1;

    const int32_t y1 = (y0 + 1 < table_grid_h) ? (y0 + 1) : (table_grid_h - 1);
    const int32_t x1 = (x0 + 1 < table_grid_w) ? (x0 + 1) : (table_grid_w - 1);
    const float dy = y_norm - static_cast<float>(y0);
    const float dx = x_norm - static_cast<float>(x0);

    meta.row00 = y0 * table_grid_w + x0;
    meta.row01 = y0 * table_grid_w + x1;
    meta.row10 = y1 * table_grid_w + x0;
    meta.row11 = y1 * table_grid_w + x1;
    meta.w00 = (1.0f - dy) * (1.0f - dx);
    meta.w01 = (1.0f - dy) * dx;
    meta.w10 = dy * (1.0f - dx);
    meta.w11 = dy * dx;
    return meta;
}

// =========================================================================
// 1. Bilinear 2D Positional Embedding Interpolation + Residual Add (FP16)
// =========================================================================
__global__ __launch_bounds__(kVitPosThreads)
void vit_pos_embed_bilinear_fp16_vec8_kernel(
    const uint4* patch_in,
    const uint4* __restrict__ pos_table,
    const int32_t* __restrict__ grid_thw,
    uint4* out,
    int32_t num_images,
    int32_t total_patches,
    int32_t hidden_vec8,
    int32_t table_grid_h,
    int32_t table_grid_w,
    int32_t spatial_merge_size) {
    __shared__ BilinearPatchMeta s_meta;

    const int32_t p = static_cast<int32_t>(blockIdx.x);
    if (p >= total_patches) {
        return;
    }

    const int32_t tid = threadIdx.x;
    if (tid == 0) {
        s_meta = resolve_patch_bilinear_meta(
            p, grid_thw, num_images, table_grid_h, table_grid_w, spatial_merge_size);
    }
    __syncthreads();

    const int64_t patch_base = static_cast<int64_t>(p) * hidden_vec8;
    if (!s_meta.valid) {
        for (int32_t v = tid; v < hidden_vec8; v += kVitPosThreads) {
            out[patch_base + v] = patch_in[patch_base + v];
        }
        return;
    }

    const int64_t base00 = static_cast<int64_t>(s_meta.row00) * hidden_vec8;
    const int64_t base01 = static_cast<int64_t>(s_meta.row01) * hidden_vec8;
    const int64_t base10 = static_cast<int64_t>(s_meta.row10) * hidden_vec8;
    const int64_t base11 = static_cast<int64_t>(s_meta.row11) * hidden_vec8;
    const float w00 = s_meta.w00;
    const float w01 = s_meta.w01;
    const float w10 = s_meta.w10;
    const float w11 = s_meta.w11;

    for (int32_t v = tid; v < hidden_vec8; v += kVitPosThreads) {
        const uint4 pin = patch_in[patch_base + v];
        const uint4 p00 = pos_table[base00 + v];
        const uint4 p01 = pos_table[base01 + v];
        const uint4 p10 = pos_table[base10 + v];
        const uint4 p11 = pos_table[base11 + v];

        uint4 res;
        res.x = bilinear_add_half2(pin.x, p00.x, p01.x, p10.x, p11.x, w00, w01, w10, w11);
        res.y = bilinear_add_half2(pin.y, p00.y, p01.y, p10.y, p11.y, w00, w01, w10, w11);
        res.z = bilinear_add_half2(pin.z, p00.z, p01.z, p10.z, p11.z, w00, w01, w10, w11);
        res.w = bilinear_add_half2(pin.w, p00.w, p01.w, p10.w, p11.w, w00, w01, w10, w11);
        out[patch_base + v] = res;
    }
}

__global__ __launch_bounds__(kVitPosThreads)
void vit_pos_embed_bilinear_fp16_scalar_kernel(
    const __half* patch_in,
    const __half* __restrict__ pos_table,
    const int32_t* __restrict__ grid_thw,
    __half* out,
    int32_t num_images,
    int32_t total_patches,
    int32_t hidden_size,
    int32_t table_grid_h,
    int32_t table_grid_w,
    int32_t spatial_merge_size) {
    __shared__ BilinearPatchMeta s_meta;

    const int32_t p = static_cast<int32_t>(blockIdx.x);
    if (p >= total_patches) {
        return;
    }

    const int32_t tid = threadIdx.x;
    if (tid == 0) {
        s_meta = resolve_patch_bilinear_meta(
            p, grid_thw, num_images, table_grid_h, table_grid_w, spatial_merge_size);
    }
    __syncthreads();

    const int64_t patch_base = static_cast<int64_t>(p) * hidden_size;
    if (!s_meta.valid) {
        for (int32_t d = tid; d < hidden_size; d += kVitPosThreads) {
            out[patch_base + d] = patch_in[patch_base + d];
        }
        return;
    }

    const int64_t base00 = static_cast<int64_t>(s_meta.row00) * hidden_size;
    const int64_t base01 = static_cast<int64_t>(s_meta.row01) * hidden_size;
    const int64_t base10 = static_cast<int64_t>(s_meta.row10) * hidden_size;
    const int64_t base11 = static_cast<int64_t>(s_meta.row11) * hidden_size;
    const float w00 = s_meta.w00;
    const float w01 = s_meta.w01;
    const float w10 = s_meta.w10;
    const float w11 = s_meta.w11;

    for (int32_t d = tid; d < hidden_size; d += kVitPosThreads) {
        const float pin = __half2float(patch_in[patch_base + d]);
        const float pos =
            w00 * __half2float(pos_table[base00 + d]) +
            w01 * __half2float(pos_table[base01 + d]) +
            w10 * __half2float(pos_table[base10 + d]) +
            w11 * __half2float(pos_table[base11 + d]);
        out[patch_base + d] = __float2half_rn(pin + pos);
    }
}

// =========================================================================
// 2. 2D ViT RoPE FP16 (head_dim=72, num_heads=16 for Qwen4/Qwen3.8 ViT)
// =========================================================================
__global__ __launch_bounds__(kVitRopeThreads)
void vit_rope_2d_fp16_kernel(
    __half* __restrict__ q_inout,
    __half* __restrict__ k_inout,
    const float* __restrict__ cos_sin_2d,
    int32_t total_patches,
    int32_t num_heads,
    int32_t head_dim) {
    __shared__ float s_cos[kMaxVitRopeHalfDim];
    __shared__ float s_sin[kMaxVitRopeHalfDim];

    const int32_t p = static_cast<int32_t>(blockIdx.x);
    if (p >= total_patches) {
        return;
    }

    const int32_t tid = threadIdx.x;
    const int32_t half_dim = head_dim >> 1;
    const bool use_smem = (half_dim <= kMaxVitRopeHalfDim);
    const float* cs_row = cos_sin_2d + static_cast<int64_t>(p) * head_dim;

    if (use_smem) {
        for (int32_t j = tid; j < half_dim; j += kVitRopeThreads) {
            s_cos[j] = cs_row[j * 2];
            s_sin[j] = cs_row[j * 2 + 1];
        }
        __syncthreads();
    }

    const int32_t pairs_per_tensor = num_heads * half_dim;
    const int32_t q_work = (q_inout != nullptr) ? pairs_per_tensor : 0;
    const int32_t k_work = (k_inout != nullptr) ? pairs_per_tensor : 0;
    const int32_t total_work = q_work + k_work;

    for (int32_t idx = tid; idx < total_work; idx += kVitRopeThreads) {
        const bool is_k = (idx >= q_work);
        const int32_t local = is_k ? (idx - q_work) : idx;
        const int32_t head = local / half_dim;
        const int32_t j = local - head * half_dim;

        const float c = use_smem ? s_cos[j] : cs_row[j * 2];
        const float s = use_smem ? s_sin[j] : cs_row[j * 2 + 1];

        const int64_t row_off =
            (static_cast<int64_t>(p) * num_heads + static_cast<int64_t>(head)) * head_dim;
        __half* row = is_k ? (k_inout + row_off) : (q_inout + row_off);

        const float x1 = __half2float(row[j]);
        const float x2 = __half2float(row[j + half_dim]);
        row[j] = __float2half_rn(x1 * c - x2 * s);
        row[j + half_dim] = __float2half_rn(x2 * c + x1 * s);
    }
}

// =========================================================================
// 3. DeepStack Visual Residual Scatter-Add FP16 (HC-SP masked-index safe)
// =========================================================================
__global__ __launch_bounds__(kVitInjectThreads)
void vit_deepstack_inject_fp16_vec8_kernel(
    uint4* __restrict__ hidden_inout,
    const uint4* __restrict__ visual_embeds,
    const int32_t* __restrict__ visual_token_indices,
    int32_t num_visual_tokens,
    int32_t hidden_vec8) {
    const int32_t v = static_cast<int32_t>(blockIdx.x);
    if (v >= num_visual_tokens) {
        return;
    }

    const int32_t dst_tok = visual_token_indices[v];
    if (dst_tok < 0) {
        return;
    }

    const int64_t dst_base = static_cast<int64_t>(dst_tok) * hidden_vec8;
    const int64_t src_base = static_cast<int64_t>(v) * hidden_vec8;
    const int32_t tid = threadIdx.x;

    for (int32_t i = tid; i < hidden_vec8; i += kVitInjectThreads) {
        const uint4 h = hidden_inout[dst_base + i];
        const uint4 e = visual_embeds[src_base + i];
        uint4 res;
        res.x = add_half2_f32(h.x, e.x);
        res.y = add_half2_f32(h.y, e.y);
        res.z = add_half2_f32(h.z, e.z);
        res.w = add_half2_f32(h.w, e.w);
        hidden_inout[dst_base + i] = res;
    }
}

__global__ __launch_bounds__(kVitInjectThreads)
void vit_deepstack_inject_fp16_scalar_kernel(
    __half* __restrict__ hidden_inout,
    const __half* __restrict__ visual_embeds,
    const int32_t* __restrict__ visual_token_indices,
    int32_t num_visual_tokens,
    int32_t hidden_size) {
    const int32_t v = static_cast<int32_t>(blockIdx.x);
    if (v >= num_visual_tokens) {
        return;
    }

    const int32_t dst_tok = visual_token_indices[v];
    if (dst_tok < 0) {
        return;
    }

    const int64_t dst_base = static_cast<int64_t>(dst_tok) * hidden_size;
    const int64_t src_base = static_cast<int64_t>(v) * hidden_size;
    const int32_t tid = threadIdx.x;

    for (int32_t d = tid; d < hidden_size; d += kVitInjectThreads) {
        const float h = __half2float(hidden_inout[dst_base + d]);
        const float e = __half2float(visual_embeds[src_base + d]);
        hidden_inout[dst_base + d] = __float2half_rn(h + e);
    }
}

// =========================================================================
// 4. Exact ViT LayerNorm FP16 (centered FP32 mean/var, optional weight/bias,
//    safe for out == x aliasing, strictly 0 B LMEM)
// =========================================================================
__device__ __forceinline__ float vit_warp_reduce_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ float vit_block_reduce_sum_256(float v, float* smem_warps) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    v = vit_warp_reduce_sum(v);
    if (lane == 0) {
        smem_warps[warp] = v;
    }
    __syncthreads();
    float total = 0.0f;
    if (warp == 0) {
        const float wv = (lane < kVitNormWarps) ? smem_warps[lane] : 0.0f;
        total = vit_warp_reduce_sum(wv);
    }
    return total;
}

__device__ __forceinline__ uint32_t layernorm_affine_half2(
    float2 centered,
    float rstd,
    bool has_weight,
    uint32_t w_u32,
    bool has_bias,
    uint32_t b_u32) {
    const float2 w =
        has_weight ? __half22float2(u32_to_half2(w_u32)) : make_float2(1.0f, 1.0f);
    const float2 b =
        has_bias ? __half22float2(u32_to_half2(b_u32)) : make_float2(0.0f, 0.0f);
    return half2_to_u32(__float22half2_rn(make_float2(
        fmaf(centered.x * rstd, w.x, b.x),
        fmaf(centered.y * rstd, w.y, b.y))));
}

__global__ __launch_bounds__(kVitNormThreads)
void vit_layernorm_fp16_vec8_singlepass_kernel(
    const uint4* x,
    const uint4* __restrict__ weight,
    const uint4* __restrict__ bias,
    uint4* out,
    int64_t num_rows,
    int32_t hidden_size,
    float eps) {
    __shared__ float s_warps[kVitNormWarps];
    __shared__ float s_mean;
    __shared__ float s_rstd;

    const int32_t hidden_vec8 = hidden_size >> 3;
    const int32_t tid = threadIdx.x;
    const bool active = (tid < hidden_vec8);
    const bool has_weight = (weight != nullptr);
    const bool has_bias = (bias != nullptr);
    const float inv_h = 1.0f / static_cast<float>(hidden_size);

    for (int64_t row = static_cast<int64_t>(blockIdx.x);
         row < num_rows;
         row += static_cast<int64_t>(gridDim.x)) {
        float2 p0 = make_float2(0.0f, 0.0f);
        float2 p1 = make_float2(0.0f, 0.0f);
        float2 p2 = make_float2(0.0f, 0.0f);
        float2 p3 = make_float2(0.0f, 0.0f);
        float sum = 0.0f;

        if (active) {
            const uint4 raw = x[row * hidden_vec8 + tid];
            p0 = __half22float2(u32_to_half2(raw.x));
            p1 = __half22float2(u32_to_half2(raw.y));
            p2 = __half22float2(u32_to_half2(raw.z));
            p3 = __half22float2(u32_to_half2(raw.w));
            sum = (p0.x + p0.y) + (p1.x + p1.y) + (p2.x + p2.y) + (p3.x + p3.y);
        }

        const float total_sum = vit_block_reduce_sum_256(sum, s_warps);
        if (tid == 0) {
            s_mean = total_sum * inv_h;
        }
        __syncthreads();

        const float mean = s_mean;
        float var_sq = 0.0f;
        if (active) {
            p0.x -= mean;
            p0.y -= mean;
            p1.x -= mean;
            p1.y -= mean;
            p2.x -= mean;
            p2.y -= mean;
            p3.x -= mean;
            p3.y -= mean;
            var_sq = (p0.x * p0.x + p0.y * p0.y) + (p1.x * p1.x + p1.y * p1.y) +
                     (p2.x * p2.x + p2.y * p2.y) + (p3.x * p3.x + p3.y * p3.y);
        }

        const float total_var = vit_block_reduce_sum_256(var_sq, s_warps);
        if (tid == 0) {
            s_rstd = rsqrtf(total_var * inv_h + eps);
        }
        __syncthreads();

        if (active) {
            const float rstd = s_rstd;
            const uint4 wraw = has_weight ? weight[tid] : make_uint4(0u, 0u, 0u, 0u);
            const uint4 braw = has_bias ? bias[tid] : make_uint4(0u, 0u, 0u, 0u);
            uint4 res;
            res.x = layernorm_affine_half2(p0, rstd, has_weight, wraw.x, has_bias, braw.x);
            res.y = layernorm_affine_half2(p1, rstd, has_weight, wraw.y, has_bias, braw.y);
            res.z = layernorm_affine_half2(p2, rstd, has_weight, wraw.z, has_bias, braw.z);
            res.w = layernorm_affine_half2(p3, rstd, has_weight, wraw.w, has_bias, braw.w);
            out[row * hidden_vec8 + tid] = res;
        }
        __syncthreads();
    }
}

__global__ __launch_bounds__(kVitNormThreads)
void vit_layernorm_fp16_vec8_twopass_kernel(
    const uint4* x,
    const uint4* __restrict__ weight,
    const uint4* __restrict__ bias,
    uint4* out,
    int64_t num_rows,
    int32_t hidden_size,
    float eps) {
    __shared__ float s_warps[kVitNormWarps];
    __shared__ float s_mean;
    __shared__ float s_rstd;

    const int32_t hidden_vec8 = hidden_size >> 3;
    const int32_t tid = threadIdx.x;
    const bool has_weight = (weight != nullptr);
    const bool has_bias = (bias != nullptr);
    const float inv_h = 1.0f / static_cast<float>(hidden_size);

    for (int64_t row = static_cast<int64_t>(blockIdx.x);
         row < num_rows;
         row += static_cast<int64_t>(gridDim.x)) {
        const uint4* x_row = x + row * hidden_vec8;
        uint4* out_row = out + row * hidden_vec8;

        float sum = 0.0f;
        for (int32_t i = tid; i < hidden_vec8; i += kVitNormThreads) {
            const uint4 raw = x_row[i];
            const float2 p0 = __half22float2(u32_to_half2(raw.x));
            const float2 p1 = __half22float2(u32_to_half2(raw.y));
            const float2 p2 = __half22float2(u32_to_half2(raw.z));
            const float2 p3 = __half22float2(u32_to_half2(raw.w));
            sum += (p0.x + p0.y) + (p1.x + p1.y) + (p2.x + p2.y) + (p3.x + p3.y);
        }
        const float total_sum = vit_block_reduce_sum_256(sum, s_warps);
        if (tid == 0) {
            s_mean = total_sum * inv_h;
        }
        __syncthreads();

        const float mean = s_mean;
        float var_sq = 0.0f;
        for (int32_t i = tid; i < hidden_vec8; i += kVitNormThreads) {
            const uint4 raw = x_row[i];
            const float2 p0 = __half22float2(u32_to_half2(raw.x));
            const float2 p1 = __half22float2(u32_to_half2(raw.y));
            const float2 p2 = __half22float2(u32_to_half2(raw.z));
            const float2 p3 = __half22float2(u32_to_half2(raw.w));
            const float d0x = p0.x - mean;
            const float d0y = p0.y - mean;
            const float d1x = p1.x - mean;
            const float d1y = p1.y - mean;
            const float d2x = p2.x - mean;
            const float d2y = p2.y - mean;
            const float d3x = p3.x - mean;
            const float d3y = p3.y - mean;
            var_sq += (d0x * d0x + d0y * d0y) + (d1x * d1x + d1y * d1y) +
                      (d2x * d2x + d2y * d2y) + (d3x * d3x + d3y * d3y);
        }
        const float total_var = vit_block_reduce_sum_256(var_sq, s_warps);
        if (tid == 0) {
            s_rstd = rsqrtf(total_var * inv_h + eps);
        }
        __syncthreads();

        const float rstd = s_rstd;
        for (int32_t i = tid; i < hidden_vec8; i += kVitNormThreads) {
            const uint4 raw = x_row[i];
            const uint4 wraw = has_weight ? weight[i] : make_uint4(0u, 0u, 0u, 0u);
            const uint4 braw = has_bias ? bias[i] : make_uint4(0u, 0u, 0u, 0u);
            const float2 p0 = __half22float2(u32_to_half2(raw.x));
            const float2 p1 = __half22float2(u32_to_half2(raw.y));
            const float2 p2 = __half22float2(u32_to_half2(raw.z));
            const float2 p3 = __half22float2(u32_to_half2(raw.w));
            uint4 res;
            res.x = layernorm_affine_half2(
                make_float2(p0.x - mean, p0.y - mean), rstd, has_weight, wraw.x, has_bias, braw.x);
            res.y = layernorm_affine_half2(
                make_float2(p1.x - mean, p1.y - mean), rstd, has_weight, wraw.y, has_bias, braw.y);
            res.z = layernorm_affine_half2(
                make_float2(p2.x - mean, p2.y - mean), rstd, has_weight, wraw.z, has_bias, braw.z);
            res.w = layernorm_affine_half2(
                make_float2(p3.x - mean, p3.y - mean), rstd, has_weight, wraw.w, has_bias, braw.w);
            out_row[i] = res;
        }
        __syncthreads();
    }
}

__global__ __launch_bounds__(kVitNormThreads)
void vit_layernorm_fp16_scalar_kernel(
    const __half* x,
    const __half* __restrict__ weight,
    const __half* __restrict__ bias,
    __half* out,
    int64_t num_rows,
    int32_t hidden_size,
    float eps) {
    __shared__ float s_warps[kVitNormWarps];
    __shared__ float s_mean;
    __shared__ float s_rstd;

    const int32_t tid = threadIdx.x;
    const float inv_h = 1.0f / static_cast<float>(hidden_size);

    for (int64_t row = static_cast<int64_t>(blockIdx.x);
         row < num_rows;
         row += static_cast<int64_t>(gridDim.x)) {
        const __half* x_row = x + row * hidden_size;
        __half* out_row = out + row * hidden_size;

        float sum = 0.0f;
        for (int32_t i = tid; i < hidden_size; i += kVitNormThreads) {
            sum += __half2float(x_row[i]);
        }
        const float total_sum = vit_block_reduce_sum_256(sum, s_warps);
        if (tid == 0) {
            s_mean = total_sum * inv_h;
        }
        __syncthreads();

        const float mean = s_mean;
        float var_sq = 0.0f;
        for (int32_t i = tid; i < hidden_size; i += kVitNormThreads) {
            const float d = __half2float(x_row[i]) - mean;
            var_sq += d * d;
        }
        const float total_var = vit_block_reduce_sum_256(var_sq, s_warps);
        if (tid == 0) {
            s_rstd = rsqrtf(total_var * inv_h + eps);
        }
        __syncthreads();

        const float rstd = s_rstd;
        for (int32_t i = tid; i < hidden_size; i += kVitNormThreads) {
            const float d = __half2float(x_row[i]) - mean;
            const float w = (weight != nullptr) ? __half2float(weight[i]) : 1.0f;
            const float b = (bias != nullptr) ? __half2float(bias[i]) : 0.0f;
            out_row[i] = __float2half_rn(fmaf(d * rstd, w, b));
        }
        __syncthreads();
    }
}

// =========================================================================
// 5. Fused In-Place Optional Bias Add + GELU FP16 (strictly 0 B LMEM)
//    ACT_MODE: 0 = identity (bias only), 1 = gelu_pytorch_tanh, 2 = gelu_exact
// =========================================================================
template <int ACT_MODE>
__device__ __forceinline__ float vit_apply_act_f32(float x) {
    if constexpr (ACT_MODE == 1) {
        constexpr float kSqrt2OverPi = 0.7978845608028654f;
        constexpr float kGeluCoeff = 0.044715f;
        const float x3 = x * x * x;
        return 0.5f * x * (1.0f + tanhf(kSqrt2OverPi * fmaf(kGeluCoeff, x3, x)));
    } else if constexpr (ACT_MODE == 2) {
        constexpr float kInvSqrt2 = 0.7071067811865475f;
        return 0.5f * x * (1.0f + erff(x * kInvSqrt2));
    } else {
        return x;
    }
}

template <int ACT_MODE>
__device__ __forceinline__ uint32_t bias_act_half2(
    uint32_t x_u32,
    bool has_bias,
    uint32_t b_u32) {
    const float2 fx = __half22float2(u32_to_half2(x_u32));
    const float2 fb =
        has_bias ? __half22float2(u32_to_half2(b_u32)) : make_float2(0.0f, 0.0f);
    const float y0 = vit_apply_act_f32<ACT_MODE>(fx.x + fb.x);
    const float y1 = vit_apply_act_f32<ACT_MODE>(fx.y + fb.y);
    return half2_to_u32(__float22half2_rn(make_float2(y0, y1)));
}

template <int ACT_MODE>
__global__ __launch_bounds__(kVitElemThreads)
void vit_bias_act_fp16_vec8_kernel(
    uint4* __restrict__ x_inout,
    const uint4* __restrict__ bias,
    int64_t num_rows,
    int32_t cols_vec8) {
    const int32_t col_start = static_cast<int32_t>(blockIdx.y) * kVitElemThreads + threadIdx.x;
    const int32_t col_step = static_cast<int32_t>(gridDim.y) * kVitElemThreads;
    const bool has_bias = (bias != nullptr);

    for (int64_t r = static_cast<int64_t>(blockIdx.x);
         r < num_rows;
         r += static_cast<int64_t>(gridDim.x)) {
        uint4* row = x_inout + r * cols_vec8;
        for (int32_t v = col_start; v < cols_vec8; v += col_step) {
            const uint4 xraw = row[v];
            const uint4 braw = has_bias ? bias[v] : make_uint4(0u, 0u, 0u, 0u);
            uint4 res;
            res.x = bias_act_half2<ACT_MODE>(xraw.x, has_bias, braw.x);
            res.y = bias_act_half2<ACT_MODE>(xraw.y, has_bias, braw.y);
            res.z = bias_act_half2<ACT_MODE>(xraw.z, has_bias, braw.z);
            res.w = bias_act_half2<ACT_MODE>(xraw.w, has_bias, braw.w);
            row[v] = res;
        }
    }
}

template <int ACT_MODE>
__global__ __launch_bounds__(kVitElemThreads)
void vit_bias_act_fp16_scalar_kernel(
    __half* __restrict__ x_inout,
    const __half* __restrict__ bias,
    int64_t num_rows,
    int32_t cols) {
    const int32_t col_start = static_cast<int32_t>(blockIdx.y) * kVitElemThreads + threadIdx.x;
    const int32_t col_step = static_cast<int32_t>(gridDim.y) * kVitElemThreads;

    for (int64_t r = static_cast<int64_t>(blockIdx.x);
         r < num_rows;
         r += static_cast<int64_t>(gridDim.x)) {
        __half* row = x_inout + r * cols;
        for (int32_t c = col_start; c < cols; c += col_step) {
            const float x = __half2float(row[c]);
            const float b = (bias != nullptr) ? __half2float(bias[c]) : 0.0f;
            row[c] = __float2half_rn(vit_apply_act_f32<ACT_MODE>(x + b));
        }
    }
}

template <int ACT_MODE>
Sm75Status launch_vit_bias_act_typed(
    void* x_inout,
    const void* bias,
    int64_t num_rows,
    int32_t cols,
    cudaStream_t cu_stream) {
    const unsigned int grid_x =
        static_cast<unsigned int>(num_rows < 65535 ? num_rows : 65535);
    if ((cols % 8) == 0 && is_aligned_16(x_inout) &&
        (bias == nullptr || is_aligned_16(bias))) {
        const int32_t cols_vec8 = cols >> 3;
        const int32_t gy = (cols_vec8 + kVitElemThreads - 1) / kVitElemThreads;
        const dim3 grid(grid_x, static_cast<unsigned int>(gy < 65535 ? gy : 65535), 1u);
        vit_bias_act_fp16_vec8_kernel<ACT_MODE><<<grid, kVitElemThreads, 0, cu_stream>>>(
            static_cast<uint4*>(x_inout),
            static_cast<const uint4*>(bias),
            num_rows,
            cols_vec8);
    } else {
        const int32_t gy = (cols + kVitElemThreads - 1) / kVitElemThreads;
        const dim3 grid(grid_x, static_cast<unsigned int>(gy < 65535 ? gy : 65535), 1u);
        vit_bias_act_fp16_scalar_kernel<ACT_MODE><<<grid, kVitElemThreads, 0, cu_stream>>>(
            static_cast<__half*>(x_inout),
            static_cast<const __half*>(bias),
            num_rows,
            cols);
    }
    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}

}  // namespace

extern "C" Sm75Status sm75_vit_pos_embed_bilinear_fp16(
    const void* patch_in, const void* pos_table, const int32_t* grid_thw,
    void* out, int32_t num_images, int32_t total_patches,
    int32_t hidden_size, int32_t table_grid_h, int32_t table_grid_w,
    int32_t spatial_merge_size, Sm75Stream stream) {
    if (num_images < 0 || total_patches < 0 || hidden_size <= 0 ||
        table_grid_h <= 0 || table_grid_w <= 0 || spatial_merge_size <= 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (total_patches == 0) {
        return SM75_OK;
    }
    if (!patch_in || !pos_table || !grid_thw || !out || num_images == 0) {
        return SM75_ERR_INVALID_ARG;
    }

    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    const unsigned int grid = static_cast<unsigned int>(total_patches);
    if ((hidden_size % 8) == 0 &&
        is_aligned_16(patch_in) && is_aligned_16(pos_table) && is_aligned_16(out)) {
        vit_pos_embed_bilinear_fp16_vec8_kernel<<<grid, kVitPosThreads, 0, cu_stream>>>(
            static_cast<const uint4*>(patch_in),
            static_cast<const uint4*>(pos_table),
            grid_thw,
            static_cast<uint4*>(out),
            num_images,
            total_patches,
            hidden_size >> 3,
            table_grid_h,
            table_grid_w,
            spatial_merge_size);
    } else {
        vit_pos_embed_bilinear_fp16_scalar_kernel<<<grid, kVitPosThreads, 0, cu_stream>>>(
            static_cast<const __half*>(patch_in),
            static_cast<const __half*>(pos_table),
            grid_thw,
            static_cast<__half*>(out),
            num_images,
            total_patches,
            hidden_size,
            table_grid_h,
            table_grid_w,
            spatial_merge_size);
    }
    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_vit_rope_2d_fp16(
    void* q_inout, void* k_inout, const float* cos_sin_2d,
    int32_t total_patches, int32_t num_heads, int32_t head_dim,
    Sm75Stream stream) {
    if (total_patches < 0 || num_heads <= 0 || head_dim <= 0 || (head_dim % 2) != 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (total_patches == 0) {
        return SM75_OK;
    }
    if (!cos_sin_2d || (!q_inout && !k_inout)) {
        return SM75_ERR_INVALID_ARG;
    }

    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    const unsigned int grid = static_cast<unsigned int>(total_patches);
    vit_rope_2d_fp16_kernel<<<grid, kVitRopeThreads, 0, cu_stream>>>(
        static_cast<__half*>(q_inout),
        static_cast<__half*>(k_inout),
        cos_sin_2d,
        total_patches,
        num_heads,
        head_dim);
    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_vit_deepstack_inject_fp16(
    void* hidden_inout, const void* visual_embeds, const int32_t* visual_token_indices,
    int32_t num_visual_tokens, int32_t hidden_size, Sm75Stream stream) {
    if (num_visual_tokens < 0 || hidden_size <= 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (num_visual_tokens == 0) {
        return SM75_OK;
    }
    if (!hidden_inout || !visual_embeds || !visual_token_indices) {
        return SM75_ERR_INVALID_ARG;
    }

    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    const unsigned int grid = static_cast<unsigned int>(num_visual_tokens);
    if ((hidden_size % 8) == 0 &&
        is_aligned_16(hidden_inout) && is_aligned_16(visual_embeds)) {
        vit_deepstack_inject_fp16_vec8_kernel<<<grid, kVitInjectThreads, 0, cu_stream>>>(
            static_cast<uint4*>(hidden_inout),
            static_cast<const uint4*>(visual_embeds),
            visual_token_indices,
            num_visual_tokens,
            hidden_size >> 3);
    } else {
        vit_deepstack_inject_fp16_scalar_kernel<<<grid, kVitInjectThreads, 0, cu_stream>>>(
            static_cast<__half*>(hidden_inout),
            static_cast<const __half*>(visual_embeds),
            visual_token_indices,
            num_visual_tokens,
            hidden_size);
    }
    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_vit_layernorm_fp16(
    const void* x, const void* weight, const void* bias, void* out,
    int64_t num_rows, int32_t hidden_size, float eps, Sm75Stream stream) {
    if (num_rows < 0 || hidden_size <= 0 || !(eps >= 0.0f)) {
        return SM75_ERR_INVALID_ARG;
    }
    if (num_rows == 0) {
        return SM75_OK;
    }
    if (!x || !out) {
        return SM75_ERR_INVALID_ARG;
    }

    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    const unsigned int grid =
        static_cast<unsigned int>(num_rows < 65535 ? num_rows : 65535);
    const bool vec8_ok = (hidden_size % 8) == 0 &&
                         is_aligned_16(x) && is_aligned_16(out) &&
                         (weight == nullptr || is_aligned_16(weight)) &&
                         (bias == nullptr || is_aligned_16(bias));
    if (vec8_ok && (hidden_size >> 3) <= kVitNormThreads) {
        vit_layernorm_fp16_vec8_singlepass_kernel<<<grid, kVitNormThreads, 0, cu_stream>>>(
            static_cast<const uint4*>(x),
            static_cast<const uint4*>(weight),
            static_cast<const uint4*>(bias),
            static_cast<uint4*>(out),
            num_rows,
            hidden_size,
            eps);
    } else if (vec8_ok) {
        vit_layernorm_fp16_vec8_twopass_kernel<<<grid, kVitNormThreads, 0, cu_stream>>>(
            static_cast<const uint4*>(x),
            static_cast<const uint4*>(weight),
            static_cast<const uint4*>(bias),
            static_cast<uint4*>(out),
            num_rows,
            hidden_size,
            eps);
    } else {
        vit_layernorm_fp16_scalar_kernel<<<grid, kVitNormThreads, 0, cu_stream>>>(
            static_cast<const __half*>(x),
            static_cast<const __half*>(weight),
            static_cast<const __half*>(bias),
            static_cast<__half*>(out),
            num_rows,
            hidden_size,
            eps);
    }
    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_vit_bias_act_fp16(
    void* x_inout, const void* bias, int64_t num_rows, int32_t cols,
    int32_t act_mode, Sm75Stream stream) {
    if (num_rows < 0 || cols <= 0 || act_mode < 0 || act_mode > 2) {
        return SM75_ERR_INVALID_ARG;
    }
    if (num_rows == 0) {
        return SM75_OK;
    }
    if (!x_inout) {
        return SM75_ERR_INVALID_ARG;
    }
    if (act_mode == 0 && bias == nullptr) {
        return SM75_OK;
    }

    cudaStream_t cu_stream = static_cast<cudaStream_t>(stream);
    if (act_mode == 0) {
        return launch_vit_bias_act_typed<0>(x_inout, bias, num_rows, cols, cu_stream);
    } else if (act_mode == 1) {
        return launch_vit_bias_act_typed<1>(x_inout, bias, num_rows, cols, cu_stream);
    } else {
        return launch_vit_bias_act_typed<2>(x_inout, bias, num_rows, cols, cu_stream);
    }
}
