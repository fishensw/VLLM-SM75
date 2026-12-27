// SPDX-License-Identifier: Apache-2.0
// Pure C-ABI SM75 Humming AOT GEMM Dispatch Registry & Zero-LMEM Weight Repack.
// ZERO PyTorch / Python headers. Compiles standalone in build_aot.py OR linked
// against codegen_humming_aot.py outputs via SM75_HUMMING_REGISTRY_INC /
// SM75_ENABLE_HUMMING_REGISTRY.

#include "sm75_aot.h"

#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

#ifndef SM75_HUMMING_INT8_GEMM_ARGS_DEFINED
#define SM75_HUMMING_INT8_GEMM_ARGS_DEFINED 1
typedef struct {
    const int8_t*   a;                 /* INT8 [M, K] row-major */
    const float*    as;                /* FP32 [M, K/128] row-major DynamicGroup128 input scales */
    const int8_t*   b;                 /* INT8 [E, K/16, N, 16] Humming flat-weight layout */
    void*           c;                 /* FP16 [M, N] or [M*top_k, N] output */
    const float*    bs;                /* FP32 [E, K/128, N] Humming 8x8-permuted weight scales */
    const uint32_t* sorted_ids;        /* MoE sorted token ids (NULL for dense) */
    const uint32_t* expert_ids;        /* MoE block expert ids (NULL for dense) */
    const uint32_t* num_tokens_padded; /* MoE device scalar (NULL for dense) */
    const uint32_t* expert_layout;     /* MoE expert offsets (NULL for dense) */
    const void*     routed_scale;      /* optional FP32/FP16 routed output scale (NULL for dense) */
    int32_t*        locks;             /* pre-allocated zeroed Stream-K lock buffer */
    uint32_t        shape_m;
    uint32_t        shape_n;
    uint32_t        shape_k;
    uint32_t        num_experts;       /* 0 for dense, >0 for MoE */
    uint32_t        top_k;             /* 1 for dense */
    uint32_t        num_sms;           /* 0 -> auto (56 on T10) */
    int32_t         gemm_kind;         /* SM75_HUMMING_DENSE (0) or SM75_HUMMING_MOE_INDEXED (1) */
    int32_t         use_routed_scale;  /* 0 or 1 */
    int32_t         use_stream_k;      /* 0 or 1 */
    uint32_t        preferred_block_m; /* 0=auto (<=32->16, >32->64), or explicit 16/64 */
} Sm75HummingInt8GemmArgs;
#endif

namespace {

using Sm75HummingLaunchFn = int32_t (*)(
    const void*     a,
    const void*     b,
    void*           c,
    const void*     bs,
    const void*     bs2,
    const uint32_t* sorted_ids,
    const uint32_t* expert_ids,
    const uint32_t* num_tokens_padded,
    const uint32_t* expert_layout,
    const void*     routed_scale,
    int32_t*        locks,
    uint32_t        shape_m,
    uint32_t        top_k,
    uint32_t        num_sms,
    void*           stream);

using Sm75HummingInt8LaunchFn = int32_t (*)(
    const int8_t*   a,
    const float*    as,
    const int8_t*   b,
    void*           c,
    const float*    bs,
    const uint32_t* sorted_ids,
    const uint32_t* expert_ids,
    const uint32_t* num_tokens_padded,
    const uint32_t* expert_layout,
    const void*     routed_scale,
    int32_t*        locks,
    uint32_t        shape_m,
    uint32_t        top_k,
    uint32_t        num_sms,
    void*           stream);

struct Sm75HummingKernelEntry {
    int32_t             gemm_kind;        // Sm75HummingGemmKind
    int32_t             weight_dtype;     // Sm75HummingWeightDType
    uint32_t            num_experts;      // 0 for dense, >0 for MoE
    uint32_t            shape_n;          // logical N
    uint32_t            shape_k;          // logical K
    int32_t             use_routed_scale; // 0 or 1
    int32_t             use_stream_k;     // 0 or 1
    uint32_t            min_m;            // inclusive lower M bound
    uint32_t            max_m;            // inclusive upper M bound (UINT32_MAX = unbounded)
    uint32_t            block_m;
    uint32_t            block_n;
    uint32_t            block_k;
    Sm75HummingLaunchFn launch_fn;
    const char*         symbol_name;
};

struct Sm75HummingInt8KernelEntry {
    int32_t                 gemm_kind;        // Sm75HummingGemmKind
    uint32_t                num_experts;      // 0 for dense, >0 for MoE
    uint32_t                shape_n;          // logical N (N % 64 == 0)
    uint32_t                shape_k;          // logical K (K % 128 == 0)
    int32_t                 use_routed_scale; // 0 or 1
    int32_t                 use_stream_k;     // 0 or 1
    uint32_t                min_m;            // inclusive lower M bound
    uint32_t                max_m;            // inclusive upper M bound (UINT32_MAX = unbounded)
    uint32_t                block_m;
    uint32_t                block_n;
    uint32_t                block_k;
    Sm75HummingInt8LaunchFn launch_fn;
    const char*             symbol_name;
};

#ifdef SM75_HUMMING_REGISTRY_INC
#include SM75_HUMMING_REGISTRY_INC
#elif defined(SM75_ENABLE_HUMMING_REGISTRY)
#include "humming_generated_registry.inc"
#else
static const Sm75HummingKernelEntry kSm75HummingRegistry[] = {
    {0, 0, 0u, 0u, 0u, 0, 0, 0u, 0u, 0u, 0u, 0u, nullptr, nullptr},
};
static constexpr int32_t kSm75HummingRegistryCount = 0;
#endif

#ifndef SM75_HUMMING_INT8_REGISTRY_DEFINED
static const Sm75HummingInt8KernelEntry kSm75HummingInt8Registry[] = {
    {0, 0u, 0u, 0u, 0, 0, 0u, 0u, 0u, 0u, 0u, nullptr, nullptr},
};
static constexpr int32_t kSm75HummingInt8RegistryCount = 0;
#endif

// Optional runtime fallback registry hook so an externally built
// libhumming_sm75_aot.so can register compiled Humming kernels into a
// standalone libvllm_sm75_aot.so without recompiling.
// Capacity bumped to 2048 to hold Qwen4 + Qwen3.8 + Muse-Glimmer full catalogs.
constexpr int32_t kMaxFallbackEntries = 2048;
Sm75HummingKernelEntry g_fallback_registry[kMaxFallbackEntries];
int32_t g_fallback_count = 0;

constexpr int32_t kMaxInt8FallbackEntries = 2048;
Sm75HummingInt8KernelEntry g_int8_fallback_registry[kMaxInt8FallbackEntries];
int32_t g_int8_fallback_count = 0;

// Cached per-device SM count (avoids driver queries inside CUDA Graph capture).
uint32_t g_cached_sm_count[64] = {};

inline uint32_t resolve_sm_count(uint32_t requested_sms, cudaStream_t cu_stream) {
    if (requested_sms > 0u) {
        return requested_sms;
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) {
        return (g_cached_sm_count[0] != 0u) ? g_cached_sm_count[0] : 56u;
    }
    const int slot = dev & 63;
    if (g_cached_sm_count[slot] != 0u) {
        return g_cached_sm_count[slot];
    }
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(cu_stream, &cap_status) == cudaSuccess &&
        cap_status != cudaStreamCaptureStatusNone) {
        return (g_cached_sm_count[0] != 0u) ? g_cached_sm_count[0] : 56u;
    }
    int sm_count = 0;
    if (cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess &&
        sm_count > 0) {
        g_cached_sm_count[slot] = static_cast<uint32_t>(sm_count);
        return g_cached_sm_count[slot];
    }
    return (g_cached_sm_count[0] != 0u) ? g_cached_sm_count[0] : 56u;
}

struct HummingLookupKey {
    int32_t  gemm_kind;
    int32_t  weight_dtype;
    uint32_t num_experts;
    uint32_t shape_m;
    uint32_t shape_n;
    uint32_t shape_k;
    int32_t  use_routed_scale;
    int32_t  use_stream_k;
};

inline bool entry_matches_shape(
    const Sm75HummingKernelEntry& e,
    const HummingLookupKey& key,
    int32_t target_stream_k,
    uint32_t preferred_block_m,
    bool check_m_range) {
    if (e.launch_fn == nullptr ||
        e.gemm_kind != key.gemm_kind ||
        e.weight_dtype != key.weight_dtype ||
        e.num_experts != key.num_experts ||
        e.shape_n != key.shape_n ||
        e.shape_k != key.shape_k ||
        e.use_routed_scale != key.use_routed_scale ||
        e.use_stream_k != target_stream_k) {
        return false;
    }
    if (preferred_block_m != 0u && e.block_m != preferred_block_m) {
        return false;
    }
    if (check_m_range && key.shape_m > 0u) {
        const uint32_t lo = (e.min_m > 0u) ? e.min_m : 1u;
        const uint32_t hi = (e.max_m > 0u) ? e.max_m : UINT32_MAX;
        if (key.shape_m < lo || key.shape_m > hi) {
            return false;
        }
    }
    return true;
}

inline uint32_t entry_m_span(const Sm75HummingKernelEntry& e) {
    const uint32_t lo = (e.min_m > 0u) ? e.min_m : 1u;
    const uint32_t hi = (e.max_m > 0u) ? e.max_m : UINT32_MAX;
    return (hi >= lo) ? (hi - lo) : UINT32_MAX;
}

const Sm75HummingKernelEntry* lookup_kernel_pass(
    const HummingLookupKey& key,
    int32_t target_stream_k,
    uint32_t preferred_block_m,
    bool check_m_range) {
    const Sm75HummingKernelEntry* best = nullptr;
    uint32_t best_span = UINT32_MAX;

    auto consider = [&](const Sm75HummingKernelEntry& e) {
        if (!entry_matches_shape(e, key, target_stream_k, preferred_block_m, check_m_range)) {
            return;
        }
        const uint32_t span = entry_m_span(e);
        if (best == nullptr || span < best_span) {
            best = &e;
            best_span = span;
            return;
        }
        if (span == best_span) {
            // Prefer exact zero-padding K-tile divisibility (e.g. Muse-Glimmer TP8 K=2496 -> bk=64).
            const bool e_k_exact = (e.block_k > 0u) && ((key.shape_k % e.block_k) == 0u);
            const bool b_k_exact = (best->block_k > 0u) && ((key.shape_k % best->block_k) == 0u);
            if (e_k_exact != b_k_exact) {
                if (e_k_exact) {
                    best = &e;
                }
                return;
            }
            // Prefill-only (M >= 33): prefer larger block_m (and larger block_n on tie);
            // Decode (M <= 32) tile selection remains 100% unchanged!
            if (preferred_block_m == 0u && key.shape_m >= 33u) {
                if (e.block_m > best->block_m ||
                    (e.block_m == best->block_m && e.block_n > best->block_n)) {
                    best = &e;
                }
            }
        }
    };

    for (int32_t i = 0; i < kSm75HummingRegistryCount; ++i) {
        consider(kSm75HummingRegistry[i]);
    }
    for (int32_t i = 0; i < g_fallback_count; ++i) {
        consider(g_fallback_registry[i]);
    }
    return best;
}

const Sm75HummingKernelEntry* lookup_humming_kernel(
    const HummingLookupKey& key, uint32_t preferred_block_m, bool has_locks) {
    // 1. Exact stream-K + M-bucket (and preferred_block_m if specified).
    if (const Sm75HummingKernelEntry* e =
            lookup_kernel_pass(key, key.use_stream_k, preferred_block_m, true)) {
        return e;
    }
    // 2. Non-deterministic Stream-K request may use a deterministic (sk=0) kernel
    //    that matches the active M-bucket (e.g., bm=64 prefill tiles use sk=0).
    if (key.use_stream_k == 1) {
        if (const Sm75HummingKernelEntry* e =
                lookup_kernel_pass(key, 0, preferred_block_m, true)) {
            return e;
        }
    }
    // 2b. Dense NVFP4/FP8 fallback when (sk=0, bm=16) is not emitted for this shape:
    //     prefer (sk=1, bm=16) in the active M-bucket whenever a lock buffer is provided.
    if (key.gemm_kind == SM75_HUMMING_DENSE && key.use_stream_k == 0 && has_locks) {
        if (const Sm75HummingKernelEntry* e =
                lookup_kernel_pass(key, 1, preferred_block_m, true)) {
            return e;
        }
    }
    // 3. Relax M-bucket (still strictly respecting preferred_block_m when != 0).
    if (const Sm75HummingKernelEntry* e =
            lookup_kernel_pass(key, key.use_stream_k, preferred_block_m, false)) {
        return e;
    }
    if (key.use_stream_k == 1) {
        if (const Sm75HummingKernelEntry* e =
                lookup_kernel_pass(key, 0, preferred_block_m, false)) {
            return e;
        }
    }
    // 4. Dense NVFP4/FP8 final fallback when (sk=0, bm=16) is absent:
    //    try (sk=1, preferred_block_m) if locks != nullptr, else fall back to (sk=0, bm=64)
    //    (and then any sk=0 / sk=1 dense kernel) instead of returning SM75_ERR_UNSUPPORTED.
    //    Never relax preferred_block_m on MOE_INDEXED because sorted_ids alignment depends on bm.
    if (key.gemm_kind == SM75_HUMMING_DENSE) {
        if (key.use_stream_k == 0 && has_locks) {
            if (const Sm75HummingKernelEntry* e =
                    lookup_kernel_pass(key, 1, preferred_block_m, false)) {
                return e;
            }
        }
        if (preferred_block_m != 0u) {
            if (const Sm75HummingKernelEntry* e =
                    lookup_kernel_pass(key, 0, 64u, false)) {
                return e;
            }
            if (const Sm75HummingKernelEntry* e =
                    lookup_kernel_pass(key, 0, 0u, false)) {
                return e;
            }
            if (has_locks) {
                if (const Sm75HummingKernelEntry* e =
                        lookup_kernel_pass(key, 1, 0u, false)) {
                    return e;
                }
            }
        }
    }
    return nullptr;
}

struct HummingInt8LookupKey {
    int32_t  gemm_kind;
    uint32_t num_experts;
    uint32_t shape_m;
    uint32_t shape_n;
    uint32_t shape_k;
    int32_t  use_routed_scale;
    int32_t  use_stream_k;
};

inline bool int8_entry_matches_shape(
    const Sm75HummingInt8KernelEntry& e,
    const HummingInt8LookupKey& key,
    int32_t target_stream_k,
    uint32_t preferred_block_m,
    bool check_m_range) {
    if (e.launch_fn == nullptr ||
        e.gemm_kind != key.gemm_kind ||
        e.num_experts != key.num_experts ||
        e.shape_n != key.shape_n ||
        e.shape_k != key.shape_k ||
        e.use_routed_scale != key.use_routed_scale ||
        e.use_stream_k != target_stream_k) {
        return false;
    }
    if (preferred_block_m != 0u && e.block_m != preferred_block_m) {
        return false;
    }
    if (check_m_range && key.shape_m > 0u) {
        const uint32_t lo = (e.min_m > 0u) ? e.min_m : 1u;
        const uint32_t hi = (e.max_m > 0u) ? e.max_m : UINT32_MAX;
        if (key.shape_m < lo || key.shape_m > hi) {
            return false;
        }
    }
    return true;
}

inline uint32_t int8_entry_m_span(const Sm75HummingInt8KernelEntry& e) {
    const uint32_t lo = (e.min_m > 0u) ? e.min_m : 1u;
    const uint32_t hi = (e.max_m > 0u) ? e.max_m : UINT32_MAX;
    return (hi >= lo) ? (hi - lo) : UINT32_MAX;
}

const Sm75HummingInt8KernelEntry* lookup_int8_kernel_pass(
    const HummingInt8LookupKey& key,
    int32_t target_stream_k,
    uint32_t preferred_block_m,
    bool check_m_range) {
    const Sm75HummingInt8KernelEntry* best = nullptr;
    uint32_t best_span = UINT32_MAX;
    const uint32_t bm64_thresh =
        (key.gemm_kind == SM75_HUMMING_DENSE) ? 33u : 257u;

    auto consider = [&](const Sm75HummingInt8KernelEntry& e) {
        if (!int8_entry_matches_shape(e, key, target_stream_k, preferred_block_m, check_m_range)) {
            return;
        }
        const uint32_t span = int8_entry_m_span(e);
        if (best == nullptr || span < best_span ||
            (span == best_span && preferred_block_m == 0u &&
             ((key.shape_m >= bm64_thresh && e.block_m > best->block_m) ||
              (key.shape_m < bm64_thresh && e.block_m < best->block_m)))) {
            best = &e;
            best_span = span;
        }
    };

    for (int32_t i = 0; i < kSm75HummingInt8RegistryCount; ++i) {
        consider(kSm75HummingInt8Registry[i]);
    }
    for (int32_t i = 0; i < g_int8_fallback_count; ++i) {
        consider(g_int8_fallback_registry[i]);
    }
    return best;
}

const Sm75HummingInt8KernelEntry* lookup_humming_int8_kernel(
    const HummingInt8LookupKey& key, uint32_t preferred_block_m) {
    // 1. Exact stream-K + M-bucket (and preferred_block_m if specified).
    if (const Sm75HummingInt8KernelEntry* e =
            lookup_int8_kernel_pass(key, key.use_stream_k, preferred_block_m, true)) {
        return e;
    }
    // 2. Non-deterministic Stream-K request may fall back to a deterministic (sk=0) kernel
    //    matching the active M-bucket when no sk=1 kernel is registered for the shape.
    if (key.use_stream_k == 1) {
        if (const Sm75HummingInt8KernelEntry* e =
                lookup_int8_kernel_pass(key, 0, preferred_block_m, true)) {
            return e;
        }
    }
    // 3. Relax M-bucket (still strictly respecting preferred_block_m when != 0).
    if (const Sm75HummingInt8KernelEntry* e =
            lookup_int8_kernel_pass(key, key.use_stream_k, preferred_block_m, false)) {
        return e;
    }
    if (key.use_stream_k == 1) {
        if (const Sm75HummingInt8KernelEntry* e =
                lookup_int8_kernel_pass(key, 0, preferred_block_m, false)) {
            return e;
        }
    }
    return nullptr;
}

// =========================================================================
// Pure SM75 Zero-LMEM Weight Repack Kernels (pack_size_k = 16, tile_n = 64)
// Repacks Safetensors row-major [E, N, K_packed] into Humming's SM75
// MMA m16n8k16 B-fragment tiled int32 layout [E, K/16, N*16*bits/32].
// Strictly register-scalar arithmetic + SMEM staging -> LOCAL == 0 B.
// =========================================================================

__global__ void __launch_bounds__(128, 4)
humming_repack_w4_sm75_kernel(
    const uint32_t* __restrict__ src,
    uint32_t* __restrict__ dst,
    int32_t shape_n,
    int32_t shape_k) {
    // 64 rows x 2 uint32 words (16 x 4-bit weights per row); stride 3 avoids SMEM bank conflicts.
    __shared__ uint32_t s_tile[64][3];
    // Warp-coalesced output staging: 128 uint32 words = 512 B per 16x64 tile.
    __shared__ uint32_t s_out[128];

    const int32_t n_tile = static_cast<int32_t>(blockIdx.x);
    const int32_t k_tile = static_cast<int32_t>(blockIdx.y);
    const int32_t expert = static_cast<int32_t>(blockIdx.z);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);

    const int32_t k_tiles = shape_k >> 4;
    const int64_t k_words = static_cast<int64_t>(shape_k) >> 3; // 8 nibbles per uint32

    // Phase 1: Load 16x64 tile from [E, N, K/8] into SMEM.
    const int32_t row_local = tid >> 1;      // 0..63
    const int32_t k_word_local = tid & 1;    // 0 (k=0..7) or 1 (k=8..15)
    const int32_t n_global = n_tile * 64 + row_local;
    const int64_t src_off =
        (static_cast<int64_t>(expert) * shape_n + n_global) * k_words +
        (static_cast<int64_t>(k_tile) * 2 + k_word_local);
    s_tile[row_local][k_word_local] = src[src_off];
    __syncthreads();

    // Phase 2: Register-only MMA m16n8k16 4-bit B-fragment interleave {0,2,4,6,1,3,5,7}.
    const int32_t warp = tid >> 5;           // 0..3
    const int32_t lane = tid & 31;           // 0..31
    const int32_t tc_col = lane >> 2;        // 0..7
    const int32_t tc_row = (lane & 3) * 2;   // 0, 2, 4, 6
    const int32_t cur_n0 = warp * 16 + tc_col;
    const int32_t cur_n1 = cur_n0 + 8;

    const uint32_t w0_lo = s_tile[cur_n0][0];
    const uint32_t w0_hi = s_tile[cur_n0][1];
    const uint32_t w1_lo = s_tile[cur_n1][0];
    const uint32_t w1_hi = s_tile[cur_n1][1];

    const uint32_t sh = static_cast<uint32_t>(tc_row * 4);
    const uint32_t v0 = (w0_lo >> sh) & 0xFu;
    const uint32_t v1 = (w0_lo >> (sh + 4u)) & 0xFu;
    const uint32_t v2 = (w0_hi >> sh) & 0xFu;
    const uint32_t v3 = (w0_hi >> (sh + 4u)) & 0xFu;
    const uint32_t v4 = (w1_lo >> sh) & 0xFu;
    const uint32_t v5 = (w1_lo >> (sh + 4u)) & 0xFu;
    const uint32_t v6 = (w1_hi >> sh) & 0xFu;
    const uint32_t v7 = (w1_hi >> (sh + 4u)) & 0xFu;

    const uint32_t packed =
        (v0 <<  0) | (v2 <<  4) | (v4 <<  8) | (v6 << 12) |
        (v1 << 16) | (v3 << 20) | (v5 << 24) | (v7 << 28);

    s_out[lane * 4 + warp] = packed;
    __syncthreads();

    // Phase 3: Warp-coalesced 128-byte stores to [E, K/16, N*2].
    const int64_t dst_k_stride = static_cast<int64_t>(shape_n) * 2;
    const int64_t dst_base =
        (static_cast<int64_t>(expert) * k_tiles + k_tile) * dst_k_stride +
        static_cast<int64_t>(n_tile) * 128;
    dst[dst_base + tid] = s_out[tid];
}

__global__ void __launch_bounds__(128, 4)
humming_repack_w8_sm75_kernel(
    const uint32_t* __restrict__ src,
    uint32_t* __restrict__ dst,
    int32_t shape_n,
    int32_t shape_k) {
    // 64 rows x 4 uint32 words (16 x 8-bit FP8 weights per row); stride 5 avoids bank conflicts.
    __shared__ uint32_t s_tile[64][5];
    // Warp-coalesced output staging: 256 uint32 words = 1024 B per 16x64 tile.
    __shared__ uint32_t s_out[256];

    const int32_t n_tile = static_cast<int32_t>(blockIdx.x);
    const int32_t k_tile = static_cast<int32_t>(blockIdx.y);
    const int32_t expert = static_cast<int32_t>(blockIdx.z);
    const int32_t tid = static_cast<int32_t>(threadIdx.x);

    const int32_t k_tiles = shape_k >> 4;
    const int64_t k_words = static_cast<int64_t>(shape_k) >> 2; // 4 FP8 bytes per uint32

    // Phase 1: Load 16x64 tile from [E, N, K/4] into SMEM.
    const int32_t row_local = tid >> 1;      // 0..63
    const int32_t half_k = tid & 1;          // 0 (words 0,1) or 1 (words 2,3)
    const int32_t n_global = n_tile * 64 + row_local;
    const int64_t src_off =
        (static_cast<int64_t>(expert) * shape_n + n_global) * k_words +
        (static_cast<int64_t>(k_tile) * 4 + half_k * 2);
    s_tile[row_local][half_k * 2 + 0] = src[src_off + 0];
    s_tile[row_local][half_k * 2 + 1] = src[src_off + 1];
    __syncthreads();

    // Phase 2: Register-only MMA m16n8k16 8-bit B-fragment interleave {0,2,1,3}.
    const int32_t warp = tid >> 5;           // 0..3
    const int32_t lane = tid & 31;           // 0..31
    const int32_t tc_col = lane >> 2;        // 0..7
    const int32_t tc_row = (lane & 3) * 2;   // 0, 2, 4, 6
    const int32_t cur_n0 = warp * 16 + tc_col;
    const int32_t cur_n1 = cur_n0 + 8;

    const int32_t k_word_lo = tc_row >> 2;   // 0 or 1
    const int32_t k_word_hi = k_word_lo + 2; // 2 or 3
    const uint32_t sh = static_cast<uint32_t>((tc_row & 3) * 8);

    const uint32_t w0_lo = s_tile[cur_n0][k_word_lo];
    const uint32_t w0_hi = s_tile[cur_n0][k_word_hi];
    const uint32_t w1_lo = s_tile[cur_n1][k_word_lo];
    const uint32_t w1_hi = s_tile[cur_n1][k_word_hi];

    const uint32_t b0 = (w0_lo >> sh) & 0xFFu;
    const uint32_t b1 = (w0_lo >> (sh + 8u)) & 0xFFu;
    const uint32_t b2 = (w0_hi >> sh) & 0xFFu;
    const uint32_t b3 = (w0_hi >> (sh + 8u)) & 0xFFu;
    const uint32_t b4 = (w1_lo >> sh) & 0xFFu;
    const uint32_t b5 = (w1_lo >> (sh + 8u)) & 0xFFu;
    const uint32_t b6 = (w1_hi >> sh) & 0xFFu;
    const uint32_t b7 = (w1_hi >> (sh + 8u)) & 0xFFu;

    const uint32_t res1 = (b0 << 0) | (b2 << 8) | (b1 << 16) | (b3 << 24);
    const uint32_t res2 = (b4 << 0) | (b6 << 8) | (b5 << 16) | (b7 << 24);

    s_out[lane * 8 + warp * 2 + 0] = res1;
    s_out[lane * 8 + warp * 2 + 1] = res2;
    __syncthreads();

    // Phase 3: Warp-coalesced 128-byte stores to [E, K/16, N*4].
    const int64_t dst_k_stride = static_cast<int64_t>(shape_n) * 4;
    const int64_t dst_base =
        (static_cast<int64_t>(expert) * k_tiles + k_tile) * dst_k_stride +
        static_cast<int64_t>(n_tile) * 256;
    dst[dst_base + tid]       = s_out[tid];
    dst[dst_base + tid + 128] = s_out[tid + 128];
}

} // namespace

// Optional dynamic registration hook for sidecar Humming AOT shared objects.
extern "C" Sm75Status sm75_humming_register_fallback_kernel(
    int32_t gemm_kind,
    int32_t weight_dtype,
    uint32_t num_experts,
    uint32_t shape_n,
    uint32_t shape_k,
    int32_t use_routed_scale,
    int32_t use_stream_k,
    uint32_t block_m,
    uint32_t block_n,
    uint32_t block_k,
    void* launch_fn_ptr,
    const char* symbol_name) {
    if (launch_fn_ptr == nullptr || shape_n == 0u || shape_k == 0u) {
        return SM75_ERR_INVALID_ARG;
    }
    if (gemm_kind != SM75_HUMMING_DENSE && gemm_kind != SM75_HUMMING_MOE_INDEXED) {
        return SM75_ERR_INVALID_ARG;
    }
    if (weight_dtype != SM75_HUMMING_W_FP8_E4M3 &&
        weight_dtype != SM75_HUMMING_W_NVFP4_E2M1) {
        return SM75_ERR_INVALID_ARG;
    }
    if (use_routed_scale != 0 && use_routed_scale != 1) {
        return SM75_ERR_INVALID_ARG;
    }
    if (use_stream_k != 0 && use_stream_k != 1) {
        return SM75_ERR_INVALID_ARG;
    }
    Sm75HummingLaunchFn fn = reinterpret_cast<Sm75HummingLaunchFn>(launch_fn_ptr);
    const uint32_t min_m =
        (block_m >= 64u) ? ((gemm_kind == SM75_HUMMING_DENSE) ? 33u : 257u) : 1u;
    const uint32_t max_m =
        (block_m >= 64u) ? UINT32_MAX : ((gemm_kind == SM75_HUMMING_DENSE) ? 32u : 256u);

    // Replace existing matching dynamic entry in place if re-registered
    // (match block_k too so a bk=64 entry for K=2496 is never clobbered by a padded bk=128 entry).
    for (int32_t i = 0; i < g_fallback_count; ++i) {
        Sm75HummingKernelEntry& e = g_fallback_registry[i];
        if (e.gemm_kind == gemm_kind &&
            e.weight_dtype == weight_dtype &&
            e.num_experts == num_experts &&
            e.shape_n == shape_n &&
            e.shape_k == shape_k &&
            e.use_routed_scale == use_routed_scale &&
            e.use_stream_k == use_stream_k &&
            e.block_m == block_m &&
            e.block_k == block_k) {
            e.min_m = min_m;
            e.max_m = max_m;
            e.block_n = block_n;
            e.block_k = block_k;
            e.launch_fn = fn;
            e.symbol_name = symbol_name;
            return SM75_OK;
        }
    }
    if (g_fallback_count >= kMaxFallbackEntries) {
        return SM75_ERR_UNSUPPORTED;
    }
    g_fallback_registry[g_fallback_count++] = Sm75HummingKernelEntry{
        gemm_kind,
        weight_dtype,
        num_experts,
        shape_n,
        shape_k,
        use_routed_scale,
        use_stream_k,
        min_m,
        max_m,
        block_m,
        block_n,
        block_k,
        fn,
        symbol_name,
    };
    return SM75_OK;
}

extern "C" int32_t sm75_humming_registered_kernel_count(void) {
    return kSm75HummingRegistryCount + g_fallback_count;
}

extern "C" uint32_t sm75_humming_select_block_m(
    int32_t gemm_kind,
    int32_t weight_dtype,
    uint32_t num_experts,
    uint32_t shape_m,
    uint32_t shape_n,
    uint32_t shape_k,
    int32_t use_routed_scale,
    int32_t use_stream_k) {
    if (shape_n == 0u || shape_k == 0u) {
        return 0u;
    }
    const HummingLookupKey key{
        gemm_kind,
        weight_dtype,
        num_experts,
        shape_m > 0u ? shape_m : 1u,
        shape_n,
        shape_k,
        use_routed_scale,
        use_stream_k,
    };
    const Sm75HummingKernelEntry* entry =
        lookup_humming_kernel(key, 0u, use_stream_k != 0);
    return (entry != nullptr) ? entry->block_m : 0u;
}

extern "C" Sm75Status sm75_humming_gemm_bm(
    const Sm75HummingGemmArgs* args, uint32_t preferred_block_m, Sm75Stream stream) {
    if (args == nullptr || args->a == nullptr || args->b == nullptr ||
        args->c == nullptr || args->bs == nullptr) {
        return SM75_ERR_INVALID_ARG;
    }
    if (args->gemm_kind != SM75_HUMMING_DENSE &&
        args->gemm_kind != SM75_HUMMING_MOE_INDEXED) {
        return SM75_ERR_INVALID_ARG;
    }
    if (args->weight_dtype != SM75_HUMMING_W_FP8_E4M3 &&
        args->weight_dtype != SM75_HUMMING_W_NVFP4_E2M1) {
        return SM75_ERR_INVALID_ARG;
    }
    if (args->shape_n == 0u || args->shape_k == 0u) {
        return SM75_ERR_INVALID_ARG;
    }
    if ((args->use_routed_scale != 0 && args->use_routed_scale != 1) ||
        (args->use_stream_k != 0 && args->use_stream_k != 1)) {
        return SM75_ERR_INVALID_ARG;
    }
    if (args->weight_dtype == SM75_HUMMING_W_NVFP4_E2M1 && args->bs2 == nullptr) {
        return SM75_ERR_INVALID_ARG;
    }

    uint32_t top_k = args->top_k;
    if (args->gemm_kind == SM75_HUMMING_DENSE) {
        if (args->num_experts != 0u || args->use_routed_scale != 0) {
            return SM75_ERR_INVALID_ARG;
        }
        if (top_k == 0u) {
            top_k = 1u;
        } else if (top_k != 1u) {
            return SM75_ERR_INVALID_ARG;
        }
    } else {
        if (args->num_experts == 0u || top_k == 0u) {
            return SM75_ERR_INVALID_ARG;
        }
        if (args->sorted_ids == nullptr || args->expert_ids == nullptr ||
            args->num_tokens_padded == nullptr) {
            return SM75_ERR_INVALID_ARG;
        }
        if (args->use_routed_scale != 0 && args->routed_scale == nullptr) {
            return SM75_ERR_INVALID_ARG;
        }
    }

    if (args->shape_m == 0u) {
        return SM75_OK;
    }

    const HummingLookupKey key{
        args->gemm_kind,
        args->weight_dtype,
        args->num_experts,
        args->shape_m,
        args->shape_n,
        args->shape_k,
        args->use_routed_scale,
        args->use_stream_k,
    };
    const Sm75HummingKernelEntry* entry =
        lookup_humming_kernel(key, preferred_block_m, args->locks != nullptr);
    if (entry == nullptr) {
        return SM75_ERR_UNSUPPORTED;
    }
    if (entry->use_stream_k != 0 && args->locks == nullptr) {
        return SM75_ERR_INVALID_ARG;
    }

    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    const uint32_t num_sms = resolve_sm_count(args->num_sms, cu_stream);
    const int32_t rc = entry->launch_fn(
        args->a,
        args->b,
        args->c,
        args->bs,
        args->bs2,
        args->sorted_ids,
        args->expert_ids,
        args->num_tokens_padded,
        args->expert_layout,
        args->routed_scale,
        args->locks,
        args->shape_m,
        top_k,
        num_sms,
        stream);
    return rc == 0 ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_humming_gemm(
    const Sm75HummingGemmArgs* args, Sm75Stream stream) {
    // Preserve 100% backward compatibility: legacy sm75_humming_gemm keeps MoE
    // indexed calls pinned to block_m=16 (matching legacy block_size=16 align),
    // while dense calls automatically benefit from M-bucketed bm=16 / bm=64 tiles.
    const uint32_t preferred_block_m =
        (args != nullptr && args->gemm_kind == SM75_HUMMING_MOE_INDEXED) ? 16u : 0u;
    return sm75_humming_gemm_bm(args, preferred_block_m, stream);
}

extern "C" Sm75Status sm75_humming_repack_weight(
    const Sm75HummingRepackArgs* args, Sm75Stream stream) {
    if (args == nullptr || args->src_weight == nullptr || args->dst_repacked == nullptr) {
        return SM75_ERR_INVALID_ARG;
    }
    if (args->num_experts <= 0 || args->shape_n <= 0 || args->shape_k <= 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if (args->weight_bits != 4 && args->weight_bits != 8) {
        return SM75_ERR_INVALID_ARG;
    }
    if ((args->shape_k % 16) != 0 || (args->shape_n % 64) != 0) {
        return SM75_ERR_INVALID_ARG;
    }
    if ((reinterpret_cast<uintptr_t>(args->src_weight) & 3u) != 0u ||
        (reinterpret_cast<uintptr_t>(args->dst_repacked) & 3u) != 0u) {
        return SM75_ERR_INVALID_ARG;
    }

    const int32_t n_tiles = args->shape_n / 64;
    const int32_t k_tiles = args->shape_k / 16;
    if (k_tiles > 65535 || args->num_experts > 65535) {
        return SM75_ERR_UNSUPPORTED;
    }

    const dim3 grid(
        static_cast<unsigned int>(n_tiles),
        static_cast<unsigned int>(k_tiles),
        static_cast<unsigned int>(args->num_experts));
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);

    if (args->weight_bits == 4) {
        humming_repack_w4_sm75_kernel<<<grid, 128, 0, cu_stream>>>(
            static_cast<const uint32_t*>(args->src_weight),
            static_cast<uint32_t*>(args->dst_repacked),
            args->shape_n,
            args->shape_k);
    } else {
        humming_repack_w8_sm75_kernel<<<grid, 128, 0, cu_stream>>>(
            static_cast<const uint32_t*>(args->src_weight),
            static_cast<uint32_t*>(args->dst_repacked),
            args->shape_n,
            args->shape_k);
    }
    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}

// =========================================================================
// Contract C-R1B: SM75 Native INT8 W8A8 DynamicGroup128 AOT Dispatch
// =========================================================================

extern "C" Sm75Status sm75_humming_register_int8_fallback_kernel(
    int32_t gemm_kind,
    uint32_t num_experts,
    uint32_t shape_n,
    uint32_t shape_k,
    int32_t use_routed_scale,
    int32_t use_stream_k,
    uint32_t block_m,
    uint32_t block_n,
    uint32_t block_k,
    void* launch_fn_ptr,
    const char* symbol_name) {
    if (launch_fn_ptr == nullptr || shape_n == 0u || shape_k == 0u) {
        return SM75_ERR_INVALID_ARG;
    }
    if ((shape_n % 64u) != 0u || (shape_k % 128u) != 0u) {
        return SM75_ERR_INVALID_ARG;
    }
    if (gemm_kind != SM75_HUMMING_DENSE && gemm_kind != SM75_HUMMING_MOE_INDEXED) {
        return SM75_ERR_INVALID_ARG;
    }
    if ((use_routed_scale != 0 && use_routed_scale != 1) ||
        (use_stream_k != 0 && use_stream_k != 1)) {
        return SM75_ERR_INVALID_ARG;
    }
    if (gemm_kind == SM75_HUMMING_DENSE &&
        (num_experts != 0u || use_routed_scale != 0)) {
        return SM75_ERR_INVALID_ARG;
    }
    if (gemm_kind == SM75_HUMMING_MOE_INDEXED && num_experts == 0u) {
        return SM75_ERR_INVALID_ARG;
    }

    Sm75HummingInt8LaunchFn fn = reinterpret_cast<Sm75HummingInt8LaunchFn>(launch_fn_ptr);
    const uint32_t min_m =
        (block_m >= 64u) ? ((gemm_kind == SM75_HUMMING_DENSE) ? 33u : 257u) : 1u;
    const uint32_t max_m =
        (block_m >= 64u) ? UINT32_MAX : ((gemm_kind == SM75_HUMMING_DENSE) ? 32u : 256u);

    for (int32_t i = 0; i < g_int8_fallback_count; ++i) {
        Sm75HummingInt8KernelEntry& e = g_int8_fallback_registry[i];
        if (e.gemm_kind == gemm_kind &&
            e.num_experts == num_experts &&
            e.shape_n == shape_n &&
            e.shape_k == shape_k &&
            e.use_routed_scale == use_routed_scale &&
            e.use_stream_k == use_stream_k &&
            e.block_m == block_m) {
            e.min_m = min_m;
            e.max_m = max_m;
            e.block_n = block_n;
            e.block_k = block_k;
            e.launch_fn = fn;
            e.symbol_name = symbol_name;
            return SM75_OK;
        }
    }
    if (g_int8_fallback_count >= kMaxInt8FallbackEntries) {
        return SM75_ERR_UNSUPPORTED;
    }
    g_int8_fallback_registry[g_int8_fallback_count++] = Sm75HummingInt8KernelEntry{
        gemm_kind,
        num_experts,
        shape_n,
        shape_k,
        use_routed_scale,
        use_stream_k,
        min_m,
        max_m,
        block_m,
        block_n,
        block_k,
        fn,
        symbol_name,
    };
    return SM75_OK;
}

extern "C" int32_t sm75_humming_int8_registered_kernel_count(void) {
    return kSm75HummingInt8RegistryCount + g_int8_fallback_count;
}

extern "C" Sm75Status sm75_humming_gemm_int8_group128(
    const Sm75HummingInt8GemmArgs* args, Sm75Stream stream) {
    if (args == nullptr || args->a == nullptr || args->as == nullptr ||
        args->b == nullptr || args->c == nullptr || args->bs == nullptr) {
        return SM75_ERR_INVALID_ARG;
    }
    if (args->gemm_kind != SM75_HUMMING_DENSE &&
        args->gemm_kind != SM75_HUMMING_MOE_INDEXED) {
        return SM75_ERR_INVALID_ARG;
    }
    if (args->shape_n == 0u || args->shape_k == 0u) {
        return SM75_ERR_INVALID_ARG;
    }
    if ((args->use_routed_scale != 0 && args->use_routed_scale != 1) ||
        (args->use_stream_k != 0 && args->use_stream_k != 1)) {
        return SM75_ERR_INVALID_ARG;
    }

    uint32_t top_k = args->top_k;
    if (args->gemm_kind == SM75_HUMMING_DENSE) {
        if (args->num_experts != 0u || args->use_routed_scale != 0) {
            return SM75_ERR_INVALID_ARG;
        }
        if (top_k == 0u) {
            top_k = 1u;
        } else if (top_k != 1u) {
            return SM75_ERR_INVALID_ARG;
        }
    } else {
        if (args->num_experts == 0u || top_k == 0u) {
            return SM75_ERR_INVALID_ARG;
        }
        if (args->sorted_ids == nullptr || args->expert_ids == nullptr ||
            args->num_tokens_padded == nullptr) {
            return SM75_ERR_INVALID_ARG;
        }
        if (args->use_routed_scale != 0 && args->routed_scale == nullptr) {
            return SM75_ERR_INVALID_ARG;
        }
    }

    if (args->shape_m == 0u) {
        return SM75_OK;
    }
    if ((args->shape_n % 64u) != 0u || (args->shape_k % 128u) != 0u) {
        return SM75_ERR_UNSUPPORTED;
    }

    // Prefer Stream-K (`sk=1`) only when requested AND a valid lock buffer is provided;
    // otherwise look up deterministic `sk=0` directly (avoiding spurious INVALID_ARG
    // when both `sk=1` and `sk=0` kernels exist for small-N shapes).
    const int32_t effective_stream_k =
        (args->use_stream_k == 1 && args->locks != nullptr) ? 1 : 0;

    const HummingInt8LookupKey key{
        args->gemm_kind,
        args->num_experts,
        args->shape_m,
        args->shape_n,
        args->shape_k,
        args->use_routed_scale,
        effective_stream_k,
    };
    const Sm75HummingInt8KernelEntry* entry =
        lookup_humming_int8_kernel(key, args->preferred_block_m);
    if (entry == nullptr) {
        return SM75_ERR_UNSUPPORTED;
    }
    if (entry->use_stream_k != 0 && args->locks == nullptr) {
        return SM75_ERR_INVALID_ARG;
    }

    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    const uint32_t num_sms = resolve_sm_count(args->num_sms, cu_stream);
    const int32_t rc = entry->launch_fn(
        args->a,
        args->as,
        args->b,
        args->c,
        args->bs,
        args->sorted_ids,
        args->expert_ids,
        args->num_tokens_padded,
        args->expert_layout,
        args->routed_scale,
        args->locks,
        args->shape_m,
        top_k,
        num_sms,
        stream);
    return rc == 0 ? SM75_OK : SM75_ERR_CUDA;
}
