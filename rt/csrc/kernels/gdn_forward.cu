// SPDX-License-Identifier: Apache-2.0
// Pure C-ABI SM75 legacy GDN recurrent forward + lane-packer (ZERO PyTorch / Python deps).
// Adapted from docker/v0.1.8/gdn_forward.cu (PR #16 checkpoint export + 16-token SMEM staging).
#include "sm75_aot.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <type_traits>

namespace {

template <typename T>
__device__ __forceinline__ float to_f32(T x);
template <>
__device__ __forceinline__ float to_f32<half>(half x) { return __half2float(x); }
template <>
__device__ __forceinline__ float to_f32<float>(float x) { return x; }

template <typename T>
__device__ __forceinline__ T from_f32(float x);
template <>
__device__ __forceinline__ half from_f32<half>(float x) { return __float2half(x); }
template <>
__device__ __forceinline__ float from_f32<float>(float x) { return x; }

__device__ __forceinline__ float subgroup_sum_lane0(float value, int width) {
    constexpr unsigned mask = 0xffffffffU;
    for (int offset = width / 2; offset > 0; offset >>= 1) {
        value += __shfl_down_sync(mask, value, offset, width);
    }
    return value;
}

__device__ __forceinline__ float subgroup_broadcast_lane0(float value, int width) {
    return __shfl_sync(0xffffffffU, value, 0, width);
}

__device__ __forceinline__ float warp_reduce_sum_f32(float v) {
    v += __shfl_xor_sync(0xffffffffU, v, 16);
    v += __shfl_xor_sync(0xffffffffU, v, 8);
    v += __shfl_xor_sync(0xffffffffU, v, 4);
    v += __shfl_xor_sync(0xffffffffU, v, 2);
    v += __shfl_xor_sync(0xffffffffU, v, 1);
    return v;
}

__host__ __forceinline__ bool is_aligned_16(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u;
}

// Coalesced [8, 16] -> [16, 8] lane-pack kernel for D=128 FP16 Q and K.
// 1 block = 128 threads = 1 (row, q_head) vector. Zero local memory, zero bank conflicts.
__global__ void gdn_pack_qk_fp16_kernel(
    const half* __restrict__ q_in,
    const half* __restrict__ k_in,
    half* __restrict__ q_packed,
    half* __restrict__ k_packed,
    int64_t total_vectors) {
    __shared__ half smem[16][9]; // padded stride 9 eliminates 16-way bank conflicts
    const int64_t vec_idx = static_cast<int64_t>(blockIdx.x);
    if (vec_idx >= total_vectors) return;
    const int tid = threadIdx.x; // 0..127
    const int r = tid >> 4;      // 0..7
    const int lane = tid & 15;   // 0..15
    const int out_lane = tid >> 3; // 0..15
    const int out_r = tid & 7;     // 0..7
    const int64_t base = vec_idx * 128;

    if (q_in != nullptr && q_packed != nullptr) {
        smem[lane][r] = q_in[base + tid];
        __syncthreads();
        q_packed[base + tid] = smem[out_lane][out_r];
        __syncthreads();
    }
    if (k_in != nullptr && k_packed != nullptr) {
        smem[lane][r] = k_in[base + tid];
        __syncthreads();
        k_packed[base + tid] = smem[out_lane][out_r];
    }
}

template <int D, int COLS, int WIDTH, bool PACKED_QK>
__global__ void gdn_forward_fp16_kernel(
    const half* __restrict__ q,
    const half* __restrict__ k,
    const half* __restrict__ v,
    const float* __restrict__ gate,
    const float* __restrict__ beta,
    const float* __restrict__ initial_state,
    half* __restrict__ output,
    float* __restrict__ final_state,
    const int32_t* __restrict__ checkpoint_offsets,
    const int32_t* __restrict__ checkpoint_rows,
    float* __restrict__ checkpoint_state,
    int checkpoint_capacity,
    int batch,
    int tokens,
    int q_heads,
    int v_heads,
    int64_t q_stride_b,
    int64_t q_stride_t,
    int64_t q_stride_h,
    int64_t q_stride_d,
    int64_t k_stride_b,
    int64_t k_stride_t,
    int64_t k_stride_h,
    int64_t k_stride_d,
    int64_t v_stride_b,
    int64_t v_stride_t,
    int64_t v_stride_h,
    int64_t v_stride_d,
    int64_t gate_stride_b,
    int64_t gate_stride_t,
    int64_t gate_stride_h,
    int64_t beta_stride_b,
    int64_t beta_stride_t,
    int64_t beta_stride_h,
    int64_t state_stride_b,
    int64_t state_stride_h,
    int64_t state_stride_row,
    int64_t state_stride_col,
    int64_t ckpt_stride_b,
    int64_t ckpt_stride_h,
    int64_t ckpt_stride_row,
    int64_t ckpt_stride_col,
    float scale,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ state_indices,
    int input_batch) {
    static_assert(D % (COLS * (32 / WIDTH)) == 0);
    constexpr int subgroups_per_warp = 32 / WIDTH;
    constexpr int rows_per_lane = (D + WIDTH - 1) / WIDTH;

    const int hv = blockIdx.x;
    const int b = blockIdx.y;
    const int state_slot = (state_indices == nullptr) ? b : state_indices[b];
    if (state_slot < 0) {
        return;
    }
    const int seq_start = cu_seqlens == nullptr ? 0 : cu_seqlens[b];
    const int seq_end = cu_seqlens == nullptr ? tokens : cu_seqlens[b + 1];
    const int seq_tokens = seq_end - seq_start;
    const int checkpoint_offset =
        checkpoint_offsets == nullptr ? 0 : checkpoint_offsets[b];
    const int checkpoint_row =
        checkpoint_rows == nullptr ? b : checkpoint_rows[b];
    const int subgroup = threadIdx.x / WIDTH;
    const int lane = threadIdx.x % WIDTH;
    const int group_base =
        (blockIdx.z * blockDim.y + threadIdx.y) * subgroups_per_warp + subgroup;
    const int col_base = group_base * COLS;
    const int hq = hv / (v_heads / q_heads);
    const int input_row = input_batch == 1 ? 0 : b;
    const half* q_start =
        q + input_row * q_stride_b + seq_start * q_stride_t + hq * q_stride_h;
    const half* k_start =
        k + input_row * k_stride_b + seq_start * k_stride_t + hq * k_stride_h;
    const half* v_start =
        v + input_row * v_stride_b + seq_start * v_stride_t + hv * v_stride_h;
    const float* gate_start =
        gate + input_row * gate_stride_b + seq_start * gate_stride_t + hv * gate_stride_h;
    const float* beta_start =
        beta + input_row * beta_stride_b + seq_start * beta_stride_t + hv * beta_stride_h;

    float state_shard[COLS][rows_per_lane];

#pragma unroll
    for (int c = 0; c < COLS; ++c) {
        const int col = col_base + c;
#pragma unroll
        for (int r = 0; r < rows_per_lane; ++r) {
            const int row = r * WIDTH + lane;
            float value = 0.0F;
            if (row < D) {
                const int64_t state_index =
                    static_cast<int64_t>(state_slot) * state_stride_b +
                    static_cast<int64_t>(hv) * state_stride_h +
                    static_cast<int64_t>(col) * state_stride_row +
                    static_cast<int64_t>(row) * state_stride_col;
                value = initial_state == nullptr ? 0.0F : initial_state[state_index];
            }
            state_shard[c][r] = value;
        }
    }

    constexpr bool stage_inputs = PACKED_QK && (D == 128) && (WIDTH == 16) && (COLS == 1);
    constexpr int tile_tokens = stage_inputs ? 16 : 1;
    constexpr int max_block_columns = 16;
    __shared__ uint4 query_tile[stage_inputs ? tile_tokens * WIDTH : 1];
    __shared__ uint4 key_tile[stage_inputs ? tile_tokens * WIDTH : 1];
    __shared__ float value_tile[stage_inputs ? tile_tokens * max_block_columns : 1];
    __shared__ float gate_tile[tile_tokens];
    __shared__ float beta_tile[tile_tokens];

    for (int t = 0; t < seq_tokens; ++t) {
        float gate_value;
        float beta_value;
        float values[COLS] = {};
        float k_reg[rows_per_lane];
        float q_reg[rows_per_lane];
        float kv_partial[COLS] = {};

        if constexpr (stage_inputs) {
            const int slot = t % tile_tokens;
            const int block_columns = blockDim.y * subgroups_per_warp;
            if (slot == 0) {
                __syncthreads();
                const int thread = 32 * threadIdx.y + threadIdx.x;
                const int threads = 32 * blockDim.y;
                const int count = min(tile_tokens, seq_tokens - t);
                for (int index = thread; index < count * WIDTH; index += threads) {
                    const int token = t + index / WIDTH;
                    const int packed_lane = (index % WIDTH) * rows_per_lane;
                    query_tile[index] = *reinterpret_cast<const uint4*>(
                        q_start + token * q_stride_t + packed_lane);
                    key_tile[index] = *reinterpret_cast<const uint4*>(
                        k_start + token * k_stride_t + packed_lane);
                }
                for (int index = thread; index < count * block_columns; index += threads) {
                    const int offset = index / block_columns;
                    const int column = index % block_columns;
                    value_tile[offset * max_block_columns + column] = to_f32(
                        v_start[(t + offset) * v_stride_t +
                                (blockIdx.z * block_columns + column) * v_stride_d]);
                }
                if (thread < count) {
                    gate_tile[thread] = __expf(gate_start[(t + thread) * gate_stride_t]);
                    beta_tile[thread] = beta_start[(t + thread) * beta_stride_t];
                }
                __syncthreads();
            }
            gate_value = gate_tile[slot];
            beta_value = beta_tile[slot];
            const uint4 packed_q = query_tile[slot * WIDTH + lane];
            const uint4 packed_k = key_tile[slot * WIDTH + lane];
            // Unpack directly from register components (zero local array indexing)
            q_reg[0] = __half2float(__ushort_as_half(static_cast<unsigned short>(packed_q.x)));
            q_reg[1] = __half2float(__ushort_as_half(static_cast<unsigned short>(packed_q.x >> 16)));
            q_reg[2] = __half2float(__ushort_as_half(static_cast<unsigned short>(packed_q.y)));
            q_reg[3] = __half2float(__ushort_as_half(static_cast<unsigned short>(packed_q.y >> 16)));
            q_reg[4] = __half2float(__ushort_as_half(static_cast<unsigned short>(packed_q.z)));
            q_reg[5] = __half2float(__ushort_as_half(static_cast<unsigned short>(packed_q.z >> 16)));
            q_reg[6] = __half2float(__ushort_as_half(static_cast<unsigned short>(packed_q.w)));
            q_reg[7] = __half2float(__ushort_as_half(static_cast<unsigned short>(packed_q.w >> 16)));

            k_reg[0] = __half2float(__ushort_as_half(static_cast<unsigned short>(packed_k.x)));
            k_reg[1] = __half2float(__ushort_as_half(static_cast<unsigned short>(packed_k.x >> 16)));
            k_reg[2] = __half2float(__ushort_as_half(static_cast<unsigned short>(packed_k.y)));
            k_reg[3] = __half2float(__ushort_as_half(static_cast<unsigned short>(packed_k.y >> 16)));
            k_reg[4] = __half2float(__ushort_as_half(static_cast<unsigned short>(packed_k.z)));
            k_reg[5] = __half2float(__ushort_as_half(static_cast<unsigned short>(packed_k.z >> 16)));
            k_reg[6] = __half2float(__ushort_as_half(static_cast<unsigned short>(packed_k.w)));
            k_reg[7] = __half2float(__ushort_as_half(static_cast<unsigned short>(packed_k.w >> 16)));

#pragma unroll
            for (int r = 0; r < rows_per_lane; ++r) {
                kv_partial[0] += state_shard[0][r] * k_reg[r];
            }
            if (lane == 0) {
                const int column = threadIdx.y * subgroups_per_warp + subgroup;
                values[0] = value_tile[slot * max_block_columns + column];
            }
        } else {
            gate_value = 0.0F;
            beta_value = 0.0F;
            if (threadIdx.x == 0) {
                gate_value = __expf(gate_start[t * gate_stride_t]);
                beta_value = beta_start[t * beta_stride_t];
            }
            gate_value = __shfl_sync(0xffffffffU, gate_value, 0);
            beta_value = __shfl_sync(0xffffffffU, beta_value, 0);
#pragma unroll
            for (int r = 0; r < rows_per_lane; ++r) {
                const int row = r * WIDTH + lane;
                q_reg[r] = row < D ? to_f32(q_start[t * q_stride_t + row * q_stride_d]) : 0.0F;
                k_reg[r] = row < D ? to_f32(k_start[t * k_stride_t + row * k_stride_d]) : 0.0F;
#pragma unroll
                for (int c = 0; c < COLS; ++c) {
                    kv_partial[c] += state_shard[c][r] * k_reg[r];
                }
            }
            if (lane == 0) {
#pragma unroll
                for (int c = 0; c < COLS; ++c) {
                    values[c] = to_f32(v_start[t * v_stride_t + (col_base + c) * v_stride_d]);
                }
            }
        }

        float delta[COLS];
#pragma unroll
        for (int c = 0; c < COLS; ++c) {
            const float kv_col = subgroup_sum_lane0(kv_partial[c], WIDTH);
            float delta_value = 0.0F;
            if (lane == 0) {
                delta_value = (values[c] - gate_value * kv_col) * beta_value;
            }
            delta[c] = subgroup_broadcast_lane0(delta_value, WIDTH);
        }

        float attn_partial[COLS];
#pragma unroll
        for (int c = 0; c < COLS; ++c) {
            attn_partial[c] = 0.0F;
        }

#pragma unroll
        for (int r = 0; r < rows_per_lane; ++r) {
#pragma unroll
            for (int c = 0; c < COLS; ++c) {
                const float new_state = fmaf(k_reg[r], delta[c], gate_value * state_shard[c][r]);
                state_shard[c][r] = new_state;
                attn_partial[c] += new_state * q_reg[r];
            }
        }

#pragma unroll
        for (int c = 0; c < COLS; ++c) {
            attn_partial[c] = subgroup_sum_lane0(attn_partial[c], WIDTH);
        }

        if (lane == 0) {
            const int64_t out_base =
                (((static_cast<int64_t>(input_batch == 1 ? seq_start : b * tokens) + t) *
                  v_heads + hv) * D);
#pragma unroll
            for (int c = 0; c < COLS; ++c) {
                output[out_base + col_base + c] = from_f32<half>(attn_partial[c] * scale);
            }
        }

        // Native SM75 mid-prefill checkpoint export with bounds guard (PR #16).
        if (checkpoint_state != nullptr && checkpoint_offset > 0 &&
            checkpoint_row >= 0 && checkpoint_row < checkpoint_capacity &&
            t + 1 == checkpoint_offset) {
#pragma unroll
            for (int c = 0; c < COLS; ++c) {
                const int col = col_base + c;
#pragma unroll
                for (int r = 0; r < rows_per_lane; ++r) {
                    const int row = r * WIDTH + lane;
                    if (row < D) {
                        const int64_t ckpt_index =
                            static_cast<int64_t>(checkpoint_row) * ckpt_stride_b +
                            static_cast<int64_t>(hv) * ckpt_stride_h +
                            static_cast<int64_t>(col) * ckpt_stride_row +
                            static_cast<int64_t>(row) * ckpt_stride_col;
                        checkpoint_state[ckpt_index] = state_shard[c][r];
                    }
                }
            }
        }
    }

#pragma unroll
    for (int c = 0; c < COLS; ++c) {
        const int col = col_base + c;
#pragma unroll
        for (int r = 0; r < rows_per_lane; ++r) {
            const int row = r * WIDTH + lane;
            if (row < D) {
                const int64_t state_index =
                    static_cast<int64_t>(state_slot) * state_stride_b +
                    static_cast<int64_t>(hv) * state_stride_h +
                    static_cast<int64_t>(col) * state_stride_row +
                    static_cast<int64_t>(row) * state_stride_col;
                final_state[state_index] = state_shard[c][r];
            }
        }
    }
}

// Fast 1-token pure-decode kernel for D=128: zero lane-pack pass, only ~1 KiB SMEM,
// 8 warps/CTA (1 warp per state column, coalesced float4 state access -> 100% SM75 occupancy, 0 B LMEM).
template <bool VEC4_STATE>
__global__ void __launch_bounds__(256) gdn_forward_decode1_fp16_kernel(
    const half* __restrict__ q,
    const half* __restrict__ k,
    const half* __restrict__ v,
    const float* __restrict__ gate,
    const float* __restrict__ beta,
    const float* __restrict__ initial_state,
    half* __restrict__ output,
    float* __restrict__ final_state,
    const int32_t* __restrict__ checkpoint_offsets,
    const int32_t* __restrict__ checkpoint_rows,
    float* __restrict__ checkpoint_state,
    int checkpoint_capacity,
    int tokens,
    int q_heads,
    int v_heads,
    int64_t q_stride_b,
    int64_t q_stride_t,
    int64_t q_stride_h,
    int64_t k_stride_b,
    int64_t k_stride_t,
    int64_t k_stride_h,
    int64_t v_stride_b,
    int64_t v_stride_t,
    int64_t v_stride_h,
    int64_t v_stride_d,
    int64_t gate_stride_b,
    int64_t gate_stride_t,
    int64_t gate_stride_h,
    int64_t beta_stride_b,
    int64_t beta_stride_t,
    int64_t beta_stride_h,
    int64_t state_stride_b,
    int64_t state_stride_h,
    int64_t state_stride_row,
    int64_t ckpt_stride_b,
    int64_t ckpt_stride_h,
    int64_t ckpt_stride_row,
    int64_t ckpt_stride_col,
    float scale,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ state_indices,
    int input_batch) {
    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_gate;
    __shared__ float s_beta;

    const int hv = static_cast<int>(blockIdx.x);
    const int b = static_cast<int>(blockIdx.y);
    const int state_slot = (state_indices == nullptr) ? b : state_indices[b];
    if (state_slot < 0) {
        return;
    }

    const int seq_start = (cu_seqlens == nullptr) ? 0 : cu_seqlens[b];
    const int seq_end = (cu_seqlens == nullptr) ? tokens : cu_seqlens[b + 1];
    if (seq_end - seq_start <= 0) {
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int col = static_cast<int>(blockIdx.z) * 8 + warp;
    const int hq = hv / (v_heads / q_heads);
    const int input_row = (input_batch == 1) ? 0 : b;

    const half* q_tok = q + input_row * q_stride_b + seq_start * q_stride_t + hq * q_stride_h;
    const half* k_tok = k + input_row * k_stride_b + seq_start * k_stride_t + hq * k_stride_h;
    const half* v_tok = v + input_row * v_stride_b + seq_start * v_stride_t + hv * v_stride_h;

    if (tid < 128) {
        s_q[tid] = __half2float(q_tok[tid]);
        s_k[tid] = __half2float(k_tok[tid]);
    }
    if (tid == 0) {
        s_gate = __expf(gate[input_row * gate_stride_b + seq_start * gate_stride_t + hv * gate_stride_h]);
        s_beta = beta[input_row * beta_stride_b + seq_start * beta_stride_t + hv * beta_stride_h];
    }
    __syncthreads();

    const int k0 = lane * 4;
    const float4 qv = *reinterpret_cast<const float4*>(&s_q[k0]);
    const float4 kv = *reinterpret_cast<const float4*>(&s_k[k0]);
    const float gate_val = s_gate;
    const float beta_val = s_beta;

    const int64_t row_base =
        static_cast<int64_t>(state_slot) * state_stride_b +
        static_cast<int64_t>(hv) * state_stride_h +
        static_cast<int64_t>(col) * state_stride_row;

    float4 st = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (initial_state != nullptr) {
        if constexpr (VEC4_STATE) {
            st = *reinterpret_cast<const float4*>(initial_state + row_base + k0);
        } else {
            st.x = initial_state[row_base + k0 + 0];
            st.y = initial_state[row_base + k0 + 1];
            st.z = initial_state[row_base + k0 + 2];
            st.w = initial_state[row_base + k0 + 3];
        }
    }

    const float kv_dot = warp_reduce_sum_f32(
        st.x * kv.x + st.y * kv.y + st.z * kv.z + st.w * kv.w);
    const float v_val = __half2float(v_tok[static_cast<int64_t>(col) * v_stride_d]);
    const float delta = (v_val - gate_val * kv_dot) * beta_val;

    st.x = fmaf(kv.x, delta, gate_val * st.x);
    st.y = fmaf(kv.y, delta, gate_val * st.y);
    st.z = fmaf(kv.z, delta, gate_val * st.z);
    st.w = fmaf(kv.w, delta, gate_val * st.w);

    if constexpr (VEC4_STATE) {
        *reinterpret_cast<float4*>(final_state + row_base + k0) = st;
    } else {
        final_state[row_base + k0 + 0] = st.x;
        final_state[row_base + k0 + 1] = st.y;
        final_state[row_base + k0 + 2] = st.z;
        final_state[row_base + k0 + 3] = st.w;
    }

    const float attn = warp_reduce_sum_f32(
        st.x * qv.x + st.y * qv.y + st.z * qv.z + st.w * qv.w);
    if (lane == 0) {
        const int64_t out_base =
            (static_cast<int64_t>(input_batch == 1 ? seq_start : b * tokens) * v_heads + hv) * 128;
        output[out_base + col] = __float2half(attn * scale);
    }

    if (checkpoint_state != nullptr && checkpoint_offsets != nullptr) {
        const int ckpt_off = checkpoint_offsets[b];
        const int ckpt_row = (checkpoint_rows == nullptr) ? b : checkpoint_rows[b];
        if (ckpt_off == 1 && ckpt_row >= 0 && ckpt_row < checkpoint_capacity) {
            const int64_t ckpt_base =
                static_cast<int64_t>(ckpt_row) * ckpt_stride_b +
                static_cast<int64_t>(hv) * ckpt_stride_h +
                static_cast<int64_t>(col) * ckpt_stride_row;
            checkpoint_state[ckpt_base + static_cast<int64_t>(k0 + 0) * ckpt_stride_col] = st.x;
            checkpoint_state[ckpt_base + static_cast<int64_t>(k0 + 1) * ckpt_stride_col] = st.y;
            checkpoint_state[ckpt_base + static_cast<int64_t>(k0 + 2) * ckpt_stride_col] = st.z;
            checkpoint_state[ckpt_base + static_cast<int64_t>(k0 + 3) * ckpt_stride_col] = st.w;
        }
    }
}

} // namespace

extern "C" Sm75Status sm75_gdn_pack_qk_fp16(
    const Sm75GdnPackQkArgs* args, Sm75Stream stream) {
    if (args == nullptr || args->total_rows < 0 || args->q_heads <= 0) {
        return SM75_ERR_INVALID_ARG;
    }
    const int64_t total_vectors = args->total_rows * static_cast<int64_t>(args->q_heads);
    if (total_vectors == 0) {
        return SM75_OK;
    }
    if ((args->q_in == nullptr || args->q_packed == nullptr) &&
        (args->k_in == nullptr || args->k_packed == nullptr)) {
        return SM75_ERR_INVALID_ARG;
    }
    gdn_pack_qk_fp16_kernel<<<static_cast<unsigned int>(total_vectors), 128, 0,
                              reinterpret_cast<cudaStream_t>(stream)>>>(
        static_cast<const half*>(args->q_in),
        static_cast<const half*>(args->k_in),
        static_cast<half*>(args->q_packed),
        static_cast<half*>(args->k_packed),
        total_vectors);
    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_gdn_forward_indexed_fp16(
    const Sm75GdnForwardArgs* args,
    const int32_t* state_indices,
    int32_t max_seq_tokens,
    Sm75Stream stream) {
    if (args == nullptr || args->q == nullptr || args->k == nullptr ||
        args->v == nullptr || args->gate == nullptr || args->beta == nullptr ||
        args->output == nullptr || args->final_state == nullptr) {
        return SM75_ERR_INVALID_ARG;
    }
    if (args->batch <= 0 || args->input_batch <= 0 || args->tokens < 0 ||
        args->q_heads <= 0 || args->v_heads <= 0 ||
        (args->v_heads % args->q_heads) != 0) {
        return SM75_ERR_INVALID_ARG;
    }
    const int warps = args->warps_per_block == 0 ? 2 : args->warps_per_block;
    if (warps != 1 && warps != 2 && warps != 4 && warps != 8) {
        return SM75_ERR_INVALID_ARG;
    }
    if ((args->ckpt_offsets != nullptr) != (args->ckpt_state != nullptr)) {
        return SM75_ERR_INVALID_ARG;
    }
    if (args->ckpt_rows != nullptr && args->ckpt_offsets == nullptr) {
        return SM75_ERR_INVALID_ARG;
    }
    if (args->tokens == 0) {
        return SM75_OK;
    }

    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);

    // Fast 1-token pure-decode path: skips gdn_pack_qk & 9.2 KiB stage_inputs SMEM.
    if (max_seq_tokens == 1 && args->packed_qk == 0 &&
        args->q_stride_d == 1 && args->k_stride_d == 1 && args->state_stride_col == 1 &&
        (args->cu_seqlens != nullptr || args->tokens == 1)) {
        const dim3 dec_grid(
            static_cast<unsigned int>(args->v_heads),
            static_cast<unsigned int>(args->batch),
            16u);
        const bool vec4_state =
            ((args->state_stride_b % 4) == 0) &&
            ((args->state_stride_h % 4) == 0) &&
            ((args->state_stride_row % 4) == 0) &&
            is_aligned_16(args->final_state) &&
            (args->initial_state == nullptr || is_aligned_16(args->initial_state));
        if (vec4_state) {
            gdn_forward_decode1_fp16_kernel<true><<<dec_grid, 256, 0, cu_stream>>>(
                static_cast<const half*>(args->q),
                static_cast<const half*>(args->k),
                static_cast<const half*>(args->v),
                args->gate,
                args->beta,
                args->initial_state,
                static_cast<half*>(args->output),
                args->final_state,
                args->ckpt_offsets,
                args->ckpt_rows,
                args->ckpt_state,
                args->ckpt_capacity,
                args->tokens,
                args->q_heads,
                args->v_heads,
                args->q_stride_b, args->q_stride_t, args->q_stride_h,
                args->k_stride_b, args->k_stride_t, args->k_stride_h,
                args->v_stride_b, args->v_stride_t, args->v_stride_h, args->v_stride_d,
                args->gate_stride_b, args->gate_stride_t, args->gate_stride_h,
                args->beta_stride_b, args->beta_stride_t, args->beta_stride_h,
                args->state_stride_b, args->state_stride_h, args->state_stride_row,
                args->ckpt_stride_b, args->ckpt_stride_h, args->ckpt_stride_row, args->ckpt_stride_col,
                args->scale,
                args->cu_seqlens,
                state_indices,
                args->input_batch);
        } else {
            gdn_forward_decode1_fp16_kernel<false><<<dec_grid, 256, 0, cu_stream>>>(
                static_cast<const half*>(args->q),
                static_cast<const half*>(args->k),
                static_cast<const half*>(args->v),
                args->gate,
                args->beta,
                args->initial_state,
                static_cast<half*>(args->output),
                args->final_state,
                args->ckpt_offsets,
                args->ckpt_rows,
                args->ckpt_state,
                args->ckpt_capacity,
                args->tokens,
                args->q_heads,
                args->v_heads,
                args->q_stride_b, args->q_stride_t, args->q_stride_h,
                args->k_stride_b, args->k_stride_t, args->k_stride_h,
                args->v_stride_b, args->v_stride_t, args->v_stride_h, args->v_stride_d,
                args->gate_stride_b, args->gate_stride_t, args->gate_stride_h,
                args->beta_stride_b, args->beta_stride_t, args->beta_stride_h,
                args->state_stride_b, args->state_stride_h, args->state_stride_row,
                args->ckpt_stride_b, args->ckpt_stride_h, args->ckpt_stride_row, args->ckpt_stride_col,
                args->scale,
                args->cu_seqlens,
                state_indices,
                args->input_batch);
        }
        return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
    }

    constexpr int D = 128;
    constexpr int COLS = 1;
    constexpr int WIDTH = 16;
    constexpr int groups_per_warp = 32 / WIDTH; // 2
    const dim3 block(32, static_cast<unsigned int>(warps));
    const int groups = D / COLS;
    const int z = (groups + warps * groups_per_warp - 1) / (warps * groups_per_warp);
    const dim3 grid(static_cast<unsigned int>(args->v_heads),
                    static_cast<unsigned int>(args->batch),
                    static_cast<unsigned int>(z));

    if (args->packed_qk) {
        gdn_forward_fp16_kernel<D, COLS, WIDTH, true><<<grid, block, 0, cu_stream>>>(
            static_cast<const half*>(args->q),
            static_cast<const half*>(args->k),
            static_cast<const half*>(args->v),
            args->gate,
            args->beta,
            args->initial_state,
            static_cast<half*>(args->output),
            args->final_state,
            args->ckpt_offsets,
            args->ckpt_rows,
            args->ckpt_state,
            args->ckpt_capacity,
            args->batch,
            args->tokens,
            args->q_heads,
            args->v_heads,
            args->q_stride_b, args->q_stride_t, args->q_stride_h, args->q_stride_d,
            args->k_stride_b, args->k_stride_t, args->k_stride_h, args->k_stride_d,
            args->v_stride_b, args->v_stride_t, args->v_stride_h, args->v_stride_d,
            args->gate_stride_b, args->gate_stride_t, args->gate_stride_h,
            args->beta_stride_b, args->beta_stride_t, args->beta_stride_h,
            args->state_stride_b, args->state_stride_h, args->state_stride_row, args->state_stride_col,
            args->ckpt_stride_b, args->ckpt_stride_h, args->ckpt_stride_row, args->ckpt_stride_col,
            args->scale,
            args->cu_seqlens,
            state_indices,
            args->input_batch);
    } else {
        gdn_forward_fp16_kernel<D, COLS, WIDTH, false><<<grid, block, 0, cu_stream>>>(
            static_cast<const half*>(args->q),
            static_cast<const half*>(args->k),
            static_cast<const half*>(args->v),
            args->gate,
            args->beta,
            args->initial_state,
            static_cast<half*>(args->output),
            args->final_state,
            args->ckpt_offsets,
            args->ckpt_rows,
            args->ckpt_state,
            args->ckpt_capacity,
            args->batch,
            args->tokens,
            args->q_heads,
            args->v_heads,
            args->q_stride_b, args->q_stride_t, args->q_stride_h, args->q_stride_d,
            args->k_stride_b, args->k_stride_t, args->k_stride_h, args->k_stride_d,
            args->v_stride_b, args->v_stride_t, args->v_stride_h, args->v_stride_d,
            args->gate_stride_b, args->gate_stride_t, args->gate_stride_h,
            args->beta_stride_b, args->beta_stride_t, args->beta_stride_h,
            args->state_stride_b, args->state_stride_h, args->state_stride_row, args->state_stride_col,
            args->ckpt_stride_b, args->ckpt_stride_h, args->ckpt_stride_row, args->ckpt_stride_col,
            args->scale,
            args->cu_seqlens,
            state_indices,
            args->input_batch);
    }
    return cudaGetLastError() == cudaSuccess ? SM75_OK : SM75_ERR_CUDA;
}

extern "C" Sm75Status sm75_gdn_forward_fp16(
    const Sm75GdnForwardArgs* args, Sm75Stream stream) {
    return sm75_gdn_forward_indexed_fp16(args, nullptr, 0, stream);
}
