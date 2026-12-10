#include <cuda_runtime.h>
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cstdint>

namespace {

constexpr int BLOCK_THREADS = 256;
constexpr int MAX_TOKS_PER_REQ = 64;

__device__ __forceinline__ uint32_t hash_u32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

__global__ void hisparse_resolve_sm75_kernel(
    const int32_t* __restrict__ hot_bt,       // [max_reqs, hot_bt_stride]
    int32_t hot_bt_stride,
    const int32_t* __restrict__ topk,         // [num_tokens, top_k]
    int32_t* __restrict__ dev_topk,           // [num_tokens, top_k]
    int32_t* __restrict__ dev_global,         // [max_states, region_stride]
    int16_t* __restrict__ lru_slots,          // [max_states, region_stride]
    const int32_t* __restrict__ req_state,    // [max_reqs] (nullable)
    int32_t region_stride,
    int32_t ht_cap,                           // power of 2
    uint64_t* __restrict__ swap_stats,        // [2] (nullable)
    int32_t* __restrict__ phys_topk,          // [num_tokens, top_k] (nullable)
    int32_t attn_block_stride,
    const int32_t* __restrict__ req_id_per_tok, // [num_tokens]
    const int32_t* __restrict__ host_bt,      // [max_reqs, host_bt_stride]
    int32_t host_bt_stride,
    int32_t block_size,
    int32_t* __restrict__ valid_topk_counts,  // [num_tokens] (nullable)
    int32_t* __restrict__ swap_host,          // [num_tokens, top_k]
    int32_t* __restrict__ swap_dev,           // [num_tokens, top_k]
    int32_t* __restrict__ swap_counts,        // [num_tokens]
    const int32_t* __restrict__ res_bt,       // [max_reqs, res_bt_stride] (nullable)
    int32_t res_bt_stride,
    int32_t res_block_size,
    const int32_t* __restrict__ num_valid_rows_ptr, // [1] (nullable)
    int32_t num_tokens,
    int32_t top_k,
    int32_t max_union_rows,
    // Pre-allocated global scratch (per blockIdx.x)
    int32_t* __restrict__ g_ht_keys,          // [num_reqs, ht_cap]
    int32_t* __restrict__ g_ht_vals,          // [num_reqs, ht_cap]
    int32_t* __restrict__ g_miss_slots,       // [num_reqs, max_union_rows]
    uint8_t* __restrict__ g_hit_mask,         // [num_reqs, region_stride]
    int16_t* __restrict__ g_lru_tmp,          // [num_reqs, region_stride]
    int16_t* __restrict__ g_evicted_slots     // [num_reqs, max_union_rows]
) {
    const int req_id = blockIdx.x;
    const int tid = threadIdx.x;

    const int n_valid = (num_valid_rows_ptr != nullptr)
        ? min(max(num_valid_rows_ptr[0], 0), num_tokens)
        : num_tokens;

    // Block 0 clears invalid tail rows [n_valid .. num_tokens)
    if (req_id == 0 && n_valid < num_tokens) {
        const int tail_tokens = num_tokens - n_valid;
        const int total_tail = tail_tokens * top_k;
        for (int idx = tid; idx < total_tail; idx += BLOCK_THREADS) {
            int t = n_valid + idx / top_k;
            int j = idx % top_k;
            dev_topk[t * top_k + j] = -1;
            if (phys_topk != nullptr) {
                phys_topk[t * top_k + j] = -1;
            }
        }
        for (int t = n_valid + tid; t < num_tokens; t += BLOCK_THREADS) {
            swap_counts[t] = 0;
            if (valid_topk_counts != nullptr) {
                valid_topk_counts[t] = 0;
            }
        }
    }

    __shared__ int32_t s_toks[MAX_TOKS_PER_REQ];
    __shared__ int32_t s_valid_cnt[MAX_TOKS_PER_REQ];
    __shared__ int32_t s_n_req_toks;
    __shared__ int32_t s_total_valid;
    __shared__ int32_t s_num_misses;
    __shared__ int32_t s_unhit_prefix[BLOCK_THREADS];
    __shared__ int32_t s_hit_prefix[BLOCK_THREADS];
    __shared__ int32_t s_total_unhit;

    if (tid == 0) {
        int cnt = 0;
        for (int t = 0; t < n_valid; ++t) {
            if (req_id_per_tok[t] == req_id && cnt < MAX_TOKS_PER_REQ) {
                s_toks[cnt] = t;
                s_valid_cnt[cnt] = 0;
                ++cnt;
            }
        }
        s_n_req_toks = cnt;
        s_total_valid = 0;
        s_num_misses = 0;
    }
    __syncthreads();

    const int n_req_toks = s_n_req_toks;
    if (n_req_toks == 0) {
        return;
    }

    const int state_idx = (req_state != nullptr) ? req_state[req_id] : req_id;
    if (state_idx < 0) {
        const int total = n_req_toks * top_k;
        for (int idx = tid; idx < total; idx += BLOCK_THREADS) {
            int t = s_toks[idx / top_k];
            int j = idx % top_k;
            dev_topk[t * top_k + j] = -1;
            if (phys_topk != nullptr) {
                phys_topk[t * top_k + j] = -1;
            }
        }
        for (int ti = tid; ti < n_req_toks; ti += BLOCK_THREADS) {
            int t = s_toks[ti];
            swap_counts[t] = 0;
            if (valid_topk_counts != nullptr) {
                valid_topk_counts[t] = 0;
            }
        }
        return;
    }

    // Per-request global scratch pointers (100% L2-resident on SM75)
    int32_t* ht_keys = g_ht_keys + static_cast<int64_t>(req_id) * ht_cap;
    int32_t* ht_vals = g_ht_vals + static_cast<int64_t>(req_id) * ht_cap;
    int32_t* miss_slots = g_miss_slots + static_cast<int64_t>(req_id) * max_union_rows;
    uint8_t* hit_mask = g_hit_mask + static_cast<int64_t>(req_id) * region_stride;
    int16_t* lru_tmp = g_lru_tmp + static_cast<int64_t>(req_id) * region_stride;
    int16_t* evicted_slots = g_evicted_slots + static_cast<int64_t>(req_id) * max_union_rows;

    const int32_t* my_hot_bt = hot_bt + static_cast<int64_t>(req_id) * hot_bt_stride;
    const int32_t* my_host_bt = host_bt + static_cast<int64_t>(req_id) * host_bt_stride;
    const int32_t* my_res_bt = (res_bt != nullptr && res_block_size > 0)
        ? (res_bt + static_cast<int64_t>(req_id) * res_bt_stride)
        : nullptr;
    int32_t* my_dev_global = dev_global + static_cast<int64_t>(state_idx) * region_stride;
    int16_t* my_lru = lru_slots + static_cast<int64_t>(state_idx) * region_stride;

    const int mask = ht_cap - 1;

    // Step 1: Clear hash table and hit mask
    for (int i = tid; i < ht_cap; i += BLOCK_THREADS) {
        ht_keys[i] = -1;
        ht_vals[i] = -1;
    }
    for (int i = tid; i < region_stride; i += BLOCK_THREADS) {
        hit_mask[i] = 0;
    }
    __syncthreads();

    // Step 2: Classify entries (resident vs host) and insert unique host_phys into hash table
    const int total_entries = n_req_toks * top_k;
    for (int idx = tid; idx < total_entries; idx += BLOCK_THREADS) {
        const int ti = idx / top_k;
        const int j = idx % top_k;
        const int t = s_toks[ti];
        const int32_t g = topk[t * top_k + j];
        if (g < 0) {
            dev_topk[t * top_k + j] = -1;
            if (phys_topk != nullptr) {
                phys_topk[t * top_k + j] = -1;
            }
            continue;
        }
        if (my_res_bt != nullptr) {
            const int rb_idx = g / res_block_size;
            if (rb_idx < res_bt_stride) {
                const int32_t rb = my_res_bt[rb_idx];
                if (rb > 0) {
                    const int rb_off = g - rb_idx * res_block_size;
                    dev_topk[t * top_k + j] = rb * res_block_size + rb_off;
                    if (phys_topk != nullptr) {
                        phys_topk[t * top_k + j] = rb * attn_block_stride + rb_off;
                    }
                    atomicAdd(&s_valid_cnt[ti], 1);
                    continue;
                }
            }
        }
        const int hb_idx = g / block_size;
        const int32_t hb = (hb_idx < host_bt_stride) ? my_host_bt[hb_idx] : 0;
        if (hb <= 0) {
            dev_topk[t * top_k + j] = -1;
            if (phys_topk != nullptr) {
                phys_topk[t * top_k + j] = -1;
            }
            continue;
        }
        const int hb_off = g - hb_idx * block_size;
        const int32_t host_phys = hb * block_size + hb_off;
        atomicAdd(&s_valid_cnt[ti], 1);
        atomicAdd(&s_total_valid, 1);

        // Insert host_phys into open-addressing hash table
        int slot = static_cast<int>(hash_u32(static_cast<uint32_t>(host_phys)) & mask);
        for (int step = 0; step < ht_cap; ++step) {
            int32_t cur = ht_keys[slot];
            if (cur == host_phys) {
                break;
            }
            if (cur == -1) {
                int32_t old = atomicCAS(&ht_keys[slot], -1, host_phys);
                if (old == -1 || old == host_phys) {
                    break;
                }
            }
            slot = (slot + 1) & mask;
        }
    }
    __syncthreads();

    // Step 3: Probe existing hot slots in dev_global against hash table
    for (int s = tid; s < region_stride; s += BLOCK_THREADS) {
        const int32_t dg = my_dev_global[s];
        if (dg < 0) continue;
        int slot = static_cast<int>(hash_u32(static_cast<uint32_t>(dg)) & mask);
        for (int step = 0; step < ht_cap; ++step) {
            int32_t cur = ht_keys[slot];
            if (cur == -1) break;
            if (cur == dg) {
                ht_vals[slot] = s;
                hit_mask[s] = 1;
                break;
            }
            slot = (slot + 1) & mask;
        }
    }
    __syncthreads();

    // Step 4: Collect all misses in hash table
    for (int slot = tid; slot < ht_cap; slot += BLOCK_THREADS) {
        if (ht_keys[slot] >= 0 && ht_vals[slot] == -1) {
            int m = atomicAdd(&s_num_misses, 1);
            if (m < max_union_rows) {
                miss_slots[m] = slot;
            }
        }
    }
    __syncthreads();

    const int num_misses = min(s_num_misses, max_union_rows);

    // Step 5: Order-preserving LRU compaction using contiguous chunks per thread
    const int chunk = (region_stride + BLOCK_THREADS - 1) / BLOCK_THREADS;
    const int c_start = tid * chunk;
    const int c_end = min(c_start + chunk, region_stride);

    int local_unhit = 0;
    int local_hit = 0;
    for (int i = c_start; i < c_end; ++i) {
        int16_t slot_id = my_lru[i];
        if (hit_mask[slot_id]) {
            ++local_hit;
        } else {
            ++local_unhit;
        }
    }
    s_unhit_prefix[tid] = local_unhit;
    s_hit_prefix[tid] = local_hit;
    __syncthreads();

    // Exclusive prefix sum across 256 threads (single thread, 256 adds ~0.3us)
    if (tid == 0) {
        int u_acc = 0;
        int h_acc = 0;
        for (int i = 0; i < BLOCK_THREADS; ++i) {
            int u = s_unhit_prefix[i];
            int h = s_hit_prefix[i];
            s_unhit_prefix[i] = u_acc;
            s_hit_prefix[i] = h_acc;
            u_acc += u;
            h_acc += h;
        }
        s_total_unhit = u_acc;
    }
    __syncthreads();

    const int total_unhit = s_total_unhit;
    int u_pos = s_unhit_prefix[tid];
    int h_pos = s_hit_prefix[tid];
    for (int i = c_start; i < c_end; ++i) {
        int16_t slot_id = my_lru[i];
        if (hit_mask[slot_id]) {
            lru_tmp[total_unhit + h_pos] = slot_id;
            ++h_pos;
        } else {
            if (u_pos < num_misses) {
                evicted_slots[u_pos] = slot_id;
                lru_tmp[total_unhit - num_misses + u_pos] = slot_id;
            } else {
                lru_tmp[u_pos - num_misses] = slot_id;
            }
            ++u_pos;
        }
    }
    __syncthreads();

    // Step 6: Copy compacted LRU back, bind misses to evicted hot slots, emit swaps
    for (int i = tid; i < region_stride; i += BLOCK_THREADS) {
        my_lru[i] = lru_tmp[i];
    }
    for (int m = tid; m < num_misses; m += BLOCK_THREADS) {
        const int slot = miss_slots[m];
        const int32_t host_phys = ht_keys[slot];
        const int32_t hot_s = static_cast<int32_t>(evicted_slots[m]);
        ht_vals[slot] = hot_s;
        my_dev_global[hot_s] = host_phys;

        const int hot_b_idx = hot_s / block_size;
        const int hot_off = hot_s - hot_b_idx * block_size;
        const int32_t hot_phys = my_hot_bt[hot_b_idx] * block_size + hot_off;

        const int tok_row = s_toks[m / top_k];
        const int col = m % top_k;
        swap_host[tok_row * top_k + col] = host_phys;
        swap_dev[tok_row * top_k + col] = hot_phys;
    }
    for (int ti = tid; ti < n_req_toks; ti += BLOCK_THREADS) {
        const int t = s_toks[ti];
        const int rem = num_misses - ti * top_k;
        swap_counts[t] = (rem <= 0) ? 0 : (rem < top_k ? rem : top_k);
        if (valid_topk_counts != nullptr) {
            valid_topk_counts[t] = s_valid_cnt[ti];
        }
    }
    if (tid == 0 && swap_stats != nullptr) {
        const int hits = max(s_total_valid - num_misses, 0);
        atomicAdd(reinterpret_cast<unsigned long long*>(&swap_stats[0]),
                  static_cast<unsigned long long>(hits));
        atomicAdd(reinterpret_cast<unsigned long long*>(&swap_stats[1]),
                  static_cast<unsigned long long>(num_misses));
    }
    __syncthreads();

    // Step 7: Write resolved hot physical indices into dev_topk and phys_topk
    for (int idx = tid; idx < total_entries; idx += BLOCK_THREADS) {
        const int ti = idx / top_k;
        const int j = idx % top_k;
        const int t = s_toks[ti];
        const int32_t g = topk[t * top_k + j];
        if (g < 0) continue;
        if (my_res_bt != nullptr) {
            const int rb_idx = g / res_block_size;
            if (rb_idx < res_bt_stride && my_res_bt[rb_idx] > 0) {
                continue;  // already written in Step 2
            }
        }
        const int hb_idx = g / block_size;
        const int32_t hb = (hb_idx < host_bt_stride) ? my_host_bt[hb_idx] : 0;
        if (hb <= 0) continue;
        const int hb_off = g - hb_idx * block_size;
        const int32_t host_phys = hb * block_size + hb_off;

        int slot = static_cast<int>(hash_u32(static_cast<uint32_t>(host_phys)) & mask);
        int32_t hot_s = -1;
        for (int step = 0; step < ht_cap; ++step) {
            int32_t cur = ht_keys[slot];
            if (cur == -1) break;
            if (cur == host_phys) {
                hot_s = ht_vals[slot];
                break;
            }
            slot = (slot + 1) & mask;
        }
        if (hot_s >= 0) {
            const int hot_b_idx = hot_s / block_size;
            const int hot_off = hot_s - hot_b_idx * block_size;
            const int32_t hot_b = my_hot_bt[hot_b_idx];
            dev_topk[t * top_k + j] = hot_b * block_size + hot_off;
            if (phys_topk != nullptr) {
                phys_topk[t * top_k + j] = hot_b * attn_block_stride + hot_off;
            }
        } else {
            dev_topk[t * top_k + j] = -1;
            if (phys_topk != nullptr) {
                phys_topk[t * top_k + j] = -1;
            }
        }
    }
}

}  // namespace

void hisparse_resolve_residency_sm75(
    torch::Tensor hot_bt,
    torch::Tensor topk,
    torch::Tensor dev_topk,
    torch::Tensor dev_global,
    torch::Tensor lru_slots,
    c10::optional<torch::Tensor> req_state,
    int64_t region_stride,
    int64_t max_union_rows,
    c10::optional<torch::Tensor> swap_stats,
    c10::optional<torch::Tensor> phys_topk,
    int64_t attn_block_stride,
    torch::Tensor req_id_per_tok,
    torch::Tensor host_bt,
    int64_t block_size,
    c10::optional<torch::Tensor> valid_topk_counts,
    torch::Tensor swap_host,
    torch::Tensor swap_dev,
    torch::Tensor swap_counts,
    c10::optional<torch::Tensor> res_bt,
    int64_t res_block_size,
    c10::optional<torch::Tensor> num_valid_rows,
    torch::Tensor g_ht_keys,
    torch::Tensor g_ht_vals,
    torch::Tensor g_miss_slots,
    torch::Tensor g_hit_mask,
    torch::Tensor g_lru_tmp,
    torch::Tensor g_evicted_slots
) {
    const int num_reqs = static_cast<int>(hot_bt.size(0));
    const int num_tokens = static_cast<int>(topk.size(0));
    const int top_k = static_cast<int>(topk.size(1));
    const int ht_cap = static_cast<int>(g_ht_keys.size(1));
    auto stream = at::cuda::getCurrentCUDAStream(topk.get_device());

    hisparse_resolve_sm75_kernel<<<num_reqs, BLOCK_THREADS, 0, stream>>>(
        hot_bt.data_ptr<int32_t>(),
        static_cast<int32_t>(hot_bt.stride(0)),
        topk.data_ptr<int32_t>(),
        dev_topk.data_ptr<int32_t>(),
        dev_global.data_ptr<int32_t>(),
        lru_slots.data_ptr<int16_t>(),
        req_state.has_value() ? req_state->data_ptr<int32_t>() : nullptr,
        static_cast<int32_t>(region_stride),
        ht_cap,
        swap_stats.has_value() ? reinterpret_cast<uint64_t*>(swap_stats->data_ptr()) : nullptr,
        phys_topk.has_value() ? phys_topk->data_ptr<int32_t>() : nullptr,
        static_cast<int32_t>(attn_block_stride),
        req_id_per_tok.data_ptr<int32_t>(),
        host_bt.data_ptr<int32_t>(),
        static_cast<int32_t>(host_bt.stride(0)),
        static_cast<int32_t>(block_size),
        valid_topk_counts.has_value() ? valid_topk_counts->data_ptr<int32_t>() : nullptr,
        swap_host.data_ptr<int32_t>(),
        swap_dev.data_ptr<int32_t>(),
        swap_counts.data_ptr<int32_t>(),
        res_bt.has_value() ? res_bt->data_ptr<int32_t>() : nullptr,
        res_bt.has_value() ? static_cast<int32_t>(res_bt->stride(0)) : 0,
        static_cast<int32_t>(res_block_size),
        num_valid_rows.has_value() ? num_valid_rows->data_ptr<int32_t>() : nullptr,
        num_tokens,
        top_k,
        static_cast<int32_t>(max_union_rows),
        g_ht_keys.data_ptr<int32_t>(),
        g_ht_vals.data_ptr<int32_t>(),
        g_miss_slots.data_ptr<int32_t>(),
        g_hit_mask.data_ptr<uint8_t>(),
        g_lru_tmp.data_ptr<int16_t>(),
        g_evicted_slots.data_ptr<int16_t>()
    );
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("hisparse_resolve_residency_sm75", &hisparse_resolve_residency_sm75,
          "SM75 L2-cached global-memory HiSparse residency resolver (unlimited device_buffer_size)");
}
