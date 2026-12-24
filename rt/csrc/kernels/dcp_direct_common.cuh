// SPDX-License-Identifier: Apache-2.0
// Pure CUDA SM75 P2P system-scope fence & L1-coherent load primitives (ZERO PyTorch headers).

#pragma once

#include <cuda_runtime.h>
#include <stdint.h>

namespace sm75_rt::direct_dcp {

constexpr uint64_t kSpinLimit = 100000000ULL;
constexpr int32_t kMaxP2pPeers = 8;

__host__ __device__ __forceinline__ int64_t peer_rank_step_i64(
    int64_t rank, int64_t step, int64_t world_size) {
    const bool pow2 = (world_size > 0) && ((world_size & (world_size - 1)) == 0);
    return pow2 ? (rank ^ step) : ((rank + step) % world_size);
}

__host__ __device__ __forceinline__ int32_t peer_rank_step_i32(
    int32_t rank, int32_t step, int32_t world_size) {
    const bool pow2 = (world_size > 0) && ((world_size & (world_size - 1)) == 0);
    return pow2 ? (rank ^ step) : ((rank + step) % world_size);
}

template <typename T>
__device__ __forceinline__ T* get_peer_ptr(const int64_t* peer_ptrs, int64_t peer) {
    return reinterpret_cast<T*>(static_cast<uintptr_t>(peer_ptrs[peer]));
}

template <typename T>
__device__ __forceinline__ T* get_peer_ptr_u64(const uint64_t* peer_ptrs, int32_t peer) {
    return reinterpret_cast<T*>(static_cast<uintptr_t>(peer_ptrs[peer]));
}

__device__ __forceinline__ void store_release_system(uint32_t* ptr, uint32_t value) {
    uint64_t address = reinterpret_cast<uint64_t>(ptr);
    asm volatile("st.global.release.sys.u32 [%0], %1;"
                 :
                 : "l"(address), "r"(value)
                 : "memory");
}

__device__ __forceinline__ uint32_t load_acquire_system(const uint32_t* ptr) {
    uint32_t value;
    uint64_t address = reinterpret_cast<uint64_t>(ptr);
    asm volatile("ld.global.acquire.sys.u32 %0, [%1];"
                 : "=r"(value)
                 : "l"(address)
                 : "memory");
    return value;
}

// Strictly non-zero 32-bit epoch incrementer (#2018):
// Prevents 32-bit wraparound from colliding with zero-initialized flag sentinels (0u)
// while preserving double-buffer parity alternation (0xFFFFFFFF -> 2u).
__host__ __device__ __forceinline__ uint32_t sm75_next_epoch_nonzero(uint32_t cur) {
    uint32_t n = cur + 1u;
    return (n == 0u) ? 2u : n;
}

// Maps a monotonically increasing 64-bit host epoch (>= 1) to a strictly non-zero 32-bit
// flag epoch preserving parity (odd -> {1,3,...,0xFFFFFFFF}, even -> {2,4,...,0xFFFFFFFE})
// with zero consecutive same-parity collisions across 2^32 wraparound boundaries (#2018).
__host__ __device__ __forceinline__ uint32_t sm75_epoch64_to_u32_nonzero(uint64_t epoch_val) {
    if ((epoch_val & 1ULL) != 0ULL) {
        return static_cast<uint32_t>(epoch_val);
    }
    const uint64_t q = epoch_val >> 1;
    if (q == 0ULL) {
        return sm75_next_epoch_nonzero(0xFFFFFFFFu);
    }
    const uint32_t even_idx = static_cast<uint32_t>((q - 1ULL) % 0x7FFFFFFFULL) + 1u;
    return even_idx << 1;
}

__device__ __forceinline__ bool wait_for_epoch(const uint32_t* ptr, uint32_t epoch) {
    // Epoch 0 is reserved for uninitialized/reset flag slots and must never satisfy a wait (#2018).
    if (epoch == 0u) {
        return false;
    }
    for (uint64_t spins = 0; spins < kSpinLimit; ++spins) {
        if (load_acquire_system(ptr) == epoch) {
            return true;
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        __nanosleep(64u);
#endif
    }
    return false;
}

}  // namespace sm75_rt::direct_dcp
