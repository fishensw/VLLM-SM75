// SPDX-License-Identifier: Apache-2.0
// Pure C-ABI version handshake and SM75 device capability verification.

#include "sm75_aot.h"
#include <cuda_runtime.h>

extern "C" int32_t sm75_aot_abi_version(void) {
    return SM75_AOT_ABI_VERSION;
}

extern "C" Sm75Status sm75_aot_verify_device(int32_t device_id) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || device_id < 0 || device_id >= count) {
        return SM75_ERR_INVALID_ARG;
    }
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, device_id) != cudaSuccess) {
        return SM75_ERR_CUDA;
    }
    if (prop.major != 7 || prop.minor != 5) {
        return SM75_ERR_DEVICE_ARCH;
    }
    if (prop.sharedMemPerBlockOptin < 65536) {
        return SM75_ERR_UNSUPPORTED;
    }
    return SM75_OK;
}
