#!/usr/bin/env python3
"""Phase 0 Humming SM75 Standalone Offline AOT Codegen & Build Prototype.

Proves that Humming 0.1.20 (Apache-2.0) can generate pure CUDA C++ sources
AT BUILD TIME (on CPU, with ZERO GPU / ZERO NVRTC required!) and compile them
via bare `nvcc -gencode=arch=compute_75,code=sm_75 --shared` into a standalone
C-ABI shared library `libhumming_sm75_proto.so` with ZERO PyTorch/Python linkage:
  1. `sm75_humming_nvfp4_dense_n2048_k2048`  (Qwen4-35B NVFP4 Dense GEMM)
  2. `sm75_humming_nvfp4_moe_w2_n2048_k512`  (Qwen4-35B NVFP4 MoE Indexed w2, E=256)
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import re
import subprocess
from pathlib import Path
from types import SimpleNamespace

import humming
import humming.device as humming_device
from humming import dtypes
from humming.config import (
    ComputeConfig,
    GemmType,
    LayerConfig,
    MmaType,
    TuningConfig,
    WeightScale2Type,
)
from humming.kernel.humming import CODE_TEMPLATE, HummingKernel


def install_offline_sm75_device_stub(sm_count: int = 56) -> None:
    """Provide Turing SM75 hardware metadata so offline CPU Docker builds need zero GPU/libcuda."""
    stub = SimpleNamespace(
        index=0,
        name="NVIDIA Tesla T10 (SM75 Offline AOT)",
        is_ppu=False,
        sm_count=sm_count,
        max_threads_per_block=1024,
        max_threads_per_sm=1024,
        max_registers_per_sm=65536,
        sm_major=7,
        sm_minor=5,
        sm_version=75,
        l2_cache_size=4 * 1024 * 1024,
        l2_cache_size_mb=4.0,
        l1_cache_size=65536,
        l1_cache_size_kb=64.0,
        default_smem_size=49152,
        max_smem_size=65536,
        max_smem_size_kb=64.0,
        memory_clock_khz=7000000,
        memory_bus_width=256,
        sm_clock_khz=1590000,
        memory_bandwidth_gbps=448.0,
        tensorcore_tops={"fp16": 64.0},
    )
    humming_device.current_device._value = stub
    humming_device.DeviceInfo._instances[0] = humming_device.current_device


@dataclasses.dataclass(kw_only=True)
class OfflineSm75HummingKernel(HummingKernel):
    """Subclasses HummingKernel to render pure CUDA C++ on CPU without GPU/NVRTC."""

    def __new__(cls, *args, **kwargs):
        # Bypass KernelRuntime.__new__ device cache lookup (no GPU needed!)
        obj = object.__new__(cls)
        obj.inited = False
        return obj

    def init_sm_version(self):
        self.sm_version = 75
        self.sm_version_str = "75"

    def prepare(self):
        # Do not invoke NVRTC/NVCC JIT; we compile offline with bare nvcc!
        self.kernel_filename = ""

    def register_kernel(self):
        self.kernel_id = -1
        self.kernel_name = ""


def render_kernel_tu(
    *,
    c_symbol: str,
    namespace: str,
    shape_n: int,
    shape_k: int,
    gemm_type: GemmType,
    num_experts: int,
    use_routed_output_scale: bool,
    block_shape: tuple[int, int, int],
    warp_shape: tuple[int, int, int],
    num_ctas_per_sm: int = 2,
    use_stream_k: bool = True,
) -> tuple[str, dict]:
    k = OfflineSm75HummingKernel(
        sm_version=75,
        shape_n=shape_n,
        shape_k=shape_k,
        num_experts=num_experts,
        a_dtype=dtypes.float16,
        b_dtype=dtypes.float4e2m1,
        c_dtype=dtypes.float16,
        bs_dtype=dtypes.float8e4m3,
        weight_scale_group_size=16,
        weight_scale_2_type=WeightScale2Type.TENSOR,
        use_routed_output_scale=use_routed_output_scale,
        gemm_type=gemm_type,
        mma_type=MmaType.MMA,
        block_shape=block_shape,
        warp_shape=warp_shape,
        num_stages=2,
        num_ctas_per_sm=num_ctas_per_sm,
        use_stream_k=use_stream_k,
        use_tma=False,
        use_warp_spec=False,
        use_pdl=False,
    )
    # Strip `extern "C" __constant__` metadata symbols so multiple kernels can link into one .so
    stripped_code = re.sub(r'extern\s+"C"\s+__constant__\s+', "static __constant__ ", k.code)
    # Keep #define / #include at global scope; put per-kernel config structs in unique namespace
    # so multiple kernel TUs link cleanly with zero ODR conflicts and unique kernel symbols.
    m_inc = re.search(r"(#include\s+<humming/kernel/humming[^>]*>)", stripped_code)
    assert m_inc is not None, "Could not locate #include <humming/kernel/humming*.cuh>"
    header_part = stripped_code[: m_inc.end()]
    body_part = stripped_code[m_inc.end() :]

    tu = f"""// Auto-generated offline by codegen_humming_aot_proto.py (ZERO PyTorch / Python deps)
#include <cuda_runtime.h>
#include <stdint.h>

{header_part}

namespace {namespace} {{
{body_part}
}} // namespace {namespace}

extern "C" int32_t {c_symbol}_smem_bytes(void) {{
    return static_cast<int32_t>(sizeof({namespace}::SharedStorageType));
}}

extern "C" int32_t {c_symbol}_num_threads(void) {{
    return static_cast<int32_t>({namespace}::TuningConfig::kNumThreads);
}}

extern "C" int32_t {c_symbol}_num_ctas_per_sm(void) {{
    return static_cast<int32_t>({namespace}::TuningConfig::kNumCtasPerSm);
}}

extern "C" int32_t {c_symbol}(
    void* A,
    void* B,
    void* C,
    void* BS,
    void* BS2,
    const uint32_t* sorted_ids,
    const uint32_t* expert_ids,
    const uint32_t* num_tokens_padded,
    const uint32_t* expert_layout,
    void* routed_scale,
    int32_t* locks,
    uint32_t shape_m,
    uint32_t top_k,
    uint32_t num_sms,
    void* stream) {{
    using namespace {namespace};
    constexpr int smem_bytes = static_cast<int>(sizeof(SharedStorageType));
    static bool attr_done[64] = {{}};
    int dev = 0;
    cudaGetDevice(&dev);
    if (!attr_done[dev & 63]) {{
        cudaError_t e = cudaFuncSetAttribute(
            ::humming<
                MmaOpClass,
                Shape<0, {shape_n}, {shape_k}>,
                Shape<{block_shape[0]}, {block_shape[1]}, {block_shape[2]}>,
                Shape<{warp_shape[0]}, {warp_shape[1]}, {warp_shape[2]}>,
                Shape<0, {k.pad_shape[1]}, {k.pad_shape[2]}>,
                {k.a_dtype.to_cpp_str()},
                {k.b_dtype.to_cpp_str()},
                {k.c_dtype.to_cpp_str()},
                {k.bs_dtype.to_cpp_str()},
                LayerConfig,
                ComputeConfig,
                TuningConfig>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            smem_bytes);
        if (e != cudaSuccess) return -1;
        attr_done[dev & 63] = true;
    }}
    const uint32_t num_ctas = TuningConfig::kNumCtasPerSm * (num_sms > 0 ? num_sms : 56u);
    ::humming<
        MmaOpClass,
        Shape<0, {shape_n}, {shape_k}>,
        Shape<{block_shape[0]}, {block_shape[1]}, {block_shape[2]}>,
        Shape<{warp_shape[0]}, {warp_shape[1]}, {warp_shape[2]}>,
        Shape<0, {k.pad_shape[1]}, {k.pad_shape[2]}>,
        {k.a_dtype.to_cpp_str()},
        {k.b_dtype.to_cpp_str()},
        {k.c_dtype.to_cpp_str()},
        {k.bs_dtype.to_cpp_str()},
        LayerConfig,
        ComputeConfig,
        TuningConfig><<<dim3(num_ctas, 1, 1), dim3(TuningConfig::kNumThreads, 1, 1),
                        static_cast<size_t>(smem_bytes), reinterpret_cast<cudaStream_t>(stream)>>>(
        A, B, C,
        nullptr,            // AS
        routed_scale,       // AS2 (used when use_routed_output_scale=true)
        BS,
        nullptr,            // BZP
        nullptr,            // Bias
        BS2,
        sorted_ids,
        expert_ids,
        num_tokens_padded,
        expert_layout,
        nullptr,            // tensor_map_buffer (unused on SM75)
        locks,
        shape_m,
        top_k,
        false);
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}}
"""
    meta = {
        "c_symbol": c_symbol,
        "shape_n": shape_n,
        "shape_k": shape_k,
        "gemm_type": str(gemm_type),
        "num_experts": num_experts,
        "block_shape": list(block_shape),
        "warp_shape": list(warp_shape),
        "num_threads": int(k.num_threads),
        "num_ctas_per_sm": num_ctas_per_sm,
        "estimated_smem": int(k.estimated_smem_size),
    }
    return tu, meta


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=Path, default=Path("/tmp/humming-aot-proto"))
    args = p.parse_args()

    install_offline_sm75_device_stub(sm_count=56)
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    humming_inc = Path(humming.__file__).resolve().parent / "include"
    assert (humming_inc / "humming/kernel/humming.cuh").is_file()

    specs = [
        dict(
            c_symbol="sm75_humming_nvfp4_dense_n2048_k2048",
            namespace="humming_nvfp4_dense_2048_2048",
            shape_n=2048,
            shape_k=2048,
            gemm_type=GemmType.DENSE,
            num_experts=0,
            use_routed_output_scale=False,
            block_shape=(16, 64, 128),
            warp_shape=(16, 32, 64),
            num_ctas_per_sm=2,
            use_stream_k=True,
        ),
        dict(
            c_symbol="sm75_humming_nvfp4_dense_det_n2048_k2048",
            namespace="humming_nvfp4_dense_det_2048_2048",
            shape_n=2048,
            shape_k=2048,
            gemm_type=GemmType.DENSE,
            num_experts=0,
            use_routed_output_scale=False,
            block_shape=(16, 64, 128),
            warp_shape=(16, 32, 64),
            num_ctas_per_sm=2,
            use_stream_k=False,
        ),
        dict(
            c_symbol="sm75_humming_nvfp4_moe_w2_n2048_k512",
            namespace="humming_nvfp4_moe_w2_2048_512",
            shape_n=2048,
            shape_k=512,
            gemm_type=GemmType.INDEXED,
            num_experts=256,
            use_routed_output_scale=True,
            block_shape=(16, 64, 128),
            warp_shape=(16, 32, 64),
            num_ctas_per_sm=2,
            use_stream_k=False,
        ),
    ]

    objs: list[Path] = []
    metas: list[dict] = []
    for spec in specs:
        tu_src, meta = render_kernel_tu(**spec)
        metas.append(meta)
        cu_path = out_dir / f"{spec['c_symbol']}.cu"
        obj_path = out_dir / f"{spec['c_symbol']}.o"
        cu_path.write_text(tu_src, encoding="utf-8", newline="\n")
        cmd = [
            "nvcc",
            "-std=c++17",
            "-O3",
            "-DHUMMING_DEBUG_KERNEL=0",
            "--expt-relaxed-constexpr",
            "--expt-extended-lambda",
            "--ptxas-options=--register-usage-level=10",
            "--diag-suppress=39,161,174,177,940,1444",
            "-gencode=arch=compute_75,code=sm_75",
            "-Xcompiler", "-fPIC",
            "-Xptxas", "-v",
            f"-I{humming_inc}",
            "-c", str(cu_path),
            "-o", str(obj_path),
        ]
        print("+", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)
        objs.append(obj_path)

    so_path = out_dir / "libhumming_sm75_proto.so"
    link_cmd = [
        "nvcc",
        "-gencode=arch=compute_75,code=sm_75",
        "--shared",
        "-Xcompiler", "-fPIC",
        *[str(o) for o in objs],
        "-o", str(so_path),
    ]
    print("+", " ".join(link_cmd), flush=True)
    subprocess.run(link_cmd, check=True)

    elf = subprocess.check_output(["cuobjdump", "--list-elf", str(so_path)], text=True)
    archs = sorted(set(re.findall(r"sm_[0-9]+", elf)))
    assert archs == ["sm_75"], f"Unexpected archs: {archs}"

    res = subprocess.check_output(["cuobjdump", "--dump-resource-usage", str(so_path)], text=True)
    ldd = subprocess.check_output(["ldd", str(so_path)], text=True)
    assert not re.search(r"libtorch|libpython|libc10", ldd, re.I), f"Forbidden dep: {ldd}"

    report = {
        "so": str(so_path),
        "size_bytes": so_path.stat().st_size,
        "archs": archs,
        "kernels": metas,
        "resource_usage": res.strip(),
        "ldd": [line.strip() for line in ldd.splitlines() if line.strip()],
    }
    (out_dir / "humming_proto_audit.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(f"[OK] Standalone AOT Humming SM75 built: {so_path} ({so_path.stat().st_size} B)")
    print("[AUDIT] ELF archs:", archs)
    print("[AUDIT] Resource usage:\n" + res.strip())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
