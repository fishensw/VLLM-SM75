#!/usr/bin/env python3
"""Unified builder for all 5 vLLM-SM75 v0.1.8 native sm_75 CUDA extensions."""
from __future__ import annotations

from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

from torch.utils.cpp_extension import load

SRC = Path(__file__).resolve().parent
SITE = Path(sys.argv[1])
QWEN4 = SITE / "vllm/models/qwen4_exp/nvidia"
FLA_OPS = SITE / "vllm/third_party/flash_linear_attention/ops"

TORCH_TARGETS = (
    ("flash_qla_legacy_gdn", "gdn_forward.cu", SITE, True, ["-DQWEN4_SM75_GDN_COLS=1"]),
    ("qwen4_sm75_qsa_wmma", "qsa_sm75_wmma.cu", QWEN4, False, []),
    ("qwen4_sm75_qsa_paged", "qsa_sm75_paged.cu", QWEN4 / "ops", True, ["--use_fast_math"]),
    ("qwen4_sm75_dcp_direct_fp32", "dcp_direct_a2a_fp32.cu", QWEN4, False, []),
    ("sm75_topk_softmax", "topk_softmax_sm75.cu", SITE / "vllm/model_executor/layers/fused_moe/router", True, []),
)


def verify_sm75_only(so_path: Path) -> list[str]:
    out = subprocess.check_output(["cuobjdump", "--list-elf", str(so_path)], text=True)
    archs = sorted(set(re.findall(r"sm_[0-9]+", out)))
    assert archs == ["sm_75"], f"{so_path.name} expected only sm_75, got {archs}\n{out}"
    return archs


def build_torch_extensions() -> None:
    for name, filename, target, is_py_mod, extra_defines in TORCH_TARGETS:
        with tempfile.TemporaryDirectory(prefix=f"sm75-{name}-") as build_dir:
            load(
                name=name,
                sources=[str(SRC / filename)],
                build_directory=build_dir,
                extra_include_paths=[str(SRC)],
                extra_cuda_cflags=["-O3", *extra_defines],
                extra_cflags=["-O3"],
                is_python_module=is_py_mod,
            )
            so_path = Path(build_dir) / f"{name}.so"
            archs = verify_sm75_only(so_path)
            dest = target / f"{name}.so"
            shutil.copy2(so_path, dest)
            print(f"[OK] Built and verified {dest} ({archs})", flush=True)


def build_gdn_tc() -> None:
    nvcc = "/usr/local/cuda/bin/nvcc"
    src = SRC / "gdn_chunk.cu"
    dest = FLA_OPS / "libgdn_chunk.so"
    with tempfile.TemporaryDirectory(prefix="sm75-gdn-tc-") as build_dir:
        tmp_so = Path(build_dir) / "libgdn_chunk.so"
        subprocess.run(
            [
                nvcc,
                "-O3",
                "-std=c++17",
                "-gencode=arch=compute_75,code=sm_75",
                "-shared",
                "-Xcompiler",
                "-fPIC",
                "-o",
                str(tmp_so),
                str(src),
            ],
            check=True,
        )
        archs = verify_sm75_only(tmp_so)
        shutil.copy2(tmp_so, dest)
        print(f"[OK] Built and verified {dest} ({archs})", flush=True)


if __name__ == "__main__":
    build_torch_extensions()
    build_gdn_tc()
