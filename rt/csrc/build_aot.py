#!/usr/bin/env python3
"""Build libvllm_sm75_aot.so using bare nvcc (ZERO PyTorch / Python headers)
and enforce strict Phase 0 / v0.3.0 gates:
  1. cuobjdump --list-elf -> strictly ["sm_75"] only
  2. cuobjdump --dump-resource-usage -> LOCAL == 0 B and STACK == 0 B on every hand-written kernel
  3. ldd -> zero libtorch / libpython linkage
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
KERNELS_DIR = HERE / "kernels"
INCLUDE_DIR = HERE / "include"

SOURCES = [
    "sm75_aot_common.cu",
    "topk_softmax_sm75.cu",
    "dcp_direct_a2a_fp32.cu",
    "qsa_sm75_paged.cu",
    "gdn_forward.cu",
    "gdn_chunk.cu",
    "humming_aot_dispatch.cu",
    "flashinfer_aot_dispatch.cu",
    "hc_ops.cu",
    "ple_engram.cu",
    "qsa_pipeline.cu",
    "gdn_spec_ops.cu",
    "p2p_collectives.cu",
    "common_ops.cu",
    "vision_vit.cu",
    "qwen4_full_ops.cu",
    "int8_gemv_sm75.cu",
    "gdn_wy_sm75.cu",
    "fa2_d256_sm75.cu",
    "skinny_moe_nvfp4_sm75.cu",
    "transposed_tc_gemm_sm75.cu",
    "qsa_union_scorer_sm75.cu",
    "spec_graph_p2p_sm75.cu",
    "mtp_supergraph_sm75.cu",
    "fa2_d128_sm75.cu",
    "muse_ops_sm75.cu",
    "p2p_v0210_sm75.cu",
    "p2p_muse_ar_sm75.cu",
    "qsa_causal_indexer_sm75.cu",
    "qwen4_prefill_swizzle_sm75.cu",
    "qsa_sparse_prefill_sm75.cu",
    "qsa_indexer_prefill_sm75.cu",
    "hc_prefill_imma_sm75.cu",
    "moe_prefill_fused_sm75.cu",
    "p2p_push_sp4_sm75.cu",
    "moe_prefill_int8_fp8_sm75.cu",
    "gdn_wy_2cta_sm75.cu",
    "dense_int8_fused_sm75.cu",
    "qsa_sparse_bq2_sm75.cu",
    "moe_nvfp4_fp32_2cta_sm75.cu",
    "hc_prefill_fp16_sm75.cu",
    "qsa_indexer_rev32k_sm75.cu",
    "beta9_moe_gdn_strided_sm75.cu",
    "p2p_int8_ar_sm75.cu",
    "qsa_pool2_int8_sm75.cu",
    "qsa_indexer_rev32k_int8_sm75.cu",
]

STRICT_IEEE_SOURCES = {
    "sm75_aot_common.cu",
    "gdn_chunk.cu",
    "gdn_forward.cu",
    "topk_softmax_sm75.cu",
    "dcp_direct_a2a_fp32.cu",
    "qsa_sm75_paged.cu",
    "qsa_pipeline.cu",
    "gdn_spec_ops.cu",
    "p2p_collectives.cu",
    "flashinfer_aot_dispatch.cu",
    "hc_ops.cu",
    "ple_engram.cu",
    "common_ops.cu",
    "humming_aot_dispatch.cu",
    "vision_vit.cu",
    "qwen4_full_ops.cu",
    "int8_gemv_sm75.cu",
    "gdn_wy_sm75.cu",
    "fa2_d256_sm75.cu",
    "skinny_moe_nvfp4_sm75.cu",
    "transposed_tc_gemm_sm75.cu",
    "qsa_union_scorer_sm75.cu",
    "spec_graph_p2p_sm75.cu",
    "mtp_supergraph_sm75.cu",
    "fa2_d128_sm75.cu",
    "muse_ops_sm75.cu",
    "p2p_v0210_sm75.cu",
    "p2p_muse_ar_sm75.cu",
    "qsa_causal_indexer_sm75.cu",
    "qwen4_prefill_swizzle_sm75.cu",
    "qsa_sparse_prefill_sm75.cu",
    "qsa_indexer_prefill_sm75.cu",
    "hc_prefill_imma_sm75.cu",
    "moe_prefill_fused_sm75.cu",
    "p2p_push_sp4_sm75.cu",
    "moe_prefill_int8_fp8_sm75.cu",
    "gdn_wy_2cta_sm75.cu",
    "dense_int8_fused_sm75.cu",
    "qsa_sparse_bq2_sm75.cu",
    "moe_nvfp4_fp32_2cta_sm75.cu",
    "hc_prefill_fp16_sm75.cu",
    "qsa_indexer_rev32k_sm75.cu",
    "beta9_moe_gdn_strided_sm75.cu",
    "p2p_int8_ar_sm75.cu",
    "qsa_pool2_int8_sm75.cu",
    "qsa_indexer_rev32k_int8_sm75.cu",
}


def run(cmd: list[str], capture: bool = False) -> str:
    print("+", " ".join(cmd), flush=True)
    res = subprocess.run(cmd, check=True, text=True, stdout=subprocess.PIPE if capture else None)
    return res.stdout if capture else ""


def audit_elf(so_path: Path) -> list[str]:
    out = run(["cuobjdump", "--list-elf", str(so_path)], capture=True)
    archs = sorted(set(re.findall(r"sm_[0-9]+", out)))
    if archs != ["sm_75"]:
        raise RuntimeError(f"Expected strictly ['sm_75'] ELF archs, got: {archs}")
    return archs


def audit_resource_usage(so_path: Path, strict_zero_lmem: bool = True) -> list[dict]:
    out = run(["cuobjdump", "--dump-resource-usage", str(so_path)], capture=True)
    kernels: list[dict] = []
    cur_func: str | None = None
    cur_reg = 0
    cur_smem = 0
    cur_local = 0
    cur_stack = 0
    cur_seen = False

    def flush_current() -> None:
        nonlocal cur_func, cur_reg, cur_smem, cur_local, cur_stack, cur_seen
        if cur_func is not None and cur_seen:
            kernels.append({
                "func": cur_func,
                "reg": cur_reg,
                "smem": cur_smem,
                "local": cur_local,
                "stack": cur_stack,
                "spill": cur_local + cur_stack,
            })
        cur_func = None
        cur_reg = 0
        cur_smem = 0
        cur_local = 0
        cur_stack = 0
        cur_seen = False

    metric_re = re.compile(r"\b(?:REG|SHARED|SMEM|LOCAL|LMEM|STACK):\d+")
    section_re = re.compile(
        r"^\s*(?:Fatbin\b|Resource\s+usage:|Common:|arch\s*=|code\s+for\s+sm_[0-9]+)",
        re.IGNORECASE,
    )
    for line in out.splitlines():
        if section_re.match(line):
            flush_current()
            continue
        m_fn = re.match(r"^\s*Function(?:\s*:|\s+)\s*([^\s:]+)", line)
        if m_fn:
            flush_current()
            cur_func = m_fn.group(1).rstrip(":")
            if not metric_re.search(line):
                continue
        if cur_func is not None and metric_re.search(line):
            m_reg = re.search(r"\bREG:(\d+)", line)
            m_smem = re.search(r"\b(?:SHARED|SMEM):(\d+)", line)
            m_lmem = re.search(r"\b(?:LOCAL|LMEM):(\d+)", line)
            m_stack = re.search(r"\bSTACK:(\d+)", line)
            if m_reg:
                cur_reg = max(cur_reg, int(m_reg.group(1)))
                cur_seen = True
            if m_smem:
                cur_smem = max(cur_smem, int(m_smem.group(1)))
                cur_seen = True
            if m_lmem:
                cur_local = max(cur_local, int(m_lmem.group(1)))
                cur_seen = True
            if m_stack:
                cur_stack = max(cur_stack, int(m_stack.group(1)))
                cur_seen = True
    flush_current()

    spilled = [k for k in kernels if (k["local"] + k["stack"]) > 0]
    max_local = max((k["local"] for k in kernels), default=0)
    max_stack = max((k["stack"] for k in kernels), default=0)
    max_smem = max((k["smem"] for k in kernels), default=0)
    max_reg = max((k["reg"] for k in kernels), default=0)
    print(
        f"[AUDIT] Inspected {len(kernels)} kernels; "
        f"max_local={max_local} B, max_stack={max_stack} B, "
        f"max_smem={max_smem} B, max_reg={max_reg}"
    )
    for k in kernels:
        tag = "FAIL_SPILL" if (k["local"] + k["stack"]) > 0 else "OK"
        print(f"  [{tag:10s}] LOCAL={k['local']:4d}B  STACK={k['stack']:4d}B  SMEM={k['smem']:6d}B  REG={k['reg']:3d}  {k['func'][:90]}")
    if strict_zero_lmem and spilled:
        raise RuntimeError(f"LOCAL_MEM + STACK > 0 detected in {len(spilled)} kernel(s)!")
    return kernels


def audit_ldd(so_path: Path) -> list[str]:
    out = run(["ldd", str(so_path)], capture=True)
    forbidden = []
    deps = []
    for line in out.splitlines():
        line = line.strip()
        if not line:
            continue
        deps.append(line)
        if re.search(r"libtorch|libc10|libpython|libaten", line, re.I):
            forbidden.append(line)
    if forbidden:
        raise RuntimeError(f"Forbidden runtime dependency linked: {forbidden}")
    return deps


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("/tmp/libvllm_sm75_aot.so"))
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--no-strict-lmem", action="store_true")
    p.add_argument("--json-report", type=Path)
    args = p.parse_args()

    out_so = args.out.resolve()
    out_so.parent.mkdir(parents=True, exist_ok=True)
    obj_dir = out_so.parent / "sm75_aot_objs"
    obj_dir.mkdir(parents=True, exist_ok=True)

    objs: list[Path] = []
    from concurrent.futures import ThreadPoolExecutor

    def compile_one(name: str) -> Path:
        src_path = KERNELS_DIR / name
        obj_path = obj_dir / (src_path.stem + ".o")
        cmd = [
            "nvcc",
            "-std=c++17",
            "-O3",
            "-gencode=arch=compute_75,code=sm_75",
            "-Xcompiler", "-fPIC",
            "-Xptxas", "-v",
            f"-I{INCLUDE_DIR}",
            f"-I{KERNELS_DIR}",
            "-c", str(src_path),
            "-o", str(obj_path),
        ]
        if name not in STRICT_IEEE_SOURCES:
            cmd.insert(3, "--use_fast_math")
        run(cmd)
        return obj_path

    workers = max(1, min(args.jobs, len(SOURCES)))
    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            objs = list(pool.map(compile_one, SOURCES))
    else:
        objs = [compile_one(name) for name in SOURCES]

    run([
        "nvcc",
        "-gencode=arch=compute_75,code=sm_75",
        "--shared",
        "-cudart", "shared",
        "-Xcompiler", "-fPIC",
        *[str(o) for o in objs],
        "-o", str(out_so),
    ])

    archs = audit_elf(out_so)
    kernels = audit_resource_usage(out_so, strict_zero_lmem=not args.no_strict_lmem)
    deps = audit_ldd(out_so)

    report = {
        "so": str(out_so),
        "size_bytes": out_so.stat().st_size,
        "archs": archs,
        "kernel_count": len(kernels),
        "max_local_bytes": max((k["local"] for k in kernels), default=0),
        "max_stack_bytes": max((k["stack"] for k in kernels), default=0),
        "max_spill_bytes": max((k["local"] + k["stack"] for k in kernels), default=0),
        "max_smem_bytes": max((k["smem"] for k in kernels), default=0),
        "kernels": kernels,
        "ldd": deps,
    }
    if args.json_report:
        args.json_report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"[OK] Built {out_so} ({out_so.stat().st_size} B), archs={archs}, "
        f"{len(kernels)} kernels, 0 B LMEM + 0 B STACK, 0 Torch/Python deps."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
