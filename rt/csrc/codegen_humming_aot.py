#!/usr/bin/env python3
"""Offline CPU-only Humming 0.1.20 SM75 AOT Code Generator & Bare-NVCC Builder.

Generates pure CUDA C++ translation units + `humming_generated_registry.inc` for
real production shapes of Qwen4-35B-A3B (Dense + MoE Indexed E=256/E=64),
DFlash2-7 (Dense), and Qwen3.8-27B (Dense) across TP2 / TP4 / TP8 (+ EP4) for
NVFP4 (E2M1), FP8 (E4M3), and native SM75 INT8 W8A8 DynamicGroup128
(`mma.sync.aligned.m8n8k16`) with ZERO GPU / ZERO NVRTC / ZERO PyTorch linkage.

Usage:
  # Print the full production shape catalog without compiling (works anywhere):
  python3 rt/csrc/codegen_humming_aot.py --list-shapes

  # Generate per-kernel .cu files + humming_generated_registry.inc on CPU:
  python3 rt/csrc/codegen_humming_aot.py --out-dir /tmp/humming-aot

  # Generate AND compile all .o files with bare nvcc (parallel):
  python3 rt/csrc/codegen_humming_aot.py --out-dir /tmp/humming-aot --build --jobs 8

  # Generate, compile, link libhumming_sm75_aot.so with dispatch + cuobjdump audit:
  python3 rt/csrc/codegen_humming_aot.py --out-dir /tmp/humming-aot --build --link-so --jobs 8
"""
from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import json
import os
import re
import subprocess
import sys
import traceback
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

HERE = Path(__file__).resolve().parent
INCLUDE_DIR = HERE / "include"
KERNELS_DIR = HERE / "kernels"

# Exact C enum integer values frozen in rt/csrc/include/sm75_aot.h Section 6.
SM75_HUMMING_DENSE = 0
SM75_HUMMING_MOE_INDEXED = 1

SM75_HUMMING_W_FP8_E4M3 = 0
SM75_HUMMING_W_NVFP4_E2M1 = 1
# Codegen-internal tag for Contract C-R1B SM75 INT8 W8A8 DynamicGroup128 kernels
# (registered into kSm75HummingInt8Registry[] -> sm75_humming_gemm_int8_group128).
SM75_HUMMING_W_INT8_GROUP128 = 2

SM75_MAX_SMEM_BYTES = 65536
SM75_PREFILL_2CTA_SMEM_TARGET = 28 * 1024  # <= 28 KiB/CTA leaves 8 KiB L1 with 2 CTAs/SM
SM75_INT8_2CTA_SMEM_TARGET = 28 * 1024     # Contract C-R1B hard SMEM <= 28 KiB (2 CTAs/SM)
DENSE_DECODE_MAX_M = 32
MOE_DECODE_MAX_M = 256
UINT32_MAX_VAL = 0xFFFFFFFF

PROFILE_PAIRS: dict[str, set[tuple[str, str]]] = {
    "qwen4_nvfp4": {("qwen4", "nvfp4"), ("qwen4", "int8_dense")},
    "qwen4_fp8": {("qwen4", "fp8"), ("qwen4", "int8_dense"), ("qwen4", "int8_moe")},
    "qwen4": {("qwen4", "nvfp4"), ("qwen4", "fp8"), ("qwen4", "int8_dense"), ("qwen4", "int8_moe")},
    "qwen4_int8": {("qwen4", "int8_dense"), ("qwen4", "int8_moe")},
    "qwen38_fp8": {("qwen38", "fp8"), ("qwen38", "int8_dense")},
    "qwen38_nvfp4": {("qwen38", "nvfp4"), ("qwen38", "int8_dense")},
    "qwen38": {("qwen38", "nvfp4"), ("qwen38", "fp8"), ("qwen38", "int8_dense")},
    "qwen38_int8": {("qwen38", "int8_dense")},
    "muse_glimmer_nvfp4": {("muse_glimmer", "nvfp4")},
    "muse_glimmer": {("muse_glimmer", "nvfp4")},
    "int8": {("qwen4", "int8_dense"), ("qwen4", "int8_moe"), ("qwen38", "int8_dense")},
    "all": {
        ("qwen4", "nvfp4"),
        ("qwen4", "fp8"),
        ("qwen4", "int8_dense"),
        ("qwen4", "int8_moe"),
        ("qwen38", "nvfp4"),
        ("qwen38", "fp8"),
        ("qwen38", "int8_dense"),
        ("muse_glimmer", "nvfp4"),
    },
}


@dataclass(frozen=True)
class ShapeSpec:
    model: str              # "qwen4" or "qwen38"
    role: str               # human-readable projection / topology note
    gemm_kind: int          # SM75_HUMMING_DENSE or SM75_HUMMING_MOE_INDEXED
    weight_dtype: int       # FP8_E4M3, NVFP4_E2M1, or INT8_GROUP128
    num_experts: int        # 0 for dense, 256 (TP) or 64 (EP4) for MoE
    shape_n: int
    shape_k: int
    use_routed_scale: bool
    use_stream_k: bool
    block_m_tier: int = 16
    min_m: int = 1
    max_m: int = UINT32_MAX_VAL

    @property
    def is_int8_group128(self) -> bool:
        return self.weight_dtype == SM75_HUMMING_W_INT8_GROUP128

    @property
    def dtype_tag(self) -> str:
        if self.weight_dtype == SM75_HUMMING_W_NVFP4_E2M1:
            return "nvfp4"
        if self.weight_dtype == SM75_HUMMING_W_INT8_GROUP128:
            return "int8_g128"
        return "fp8"

    @property
    def weight_dtype_label(self) -> str:
        if self.weight_dtype == SM75_HUMMING_W_NVFP4_E2M1:
            return "NVFP4_E2M1"
        if self.weight_dtype == SM75_HUMMING_W_INT8_GROUP128:
            return "INT8_G128"
        return "FP8_E4M3"

    @property
    def kind_tag(self) -> str:
        return "dense" if self.gemm_kind == SM75_HUMMING_DENSE else f"moe_e{self.num_experts}"

    @property
    def c_symbol(self) -> str:
        rs = 1 if self.use_routed_scale else 0
        sk = 1 if self.use_stream_k else 0
        bm_suffix = "" if self.block_m_tier == 16 else f"_bm{self.block_m_tier}"
        return (
            f"sm75_humming_{self.dtype_tag}_{self.kind_tag}"
            f"_n{self.shape_n}_k{self.shape_k}_rs{rs}_sk{sk}{bm_suffix}"
        )

    @property
    def namespace(self) -> str:
        return f"ns_{self.c_symbol}"

    @property
    def dedup_key(self) -> tuple[int, int, int, int, int, bool, bool, int]:
        return (
            self.gemm_kind,
            self.weight_dtype,
            self.num_experts,
            self.shape_n,
            self.shape_k,
            self.use_routed_scale,
            self.use_stream_k,
            self.block_m_tier,
        )

    def to_catalog_dict(self) -> dict[str, Any]:
        return {
            "c_symbol": self.c_symbol,
            "model": self.model,
            "role": self.role,
            "gemm_kind": "DENSE" if self.gemm_kind == SM75_HUMMING_DENSE else "MOE_INDEXED",
            "a_dtype": "INT8" if self.is_int8_group128 else "FP16",
            "weight_dtype": self.weight_dtype_label,
            "num_experts": self.num_experts,
            "shape_n": self.shape_n,
            "shape_k": self.shape_k,
            "use_routed_scale": self.use_routed_scale,
            "use_stream_k": self.use_stream_k,
            "block_m_tier": self.block_m_tier,
            "min_m": self.min_m,
            "max_m": self.max_m,
        }


def build_production_catalog(
    models: set[str] | None = None,
    dtypes_filter: set[str] | None = None,
    include_det_dense: bool = False,
    profile_pairs: set[tuple[str, str]] | None = None,
    include_prefill_tiles: bool = True,
) -> list[ShapeSpec]:
    """Return deduplicated production SM75 Humming shapes for Qwen4-35B-A3B, DFlash2-7, Qwen3.8-27B & Muse-Glimmer-1.5-30B."""
    if profile_pairs is not None:
        active_pairs = set(profile_pairs)
    else:
        selected_models = models or {"qwen4", "qwen38", "muse_glimmer"}
        selected_dtypes = dtypes_filter or {"nvfp4", "fp8", "int8"}
        active_pairs = set()
        for m in selected_models:
            for d in selected_dtypes:
                if d == "int8":
                    if m != "muse_glimmer":
                        active_pairs.add((m, "int8_dense"))
                    if m == "qwen4":
                        active_pairs.add((m, "int8_moe"))
                elif m == "muse_glimmer" and d != "nvfp4":
                    continue
                else:
                    active_pairs.add((m, d))

    def dtype_codes_for(model: str) -> list[int]:
        codes: list[int] = []
        if (model, "nvfp4") in active_pairs:
            codes.append(SM75_HUMMING_W_NVFP4_E2M1)
        if (model, "fp8") in active_pairs:
            codes.append(SM75_HUMMING_W_FP8_E4M3)
        return codes

    raw_specs: list[ShapeSpec] = []

    def add_dense(model: str, n: int, k: int, role: str, add_det: bool = False) -> None:
        for dt in dtype_codes_for(model):
            # Official Qwen4 / Qwen3.8 FP8 checkpoints use 128x128 block-wise scales;
            # never emit mismatched fp8_gs_k=64 kernels when K < 128 or K % 128 != 0.
            if dt == SM75_HUMMING_W_FP8_E4M3 and (k < 128 or (k % 128) != 0):
                continue
            # Decode tier: bm=16, M in [1..32] (or unbounded when prefill tiles disabled)
            decode_max_m = DENSE_DECODE_MAX_M if include_prefill_tiles else UINT32_MAX_VAL
            raw_specs.append(
                ShapeSpec(
                    model=model,
                    role=role,
                    gemm_kind=SM75_HUMMING_DENSE,
                    weight_dtype=dt,
                    num_experts=0,
                    shape_n=n,
                    shape_k=k,
                    use_routed_scale=False,
                    use_stream_k=True,
                    block_m_tier=16,
                    min_m=1,
                    max_m=decode_max_m,
                )
            )
            if add_det or include_det_dense:
                raw_specs.append(
                    ShapeSpec(
                        model=model,
                        role=f"{role} (deterministic)",
                        gemm_kind=SM75_HUMMING_DENSE,
                        weight_dtype=dt,
                        num_experts=0,
                        shape_n=n,
                        shape_k=k,
                        use_routed_scale=False,
                        use_stream_k=False,
                        block_m_tier=16,
                        min_m=1,
                        max_m=decode_max_m,
                    )
                )
            # Prefill tier: bm=64, bn=64, bk=64, sk=0, M in [33..UINT32_MAX]
            if include_prefill_tiles and n >= 64 and k >= 64:
                raw_specs.append(
                    ShapeSpec(
                        model=model,
                        role=f"{role} (prefill bm64)",
                        gemm_kind=SM75_HUMMING_DENSE,
                        weight_dtype=dt,
                        num_experts=0,
                        shape_n=n,
                        shape_k=k,
                        use_routed_scale=False,
                        use_stream_k=False,
                        block_m_tier=64,
                        min_m=DENSE_DECODE_MAX_M + 1,
                        max_m=UINT32_MAX_VAL,
                    )
                )

    def add_moe(
        model: str,
        num_experts: int,
        n: int,
        k: int,
        use_routed_scale: bool,
        use_stream_k: bool,
        role: str,
        emit_prefill_bm64: bool = True,
    ) -> None:
        for dt in dtype_codes_for(model):
            # Official Qwen4 FP8 checkpoints use 128x128 block-wise scales;
            # do not emit mismatched fp8_gs_k=64 for K=64 w2 (TP8 EP1 falls back to FP16).
            if dt == SM75_HUMMING_W_FP8_E4M3 and (k < 128 or (k % 128) != 0):
                continue
            # Humming 0.1.20 (`humming/config/config.py:355-358`) strictly restricts
            # `use_routed_output_scale=True` (rs1) to `FP16 x NVFP4_E2M1` (`group_size=16`).
            # FP8_E4M3 MoE w2 uses `rs0` and applies routing weights externally.
            eff_routed_scale = use_routed_scale and (dt == SM75_HUMMING_W_NVFP4_E2M1)
            decode_max_m = MOE_DECODE_MAX_M if (include_prefill_tiles and emit_prefill_bm64) else UINT32_MAX_VAL
            raw_specs.append(
                ShapeSpec(
                    model=model,
                    role=role,
                    gemm_kind=SM75_HUMMING_MOE_INDEXED,
                    weight_dtype=dt,
                    num_experts=num_experts,
                    shape_n=n,
                    shape_k=k,
                    use_routed_scale=eff_routed_scale,
                    use_stream_k=use_stream_k,
                    block_m_tier=16,
                    min_m=1,
                    max_m=decode_max_m,
                )
            )
            if include_prefill_tiles and emit_prefill_bm64 and n >= 64 and k >= 64:
                raw_specs.append(
                    ShapeSpec(
                        model=model,
                        role=f"{role} (prefill bm64)",
                        gemm_kind=SM75_HUMMING_MOE_INDEXED,
                        weight_dtype=dt,
                        num_experts=num_experts,
                        shape_n=n,
                        shape_k=k,
                        use_routed_scale=eff_routed_scale,
                        use_stream_k=False,
                        block_m_tier=64,
                        min_m=MOE_DECODE_MAX_M + 1,
                        max_m=UINT32_MAX_VAL,
                    )
                )

    def add_int8_dense(model: str, n: int, k: int, role: str) -> None:
        if (model, "int8_dense") not in active_pairs:
            return
        if n <= 0 or k <= 0 or (n % 64) != 0 or (k % 128) != 0:
            return
        decode_max_m = DENSE_DECODE_MAX_M if include_prefill_tiles else UINT32_MAX_VAL
        # Small/medium-N / large-K projections (N <= 4096, K >= 2048) benefit from Stream-K
        # wave balancing across all SM75 SMs; emit both deterministic sk=0 and Stream-K sk=1
        # (bm=16 & bm=64) so callers with locks saturate all CTAs while keeping sk=0 fallback intact.
        stream_k_modes = (False, True) if (n <= 4096 and k >= 2048) else (False,)
        for use_sk in stream_k_modes:
            sk_tag = " sk1" if use_sk else ""
            raw_specs.append(
                ShapeSpec(
                    model=model,
                    role=f"{role} [W8A8 g128 bm16{sk_tag}]",
                    gemm_kind=SM75_HUMMING_DENSE,
                    weight_dtype=SM75_HUMMING_W_INT8_GROUP128,
                    num_experts=0,
                    shape_n=n,
                    shape_k=k,
                    use_routed_scale=False,
                    use_stream_k=use_sk,
                    block_m_tier=16,
                    min_m=1,
                    max_m=decode_max_m,
                )
            )
            if include_prefill_tiles:
                raw_specs.append(
                    ShapeSpec(
                        model=model,
                        role=f"{role} [W8A8 g128 bm64{sk_tag}]",
                        gemm_kind=SM75_HUMMING_DENSE,
                        weight_dtype=SM75_HUMMING_W_INT8_GROUP128,
                        num_experts=0,
                        shape_n=n,
                        shape_k=k,
                        use_routed_scale=False,
                        use_stream_k=use_sk,
                        block_m_tier=64,
                        min_m=DENSE_DECODE_MAX_M + 1,
                        max_m=UINT32_MAX_VAL,
                    )
                )

    def add_int8_moe(
        model: str,
        num_experts: int,
        n: int,
        k: int,
        use_routed_scale: bool,
        role: str,
        enable_sk1_bm16: bool = False,
    ) -> None:
        if (model, "int8_moe") not in active_pairs:
            return
        if num_experts <= 0 or n <= 0 or k <= 0 or (n % 64) != 0 or (k % 128) != 0:
            return
        # Humming 0.1.20 strictly disallows `use_routed_output_scale=True` on INT8;
        # always emit `rs0` and apply routing weights externally after w2.
        eff_routed_scale = False if use_routed_scale else False
        decode_max_m = MOE_DECODE_MAX_M if include_prefill_tiles else UINT32_MAX_VAL
        raw_specs.append(
            ShapeSpec(
                model=model,
                role=f"{role} [W8A8 g128 bm16]",
                gemm_kind=SM75_HUMMING_MOE_INDEXED,
                weight_dtype=SM75_HUMMING_W_INT8_GROUP128,
                num_experts=num_experts,
                shape_n=n,
                shape_k=k,
                use_routed_scale=eff_routed_scale,
                use_stream_k=False,
                block_m_tier=16,
                min_m=1,
                max_m=decode_max_m,
            )
        )
        if enable_sk1_bm16:
            raw_specs.append(
                ShapeSpec(
                    model=model,
                    role=f"{role} [W8A8 g128 bm16 sk1]",
                    gemm_kind=SM75_HUMMING_MOE_INDEXED,
                    weight_dtype=SM75_HUMMING_W_INT8_GROUP128,
                    num_experts=num_experts,
                    shape_n=n,
                    shape_k=k,
                    use_routed_scale=eff_routed_scale,
                    use_stream_k=True,
                    block_m_tier=16,
                    min_m=1,
                    max_m=decode_max_m,
                )
            )
        if include_prefill_tiles:
            raw_specs.append(
                ShapeSpec(
                    model=model,
                    role=f"{role} [W8A8 g128 bm64]",
                    gemm_kind=SM75_HUMMING_MOE_INDEXED,
                    weight_dtype=SM75_HUMMING_W_INT8_GROUP128,
                    num_experts=num_experts,
                    shape_n=n,
                    shape_k=k,
                    use_routed_scale=eff_routed_scale,
                    use_stream_k=False,
                    block_m_tier=64,
                    min_m=MOE_DECODE_MAX_M + 1,
                    max_m=UINT32_MAX_VAL,
                )
            )

    # ------------------------------------------------------------------
    # 1. Qwen4-35B-A3B
    #    hidden=2048, num_experts=256, moe_inter=512, shared_inter=512,
    #    q_heads=16, kv_heads=2, head_dim=256, gdn_qh=16, gdn_vh=32, gdn_d=128
    # ------------------------------------------------------------------
    # Dense projections across TP1 / TP2 / TP4 / TP8 (+ single-expert / shared / QSA shapes)
    add_dense("qwen4", 2048, 2048, "qwen4 dense square (q/o/gdn TP2-TP4)", add_det=True)
    add_dense("qwen4", 1024, 2048, "qwen4 dense (expert gate_up / shared gate_up / q TP4-TP8)", add_det=True)
    add_dense("qwen4", 512, 2048, "qwen4 dense (expert gate/up / shared gate_up TP2 / kv TP2)", add_det=True)
    add_dense("qwen4", 256, 2048, "qwen4 dense (shared gate_up TP4 / kv TP4)")
    add_dense("qwen4", 128, 2048, "qwen4 dense (shared gate_up TP8 / indexer k_idx)", add_det=True)
    add_dense("qwen4", 640, 2048, "qwen4 dense (QSA fused k+v+idx / small-N proj)", add_det=True)
    add_dense("qwen4", 2048, 1024, "qwen4 dense (o_proj / gdn out_proj TP4)")
    add_dense("qwen4", 2048, 512, "qwen4 dense (expert down / o_proj TP8 / shared down TP1)", add_det=True)
    add_dense("qwen4", 2048, 256, "qwen4 dense (shared down TP2)")
    add_dense("qwen4", 2048, 128, "qwen4 dense (shared down TP4 / small-K proj)", add_det=True)
    add_dense("qwen4", 2048, 64, "qwen4 dense (shared down TP8 / small-K proj)", add_det=True)
    add_dense("qwen4", 4096, 2048, "qwen4 dense (q+gate TP2 / gdn z TP1)")
    add_dense("qwen4", 2048, 4096, "qwen4 dense (o_proj / gdn out_proj TP1)")
    add_dense("qwen4", 8192, 2048, "qwen4 dense (q_proj / gdn in_proj_qkv TP1)")
    add_dense("qwen4", 3072, 2048, "qwen4 dense (gdn fused in_proj_qkvz TP4)")
    add_dense("qwen4", 6144, 2048, "qwen4 dense (gdn fused in_proj_qkvz TP2)")
    add_dense("qwen4", 1536, 2048, "qwen4 dense (gdn fused in_proj_qkvz TP8)")

    # MoE Indexed E=256 (TP2 / TP4 / TP8): emit both sk=1 and deterministic sk=0 for w13
    add_moe("qwen4", 256, 1024, 2048, False, True, "qwen4 moe E256 w13 full/EP1")
    add_moe("qwen4", 256, 1024, 2048, False, False, "qwen4 moe E256 w13 full/EP1 deterministic")
    add_moe("qwen4", 256, 512, 2048, False, True, "qwen4 moe E256 w13 TP2")
    add_moe("qwen4", 256, 512, 2048, False, False, "qwen4 moe E256 w13 TP2 deterministic")
    add_moe("qwen4", 256, 256, 2048, False, True, "qwen4 moe E256 w13 TP4")
    add_moe("qwen4", 256, 256, 2048, False, False, "qwen4 moe E256 w13 TP4 deterministic")
    add_moe("qwen4", 256, 128, 2048, False, True, "qwen4 moe E256 w13 TP8")
    add_moe("qwen4", 256, 128, 2048, False, False, "qwen4 moe E256 w13 TP8 deterministic")
    add_moe("qwen4", 256, 2048, 512, True, False, "qwen4 moe E256 w2 full/EP1")
    add_moe("qwen4", 256, 2048, 256, True, False, "qwen4 moe E256 w2 TP2")
    add_moe("qwen4", 256, 2048, 128, True, False, "qwen4 moe E256 w2 TP4")
    add_moe("qwen4", 256, 2048, 64, True, False, "qwen4 moe E256 w2 TP8 (if block_k=64 valid)")

    # MoE Indexed E=128 (EP2: TP2 / TP4 / TP8)
    add_moe("qwen4", 128, 1024, 2048, False, True, "qwen4 moe E128 EP2 w13 TP2")
    add_moe("qwen4", 128, 1024, 2048, False, False, "qwen4 moe E128 EP2 w13 TP2 deterministic")
    add_moe("qwen4", 128, 512, 2048, False, True, "qwen4 moe E128 EP2 w13 TP4")
    add_moe("qwen4", 128, 512, 2048, False, False, "qwen4 moe E128 EP2 w13 TP4 deterministic")
    add_moe("qwen4", 128, 256, 2048, False, True, "qwen4 moe E128 EP2 w13 TP8")
    add_moe("qwen4", 128, 256, 2048, False, False, "qwen4 moe E128 EP2 w13 TP8 deterministic")
    add_moe("qwen4", 128, 2048, 512, True, False, "qwen4 moe E128 EP2 w2 TP2")
    add_moe("qwen4", 128, 2048, 256, True, False, "qwen4 moe E128 EP2 w2 TP4")
    add_moe("qwen4", 128, 2048, 128, True, False, "qwen4 moe E128 EP2 w2 TP8")

    # MoE Indexed E=64 (EP4: TP4 & TP8)
    add_moe("qwen4", 64, 1024, 2048, False, True, "qwen4 moe E64 EP4 w13")
    add_moe("qwen4", 64, 1024, 2048, False, False, "qwen4 moe E64 EP4 w13 deterministic")
    add_moe("qwen4", 64, 512, 2048, False, True, "qwen4 moe E64 EP4 w13 TP8")
    add_moe("qwen4", 64, 512, 2048, False, False, "qwen4 moe E64 EP4 w13 TP8 deterministic")
    add_moe("qwen4", 64, 2048, 512, True, False, "qwen4 moe E64 EP4 w2")
    add_moe("qwen4", 64, 2048, 256, True, False, "qwen4 moe E64 EP4 w2 TP8")

    # MoE Indexed E=32 (EP8 on 8x T10)
    add_moe("qwen4", 32, 1024, 2048, False, True, "qwen4 moe E32 EP8 w13")
    add_moe("qwen4", 32, 1024, 2048, False, False, "qwen4 moe E32 EP8 w13 deterministic")
    add_moe("qwen4", 32, 2048, 512, True, False, "qwen4 moe E32 EP8 w2")

    # ------------------------------------------------------------------
    # 2. Qwen3.8-27B
    #    hidden=5120, inter=17408, q_heads=24, kv_heads=4, head_dim=256,
    #    gdn_qh=16, gdn_vh=48, gdn_d=128, vocab=248320
    # ------------------------------------------------------------------
    add_dense("qwen38", 5120, 5120, "qwen38 dense square (gdn qkv TP2)", add_det=True)
    add_dense("qwen38", 2560, 5120, "qwen38 dense half-N (gdn qkv TP4)", add_det=True)
    add_dense("qwen38", 5120, 2560, "qwen38 dense half-K", add_det=True)
    add_dense("qwen38", 1280, 5120, "qwen38 gdn in_proj_qkv TP8")
    add_dense("qwen38", 10240, 5120, "qwen38 gdn in_proj_qkv TP1")
    add_dense("qwen38", 16384, 5120, "qwen38 gdn fused in_proj_qkvz TP1")
    add_dense("qwen38", 8192, 5120, "qwen38 gdn fused in_proj_qkvz TP2")
    add_dense("qwen38", 4096, 5120, "qwen38 gdn fused in_proj_qkvz TP4")
    add_dense("qwen38", 2048, 5120, "qwen38 gdn fused in_proj_qkvz TP8 / attn fused qkv TP8")
    add_dense("qwen38", 5120, 6144, "qwen38 attn o_proj / gdn out_proj TP1")
    add_dense("qwen38", 34816, 5120, "qwen38 MLP gate_up TP1", add_det=True)
    add_dense("qwen38", 17408, 5120, "qwen38 MLP gate_up TP2 / split TP1", add_det=True)
    add_dense("qwen38", 8704, 5120, "qwen38 MLP gate_up TP4 / split TP2", add_det=True)
    add_dense("qwen38", 4352, 5120, "qwen38 MLP gate_up TP8 / split TP4", add_det=True)
    add_dense("qwen38", 2176, 5120, "qwen38 MLP split gate/up TP8", add_det=True)
    add_dense("qwen38", 5120, 17408, "qwen38 MLP down TP1", add_det=True)
    add_dense("qwen38", 5120, 8704, "qwen38 MLP down TP2", add_det=True)
    add_dense("qwen38", 5120, 4352, "qwen38 MLP down TP4", add_det=True)
    add_dense("qwen38", 5120, 2176, "qwen38 MLP down TP8", add_det=True)
    add_dense("qwen38", 12288, 5120, "qwen38 attn q+gate TP1")
    add_dense("qwen38", 6144, 5120, "qwen38 attn q+gate TP2 / gdn vz TP2")
    add_dense("qwen38", 3072, 5120, "qwen38 attn q+gate TP4 / gdn vz TP4")
    add_dense("qwen38", 1536, 5120, "qwen38 attn q+gate TP8 / gdn vz TP8")
    add_dense("qwen38", 14336, 5120, "qwen38 attn fused q_gate+k+v TP1")
    add_dense("qwen38", 7168, 5120, "qwen38 attn fused q_gate+k+v TP2")
    add_dense("qwen38", 3584, 5120, "qwen38 attn fused q_gate+k+v TP4")
    add_dense("qwen38", 768, 5120, "qwen38 attn q TP8")
    add_dense("qwen38", 5120, 3072, "qwen38 attn o_proj / gdn out TP2")
    add_dense("qwen38", 5120, 1536, "qwen38 attn o_proj / gdn out TP4")
    add_dense("qwen38", 5120, 768, "qwen38 attn o_proj / gdn out TP8")
    add_dense("qwen38", 1024, 5120, "qwen38 attn kv TP2 / k+v TP1")
    add_dense("qwen38", 512, 5120, "qwen38 attn kv TP4 / k TP2")
    add_dense("qwen38", 256, 5120, "qwen38 attn k/v TP4")
    # Vocab-parallel lm_head (Qwen3.8-27B-NVFP4 keeps lm_head in NVFP4!)
    add_dense("qwen38", 248320, 5120, "qwen38 lm_head TP1", add_det=True)
    add_dense("qwen38", 124160, 5120, "qwen38 lm_head TP2", add_det=True)
    add_dense("qwen38", 62080, 5120, "qwen38 lm_head TP4", add_det=True)
    add_dense("qwen38", 31040, 5120, "qwen38 lm_head TP8", add_det=True)

    # ------------------------------------------------------------------
    # 2b. Contract C-004: Muse-Glimmer-1.5-30B-NVFP4 + DFlash-2 Assistant
    #     hidden=6656, inter=19968, q_heads=32, kv_heads=2 (KV-head replicated
    #     at TP4/TP8), head_dim=128, vocab=202048; NVFP4 1x16 W4A16 across
    #     TP1 / TP2 / TP4 / TP8. Note TP8 MLP Down K=2496 (2496 % 128 == 64)
    #     strictly selects bk=64 (zero K padding) on both decode & prefill!
    # ------------------------------------------------------------------
    # QKVGate (K=6656): TP1/2/4/8
    add_dense("muse_glimmer", 8704, 6656, "muse_glimmer QKVGate TP1", add_det=True)
    add_dense("muse_glimmer", 4352, 6656, "muse_glimmer QKVGate TP2", add_det=True)
    add_dense("muse_glimmer", 2304, 6656, "muse_glimmer QKVGate TP4 (KV-rep)", add_det=True)
    add_dense("muse_glimmer", 1280, 6656, "muse_glimmer QKVGate TP8 (KV-rep)", add_det=True)
    # DFlash-2 Assistant QKV (K=6656, Hq=32, Hkv=8, D=128): TP1/2/4/8
    add_dense("muse_glimmer", 6144, 6656, "muse_glimmer DFlash2 QKV TP1", add_det=True)
    add_dense("muse_glimmer", 3072, 6656, "muse_glimmer DFlash2 QKV TP2", add_det=True)
    add_dense("muse_glimmer", 1536, 6656, "muse_glimmer DFlash2 QKV TP4", add_det=True)
    add_dense("muse_glimmer", 768, 6656, "muse_glimmer DFlash2 QKV TP8", add_det=True)
    # O_proj (N=6656): TP1/2/4/8 (shared by backbone & DFlash-2)
    add_dense("muse_glimmer", 6656, 4096, "muse_glimmer O_proj TP1", add_det=True)
    add_dense("muse_glimmer", 6656, 2048, "muse_glimmer O_proj TP2", add_det=True)
    add_dense("muse_glimmer", 6656, 1024, "muse_glimmer O_proj TP4", add_det=True)
    add_dense("muse_glimmer", 6656, 512, "muse_glimmer O_proj TP8", add_det=True)
    # MLP GateUp (K=6656): TP1/2/4/8 (shared by backbone & DFlash-2)
    add_dense("muse_glimmer", 39936, 6656, "muse_glimmer MLP GateUp TP1", add_det=True)
    add_dense("muse_glimmer", 19968, 6656, "muse_glimmer MLP GateUp TP2", add_det=True)
    add_dense("muse_glimmer", 9984, 6656, "muse_glimmer MLP GateUp TP4", add_det=True)
    add_dense("muse_glimmer", 4992, 6656, "muse_glimmer MLP GateUp TP8", add_det=True)
    # MLP Down (N=6656): TP1/2/4/8 (TP8 K=2496 strictly forces bk=64!)
    add_dense("muse_glimmer", 6656, 19968, "muse_glimmer MLP Down TP1", add_det=True)
    add_dense("muse_glimmer", 6656, 9984, "muse_glimmer MLP Down TP2", add_det=True)
    add_dense("muse_glimmer", 6656, 4992, "muse_glimmer MLP Down TP4", add_det=True)
    add_dense("muse_glimmer", 6656, 2496, "muse_glimmer MLP Down TP8 (forced bk=64)", add_det=True)
    # Vocab-parallel lm_head (K=6656, vocab=202048, 64-aligned TP1/2/4/8 shards)
    add_dense("muse_glimmer", 202048, 6656, "muse_glimmer lm_head TP1", add_det=True)
    add_dense("muse_glimmer", 101056, 6656, "muse_glimmer lm_head TP2 hi-shard", add_det=True)
    add_dense("muse_glimmer", 100992, 6656, "muse_glimmer lm_head TP2 lo-shard", add_det=True)
    add_dense("muse_glimmer", 50560, 6656, "muse_glimmer lm_head TP4 hi-shard", add_det=True)
    add_dense("muse_glimmer", 50496, 6656, "muse_glimmer lm_head TP4 lo-shard", add_det=True)
    add_dense("muse_glimmer", 25280, 6656, "muse_glimmer lm_head TP8 hi-shard", add_det=True)
    add_dense("muse_glimmer", 25216, 6656, "muse_glimmer lm_head TP8 lo-shard", add_det=True)
    # DFlash-2 Assistant fc (5x6656 -> 6656, additive NVFP4 support)
    add_dense("muse_glimmer", 6656, 33280, "muse_glimmer DFlash2 fc (5x6656 -> 6656)", add_det=True)

    # ------------------------------------------------------------------
    # 3. Contract C-R1B: SM75 Native INT8 W8A8 DynamicGroup128 (m8n8k16)
    #    Strictly N % 64 == 0, K % 128 == 0, bm=16 & bm=64; deterministic sk=0
    #    for all shapes plus Stream-K sk=1 for small-N (N <= 512 && K >= 2048).
    #    Five never-quantized categories (router, shared_gate, QSA index_qk_proj,
    #    embed/RMSNorm, NVFP4 routed experts) are excluded by design.
    # ------------------------------------------------------------------
    # 3a. Qwen4-35B-A3B Dense (TP2/TP4/TP8 + replicated HC/PLE) + DFlash2-7 Dense
    #     Verified against rt/crates/sm75-models/src/qwen4_full.rs & spec_dflash2.rs.
    # HyperConnection (81 blocks: 40 attn_hc + 40 mlp_hc + final_hc_mixer, replicated)
    add_int8_dense("qwen4", 256, 8192, "qwen4 HC input_mix_weight_down")
    add_int8_dense("qwen4", 8192, 256, "qwen4 HC input_mix_weight_up")
    # PLE Layer-1 (replicated key_proj, value_proj, optional fused key_val_proj)
    add_int8_dense("qwen4", 8192, 2048, "qwen4 PLE key_proj / GDN qkv TP1 / QSA q_gate TP1")
    add_int8_dense("qwen4", 2048, 2048, "qwen4 PLE value_proj / GDN qkv TP4, z/out TP2 / QSA q_gate TP4, o TP2 / DFlash2 q/o TP1")
    add_int8_dense("qwen4", 10240, 2048, "qwen4 PLE fused key_val_proj")
    # GDN (30L: q_h=16/tp, v_h=32/tp, d=128) & QSA (10L: q_h=16/tp, kv_h=max(1,2/tp), hd=256)
    add_int8_dense("qwen4", 4096, 2048, "qwen4 GDN qkv TP2 / QSA q_gate TP2")
    add_int8_dense("qwen4", 1024, 2048, "qwen4 GDN qkv TP8, z TP4 / QSA q_gate TP8 / shared w13 TP1 / DFlash2 q TP2")
    add_int8_dense("qwen4", 512, 2048, "qwen4 GDN z TP8 / QSA k/v TP1, kv TP2-TP8 / shared w13 TP2 / DFlash2 q TP4, conv proj_both")
    add_int8_dense("qwen4", 6144, 2048, "qwen4 GDN fused qkvz TP2 / DFlash2 MLP gate_up TP2")
    add_int8_dense("qwen4", 3072, 2048, "qwen4 GDN fused qkvz TP4 / DFlash2 MLP gate_up TP4")
    add_int8_dense("qwen4", 1536, 2048, "qwen4 GDN fused qkvz TP8 / QSA fused qkv TP8 / DFlash2 MLP gate_up TP8")
    add_int8_dense("qwen4", 2048, 4096, "qwen4 GDN out_proj TP1 / QSA o_proj TP1")
    add_int8_dense("qwen4", 2048, 1024, "qwen4 GDN out_proj TP4 / QSA o_proj TP4 / DFlash2 o_proj TP2")
    add_int8_dense("qwen4", 2048, 512, "qwen4 GDN out_proj TP8 / QSA o_proj TP8 / shared w2 TP1 / DFlash2 o_proj TP4")
    add_int8_dense("qwen4", 256, 2048, "qwen4 QSA k/v TP2-TP8 / shared w13 TP4 / DFlash2 q TP8, kv TP2-TP8")
    add_int8_dense("qwen4", 9216, 2048, "qwen4 QSA fused q_gate+k+v TP1")
    add_int8_dense("qwen4", 5120, 2048, "qwen4 QSA fused q_gate+k+v TP2 DCP2")
    add_int8_dense("qwen4", 4608, 2048, "qwen4 QSA fused q_gate+k+v TP2")
    add_int8_dense("qwen4", 2560, 2048, "qwen4 QSA fused q_gate+k+v TP4")
    # Shared Expert (shared_inter=512; note TP8 w2 K=64 violates K%128==0 and stays FP16)
    add_int8_dense("qwen4", 128, 2048, "qwen4 shared w13 TP8 / DFlash2 k/v TP2-TP8, selector TP2")
    add_int8_dense("qwen4", 2048, 256, "qwen4 shared w2 TP2 / DFlash2 o_proj TP8")
    add_int8_dense("qwen4", 2048, 128, "qwen4 shared w2 TP4")
    # Vocab-parallel lm_head (vocab=248320; default is W8A16, optional --lm-head-quant int8-group128)
    add_int8_dense("qwen4", 248320, 2048, "qwen4 & DFlash2 lm_head TP1")
    add_int8_dense("qwen4", 124160, 2048, "qwen4 & DFlash2 lm_head TP2")
    add_int8_dense("qwen4", 62080, 2048, "qwen4 & DFlash2 lm_head TP4")
    add_int8_dense("qwen4", 31040, 2048, "qwen4 & DFlash2 lm_head TP8 (bn=64)")
    # DFlash2-7 Dense-specific projections (fc, fused qkv, MLP gate_up/down TP1-TP8, selector TP4)
    add_int8_dense("qwen4", 2048, 10240, "dflash2 fc (5x2048 -> 2048)")
    add_int8_dense("qwen4", 12288, 2048, "qwen4 GDN fused qkvz TP1 / dflash2 MLP gate_up TP1")
    add_int8_dense("qwen4", 1280, 2048, "dflash2 fused qkv TP2")
    add_int8_dense("qwen4", 768, 2048, "dflash2 fused qkv TP4 / split gate/up TP8")
    add_int8_dense("qwen4", 2048, 6144, "dflash2 MLP down_proj TP1")
    add_int8_dense("qwen4", 2048, 3072, "dflash2 MLP down_proj TP2")
    add_int8_dense("qwen4", 2048, 1536, "dflash2 MLP down_proj TP4")
    add_int8_dense("qwen4", 2048, 768, "dflash2 MLP down_proj TP8")
    add_int8_dense("qwen4", 64, 2048, "dflash2 selector hidden_projection TP4 / shared split TP8 (bn=64)")

    # 3b. Qwen4-35B-A3B-FP8 MoE Indexed (E=256 EP1, E=128 EP2, E=64 EP4, E=32 EP8; Wave R2.2)
    #     All w13 & w2 use `rs0` (`use_routed_scale=False`: Humming 0.1.20 restricts rs1 to NVFP4);
    #     `qwen4_full.rs` applies routing weights externally once via `hc_pre_mix_fp16(hc_count=1)`.
    #     Note: E=256 w2 TP8 (K=64) violates K%128==0 and falls back to FP16 w2.
    add_int8_moe("qwen4", 256, 1024, 2048, False, "qwen4-fp8 moe E256 w13 full/EP1", enable_sk1_bm16=True)
    add_int8_moe("qwen4", 256, 512, 2048, False, "qwen4-fp8 moe E256 w13 TP2", enable_sk1_bm16=True)
    add_int8_moe("qwen4", 256, 256, 2048, False, "qwen4-fp8 moe E256 w13 TP4", enable_sk1_bm16=True)
    add_int8_moe("qwen4", 256, 128, 2048, False, "qwen4-fp8 moe E256 w13 TP8", enable_sk1_bm16=True)
    add_int8_moe("qwen4", 256, 2048, 512, False, "qwen4-fp8 moe E256 w2 full/EP1")
    add_int8_moe("qwen4", 256, 2048, 256, False, "qwen4-fp8 moe E256 w2 TP2")
    add_int8_moe("qwen4", 256, 2048, 128, False, "qwen4-fp8 moe E256 w2 TP4")
    add_int8_moe("qwen4", 128, 1024, 2048, False, "qwen4-fp8 moe E128 EP2 w13 TP2", enable_sk1_bm16=True)
    add_int8_moe("qwen4", 128, 512, 2048, False, "qwen4-fp8 moe E128 EP2 w13 TP4", enable_sk1_bm16=True)
    add_int8_moe("qwen4", 128, 256, 2048, False, "qwen4-fp8 moe E128 EP2 w13 TP8", enable_sk1_bm16=True)
    add_int8_moe("qwen4", 128, 2048, 512, False, "qwen4-fp8 moe E128 EP2 w2 TP2")
    add_int8_moe("qwen4", 128, 2048, 256, False, "qwen4-fp8 moe E128 EP2 w2 TP4")
    add_int8_moe("qwen4", 128, 2048, 128, False, "qwen4-fp8 moe E128 EP2 w2 TP8")
    add_int8_moe("qwen4", 64, 1024, 2048, False, "qwen4-fp8 moe E64 EP4 w13 TP4", enable_sk1_bm16=True)
    add_int8_moe("qwen4", 64, 512, 2048, False, "qwen4-fp8 moe E64 EP4 w13 TP8", enable_sk1_bm16=True)
    add_int8_moe("qwen4", 64, 2048, 512, False, "qwen4-fp8 moe E64 EP4 w2 TP4")
    add_int8_moe("qwen4", 64, 2048, 256, False, "qwen4-fp8 moe E64 EP4 w2 TP8")
    add_int8_moe("qwen4", 32, 1024, 2048, False, "qwen4-fp8 moe E32 EP8 w13 TP8", enable_sk1_bm16=True)
    add_int8_moe("qwen4", 32, 2048, 512, False, "qwen4-fp8 moe E32 EP8 w2 TP8")

    # 3c. Qwen3.8-27B Dense (hidden=5120, inter=17408, q_h=24, kv_h=4, hd=256,
    #     gdn_qh=16, gdn_vh=48, gdn_d=128, vocab=248320) + DSpark-7 (5L Q=32, KV=8, D=128)
    #     + MTP3/4 (`mtp.fc [5120, 10240]`) — Wave R2.2 full TP1/2/4/8 coverage
    add_int8_dense("qwen38", 10240, 5120, "qwen38 GDN in_proj_qkv TP1")
    add_int8_dense("qwen38", 5120, 5120, "qwen38 GDN in_proj_qkv TP2")
    add_int8_dense("qwen38", 2560, 5120, "qwen38 GDN in_proj_qkv TP4")
    add_int8_dense("qwen38", 1280, 5120, "qwen38 GDN in_proj_qkv TP8 / attn ungated qkv TP8")
    add_int8_dense("qwen38", 1792, 5120, "qwen38 attn qkv_plain TP8 DCP4")
    add_int8_dense("qwen38", 16384, 5120, "qwen38 GDN fused in_proj_qkvz TP1")
    add_int8_dense("qwen38", 8192, 5120, "qwen38 GDN fused in_proj_qkvz TP2 / attn ungated qkv TP1")
    add_int8_dense("qwen38", 4096, 5120, "qwen38 GDN fused in_proj_qkvz TP4 / DSpark q TP1")
    add_int8_dense("qwen38", 2048, 5120, "qwen38 GDN fused in_proj_qkvz TP8 / attn fused qkv TP8 / kv TP1 / DSpark q TP2")
    add_int8_dense("qwen38", 12288, 5120, "qwen38 attn q+gate TP1")
    add_int8_dense("qwen38", 6144, 5120, "qwen38 attn q+gate TP2 / GDN z TP1 / DSpark fused qkv TP1")
    add_int8_dense("qwen38", 3072, 5120, "qwen38 attn q+gate TP4 / GDN z TP2 / DSpark fused qkv TP2")
    add_int8_dense("qwen38", 1536, 5120, "qwen38 attn q+gate TP8 / GDN z TP4 / DSpark fused qkv TP4")
    add_int8_dense("qwen38", 768, 5120, "qwen38 attn q TP8 / GDN z TP8 / DSpark fused qkv TP8")
    add_int8_dense("qwen38", 14336, 5120, "qwen38 attn fused q_gate+k+v TP1")
    add_int8_dense("qwen38", 7168, 5120, "qwen38 attn fused q_gate+k+v TP2")
    add_int8_dense("qwen38", 3584, 5120, "qwen38 attn fused q_gate+k+v TP4")
    add_int8_dense("qwen38", 1024, 5120, "qwen38 attn kv TP2 / k+v TP1 / DSpark q TP4, k/v TP1")
    add_int8_dense("qwen38", 512, 5120, "qwen38 attn kv TP4 / k TP2 / DSpark q TP8, k/v TP2")
    add_int8_dense("qwen38", 256, 5120, "qwen38 attn k/v TP4-TP8 / DSpark k/v TP4")
    add_int8_dense("qwen38", 128, 5120, "qwen38 DSpark k/v TP8")
    add_int8_dense("qwen38", 5120, 6144, "qwen38 attn o_proj / GDN out_proj TP1")
    add_int8_dense("qwen38", 5120, 3072, "qwen38 attn o_proj / GDN out_proj TP2")
    add_int8_dense("qwen38", 5120, 1536, "qwen38 attn o_proj / GDN out_proj TP4")
    add_int8_dense("qwen38", 5120, 768, "qwen38 attn o_proj / GDN out_proj TP8")
    add_int8_dense("qwen38", 5120, 4096, "qwen38 DSpark o_proj TP1")
    add_int8_dense("qwen38", 5120, 2048, "qwen38 DSpark o_proj TP2")
    add_int8_dense("qwen38", 5120, 1024, "qwen38 DSpark o_proj TP4")
    add_int8_dense("qwen38", 5120, 512, "qwen38 DSpark o_proj TP8")
    add_int8_dense("qwen38", 5120, 2560, "qwen38 dense half-K")
    add_int8_dense("qwen38", 34816, 5120, "qwen38 MLP gate_up TP1")
    add_int8_dense("qwen38", 17408, 5120, "qwen38 MLP gate_up TP2 / split gate/up TP1")
    add_int8_dense("qwen38", 8704, 5120, "qwen38 MLP gate_up TP4 / split gate/up TP2")
    add_int8_dense("qwen38", 4352, 5120, "qwen38 MLP gate_up TP8 / split gate/up TP4")
    add_int8_dense("qwen38", 2176, 5120, "qwen38 MLP split gate/up TP8")
    add_int8_dense("qwen38", 5120, 17408, "qwen38 MLP down_proj TP1")
    add_int8_dense("qwen38", 5120, 8704, "qwen38 MLP down_proj TP2")
    add_int8_dense("qwen38", 5120, 4352, "qwen38 MLP down_proj TP4")
    add_int8_dense("qwen38", 5120, 2176, "qwen38 MLP down_proj TP8")
    add_int8_dense("qwen38", 248320, 5120, "qwen38 lm_head TP1")
    add_int8_dense("qwen38", 124160, 5120, "qwen38 lm_head TP2")
    add_int8_dense("qwen38", 62080, 5120, "qwen38 lm_head TP4")
    add_int8_dense("qwen38", 31040, 5120, "qwen38 lm_head TP8 (bn=64)")
    add_int8_dense("qwen38", 5120, 25600, "qwen38 DFlash2/DSpark fc (5x5120 -> 5120)")
    add_int8_dense("qwen38", 5120, 10240, "qwen38 MTP fc (2x5120 -> 5120)")

    # Deduplicate while preserving deterministic order
    seen: set[tuple[int, int, int, int, int, bool, bool, int]] = set()
    out: list[ShapeSpec] = []
    for spec in raw_specs:
        if spec.dedup_key not in seen:
            seen.add(spec.dedup_key)
            out.append(spec)
    return out


def _detect_nvcc_cuda_version() -> tuple[int, int]:
    """Resolve active CUDA (major, minor) from `nvcc --version` without GPU or CUDA PyTorch."""
    env_override = os.environ.get("SM75_OFFLINE_CUDA_VERSION", "").strip()
    if env_override:
        m_env = re.match(r"^(\d+)\.(\d+)", env_override)
        if m_env:
            return int(m_env.group(1)), int(m_env.group(2))
    try:
        out = subprocess.check_output(
            ["nvcc", "--version"],
            stderr=subprocess.STDOUT,
            text=True,
            timeout=10,
        )
        m = re.search(r"release\s+(\d+)\.(\d+)", out)
        if m:
            return int(m.group(1)), int(m.group(2))
    except Exception:
        pass
    # Fallback when running pure-CPU codegen/tests without nvcc installed.
    # For sm_75, Humming 0.1.20 evaluates all _cuda_compiler_version checks identically
    # across CUDA 12.4 and 13.0 (use_native_dequant requires sm >= 89).
    return (12, 4)


def install_offline_sm75_device_stub(
    sm_count: int = 56,
    cuda_version: tuple[int, int] | None = None,
) -> tuple[int, int]:
    """Provide Turing SM75 hardware & compiler metadata so offline CPU builds need zero GPU/NVRTC/CUDA-PyTorch."""
    import humming.config.config as humming_config
    import humming.device as humming_device
    from humming.jit.runtime import KernelRuntime

    major, minor = cuda_version if cuda_version is not None else _detect_nvcc_cuda_version()

    class _OfflineNvccCompilerStub:
        _major = major
        _minor = minor

        @classmethod
        def _get_version(cls) -> tuple[int, int]:
            return (cls._major, cls._minor)

        @classmethod
        def signature(cls) -> str:
            return f"nvcc+{cls._major}.{cls._minor}"

    KernelRuntime._get_compiler = staticmethod(lambda: _OfflineNvccCompilerStub)  # type: ignore[assignment]
    if hasattr(humming_config, "_cuda_compiler_version") and hasattr(
        humming_config._cuda_compiler_version, "cache_clear"
    ):
        humming_config._cuda_compiler_version.cache_clear()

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
    return (major, minor)


def _make_offline_kernel_class():
    from humming import dtypes
    from humming.config.config import LayerConfig
    from humming.kernel.humming import HummingKernel

    has_native_routed_scale = any(
        f.name == "use_routed_output_scale" for f in dataclasses.fields(LayerConfig)
    )

    # Unpatched PyPI `humming-kernels==0.1.20` omits `LayerConfig.use_routed_output_scale`.
    # Hook `LayerConfig.__post_init__` idempotently so SM75 indexed NVFP4 MoE W2 kernels
    # (`rs=1`) set `has_input_scale_2=True` and `is_token_input_scale_2=True` BEFORE
    # ComputeConfig / TuningConfig / utils.smem evaluate shared-memory & epilogue layouts.
    if not has_native_routed_scale and not getattr(
        LayerConfig.__post_init__, "_sm75_routed_scale_patched", False
    ):
        _orig_layer_post_init = LayerConfig.__post_init__

        def _sm75_layer_post_init(self):
            _orig_layer_post_init(self)
            if getattr(self, "use_routed_output_scale", False):
                assert (
                    self.sm_version == 75
                    and self.a_dtype == self.c_dtype == dtypes.float16
                ), "use_routed_output_scale requires SM75 FP16 A/C"
                assert (
                    self.b_dtype == dtypes.float4e2m1
                    and self.weight_scale_group_size == 16
                ), "use_routed_output_scale requires NVFP4 E2M1 gs=16 weights"
                assert (
                    self.has_tensor_weight_scale
                    and not self.has_bias
                    and not self.has_input_scale
                ), "use_routed_output_scale requires tensor weight scale, no bias, no input scale"
                self.has_input_scale_2 = True
                self.is_token_input_scale_2 = True
                if hasattr(self, "_config_str"):
                    object.__delattr__(self, "_config_str")

        _sm75_layer_post_init._sm75_routed_scale_patched = True  # type: ignore[attr-defined]
        LayerConfig.__post_init__ = _sm75_layer_post_init

    @dataclasses.dataclass(kw_only=True)
    class OfflineSm75HummingKernel(HummingKernel):
        """Subclasses HummingKernel to render pure CUDA C++ on CPU without GPU/NVRTC."""

        if not has_native_routed_scale:
            use_routed_output_scale: bool = False

        def __new__(cls, *args, **kwargs):
            obj = object.__new__(cls)
            obj.inited = False
            return obj

        def __post_init__(self):
            super().__post_init__()
            if getattr(self, "use_routed_output_scale", False):
                assert self.is_indexed_gemm and not self.use_f16_accum, (
                    "use_routed_output_scale requires indexed GEMM with FP32 accumulation"
                )
                assert not self.use_stream_k, (
                    "routed output scaling requires a complete FP32 tile"
                )

        def init_sm_version(self):
            self.sm_version = 75
            self.sm_version_str = "75"

        def prepare(self):
            self.kernel_filename = ""

        def register_kernel(self):
            self.kernel_id = -1
            self.kernel_name = ""

    return OfflineSm75HummingKernel


def _resolve_scale2_none(weight_scale2_enum: Any) -> Any:
    for attr in ("NONE", "None", "DISABLED", "NO_SCALE"):
        if hasattr(weight_scale2_enum, attr):
            return getattr(weight_scale2_enum, attr)
    try:
        return weight_scale2_enum("none")
    except Exception:
        return None


def _resolve_input_quant_dynamic_group() -> Any:
    try:
        from humming.config import InputQuantizationMode
    except Exception:
        return "dynamic_group"
    for attr in ("DynamicGroup", "DYNAMIC_GROUP", "dynamic_group"):
        if hasattr(InputQuantizationMode, attr):
            return getattr(InputQuantizationMode, attr)
    try:
        return InputQuantizationMode("dynamic_group")
    except Exception:
        return "dynamic_group"


def _split_cpp_top_level(text: str) -> list[str]:
    parts: list[str] = []
    buf: list[str] = []
    angle = 0
    paren = 0
    for ch in text:
        if ch == "<":
            angle += 1
        elif ch == ">" and angle > 0:
            angle -= 1
        elif ch == "(":
            paren += 1
        elif ch == ")" and paren > 0:
            paren -= 1
        elif ch == "," and angle == 0 and paren == 0:
            item = "".join(buf).strip()
            if item:
                parts.append(item)
            buf = []
            continue
        buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def _extract_balanced(text: str, open_idx: int, open_ch: str, close_ch: str) -> tuple[str, int] | None:
    if open_idx < 0 or open_idx >= len(text) or text[open_idx] != open_ch:
        return None
    depth = 0
    for idx in range(open_idx, len(text)):
        ch = text[idx]
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return text[open_idx + 1 : idx], idx + 1
    return None


def _inspect_humming_cuh_signature(humming_inc: Path) -> dict[str, Any]:
    """Verify `::humming<...>(...)` template & AS (input_scale) argument slot in humming.cuh."""
    cuh_path = humming_inc / "humming" / "kernel" / "humming.cuh"
    if not cuh_path.is_file():
        return {"verified": False, "reason": f"missing {cuh_path}", "as_param_index": 3, "element_as_template_idx": None}

    src = cuh_path.read_text(encoding="utf-8", errors="replace")
    # Strip C/C++ comments so regex/delimiters never match commented-out declarations.
    src_nc = re.sub(r"/\*.*?\*/", "", src, flags=re.DOTALL)
    src_nc = re.sub(r"//[^\n]*", "", src_nc)

    m_global = re.search(
        r"__global__\s+(?:(?:__launch_bounds__\s*\((?:[^()]+|\([^()]*\))*\)\s+)?void"
        r"|void\s+__launch_bounds__\s*\((?:[^()]+|\([^()]*\))*\))\s+humming\s*\(",
        src_nc,
    )
    if m_global is None:
        return {
            "verified": False,
            "reason": "could not locate __global__ void humming(...) in humming.cuh",
            "as_param_index": 3,
            "element_as_template_idx": None,
        }

    # Open paren of `humming(` is the final character of m_global.
    open_paren = m_global.end() - 1
    extracted = _extract_balanced(src_nc, open_paren, "(", ")")
    if extracted is None:
        return {
            "verified": False,
            "reason": "unbalanced parameter list for void humming(...)",
            "as_param_index": 3,
            "element_as_template_idx": None,
        }
    fparams_str, _ = extracted
    fparams = _split_cpp_top_level(fparams_str)

    # Identify exact 0-based index of input_scale (AS, excluding AS2 / routed_scale).
    as_indices: list[int] = []
    for idx, param in enumerate(fparams):
        if re.search(r"kUseTmaAS\b|\bptr_as\b|\bas_ptr\b|\binput_scale\b|\bAS\b", param) and not re.search(
            r"kUseTmaAS2\b|\bptr_as2\b|\bAS2\b", param
        ):
            as_indices.append(idx)

    if as_indices and as_indices[0] != 3:
        raise RuntimeError(
            f"humming.cuh AS (input_scale) parameter index mismatch: expected 3, "
            f"found {as_indices[0]} in params={fparams}"
        )

    # Inspect preceding `template <...>` parameter list for optional ElementAS template arg.
    element_as_template_idx: int | None = None
    tparam_count: int | None = None
    prefix = src_nc[: m_global.start()]
    t_pos = prefix.rfind("template")
    if t_pos != -1:
        open_angle = prefix.find("<", t_pos)
        t_ext = _extract_balanced(prefix, open_angle, "<", ">")
        if t_ext is not None:
            tparams = _split_cpp_top_level(t_ext[0])
            tparam_count = len(tparams)
            for idx, tp in enumerate(tparams):
                if re.search(r"\bElementAS\b", tp):
                    element_as_template_idx = idx
                    break

    return {
        "verified": bool(as_indices),
        "cuh_path": str(cuh_path),
        "as_param_index": as_indices[0] if as_indices else 3,
        "as_param_decl": fparams[3] if len(fparams) > 3 else None,
        "param_count": len(fparams),
        "template_param_count": tparam_count,
        "element_as_template_idx": element_as_template_idx,
    }


def _candidate_tile_configs(
    shape_n: int,
    shape_k: int,
    weight_dtype: int,
    block_m_tier: int = 16,
) -> list[tuple[tuple[int, int, int], tuple[int, int, int], int]]:
    """Ordered SM75 CTA/warp tile candidates that fit Turing's 64 KiB SMEM budget."""
    candidates: list[tuple[tuple[int, int, int], tuple[int, int, int], int]] = []
    if weight_dtype == SM75_HUMMING_W_INT8_GROUP128:
        # Contract C-R1B verified SM75 W8A8 DynamicGroup128 m8n8k16 configs (SMEM <= 28 KiB, 2 CTA/SM).
        # Require exact unpadded alignment (shape_n % bn == 0, shape_k % bk == 0) to share
        # single-copy Humming flat-weight [E, K/16, N, 16] with int8_gemv_sm75.cu.
        if block_m_tier == 64:
            if shape_k >= 64 and shape_n >= 128 and (shape_n % 128) == 0:
                candidates.append(((64, 128, 64), (32, 32, 64), 2))
                candidates.append(((64, 128, 64), (16, 32, 64), 2))
            if shape_k >= 64 and shape_n >= 64 and (shape_n % 64) == 0:
                candidates.append(((64, 64, 64), (32, 32, 64), 2))
                candidates.append(((64, 64, 64), (16, 32, 64), 2))
                candidates.append(((64, 64, 64), (32, 16, 64), 2))
            return candidates
        # bm=16 decode / small-M tier
        if shape_k >= 64 and shape_n >= 128 and (shape_n % 128) == 0:
            candidates.append(((16, 128, 64), (16, 32, 64), 2))
            candidates.append(((16, 128, 64), (16, 64, 64), 2))
        if shape_k >= 64 and shape_n >= 64 and (shape_n % 64) == 0:
            candidates.append(((16, 64, 64), (16, 32, 64), 2))
            candidates.append(((16, 64, 64), (16, 16, 64), 2))
        return candidates

    if block_m_tier == 64:
        # Track I SM75 Large-Tile Prefill optimization (bm=64 ONLY; zero change to bm=16 decode!):
        # For NVFP4 with N % 128 == 0, prioritize (64, 128, 64) 2-stage (26.0 KiB <= 28 KiB,
        # 2 CTAs/SM -> 2x arithmetic intensity) with automatic fallback to proven (64, 64, 64).
        # Note bk=64 guarantees exact zero-padding for K=2496 (2496 % 128 == 64)!
        if (
            weight_dtype == SM75_HUMMING_W_NVFP4_E2M1
            and shape_k >= 64
            and shape_n >= 128
            and (shape_n % 128) == 0
        ):
            candidates.append(((64, 128, 64), (32, 32, 64), 2))
            candidates.append(((64, 128, 64), (16, 32, 64), 2))
        # Proven 0 B LMEM prefill tier: bm=64, bn=64, bk=64 (2-stage SMEM <= 28 KiB, 2 CTAs/SM).
        if shape_k >= 64 and shape_n >= 64:
            candidates.append(((64, 64, 64), (16, 32, 64), 2))
            candidates.append(((64, 64, 64), (32, 32, 64), 2))
            candidates.append(((64, 64, 64), (32, 32, 32), 2))
            candidates.append(((64, 64, 64), (16, 32, 64), 1))
            candidates.append(((64, 64, 64), (32, 32, 64), 1))
            candidates.append(((64, 64, 64), (32, 32, 32), 1))
            candidates.append(((64, 64, 64), (16, 64, 32), 1))
        if (
            shape_k >= 128
            and (shape_k % 128) == 0
            and shape_n >= 64
            and weight_dtype == SM75_HUMMING_W_NVFP4_E2M1
        ):
            candidates.append(((64, 64, 128), (32, 32, 64), 1))
            candidates.append(((64, 64, 128), (16, 32, 64), 1))
        return candidates

    # Decode tier (bm=16): proven 0 B LMEM Turing default from Phase 0 prototype.
    # Require (shape_k % 128) == 0 before selecting bk=128 so shapes like Muse-Glimmer TP8
    # MLP Down (K=2496, 2496 % 128 == 64) strictly select zero-pad bk=64, while preserving
    # 100% identical tile selection for all existing Qwen4 / Qwen3.8 decode shapes!
    if shape_k >= 128 and (shape_k % 128) == 0 and shape_n >= 64:
        candidates.append(((16, 64, 128), (16, 32, 64), 2))
    if shape_k >= 64 and shape_n >= 64:
        candidates.append(((16, 64, 64), (16, 32, 32), 2))
        candidates.append(((16, 64, 64), (16, 32, 64), 2))
    if shape_k >= 128 and (shape_k % 128) == 0 and shape_n >= 64:
        candidates.append(((16, 64, 128), (16, 32, 64), 1))
    if shape_k >= 64 and shape_n >= 64:
        candidates.append(((16, 64, 64), (16, 32, 32), 1))
        candidates.append(((16, 64, 64), (16, 32, 64), 1))
    if shape_k >= 64 and shape_n >= 32:
        candidates.append(((16, 32, 64), (16, 16, 32), 2))
        candidates.append(((16, 32, 64), (16, 16, 32), 1))
    # For FP8 (2x weight SMEM vs NVFP4), also try smaller K tile first if needed
    if weight_dtype == SM75_HUMMING_W_FP8_E4M3 and shape_k >= 64 and shape_n >= 64:
        candidates.append(((16, 64, 64), (16, 64, 32), 2))
        candidates.append(((16, 64, 64), (16, 64, 32), 1))
    return candidates


def _candidate_scale_configs(
    spec: ShapeSpec,
    valid_fields: set[str],
    dtypes_mod: Any,
    ws2_enum: Any,
) -> list[tuple[str, dict[str, Any]]]:
    """Candidate HummingKernel weight/scale kwargs ordered by production fidelity."""
    if spec.weight_dtype == SM75_HUMMING_W_NVFP4_E2M1:
        return [
            (
                "nvfp4_gs16_e4m3_tensor2",
                {
                    "b_dtype": dtypes_mod.float4e2m1,
                    "bs_dtype": dtypes_mod.float8e4m3,
                    "weight_scale_group_size": 16,
                    "weight_scale_2_type": ws2_enum.TENSOR,
                },
            )
        ]

    if spec.weight_dtype == SM75_HUMMING_W_INT8_GROUP128:
        ws2_none = _resolve_scale2_none(ws2_enum)
        iq_mode = _resolve_input_quant_dynamic_group()
        int8_cfg: dict[str, Any] = {
            "a_dtype": dtypes_mod.int8,
            "b_dtype": dtypes_mod.int8,
            "c_dtype": dtypes_mod.float16,
            "bs_dtype": dtypes_mod.float32,
            "as_dtype": dtypes_mod.float32,
            "weight_scale_group_size": 128,
            "input_scale_group_size": 128,
            "use_flat_weight": True,
            "use_m_major_input_scale": False,
            "has_zero_point": False,
        }
        if iq_mode is not None and "input_quant_mode" in valid_fields:
            int8_cfg["input_quant_mode"] = iq_mode
        if ws2_none is not None and "weight_scale_2_type" in valid_fields:
            int8_cfg["weight_scale_2_type"] = ws2_none
        return [("int8_w8a8_dynamic_group128_fp32", int8_cfg)]

    # FP8 E4M3: Qwen4 / Qwen3.8 official checkpoints use 128x128 block-wise FP32 scales.
    # Probe block-128x128 FP32 first, then group-128 FP32, block-128x128 FP16,
    # group-128 FP16, and channel FP16 so we always pick the highest-fidelity
    # SM75 config accepted by the installed Humming 0.1.20 build.
    ws2_none = _resolve_scale2_none(ws2_enum)
    base_ws2: dict[str, Any] = {}
    if ws2_none is not None and "weight_scale_2_type" in valid_fields:
        base_ws2["weight_scale_2_type"] = ws2_none

    has_gs_n = "weight_scale_group_size_n" in valid_fields
    # Guard against 128x128 FP8 block-scale mismatch: never silently substitute fp8_gs_k=64
    # when K < 128 or K % 128 != 0 (such TP8 small-K shapes use FP16 fallback).
    if spec.shape_k < 128 or (spec.shape_k % 128) != 0:
        return []
    fp8_gs_k = 128
    fp8_gs_n = 128 if (spec.shape_n >= 128 and spec.shape_n % 128 == 0) else 64

    configs: list[tuple[str, dict[str, Any]]] = []
    if has_gs_n:
        configs.append(
            (
                f"fp8_block_{fp8_gs_n}x{fp8_gs_k}_fp32",
                {
                    "b_dtype": dtypes_mod.float8e4m3,
                    "bs_dtype": dtypes_mod.float32,
                    "weight_scale_group_size": fp8_gs_k,
                    "weight_scale_group_size_n": fp8_gs_n,
                    **base_ws2,
                },
            )
        )
    configs.append(
        (
            f"fp8_group_{fp8_gs_k}_fp32",
            {
                "b_dtype": dtypes_mod.float8e4m3,
                "bs_dtype": dtypes_mod.float32,
                "weight_scale_group_size": fp8_gs_k,
                **base_ws2,
            },
        )
    )
    if has_gs_n:
        configs.append(
            (
                f"fp8_block_{fp8_gs_n}x{fp8_gs_k}_fp16",
                {
                    "b_dtype": dtypes_mod.float8e4m3,
                    "bs_dtype": dtypes_mod.float16,
                    "weight_scale_group_size": fp8_gs_k,
                    "weight_scale_group_size_n": fp8_gs_n,
                    **base_ws2,
                },
            )
        )
    configs.append(
        (
            f"fp8_group_{fp8_gs_k}_fp16",
            {
                "b_dtype": dtypes_mod.float8e4m3,
                "bs_dtype": dtypes_mod.float16,
                "weight_scale_group_size": fp8_gs_k,
                **base_ws2,
            },
        )
    )
    configs.append(
        (
            "fp8_channel_fp16",
            {
                "b_dtype": dtypes_mod.float8e4m3,
                "bs_dtype": dtypes_mod.float16,
                "weight_scale_group_size": 0,
                **base_ws2,
            },
        )
    )
    return configs


def _round_up(val: int, align: int) -> int:
    return ((val + align - 1) // align) * align


def _render_kernel_tu_and_meta(
    spec: ShapeSpec,
    kernel: Any,
    chosen_scale_tag: str,
    chosen_block: tuple[int, int, int],
    chosen_warp: tuple[int, int, int],
    chosen_ctas: int,
    cuh_sig: dict[str, Any] | None = None,
) -> tuple[str | None, dict[str, Any] | None, str | None]:
    # Strip `extern "C" __constant__` metadata symbols so multiple kernels link into one .so
    stripped_code = re.sub(r'extern\s+"C"\s+__constant__\s+', "static __constant__ ", kernel.code)
    m_inc = re.search(r"(#include\s+<humming/kernel/humming[^>]*>)", stripped_code)
    if m_inc is None:
        return None, None, "Could not locate #include <humming/kernel/humming*.cuh> in rendered code"
    header_part = stripped_code[: m_inc.end()]
    body_part = stripped_code[m_inc.end() :]

    k_shape_n = int(kernel.shape_n)
    k_shape_k = int(kernel.shape_k)
    pad_n_out = int(kernel.pad_shape[1])
    pad_k_out = int(kernel.pad_shape[2])
    c_symbol = spec.c_symbol
    ns = spec.namespace

    extra_targs = ""
    if (
        spec.is_int8_group128
        and cuh_sig is not None
        and cuh_sig.get("element_as_template_idx") is not None
    ):
        el_as_idx = int(cuh_sig["element_as_template_idx"])
        if el_as_idx != 12:
            raise RuntimeError(
                f"Unexpected ElementAS template parameter index {el_as_idx} in humming.cuh "
                "(expected 12 immediately after TuningConfig)"
            )
        if getattr(kernel, "as_dtype", None) is not None:
            extra_targs = f",\n        {kernel.as_dtype.to_cpp_str()}"

    tpl_args = (
        f"MmaOpClass,\n"
        f"        Shape<0, {k_shape_n}, {k_shape_k}>,\n"
        f"        Shape<{chosen_block[0]}, {chosen_block[1]}, {chosen_block[2]}>,\n"
        f"        Shape<{chosen_warp[0]}, {chosen_warp[1]}, {chosen_warp[2]}>,\n"
        f"        Shape<0, {pad_n_out}, {pad_k_out}>,\n"
        f"        {kernel.a_dtype.to_cpp_str()},\n"
        f"        {kernel.b_dtype.to_cpp_str()},\n"
        f"        {kernel.c_dtype.to_cpp_str()},\n"
        f"        {kernel.bs_dtype.to_cpp_str()},\n"
        f"        LayerConfig,\n"
        f"        ComputeConfig,\n"
        f"        TuningConfig{extra_targs}"
    )

    if spec.is_int8_group128:
        tu = f"""// Auto-generated offline by codegen_humming_aot.py (ZERO PyTorch / Python deps)
// Model: {spec.model} | Role: {spec.role} | Scale: {chosen_scale_tag}
#include <cuda_runtime.h>
#include <stdint.h>

{header_part}

namespace {ns} {{
{body_part}
}} // namespace {ns}

extern "C" int32_t {c_symbol}_smem_bytes(void) {{
    return static_cast<int32_t>(sizeof({ns}::SharedStorageType));
}}

extern "C" int32_t {c_symbol}_num_threads(void) {{
    return static_cast<int32_t>({ns}::TuningConfig::kNumThreads);
}}

extern "C" int32_t {c_symbol}_num_ctas_per_sm(void) {{
    return static_cast<int32_t>({ns}::TuningConfig::kNumCtasPerSm);
}}

extern "C" int32_t {c_symbol}(
    const int8_t* A,
    const float* AS,
    const int8_t* B,
    void* C,
    const float* BS,
    const uint32_t* sorted_ids,
    const uint32_t* expert_ids,
    const uint32_t* num_tokens_padded,
    const uint32_t* expert_layout,
    const void* routed_scale,
    int32_t* locks,
    uint32_t shape_m,
    uint32_t top_k,
    uint32_t num_sms,
    void* stream) {{
    using namespace {ns};
    constexpr int smem_bytes = static_cast<int>(sizeof(SharedStorageType));
    static_assert(
        smem_bytes <= {SM75_INT8_2CTA_SMEM_TARGET},
        "SM75 INT8 W8A8 DynamicGroup128 SMEM must stay <= 28 KiB (2 CTAs/SM)");
    const uint32_t num_ctas = TuningConfig::kNumCtasPerSm * (num_sms > 0 ? num_sms : 56u);
    ::humming<
        {tpl_args}><<<dim3(num_ctas, 1, 1), dim3(TuningConfig::kNumThreads, 1, 1),
                      static_cast<size_t>(smem_bytes), reinterpret_cast<cudaStream_t>(stream)>>>(
        const_cast<void*>(static_cast<const void*>(A)),
        const_cast<void*>(static_cast<const void*>(B)),
        C,
        const_cast<void*>(static_cast<const void*>(AS)),
        const_cast<void*>(routed_scale),
        const_cast<void*>(static_cast<const void*>(BS)),
        nullptr,
        nullptr,
        nullptr,
        sorted_ids,
        expert_ids,
        num_tokens_padded,
        expert_layout,
        nullptr,
        locks,
        shape_m,
        top_k,
        false);
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}}
"""
    else:
        routed_scale_assert = (
            '    static_assert(\n'
            '        LayerConfig::kHasInputScale2 && !LayerConfig::kIsTensorInputScale2,\n'
            '        "SM75 NVFP4 MoE W2 rs=1 MUST compile with LayerConfig::kHasInputScale2=true");\n'
            if spec.use_routed_scale
            else ""
        )
        tu = f"""// Auto-generated offline by codegen_humming_aot.py (ZERO PyTorch / Python deps)
// Model: {spec.model} | Role: {spec.role} | Scale: {chosen_scale_tag}
#include <cuda_runtime.h>
#include <stdint.h>

{header_part}

namespace {ns} {{
{body_part}
}} // namespace {ns}

extern "C" int32_t {c_symbol}_smem_bytes(void) {{
    return static_cast<int32_t>(sizeof({ns}::SharedStorageType));
}}

extern "C" int32_t {c_symbol}_num_threads(void) {{
    return static_cast<int32_t>({ns}::TuningConfig::kNumThreads);
}}

extern "C" int32_t {c_symbol}_num_ctas_per_sm(void) {{
    return static_cast<int32_t>({ns}::TuningConfig::kNumCtasPerSm);
}}

extern "C" int32_t {c_symbol}(
    const void* A,
    const void* B,
    void* C,
    const void* BS,
    const void* BS2,
    const uint32_t* sorted_ids,
    const uint32_t* expert_ids,
    const uint32_t* num_tokens_padded,
    const uint32_t* expert_layout,
    const void* routed_scale,
    int32_t* locks,
    uint32_t shape_m,
    uint32_t top_k,
    uint32_t num_sms,
    void* stream) {{
    using namespace {ns};
{routed_scale_assert}    constexpr int smem_bytes = static_cast<int>(sizeof(SharedStorageType));
    if constexpr (smem_bytes > 49152) {{
        static bool attr_done[64] = {{}};
        int dev = 0;
        cudaGetDevice(&dev);
        if (!attr_done[dev & 63]) {{
            cudaError_t e = cudaFuncSetAttribute(
                ::humming<
                    {tpl_args}>,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                smem_bytes);
            if (e != cudaSuccess) return -1;
            attr_done[dev & 63] = true;
        }}
    }}
    const uint32_t num_ctas = TuningConfig::kNumCtasPerSm * (num_sms > 0 ? num_sms : 56u);
    ::humming<
        {tpl_args}><<<dim3(num_ctas, 1, 1), dim3(TuningConfig::kNumThreads, 1, 1),
                      static_cast<size_t>(smem_bytes), reinterpret_cast<cudaStream_t>(stream)>>>(
        const_cast<void*>(A),
        const_cast<void*>(B),
        C,
        nullptr,
        const_cast<void*>(routed_scale),
        const_cast<void*>(BS),
        nullptr,
        nullptr,
        const_cast<void*>(BS2),
        sorted_ids,
        expert_ids,
        num_tokens_padded,
        expert_layout,
        nullptr,
        locks,
        shape_m,
        top_k,
        false);
    return cudaGetLastError() == cudaSuccess ? 0 : -2;
}}
"""

    as_dtype_obj = getattr(kernel, "as_dtype", None)
    meta = {
        **spec.to_catalog_dict(),
        "scale_config": chosen_scale_tag,
        "kernel_shape_n": k_shape_n,
        "kernel_shape_k": k_shape_k,
        "pad_shape": [0, pad_n_out, pad_k_out],
        "block_shape": list(chosen_block),
        "warp_shape": list(chosen_warp),
        "num_threads": int(kernel.num_threads),
        "num_ctas_per_sm": chosen_ctas,
        "estimated_smem": int(kernel.estimated_smem_size),
        "a_dtype_cpp": kernel.a_dtype.to_cpp_str(),
        "b_dtype_cpp": kernel.b_dtype.to_cpp_str(),
        "c_dtype_cpp": kernel.c_dtype.to_cpp_str(),
        "bs_dtype_cpp": kernel.bs_dtype.to_cpp_str(),
        "as_dtype_cpp": as_dtype_obj.to_cpp_str() if as_dtype_obj is not None else None,
        "use_flat_weight": bool(getattr(kernel, "use_flat_weight", False)),
        "should_apply_bs_on_c": bool(getattr(kernel, "should_apply_bs_on_c", False)),
        "use_m_major_input_scale": bool(getattr(kernel, "use_m_major_input_scale", False)),
        "is_group_input_scale": bool(getattr(kernel, "is_group_input_scale", False)),
    }
    return tu, meta, None


def instantiate_and_render_candidates(
    spec: ShapeSpec,
    offline_cls: type,
    cuh_sig: dict[str, Any] | None = None,
    max_candidates: int | None = None,
) -> tuple[list[tuple[str, dict[str, Any]]], str | None]:
    """Validate `spec` against OfflineSm75HummingKernel and render ordered candidate TUs.

    For INT8 Group128 specs, collecting all valid SMEM<=28KiB candidates lets the
    build stage automatically fall back to a smaller tile (e.g. (64,64,64)) if C++
    `sizeof(SharedStorageType)` trips `static_assert(smem_bytes <= 28672)` in nvcc.
    """
    from humming import dtypes
    from humming.config import GemmType, MmaType, WeightScale2Type

    valid_fields = {f.name for f in dataclasses.fields(offline_cls) if f.init}
    gemm_type = GemmType.DENSE if spec.gemm_kind == SM75_HUMMING_DENSE else GemmType.INDEXED
    scale_candidates = _candidate_scale_configs(spec, valid_fields, dtypes, WeightScale2Type)
    tile_candidates = _candidate_tile_configs(
        spec.shape_n, spec.shape_k, spec.weight_dtype, spec.block_m_tier
    )

    last_err = "no candidate tile/scale config matched"
    first_meaningful_err: str | None = None
    rendered: list[tuple[str, dict[str, Any]]] = []
    smem_rejected_history: list[dict[str, Any]] = []
    # Collect multiple ordered candidates for INT8 Group128 AND large-tile prefill (bm>=64)
    # so nvcc automatically falls back to proven 0 B LMEM (64,64,64) if (64,128,64) spills.
    limit = (
        max_candidates
        if max_candidates is not None
        else (None if (spec.is_int8_group128 or spec.block_m_tier >= 64) else 1)
    )

    for scale_tag, scale_kwargs in scale_candidates:
        for block_shape, warp_shape, num_ctas_per_sm in tile_candidates:
            bm, bn, bk = block_shape
            # Compute clean alignment padding when shape_n or shape_k is non-aligned
            padded_n = _round_up(spec.shape_n, bn)
            padded_k = _round_up(spec.shape_k, bk)
            pad_n = padded_n - spec.shape_n
            pad_k = padded_k - spec.shape_k

            if spec.is_int8_group128 and (pad_n != 0 or pad_k != 0):
                last_err = (
                    f"{scale_tag} block={block_shape}: INT8 Group128 requires unpadded alignment "
                    f"(pad_n={pad_n}, pad_k={pad_k})"
                )
                continue

            kwargs: dict[str, Any] = {
                "sm_version": 75,
                "shape_n": padded_n,
                "shape_k": padded_k,
                "num_experts": spec.num_experts,
                "a_dtype": dtypes.float16,
                "c_dtype": dtypes.float16,
                "use_routed_output_scale": spec.use_routed_scale,
                "gemm_type": gemm_type,
                "mma_type": MmaType.MMA,
                "block_shape": block_shape,
                "warp_shape": warp_shape,
                "num_stages": 2,
                "num_ctas_per_sm": num_ctas_per_sm,
                "use_stream_k": spec.use_stream_k,
                "use_tma": False,
                "use_warp_spec": False,
                "use_pdl": False,
                **scale_kwargs,
            }
            if (pad_n > 0 or pad_k > 0) and "pad_shape" in valid_fields:
                kwargs["pad_shape"] = (0, pad_n, pad_k)
            elif pad_n > 0 or pad_k > 0:
                last_err = f"shape ({spec.shape_n},{spec.shape_k}) unaligned to block ({bn},{bk}) and pad_shape unsupported"
                continue

            # Fail closed: NEVER silently drop `use_routed_output_scale` when an NVFP4 MoE W2
            # kernel requires per-route FP32 output scaling (AS2), otherwise all routed experts
            # sum unweighted and silently corrupt model outputs.
            if spec.use_routed_scale and "use_routed_output_scale" not in valid_fields:
                raise RuntimeError(
                    f"{spec.c_symbol}: OfflineSm75HummingKernel lacks `use_routed_output_scale`; "
                    "refusing to silently compile broken rs=1 NVFP4 MoE W2 kernel"
                )

            # Drop any other optional kwargs not present in installed HummingKernel dataclass
            filtered_kwargs = {k: v for k, v in kwargs.items() if k in valid_fields}
            try:
                cand = offline_cls(**filtered_kwargs)
                if spec.use_routed_scale and not (
                    bool(getattr(cand, "has_input_scale_2", False))
                    and bool(getattr(cand, "is_token_input_scale_2", False))
                ):
                    raise RuntimeError(
                        f"{spec.c_symbol}: spec.use_routed_scale=True but candidate resolved "
                        f"has_input_scale_2={getattr(cand, 'has_input_scale_2', None)}, "
                        f"is_token_input_scale_2={getattr(cand, 'is_token_input_scale_2', None)}"
                    )
                smem_est = int(getattr(cand, "estimated_smem_size", 0))
                if spec.is_int8_group128:
                    if smem_est > SM75_INT8_2CTA_SMEM_TARGET:
                        last_err = (
                            f"{scale_tag} block={block_shape} warp={warp_shape}: "
                            f"INT8 smem {smem_est}B > {SM75_INT8_2CTA_SMEM_TARGET}B (28 KiB)"
                        )
                        smem_rejected_history.append({
                            "rejected_block_shape": list(block_shape),
                            "rejected_warp_shape": list(warp_shape),
                            "estimated_smem": smem_est,
                            "reason": f"estimated_smem {smem_est}B > {SM75_INT8_2CTA_SMEM_TARGET}B (28 KiB)",
                        })
                        continue
                    # Enforce Contract C-R1B single-copy zero-redundancy layout invariants.
                    if not bool(getattr(cand, "use_flat_weight", True)):
                        last_err = f"{scale_tag} block={block_shape}: expected use_flat_weight=True"
                        continue
                    if bool(getattr(cand, "should_apply_bs_on_c", False)):
                        last_err = f"{scale_tag} block={block_shape}: expected should_apply_bs_on_c=False"
                        continue
                    if bool(getattr(cand, "use_m_major_input_scale", False)):
                        last_err = f"{scale_tag} block={block_shape}: expected use_m_major_input_scale=False"
                        continue
                    if not bool(getattr(cand, "is_group_input_scale", True)):
                        last_err = f"{scale_tag} block={block_shape}: expected is_group_input_scale=True"
                        continue
                else:
                    if smem_est > SM75_MAX_SMEM_BYTES:
                        last_err = (
                            f"{scale_tag} block={block_shape} warp={warp_shape} "
                            f"ctas={num_ctas_per_sm}: smem {smem_est}B > {SM75_MAX_SMEM_BYTES}B"
                        )
                        continue
                    if smem_est * num_ctas_per_sm > SM75_MAX_SMEM_BYTES and num_ctas_per_sm > 1:
                        last_err = (
                            f"{scale_tag} block={block_shape} ctas={num_ctas_per_sm}: "
                            f"smem*ctas {smem_est * num_ctas_per_sm}B > {SM75_MAX_SMEM_BYTES}B"
                        )
                        continue
                    if spec.block_m_tier == 64 and num_ctas_per_sm == 2 and smem_est > SM75_PREFILL_2CTA_SMEM_TARGET:
                        # Prefer <= 28 KiB/CTA for 2 CTAs/SM (leaves 8 KiB L1 on Turing); allow fallback to 1 CTA/SM.
                        if smem_est > 32768:
                            last_err = (
                                f"{scale_tag} block={block_shape} ctas=2: smem {smem_est}B > 32768B"
                            )
                            continue
                tu, meta, render_err = _render_kernel_tu_and_meta(
                    spec, cand, scale_tag, block_shape, warp_shape, num_ctas_per_sm, cuh_sig=cuh_sig
                )
                if tu is None or meta is None:
                    last_err = render_err or "failed to render kernel TU"
                    continue
                if spec.is_int8_group128 and smem_rejected_history:
                    meta["smem_fallback_history"] = list(smem_rejected_history)
                rendered.append((tu, meta))
                if limit is not None and len(rendered) >= limit:
                    return rendered, None
            except Exception as exc:
                tb_frames = traceback.extract_tb(exc.__traceback__)
                loc = (
                    f" ({Path(tb_frames[-1].filename).name}:{tb_frames[-1].lineno})"
                    if tb_frames
                    else ""
                )
                exc_msg = str(exc).strip()
                exc_detail = f"{type(exc).__name__}: {exc_msg}{loc}" if exc_msg else f"{type(exc).__name__}{loc}"
                last_err = f"{scale_tag} block={block_shape} warp={warp_shape} ctas={num_ctas_per_sm}: {exc_detail}"
                if first_meaningful_err is None and (exc_msg or not isinstance(exc, AssertionError)):
                    first_meaningful_err = last_err
        if rendered and not spec.is_int8_group128:
            break

    if not rendered:
        if first_meaningful_err and first_meaningful_err != last_err:
            return [], f"{first_meaningful_err} | last: {last_err}"
        return [], first_meaningful_err or last_err
    return rendered, None


def instantiate_and_render_spec(
    spec: ShapeSpec,
    offline_cls: type,
    cuh_sig: dict[str, Any] | None = None,
) -> tuple[str | None, dict[str, Any] | None, str | None]:
    """Validate `spec` against OfflineSm75HummingKernel and render its primary .cu TU.

    Returns (tu_source, metadata_dict, error_reason). If the shape violates
    Humming SM75 constraints even after tile/pad fallback, returns (None, None, reason).
    """
    rendered, err = instantiate_and_render_candidates(
        spec, offline_cls, cuh_sig=cuh_sig, max_candidates=1
    )
    if not rendered:
        return None, None, err
    tu, meta = rendered[0]
    return tu, meta, None


def render_registry_inc(compiled_entries: list[tuple[ShapeSpec, dict[str, Any]]]) -> str:
    """Render `humming_generated_registry.inc` consumed by `humming_aot_dispatch.cu`."""
    fp_entries = [(s, m) for s, m in compiled_entries if not s.is_int8_group128]
    int8_entries = [(s, m) for s, m in compiled_entries if s.is_int8_group128]

    lines: list[str] = [
        "// SPDX-License-Identifier: Apache-2.0",
        "// Auto-generated offline by rt/csrc/codegen_humming_aot.py — DO NOT EDIT.",
        "// Include via -DSM75_HUMMING_REGISTRY_INC=\".../humming_generated_registry.inc\".",
        "",
        "extern \"C\" {",
    ]
    for spec, _meta in fp_entries:
        lines.append(
            f"int32_t {spec.c_symbol}("
            "const void* a, const void* b, void* c, const void* bs, const void* bs2, "
            "const uint32_t* sorted_ids, const uint32_t* expert_ids, "
            "const uint32_t* num_tokens_padded, const uint32_t* expert_layout, "
            "const void* routed_scale, int32_t* locks, "
            "uint32_t shape_m, uint32_t top_k, uint32_t num_sms, void* stream);"
        )
    for spec, _meta in int8_entries:
        lines.append(
            f"int32_t {spec.c_symbol}("
            "const int8_t* a, const float* as, const int8_t* b, void* c, const float* bs, "
            "const uint32_t* sorted_ids, const uint32_t* expert_ids, "
            "const uint32_t* num_tokens_padded, const uint32_t* expert_layout, "
            "const void* routed_scale, int32_t* locks, "
            "uint32_t shape_m, uint32_t top_k, uint32_t num_sms, void* stream);"
        )
    lines.extend([
        "} // extern \"C\"",
        "",
        "static const Sm75HummingKernelEntry kSm75HummingRegistry[] = {",
    ])
    for spec, meta in fp_entries:
        kind_macro = (
            "SM75_HUMMING_DENSE"
            if spec.gemm_kind == SM75_HUMMING_DENSE
            else "SM75_HUMMING_MOE_INDEXED"
        )
        dtype_macro = (
            "SM75_HUMMING_W_NVFP4_E2M1"
            if spec.weight_dtype == SM75_HUMMING_W_NVFP4_E2M1
            else "SM75_HUMMING_W_FP8_E4M3"
        )
        bm, bn, bk = meta["block_shape"]
        rs = 1 if spec.use_routed_scale else 0
        sk = 1 if spec.use_stream_k else 0
        max_m_lit = "0xFFFFFFFFu" if spec.max_m >= UINT32_MAX_VAL else f"{spec.max_m}u"
        lines.append(
            f"    {{{kind_macro}, {dtype_macro}, {spec.num_experts}u, "
            f"{spec.shape_n}u, {spec.shape_k}u, {rs}, {sk}, "
            f"{spec.min_m}u, {max_m_lit}, "
            f"{bm}u, {bn}u, {bk}u, &{spec.c_symbol}, \"{spec.c_symbol}\"}},"
        )
    if not fp_entries:
        lines.append("    {0, 0, 0u, 0u, 0u, 0, 0, 0u, 0u, 0u, 0u, 0u, nullptr, nullptr},")
    lines.extend([
        "};",
        f"static constexpr int32_t kSm75HummingRegistryCount = {len(fp_entries)};",
        "",
        "#define SM75_HUMMING_INT8_REGISTRY_DEFINED 1",
        "static const Sm75HummingInt8KernelEntry kSm75HummingInt8Registry[] = {",
    ])
    for spec, meta in int8_entries:
        kind_macro = (
            "SM75_HUMMING_DENSE"
            if spec.gemm_kind == SM75_HUMMING_DENSE
            else "SM75_HUMMING_MOE_INDEXED"
        )
        bm, bn, bk = meta["block_shape"]
        rs = 1 if spec.use_routed_scale else 0
        sk = 1 if spec.use_stream_k else 0
        max_m_lit = "0xFFFFFFFFu" if spec.max_m >= UINT32_MAX_VAL else f"{spec.max_m}u"
        lines.append(
            f"    {{{kind_macro}, {spec.num_experts}u, "
            f"{spec.shape_n}u, {spec.shape_k}u, {rs}, {sk}, "
            f"{spec.min_m}u, {max_m_lit}, "
            f"{bm}u, {bn}u, {bk}u, &{spec.c_symbol}, \"{spec.c_symbol}\"}},"
        )
    if not int8_entries:
        lines.append("    {0, 0u, 0u, 0u, 0, 0, 0u, 0u, 0u, 0u, 0u, nullptr, nullptr},")
    lines.extend([
        "};",
        f"static constexpr int32_t kSm75HummingInt8RegistryCount = {len(int8_entries)};",
        "",
    ])
    return "\n".join(lines)


def _parse_cuobjdump_resource_usage(res_text: str) -> list[dict[str, Any]]:
    kernels: list[dict[str, Any]] = []
    cur_func: str | None = None
    for line in res_text.splitlines():
        m_fn = re.match(r"^\s*Function\s+([^\s:]+):", line)
        if m_fn:
            cur_func = m_fn.group(1)
            if "REG:" not in line:
                continue
        if cur_func and "REG:" in line:
            m_reg = re.search(r"REG:(\d+)", line)
            m_smem = re.search(r"SHARED:(\d+)", line)
            m_lmem = re.search(r"LOCAL:(\d+)", line)
            m_stack = re.search(r"STACK:(\d+)", line)
            kernels.append({
                "func": cur_func,
                "reg": int(m_reg.group(1)) if m_reg else 0,
                "smem": int(m_smem.group(1)) if m_smem else 0,
                "local": int(m_lmem.group(1)) if m_lmem else 0,
                "stack": int(m_stack.group(1)) if m_stack else 0,
            })
            cur_func = None
    return kernels


def _audit_object_zero_lmem(obj_path: Path, max_stack_bytes: int | None = None) -> list[dict[str, Any]]:
    """Enforce LOCAL == 0 B (and optional STACK <= max_stack_bytes) on a compiled `.o` object."""
    res = subprocess.check_output(["cuobjdump", "--dump-resource-usage", str(obj_path)], text=True)
    kernels = _parse_cuobjdump_resource_usage(res)
    if not kernels:
        raise RuntimeError(f"TU object {obj_path} produced 0 kernels in cuobjdump --dump-resource-usage")
    spilled = [k for k in kernels if k["local"] > 0]
    if spilled:
        max_l = max(k["local"] for k in spilled)
        raise RuntimeError(
            f"TU {obj_path.name} violated 0 B LMEM gate (max={max_l} B): "
            f"{[(k['func'], k['local']) for k in spilled[:3]]}"
        )
    if max_stack_bytes is not None:
        over_stack = [k for k in kernels if k["stack"] > max_stack_bytes]
        if over_stack:
            max_s = max(k["stack"] for k in over_stack)
            raise RuntimeError(
                f"TU {obj_path.name} violated STACK <= {max_stack_bytes} B gate (max={max_s} B): "
                f"{[(k['func'], k['stack']) for k in over_stack[:3]]}"
            )
    return kernels


def _is_int8_smem_static_assert_error(output: str) -> bool:
    if "SM75 INT8 W8A8 DynamicGroup128 SMEM" in output:
        return True
    has_assert = bool(re.search(r"static[_ ]assert|static assertion failed", output, re.IGNORECASE))
    has_smem = bool(re.search(r"smem_bytes|28672|28\s*KiB|SharedStorageType", output, re.IGNORECASE))
    return has_assert and has_smem


def _prepare_humming_include_override(humming_include: Path, out_dir: Path) -> Path:
    """Create `<out_dir>/include_override` with Humming 0.1.20 FP32 BS mainloop fix.

    Upstream Humming 0.1.20 `humming/arith/mainloop_arith.cuh` omits the
    `!kIsF16Accum && ElementBS::kBits == 32` branch in
    `may_process_as_and_bs_before_apply_on_c`, leaving `dq_bs` zero-initialized
    for `bs_dtype = float32` (W8A8 DynamicGroup128). Patching into an isolated
    `-I` override directory placed before `-I<humming_include>` keeps the base
    container image untouched and 100% offline reproducible.
    """
    src_path = humming_include / "humming" / "arith" / "mainloop_arith.cuh"
    if not src_path.is_file():
        raise RuntimeError(f"Missing Humming header for FP32 BS override: {src_path}")

    src = src_path.read_text(encoding="utf-8")
    override_root = out_dir / "include_override"
    dst_path = override_root / "humming" / "arith" / "mainloop_arith.cuh"
    dst_path.parent.mkdir(parents=True, exist_ok=True)

    m_fn = re.search(
        r"\bmay_process_as_and_bs_before_apply_on_c\s*\([^;{}]*\)\s*(?:const\s*)?\{",
        src,
        flags=re.DOTALL,
    )
    if m_fn is None:
        raise RuntimeError(
            f"Anchor missing in {src_path}: could not locate may_process_as_and_bs_before_apply_on_c definition"
        )
    fn_open_brace = m_fn.end() - 1
    fn_ext = _extract_balanced(src, fn_open_brace, "{", "}")
    if fn_ext is None:
        raise RuntimeError(
            f"Anchor malformed in {src_path}: unbalanced body for may_process_as_and_bs_before_apply_on_c"
        )
    fn_body, _fn_end = fn_ext
    fn_body_start = fn_open_brace + 1

    # Idempotent: if already contains ElementBS::kBits == 32 inside the function, reuse directly.
    if re.search(r"ElementBS::kBits\s*==\s*32\b", fn_body):
        if src_path.resolve() != dst_path.resolve():
            dst_path.write_text(src, encoding="utf-8", newline="\n")
        return override_root

    b16_open_rel: int | None = None
    b16_body: str | None = None
    b16_end_rel: int | None = None
    for m_if in re.finditer(r"(?:else\s+)?if\s+constexpr\s*\(", fn_body):
        cond_ext = _extract_balanced(fn_body, m_if.end() - 1, "(", ")")
        if cond_ext is None:
            continue
        cond_text, after_cond = cond_ext
        if "!kIsF16Accum" not in cond_text or not re.search(r"ElementBS::kBits\s*==\s*16\b", cond_text):
            continue
        m_brace = re.match(r"\s*\{", fn_body[after_cond:])
        if m_brace is None:
            continue
        cand_open = after_cond + m_brace.end() - 1
        cand_ext = _extract_balanced(fn_body, cand_open, "{", "}")
        if cand_ext is None:
            raise RuntimeError(
                f"Anchor malformed in {src_path}: unbalanced '!kIsF16Accum && ElementBS::kBits == 16' block"
            )
        b16_open_rel = cand_open
        b16_body, b16_end_rel = cand_ext
        break

    if b16_open_rel is None or b16_body is None or b16_end_rel is None:
        raise RuntimeError(
            f"Anchor missing in {src_path}: could not locate '!kIsF16Accum && ElementBS::kBits == 16' branch "
            "inside may_process_as_and_bs_before_apply_on_c"
        )
    if not re.search(
        r"dq_bs_vals\[i\]\s*=\s*F16Conversion<ElementBS>::num22float2\(bs_vals\[i\]\);",
        b16_body,
    ):
        raise RuntimeError(
            f"Anchor missing in {src_path}: expected "
            "'dq_bs_vals[i] = F16Conversion<ElementBS>::num22float2(bs_vals[i]);' "
            "inside '!kIsF16Accum && ElementBS::kBits == 16' branch"
        )

    close_brace_idx = fn_body_start + b16_end_rel - 1
    if src[close_brace_idx] != "}":
        raise RuntimeError(f"Internal anchor error in {src_path}: expected '}}' at offset {close_brace_idx}")

    line_start = src.rfind("\n", 0, close_brace_idx) + 1
    indent = src[line_start:close_brace_idx]
    if indent.strip():
        indent = "      "

    patch_branch = (
        "} else if constexpr (!kIsF16Accum && ElementBS::kBits == 32) {\n"
        f"{indent}  const uint32_t *bs_vals = bs[buffer_id];\n"
        f"{indent}  PRAGMA_UNROLL\n"
        f"{indent}  for (uint32_t i = 0; i < kNumBSPerGroup; i++)\n"
        f"{indent}    dq_bs[i] = bs_vals[i];\n"
        f"{indent}}}"
    )
    patched_src = src[:close_brace_idx] + patch_branch + src[close_brace_idx + 1 :]
    dst_path.write_text(patched_src, encoding="utf-8", newline="\n")
    return override_root


def nvcc_compile_tu(
    cu_path: Path,
    obj_path: Path,
    humming_inc: Path,
    *,
    include_override: Path | None = None,
    require_zero_lmem: bool = False,
    max_stack_bytes: int | None = None,
    capture_output: bool = False,
) -> Path:
    inc_flags = (
        [f"-I{include_override}", f"-I{humming_inc}"]
        if include_override is not None
        else [f"-I{humming_inc}"]
    )
    cmd = [
        "nvcc",
        "-std=c++17",
        "-O3",
        "-DHUMMING_DEBUG_KERNEL=0",
        "--expt-relaxed-constexpr",
        "--expt-extended-lambda",
        "--ptxas-options=--register-usage-level=10",
        "--diag-suppress=39,161,174,177,186,940,1444",
        "-gencode=arch=compute_75,code=sm_75",
        "-Xcompiler", "-fPIC",
        "-Xptxas", "-v",
        *inc_flags,
        "-c", str(cu_path),
        "-o", str(obj_path),
    ]
    subprocess.run(cmd, check=True, capture_output=capture_output, text=capture_output)
    if require_zero_lmem:
        _audit_object_zero_lmem(obj_path, max_stack_bytes=max_stack_bytes)
    return obj_path


def _compile_tu_with_fallback(
    spec: ShapeSpec,
    cu_path: Path,
    obj_path: Path,
    humming_inc: Path,
    candidates: list[tuple[str, dict[str, Any]]],
    strict_zero_lmem: bool,
    include_override: Path | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Compile a TU, retrying fallback tile candidates on SMEM or LMEM/STACK overflow."""
    if not spec.is_int8_group128:
        if len(candidates) <= 1:
            nvcc_compile_tu(
                cu_path,
                obj_path,
                humming_inc,
                include_override=include_override,
                require_zero_lmem=False,
            )
            return obj_path, candidates[0][1]
        fallback_history: list[dict[str, Any]] = []
        for idx, (tu_src, cand_meta) in enumerate(candidates):
            if idx > 0:
                cu_path.write_text(tu_src, encoding="utf-8", newline="\n")
            is_last = idx + 1 >= len(candidates)
            try:
                nvcc_compile_tu(
                    cu_path,
                    obj_path,
                    humming_inc,
                    include_override=include_override,
                    require_zero_lmem=strict_zero_lmem and not is_last,
                    max_stack_bytes=96 if not is_last else None,
                    capture_output=not is_last,
                )
                final_meta = dict(cand_meta)
                if fallback_history:
                    final_meta["tile_fallback_history"] = fallback_history
                return obj_path, final_meta
            except (subprocess.CalledProcessError, RuntimeError) as exc:
                if not is_last:
                    next_meta = candidates[idx + 1][1]
                    fallback_history.append({
                        "rejected_block_shape": cand_meta["block_shape"],
                        "rejected_warp_shape": cand_meta["warp_shape"],
                        "reason": str(exc)[:240],
                    })
                    print(
                        f"  [FALLBACK] {spec.c_symbol}: block={cand_meta['block_shape']} "
                        f"failed SM75 prefill gate; retrying candidate {idx + 1}/{len(candidates) - 1} "
                        f"block={next_meta['block_shape']} warp={next_meta['warp_shape']}",
                        flush=True,
                    )
                    continue
                raise
        raise RuntimeError(f"Exhausted all prefill tile candidates for {spec.c_symbol}")

    fallback_history: list[dict[str, Any]] = []
    for idx, (tu_src, cand_meta) in enumerate(candidates):
        if idx > 0:
            cu_path.write_text(tu_src, encoding="utf-8", newline="\n")
        try:
            nvcc_compile_tu(
                cu_path,
                obj_path,
                humming_inc,
                include_override=include_override,
                require_zero_lmem=strict_zero_lmem,
                capture_output=True,
            )
            final_meta = dict(cand_meta)
            prior_history = list(cand_meta.get("smem_fallback_history") or [])
            combined_history = prior_history + fallback_history
            if combined_history:
                final_meta["smem_fallback_history"] = combined_history
            return obj_path, final_meta
        except subprocess.CalledProcessError as exc:
            combined = ((exc.stdout or "") + "\n" + (exc.stderr or "")).strip()
            if _is_int8_smem_static_assert_error(combined) and idx + 1 < len(candidates):
                next_meta = candidates[idx + 1][1]
                fallback_history.append({
                    "rejected_block_shape": cand_meta["block_shape"],
                    "rejected_warp_shape": cand_meta["warp_shape"],
                    "estimated_smem": cand_meta["estimated_smem"],
                    "reason": "nvcc static_assert(smem_bytes <= 28672) failed",
                })
                print(
                    f"  [FALLBACK] {spec.c_symbol}: block={cand_meta['block_shape']} "
                    f"warp={cand_meta['warp_shape']} exceeded 28 KiB C++ SharedStorageType; "
                    f"retrying candidate {idx + 1}/{len(candidates) - 1} "
                    f"block={next_meta['block_shape']} warp={next_meta['warp_shape']}",
                    flush=True,
                )
                continue
            if combined:
                print(combined, file=sys.stderr, flush=True)
            raise

    raise RuntimeError(f"Exhausted all INT8 tile candidates for {spec.c_symbol}")


_REQUIRED_HUMMING_DISPATCH_SYMBOLS: tuple[str, ...] = (
    "sm75_humming_gemm",
    "sm75_humming_gemm_bm",
    "sm75_humming_select_block_m",
    "sm75_humming_registered_kernel_count",
    "sm75_humming_gemm_int8_group128",
    "sm75_humming_int8_registered_kernel_count",
    "sm75_humming_repack_weight",
)
_LAUNCHER_SKIP_SUFFIXES: tuple[str, ...] = (
    "_num_threads",
    "_num_ctas_per_sm",
)


def audit_shared_library(
    so_path: Path,
    strict_zero_lmem: bool = True,
    max_local_bytes: int = 0,
    expected_int8_count: int = 0,
    expected_nvfp4_count: int = 0,
    expected_fp8_count: int = 0,
) -> dict[str, Any]:
    elf = subprocess.check_output(["cuobjdump", "--list-elf", str(so_path)], text=True)
    archs = sorted(set(re.findall(r"sm_[0-9]+", elf)))
    if archs != ["sm_75"]:
        raise RuntimeError(f"Expected strictly ['sm_75'] ELF archs, got: {archs}")

    res = subprocess.check_output(["cuobjdump", "--dump-resource-usage", str(so_path)], text=True)
    kernels = _parse_cuobjdump_resource_usage(res)

    max_local = max((k["local"] for k in kernels), default=0)
    max_stack = max((k["stack"] for k in kernels), default=0)
    nvfp4_kernels = [k for k in kernels if "sm75_humming_nvfp4_" in k["func"]]
    fp8_kernels = [k for k in kernels if "sm75_humming_fp8_" in k["func"]]
    int8_kernels = [k for k in kernels if "int8_g128" in k["func"]]
    if expected_nvfp4_count > 0 and len(nvfp4_kernels) < expected_nvfp4_count:
        raise RuntimeError(
            f"NVFP4 device kernel audit coverage mismatch: expected >= {expected_nvfp4_count} "
            f"kernel(s) matching 'sm75_humming_nvfp4_' in {so_path}, found {len(nvfp4_kernels)}"
        )
    if expected_fp8_count > 0 and len(fp8_kernels) < expected_fp8_count:
        raise RuntimeError(
            f"FP8 device kernel audit coverage mismatch: expected >= {expected_fp8_count} "
            f"kernel(s) matching 'sm75_humming_fp8_' in {so_path}, found {len(fp8_kernels)}"
        )
    if expected_int8_count > 0 and len(int8_kernels) < expected_int8_count:
        raise RuntimeError(
            f"INT8 W8A8 DynamicGroup128 audit coverage mismatch: expected >= {expected_int8_count} "
            f"kernel(s) matching 'int8_g128' in {so_path}, found {len(int8_kernels)}"
        )
    int8_max_local = max((k["local"] for k in int8_kernels), default=0)
    if strict_zero_lmem and int8_max_local > 0:
        spilled_i8 = [k["func"] for k in int8_kernels if k["local"] > 0]
        raise RuntimeError(
            f"INT8 W8A8 DynamicGroup128 LOCAL_MEM > 0 B in {len(spilled_i8)} kernel(s) "
            f"(max={int8_max_local} B): {spilled_i8[:5]}"
        )
    if strict_zero_lmem and max_local > max_local_bytes:
        spilled = [k["func"] for k in kernels if k["local"] > max_local_bytes]
        raise RuntimeError(
            f"LOCAL_MEM > {max_local_bytes} B in {len(spilled)} kernel(s) (max={max_local} B): {spilled[:5]}"
        )
    if strict_zero_lmem and max_stack > 96:
        over_stack = [k["func"] for k in kernels if k["stack"] > 96]
        raise RuntimeError(
            f"STACK > 96 B in {len(over_stack)} kernel(s) (max={max_stack} B): {over_stack[:5]}"
        )

    nm_out = subprocess.check_output(["nm", "-D", "--defined-only", str(so_path)], text=True)
    exported_syms: set[str] = set()
    for line in nm_out.splitlines():
        parts = line.split()
        if len(parts) >= 3:
            exported_syms.add(parts[-1].split("@", 1)[0])
    missing_dispatch = [s for s in _REQUIRED_HUMMING_DISPATCH_SYMBOLS if s not in exported_syms]
    if missing_dispatch:
        raise RuntimeError(
            f"Missing required Humming C-ABI dispatch/query/repack symbols in {so_path}: {missing_dispatch}"
        )

    def _collect_launchers(prefix: str) -> set[str]:
        bases: set[str] = set()
        for sym in exported_syms:
            if not sym.startswith(prefix) or sym.endswith(_LAUNCHER_SKIP_SUFFIXES):
                continue
            bases.add(sym[: -len("_smem_bytes")] if sym.endswith("_smem_bytes") else sym)
        return bases

    nvfp4_launchers = _collect_launchers("sm75_humming_nvfp4_")
    fp8_launchers = _collect_launchers("sm75_humming_fp8_")
    int8_launchers = _collect_launchers("sm75_humming_int8_g128_")
    if expected_nvfp4_count > 0 and len(nvfp4_launchers) < expected_nvfp4_count:
        raise RuntimeError(
            f"NVFP4 launcher symbol coverage mismatch in {so_path}: "
            f"expected >= {expected_nvfp4_count}, found {len(nvfp4_launchers)}"
        )
    if expected_fp8_count > 0 and len(fp8_launchers) < expected_fp8_count:
        raise RuntimeError(
            f"FP8 launcher symbol coverage mismatch in {so_path}: "
            f"expected >= {expected_fp8_count}, found {len(fp8_launchers)}"
        )
    if expected_int8_count > 0 and len(int8_launchers) < expected_int8_count:
        raise RuntimeError(
            f"INT8_G128 launcher symbol coverage mismatch in {so_path}: "
            f"expected >= {expected_int8_count}, found {len(int8_launchers)}"
        )

    ldd = subprocess.check_output(["ldd", str(so_path)], text=True)
    if re.search(r"libtorch|libpython|libc10|libaten", ldd, re.I):
        raise RuntimeError(f"Forbidden runtime dependency linked:\n{ldd}")

    return {
        "so": str(so_path),
        "size_bytes": so_path.stat().st_size,
        "archs": archs,
        "kernel_count": len(kernels),
        "nvfp4_kernel_count": len(nvfp4_kernels),
        "fp8_kernel_count": len(fp8_kernels),
        "int8_kernel_count": len(int8_kernels),
        "nvfp4_launcher_count": len(nvfp4_launchers),
        "fp8_launcher_count": len(fp8_launchers),
        "int8_launcher_count": len(int8_launchers),
        "expected_nvfp4_kernel_count": expected_nvfp4_count,
        "expected_fp8_kernel_count": expected_fp8_count,
        "expected_int8_kernel_count": expected_int8_count,
        "max_local_bytes": max_local,
        "max_stack_bytes": max_stack,
        "int8_max_local_bytes": int8_max_local,
        "max_reg": max((k["reg"] for k in kernels), default=0),
        "ldd": [line.strip() for line in ldd.splitlines() if line.strip()],
    }


def _estimate_offline_smem_bytes(
    spec: ShapeSpec,
    block_shape: tuple[int, int, int],
    num_stages: int = 2,
) -> int:
    """Conservative offline SMEM estimator matching SM75 Humming SharedStorageType."""
    bm, bn, bk = block_shape
    if spec.is_int8_group128:
        # INT8 A [bm, bk] (1B) + INT8 B [bk, bn] (1B) + FP32 BS [bn] (4B) + FP32 AS [bm] (4B)
        # over `num_stages` mainloop stages, max with FP16 epilogue C [bm, bn] (2B).
        stage_bytes = bm * bk + bk * bn + bn * 4 + bm * 4
        mainloop = stage_bytes * num_stages + 512
        epilogue = bm * bn * 2 + 512
        return max(mainloop, epilogue)
    a_bytes = bm * bk * 2
    b_bytes = (bk * bn // 2) if spec.weight_dtype == SM75_HUMMING_W_NVFP4_E2M1 else (bk * bn)
    bs_bytes = (bn * (bk // 16)) if spec.weight_dtype == SM75_HUMMING_W_NVFP4_E2M1 else (bn * 4)
    mainloop = (a_bytes + b_bytes + bs_bytes) * num_stages + 1024
    epilogue = bm * bn * 2 + 512
    return max(mainloop, epilogue)


def run_dry_run_audit(specs: list[ShapeSpec], as_json: bool = False) -> int:
    """Validate all selected ShapeSpecs offline (tile availability, SMEM<=28KiB, alignment, uniqueness)."""
    seen_symbols: set[str] = set()
    failures: list[dict[str, Any]] = []
    verified_entries: list[dict[str, Any]] = []
    max_int8_smem = 0
    max_fp_smem = 0

    for spec in specs:
        if spec.c_symbol in seen_symbols:
            failures.append({"c_symbol": spec.c_symbol, "error": "duplicate c_symbol"})
            continue
        seen_symbols.add(spec.c_symbol)

        if spec.use_routed_scale and spec.weight_dtype != SM75_HUMMING_W_NVFP4_E2M1:
            failures.append({
                "c_symbol": spec.c_symbol,
                "error": (
                    f"Humming 0.1.20 forbids use_routed_scale=True on {spec.weight_dtype_label} "
                    f"(strictly restricted to NVFP4_E2M1)"
                ),
            })
            continue

        if spec.weight_dtype == SM75_HUMMING_W_FP8_E4M3 and (
            spec.shape_k < 128 or (spec.shape_k % 128) != 0
        ):
            failures.append({
                "c_symbol": spec.c_symbol,
                "error": (
                    f"FP8_E4M3 128x128 block-scaled weights require K >= 128 and K % 128 == 0 "
                    f"(got K={spec.shape_k})"
                ),
            })
            continue

        tile_cands = _candidate_tile_configs(
            spec.shape_n, spec.shape_k, spec.weight_dtype, spec.block_m_tier
        )
        if not tile_cands:
            failures.append({
                "c_symbol": spec.c_symbol,
                "error": f"no candidate tile for N={spec.shape_n}, K={spec.shape_k}, bm={spec.block_m_tier}",
            })
            continue

        chosen: tuple[tuple[int, int, int], tuple[int, int, int], int, int] | None = None
        for block_shape, warp_shape, ctas in tile_cands:
            bm, bn, bk = block_shape
            if spec.is_int8_group128 and ((spec.shape_n % bn) != 0 or (spec.shape_k % bk) != 0):
                continue
            smem_est = _estimate_offline_smem_bytes(spec, block_shape, num_stages=2)
            smem_limit = SM75_INT8_2CTA_SMEM_TARGET if spec.is_int8_group128 else SM75_MAX_SMEM_BYTES
            if smem_est <= smem_limit and (smem_est * ctas <= SM75_MAX_SMEM_BYTES or ctas == 1):
                chosen = (block_shape, warp_shape, ctas, smem_est)
                break

        if chosen is None:
            failures.append({
                "c_symbol": spec.c_symbol,
                "error": "all tile candidates exceeded SMEM budget or alignment constraints",
            })
            continue

        block_shape, warp_shape, ctas, smem_est = chosen
        # Contract C-004 hard invariant: K=2496 (2496 % 128 == 64) MUST strictly use bk=64 (pad_k=0).
        if (spec.shape_k % 128) != 0 and (spec.shape_k % 64) == 0 and block_shape[2] != 64:
            failures.append({
                "c_symbol": spec.c_symbol,
                "error": (
                    f"shape K={spec.shape_k} (%128!=0, %64==0) MUST select bk=64, "
                    f"got block_shape={block_shape}"
                ),
            })
            continue
        if smem_est > 56 * 1024:
            failures.append({
                "c_symbol": spec.c_symbol,
                "error": f"estimated SMEM {smem_est} B > 56 KiB hard limit",
            })
            continue
        if spec.is_int8_group128:
            max_int8_smem = max(max_int8_smem, smem_est)
        else:
            max_fp_smem = max(max_fp_smem, smem_est)
        verified_entries.append({
            "c_symbol": spec.c_symbol,
            "model": spec.model,
            "gemm_kind": "DENSE" if spec.gemm_kind == SM75_HUMMING_DENSE else "MOE_INDEXED",
            "weight_dtype": spec.weight_dtype_label,
            "num_experts": spec.num_experts,
            "shape_n": spec.shape_n,
            "shape_k": spec.shape_k,
            "block_shape": list(block_shape),
            "warp_shape": list(warp_shape),
            "num_ctas_per_sm": ctas,
            "estimated_smem_bytes": smem_est,
        })

    int8_cnt = sum(1 for s in specs if s.is_int8_group128)
    int8_moe_cnt = sum(1 for s in specs if s.is_int8_group128 and s.gemm_kind == SM75_HUMMING_MOE_INDEXED)
    nvfp4_cnt = sum(1 for s in specs if s.weight_dtype == SM75_HUMMING_W_NVFP4_E2M1)
    fp8_cnt = sum(1 for s in specs if s.weight_dtype == SM75_HUMMING_W_FP8_E4M3)
    muse_cnt = sum(1 for s in specs if s.model == "muse_glimmer")
    report: dict[str, Any] = {
        "dry_run": True,
        "sm_version": 75,
        "mainloop_arith_fp32_bs_patched": True,
        "int8_smem_limit_bytes": SM75_INT8_2CTA_SMEM_TARGET,
        "strict_zero_lmem_enforced": True,
        "total_specs": len(specs),
        "verified_count": len(verified_entries),
        "failure_count": len(failures),
        "breakdown": {
            "nvfp4": nvfp4_cnt,
            "fp8": fp8_cnt,
            "int8_dense": int8_cnt - int8_moe_cnt,
            "int8_moe": int8_moe_cnt,
            "muse_glimmer": muse_cnt,
        },
        "max_int8_estimated_smem_bytes": max_int8_smem,
        "max_fp_estimated_smem_bytes": max_fp_smem,
        "failures": failures,
    }
    if as_json:
        print(json.dumps(report, indent=2))
    else:
        print(
            f"[DRY-RUN] Verified {len(verified_entries)}/{len(specs)} SM75 Humming shapes "
            f"(NVFP4={nvfp4_cnt}, FP8={fp8_cnt}, INT8_DENSE={int8_cnt - int8_moe_cnt}, "
            f"INT8_MOE={int8_moe_cnt}, MUSE_GLIMMER={muse_cnt}), "
            f"max_int8_smem={max_int8_smem} B <= {SM75_INT8_2CTA_SMEM_TARGET} B, "
            f"max_fp_smem={max_fp_smem} B <= {56 * 1024} B, "
            f"mainloop_arith_fp32_bs_patched=True, failures={len(failures)}"
        )
        for fail in failures:
            print(f"  [FAIL] {fail['c_symbol']}: {fail['error']}", file=sys.stderr)
    return 0 if not failures else 1


def print_shape_catalog(specs: list[ShapeSpec], as_json: bool = False) -> None:
    if as_json:
        print(json.dumps([s.to_catalog_dict() for s in specs], indent=2))
        return
    int8_cnt = sum(1 for s in specs if s.is_int8_group128)
    fp_cnt = len(specs) - int8_cnt
    print(
        f"VLLM-SM75-RT Humming AOT Production Shape Catalog "
        f"({len(specs)} kernels: {fp_cnt} FP8/NVFP4, {int8_cnt} INT8_G128)"
    )
    print(
        f"{'#':>3s}  {'Model':12s} {'Kind':11s} {'DType':10s} {'E':>4s} "
        f"{'N':>6s} {'K':>5s} {'RS':>2s} {'SK':>2s} {'BM':>3s} {'M-Range':>9s}  {'Symbol'}"
    )
    print("-" * 130)
    for idx, s in enumerate(specs, start=1):
        kind = "DENSE" if s.gemm_kind == SM75_HUMMING_DENSE else "MOE_INDEXED"
        dt = s.weight_dtype_label
        m_range = f"{s.min_m}+" if s.max_m >= UINT32_MAX_VAL else f"{s.min_m}..{s.max_m}"
        print(
            f"{idx:3d}  {s.model:12s} {kind:11s} {dt:10s} {s.num_experts:4d} "
            f"{s.shape_n:6d} {s.shape_k:5d} {int(s.use_routed_scale):2d} "
            f"{int(s.use_stream_k):2d} {s.block_m_tier:3d} {m_range:>9s}  {s.c_symbol}"
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Offline CPU-only Humming 0.1.20 SM75 AOT codegen and bare-nvcc compiler."
    )
    p.add_argument("--out-dir", type=Path, default=Path("/tmp/humming-sm75-aot"))
    p.add_argument("--out-so", type=Path, default=None, help="Optional explicit output path for libhumming_sm75_aot.so.")
    p.add_argument("--sm-count", type=int, default=56, help="SM count for offline SM75 device stub (T10=56).")
    p.add_argument(
        "--profiles",
        "--profile",
        dest="profiles",
        default=None,
        help="Comma-separated preset profiles: qwen4_nvfp4, qwen4_fp8, qwen4, qwen4_int8, qwen38_fp8, qwen38_nvfp4, qwen38, qwen38_int8, muse_glimmer_nvfp4, muse_glimmer, int8, all",
    )
    p.add_argument("--models", default="all", help="Comma-separated subset: all, qwen4, qwen38, muse_glimmer (ignored when --profiles is set)")
    p.add_argument(
        "--dtypes",
        default="all",
        help="Comma-separated subset: all, nvfp4, fp8, int8, int8_dense, int8_moe (ignored when --profiles is set)",
    )
    p.add_argument("--include-det-dense", action="store_true", help="Also emit use_stream_k=False for all dense shapes.")
    p.add_argument("--no-prefill-tiles", action="store_true", help="Disable bm=64 prefill-tier kernels (emit decode bm=16 only).")
    p.add_argument("--list-shapes", action="store_true", help="Print production shape catalog and exit without compiling.")
    p.add_argument("--dry-run", action="store_true", help="Offline validate all selected shapes (tile/SMEM<=28KiB/alignment) without GPU or humming.")
    p.add_argument("--json", action="store_true", help="Emit JSON output with --list-shapes or --dry-run.")
    p.add_argument("--build", action="store_true", help="Compile generated .cu files into .o via bare nvcc.")
    p.add_argument("--link-so", action="store_true", help="Also compile humming_aot_dispatch.cu and link libhumming_sm75_aot.so + audit.")
    p.add_argument("--compile", action="store_true", help="Shorthand alias for --build --link-so.")
    p.add_argument("--jobs", type=int, default=max(1, min(8, os.cpu_count() or 4)), help="Parallel nvcc workers.")
    p.add_argument(
        "--max-local-bytes",
        type=int,
        default=0,
        help="Maximum allowed LOCAL memory bytes per Humming kernel during audit (default: 0, matching Tier 0 gate).",
    )
    p.add_argument("--no-strict-lmem", action="store_true", help="Allow arbitrary LOCAL > 0 B during audit (debug only).")
    p.add_argument(
        "--allow-skips",
        action="store_true",
        help="Allow skipped specs without failing codegen (debug only; default fails closed).",
    )
    return p.parse_args(argv)


def _parse_csv_filter(raw: str, all_values: set[str]) -> set[str]:
    tokens = {t.strip().lower() for t in raw.split(",") if t.strip()}
    if not tokens or "all" in tokens:
        return set(all_values)
    unknown = tokens - all_values
    if unknown:
        raise ValueError(f"Unknown filter value(s): {sorted(unknown)}; expected subset of {sorted(all_values)}")
    return tokens


def _parse_profiles(raw: str) -> set[tuple[str, str]]:
    tokens = [t.strip().lower() for t in raw.split(",") if t.strip()]
    if not tokens:
        return set(PROFILE_PAIRS["all"])
    pairs: set[tuple[str, str]] = set()
    for tok in tokens:
        if tok not in PROFILE_PAIRS:
            raise ValueError(
                f"Unknown --profiles entry '{tok}'; expected subset of {sorted(PROFILE_PAIRS.keys())}"
            )
        pairs |= PROFILE_PAIRS[tok]
    return pairs


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.compile:
        args.build = True
        args.link_so = True

    if args.profiles is not None:
        profile_pairs = _parse_profiles(args.profiles)
        specs = build_production_catalog(
            include_det_dense=args.include_det_dense,
            profile_pairs=profile_pairs,
            include_prefill_tiles=not args.no_prefill_tiles,
        )
    else:
        models = _parse_csv_filter(args.models, {"qwen4", "qwen38", "muse_glimmer"})
        dtypes_filter = _parse_csv_filter(args.dtypes, {"nvfp4", "fp8", "int8", "int8_dense", "int8_moe"})
        specs = build_production_catalog(
            models=models,
            dtypes_filter=dtypes_filter,
            include_det_dense=args.include_det_dense,
            include_prefill_tiles=not args.no_prefill_tiles,
        )

    if args.list_shapes:
        print_shape_catalog(specs, as_json=args.json)
        return 0

    if args.dry_run:
        return run_dry_run_audit(specs, as_json=args.json)

    import humming

    cuda_major, cuda_minor = install_offline_sm75_device_stub(sm_count=args.sm_count)
    humming_inc = Path(humming.__file__).resolve().parent / "include"
    if not (humming_inc / "humming/kernel/humming.cuh").is_file():
        raise FileNotFoundError(f"Humming header not found under {humming_inc}")

    cuh_sig = _inspect_humming_cuh_signature(humming_inc)
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    include_override = _prepare_humming_include_override(humming_inc, out_dir)
    offline_cls = _make_offline_kernel_class()

    generated: list[tuple[ShapeSpec, Path, dict[str, Any], list[tuple[str, dict[str, Any]]]]] = []
    skipped: list[dict[str, Any]] = []

    for spec in specs:
        candidates, err = instantiate_and_render_candidates(spec, offline_cls, cuh_sig=cuh_sig)
        if not candidates:
            print(f"[SKIP] {spec.c_symbol}: {err}", flush=True)
            skipped.append({**spec.to_catalog_dict(), "skip_reason": err})
            continue
        tu_src, meta = candidates[0]
        cu_path = out_dir / f"{spec.c_symbol}.cu"
        cu_path.write_text(tu_src, encoding="utf-8", newline="\n")
        generated.append((spec, cu_path, meta, candidates))

    int8_gen_count = sum(1 for s, _p, _m, _c in generated if s.is_int8_group128)
    int8_sk1_count = sum(1 for s, _p, _m, _c in generated if s.is_int8_group128 and s.use_stream_k)
    nvfp4_gen_count = sum(1 for s, _p, _m, _c in generated if s.weight_dtype == SM75_HUMMING_W_NVFP4_E2M1)
    fp8_gen_count = sum(1 for s, _p, _m, _c in generated if s.weight_dtype == SM75_HUMMING_W_FP8_E4M3)
    fp_gen_count = len(generated) - int8_gen_count
    initial_smem_fallbacks = [m["c_symbol"] for _s, _p, m, _c in generated if m.get("smem_fallback_history")]
    reg_inc_path = out_dir / "humming_generated_registry.inc"
    manifest: dict[str, Any] = {
        "humming_version": getattr(humming, "__version__", "unknown"),
        "humming_include": str(humming_inc),
        "humming_include_override": str(include_override),
        "mainloop_arith_fp32_bs_patched": True,
        "humming_cuh_signature": cuh_sig,
        "sm_version": 75,
        "sm_count_stub": args.sm_count,
        "offline_cuda_compiler_version": f"{cuda_major}.{cuda_minor}",
        "out_dir": str(out_dir),
        "registry_inc": str(reg_inc_path),
        "generated_count": len(generated),
        "generated_fp_count": fp_gen_count,
        "generated_nvfp4_count": nvfp4_gen_count,
        "generated_fp8_count": fp8_gen_count,
        "generated_int8_count": int8_gen_count,
        "generated_int8_sk1_count": int8_sk1_count,
        "smem_fallback_count": len(initial_smem_fallbacks),
        "smem_fallback_symbols": initial_smem_fallbacks,
        "skipped_count": len(skipped),
        "generated": [m for _s, _p, m, _c in generated],
        "skipped": skipped,
    }
    manifest_path = out_dir / "humming_aot_manifest.json"

    if skipped and not args.allow_skips:
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
        print(
            f"[FATAL] Humming AOT codegen skipped {len(skipped)}/{len(specs)} spec(s) "
            f"(generated_fp={fp_gen_count}, generated_int8={int8_gen_count}); "
            f"refusing to build partial libhumming_sm75_aot.so (pass --allow-skips for debug only):",
            file=sys.stderr,
            flush=True,
        )
        for item in skipped[:10]:
            print(
                f"  - {item['c_symbol']}: {item.get('skip_reason', 'unknown')}",
                file=sys.stderr,
                flush=True,
            )
        return 1

    reg_inc_src = render_registry_inc([(s, m) for s, _p, m, _c in generated])
    reg_inc_path.write_text(reg_inc_src, encoding="utf-8", newline="\n")

    print(
        f"[CODEGEN] Generated {len(generated)} SM75 Humming TU(s) "
        f"({fp_gen_count} FP8/NVFP4 [NVFP4={nvfp4_gen_count}, FP8={fp8_gen_count}], "
        f"{int8_gen_count} INT8_G128 incl. {int8_sk1_count} sk=1), "
        f"cuda_stub={cuda_major}.{cuda_minor}, smem_fallbacks={len(initial_smem_fallbacks)}, "
        f"skipped {len(skipped)}, registry: {reg_inc_path}",
        flush=True,
    )

    if args.build or args.link_so:
        objs: list[Path] = []
        compiled_entries: list[tuple[ShapeSpec, dict[str, Any]]] = []
        any_nvcc_fallback = False
        print(f"[BUILD] Compiling {len(generated)} Humming SM75 TU(s) with jobs={args.jobs}...", flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
            futs = []
            for spec, cu_path, _meta, candidates in generated:
                obj_path = out_dir / f"{spec.c_symbol}.o"
                futs.append(
                    (
                        spec,
                        pool.submit(
                            _compile_tu_with_fallback,
                            spec,
                            cu_path,
                            obj_path,
                            humming_inc,
                            candidates,
                            not args.no_strict_lmem,
                            include_override,
                        ),
                    )
                )
            for spec, fut in futs:
                obj_path, final_meta = fut.result()
                objs.append(obj_path)
                compiled_entries.append((spec, final_meta))
                if (
                    bool(final_meta.get("tile_fallback_history"))
                    or any(
                        "nvcc static_assert" in str(item.get("reason", ""))
                        for item in (final_meta.get("smem_fallback_history") or [])
                    )
                ):
                    any_nvcc_fallback = True
                print(f"  [OK] {spec.c_symbol}.o (block={final_meta['block_shape']})", flush=True)
        final_smem_fallbacks = [m["c_symbol"] for _s, m in compiled_entries if m.get("smem_fallback_history")]
        manifest["objects"] = [str(o) for o in objs]
        manifest["generated"] = [m for _s, m in compiled_entries]
        manifest["smem_fallback_count"] = len(final_smem_fallbacks)
        manifest["smem_fallback_symbols"] = final_smem_fallbacks
        if any_nvcc_fallback:
            reg_inc_src = render_registry_inc(compiled_entries)
            reg_inc_path.write_text(reg_inc_src, encoding="utf-8", newline="\n")

        if args.link_so:
            dispatch_cu = KERNELS_DIR / "humming_aot_dispatch.cu"
            dispatch_obj = out_dir / "humming_aot_dispatch.o"
            dispatch_cmd = [
                "nvcc",
                "-std=c++17",
                "-O3",
                "-gencode=arch=compute_75,code=sm_75",
                "-Xcompiler", "-fPIC",
                "-Xptxas", "-v",
                f"-I{INCLUDE_DIR}",
                f"-I{out_dir}",
                "-DSM75_ENABLE_HUMMING_REGISTRY=1",
                "-c", str(dispatch_cu),
                "-o", str(dispatch_obj),
            ]
            print("+", " ".join(dispatch_cmd), flush=True)
            subprocess.run(dispatch_cmd, check=True)

            so_path = args.out_so.resolve() if args.out_so is not None else (out_dir / "libhumming_sm75_aot.so")
            so_path.parent.mkdir(parents=True, exist_ok=True)
            link_cmd = [
                "nvcc",
                "-gencode=arch=compute_75,code=sm_75",
                "--shared",
                "-cudart", "shared",
                "-Xcompiler", "-fPIC",
                str(dispatch_obj),
                *[str(o) for o in objs],
                "-o", str(so_path),
            ]
            print("+", " ".join(link_cmd), flush=True)
            subprocess.run(link_cmd, check=True)

            compiled_int8_count = sum(1 for s, _m in compiled_entries if s.is_int8_group128)
            compiled_nvfp4_count = sum(
                1 for s, _m in compiled_entries if s.weight_dtype == SM75_HUMMING_W_NVFP4_E2M1
            )
            compiled_fp8_count = sum(
                1 for s, _m in compiled_entries if s.weight_dtype == SM75_HUMMING_W_FP8_E4M3
            )
            audit = audit_shared_library(
                so_path,
                strict_zero_lmem=not args.no_strict_lmem,
                max_local_bytes=args.max_local_bytes,
                expected_int8_count=compiled_int8_count,
                expected_nvfp4_count=compiled_nvfp4_count,
                expected_fp8_count=compiled_fp8_count,
            )
            manifest["audit"] = audit
            print(
                f"[AUDIT] {so_path} ({audit['size_bytes']} B), archs={audit['archs']}, "
                f"{audit['kernel_count']} kernels "
                f"(launchers: NVFP4={audit['nvfp4_launcher_count']}, FP8={audit['fp8_launcher_count']}, "
                f"INT8={audit['int8_launcher_count']}), "
                f"max_local={audit['max_local_bytes']} B, max_reg={audit['max_reg']}, 0 Torch/Python deps.",
                flush=True,
            )

    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
