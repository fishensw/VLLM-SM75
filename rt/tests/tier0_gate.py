#!/usr/bin/env python3
"""VLLM-SM75-RT Automated Tier 0 Static, Binary & Config Matrix Gate.

Enforces all five Tier 0 release-blocking invariants:
  1. ELF Arch Gate: `cuobjdump --list-elf` MUST return strictly `["sm_75"]` on every `.so`
     (explicitly rejecting `sm_70` or any non-SM75 cubin).
  2. Zero-Spill & SM75 Static SMEM Gate: `cuobjdump --dump-resource-usage` MUST verify:
       - `LOCAL + STACK == 0 B` on ALL kernels in `libvllm_sm75_aot.so`
       - `LOCAL == 0 B` and `LOCAL + STACK <= 96 B` on `libhumming_sm75_aot.so`
         (accommodating upstream Humming 0.1.20 `bm64` INT8 `REG=128` 8-96 B stack frames)
       - Static `SHARED <= 65536 B` on every kernel (with configurable 56 KiB warning)
       - Architecture headers (when present) strictly equal `["sm_75"]`
  3. Zero Python/PyTorch Linkage Gate: `ldd` on `libvllm_sm75_aot.so`,
     `libhumming_sm75_aot.so`, and `sm75-rt` MUST contain ZERO
     `libtorch`, `libc10`, `libpython`, or `libaten`.
  4. 18-Profile `--check-config` Matrix Gate: runs `sm75-rt --check-config` across
     18 representative Qwen4-35B-A3B & Qwen3.8-27B production configurations,
     verifying stdout JSON schema, Watch Your Norms (`moe_norm_calibration`) strong
     coupling, auto-max `-1` KV pool sizing, and Ultra's exact stderr startup
     capacity regexes.
  5. Source Tree & Ratchet Hygiene Gate: verifies ZERO CRLF (`\\r\\n`),
     ZERO `__pycache__`/`.pyc`/`.pyo`, `.cu` LOC ratchet (`<= 1500` LOC for new/non-legacy
     files and monotonic shrink-only caps for legacy v0.2.0 files), and zero bare
     `extern "C"` leakage outside FFI boundary crates (`sm75-aot-sys`, `sm75-cuda`,
     `sm75-loader`).

Pure Python 3 stdlib (zero third-party dependencies).
"""
from __future__ import annotations

import argparse
import ast
import ctypes
import json
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

FORBIDDEN_LDD_RE = re.compile(r"libtorch|libc10|libpython|libaten", re.IGNORECASE)
SHARED_CUDART_RE = re.compile(r"\blibcudart\.so(?:\.\d+)*\b", re.IGNORECASE)

ULTRA_KV_SIZE_RE = re.compile(r"GPU KV cache size:\s*([\d,]+)\s*tokens")
ULTRA_CONCURRENCY_RE = re.compile(
    r"Maximum concurrency for\s*([\d,]+)\s*tokens per request:\s*(\d+\.\d+)x"
)
ULTRA_COMBINED_CAPACITY_RE = re.compile(
    r"GPU KV cache size: ([\d,]+) tokens, "
    r"Maximum concurrency for ([\d,]+) tokens per request: (\d+\.\d+)x"
)

BINARY_SUFFIXES = frozenset({
    ".so",
    ".a",
    ".o",
    ".obj",
    ".dll",
    ".exe",
    ".bin",
    ".cubin",
    ".fatbin",
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
    ".gif",
    ".ico",
    ".zip",
    ".tar",
    ".gz",
    ".xz",
    ".zst",
    ".safetensors",
    ".wasm",
    ".pdf",
})

HYGIENE_SKIP_DIRS = frozenset({"target", ".git", "node_modules"})
FORBIDDEN_REMOVED_FILES: tuple[str, ...] = (
    "crates/sm75-kvcache/src/disk_offload.rs",
)
STRICT_CR_ZERO_PREFIXES: tuple[str, ...] = (
    "crates/sm75-console/",
    "ultra/web-ui/",
    "ultra/dsh-worker/",
)

SM75_MAX_STATIC_SMEM_BYTES = 65536
SM75_SMEM_WARN_BYTES = 56 * 1024  # 57344 B (56 KiB recommended budget)
HUMMING_DEFAULT_MAX_LOCAL_BYTES = 0
HUMMING_DEFAULT_MAX_SPILL_BYTES = 96  # Humming 0.1.20 bm64 INT8 REG=128 templates use 8..96 B STACK
HUMMING_DEFAULT_MIN_NVFP4 = 266
HUMMING_DEFAULT_MIN_FP8 = 177
HUMMING_DEFAULT_MIN_INT8 = 268
HUMMING_REQUIRED_CABI_SYMBOLS: tuple[str, ...] = (
    "sm75_humming_gemm",
    "sm75_humming_gemm_bm",
    "sm75_humming_select_block_m",
    "sm75_humming_registered_kernel_count",
    "sm75_humming_gemm_int8_group128",
    "sm75_humming_int8_registered_kernel_count",
    "sm75_humming_repack_weight",
)
HUMMING_HELPER_SUFFIXES: tuple[str, ...] = (
    "_smem_bytes",
    "_num_threads",
    "_num_ctas_per_sm",
)
# Canonical production dispatch canaries for zero-GPU `sm75_humming_select_block_m(...)` probe:
# (label, family, gemm_kind, weight_dtype, num_experts, shape_m, shape_n, shape_k, rs, sk, expected_bm)
HUMMING_DISPATCH_CANARIES: tuple[tuple[str, str, int, int, int, int, int, int, int, int, int], ...] = (
    ("muse_nvfp4_tp4_decode", "nvfp4", 0, 1, 0, 1, 2304, 6656, 0, 1, 16),
    ("muse_nvfp4_tp4_prefill", "nvfp4", 0, 1, 0, 128, 2304, 6656, 0, 0, 64),
    ("qwen4_nvfp4_ep4_moe_w13", "nvfp4", 1, 1, 64, 16, 1024, 2048, 0, 1, 16),
    ("qwen4_nvfp4_ep4_moe_w2_rs1", "nvfp4", 1, 1, 64, 16, 2048, 512, 1, 0, 16),
    ("qwen4_fp8_ep4_moe_w13", "fp8", 1, 0, 64, 16, 1024, 2048, 0, 1, 16),
    ("qwen38_nvfp4_tp4_mlp_decode", "nvfp4", 0, 1, 0, 1, 8704, 5120, 0, 1, 16),
    ("qwen38_nvfp4_tp4_mlp_prefill", "nvfp4", 0, 1, 0, 128, 8704, 5120, 0, 0, 64),
)
MAX_NEW_CU_LOC = 1500

# Ratchet allowlist of legacy `.cu` files exceeding 1500 LOC (relative to `rt/`).
# Locked to finalized v0.2.2 baseline (post Gate 2/3A).
# Entries may only shrink over time; new `.cu` files must stay <= MAX_NEW_CU_LOC (1500).
LEGACY_CU_LOC_ALLOWLIST: dict[str, int] = {
    "csrc/kernels/p2p_collectives.cu": 7349,
    "csrc/kernels/qwen4_full_ops.cu": 5246,
    "csrc/kernels/qsa_pipeline.cu": 4627,
    "csrc/kernels/int8_gemv_sm75.cu": 5459,
    "csrc/kernels/gdn_spec_ops.cu": 3786,
    "csrc/kernels/common_ops.cu": 1581,
}

# Contract C-403 required SM75 lossless prefill CUDA sources and exported C-ABI symbols.
C403_REQUIRED_CU_SPECS: dict[str, tuple[str, ...]] = {
    "csrc/kernels/qsa_sparse_bq2_sm75.cu": (
        "sm75_qsa_plan_bq2_union_blocks",
        "sm75_qsa_flash_bq2_g8_bn32_ptx",
    ),
    "csrc/kernels/moe_nvfp4_fp32_2cta_sm75.cu": (
        "sm75_moe_nvfp4_gateup_bm64_fp32_2cta",
        "sm75_moe_nvfp4_prefill_2cta_fp32_sm75",
    ),
}
C403_REQUIRED_CU_KERNELS: dict[str, tuple[str, ...]] = {
    "csrc/kernels/qsa_sparse_bq2_sm75.cu": (
        "qsa_plan_bq2_union_blocks_kernel",
        "qsa_flash_bq2_g8_bn32_ptx_kernel",
    ),
    "csrc/kernels/moe_nvfp4_fp32_2cta_sm75.cu": (
        "moe_nvfp4_count_smem_2cta_kernel",
        "moe_nvfp4_build_tiles_all64_kernel",
        "moe_nvfp4_scatter_tasks_2cta_kernel",
        "moe_nvfp4_gateup_bm64_fp32_2cta_kernel",
        "moe_nvfp4_down_bm64_fp32_2cta_kernel",
    ),
}
C403_REQUIRED_CABI_SYMBOLS: tuple[str, ...] = tuple(
    sym for syms in C403_REQUIRED_CU_SPECS.values() for sym in syms
)
C403_REQUIRED_DEVICE_KERNELS: tuple[str, ...] = tuple(
    k for ks in C403_REQUIRED_CU_KERNELS.values() for k in ks
)
C403_AOT_HEADER_REL = "csrc/include/sm75_aot.h"
C403_BUILD_AOT_REL = "csrc/build_aot.py"
C403_LOADER_RS_REL = "crates/sm75-aot-sys/src/loader.rs"

# v0.2.2-beta9 required SM75 CUDA sources, device kernels, and 17 exported C-ABI symbols.
BETA9_REQUIRED_CU_SPECS: dict[str, tuple[str, ...]] = {
    "csrc/kernels/hc_prefill_fp16_sm75.cu": (
        "sm75_hc_stage1_combine_norm_inj_fp16",
        "sm75_hc_stage2a_down_hmma_fp16",
        "sm75_hc_stage2_up_hmma_gate_mix_fp16",
    ),
    "csrc/kernels/qsa_indexer_rev32k_sm75.cu": (
        "sm75_qsa_indexer_rev32k_workspace_bytes",
        "sm75_qsa_indexer_rev32k_topk512_fp16",
    ),
    "csrc/kernels/beta9_moe_gdn_strided_sm75.cu": (
        "sm75_topk_softmax_strided_fp16",
        "sm75_silu_and_mul_gated_fp16",
        "sm75_silu_mul_gated_to_int8_g128",
        "sm75_gdn_conv1d_split_l2norm_strided_fp16",
        "sm75_gdn_rmsnorm_sigmoid_gate_strided_fp16",
        "sm75_gdn_fused_sigmoid_gating_strided_fp16",
    ),
}
BETA9_SPLIT_MOE_CU_SPECS: dict[str, tuple[str, ...]] = {
    "csrc/kernels/moe_nvfp4_fp32_2cta_sm75.cu": (
        "sm75_moe_nvfp4_prefill_2cta_fp32_gateup_sm75",
        "sm75_moe_nvfp4_prefill_2cta_fp32_down_sm75",
    ),
    "csrc/kernels/moe_prefill_fused_sm75.cu": (
        "sm75_moe_prefill_fused_gateup_sm75",
        "sm75_moe_prefill_fused_down_sm75",
    ),
    "csrc/kernels/moe_prefill_int8_fp8_sm75.cu": (
        "sm75_moe_prefill_fused_int8_g128_gateup_sm75",
        "sm75_moe_prefill_fused_int8_g128_down_sm75",
    ),
}
BETA9_REQUIRED_CU_KERNELS: dict[str, tuple[str, ...]] = {
    "csrc/kernels/hc_prefill_fp16_sm75.cu": (
        "hc_stage1_combine_norm_inj_fp16_kernel",
        "hc_stage2a_down_hmma_fp16_kernel",
        "hc_stage2a_reduce_splitk4_kernel",
        "hc_stage2_up_hmma_gate_mix_fp16_kernel",
    ),
    "csrc/kernels/qsa_indexer_rev32k_sm75.cu": (
        "qsa_rev32k_fast_emit_kernel",
        "qsa_rev32k_stage1a_scores_kernel",
        "qsa_rev32k_stage1b_select_kernel",
        "qsa_rev32k_stage2_scan_kernel",
        "qsa_rev32k_stage3_merge_kernel",
        "qsa_rev32k_stage3b_overflow_kernel",
        "qsa_rev32k_epilogue_sort_kernel",
    ),
    "csrc/kernels/beta9_moe_gdn_strided_sm75.cu": (
        "topk_softmax_strided_fp16_kernel",
        "silu_and_mul_gated_fp16_vec8_kernel",
        "silu_and_mul_gated_fp16_scalar_kernel",
        "silu_mul_gated_to_int8_g128_kernel",
        "gdn_conv1d_split_l2norm_d128_k4_strided_kernel",
        "gdn_conv1d_split_l2norm_gen_strided_kernel",
        "gdn_conv1d_state_update_seqs_strided_kernel",
        "gdn_rmsnorm_sigmoid_gate_strided_d128_kernel",
        "gdn_rmsnorm_sigmoid_gate_strided_gen_kernel",
        "gdn_fused_sigmoid_gating_strided_fp16_kernel",
    ),
}
BETA9_REQUIRED_CABI_SYMBOLS: tuple[str, ...] = (
    tuple(sym for syms in BETA9_REQUIRED_CU_SPECS.values() for sym in syms)
    + tuple(sym for syms in BETA9_SPLIT_MOE_CU_SPECS.values() for sym in syms)
)
BETA9_REQUIRED_DEVICE_KERNELS: tuple[str, ...] = tuple(
    k for ks in BETA9_REQUIRED_CU_KERNELS.values() for k in ks
)

# v0.2.2-beta10 required Head-Split DCP2 C-ABI symbols and static contracts.
BETA10_HEADSPLIT_CU_SPECS: dict[str, tuple[str, ...]] = {
    "csrc/kernels/qsa_sparse_prefill_sm75.cu": (
        "sm75_qsa_flash_bq4_g8_bn32_headsplit_ptx",
    ),
    "csrc/kernels/qsa_sparse_bq2_sm75.cu": (
        "sm75_qsa_flash_bq2_g8_bn32_headsplit_ptx",
    ),
}
BETA10_REQUIRED_CABI_SYMBOLS: tuple[str, ...] = tuple(
    sym for syms in BETA10_HEADSPLIT_CU_SPECS.values() for sym in syms
)
BETA10_BQ4_CU_REL = "csrc/kernels/qsa_sparse_prefill_sm75.cu"
BETA10_BQ2_CU_REL = "csrc/kernels/qsa_sparse_bq2_sm75.cu"
BETA10_REV32K_CU_REL = "csrc/kernels/qsa_indexer_rev32k_sm75.cu"
BETA10_DOCKERFILE_REL = "docker/Dockerfile.rt-ultra"
BETA10_HOST_BROKER_REL = "ultra/host-broker/host-broker.go"
BETA10_CONTRACT_CU_FILES: tuple[str, ...] = (
    BETA10_BQ4_CU_REL,
    BETA10_BQ2_CU_REL,
    BETA10_REV32K_CU_REL,
)

# v0.2.2-beta11 required PR #797 Full INT8 Turbo CUDA files, 11 C-ABI v1 symbols & invariants.
BETA11_P2P_INT8_CU_REL = "csrc/kernels/p2p_int8_ar_sm75.cu"
BETA11_QSA_POOL2_CU_REL = "csrc/kernels/qsa_pool2_int8_sm75.cu"
BETA11_QSA_REV32K_INT8_CU_REL = "csrc/kernels/qsa_indexer_rev32k_int8_sm75.cu"
BETA11_HC_IMMA_CU_REL = "csrc/kernels/hc_prefill_imma_sm75.cu"
BETA11_NEW_CU_FILES: tuple[str, ...] = (
    BETA11_P2P_INT8_CU_REL,
    BETA11_QSA_POOL2_CU_REL,
    BETA11_QSA_REV32K_INT8_CU_REL,
)
BETA11_CU_SPECS: dict[str, tuple[str, ...]] = {
    BETA11_P2P_INT8_CU_REL: (
        "sm75_ar_quant_fp16_to_int8_g128",
        "sm75_ar_dequant_int8_g128_to_fp16",
        "sm75_p2p_pair_reduce_int8_g128_to_int8_g128",
        "sm75_p2p_pair_reduce_int8_g128_to_fp16",
        "sm75_p2p_push_reducescatter4_int8_g128",
        "sm75_p2p_push_allgather4_int8_g128",
    ),
    BETA11_QSA_POOL2_CU_REL: (
        "sm75_qsa_compress_store_int8_soa",
        "sm75_qsa_scorer_dp4a_int8_soa",
        "sm75_qsa_dequant_pool2_int8_soa_to_fp16",
    ),
    BETA11_QSA_REV32K_INT8_CU_REL: (
        "sm75_qsa_indexer_rev32k_int8_soa_sm75",
    ),
    BETA11_HC_IMMA_CU_REL: (
        "sm75_hc_stage2a_down_imma_silu_sm75",
    ),
}
BETA11_REQUIRED_CABI_SYMBOLS: tuple[str, ...] = tuple(
    sym for syms in BETA11_CU_SPECS.values() for sym in syms
)
BETA11_TYPES_RS_REL = "crates/sm75-aot-sys/src/types.rs"
BETA11_METRICS_RS_REL = "crates/sm75-core/src/metrics.rs"
BETA11_TUNING_RS_REL = "crates/sm75-core/src/tuning.rs"
BETA11_EXPECTED_SCHEMA_HASH = "c701-v022-beta11-int8v2-ssot-20261231"

# v0.2.2-beta12 static architecture & reliability contracts.
BETA12_HUMMING_CODEGEN_REL = "csrc/codegen_humming_aot.py"
BETA12_LOADER_CACHE_RS_REL = "crates/sm75-loader/src/cache.rs"
BETA12_SCHEDULER_RS_REL = "crates/sm75-scheduler/src/scheduler.rs"
BETA12_SERVER_ROUTES_RS_REL = "crates/sm75-server/src/routes.rs"
BETA12_TIER0_GATE_REL = "tests/tier0_gate.py"
BETA12_FORBIDDEN_HOST_LEAK_RE = re.compile(
    r"(?:\b10\.76\.\d+\.\d+\b|\\\\10\.|[A-Za-z]:\\Users\\|/mnt/cache\b)",
    re.IGNORECASE,
)

NON_SM75_ARCH_RE = re.compile(r"\b(?:sm|compute)_(?!75\b)\d+\b", re.IGNORECASE)
CUDA_ARCH_MACRO_CMP_RE = re.compile(r"\b__CUDA_ARCH__\s*(?:==|!=|<=|>=|<|>)\s*(\d+)\b")

# Only FFI boundary crates are permitted to declare bare `extern "C"` blocks/signatures.
ALLOWED_EXTERN_C_CRATES = frozenset({
    "sm75-aot-sys",
    "sm75-cuda",
    "sm75-loader",
})

EXTERN_C_RE = re.compile(r'\bextern\s+"(?:C|C-unwind)"')
RESOURCE_ARCH_HEADER_RE = re.compile(
    r"(?:\barch\s*=\s*|\bcode\s+for\s+|\.)(sm_[0-9]+)\b",
    re.IGNORECASE,
)
RESOURCE_METRIC_LINE_RE = re.compile(r"\b(?:REG|SHARED|SMEM|LOCAL|LMEM|STACK):\d+")
RESOURCE_FUNC_LINE_RE = re.compile(r"^\s*Function(?:\s*:|\s+)\s*([^\s:]+)")
RESOURCE_SECTION_HEADER_RE = re.compile(
    r"^\s*(?:Fatbin\b|Resource\s+usage:|Common:|arch\s*=|code\s+for\s+sm_[0-9]+)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ConfigProfile:
    name: str
    arch: str                      # "qwen4" or "qwen38"
    quant: str                     # "fp8" or "nvfp4"
    kv_cache_dtype: str            # "fp8" or "nvfp4"
    spec_method: str               # "off", "mtp", "dflash2", "dspark"
    tp: int
    ep: int
    dcp: int
    dp: int
    max_model_len: str = "-1"      # "-1" or "auto"
    num_spec_tokens: int | None = None
    draft_model: str | None = None
    moe_top_k: int | None = None
    dense_quant: str | None = None
    lm_head_quant: str | None = None

    @property
    def is_moe(self) -> bool:
        return self.arch == "qwen4"

    @property
    def expected_moe_top_k(self) -> int:
        if not self.is_moe:
            return 0
        return self.moe_top_k if self.moe_top_k is not None else 8

    @property
    def expected_norm_calibration(self) -> bool:
        return self.is_moe and self.expected_moe_top_k != 8

    def build_cli_args(self) -> list[str]:
        args = [
            "--arch", self.arch,
            "--quant", self.quant,
            "--kv-cache-dtype", self.kv_cache_dtype,
            "--spec-method", self.spec_method,
            "--tp", str(self.tp),
            "--ep", str(self.ep),
            "--dcp", str(self.dcp),
            "--dp", str(self.dp),
            "--max-model-len", self.max_model_len,
            "--check-config",
        ]
        if self.moe_top_k is not None:
            args.extend(["--moe-top-k", str(self.moe_top_k)])
        if self.num_spec_tokens is not None:
            args.extend(["--num-spec-tokens", str(self.num_spec_tokens)])
        if self.draft_model is not None:
            args.extend(["--draft-model", self.draft_model])
        if self.dense_quant is not None:
            args.extend(["--dense-quant", self.dense_quant])
        if self.lm_head_quant is not None:
            args.extend(["--lm-head-quant", self.lm_head_quant])
        return args


def build_18_profile_matrix() -> list[ConfigProfile]:
    """Return the exact 18-profile production `--check-config` verification matrix."""
    profiles = [
        # --- Qwen4-35B-A3B NVFP4 (6 profiles) ---
        ConfigProfile(
            name="01_qwen4_nvfp4_off_kv_nvfp4_tp2",
            arch="qwen4",
            quant="nvfp4",
            kv_cache_dtype="nvfp4",
            spec_method="off",
            tp=2, ep=1, dcp=1, dp=1,
            moe_top_k=8,
            max_model_len="-1",
        ),
        ConfigProfile(
            name="02_qwen4_nvfp4_mtp4_kv_nvfp4_tp4_ep4_dcp2",
            arch="qwen4",
            quant="nvfp4",
            kv_cache_dtype="nvfp4",
            spec_method="mtp",
            num_spec_tokens=4,
            tp=4, ep=4, dcp=2, dp=1,
            moe_top_k=8,
            max_model_len="-1",
        ),
        ConfigProfile(
            name="03_qwen4_nvfp4_dflash2_kv_nvfp4_tp4_ep4_dcp2_k4_wyn",
            arch="qwen4",
            quant="nvfp4",
            kv_cache_dtype="nvfp4",
            spec_method="dflash2",
            draft_model="/models/qwen4-dflash2-draft",
            num_spec_tokens=7,
            tp=4, ep=4, dcp=2, dp=1,
            moe_top_k=4,
            max_model_len="-1",
        ),
        ConfigProfile(
            name="04_qwen4_nvfp4_dflash2_kv_fp8_tp4_ep4_dcp2_k16_wyn",
            arch="qwen4",
            quant="nvfp4",
            kv_cache_dtype="fp8",
            spec_method="dflash2",
            draft_model="/models/qwen4-dflash2-draft",
            num_spec_tokens=7,
            tp=4, ep=4, dcp=2, dp=1,
            moe_top_k=16,
            max_model_len="-1",
        ),
        ConfigProfile(
            name="05_qwen4_nvfp4_mtp4_kv_nvfp4_tp8_dcp4",
            arch="qwen4",
            quant="nvfp4",
            kv_cache_dtype="nvfp4",
            spec_method="mtp",
            num_spec_tokens=4,
            tp=8, ep=1, dcp=4, dp=1,
            moe_top_k=8,
            max_model_len="-1",
        ),
        ConfigProfile(
            name="06_qwen4_nvfp4_dflash2_kv_nvfp4_dp2_tp4_ep4_dcp2",
            arch="qwen4",
            quant="nvfp4",
            kv_cache_dtype="nvfp4",
            spec_method="dflash2",
            draft_model="/models/qwen4-dflash2-draft",
            num_spec_tokens=7,
            tp=4, ep=4, dcp=2, dp=2,
            moe_top_k=8,
            max_model_len="-1",
        ),
        # --- Qwen4-35B-A3B FP8 (5 profiles) ---
        ConfigProfile(
            name="07_qwen4_fp8_off_kv_fp8_tp2",
            arch="qwen4",
            quant="fp8",
            kv_cache_dtype="fp8",
            spec_method="off",
            tp=2, ep=1, dcp=1, dp=1,
            moe_top_k=8,
            max_model_len="-1",
        ),
        ConfigProfile(
            name="08_qwen4_fp8_mtp4_kv_fp8_tp4_ep4_dcp2_k4_wyn",
            arch="qwen4",
            quant="fp8",
            kv_cache_dtype="fp8",
            spec_method="mtp",
            num_spec_tokens=4,
            tp=4, ep=4, dcp=2, dp=1,
            moe_top_k=4,
            max_model_len="-1",
        ),
        ConfigProfile(
            name="09_qwen4_fp8_dflash2_kv_nvfp4_tp4_ep4_dcp2",
            arch="qwen4",
            quant="fp8",
            kv_cache_dtype="nvfp4",
            spec_method="dflash2",
            draft_model="/models/qwen4-dflash2-draft",
            num_spec_tokens=7,
            tp=4, ep=4, dcp=2, dp=1,
            moe_top_k=8,
            max_model_len="-1",
        ),
        ConfigProfile(
            name="10_qwen4_fp8_off_kv_fp8_tp8_dcp4_k16_wyn",
            arch="qwen4",
            quant="fp8",
            kv_cache_dtype="fp8",
            spec_method="off",
            tp=8, ep=1, dcp=4, dp=1,
            moe_top_k=16,
            max_model_len="-1",
        ),
        ConfigProfile(
            name="11_qwen4_fp8_mtp4_kv_nvfp4_dp2_tp4_ep4_dcp2",
            arch="qwen4",
            quant="fp8",
            kv_cache_dtype="nvfp4",
            spec_method="mtp",
            num_spec_tokens=4,
            tp=4, ep=4, dcp=2, dp=2,
            moe_top_k=8,
            max_model_len="-1",
        ),
        # --- Qwen3.8-27B FP8 (4 profiles) ---
        # Profiles 12-14 target 4x16G (TP=4) where Qwen3.8-27B FP8 has no native FP8 linear
        # layout (~12.51 GiB/rank in FP16), so they explicitly pass --dense-quant int8-group128
        # --lm-head-quant w8a16 (also covering CLI quant override regression in Tier-0),
        # while Profile 15 (TP=8) and all Qwen4 / Qwen3.8-NVFP4 profiles exercise default fp16/fp16.
        ConfigProfile(
            name="12_qwen38_fp8_off_kv_fp8_tp4",
            arch="qwen38",
            quant="fp8",
            kv_cache_dtype="fp8",
            spec_method="off",
            tp=4, ep=1, dcp=1, dp=1,
            max_model_len="-1",
            dense_quant="int8-group128",
            lm_head_quant="w8a16",
        ),
        ConfigProfile(
            name="13_qwen38_fp8_mtp4_kv_fp8_tp4",
            arch="qwen38",
            quant="fp8",
            kv_cache_dtype="fp8",
            spec_method="mtp",
            num_spec_tokens=4,
            tp=4, ep=1, dcp=1, dp=1,
            max_model_len="-1",
            dense_quant="int8-group128",
            lm_head_quant="w8a16",
        ),
        ConfigProfile(
            name="14_qwen38_fp8_dflash2_kv_fp8_tp4",
            arch="qwen38",
            quant="fp8",
            kv_cache_dtype="fp8",
            spec_method="dflash2",
            draft_model="/models/qwen38-dflash2-draft",
            num_spec_tokens=7,
            tp=4, ep=1, dcp=1, dp=1,
            max_model_len="-1",
            dense_quant="int8-group128",
            lm_head_quant="w8a16",
        ),
        ConfigProfile(
            name="15_qwen38_fp8_dspark_kv_fp8_tp8_dcp4",
            arch="qwen38",
            quant="fp8",
            kv_cache_dtype="fp8",
            spec_method="dspark",
            draft_model="/models/qwen38-dspark-draft",
            num_spec_tokens=7,
            tp=8, ep=1, dcp=4, dp=1,
            max_model_len="auto",
        ),
        # --- Qwen3.8-27B NVFP4 (3 profiles) ---
        ConfigProfile(
            name="16_qwen38_nvfp4_off_kv_nvfp4_tp4",
            arch="qwen38",
            quant="nvfp4",
            kv_cache_dtype="nvfp4",
            spec_method="off",
            tp=4, ep=1, dcp=1, dp=1,
            max_model_len="-1",
        ),
        ConfigProfile(
            name="17_qwen38_nvfp4_mtp4_kv_nvfp4_tp8_dcp4",
            arch="qwen38",
            quant="nvfp4",
            kv_cache_dtype="nvfp4",
            spec_method="mtp",
            num_spec_tokens=4,
            tp=8, ep=1, dcp=4, dp=1,
            max_model_len="-1",
        ),
        ConfigProfile(
            name="18_qwen38_nvfp4_dspark_kv_nvfp4_tp4",
            arch="qwen38",
            quant="nvfp4",
            kv_cache_dtype="nvfp4",
            spec_method="dspark",
            draft_model="/models/qwen38-dspark-draft",
            num_spec_tokens=7,
            tp=4, ep=1, dcp=1, dp=1,
            max_model_len="-1",
        ),
    ]
    assert len(profiles) == 18, f"Expected 18 profiles, got {len(profiles)}"
    return profiles


def _norm_enum(value: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def parse_elf_archs(cuobjdump_stdout: str) -> list[str]:
    """Extract sorted unique `sm_XX` architecture identifiers from `cuobjdump --list-elf`."""
    return sorted(set(re.findall(r"sm_[0-9]+", cuobjdump_stdout)))


def parse_resource_usage_archs(cuobjdump_stdout: str) -> list[str]:
    """Extract sorted unique `sm_XX` architectures from cuobjdump resource dump headers."""
    archs: set[str] = set()
    for line in cuobjdump_stdout.splitlines():
        if RESOURCE_FUNC_LINE_RE.match(line):
            continue
        for m in RESOURCE_ARCH_HEADER_RE.finditer(line):
            archs.add(m.group(1).lower())
    return sorted(archs)


def parse_resource_usage(cuobjdump_stdout: str) -> list[dict[str, Any]]:
    """Parse per-kernel REG/SHARED/LOCAL/STACK usage, accumulating across multi-line blocks."""
    kernels: list[dict[str, Any]] = []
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

    for line in cuobjdump_stdout.splitlines():
        if RESOURCE_SECTION_HEADER_RE.match(line):
            flush_current()
            continue
        m_fn = RESOURCE_FUNC_LINE_RE.match(line)
        if m_fn:
            flush_current()
            cur_func = m_fn.group(1).rstrip(":")
            # Do not continue if metrics share the Function line; still keep cur_func active
            # so any continuation lines for this kernel are accumulated until the next header/EOF.
            if not RESOURCE_METRIC_LINE_RE.search(line):
                continue
        if cur_func is not None and RESOURCE_METRIC_LINE_RE.search(line):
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
    return kernels


def _make_kernel_violation(k: dict[str, Any], reason: str) -> dict[str, Any]:
    local_b = int(k["local"])
    stack_b = int(k["stack"])
    smem_b = int(k["smem"])
    regs = int(k["reg"])
    return {
        "func": k["func"],
        "reason": reason,
        "local_bytes": local_b,
        "stack_bytes": stack_b,
        "spill_bytes": local_b + stack_b,
        "smem_bytes": smem_b,
        "regs": regs,
        # Legacy aliases for backward compatibility with existing JSON consumers
        "local": local_b,
        "stack": stack_b,
        "smem": smem_b,
        "reg": regs,
    }


def format_kernel_violation(v: dict[str, Any]) -> str:
    return (
        f"{v['func']} ("
        f"local_bytes={v['local_bytes']}, "
        f"stack_bytes={v['stack_bytes']}, "
        f"spill_bytes={v['spill_bytes']}, "
        f"smem_bytes={v['smem_bytes']}, "
        f"regs={v['regs']})"
    )


def parse_ldd_output(ldd_stdout: str) -> tuple[list[str], list[str], list[str]]:
    """Return (all_deps, forbidden_deps, missing_deps) from `ldd` stdout."""
    deps: list[str] = []
    forbidden: list[str] = []
    missing: list[str] = []
    for raw in ldd_stdout.splitlines():
        line = raw.strip()
        if not line:
            continue
        deps.append(line)
        if FORBIDDEN_LDD_RE.search(line):
            forbidden.append(line)
        if "not found" in line.lower():
            missing.append(line)
    return deps, forbidden, missing


def check_elf_arch(so_path: Path) -> dict[str, Any]:
    if not so_path.is_file():
        return {
            "passed": False,
            "target": str(so_path),
            "error": f"file not found: {so_path}",
            "archs": [],
        }
    proc = subprocess.run(
        ["cuobjdump", "--list-elf", str(so_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return {
            "passed": False,
            "target": str(so_path),
            "error": f"cuobjdump --list-elf failed (rc={proc.returncode}): {proc.stderr.strip()}",
            "archs": [],
        }
    archs = parse_elf_archs(proc.stdout)
    has_sm_70 = "sm_70" in archs
    passed = archs == ["sm_75"]
    if passed:
        err = None
    elif not archs:
        err = "no sm_XX ELF objects found in cuobjdump --list-elf output"
    elif has_sm_70:
        err = f"expected strictly ['sm_75'], got {archs} (forbidden sm_70 miscompilation detected)"
    else:
        err = f"expected strictly ['sm_75'], got {archs}"
    return {
        "passed": passed,
        "target": str(so_path),
        "archs": archs,
        "expected": ["sm_75"],
        "has_sm_70": has_sm_70,
        "error": err,
    }


def evaluate_resource_usage(
    cuobjdump_stdout: str,
    target_label: str,
    max_spill_bytes: int = 0,
    max_smem_bytes: int = SM75_MAX_STATIC_SMEM_BYTES,
    smem_warn_bytes: int = SM75_SMEM_WARN_BYTES,
    fail_on_smem_warn: bool = False,
    strict_max_local_bytes: int | None = None,
    required_kernels: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Validate parsed cuobjdump resource usage against SM75 zero-spill & SMEM gates."""
    detected_archs = parse_resource_usage_archs(cuobjdump_stdout)
    arch_mismatch = bool(detected_archs) and detected_archs != ["sm_75"]
    has_sm_70 = "sm_70" in detected_archs
    effective_local_limit = max_spill_bytes if strict_max_local_bytes is None else strict_max_local_bytes

    kernels = parse_resource_usage(cuobjdump_stdout)
    if not kernels:
        return {
            "passed": False,
            "target": target_label,
            "max_allowed_spill_bytes": max_spill_bytes,
            "max_allowed_local_bytes": effective_local_limit,
            "max_allowed_smem_bytes": max_smem_bytes,
            "smem_warn_bytes": smem_warn_bytes,
            "detected_archs": detected_archs,
            "has_sm_70": has_sm_70,
            "error": "no CUDA kernels parsed from cuobjdump --dump-resource-usage output",
            "kernel_count": 0,
            "local_violation_count": 0,
            "local_violations": [],
            "violations": [],
            "smem_violations": [],
            "smem_warnings": [],
            "missing_required_kernels": list(required_kernels),
            "warnings": [],
        }

    missing_required_kernels = [
        req for req in required_kernels if not any(req in k["func"] for k in kernels)
    ]

    local_violations = (
        [
            _make_kernel_violation(k, "local_exceeded")
            for k in kernels
            if k["local"] > strict_max_local_bytes
        ]
        if strict_max_local_bytes is not None
        else []
    )
    spill_violations = [
        _make_kernel_violation(k, "spill_exceeded")
        for k in kernels
        if (k["local"] + k["stack"]) > max_spill_bytes
    ]
    smem_violations = [
        _make_kernel_violation(k, "smem_exceeded_65536")
        for k in kernels
        if k["smem"] > max_smem_bytes
    ]
    smem_warnings = [
        _make_kernel_violation(k, "smem_above_warn_threshold")
        for k in kernels
        if smem_warn_bytes < k["smem"] <= max_smem_bytes
    ]

    max_local = max(k["local"] for k in kernels)
    max_stack = max(k["stack"] for k in kernels)
    max_spill = max(k["local"] + k["stack"] for k in kernels)
    max_reg = max(k["reg"] for k in kernels)
    max_smem = max(k["smem"] for k in kernels)

    warnings: list[str] = []
    if smem_warnings:
        sample = "; ".join(format_kernel_violation(v) for v in smem_warnings[:3])
        warnings.append(
            f"{len(smem_warnings)} kernel(s) exceeded static SMEM warning threshold "
            f"{smem_warn_bytes} B (max_smem={max_smem} B): {sample}"
        )

    err_parts: list[str] = []
    if arch_mismatch:
        suffix = " (forbidden sm_70 detected)" if has_sm_70 else ""
        err_parts.append(
            f"resource-usage arch mismatch: expected ['sm_75'], got {detected_archs}{suffix}"
        )
    if missing_required_kernels:
        err_parts.append(
            f"{len(missing_required_kernels)} required kernel(s) missing from resource dump: "
            + ", ".join(missing_required_kernels)
        )
    if local_violations:
        sample = "; ".join(format_kernel_violation(v) for v in local_violations[:3])
        err_parts.append(
            f"{len(local_violations)} kernel(s) exceeded LOCAL <= {strict_max_local_bytes} B "
            f"(max_local={max_local} B): {sample}"
        )
    if spill_violations:
        sample = "; ".join(format_kernel_violation(v) for v in spill_violations[:3])
        err_parts.append(
            f"{len(spill_violations)} kernel(s) exceeded LOCAL+STACK <= {max_spill_bytes} B "
            f"(max_local={max_local} B, max_stack={max_stack} B, max_spill={max_spill} B): {sample}"
        )
    if smem_violations:
        sample = "; ".join(format_kernel_violation(v) for v in smem_violations[:3])
        err_parts.append(
            f"{len(smem_violations)} kernel(s) exceeded static SMEM <= {max_smem_bytes} B "
            f"(max_smem={max_smem} B): {sample}"
        )
    if fail_on_smem_warn and smem_warnings:
        sample = "; ".join(format_kernel_violation(v) for v in smem_warnings[:3])
        err_parts.append(
            f"{len(smem_warnings)} kernel(s) exceeded static SMEM warning threshold "
            f"<= {smem_warn_bytes} B (max_smem={max_smem} B): {sample}"
        )

    passed = not err_parts
    return {
        "passed": passed,
        "target": target_label,
        "kernel_count": len(kernels),
        "max_allowed_spill_bytes": max_spill_bytes,
        "max_allowed_local_bytes": effective_local_limit,
        "max_allowed_smem_bytes": max_smem_bytes,
        "smem_warn_bytes": smem_warn_bytes,
        "detected_archs": detected_archs,
        "has_sm_70": has_sm_70,
        "max_observed_local_bytes": max_local,
        "max_observed_stack_bytes": max_stack,
        "max_observed_spill_bytes": max_spill,
        "max_observed_reg": max_reg,
        "max_observed_smem_bytes": max_smem,
        "local_violation_count": len(local_violations),
        "local_violations": local_violations[:20],
        "violation_count": len(spill_violations),
        "violations": spill_violations[:20],
        "smem_violation_count": len(smem_violations),
        "smem_violations": smem_violations[:20],
        "smem_warning_count": len(smem_warnings),
        "smem_warnings": smem_warnings[:20],
        "missing_required_kernels": missing_required_kernels,
        "warnings": warnings,
        "error": None if passed else " | ".join(err_parts),
    }


def check_zero_spill(
    so_path: Path,
    max_spill_bytes: int = 0,
    *,
    max_local_bytes: int | None = None,
    strict_max_local_bytes: int | None = None,
    max_smem_bytes: int = SM75_MAX_STATIC_SMEM_BYTES,
    smem_warn_bytes: int = SM75_SMEM_WARN_BYTES,
    fail_on_smem_warn: bool = False,
    required_kernels: tuple[str, ...] = (),
) -> dict[str, Any]:
    if max_local_bytes is not None:
        max_spill_bytes = max_local_bytes
    effective_local_limit = max_spill_bytes if strict_max_local_bytes is None else strict_max_local_bytes
    if not so_path.is_file():
        return {
            "passed": False,
            "target": str(so_path),
            "max_allowed_spill_bytes": max_spill_bytes,
            "max_allowed_local_bytes": effective_local_limit,
            "max_allowed_smem_bytes": max_smem_bytes,
            "smem_warn_bytes": smem_warn_bytes,
            "error": f"file not found: {so_path}",
            "kernel_count": 0,
            "local_violation_count": 0,
            "local_violations": [],
            "violations": [],
            "smem_violations": [],
            "smem_warnings": [],
            "missing_required_kernels": list(required_kernels),
            "warnings": [],
        }
    proc = subprocess.run(
        ["cuobjdump", "--dump-resource-usage", str(so_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return {
            "passed": False,
            "target": str(so_path),
            "max_allowed_spill_bytes": max_spill_bytes,
            "max_allowed_local_bytes": effective_local_limit,
            "max_allowed_smem_bytes": max_smem_bytes,
            "smem_warn_bytes": smem_warn_bytes,
            "error": f"cuobjdump --dump-resource-usage failed (rc={proc.returncode}): {proc.stderr.strip()}",
            "kernel_count": 0,
            "local_violation_count": 0,
            "local_violations": [],
            "violations": [],
            "smem_violations": [],
            "smem_warnings": [],
            "missing_required_kernels": list(required_kernels),
            "warnings": [],
        }
    return evaluate_resource_usage(
        proc.stdout,
        target_label=str(so_path),
        max_spill_bytes=max_spill_bytes,
        max_smem_bytes=max_smem_bytes,
        smem_warn_bytes=smem_warn_bytes,
        fail_on_smem_warn=fail_on_smem_warn,
        strict_max_local_bytes=strict_max_local_bytes,
        required_kernels=required_kernels,
    )


def parse_nm_defined_symbols(nm_stdout: str) -> set[str]:
    """Extract defined symbol names (stripping any ELF version suffix) from `nm -D --defined-only`."""
    symbols: set[str] = set()
    for raw in nm_stdout.splitlines():
        parts = raw.split()
        if len(parts) < 2:
            continue
        sym = parts[-1].split("@@", 1)[0].split("@", 1)[0]
        if sym:
            symbols.add(sym)
    return symbols


def check_c403_binary_symbols(
    so_path: Path,
    required_symbols: tuple[str, ...] = C403_REQUIRED_CABI_SYMBOLS,
) -> dict[str, Any]:
    """Verify all C-403 C-ABI entrypoints are exported as defined dynamic symbols."""
    if not so_path.is_file():
        return {
            "passed": False,
            "target": str(so_path),
            "required_symbols": list(required_symbols),
            "missing_symbols": list(required_symbols),
            "error": f"file not found: {so_path}",
        }
    try:
        proc = subprocess.run(
            ["nm", "-D", "--defined-only", str(so_path)],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError as exc:
        return {
            "passed": False,
            "target": str(so_path),
            "required_symbols": list(required_symbols),
            "missing_symbols": list(required_symbols),
            "error": f"nm invocation failed: {exc}",
        }
    if proc.returncode != 0:
        return {
            "passed": False,
            "target": str(so_path),
            "required_symbols": list(required_symbols),
            "missing_symbols": list(required_symbols),
            "error": f"nm -D --defined-only failed (rc={proc.returncode}): {proc.stderr.strip()}",
        }
    defined = parse_nm_defined_symbols(proc.stdout)
    missing = [sym for sym in required_symbols if sym not in defined]
    passed = not missing
    return {
        "passed": passed,
        "target": str(so_path),
        "required_symbols": list(required_symbols),
        "missing_symbols": missing,
        "error": None if passed else f"missing C-403 exported C-ABI symbol(s): {', '.join(missing)}",
    }


def check_beta9_binary_symbols(
    so_path: Path,
    required_symbols: tuple[str, ...] = BETA9_REQUIRED_CABI_SYMBOLS,
) -> dict[str, Any]:
    """Verify all 17 v0.2.2-beta9 C-ABI entrypoints are exported as defined dynamic symbols."""
    res = check_c403_binary_symbols(so_path, required_symbols=required_symbols)
    if not res["passed"] and res.get("missing_symbols"):
        res["error"] = (
            f"missing v0.2.2-beta9 exported C-ABI symbol(s): {', '.join(res['missing_symbols'])}"
        )
    return res


def check_beta10_binary_symbols(
    so_path: Path,
    required_symbols: tuple[str, ...] = BETA10_REQUIRED_CABI_SYMBOLS,
) -> dict[str, Any]:
    """Verify all v0.2.2-beta10 Head-Split DCP2 C-ABI entrypoints are exported as defined dynamic symbols."""
    res = check_c403_binary_symbols(so_path, required_symbols=required_symbols)
    if not res["passed"] and res.get("missing_symbols"):
        res["error"] = (
            f"missing v0.2.2-beta10 exported C-ABI symbol(s): {', '.join(res['missing_symbols'])}"
        )
    return res


def check_beta11_binary_symbols(
    so_path: Path,
    required_symbols: tuple[str, ...] = BETA11_REQUIRED_CABI_SYMBOLS,
) -> dict[str, Any]:
    """Verify all 11 v0.2.2-beta11 PR #797 INT8 Turbo C-ABI entrypoints are exported as defined dynamic symbols."""
    res = check_c403_binary_symbols(so_path, required_symbols=required_symbols)
    if not res["passed"] and res.get("missing_symbols"):
        res["error"] = (
            f"missing v0.2.2-beta11 exported C-ABI symbol(s): {', '.join(res['missing_symbols'])}"
        )
    return res


def count_humming_launcher_symbols(defined_symbols: set[str]) -> dict[str, int]:
    """Count unique Humming shapes exported in `.dynsym` by quant family.

    On real `nvcc --shared` builds, per-shape launchers are `LOCAL` (`t` in `.symtab`)
    while their `extern "C"` companion `{c_symbol}_smem_bytes` is `GLOBAL` (`T` in `.dynsym`).
    Skip `_num_threads`/`_num_ctas_per_sm`, strip trailing `_smem_bytes` if present, and
    deduplicate by base symbol name so both real `.dynsym` and bare-launcher symbol sets match.
    """
    families: dict[str, set[str]] = {"nvfp4": set(), "fp8": set(), "int8_g128": set()}
    for sym in defined_symbols:
        if sym.endswith(("_num_threads", "_num_ctas_per_sm")):
            continue
        base = sym[:-len("_smem_bytes")] if sym.endswith("_smem_bytes") else sym
        if base.startswith("sm75_humming_nvfp4_"):
            families["nvfp4"].add(base)
        elif base.startswith("sm75_humming_fp8_"):
            families["fp8"].add(base)
        elif base.startswith("sm75_humming_int8_g128_"):
            families["int8_g128"].add(base)
    return {k: len(v) for k, v in families.items()}


def _preload_cudart_for_ctypes(so_path: Path) -> None:
    """Best-effort RTLD_GLOBAL preload of libcudart so ctypes.CDLL works in Stage 1 and Stage 3."""
    rtld_global = getattr(ctypes, "RTLD_GLOBAL", 0)
    so_dir = so_path.resolve().parent
    candidates = [
        "libcudart.so",
        "libcudart.so.13",
        "libcudart.so.12",
        str(so_dir / "cuda-libs" / "libcudart.so.13"),
        str(so_dir / "cuda-libs" / "libcudart.so.12"),
        "/usr/local/lib/libcudart.so.13",
        "/usr/local/lib/libcudart.so.12",
        "/usr/local/cuda/lib64/libcudart.so.13",
        "/usr/local/cuda/lib64/libcudart.so.12",
        "/usr/local/cuda/lib64/libcudart.so",
    ]
    for cand in candidates:
        try:
            ctypes.CDLL(cand, mode=rtld_global)
            return
        except OSError:
            continue


def probe_humming_so_ctypes(
    so_path: Path,
    *,
    min_nvfp4: int = HUMMING_DEFAULT_MIN_NVFP4,
    min_fp8: int = HUMMING_DEFAULT_MIN_FP8,
) -> dict[str, Any]:
    """Zero-GPU ctypes probe of static dispatch registries inside `libhumming_sm75_aot.so`."""
    _preload_cudart_for_ctypes(so_path)
    try:
        lib = ctypes.CDLL(str(so_path))
    except OSError as exc:
        return {"loaded": False, "error": f"ctypes.CDLL({so_path}) failed: {exc}"}

    try:
        fn_fp_cnt = lib.sm75_humming_registered_kernel_count
        fn_fp_cnt.argtypes = []
        fn_fp_cnt.restype = ctypes.c_int32

        fn_i8_cnt = lib.sm75_humming_int8_registered_kernel_count
        fn_i8_cnt.argtypes = []
        fn_i8_cnt.restype = ctypes.c_int32

        fn_sel_bm = lib.sm75_humming_select_block_m
        fn_sel_bm.argtypes = [
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_int32,
            ctypes.c_int32,
        ]
        fn_sel_bm.restype = ctypes.c_uint32

        registered_fp = int(fn_fp_cnt())
        registered_int8 = int(fn_i8_cnt())

        canaries: dict[str, dict[str, int]] = {}
        for (
            label,
            family,
            gemm_kind,
            weight_dtype,
            num_experts,
            shape_m,
            shape_n,
            shape_k,
            rs,
            sk,
            expected_bm,
        ) in HUMMING_DISPATCH_CANARIES:
            if (family == "nvfp4" and min_nvfp4 <= 0) or (family == "fp8" and min_fp8 <= 0):
                continue
            obs_bm = int(
                fn_sel_bm(
                    gemm_kind,
                    weight_dtype,
                    num_experts,
                    shape_m,
                    shape_n,
                    shape_k,
                    rs,
                    sk,
                )
            )
            canaries[label] = {"expected_bm": expected_bm, "observed_bm": obs_bm}
    except Exception as exc:  # noqa: BLE001
        return {"loaded": False, "error": f"ctypes registry probe raised: {exc}"}

    return {
        "loaded": True,
        "registered_fp_count": registered_fp,
        "registered_int8_count": registered_int8,
        "canaries": canaries,
        "error": None,
    }


def evaluate_humming_registry_coverage(
    defined_symbols: set[str],
    *,
    target_label: str = "libhumming_sm75_aot.so",
    min_nvfp4: int = HUMMING_DEFAULT_MIN_NVFP4,
    min_fp8: int = HUMMING_DEFAULT_MIN_FP8,
    min_int8: int = HUMMING_DEFAULT_MIN_INT8,
    ctypes_probe: dict[str, Any] | None = None,
    manifest_data: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate Humming C-ABI dispatch entrypoints, quant-family floors, ctypes probe, and manifest."""
    missing_cabi = [sym for sym in HUMMING_REQUIRED_CABI_SYMBOLS if sym not in defined_symbols]
    nm_counts = count_humming_launcher_symbols(defined_symbols)
    nm_fp_total = nm_counts["nvfp4"] + nm_counts["fp8"]
    nm_int8_total = nm_counts["int8_g128"]
    min_fp_total = min_nvfp4 + min_fp8

    errors: list[str] = []
    if missing_cabi:
        errors.append(f"missing required Humming C-ABI symbol(s): {', '.join(missing_cabi)}")
    if nm_counts["nvfp4"] < min_nvfp4:
        errors.append(f"NVFP4 launcher symbol count {nm_counts['nvfp4']} < floor {min_nvfp4}")
    if nm_counts["fp8"] < min_fp8:
        errors.append(f"FP8 launcher symbol count {nm_counts['fp8']} < floor {min_fp8}")
    if nm_int8_total < min_int8:
        errors.append(f"INT8_G128 launcher symbol count {nm_int8_total} < floor {min_int8}")

    failed_canaries: list[str] = []
    if ctypes_probe is not None:
        if not ctypes_probe.get("loaded"):
            errors.append(str(ctypes_probe.get("error") or "ctypes registry probe failed"))
        else:
            reg_fp = int(ctypes_probe.get("registered_fp_count", -1))
            reg_i8 = int(ctypes_probe.get("registered_int8_count", -1))
            if reg_fp < min_fp_total:
                errors.append(
                    f"sm75_humming_registered_kernel_count()={reg_fp} < floor {min_fp_total}"
                )
            if reg_i8 < min_int8:
                errors.append(
                    f"sm75_humming_int8_registered_kernel_count()={reg_i8} < floor {min_int8}"
                )
            if reg_fp != nm_fp_total:
                errors.append(
                    f"ctypes registered FP4/FP8 count ({reg_fp}) != nm exported count ({nm_fp_total})"
                )
            if reg_i8 != nm_int8_total:
                errors.append(
                    f"ctypes registered INT8 count ({reg_i8}) != nm exported count ({nm_int8_total})"
                )
            for label, info in (ctypes_probe.get("canaries") or {}).items():
                obs_bm = int(info.get("observed_bm", 0))
                exp_bm = int(info.get("expected_bm", 0))
                if obs_bm <= 0 or (exp_bm > 0 and obs_bm != exp_bm):
                    failed_canaries.append(f"{label}(got={obs_bm},exp={exp_bm})")
            if failed_canaries:
                errors.append(
                    f"sm75_humming_select_block_m canary failure(s): {', '.join(failed_canaries)}"
                )

    manifest_summary: dict[str, int] | None = None
    if manifest_data is not None:
        skipped_list = manifest_data.get("skipped")
        skipped_cnt = manifest_data.get("skipped_count")
        if not isinstance(skipped_cnt, int):
            skipped_cnt = len(skipped_list) if isinstance(skipped_list, list) else -1
        if skipped_cnt != 0 or (isinstance(skipped_list, list) and len(skipped_list) != 0):
            sample = ""
            if isinstance(skipped_list, list) and skipped_list:
                first = skipped_list[0]
                if isinstance(first, dict):
                    sample = f" (first={first.get('c_symbol')}: {first.get('skip_reason')!r})"
            errors.append(f"humming manifest has skipped_count={skipped_cnt} != 0{sample}")

        gen_entries = manifest_data.get("generated")
        m_nvfp4 = 0
        m_fp8 = 0
        m_int8 = 0
        if isinstance(gen_entries, list):
            for entry in gen_entries:
                if not isinstance(entry, dict):
                    continue
                wd = str(entry.get("weight_dtype", "")).upper()
                if wd == "NVFP4_E2M1":
                    m_nvfp4 += 1
                elif wd == "FP8_E4M3":
                    m_fp8 += 1
                elif wd == "INT8_G128":
                    m_int8 += 1
        gen_fp_cnt = manifest_data.get("generated_fp_count")
        if not isinstance(gen_fp_cnt, int):
            gen_fp_cnt = m_nvfp4 + m_fp8
        gen_i8_cnt = manifest_data.get("generated_int8_count")
        if not isinstance(gen_i8_cnt, int):
            gen_i8_cnt = m_int8
        manifest_summary = {
            "nvfp4": m_nvfp4,
            "fp8": m_fp8,
            "int8_g128": m_int8,
            "generated_fp_count": gen_fp_cnt,
            "generated_int8_count": gen_i8_cnt,
            "skipped_count": skipped_cnt,
        }
        if gen_fp_cnt < min_fp_total:
            errors.append(f"manifest generated_fp_count={gen_fp_cnt} < floor {min_fp_total}")
        if gen_i8_cnt < min_int8:
            errors.append(f"manifest generated_int8_count={gen_i8_cnt} < floor {min_int8}")
        if isinstance(gen_entries, list):
            if m_nvfp4 != nm_counts["nvfp4"]:
                errors.append(f"manifest NVFP4 count ({m_nvfp4}) != nm count ({nm_counts['nvfp4']})")
            if m_fp8 != nm_counts["fp8"]:
                errors.append(f"manifest FP8 count ({m_fp8}) != nm count ({nm_counts['fp8']})")
            if m_int8 != nm_int8_total:
                errors.append(f"manifest INT8 count ({m_int8}) != nm count ({nm_int8_total})")
        if ctypes_probe is not None and ctypes_probe.get("loaded"):
            if int(ctypes_probe.get("registered_fp_count", -1)) != gen_fp_cnt:
                errors.append(
                    f"manifest generated_fp_count ({gen_fp_cnt}) != ctypes registered ({ctypes_probe.get('registered_fp_count')})"
                )
            if int(ctypes_probe.get("registered_int8_count", -1)) != gen_i8_cnt:
                errors.append(
                    f"manifest generated_int8_count ({gen_i8_cnt}) != ctypes registered ({ctypes_probe.get('registered_int8_count')})"
                )

    passed = not errors
    return {
        "passed": passed,
        "target": target_label,
        "missing_cabi_symbols": missing_cabi,
        "nm_counts": nm_counts,
        "floors": {"nvfp4": min_nvfp4, "fp8": min_fp8, "int8_g128": min_int8},
        "ctypes_probe": ctypes_probe,
        "failed_canaries": failed_canaries,
        "manifest_summary": manifest_summary,
        "error": None if passed else " | ".join(errors),
    }


def check_humming_registry_coverage(
    so_path: Path,
    *,
    manifest_path: Path | None = None,
    min_nvfp4: int = HUMMING_DEFAULT_MIN_NVFP4,
    min_fp8: int = HUMMING_DEFAULT_MIN_FP8,
    min_int8: int = HUMMING_DEFAULT_MIN_INT8,
) -> dict[str, Any]:
    """Fail-closed binary & runtime dispatch coverage gate for `libhumming_sm75_aot.so`."""
    if not so_path.is_file():
        return {
            "passed": False,
            "target": str(so_path),
            "error": f"file not found: {so_path}",
        }
    try:
        proc = subprocess.run(
            ["nm", "-D", "--defined-only", str(so_path)],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError as exc:
        return {
            "passed": False,
            "target": str(so_path),
            "error": f"nm invocation failed: {exc}",
        }
    if proc.returncode != 0:
        return {
            "passed": False,
            "target": str(so_path),
            "error": f"nm -D --defined-only failed (rc={proc.returncode}): {proc.stderr.strip()}",
        }
    defined = parse_nm_defined_symbols(proc.stdout)
    ctypes_probe = probe_humming_so_ctypes(so_path, min_nvfp4=min_nvfp4, min_fp8=min_fp8)

    manifest_data: dict[str, Any] | None = None
    if manifest_path is not None:
        if not manifest_path.is_file():
            return {
                "passed": False,
                "target": str(so_path),
                "error": f"humming manifest not found: {manifest_path}",
            }
        try:
            parsed = json.loads(manifest_path.read_text(encoding="utf-8"))
            if not isinstance(parsed, dict):
                return {
                    "passed": False,
                    "target": str(so_path),
                    "error": f"humming manifest root is not a JSON object: {manifest_path}",
                }
            manifest_data = parsed
        except Exception as exc:  # noqa: BLE001
            return {
                "passed": False,
                "target": str(so_path),
                "error": f"failed to parse humming manifest {manifest_path}: {exc}",
            }

    return evaluate_humming_registry_coverage(
        defined,
        target_label=str(so_path),
        min_nvfp4=min_nvfp4,
        min_fp8=min_fp8,
        min_int8=min_int8,
        ctypes_probe=ctypes_probe,
        manifest_data=manifest_data,
    )


def check_ldd_zero_python_torch(
    bin_path: Path,
    *,
    require_shared_cudart: bool = False,
) -> dict[str, Any]:
    if not bin_path.is_file():
        return {
            "passed": False,
            "target": str(bin_path),
            "error": f"file not found: {bin_path}",
            "forbidden": [],
            "deps": [],
            "has_shared_cudart": False,
            "require_shared_cudart": require_shared_cudart,
        }
    proc = subprocess.run(
        ["ldd", str(bin_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        combined = (proc.stdout + "\n" + proc.stderr).strip()
        if "not a dynamic executable" in combined.lower() or "statically linked" in combined.lower():
            passed = not require_shared_cudart
            return {
                "passed": passed,
                "target": str(bin_path),
                "statically_linked": True,
                "deps": [],
                "forbidden": [],
                "missing_warnings": [],
                "has_shared_cudart": False,
                "require_shared_cudart": require_shared_cudart,
                "error": (
                    None
                    if passed
                    else "missing shared libcudart.so linkage on statically linked artifact (build with -cudart shared)"
                ),
            }
        return {
            "passed": False,
            "target": str(bin_path),
            "error": f"ldd failed (rc={proc.returncode}): {combined}",
            "forbidden": [],
            "deps": [],
            "has_shared_cudart": False,
            "require_shared_cudart": require_shared_cudart,
        }
    deps, forbidden, missing = parse_ldd_output(proc.stdout)
    has_shared_cudart = any(SHARED_CUDART_RE.search(d) for d in deps)
    err_parts: list[str] = []
    if forbidden:
        err_parts.append(f"forbidden Python/PyTorch shared library linkage: {forbidden}")
    if require_shared_cudart and not has_shared_cudart:
        err_parts.append("missing shared libcudart.so linkage (build with nvcc -cudart shared)")
    passed = not err_parts
    return {
        "passed": passed,
        "target": str(bin_path),
        "dep_count": len(deps),
        "deps": deps,
        "forbidden": forbidden,
        "missing_warnings": missing,
        "has_shared_cudart": has_shared_cudart,
        "require_shared_cudart": require_shared_cudart,
        "error": None if passed else "; ".join(err_parts),
    }


def validate_check_config_output(
    profile: ConfigProfile,
    stdout_text: str,
    stderr_text: str,
) -> dict[str, Any]:
    """Validate `--check-config` JSON stdout and Ultra startup capacity stderr."""
    errors: list[str] = []
    parsed: dict[str, Any] | None = None

    try:
        parsed = json.loads(stdout_text)
        if not isinstance(parsed, dict):
            errors.append("stdout JSON root must be an object")
            parsed = None
    except json.JSONDecodeError as exc:
        errors.append(f"invalid stdout JSON: {exc}")

    if parsed is not None:
        if parsed.get("status") != "valid":
            errors.append(f"expected status='valid', got {parsed.get('status')!r}")
        if parsed.get("engine_runtime") != "sm75-rt":
            errors.append(
                f"expected engine_runtime='sm75-rt', got {parsed.get('engine_runtime')!r}"
            )

        cfg = parsed.get("config") or {}
        if not isinstance(cfg, dict):
            errors.append("missing 'config' object in stdout JSON")
        else:
            arch_norm = _norm_enum(cfg.get("arch", ""))
            if profile.arch == "qwen4" and "qwen4" not in arch_norm:
                errors.append(f"arch mismatch: expected qwen4, got {cfg.get('arch')!r}")
            if profile.arch == "qwen38" and "qwen38" not in arch_norm:
                errors.append(f"arch mismatch: expected qwen38, got {cfg.get('arch')!r}")

            quant_norm = _norm_enum(cfg.get("quant", ""))
            if not quant_norm.startswith(profile.quant):
                errors.append(f"quant mismatch: expected {profile.quant}, got {cfg.get('quant')!r}")

            kv_norm = _norm_enum(cfg.get("kv_dtype", ""))
            if kv_norm != profile.kv_cache_dtype:
                errors.append(
                    f"kv_dtype mismatch: expected {profile.kv_cache_dtype}, got {cfg.get('kv_dtype')!r}"
                )

            if cfg.get("max_model_len") != -1:
                errors.append(
                    f"expected max_model_len=-1 (auto-max), got {cfg.get('max_model_len')!r}"
                )

            topo = cfg.get("topology") or {}
            for k, exp in (("tp", profile.tp), ("ep", profile.ep), ("dcp", profile.dcp), ("dp", profile.dp)):
                if topo.get(k) != exp:
                    errors.append(f"topology.{k} mismatch: expected {exp}, got {topo.get(k)!r}")

            spec = cfg.get("spec_mode") or {}
            spec_method_norm = _norm_enum(spec.get("method", ""))
            if spec_method_norm != profile.spec_method:
                errors.append(
                    f"spec_mode.method mismatch: expected {profile.spec_method}, got {spec.get('method')!r}"
                )

            if cfg.get("moe_norm_calibration") is not profile.expected_norm_calibration:
                errors.append(
                    f"config.moe_norm_calibration={cfg.get('moe_norm_calibration')!r}, "
                    f"expected {profile.expected_norm_calibration!r} for moe_top_k={profile.expected_moe_top_k}"
                )

        wyn = parsed.get("watch_your_norms") or {}
        if not isinstance(wyn, dict):
            errors.append("missing 'watch_your_norms' object in stdout JSON")
        else:
            if wyn.get("is_moe") is not profile.is_moe:
                errors.append(f"watch_your_norms.is_moe={wyn.get('is_moe')!r}, expected {profile.is_moe!r}")
            if wyn.get("effective_moe_top_k") != profile.expected_moe_top_k:
                errors.append(
                    f"watch_your_norms.effective_moe_top_k={wyn.get('effective_moe_top_k')!r}, "
                    f"expected {profile.expected_moe_top_k}"
                )
            if wyn.get("token_alpha_enabled") is not profile.expected_norm_calibration:
                errors.append(
                    f"watch_your_norms.token_alpha_enabled={wyn.get('token_alpha_enabled')!r}, "
                    f"expected {profile.expected_norm_calibration!r}"
                )
            if profile.is_moe and wyn.get("k_train") != 8:
                errors.append(f"watch_your_norms.k_train={wyn.get('k_train')!r}, expected 8")

        kv_stats = parsed.get("kv_pool_stats") or {}
        if not isinstance(kv_stats, dict):
            errors.append("missing 'kv_pool_stats' object in stdout JSON")
        else:
            eff_len = kv_stats.get("effective_max_model_len", 0)
            tot_tok = kv_stats.get("total_gpu_kv_tokens", 0)
            conc = kv_stats.get("max_concurrency_ratio", 0.0)
            if not (isinstance(eff_len, int) and eff_len > 0):
                errors.append(f"kv_pool_stats.effective_max_model_len must be > 0, got {eff_len!r}")
            if not (isinstance(tot_tok, int) and tot_tok > 0):
                errors.append(f"kv_pool_stats.total_gpu_kv_tokens must be > 0, got {tot_tok!r}")
            if not (isinstance(conc, (int, float)) and conc > 0):
                errors.append(f"kv_pool_stats.max_concurrency_ratio must be > 0, got {conc!r}")

    # Verify Ultra stderr startup capacity regexes
    m_kv = ULTRA_KV_SIZE_RE.search(stderr_text)
    m_conc = ULTRA_CONCURRENCY_RE.search(stderr_text)
    m_comb = ULTRA_COMBINED_CAPACITY_RE.search(stderr_text)
    if not m_kv:
        errors.append("stderr missing required regex: 'GPU KV cache size: \\d+ tokens'")
    if not m_conc:
        errors.append(
            "stderr missing required regex: 'Maximum concurrency for \\d+ tokens per request: \\d+\\.\\d+x'"
        )
    if not m_comb:
        errors.append("stderr missing Ultra combined single-line capacity regex")

    return {
        "profile": profile.name,
        "passed": len(errors) == 0,
        "errors": errors,
        "watch_your_norms": parsed.get("watch_your_norms") if parsed else None,
        "kv_pool_tokens": int(m_kv.group(1).replace(",", "")) if m_kv else None,
        "effective_max_model_len": int(m_conc.group(1).replace(",", "")) if m_conc else None,
        "max_concurrency_ratio": float(m_conc.group(2)) if m_conc else None,
    }


def check_config_matrix(sm75_rt_bin: Path, timeout_sec: float = 30.0) -> dict[str, Any]:
    if not sm75_rt_bin.is_file():
        return {
            "passed": False,
            "target": str(sm75_rt_bin),
            "total": 18,
            "passed_count": 0,
            "error": f"sm75-rt binary not found: {sm75_rt_bin}",
            "profiles": [],
        }

    profiles = build_18_profile_matrix()
    results: list[dict[str, Any]] = []
    for prof in profiles:
        cmd = [str(sm75_rt_bin), *prof.build_cli_args()]
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                check=False,
            )
        except subprocess.TimeoutExpired:
            results.append({
                "profile": prof.name,
                "passed": False,
                "errors": [f"timed out after {timeout_sec}s"],
            })
            continue
        if proc.returncode != 0:
            results.append({
                "profile": prof.name,
                "passed": False,
                "errors": [f"exit code {proc.returncode}: {proc.stderr.strip()}"],
            })
            continue
        results.append(validate_check_config_output(prof, proc.stdout, proc.stderr))

    passed_count = sum(1 for r in results if r["passed"])
    all_ok = passed_count == len(profiles)
    return {
        "passed": all_ok,
        "target": str(sm75_rt_bin),
        "total": len(profiles),
        "passed_count": passed_count,
        "failed_count": len(profiles) - passed_count,
        "profiles": results,
        "error": None if all_ok else f"{len(profiles) - passed_count}/{len(profiles)} profiles failed",
    }


def _strip_c_comments(text: str) -> str:
    """Replace C/C++/CUDA line and block comments with spaces, preserving newlines and literals."""
    out: list[str] = []
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        if ch == "/" and i + 1 < n and text[i + 1] == "/":
            i += 2
            while i < n and text[i] != "\n":
                i += 1
            continue
        if ch == "/" and i + 1 < n and text[i + 1] == "*":
            i += 2
            while i + 1 < n and not (text[i] == "*" and text[i + 1] == "/"):
                if text[i] == "\n":
                    out.append("\n")
                i += 1
            i = i + 2 if i + 1 < n else n
            out.append(" ")
            continue
        if ch in ('"', "'"):
            quote = ch
            start = i
            i += 1
            while i < n:
                if text[i] == "\\" and i + 1 < n:
                    i += 2
                elif text[i] == quote:
                    i += 1
                    break
                else:
                    i += 1
            out.append(text[start:i])
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _extract_py_string_set(tree: ast.AST, var_name: str) -> set[str] | None:
    """Extract constant string elements assigned to a top-level list/set/tuple in Python AST."""
    for node in getattr(tree, "body", ()):
        target_names: list[str] = []
        value: ast.AST | None = None
        if isinstance(node, ast.Assign):
            target_names = [t.id for t in node.targets if isinstance(t, ast.Name)]
            value = node.value
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            target_names = [node.target.id]
            value = node.value
        if var_name not in target_names or not isinstance(value, (ast.List, ast.Set, ast.Tuple)):
            continue
        items: set[str] = set()
        for elt in value.elts:
            if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                items.add(elt.value)
        return items
    return None


def check_c403_kernel_contracts(
    rt_root: Path,
    *,
    max_cu_loc: int = MAX_NEW_CU_LOC,
    cu_loc_allowlist: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Verify static C-403 contracts: presence, <=1500 LOC, pure LF, sm_75-only, and 4 C-ABI symbols."""
    if cu_loc_allowlist is None:
        cu_loc_allowlist = LEGACY_CU_LOC_ALLOWLIST

    missing_files: list[str] = []
    missing_symbols: list[str] = []
    missing_kernels: list[str] = []
    arch_violations: list[str] = []
    loc_violations: list[str] = []
    cr_violations: list[str] = []
    wiring_errors: list[str] = []
    cu_metrics: dict[str, dict[str, Any]] = {}

    for rel_cu, symbols in C403_REQUIRED_CU_SPECS.items():
        if rel_cu in cu_loc_allowlist:
            wiring_errors.append(f"{rel_cu} must not be allowlisted in LEGACY_CU_LOC_ALLOWLIST")
        cu_path = rt_root / rel_cu
        if not cu_path.is_file():
            missing_files.append(rel_cu)
            continue
        data = cu_path.read_bytes()
        loc = len(data.splitlines())
        cu_metrics[rel_cu] = {"loc": loc, "limit": max_cu_loc, "symbols": list(symbols)}
        if b"\r" in data:
            cr_violations.append(rel_cu)
        if loc > max_cu_loc:
            loc_violations.append(f"{rel_cu}={loc}>{max_cu_loc}")
        stripped = _strip_c_comments(data.decode("utf-8", errors="replace"))
        for bad_arch in sorted(set(NON_SM75_ARCH_RE.findall(stripped))):
            arch_violations.append(f"{rel_cu}: forbidden arch token {bad_arch}")
        for m in CUDA_ARCH_MACRO_CMP_RE.finditer(stripped):
            if m.group(1) != "750":
                arch_violations.append(f"{rel_cu}: non-SM75 __CUDA_ARCH__ check {m.group(0)}")
        for sym in symbols:
            pat = re.compile(rf'\bextern\s+"C"\s+Sm75Status\s+{re.escape(sym)}\s*\(')
            if not pat.search(stripped):
                missing_symbols.append(f"{rel_cu}:{sym}")
        for kname in C403_REQUIRED_CU_KERNELS.get(rel_cu, ()):
            kpat = re.compile(rf"\bvoid\s+{re.escape(kname)}\s*\(")
            if not kpat.search(stripped):
                missing_kernels.append(f"{rel_cu}:{kname}")

    hdr_path = rt_root / C403_AOT_HEADER_REL
    if not hdr_path.is_file():
        missing_files.append(C403_AOT_HEADER_REL)
    else:
        hdr_data = hdr_path.read_bytes()
        if b"\r" in hdr_data:
            cr_violations.append(C403_AOT_HEADER_REL)
        hdr_stripped = _strip_c_comments(hdr_data.decode("utf-8", errors="replace"))
        for sym in C403_REQUIRED_CABI_SYMBOLS:
            if not re.search(rf"\bSm75Status\s+{re.escape(sym)}\s*\(", hdr_stripped):
                missing_symbols.append(f"{C403_AOT_HEADER_REL}:{sym}")

    build_path = rt_root / C403_BUILD_AOT_REL
    if not build_path.is_file():
        missing_files.append(C403_BUILD_AOT_REL)
    else:
        build_data = build_path.read_bytes()
        if b"\r" in build_data:
            cr_violations.append(C403_BUILD_AOT_REL)
        build_text = build_data.decode("utf-8", errors="replace")
        try:
            tree = ast.parse(build_text, filename=str(build_path))
        except SyntaxError as exc:
            wiring_errors.append(f"{C403_BUILD_AOT_REL}: syntax error: {exc}")
            tree = None
        if tree is not None:
            sources = _extract_py_string_set(tree, "SOURCES")
            strict_sources = _extract_py_string_set(tree, "STRICT_IEEE_SOURCES")
            if sources is None:
                wiring_errors.append(f"{C403_BUILD_AOT_REL}: missing top-level SOURCES list")
            if strict_sources is None:
                wiring_errors.append(f"{C403_BUILD_AOT_REL}: missing top-level STRICT_IEEE_SOURCES set")
            for rel_cu in C403_REQUIRED_CU_SPECS:
                cu_name = Path(rel_cu).name
                if sources is not None and cu_name not in sources:
                    wiring_errors.append(f"{C403_BUILD_AOT_REL}: SOURCES missing {cu_name}")
                if strict_sources is not None and cu_name not in strict_sources:
                    wiring_errors.append(f"{C403_BUILD_AOT_REL}: STRICT_IEEE_SOURCES missing {cu_name}")
            str_constants = [
                n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)
            ]
            if not any("arch=compute_75,code=sm_75" in s for s in str_constants):
                arch_violations.append(f"{C403_BUILD_AOT_REL}: missing -gencode=arch=compute_75,code=sm_75")
            for s in str_constants:
                for bad_arch in sorted(set(NON_SM75_ARCH_RE.findall(s))):
                    arch_violations.append(f"{C403_BUILD_AOT_REL}: forbidden arch token {bad_arch}")

    loader_path = rt_root / C403_LOADER_RS_REL
    if not loader_path.is_file():
        missing_files.append(C403_LOADER_RS_REL)
    else:
        loader_data = loader_path.read_bytes()
        if b"\r" in loader_data:
            cr_violations.append(C403_LOADER_RS_REL)
        loader_stripped = _strip_rust_comments(loader_data.decode("utf-8", errors="replace"))
        for sym in C403_REQUIRED_CABI_SYMBOLS:
            if f'b"{sym}\\0"' not in loader_stripped:
                missing_symbols.append(f"{C403_LOADER_RS_REL}:{sym}")

    err_parts: list[str] = []
    if missing_files:
        err_parts.append(f"missing file(s): {', '.join(missing_files)}")
    if cr_violations:
        err_parts.append(f"CR byte(s) in: {', '.join(cr_violations)}")
    if loc_violations:
        err_parts.append(f"LOC exceeded: {', '.join(loc_violations)}")
    if arch_violations:
        err_parts.append(f"non-sm_75 arch issue(s): {'; '.join(arch_violations[:4])}")
    if missing_symbols:
        err_parts.append(f"missing C-ABI symbol(s): {', '.join(missing_symbols[:6])}")
    if missing_kernels:
        err_parts.append(f"missing kernel definition(s): {', '.join(missing_kernels[:6])}")
    if wiring_errors:
        err_parts.append(f"wiring error(s): {'; '.join(wiring_errors[:4])}")

    passed = not err_parts
    return {
        "passed": passed,
        "rt_root": str(rt_root),
        "checked_files": [*C403_REQUIRED_CU_SPECS.keys(), C403_AOT_HEADER_REL, C403_BUILD_AOT_REL, C403_LOADER_RS_REL],
        "checked_symbols": list(C403_REQUIRED_CABI_SYMBOLS),
        "cu_metrics": cu_metrics,
        "missing_files": missing_files,
        "cr_violations": cr_violations,
        "loc_violations": loc_violations,
        "arch_violations": arch_violations,
        "missing_symbols": missing_symbols,
        "missing_kernels": missing_kernels,
        "wiring_errors": wiring_errors,
        "error": None if passed else "C-403 contract violations: " + " | ".join(err_parts),
    }


def check_beta9_kernel_contracts(
    rt_root: Path,
    *,
    max_cu_loc: int = MAX_NEW_CU_LOC,
    cu_loc_allowlist: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Verify static v0.2.2-beta9 contracts: 3 new .cu files, <=1500 LOC, pure LF, sm_75-only,
    SOURCES + STRICT_IEEE_SOURCES registration, and all 17 C-ABI symbols in header & loader.rs."""
    if cu_loc_allowlist is None:
        cu_loc_allowlist = LEGACY_CU_LOC_ALLOWLIST

    missing_files: list[str] = []
    missing_symbols: list[str] = []
    missing_kernels: list[str] = []
    arch_violations: list[str] = []
    loc_violations: list[str] = []
    cr_violations: list[str] = []
    wiring_errors: list[str] = []
    cu_metrics: dict[str, dict[str, Any]] = {}

    all_cu_specs: dict[str, tuple[str, ...]] = {
        **BETA9_REQUIRED_CU_SPECS,
        **BETA9_SPLIT_MOE_CU_SPECS,
    }
    for rel_cu, symbols in all_cu_specs.items():
        if rel_cu in cu_loc_allowlist:
            wiring_errors.append(f"{rel_cu} must not be allowlisted in LEGACY_CU_LOC_ALLOWLIST")
        cu_path = rt_root / rel_cu
        if not cu_path.is_file():
            missing_files.append(rel_cu)
            continue
        data = cu_path.read_bytes()
        loc = len(data.splitlines())
        cu_metrics[rel_cu] = {"loc": loc, "limit": max_cu_loc, "symbols": list(symbols)}
        if b"\r" in data:
            cr_violations.append(rel_cu)
        if loc > max_cu_loc:
            loc_violations.append(f"{rel_cu}={loc}>{max_cu_loc}")
        stripped = _strip_c_comments(data.decode("utf-8", errors="replace"))
        for bad_arch in sorted(set(NON_SM75_ARCH_RE.findall(stripped))):
            arch_violations.append(f"{rel_cu}: forbidden arch token {bad_arch}")
        for m in CUDA_ARCH_MACRO_CMP_RE.finditer(stripped):
            if m.group(1) != "750":
                arch_violations.append(f"{rel_cu}: non-SM75 __CUDA_ARCH__ check {m.group(0)}")
        for sym in symbols:
            pat = re.compile(rf'\bextern\s+"C"\s+Sm75Status\s+{re.escape(sym)}\s*\(')
            if not pat.search(stripped):
                missing_symbols.append(f"{rel_cu}:{sym}")
        for kname in BETA9_REQUIRED_CU_KERNELS.get(rel_cu, ()):
            kpat = re.compile(rf"\bvoid\s+(?:__launch_bounds__\([^)]*\)\s+)?{re.escape(kname)}\s*\(")
            if not kpat.search(stripped):
                missing_kernels.append(f"{rel_cu}:{kname}")

    hdr_path = rt_root / C403_AOT_HEADER_REL
    if not hdr_path.is_file():
        missing_files.append(C403_AOT_HEADER_REL)
    else:
        hdr_data = hdr_path.read_bytes()
        if b"\r" in hdr_data:
            cr_violations.append(C403_AOT_HEADER_REL)
        hdr_stripped = _strip_c_comments(hdr_data.decode("utf-8", errors="replace"))
        for sym in BETA9_REQUIRED_CABI_SYMBOLS:
            if not re.search(rf"\bSm75Status\s+{re.escape(sym)}\s*\(", hdr_stripped):
                missing_symbols.append(f"{C403_AOT_HEADER_REL}:{sym}")

    build_path = rt_root / C403_BUILD_AOT_REL
    if not build_path.is_file():
        missing_files.append(C403_BUILD_AOT_REL)
    else:
        build_data = build_path.read_bytes()
        if b"\r" in build_data:
            cr_violations.append(C403_BUILD_AOT_REL)
        build_text = build_data.decode("utf-8", errors="replace")
        try:
            tree = ast.parse(build_text, filename=str(build_path))
        except SyntaxError as exc:
            wiring_errors.append(f"{C403_BUILD_AOT_REL}: syntax error: {exc}")
            tree = None
        if tree is not None:
            sources = _extract_py_string_set(tree, "SOURCES")
            strict_sources = _extract_py_string_set(tree, "STRICT_IEEE_SOURCES")
            if sources is None:
                wiring_errors.append(f"{C403_BUILD_AOT_REL}: missing top-level SOURCES list")
            if strict_sources is None:
                wiring_errors.append(f"{C403_BUILD_AOT_REL}: missing top-level STRICT_IEEE_SOURCES set")
            for rel_cu in all_cu_specs:
                cu_name = Path(rel_cu).name
                if sources is not None and cu_name not in sources:
                    wiring_errors.append(f"{C403_BUILD_AOT_REL}: SOURCES missing {cu_name}")
                if strict_sources is not None and cu_name not in strict_sources:
                    wiring_errors.append(f"{C403_BUILD_AOT_REL}: STRICT_IEEE_SOURCES missing {cu_name}")
            str_constants = [
                n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)
            ]
            if not any("arch=compute_75,code=sm_75" in s for s in str_constants):
                arch_violations.append(f"{C403_BUILD_AOT_REL}: missing -gencode=arch=compute_75,code=sm_75")
            for s in str_constants:
                for bad_arch in sorted(set(NON_SM75_ARCH_RE.findall(s))):
                    arch_violations.append(f"{C403_BUILD_AOT_REL}: forbidden arch token {bad_arch}")

    loader_path = rt_root / C403_LOADER_RS_REL
    if not loader_path.is_file():
        missing_files.append(C403_LOADER_RS_REL)
    else:
        loader_data = loader_path.read_bytes()
        if b"\r" in loader_data:
            cr_violations.append(C403_LOADER_RS_REL)
        loader_stripped = _strip_rust_comments(loader_data.decode("utf-8", errors="replace"))
        for sym in BETA9_REQUIRED_CABI_SYMBOLS:
            if f'b"{sym}\\0"' not in loader_stripped:
                missing_symbols.append(f"{C403_LOADER_RS_REL}:{sym}")

    err_parts: list[str] = []
    if missing_files:
        err_parts.append(f"missing file(s): {', '.join(missing_files)}")
    if cr_violations:
        err_parts.append(f"CR byte(s) in: {', '.join(cr_violations)}")
    if loc_violations:
        err_parts.append(f"LOC exceeded: {', '.join(loc_violations)}")
    if arch_violations:
        err_parts.append(f"non-sm_75 arch issue(s): {'; '.join(arch_violations[:4])}")
    if missing_symbols:
        err_parts.append(f"missing C-ABI symbol(s): {', '.join(missing_symbols[:6])}")
    if missing_kernels:
        err_parts.append(f"missing kernel definition(s): {', '.join(missing_kernels[:6])}")
    if wiring_errors:
        err_parts.append(f"wiring error(s): {'; '.join(wiring_errors[:4])}")

    passed = not err_parts
    return {
        "passed": passed,
        "rt_root": str(rt_root),
        "checked_files": [*all_cu_specs.keys(), C403_AOT_HEADER_REL, C403_BUILD_AOT_REL, C403_LOADER_RS_REL],
        "checked_symbols": list(BETA9_REQUIRED_CABI_SYMBOLS),
        "cu_metrics": cu_metrics,
        "missing_files": missing_files,
        "cr_violations": cr_violations,
        "loc_violations": loc_violations,
        "arch_violations": arch_violations,
        "missing_symbols": missing_symbols,
        "missing_kernels": missing_kernels,
        "wiring_errors": wiring_errors,
        "error": None if passed else "v0.2.2-beta9 contract violations: " + " | ".join(err_parts),
    }


def _extract_brace_block(text: str, marker_re: re.Pattern[str]) -> str | None:
    """Extract the brace-delimited body immediately following the first match of marker_re."""
    m = marker_re.search(text)
    return _extract_brace_block_from(text, m.end()) if m else None


def _extract_brace_block_from(text: str, start_idx: int) -> str | None:
    """Extract the brace-delimited body starting from the first '{' at or after start_idx."""
    brace_start = text.find("{", start_idx)
    if brace_start == -1:
        return None
    depth = 0
    n = len(text)
    i = brace_start
    while i < n:
        ch = text[i]
        if ch in ('"', "'"):
            quote = ch
            i += 1
            while i < n:
                if text[i] == "\\" and i + 1 < n:
                    i += 2
                elif text[i] == quote:
                    i += 1
                    break
                else:
                    i += 1
            continue
        if ch == "`":
            end_bt = text.find("`", i + 1)
            i = (end_bt + 1) if end_bt != -1 else n
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[brace_start : i + 1]
        i += 1
    return None


def check_beta10_contracts(
    rt_root: Path,
    *,
    max_cu_loc: int = MAX_NEW_CU_LOC,
    cu_loc_allowlist: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Verify Wave 0 / 0.5 static v0.2.2-beta10 contracts:
      1. qsa_sparse_prefill_sm75.cu sets PreferredSharedMemoryCarveout=100 and exports Bq=4 headsplit.
      2. qsa_sparse_bq2_sm75.cu exports Bq=2 headsplit (with carveout=100).
      3. qsa_indexer_rev32k_sm75.cu Stage 1b uses shared select_topk512_hist11_smem.
      4. Dockerfile.rt-ultra sets NODE_COMPILE_CACHE & NODE_COMPILE_CACHE_READONLY=1.
      5. host-broker.go has protocolVersion >= 2 and non-blocking ping/pstate-status handling.
      6. Beta10 .cu files are <=1500 LOC, pure LF, sm_75-only, and export no extern "C" outside sm75_aot.h.
    """
    if cu_loc_allowlist is None:
        cu_loc_allowlist = LEGACY_CU_LOC_ALLOWLIST

    missing_files: list[str] = []
    cr_violations: list[str] = []
    loc_violations: list[str] = []
    arch_violations: list[str] = []
    missing_symbols: list[str] = []
    extern_c_leaks: list[str] = []
    contract_errors: list[str] = []
    wiring_errors: list[str] = []

    hdr_syms: set[str] = set()
    hdr_path = rt_root / C403_AOT_HEADER_REL
    if not hdr_path.is_file():
        missing_files.append(C403_AOT_HEADER_REL)
    else:
        hdr_data = hdr_path.read_bytes()
        if b"\r" in hdr_data:
            cr_violations.append(C403_AOT_HEADER_REL)
        hdr_stripped = _strip_c_comments(hdr_data.decode("utf-8", errors="replace"))
        for sym in BETA10_REQUIRED_CABI_SYMBOLS:
            if not re.search(rf"\bSm75Status\s+{re.escape(sym)}\s*\(", hdr_stripped):
                missing_symbols.append(f"{C403_AOT_HEADER_REL}:{sym}")
        hdr_syms.update(
            re.findall(
                r"\b(?:Sm75Status|int32_t|uint32_t|int|void|size_t)\s+(sm75_[a-zA-Z0-9_]+|gdn_[a-zA-Z0-9_]+)\s*\(",
                hdr_stripped,
            )
        )

    carveout_re_fmt = (
        r"cudaFuncSetAttribute\s*\(\s*{fn}\s*,\s*"
        r"cudaFuncAttributePreferredSharedMemoryCarveout\s*,\s*100\s*\)"
    )
    extern_c_def_re = re.compile(
        r'\bextern\s+"C"\s+(?:Sm75Status|int32_t|uint32_t|int|void|size_t)\s+([a-zA-Z0-9_]+)\s*\('
    )

    for rel_cu in BETA10_CONTRACT_CU_FILES:
        if rel_cu in cu_loc_allowlist:
            wiring_errors.append(f"{rel_cu} must not be allowlisted in LEGACY_CU_LOC_ALLOWLIST")
        cu_path = rt_root / rel_cu
        if not cu_path.is_file():
            missing_files.append(rel_cu)
            continue
        data = cu_path.read_bytes()
        loc = len(data.splitlines())
        if b"\r" in data:
            cr_violations.append(rel_cu)
        if loc > max_cu_loc:
            loc_violations.append(f"{rel_cu}={loc}>{max_cu_loc}")
        stripped = _strip_c_comments(data.decode("utf-8", errors="replace"))
        for bad_arch in sorted(set(NON_SM75_ARCH_RE.findall(stripped))):
            arch_violations.append(f"{rel_cu}: forbidden arch token {bad_arch}")
        for m in CUDA_ARCH_MACRO_CMP_RE.finditer(stripped):
            if m.group(1) != "750":
                arch_violations.append(f"{rel_cu}: non-SM75 __CUDA_ARCH__ check {m.group(0)}")
        for sym in BETA10_HEADSPLIT_CU_SPECS.get(rel_cu, ()):
            if not re.search(rf'\bextern\s+"C"\s+Sm75Status\s+{re.escape(sym)}\s*\(', stripped):
                missing_symbols.append(f"{rel_cu}:{sym}")
        if hdr_syms:
            for m in extern_c_def_re.finditer(stripped):
                exported = m.group(1)
                if exported not in hdr_syms:
                    extern_c_leaks.append(f"{rel_cu}:{exported}")

        if rel_cu == BETA10_BQ4_CU_REL:
            for kname in (
                r"qsa_plan_direct_bq4_dcp2_kernel",
                r"qsa_flash_bq4_g8_bn32_ptx_kernel\s*<\s*false\s*>",
                r"qsa_flash_bq4_g8_bn32_ptx_kernel\s*<\s*true\s*>",
            ):
                if not re.search(carveout_re_fmt.format(fn=kname), stripped):
                    contract_errors.append(
                        f"{rel_cu}: missing PreferredSharedMemoryCarveout=100 for {kname}"
                    )
        elif rel_cu == BETA10_BQ2_CU_REL:
            for kname in (
                r"qsa_flash_bq2_g8_bn32_ptx_kernel\s*<\s*false\s*>",
                r"qsa_flash_bq2_g8_bn32_ptx_kernel\s*<\s*true\s*>",
            ):
                if not re.search(carveout_re_fmt.format(fn=kname), stripped):
                    contract_errors.append(
                        f"{rel_cu}: missing PreferredSharedMemoryCarveout=100 for {kname}"
                    )
        elif rel_cu == BETA10_REV32K_CU_REL:
            stage1b_body = _extract_brace_block(
                stripped,
                re.compile(r"\bvoid\s+qsa_rev32k_stage1b_select_kernel\s*\("),
            )
            if stage1b_body is None:
                contract_errors.append(f"{rel_cu}: missing qsa_rev32k_stage1b_select_kernel definition")
            else:
                if "select_topk512_hist11_smem(" not in stage1b_body:
                    contract_errors.append(
                        f"{rel_cu}: Stage 1b must call shared select_topk512_hist11_smem"
                    )
                if re.search(r"\bfor\s*\([^;]*;\s*[a-zA-Z_]\w*\s*<\s*25\b", stage1b_body):
                    contract_errors.append(
                        f"{rel_cu}: Stage 1b regressed to 25-pass global midpoint loop"
                    )

    build_path = rt_root / C403_BUILD_AOT_REL
    if not build_path.is_file():
        missing_files.append(C403_BUILD_AOT_REL)
    else:
        build_data = build_path.read_bytes()
        if b"\r" in build_data:
            cr_violations.append(C403_BUILD_AOT_REL)
        try:
            tree = ast.parse(build_data.decode("utf-8", errors="replace"), filename=str(build_path))
        except SyntaxError as exc:
            wiring_errors.append(f"{C403_BUILD_AOT_REL}: syntax error: {exc}")
            tree = None
        if tree is not None:
            sources = _extract_py_string_set(tree, "SOURCES")
            strict_sources = _extract_py_string_set(tree, "STRICT_IEEE_SOURCES")
            if sources is None or strict_sources is None:
                wiring_errors.append(f"{C403_BUILD_AOT_REL}: missing SOURCES or STRICT_IEEE_SOURCES")
            else:
                missing_strict = sorted(sources - strict_sources)
                if missing_strict:
                    wiring_errors.append(
                        f"{C403_BUILD_AOT_REL}: STRICT_IEEE_SOURCES missing {', '.join(missing_strict)}"
                    )
                for rel_cu in BETA10_CONTRACT_CU_FILES:
                    cu_name = Path(rel_cu).name
                    if cu_name not in sources:
                        wiring_errors.append(f"{C403_BUILD_AOT_REL}: SOURCES missing {cu_name}")
                    if cu_name not in strict_sources:
                        wiring_errors.append(f"{C403_BUILD_AOT_REL}: STRICT_IEEE_SOURCES missing {cu_name}")

    loader_path = rt_root / C403_LOADER_RS_REL
    if not loader_path.is_file():
        missing_files.append(C403_LOADER_RS_REL)
    else:
        loader_data = loader_path.read_bytes()
        if b"\r" in loader_data:
            cr_violations.append(C403_LOADER_RS_REL)
        loader_stripped = _strip_rust_comments(loader_data.decode("utf-8", errors="replace"))
        for sym in BETA10_REQUIRED_CABI_SYMBOLS:
            if f'b"{sym}\\0"' not in loader_stripped:
                missing_symbols.append(f"{C403_LOADER_RS_REL}:{sym}")
        for helper in ("fn has_qsa_flash_bq4_headsplit(", "fn has_qsa_flash_bq2_headsplit("):
            if helper not in loader_stripped:
                wiring_errors.append(f"{C403_LOADER_RS_REL}: missing helper {helper}")

    df_path = rt_root / BETA10_DOCKERFILE_REL
    if not df_path.is_file():
        missing_files.append(BETA10_DOCKERFILE_REL)
    else:
        df_data = df_path.read_bytes()
        if b"\r" in df_data:
            cr_violations.append(BETA10_DOCKERFILE_REL)
        df_text = df_data.decode("utf-8", errors="replace")
        if "NODE_COMPILE_CACHE=/opt/sm75-workbench/node-compile-cache" not in df_text:
            contract_errors.append(
                f"{BETA10_DOCKERFILE_REL}: missing NODE_COMPILE_CACHE=/opt/sm75-workbench/node-compile-cache"
            )
        if "NODE_COMPILE_CACHE_READONLY=1" not in df_text:
            contract_errors.append(f"{BETA10_DOCKERFILE_REL}: missing NODE_COMPILE_CACHE_READONLY=1")
        if "v0.2.2-beta9" in df_text or "0.2.2-beta.9" in df_text:
            contract_errors.append(f"{BETA10_DOCKERFILE_REL}: stale v0.2.2-beta9 / 0.2.2-beta.9 reference")

    hb_path = rt_root / BETA10_HOST_BROKER_REL
    if not hb_path.is_file():
        missing_files.append(BETA10_HOST_BROKER_REL)
    else:
        hb_data = hb_path.read_bytes()
        if b"\r" in hb_data:
            cr_violations.append(BETA10_HOST_BROKER_REL)
        hb_text = _strip_c_comments(hb_data.decode("utf-8", errors="replace"))
        m_proto = re.search(r"\bbrokerProtocolVersion\s*=\s*(\d+)", hb_text)
        if not m_proto or int(m_proto.group(1)) < 2:
            contract_errors.append(f"{BETA10_HOST_BROKER_REL}: brokerProtocolVersion must be >= 2")
        if '"protocolVersion"' not in hb_text:
            contract_errors.append(f"{BETA10_HOST_BROKER_REL}: missing protocolVersion JSON field")
        read_loops = [
            blk
            for m in re.finditer(r"\bw\.read\s*\(\s*func\s*\(", hb_text)
            if (blk := _extract_brace_block_from(hb_text, m.end())) is not None
        ]
        if not read_loops:
            contract_errors.append(f"{BETA10_HOST_BROKER_REL}: missing w.read loop")
        else:
            cmd_loops = [blk for blk in read_loops if "commands <-" in blk]
            target_loop = cmd_loops[0] if cmd_loops else read_loops[-1]
            cmd_idx = target_loop.find("commands <-")
            for cmd_name in ("ping", "pstate-status"):
                m_case = re.search(rf'case\s+"{re.escape(cmd_name)}"\s*:', target_loop)
                if not m_case:
                    contract_errors.append(
                        f"{BETA10_HOST_BROKER_REL}: missing non-blocking case \"{cmd_name}\" in read loop"
                    )
                elif cmd_idx != -1 and m_case.start() > cmd_idx:
                    contract_errors.append(
                        f"{BETA10_HOST_BROKER_REL}: case \"{cmd_name}\" must run before blocking commands queue"
                    )

    err_parts: list[str] = []
    if missing_files:
        err_parts.append(f"missing file(s): {', '.join(missing_files)}")
    if cr_violations:
        err_parts.append(f"CR byte(s) in: {', '.join(cr_violations)}")
    if loc_violations:
        err_parts.append(f"LOC exceeded: {', '.join(loc_violations)}")
    if arch_violations:
        err_parts.append(f"non-sm_75 arch issue(s): {'; '.join(arch_violations[:4])}")
    if missing_symbols:
        err_parts.append(f"missing C-ABI symbol(s): {', '.join(missing_symbols[:6])}")
    if extern_c_leaks:
        err_parts.append(f"extern \"C\" leak(s) outside sm75_aot.h: {', '.join(extern_c_leaks[:6])}")
    if wiring_errors:
        err_parts.append(f"wiring error(s): {'; '.join(wiring_errors[:4])}")
    if contract_errors:
        err_parts.append(f"contract error(s): {'; '.join(contract_errors[:6])}")

    passed = not err_parts
    return {
        "passed": passed,
        "rt_root": str(rt_root),
        "checked_symbols": list(BETA10_REQUIRED_CABI_SYMBOLS),
        "missing_files": missing_files,
        "cr_violations": cr_violations,
        "loc_violations": loc_violations,
        "arch_violations": arch_violations,
        "missing_symbols": missing_symbols,
        "extern_c_leaks": extern_c_leaks,
        "wiring_errors": wiring_errors,
        "contract_errors": contract_errors,
        "error": None if passed else "v0.2.2-beta10 contract violations: " + " | ".join(err_parts),
    }


def check_beta11_contracts(
    rt_root: Path,
    *,
    max_cu_loc: int = MAX_NEW_CU_LOC,
    cu_loc_allowlist: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Verify v0.2.2-beta11 static PR #797 Full INT8 Turbo contracts:
      1. All 3 new .cu files + hc_prefill_imma_sm75.cu exist, pure LF, <= 1500 LOC, sm_75-only,
         and export no undeclared extern "C" symbols outside sm75_aot.h.
      2. All 3 new .cu files + hc_prefill_imma_sm75.cu are registered in BOTH SOURCES and
         STRICT_IEEE_SOURCES in csrc/build_aot.py.
      3. All 11 new additive C-ABI v1 symbols exist in csrc/include/sm75_aot.h, their .cu
         implementations, and crates/sm75-aot-sys/src/loader.rs.
      4. SM75_AOT_ABI_VERSION == 1 (sm75_aot.h & types.rs), PROMETHEUS_METRIC_GROUP_COUNT == 54
         (metrics.rs), SCHEMA_HASH matches beta11 (tuning.rs), and Carveout=100 is wired in
         hc_prefill_imma_sm75.cu & qsa_indexer_rev32k_int8_sm75.cu.
    """
    if cu_loc_allowlist is None:
        cu_loc_allowlist = LEGACY_CU_LOC_ALLOWLIST

    missing_files: list[str] = []
    cr_violations: list[str] = []
    loc_violations: list[str] = []
    arch_violations: list[str] = []
    missing_symbols: list[str] = []
    extern_c_leaks: list[str] = []
    wiring_errors: list[str] = []
    contract_errors: list[str] = []

    hdr_syms: set[str] = set()
    hdr_path = rt_root / C403_AOT_HEADER_REL
    if not hdr_path.is_file():
        missing_files.append(C403_AOT_HEADER_REL)
    else:
        hdr_data = hdr_path.read_bytes()
        if b"\r" in hdr_data:
            cr_violations.append(C403_AOT_HEADER_REL)
        hdr_stripped = _strip_c_comments(hdr_data.decode("utf-8", errors="replace"))
        if not re.search(r"#\s*define\s+SM75_AOT_ABI_VERSION\s+1\b", hdr_stripped):
            contract_errors.append(f"{C403_AOT_HEADER_REL}: SM75_AOT_ABI_VERSION must remain 1")
        for sym in BETA11_REQUIRED_CABI_SYMBOLS:
            if not re.search(rf"\bSm75Status\s+{re.escape(sym)}\s*\(", hdr_stripped):
                missing_symbols.append(f"{C403_AOT_HEADER_REL}:{sym}")
        hdr_syms.update(
            re.findall(
                r"\b(?:Sm75Status|int32_t|uint32_t|int|void|size_t)\s+(sm75_[a-zA-Z0-9_]+|gdn_[a-zA-Z0-9_]+)\s*\(",
                hdr_stripped,
            )
        )

    extern_c_def_re = re.compile(
        r'\bextern\s+"C"\s+(?:Sm75Status|int32_t|uint32_t|int|void|size_t)\s+([a-zA-Z0-9_]+)\s*\('
    )
    carveout_any_re = re.compile(
        r"cudaFuncSetAttribute\s*\([^,]+,\s*cudaFuncAttributePreferredSharedMemoryCarveout\s*,\s*100\s*\)"
    )

    for rel_cu, syms in BETA11_CU_SPECS.items():
        if rel_cu in cu_loc_allowlist:
            wiring_errors.append(f"{rel_cu} must not be allowlisted in LEGACY_CU_LOC_ALLOWLIST")
        cu_path = rt_root / rel_cu
        if not cu_path.is_file():
            missing_files.append(rel_cu)
            continue
        data = cu_path.read_bytes()
        loc = len(data.splitlines())
        if b"\r" in data:
            cr_violations.append(rel_cu)
        if loc > max_cu_loc:
            loc_violations.append(f"{rel_cu}={loc}>{max_cu_loc}")
        stripped = _strip_c_comments(data.decode("utf-8", errors="replace"))
        for bad_arch in sorted(set(NON_SM75_ARCH_RE.findall(stripped))):
            arch_violations.append(f"{rel_cu}: forbidden arch token {bad_arch}")
        for m in CUDA_ARCH_MACRO_CMP_RE.finditer(stripped):
            if m.group(1) != "750":
                arch_violations.append(f"{rel_cu}: non-SM75 __CUDA_ARCH__ check {m.group(0)}")
        for sym in syms:
            if not re.search(rf'\bextern\s+"C"\s+Sm75Status\s+{re.escape(sym)}\s*\(', stripped):
                missing_symbols.append(f"{rel_cu}:{sym}")
        if hdr_syms:
            for m in extern_c_def_re.finditer(stripped):
                exported = m.group(1)
                if exported not in hdr_syms:
                    extern_c_leaks.append(f"{rel_cu}:{exported}")
        if rel_cu in (BETA11_HC_IMMA_CU_REL, BETA11_QSA_REV32K_INT8_CU_REL):
            if not carveout_any_re.search(stripped):
                contract_errors.append(f"{rel_cu}: missing PreferredSharedMemoryCarveout=100")

    build_path = rt_root / C403_BUILD_AOT_REL
    if not build_path.is_file():
        missing_files.append(C403_BUILD_AOT_REL)
    else:
        build_data = build_path.read_bytes()
        if b"\r" in build_data:
            cr_violations.append(C403_BUILD_AOT_REL)
        try:
            tree = ast.parse(build_data.decode("utf-8", errors="replace"), filename=str(build_path))
        except SyntaxError as exc:
            wiring_errors.append(f"{C403_BUILD_AOT_REL}: syntax error: {exc}")
            tree = None
        if tree is not None:
            sources = _extract_py_string_set(tree, "SOURCES")
            strict_sources = _extract_py_string_set(tree, "STRICT_IEEE_SOURCES")
            if sources is None or strict_sources is None:
                wiring_errors.append(f"{C403_BUILD_AOT_REL}: missing SOURCES or STRICT_IEEE_SOURCES")
            else:
                for rel_cu in BETA11_CU_SPECS:
                    cu_name = Path(rel_cu).name
                    if cu_name not in sources:
                        wiring_errors.append(f"{C403_BUILD_AOT_REL}: SOURCES missing {cu_name}")
                    if cu_name not in strict_sources:
                        wiring_errors.append(f"{C403_BUILD_AOT_REL}: STRICT_IEEE_SOURCES missing {cu_name}")

    loader_path = rt_root / C403_LOADER_RS_REL
    if not loader_path.is_file():
        missing_files.append(C403_LOADER_RS_REL)
    else:
        loader_data = loader_path.read_bytes()
        if b"\r" in loader_data:
            cr_violations.append(C403_LOADER_RS_REL)
        loader_stripped = _strip_rust_comments(loader_data.decode("utf-8", errors="replace"))
        for sym in BETA11_REQUIRED_CABI_SYMBOLS:
            if f'b"{sym}\\0"' not in loader_stripped:
                missing_symbols.append(f"{C403_LOADER_RS_REL}:{sym}")
        for helper in (
            "fn has_p2p_int8_ar_all(",
            "fn has_qsa_int8_indexer_all(",
            "fn has_hc_stage2a_down_imma_silu_sm75(",
        ):
            if helper not in loader_stripped:
                wiring_errors.append(f"{C403_LOADER_RS_REL}: missing helper {helper}")

    types_path = rt_root / BETA11_TYPES_RS_REL
    if not types_path.is_file():
        missing_files.append(BETA11_TYPES_RS_REL)
    else:
        types_data = types_path.read_bytes()
        if b"\r" in types_data:
            cr_violations.append(BETA11_TYPES_RS_REL)
        types_text = _strip_rust_comments(types_data.decode("utf-8", errors="replace"))
        if not re.search(r"pub\s+const\s+SM75_AOT_ABI_VERSION\s*:\s*i32\s*=\s*1\s*;", types_text):
            contract_errors.append(f"{BETA11_TYPES_RS_REL}: SM75_AOT_ABI_VERSION must remain 1")

    metrics_path = rt_root / BETA11_METRICS_RS_REL
    if not metrics_path.is_file():
        missing_files.append(BETA11_METRICS_RS_REL)
    else:
        metrics_data = metrics_path.read_bytes()
        if b"\r" in metrics_data:
            cr_violations.append(BETA11_METRICS_RS_REL)
        metrics_text = _strip_rust_comments(metrics_data.decode("utf-8", errors="replace"))
        if not re.search(
            r"pub\s+const\s+PROMETHEUS_METRIC_GROUP_COUNT\s*:\s*usize\s*=\s*54\s*;",
            metrics_text,
        ):
            contract_errors.append(
                f"{BETA11_METRICS_RS_REL}: PROMETHEUS_METRIC_GROUP_COUNT must remain 54"
            )

    tuning_path = rt_root / BETA11_TUNING_RS_REL
    if not tuning_path.is_file():
        missing_files.append(BETA11_TUNING_RS_REL)
    else:
        tuning_data = tuning_path.read_bytes()
        if b"\r" in tuning_data:
            cr_violations.append(BETA11_TUNING_RS_REL)
        tuning_text = _strip_rust_comments(tuning_data.decode("utf-8", errors="replace"))
        if f'"{BETA11_EXPECTED_SCHEMA_HASH}"' not in tuning_text:
            contract_errors.append(
                f"{BETA11_TUNING_RS_REL}: missing SCHEMA_HASH={BETA11_EXPECTED_SCHEMA_HASH}"
            )

    err_parts: list[str] = []
    if missing_files:
        err_parts.append(f"missing file(s): {', '.join(missing_files)}")
    if cr_violations:
        err_parts.append(f"CR byte(s) in: {', '.join(cr_violations)}")
    if loc_violations:
        err_parts.append(f"LOC exceeded: {', '.join(loc_violations)}")
    if arch_violations:
        err_parts.append(f"non-sm_75 arch issue(s): {'; '.join(arch_violations[:4])}")
    if missing_symbols:
        err_parts.append(f"missing C-ABI symbol(s): {', '.join(missing_symbols[:6])}")
    if extern_c_leaks:
        err_parts.append(f"extern \"C\" leak(s) outside sm75_aot.h: {', '.join(extern_c_leaks[:6])}")
    if wiring_errors:
        err_parts.append(f"wiring error(s): {'; '.join(wiring_errors[:4])}")
    if contract_errors:
        err_parts.append(f"contract error(s): {'; '.join(contract_errors[:6])}")

    passed = not err_parts
    return {
        "passed": passed,
        "rt_root": str(rt_root),
        "checked_symbols": list(BETA11_REQUIRED_CABI_SYMBOLS),
        "missing_files": missing_files,
        "cr_violations": cr_violations,
        "loc_violations": loc_violations,
        "arch_violations": arch_violations,
        "missing_symbols": missing_symbols,
        "extern_c_leaks": extern_c_leaks,
        "wiring_errors": wiring_errors,
        "contract_errors": contract_errors,
        "error": None if passed else "v0.2.2-beta11 contract violations: " + " | ".join(err_parts),
    }


def _py_ast_has_adjacent_string_pair(tree: ast.AST, first: str, second: str) -> bool:
    """Return True if any list/tuple literal in the Python AST contains adjacent strings (first, second)."""
    for node in ast.walk(tree):
        if isinstance(node, (ast.List, ast.Tuple)):
            elts = node.elts
            for idx in range(len(elts) - 1):
                a, b = elts[idx], elts[idx + 1]
                if (
                    isinstance(a, ast.Constant)
                    and isinstance(b, ast.Constant)
                    and a.value == first
                    and b.value == second
                ):
                    return True
    return False


def check_beta12_contracts(rt_root: Path) -> dict[str, Any]:
    """Verify v0.2.2-beta12 static architecture & reliability contracts:
      1. SM75_AOT_ABI_VERSION == 1 (sm75_aot.h & types.rs) and PROMETHEUS_METRIC_GROUP_COUNT == 54 (metrics.rs).
      2. csrc/build_aot.py (and csrc/codegen_humming_aot.py) links with `nvcc -cudart shared`.
      3. crates/sm75-loader/src/cache.rs defines SM75PACK_CACHE_KEY_V3 content-only cache key.
      4. crates/sm75-scheduler/src/scheduler.rs `snap_prefill_chunk_for_ssd` has NO mid-prefill
         `ssd_interval` / `next_grid` chunk clamp.
      5. crates/sm75-core/src/metrics.rs & crates/sm75-server/src/routes.rs wire real
         `enable_prefix_caching` (no hardcoded `enable_prefix_caching="True"`).
      6. Pure LF (CR=0) and zero private LAN IP / host path leaks across beta12 contract files.
    """
    missing_files: list[str] = []
    cr_violations: list[str] = []
    host_leak_violations: list[str] = []
    contract_errors: list[str] = []

    def read_checked(rel: str, *, check_host_leaks: bool = True) -> str | None:
        path = rt_root / rel
        if not path.is_file():
            missing_files.append(rel)
            return None
        raw = path.read_bytes()
        if b"\r" in raw:
            cr_violations.append(rel)
        text = raw.decode("utf-8", errors="replace")
        if check_host_leaks and rel != BETA12_TIER0_GATE_REL:
            for m in BETA12_FORBIDDEN_HOST_LEAK_RE.finditer(text):
                line_no = text.count("\n", 0, m.start()) + 1
                host_leak_violations.append(f"{rel}:{line_no} ({m.group(0)})")
        return text

    # 1. SM75_AOT_ABI_VERSION == 1
    hdr_text = read_checked(C403_AOT_HEADER_REL)
    if hdr_text is not None:
        if not re.search(r"#\s*define\s+SM75_AOT_ABI_VERSION\s+1\b", _strip_c_comments(hdr_text)):
            contract_errors.append(f"{C403_AOT_HEADER_REL}: SM75_AOT_ABI_VERSION must remain 1")

    types_text = read_checked(BETA11_TYPES_RS_REL)
    if types_text is not None:
        if not re.search(
            r"pub\s+const\s+SM75_AOT_ABI_VERSION\s*:\s*i32\s*=\s*1\s*;",
            _strip_rust_comments(types_text),
        ):
            contract_errors.append(f"{BETA11_TYPES_RS_REL}: SM75_AOT_ABI_VERSION must remain 1")

    # 2. PROMETHEUS_METRIC_GROUP_COUNT == 54 + truthful enable_prefix_caching
    metrics_text = read_checked(BETA11_METRICS_RS_REL)
    if metrics_text is not None:
        m_stripped = _strip_rust_comments(metrics_text)
        if not re.search(
            r"pub\s+const\s+PROMETHEUS_METRIC_GROUP_COUNT\s*:\s*usize\s*=\s*54\s*;",
            m_stripped,
        ):
            contract_errors.append(
                f"{BETA11_METRICS_RS_REL}: PROMETHEUS_METRIC_GROUP_COUNT must remain 54"
            )
        if "ctx.enable_prefix_caching" not in m_stripped:
            contract_errors.append(
                f"{BETA11_METRICS_RS_REL}: vllm:cache_config_info must wire ctx.enable_prefix_caching"
            )
        if 'enable_prefix_caching=\\"True\\"' in m_stripped:
            contract_errors.append(
                f"{BETA11_METRICS_RS_REL}: hardcoded enable_prefix_caching=\"True\" detected"
            )

    routes_text = read_checked(BETA12_SERVER_ROUTES_RS_REL)
    if routes_text is not None:
        r_stripped = _strip_rust_comments(routes_text)
        if "ctx.enable_prefix_caching" not in r_stripped:
            contract_errors.append(
                f"{BETA12_SERVER_ROUTES_RS_REL}: build_metrics_render_context must set ctx.enable_prefix_caching"
            )
        if re.search(r"\bctx\.enable_prefix_caching\s*=\s*true\s*;", r_stripped):
            contract_errors.append(
                f"{BETA12_SERVER_ROUTES_RS_REL}: ctx.enable_prefix_caching must not be hardcoded true"
            )

    # 3. `-cudart shared` in csrc/build_aot.py (and optional csrc/codegen_humming_aot.py)
    for py_rel, required in (
        (C403_BUILD_AOT_REL, True),
        (BETA12_HUMMING_CODEGEN_REL, False),
    ):
        py_path = rt_root / py_rel
        if not py_path.is_file():
            if required:
                missing_files.append(py_rel)
            continue
        py_text = read_checked(py_rel)
        if py_text is not None:
            try:
                tree = ast.parse(py_text, filename=str(py_path))
            except SyntaxError as exc:
                contract_errors.append(f"{py_rel}: syntax error: {exc}")
                tree = None
            if tree is not None and not _py_ast_has_adjacent_string_pair(tree, "-cudart", "shared"):
                contract_errors.append(
                    f"{py_rel}: nvcc --shared link command missing \"-cudart\", \"shared\""
                )

    # 4. SM75PACK_CACHE_KEY_V3 in crates/sm75-loader/src/cache.rs
    cache_text = read_checked(BETA12_LOADER_CACHE_RS_REL)
    if cache_text is not None:
        c_stripped = _strip_rust_comments(cache_text)
        if "SM75PACK_CACHE_KEY_V3" not in c_stripped:
            contract_errors.append(
                f"{BETA12_LOADER_CACHE_RS_REL}: missing SM75PACK_CACHE_KEY_V3 cache key domain"
            )

    # 5. scheduler.rs `snap_prefill_chunk_for_ssd` has NO mid-prefill SSD interval chunk clamp
    sched_text = read_checked(BETA12_SCHEDULER_RS_REL)
    if sched_text is not None:
        s_stripped = _strip_rust_comments(sched_text)
        snap_body = _extract_brace_block(
            s_stripped,
            re.compile(r"\bfn\s+snap_prefill_chunk_for_ssd\s*\("),
        )
        if snap_body is None:
            contract_errors.append(
                f"{BETA12_SCHEDULER_RS_REL}: missing fn snap_prefill_chunk_for_ssd definition"
            )
        else:
            for forbidden_clamp_re, desc in (
                (r"\bnext_grid\b", "next_grid mid-prefill SSD interval clamp"),
                (r"\bssd_interval_aligned\b", "ssd_interval_aligned mid-prefill chunk clamp"),
                (r"\bssd_interval\s*(?:>|>=|!=)\s*0\b", "active ssd_interval clamp branch"),
            ):
                if re.search(forbidden_clamp_re, snap_body):
                    contract_errors.append(
                        f"{BETA12_SCHEDULER_RS_REL}: snap_prefill_chunk_for_ssd regressed with {desc}"
                    )

    # 6. tier0_gate.py LF hygiene (when present under rt_root)
    gate_path = rt_root / BETA12_TIER0_GATE_REL
    if gate_path.is_file() and b"\r" in gate_path.read_bytes():
        cr_violations.append(BETA12_TIER0_GATE_REL)

    err_parts: list[str] = []
    if missing_files:
        err_parts.append(f"missing file(s): {', '.join(missing_files)}")
    if cr_violations:
        err_parts.append(f"CR byte(s) in: {', '.join(cr_violations)}")
    if host_leak_violations:
        err_parts.append(f"private LAN IP/host path leak(s): {', '.join(host_leak_violations[:4])}")
    if contract_errors:
        err_parts.append(f"contract error(s): {'; '.join(contract_errors[:6])}")

    passed = not err_parts
    return {
        "passed": passed,
        "rt_root": str(rt_root),
        "missing_files": missing_files,
        "cr_violations": cr_violations,
        "host_leak_violations": host_leak_violations,
        "contract_errors": contract_errors,
        "error": None if passed else "v0.2.2-beta12 contract violations: " + " | ".join(err_parts),
    }


def _strip_rust_comments(text: str) -> str:
    """Replace Rust line/nested-block comments with spaces, preserving newlines and literals."""
    out: list[str] = []
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        # Line comment
        if ch == "/" and i + 1 < n and text[i + 1] == "/":
            i += 2
            while i < n and text[i] != "\n":
                i += 1
            continue
        # Nested block comment
        if ch == "/" and i + 1 < n and text[i + 1] == "*":
            depth = 1
            i += 2
            while i < n and depth > 0:
                if text[i] == "/" and i + 1 < n and text[i + 1] == "*":
                    depth += 1
                    i += 2
                elif text[i] == "*" and i + 1 < n and text[i + 1] == "/":
                    depth -= 1
                    i += 2
                else:
                    if text[i] == "\n":
                        out.append("\n")
                    i += 1
            out.append(" ")
            continue
        # Raw string literal: r#"..."# / br#"..."# / cr#"..."#
        if ch == "r" and (i == 0 or not (text[i - 1].isalnum() or text[i - 1] == "_") or (
            i >= 1 and text[i - 1] in ("b", "c") and (i == 1 or not (text[i - 2].isalnum() or text[i - 2] == "_"))
        )):
            j = i + 1
            while j < n and text[j] == "#":
                j += 1
            if j < n and text[j] == '"':
                hashes = j - (i + 1)
                closing = '"' + ("#" * hashes)
                end_idx = text.find(closing, j + 1)
                if end_idx != -1:
                    out.append(text[i : end_idx + len(closing)])
                    i = end_idx + len(closing)
                    continue
        # Normal string literal
        if ch == '"':
            start = i
            i += 1
            while i < n:
                if text[i] == "\\" and i + 1 < n:
                    i += 2
                elif text[i] == '"':
                    i += 1
                    break
                else:
                    i += 1
            out.append(text[start:i])
            continue
        # Char literal (avoid confusing lifetimes like `'a`)
        if ch == "'":
            if i + 2 < n and text[i + 1] != "\\" and text[i + 2] == "'":
                out.append(text[i : i + 3])
                i += 3
                continue
            if i + 3 < n and text[i + 1] == "\\" and text[i + 3] == "'":
                out.append(text[i : i + 4])
                i += 4
                continue
            if i + 1 < n and text[i + 1] == "\\":
                end_q = text.find("'", i + 2, min(n, i + 16))
                if end_q != -1 and "\n" not in text[i + 2 : end_q]:
                    out.append(text[i : end_q + 1])
                    i = end_q + 1
                    continue
        out.append(ch)
        i += 1
    return "".join(out)


def check_source_hygiene(
    rt_root: Path,
    *,
    max_cu_loc: int = MAX_NEW_CU_LOC,
    cu_loc_allowlist: dict[str, int] | None = None,
    allowed_extern_c_crates: frozenset[str] = ALLOWED_EXTERN_C_CRATES,
) -> dict[str, Any]:
    """Verify CRLF=0, __pycache__=0, .cu LOC ratchet, and FFI boundary extern "C" hygiene."""
    if cu_loc_allowlist is None:
        cu_loc_allowlist = LEGACY_CU_LOC_ALLOWLIST

    if not rt_root.is_dir():
        return {
            "passed": False,
            "rt_root": str(rt_root),
            "error": f"rt root directory not found: {rt_root}",
            "pycache_dirs": [],
            "pyc_files": [],
            "crlf_files": [],
            "cu_loc_violations": [],
            "cu_loc_ratchet_shrink_candidates": [],
            "extern_c_violations": [],
        }

    pycache_dirs: list[str] = []
    pyc_files: list[str] = []
    crlf_files: list[dict[str, Any]] = []
    cr_files: list[str] = []
    forbidden_files: list[str] = []
    cu_loc_violations: list[dict[str, Any]] = []
    cu_loc_shrink_candidates: list[dict[str, Any]] = []
    extern_c_violations: list[dict[str, Any]] = []
    scanned_files = 0
    scanned_cu_files = 0
    scanned_rust_files = 0

    for rel_forbidden in FORBIDDEN_REMOVED_FILES:
        if (rt_root / rel_forbidden).exists():
            forbidden_files.append(rel_forbidden)

    for dirpath, dirnames, filenames in os.walk(rt_root):
        cur = Path(dirpath)
        # Detect __pycache__ before pruning
        for d in list(dirnames):
            if d == "__pycache__":
                pycache_dirs.append(str((cur / d).relative_to(rt_root).as_posix()))
                dirnames.remove(d)
            elif d in HYGIENE_SKIP_DIRS:
                dirnames.remove(d)

        for fname in filenames:
            fpath = cur / fname
            rel_path = fpath.relative_to(rt_root)
            rel = rel_path.as_posix()
            if fname.endswith((".pyc", ".pyo")):
                pyc_files.append(rel)
                continue
            if fpath.suffix.lower() in BINARY_SUFFIXES:
                continue
            try:
                data = fpath.read_bytes()
            except OSError:
                continue
            # Skip binary blobs containing NUL bytes
            if b"\x00" in data[:8192]:
                continue
            scanned_files += 1
            crlf_count = data.count(b"\r\n")
            if crlf_count > 0:
                crlf_files.append({"file": rel, "crlf_lines": crlf_count})
            if rel.startswith(STRICT_CR_ZERO_PREFIXES) and b"\r" in data:
                cr_files.append(rel)

            # Ratchet check 1: `.cu` LOC limit (new files <= max_cu_loc, legacy files shrink-only)
            if fpath.suffix.lower() == ".cu":
                scanned_cu_files += 1
                loc = len(data.splitlines())
                if rel in cu_loc_allowlist:
                    limit = cu_loc_allowlist[rel]
                    if loc > limit:
                        cu_loc_violations.append({
                            "file": rel,
                            "loc": loc,
                            "limit": limit,
                            "kind": "legacy_ratchet_exceeded",
                        })
                    elif loc < limit:
                        cu_loc_shrink_candidates.append({
                            "file": rel,
                            "loc": loc,
                            "allowlist_limit": limit,
                        })
                elif loc > max_cu_loc:
                    cu_loc_violations.append({
                        "file": rel,
                        "loc": loc,
                        "limit": max_cu_loc,
                        "kind": "new_over_limit",
                    })

            # Ratchet check 2: zero bare `extern "C"` outside FFI boundary crates
            parts = rel_path.parts
            if (
                fpath.suffix.lower() == ".rs"
                and len(parts) >= 3
                and parts[0] == "crates"
            ):
                crate_name = parts[1]
                scanned_rust_files += 1
                if crate_name not in allowed_extern_c_crates:
                    raw_text = data.decode("utf-8", errors="replace")
                    stripped = _strip_rust_comments(raw_text)
                    raw_lines = raw_text.splitlines()
                    for m in EXTERN_C_RE.finditer(stripped):
                        line_no = stripped.count("\n", 0, m.start()) + 1
                        snippet = raw_lines[line_no - 1].strip()[:140] if line_no <= len(raw_lines) else m.group(0)
                        extern_c_violations.append({
                            "file": rel,
                            "crate": crate_name,
                            "line": line_no,
                            "snippet": snippet,
                        })

    passed = (
        not pycache_dirs
        and not pyc_files
        and not crlf_files
        and not cr_files
        and not forbidden_files
        and not cu_loc_violations
        and not extern_c_violations
    )
    err_parts = []
    if pycache_dirs:
        err_parts.append(f"{len(pycache_dirs)} __pycache__ dir(s)")
    if pyc_files:
        err_parts.append(f"{len(pyc_files)} .pyc/.pyo file(s)")
    if crlf_files:
        err_parts.append(f"{len(crlf_files)} CRLF file(s)")
    if cr_files:
        err_parts.append(f"{len(cr_files)} CR byte file(s) in console/web-ui")
    if forbidden_files:
        err_parts.append(f"{len(forbidden_files)} forbidden file(s) ({', '.join(forbidden_files)})")
    if cu_loc_violations:
        sample = ", ".join(f"{v['file']}={v['loc']}>{v['limit']}" for v in cu_loc_violations[:3])
        err_parts.append(f"{len(cu_loc_violations)} .cu LOC violation(s) ({sample})")
    if extern_c_violations:
        sample = ", ".join(f"{v['file']}:{v['line']}" for v in extern_c_violations[:3])
        err_parts.append(f"{len(extern_c_violations)} non-boundary extern \"C\" leak(s) ({sample})")
    return {
        "passed": passed,
        "rt_root": str(rt_root),
        "scanned_text_files": scanned_files,
        "scanned_cu_files": scanned_cu_files,
        "scanned_rust_files": scanned_rust_files,
        "max_cu_loc": max_cu_loc,
        "allowed_extern_c_crates": sorted(allowed_extern_c_crates),
        "pycache_dirs": sorted(pycache_dirs),
        "pyc_files": sorted(pyc_files),
        "crlf_files": sorted(crlf_files, key=lambda x: x["file"]),
        "cr_files": sorted(cr_files),
        "forbidden_files": sorted(forbidden_files),
        "cu_loc_violations": sorted(cu_loc_violations, key=lambda x: x["file"]),
        "cu_loc_ratchet_shrink_candidates": sorted(cu_loc_shrink_candidates, key=lambda x: x["file"]),
        "extern_c_violations": sorted(extern_c_violations, key=lambda x: (x["file"], x["line"])),
        "error": None if passed else "hygiene violations: " + ", ".join(err_parts),
    }


def run_self_test() -> int:
    """Offline self-test for all Tier 0 parsers, matrix definitions, and hygiene scanner."""
    failures: list[str] = []

    def check(cond: bool, msg: str) -> None:
        if not cond:
            failures.append(msg)

    # 1. ELF arch parser
    elf_ok = "ELF file    1: libvllm_sm75_aot.1.sm_75.cubin\nELF file    2: libvllm_sm75_aot.2.sm_75.cubin\n"
    elf_bad = "ELF file    1: x.sm_75.cubin\nELF file    2: x.sm_80.cubin\n"
    elf_sm70 = "ELF file    1: x.sm_70.cubin\nELF file    2: x.sm_75.cubin\n"
    check(parse_elf_archs(elf_ok) == ["sm_75"], "ELF ok parse failed")
    check(parse_elf_archs(elf_bad) == ["sm_75", "sm_80"], "ELF multi-arch parse failed")
    check(parse_elf_archs(elf_sm70) == ["sm_70", "sm_75"], "ELF sm_70 parse failed")

    # 2. Resource usage parser, LOCAL+STACK zero-spill gate, SMEM ceiling & arch header guard
    res_sample = (
        "Fatbin elf code:\n"
        "arch = sm_75\n"
        "code for sm_75\n"
        "Resource usage:\n"
        " Common:\n"
        "  GLOBAL:0\n"
        " Function _Z15qsa_paged_wmmaPv:\n"
        "  REG:64 STACK:0 SHARED:49152 LOCAL:0 CONSTANT[0]:360 TEXTURE:0 SURFACE:0 SAMPLER:0\n"
        " Function _Z12humming_gemmPv:\n"
        "  REG:96 STACK:0 SHARED:61440 LOCAL:32 CONSTANT[0]:420\n"
    )
    parsed_k = parse_resource_usage(res_sample)
    check(len(parsed_k) == 2, f"expected 2 parsed kernels, got {len(parsed_k)}")
    check(parsed_k[0]["local"] == 0 and parsed_k[0]["stack"] == 0 and parsed_k[0]["smem"] == 49152, "kernel 0 parse mismatch")
    check(parsed_k[1]["local"] == 32 and parsed_k[1]["spill"] == 32 and parsed_k[1]["reg"] == 96, "kernel 1 parse mismatch")
    check(parse_resource_usage_archs(res_sample) == ["sm_75"], "resource arch header parse failed")

    # Verify kernel name containing `sm_70` does NOT trigger false arch mismatch
    res_clean = (
        "arch = sm_75\n"
        "Function: _Z18compat_tag_sm_70_vPv\n"
        "  REG:48 STACK:0 SHARED:49152 LOCAL:0\n"
        "Function _Z9single_okPv: REG:32 STACK:0 SHARED:57344 LOCAL:0\n"
    )
    ev_clean = evaluate_resource_usage(res_clean, "clean.so", max_spill_bytes=0)
    check(ev_clean["passed"], f"clean resource eval failed: {ev_clean['error']}")
    check(ev_clean["smem_warning_count"] == 0, "56 KiB exact should not warn")

    # STACK > 0 with LOCAL == 0 MUST fail (fixes v0.2.0 gap)
    res_stack_only = (
        "arch = sm_75\n"
        "Function _Z13stack_spillerPv:\n"
        "  REG:80 STACK:32 SHARED:16384 LOCAL:0\n"
    )
    ev_stack = evaluate_resource_usage(res_stack_only, "stack.so", max_spill_bytes=0)
    check(not ev_stack["passed"], "STACK > 0 with LOCAL == 0 must fail")
    check(ev_stack["max_observed_stack_bytes"] == 32 and ev_stack["max_observed_spill_bytes"] == 32, "stack spill stats wrong")
    for tok in ("local_bytes=0", "stack_bytes=32", "smem_bytes=16384", "regs=80"):
        check(tok in (ev_stack["error"] or ""), f"violation error missing {tok}: {ev_stack['error']}")

    # Combined LOCAL + STACK > max_spill_bytes MUST fail
    res_combo = "Function _Z5comboPv:\n  REG:72 STACK:16 SHARED:4096 LOCAL:8\n"
    ev_combo = evaluate_resource_usage(res_combo, "combo.so", max_spill_bytes=16)
    check(not ev_combo["passed"], "LOCAL(8)+STACK(16)=24 > 16 must fail")

    # SMEM warning (>56 KiB, <=64 KiB) and hard fail (>65536 B)
    res_smem_warn = "Function _Z9big_smem1Pv:\n  REG:64 STACK:0 SHARED:58000 LOCAL:0\n"
    ev_warn = evaluate_resource_usage(res_smem_warn, "warn.so", max_spill_bytes=0)
    check(ev_warn["passed"] and ev_warn["smem_warning_count"] == 1, "58000 B SMEM should pass with 1 warning")
    ev_warn_fail = evaluate_resource_usage(res_smem_warn, "warn.so", max_spill_bytes=0, fail_on_smem_warn=True)
    check(not ev_warn_fail["passed"], "fail_on_smem_warn should fail 58000 B SMEM")

    res_smem_over = "Function _Z9big_smem2Pv:\n  REG:64 STACK:0 SHARED:65537 LOCAL:0\n"
    ev_over = evaluate_resource_usage(res_smem_over, "over.so", max_spill_bytes=0)
    check(not ev_over["passed"] and ev_over["smem_violation_count"] == 1, "65537 B SMEM must fail hard limit")

    res_smem_exact = "Function _Z10smem_exactPv:\n  REG:64 STACK:0 SHARED:65536 LOCAL:0\n"
    ev_exact = evaluate_resource_usage(res_smem_exact, "exact.so", max_spill_bytes=0)
    check(ev_exact["passed"] and ev_exact["smem_warning_count"] == 1, "65536 B SMEM should pass hard limit with warning")

    # sm_70 header inside resource dump MUST fail
    res_sm70 = "arch = sm_70\nFunction _Z3badPv:\n  REG:32 STACK:0 SHARED:0 LOCAL:0\n"
    ev_sm70 = evaluate_resource_usage(res_sm70, "sm70.so", max_spill_bytes=0)
    check(not ev_sm70["passed"] and ev_sm70["has_sm_70"], "sm_70 resource header must fail")

    # Multi-line metrics: REG on line 1, STACK/LOCAL/SHARED on subsequent lines MUST accumulate
    res_multiline_spill = (
        "arch = sm_75\n"
        "Function _Z16multiline_stackPv:\n"
        "  REG:72\n"
        "  SHARED:24576\n"
        "  STACK:40 LOCAL:16\n"
        "Function _Z14mixed_one_linePv: REG:48 SHARED:8192\n"
        "  STACK:24\n"
        "Common:\n"
        "  GLOBAL:0\n"
        "Function _Z13multiline_okPv:\n"
        "  REG:32\n"
        "  SHARED:16384\n"
        "  LOCAL:0 STACK:0\n"
    )
    ml_parsed = parse_resource_usage(res_multiline_spill)
    check(len(ml_parsed) == 3, f"expected 3 multi-line kernels, got {len(ml_parsed)}")
    check(
        ml_parsed[0]["reg"] == 72 and ml_parsed[0]["smem"] == 24576 and ml_parsed[0]["stack"] == 40 and ml_parsed[0]["local"] == 16,
        f"multi-line kernel 0 accumulation mismatch: {ml_parsed[0]}",
    )
    check(
        ml_parsed[1]["reg"] == 48 and ml_parsed[1]["smem"] == 8192 and ml_parsed[1]["stack"] == 24 and ml_parsed[1]["local"] == 0,
        f"mixed single/multi-line kernel 1 mismatch: {ml_parsed[1]}",
    )
    check(
        ml_parsed[2]["reg"] == 32 and ml_parsed[2]["smem"] == 16384 and ml_parsed[2]["spill"] == 0,
        f"multi-line kernel 2 mismatch: {ml_parsed[2]}",
    )
    ev_ml = evaluate_resource_usage(res_multiline_spill, "multiline.so", max_spill_bytes=0)
    check(not ev_ml["passed"] and ev_ml["violation_count"] == 2, f"expected 2 multi-line spill violations, got {ev_ml}")
    check(ev_ml["max_observed_stack_bytes"] == 40 and ev_ml["max_observed_local_bytes"] == 16 and ev_ml["max_observed_spill_bytes"] == 56, "multi-line spill max stats mismatch")
    for tok in ("local_bytes=16", "stack_bytes=40", "smem_bytes=24576", "regs=72"):
        check(tok in (ev_ml["error"] or ""), f"multi-line violation error missing {tok}: {ev_ml['error']}")

    # Multi-line standalone SHARED exceeding 65536 B MUST fail SMEM hard limit
    res_multiline_smem = "Function _Z15multiline_smemPv:\n  REG:40\n  SHARED:65537\n  LOCAL:0 STACK:0\n"
    ev_ml_smem = evaluate_resource_usage(res_multiline_smem, "ml_smem.so", max_spill_bytes=0)
    check(not ev_ml_smem["passed"] and ev_ml_smem["smem_violation_count"] == 1, "multi-line standalone SHARED > 65536 must fail")

    # 3. ldd parser
    ldd_clean = (
        "\tlinux-vdso.so.1 (0x00007fff)\n"
        "\tlibcudart.so.13 => /usr/local/cuda/lib64/libcudart.so.13 (0x00007f00)\n"
        "\tlibc.so.6 => /lib/x86_64-linux-gnu/libc.so.6 (0x00007f00)\n"
    )
    _, forb_clean, _ = parse_ldd_output(ldd_clean)
    check(len(forb_clean) == 0, "clean ldd triggered forbidden")
    ldd_dirty = ldd_clean + "\tlibtorch_cuda.so => /opt/venv/libtorch_cuda.so (0x123)\n\tlibpython3.12.so => /usr/lib/libpython3.12.so\n"
    _, forb_dirty, _ = parse_ldd_output(ldd_dirty)
    check(len(forb_dirty) == 2, f"expected 2 forbidden deps, got {len(forb_dirty)}")

    # 4. 18-profile matrix completeness & Watch Your Norms coupling
    matrix = build_18_profile_matrix()
    check(len(matrix) == 18, f"matrix length={len(matrix)}, expected 18")
    check(len({p.name for p in matrix}) == 18, "duplicate profile names")
    check({"qwen4", "qwen38"} == {p.arch for p in matrix}, "missing model arch in matrix")
    check({"fp8", "nvfp4"} == {p.quant for p in matrix}, "missing quant in matrix")
    check({"fp8", "nvfp4"} == {p.kv_cache_dtype for p in matrix}, "missing kv dtype in matrix")
    check({"off", "mtp", "dflash2", "dspark"} == {p.spec_method for p in matrix}, "missing spec method")
    q4_ks = {p.moe_top_k for p in matrix if p.arch == "qwen4"}
    check({4, 8, 16}.issubset(q4_ks), f"expected moe_top_k 4/8/16 coverage, got {q4_ks}")
    topos = {(p.dp, p.tp, p.ep, p.dcp) for p in matrix if p.arch == "qwen4"}
    check({(1, 2, 1, 1), (1, 4, 4, 2), (1, 8, 1, 4), (2, 4, 4, 2)}.issubset(topos), "missing Qwen4 topology")
    # Profiles 12-14 (Qwen3.8-27B FP8 TP=4) explicitly opt into int8-group128/w8a16; others default to fp16/fp16
    for idx in (11, 12, 13):
        cli_q38_tp4 = matrix[idx].build_cli_args()
        check(
            "--dense-quant" in cli_q38_tp4 and "int8-group128" in cli_q38_tp4
            and "--lm-head-quant" in cli_q38_tp4 and "w8a16" in cli_q38_tp4,
            f"profile {matrix[idx].name} must pass explicit int8-group128/w8a16 CLI flags",
        )
    check("--dense-quant" not in matrix[0].build_cli_args(), "Qwen4 profile 01 should exercise default fp16")
    check("--dense-quant" not in matrix[14].build_cli_args(), "Qwen3.8 FP8 TP=8 profile 15 should exercise default fp16")

    # Validate check-config output validator on synthetic k=4 Watch Your Norms profile
    p_wyn = matrix[2]
    mock_stdout = json.dumps({
        "engine_runtime": "sm75-rt",
        "status": "valid",
        "config": {
            "arch": "qwen4_moe35_b_a3_b",
            "quant": "nvfp4_mixed",
            "kv_dtype": "nvfp4",
            "max_model_len": -1,
            "moe_top_k": 4,
            "moe_norm_calibration": True,
            "moe_alpha_max": 2.0,
            "spec_mode": {"method": "d_flash2", "draft_model_path": "/models/qwen4-dflash2-draft", "num_spec_tokens": 7, "block_size": 8},
            "topology": {"tp": 4, "ep": 4, "dcp": 2, "dp": 1},
        },
        "watch_your_norms": {
            "is_moe": True,
            "k_train": 8,
            "effective_moe_top_k": 4,
            "token_alpha_enabled": True,
            "moe_alpha_max": 2.0,
        },
        "kv_pool_stats": {
            "effective_max_model_len": 262144,
            "total_gpu_kv_tokens": 524288,
            "max_concurrency_ratio": 2.00,
        },
    })
    mock_stderr = (
        "Available KV cache memory: 12.40 GiB\n"
        "GPU KV cache size: 524288 tokens\n"
        "Maximum concurrency for 262144 tokens per request: 2.00x\n"
        "GPU KV cache size: 524288 tokens, Maximum concurrency for 262144 tokens per request: 2.00x\n"
    )
    v_ok = validate_check_config_output(p_wyn, mock_stdout, mock_stderr)
    check(v_ok["passed"], f"valid check-config rejected: {v_ok['errors']}")
    v_bad = validate_check_config_output(p_wyn, mock_stdout, "no capacity lines here\n")
    check(not v_bad["passed"], "missing stderr capacity lines should have failed")

    # 5. Source tree & ratchet hygiene scanner on temp directory
    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        (td / "clean.py").write_bytes(b"print('ok')\n")
        (td / "csrc" / "kernels").mkdir(parents=True)
        (td / "csrc" / "kernels" / "new_ok.cu").write_bytes(b"// line\n" * 1500)
        (td / "csrc" / "kernels" / "legacy.cu").write_bytes(b"// line\n" * 1800)
        (td / "crates" / "sm75-aot-sys" / "src").mkdir(parents=True)
        (td / "crates" / "sm75-aot-sys" / "src" / "lib.rs").write_bytes(b'extern "C" { fn ok(); }\n')
        (td / "crates" / "sm75-cuda" / "src").mkdir(parents=True)
        (td / "crates" / "sm75-cuda" / "src" / "ffi.rs").write_bytes(b'pub type F = unsafe extern "C" fn();\n')
        (td / "crates" / "sm75-loader" / "src").mkdir(parents=True)
        (td / "crates" / "sm75-loader" / "src" / "safetensors.rs").write_bytes(b'extern "C" { fn sysconf(); }\n')
        (td / "crates" / "sm75-engine" / "src").mkdir(parents=True)
        (td / "crates" / "sm75-engine" / "src" / "lib.rs").write_bytes(
            b'// mentions extern "C" in line comment\n'
            b'/* outer /* nested */ extern "C" block comment */\n'
            b"pub fn clean<'a>(s: &'a str) -> char { let _ = r#\"//\"#; '\"' }\n"
        )
        res_clean = check_source_hygiene(td, cu_loc_allowlist={"csrc/kernels/legacy.cu": 1900})
        check(res_clean["passed"], f"clean hygiene failed: {res_clean}")
        check(len(res_clean["cu_loc_ratchet_shrink_candidates"]) == 1, "expected shrink candidate for legacy.cu")

        (td / "bad.py").write_bytes(b"line1\r\nline2\r\n")
        (td / "__pycache__").mkdir()
        (td / "__pycache__" / "bad.cpython-312.pyc").write_bytes(b"\x00\x01")
        (td / "csrc" / "kernels" / "new_big.cu").write_bytes(b"// line\n" * 1501)
        (td / "csrc" / "kernels" / "legacy.cu").write_bytes(b"// line\n" * 1901)
        (td / "crates" / "sm75-engine" / "src" / "leak.rs").write_bytes(
            b'let s = "/*";\nextern\n"C" { fn leaked(); }\n'
        )
        (td / "crates" / "sm75-kvcache" / "src").mkdir(parents=True)
        (td / "crates" / "sm75-kvcache" / "src" / "disk_offload.rs").write_bytes(b"// forbidden\n")
        (td / "ultra" / "web-ui" / "src").mkdir(parents=True)
        (td / "ultra" / "web-ui" / "src" / "bad_cr.ts").write_bytes(b"export const x = 1;\r")
        res_dirty = check_source_hygiene(td, cu_loc_allowlist={"csrc/kernels/legacy.cu": 1900})
        check(not res_dirty["passed"], "dirty hygiene should have failed")
        check(len(res_dirty["crlf_files"]) == 1, "expected 1 CRLF file")
        check(len(res_dirty["cr_files"]) == 1, "expected 1 strict lone-CR file")
        check(len(res_dirty["forbidden_files"]) == 1, "expected 1 forbidden disk_offload.rs file")
        check(len(res_dirty["pycache_dirs"]) == 1, "expected 1 __pycache__ dir")
        check(len(res_dirty["cu_loc_violations"]) == 2, f"expected 2 .cu LOC violations, got {res_dirty['cu_loc_violations']}")
        check(len(res_dirty["extern_c_violations"]) == 1, f"expected 1 extern C leak, got {res_dirty['extern_c_violations']}")

    # 6. Humming upstream policy (LOCAL == 0 B, STACK <= 96 B) & CLI defaults
    hum_ok = evaluate_resource_usage(
        "arch = sm_75\nFunction _Z16hum_bm64_int8_okPv:\n  REG:128 STACK:96 SHARED:49152 LOCAL:0\n",
        "libhumming_sm75_aot.so",
        max_spill_bytes=HUMMING_DEFAULT_MAX_SPILL_BYTES,
        strict_max_local_bytes=HUMMING_DEFAULT_MAX_LOCAL_BYTES,
    )
    check(hum_ok["passed"], f"Humming LOCAL=0 STACK=96 should pass: {hum_ok['error']}")
    hum_stack_over = evaluate_resource_usage(
        "arch = sm_75\nFunction _Z17hum_bm64_int8_badPv:\n  REG:128 STACK:97 SHARED:49152 LOCAL:0\n",
        "libhumming_sm75_aot.so",
        max_spill_bytes=HUMMING_DEFAULT_MAX_SPILL_BYTES,
        strict_max_local_bytes=HUMMING_DEFAULT_MAX_LOCAL_BYTES,
    )
    check(not hum_stack_over["passed"], "Humming STACK=97 (>96) must fail")
    hum_local_bad = evaluate_resource_usage(
        "arch = sm_75\nFunction _Z14hum_local_failPv:\n  REG:128 STACK:0 SHARED:49152 LOCAL:8\n",
        "libhumming_sm75_aot.so",
        max_spill_bytes=HUMMING_DEFAULT_MAX_SPILL_BYTES,
        strict_max_local_bytes=HUMMING_DEFAULT_MAX_LOCAL_BYTES,
    )
    check(
        not hum_local_bad["passed"] and hum_local_bad["local_violation_count"] == 1,
        f"Humming LOCAL=8 (>0) must fail strict local guard: {hum_local_bad}",
    )
    for tok in ("local_bytes=8", "stack_bytes=0", "smem_bytes=49152", "regs=128"):
        check(tok in (hum_local_bad["error"] or ""), f"Humming local error missing {tok}: {hum_local_bad['error']}")

    default_args = parse_args([])
    check(default_args.aot_max_spill == 0, f"expected --aot-max-spill default=0, got {default_args.aot_max_spill}")
    check(default_args.humming_max_local == 0, f"expected --humming-max-local default=0, got {default_args.humming_max_local}")
    check(default_args.humming_max_spill == 96, f"expected --humming-max-spill default=96, got {default_args.humming_max_spill}")
    check(default_args.max_smem_bytes == 65536, f"expected --max-smem-bytes default=65536, got {default_args.max_smem_bytes}")
    check(default_args.smem_warn_bytes == 57344, f"expected --smem-warn-bytes default=57344, got {default_args.smem_warn_bytes}")
    check(parse_args(["--humming-max-spill", "0"]).humming_max_spill == 0, "--humming-max-spill parse failed")
    check(parse_args(["--humming-max-local", "0", "--humming-max-spill", "96"]).humming_max_spill == 96, "separate Humming flags failed")
    check(parse_args(["--hygiene-only"]).hygiene_only is True, "--hygiene-only flag parse failed")

    # 7. C-403 required CUDA files, 4 C-ABI symbols, sm_75-only, <=1500 LOC & binary resource/nm checks
    c403_res_ok_lines = ["arch = sm_75"]
    for kname in C403_REQUIRED_DEVICE_KERNELS:
        c403_res_ok_lines.append(f"Function _ZN12_GLOBAL__N_1{len(kname)}{kname}Ev:")
        c403_res_ok_lines.append("  REG:96 STACK:0 SHARED:26116 LOCAL:0")
    ev_c403_ok = evaluate_resource_usage(
        "\n".join(c403_res_ok_lines) + "\n",
        "libvllm_sm75_aot.so",
        max_spill_bytes=0,
        strict_max_local_bytes=0,
        required_kernels=C403_REQUIRED_DEVICE_KERNELS,
    )
    check(ev_c403_ok["passed"], f"C-403 resource eval ok failed: {ev_c403_ok['error']}")
    ev_c403_missing = evaluate_resource_usage(
        "\n".join(c403_res_ok_lines[:-2]) + "\n",
        "libvllm_sm75_aot.so",
        max_spill_bytes=0,
        strict_max_local_bytes=0,
        required_kernels=C403_REQUIRED_DEVICE_KERNELS,
    )
    check(
        not ev_c403_missing["passed"]
        and "moe_nvfp4_down_bm64_fp32_2cta_kernel" in ev_c403_missing["missing_required_kernels"],
        f"missing C-403 kernel should fail: {ev_c403_missing}",
    )
    nm_sample = "\n".join(
        f"000000000000100{i} T {sym}" for i, sym in enumerate(C403_REQUIRED_CABI_SYMBOLS)
    ) + "\n0000000000002000 T other_sym@@VERS_1\n"
    nm_parsed = parse_nm_defined_symbols(nm_sample)
    check(all(sym in nm_parsed for sym in C403_REQUIRED_CABI_SYMBOLS), "nm symbol parser missed C-403 symbol")
    check("other_sym" in nm_parsed, "nm symbol parser failed version strip")

    with tempfile.TemporaryDirectory() as tmp_c403:
        rd = Path(tmp_c403)
        (rd / "csrc" / "kernels").mkdir(parents=True)
        (rd / "csrc" / "include").mkdir(parents=True)
        (rd / "crates" / "sm75-aot-sys" / "src").mkdir(parents=True)
        for rel_cu, syms in C403_REQUIRED_CU_SPECS.items():
            body = ["// clean sm_75 only; comment mentions sm_80 safely\n"]
            for kname in C403_REQUIRED_CU_KERNELS[rel_cu]:
                body.append(f"__global__ void {kname}() {{}}\n")
            for sym in syms:
                body.append(f'extern "C" Sm75Status {sym}(void* p) {{ return SM75_OK; }}\n')
            (rd / rel_cu).write_bytes("".join(body).encode("utf-8"))
        hdr_body = "".join(f"Sm75Status {sym}(void* p);\n" for sym in C403_REQUIRED_CABI_SYMBOLS)
        (rd / C403_AOT_HEADER_REL).write_bytes(hdr_body.encode("utf-8"))
        cu_names = [Path(p).name for p in C403_REQUIRED_CU_SPECS]
        build_body = (
            f"SOURCES = {cu_names!r}\n"
            f"STRICT_IEEE_SOURCES = {set(cu_names)!r}\n"
            'FLAGS = ["-gencode=arch=compute_75,code=sm_75"]\n'
        )
        (rd / C403_BUILD_AOT_REL).write_bytes(build_body.encode("utf-8"))
        loader_body = "".join(f'load_opt(&lib, b"{sym}\\0");\n' for sym in C403_REQUIRED_CABI_SYMBOLS)
        (rd / C403_LOADER_RS_REL).write_bytes(loader_body.encode("utf-8"))

        c403_ok = check_c403_kernel_contracts(rd)
        check(c403_ok["passed"], f"clean C-403 contract failed: {c403_ok}")

        bad_cu = rd / "csrc" / "kernels" / "qsa_sparse_bq2_sm75.cu"
        bad_cu_orig = bad_cu.read_bytes()
        bad_cu.write_bytes(
            bad_cu_orig + b"const char* bad = \"sm_80\";\n" + (b"// pad\n" * 1500)
        )
        (rd / C403_BUILD_AOT_REL).write_bytes(
            f'SOURCES = {cu_names!r}\nSTRICT_IEEE_SOURCES = {{"other.cu"}}\nFLAGS = ["-gencode=arch=compute_75,code=sm_75"]\n'.encode("utf-8")
        )
        (rd / C403_LOADER_RS_REL).write_bytes(b"// stripped\n")
        c403_bad = check_c403_kernel_contracts(rd)
        check(not c403_bad["passed"], "dirty C-403 contract must fail")
        check(len(c403_bad["loc_violations"]) == 1, f"expected 1 C-403 LOC violation: {c403_bad}")
        check(len(c403_bad["arch_violations"]) == 1, f"expected 1 C-403 arch violation: {c403_bad}")
        check(len(c403_bad["missing_symbols"]) == 4, f"expected 4 missing loader symbols: {c403_bad}")
        check(len(c403_bad["wiring_errors"]) == 2, f"expected 2 STRICT_IEEE_SOURCES errors: {c403_bad}")

    # 8. v0.2.2-beta9 required CUDA files, 17 C-ABI symbols, sm_75-only, <=1500 LOC & STRICT_IEEE_SOURCES
    check(len(BETA9_REQUIRED_CU_SPECS) == 3, f"expected 3 beta9 new .cu specs, got {len(BETA9_REQUIRED_CU_SPECS)}")
    check(len(BETA9_REQUIRED_CABI_SYMBOLS) == 17, f"expected 17 beta9 C-ABI symbols, got {len(BETA9_REQUIRED_CABI_SYMBOLS)}")
    with tempfile.TemporaryDirectory() as tmp_b9:
        rd = Path(tmp_b9)
        (rd / "csrc" / "kernels").mkdir(parents=True)
        (rd / "csrc" / "include").mkdir(parents=True)
        (rd / "crates" / "sm75-aot-sys" / "src").mkdir(parents=True)
        all_b9_specs = {**BETA9_REQUIRED_CU_SPECS, **BETA9_SPLIT_MOE_CU_SPECS}
        for rel_cu, syms in all_b9_specs.items():
            body = ["// clean sm_75 only\n"]
            for kname in BETA9_REQUIRED_CU_KERNELS.get(rel_cu, ()):
                body.append(f"__global__ void {kname}() {{}}\n")
            for sym in syms:
                body.append(f'extern "C" Sm75Status {sym}(void* p) {{ return SM75_OK; }}\n')
            (rd / rel_cu).write_bytes("".join(body).encode("utf-8"))
        hdr_body = "".join(f"Sm75Status {sym}(void* p);\n" for sym in BETA9_REQUIRED_CABI_SYMBOLS)
        (rd / C403_AOT_HEADER_REL).write_bytes(hdr_body.encode("utf-8"))
        cu_names = [Path(p).name for p in all_b9_specs]
        build_body = (
            f"SOURCES = {cu_names!r}\n"
            f"STRICT_IEEE_SOURCES = {set(cu_names)!r}\n"
            'FLAGS = ["-gencode=arch=compute_75,code=sm_75"]\n'
        )
        (rd / C403_BUILD_AOT_REL).write_bytes(build_body.encode("utf-8"))
        loader_body = "".join(f'load_opt(&lib, b"{sym}\\0");\n' for sym in BETA9_REQUIRED_CABI_SYMBOLS)
        (rd / C403_LOADER_RS_REL).write_bytes(loader_body.encode("utf-8"))
        b9_ok = check_beta9_kernel_contracts(rd)
        check(b9_ok["passed"], f"clean beta9 contract failed: {b9_ok}")

        (rd / C403_BUILD_AOT_REL).write_bytes(
            f'SOURCES = {cu_names!r}\nSTRICT_IEEE_SOURCES = {{"other.cu"}}\nFLAGS = ["-gencode=arch=compute_75,code=sm_75"]\n'.encode("utf-8")
        )
        (rd / C403_LOADER_RS_REL).write_bytes(b"// stripped\n")
        b9_bad = check_beta9_kernel_contracts(rd)
        check(not b9_bad["passed"], "dirty beta9 contract must fail")
        check(len(b9_bad["missing_symbols"]) == 17, f"expected 17 missing loader symbols: {b9_bad}")
        check(len(b9_bad["wiring_errors"]) == 6, f"expected 6 STRICT_IEEE_SOURCES errors: {b9_bad}")

    # 9. v0.2.2-beta10 Head-Split DCP2, carveout=100, Stage 1b hist11, V8 cache & host-broker contracts
    with tempfile.TemporaryDirectory() as tmp_b10:
        rd = Path(tmp_b10)
        (rd / "csrc" / "kernels").mkdir(parents=True)
        (rd / "csrc" / "include").mkdir(parents=True)
        (rd / "crates" / "sm75-aot-sys" / "src").mkdir(parents=True)
        (rd / "docker").mkdir(parents=True)
        (rd / "ultra" / "host-broker").mkdir(parents=True)
        (rd / BETA10_BQ4_CU_REL).write_bytes(
            (
                "void setup() {\n"
                "  cudaFuncSetAttribute(qsa_plan_direct_bq4_dcp2_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);\n"
                "  cudaFuncSetAttribute(qsa_flash_bq4_g8_bn32_ptx_kernel<false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);\n"
                "  cudaFuncSetAttribute(qsa_flash_bq4_g8_bn32_ptx_kernel<true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);\n"
                "}\n"
                'extern "C" Sm75Status sm75_qsa_flash_bq4_g8_bn32_headsplit_ptx(void* p) { return SM75_OK; }\n'
            ).encode("utf-8")
        )
        (rd / BETA10_BQ2_CU_REL).write_bytes(
            (
                "void setup() {\n"
                "  cudaFuncSetAttribute(qsa_flash_bq2_g8_bn32_ptx_kernel<false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);\n"
                "  cudaFuncSetAttribute(qsa_flash_bq2_g8_bn32_ptx_kernel<true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);\n"
                "}\n"
                'extern "C" Sm75Status sm75_qsa_flash_bq2_g8_bn32_headsplit_ptx(void* p) { return SM75_OK; }\n'
            ).encode("utf-8")
        )
        (rd / BETA10_REV32K_CU_REL).write_bytes(
            (
                "__global__ void qsa_rev32k_stage1b_select_kernel(int n) {\n"
                "  select_topk512_hist11_smem(n);\n"
                "}\n"
            ).encode("utf-8")
        )
        (rd / C403_AOT_HEADER_REL).write_bytes(
            "".join(f"Sm75Status {sym}(void* p);\n" for sym in BETA10_REQUIRED_CABI_SYMBOLS).encode("utf-8")
        )
        b10_names = [Path(p).name for p in BETA10_CONTRACT_CU_FILES]
        (rd / C403_BUILD_AOT_REL).write_bytes(
            f"SOURCES = {b10_names!r}\nSTRICT_IEEE_SOURCES = {set(b10_names)!r}\n".encode("utf-8")
        )
        (rd / C403_LOADER_RS_REL).write_bytes(
            (
                "".join(f'load_opt(&lib, b"{sym}\\0");\n' for sym in BETA10_REQUIRED_CABI_SYMBOLS)
                + "pub fn has_qsa_flash_bq4_headsplit(&self) -> bool { true }\n"
                + "pub fn has_qsa_flash_bq2_headsplit(&self) -> bool { true }\n"
            ).encode("utf-8")
        )
        (rd / BETA10_DOCKERFILE_REL).write_bytes(
            (
                "ARG VERSION_TAG=v0.2.2-beta10-ultra\n"
                "ENV NODE_COMPILE_CACHE=/opt/sm75-workbench/node-compile-cache \\\n"
                "    NODE_COMPILE_CACHE_READONLY=1\n"
            ).encode("utf-8")
        )
        (rd / BETA10_HOST_BROKER_REL).write_bytes(
            (
                "const brokerProtocolVersion = 2\n"
                'var m = map[string]any{"protocolVersion": brokerProtocolVersion}\n'
                "func serve() { w.read(func(f Frame) error {\n"
                '  switch typ { case "ping": return nil; case "pstate-status": return nil; default: commands <- f }\n'
                "  return nil }) }\n"
            ).encode("utf-8")
        )
        b10_ok = check_beta10_contracts(rd)
        check(b10_ok["passed"], f"clean beta10 contract failed: {b10_ok}")

        (rd / BETA10_REV32K_CU_REL).write_bytes(
            b"__global__ void qsa_rev32k_stage1b_select_kernel(int n) { for (int it = 0; it < 25; ++it) {} }\n"
        )
        (rd / BETA10_BQ4_CU_REL).write_bytes(
            b'extern "C" Sm75Status sm75_qsa_flash_bq4_g8_bn32_headsplit_ptx(void* p) { return SM75_OK; }\n'
            b'extern "C" Sm75Status sm75_undeclared_leak(void* p) { return SM75_OK; }\n'
        )
        (rd / BETA10_DOCKERFILE_REL).write_bytes(b"ARG VERSION_TAG=v0.2.2-beta9-ultra\n")
        (rd / BETA10_HOST_BROKER_REL).write_bytes(
            b"const brokerProtocolVersion = 1\nfunc serve() { w.read(func(f Frame) error { commands <- f; return nil }) }\n"
        )
        b10_bad = check_beta10_contracts(rd)
        check(not b10_bad["passed"], "dirty beta10 contract must fail")
        check(len(b10_bad["extern_c_leaks"]) == 1, f"expected 1 extern C leak: {b10_bad}")
        check(len(b10_bad["contract_errors"]) >= 8, f"expected >=8 beta10 contract errors: {b10_bad}")

    # 10. v0.2.2-beta11 PR #797 Full INT8 Turbo contracts (3 new .cu + HC Stage 2a, 11 symbols, ABI=1, metrics=54)
    check(len(BETA11_REQUIRED_CABI_SYMBOLS) == 11, f"expected 11 beta11 C-ABI symbols, got {len(BETA11_REQUIRED_CABI_SYMBOLS)}")
    with tempfile.TemporaryDirectory() as tmp_b11:
        rd = Path(tmp_b11)
        (rd / "csrc" / "kernels").mkdir(parents=True)
        (rd / "csrc" / "include").mkdir(parents=True)
        (rd / "crates" / "sm75-aot-sys" / "src").mkdir(parents=True)
        (rd / "crates" / "sm75-core" / "src").mkdir(parents=True)
        for rel_cu, syms in BETA11_CU_SPECS.items():
            lines_cu = ["// sm_75 only\n"]
            if rel_cu in (BETA11_HC_IMMA_CU_REL, BETA11_QSA_REV32K_INT8_CU_REL):
                lines_cu.append(
                    "void setup() { cudaFuncSetAttribute(k, cudaFuncAttributePreferredSharedMemoryCarveout, 100); }\n"
                )
            for sym in syms:
                lines_cu.append(f'extern "C" Sm75Status {sym}(void* p) {{ return SM75_OK; }}\n')
            (rd / rel_cu).write_bytes("".join(lines_cu).encode("utf-8"))
        hdr_b11 = "#define SM75_AOT_ABI_VERSION 1\n" + "".join(
            f"Sm75Status {sym}(void* p);\n" for sym in BETA11_REQUIRED_CABI_SYMBOLS
        )
        (rd / C403_AOT_HEADER_REL).write_bytes(hdr_b11.encode("utf-8"))
        b11_names = [Path(p).name for p in BETA11_CU_SPECS]
        (rd / C403_BUILD_AOT_REL).write_bytes(
            f"SOURCES = {b11_names!r}\nSTRICT_IEEE_SOURCES = {set(b11_names)!r}\n".encode("utf-8")
        )
        (rd / C403_LOADER_RS_REL).write_bytes(
            (
                "".join(f'load_opt(&lib, b"{sym}\\0");\n' for sym in BETA11_REQUIRED_CABI_SYMBOLS)
                + "pub fn has_p2p_int8_ar_all(&self) -> bool { true }\n"
                + "pub fn has_qsa_int8_indexer_all(&self) -> bool { true }\n"
                + "pub fn has_hc_stage2a_down_imma_silu_sm75(&self) -> bool { true }\n"
            ).encode("utf-8")
        )
        (rd / BETA11_TYPES_RS_REL).write_bytes(b"pub const SM75_AOT_ABI_VERSION: i32 = 1;\n")
        (rd / BETA11_METRICS_RS_REL).write_bytes(b"pub const PROMETHEUS_METRIC_GROUP_COUNT: usize = 54;\n")
        (rd / BETA11_TUNING_RS_REL).write_bytes(
            f'pub const SCHEMA_HASH: &str = "{BETA11_EXPECTED_SCHEMA_HASH}";\n'.encode("utf-8")
        )
        b11_ok = check_beta11_contracts(rd)
        check(b11_ok["passed"], f"clean beta11 contract failed: {b11_ok}")

        (rd / BETA11_TYPES_RS_REL).write_bytes(b"pub const SM75_AOT_ABI_VERSION: i32 = 2;\n")
        (rd / BETA11_METRICS_RS_REL).write_bytes(b"pub const PROMETHEUS_METRIC_GROUP_COUNT: usize = 55;\n")
        (rd / C403_LOADER_RS_REL).write_bytes(b"// stripped\n")
        b11_bad = check_beta11_contracts(rd)
        check(not b11_bad["passed"], "dirty beta11 contract must fail")
        check(len(b11_bad["missing_symbols"]) == 11, f"expected 11 missing beta11 symbols: {b11_bad}")
        check(len(b11_bad["contract_errors"]) >= 2, f"expected >=2 beta11 contract errors: {b11_bad}")

    # 11. v0.2.2-beta12 static contracts (-cudart shared, SM75PACK_CACHE_KEY_V3, no SSD mid-prefill clamp,
    #     truthful enable_prefix_caching, ABI=1, metrics=54, zero private LAN IP/host path leaks)
    deps_cudart, forb_cudart, _ = parse_ldd_output(
        "\tlibcudart.so.12 => /usr/local/cuda/lib64/libcudart.so.12 (0x00007f00)\n"
        "\tlibc.so.6 => /lib/x86_64-linux-gnu/libc.so.6 (0x00007f00)\n"
    )
    check(not forb_cudart, f"libcudart.so.12 must not be treated as forbidden: {forb_cudart}")
    check(
        any(SHARED_CUDART_RE.search(d) for d in deps_cudart),
        f"SHARED_CUDART_RE failed to match libcudart.so.12: {deps_cudart}",
    )
    with tempfile.TemporaryDirectory() as tmp_b12:
        rd = Path(tmp_b12)
        for sub in (
            "csrc/include",
            "crates/sm75-aot-sys/src",
            "crates/sm75-core/src",
            "crates/sm75-loader/src",
            "crates/sm75-scheduler/src",
            "crates/sm75-server/src",
        ):
            (rd / sub).mkdir(parents=True, exist_ok=True)
        (rd / C403_AOT_HEADER_REL).write_bytes(b"#define SM75_AOT_ABI_VERSION 1\n")
        (rd / BETA11_TYPES_RS_REL).write_bytes(b"pub const SM75_AOT_ABI_VERSION: i32 = 1;\n")
        (rd / BETA11_METRICS_RS_REL).write_bytes(
            b"pub const PROMETHEUS_METRIC_GROUP_COUNT: usize = 54;\n"
            b"let lbl = if ctx.enable_prefix_caching { \"True\" } else { \"False\" };\n"
        )
        (rd / BETA12_SERVER_ROUTES_RS_REL).write_bytes(
            b"ctx.enable_prefix_caching = resolved_enable_prefix_caching_for_config(cfg);\n"
        )
        (rd / C403_BUILD_AOT_REL).write_bytes(
            b"cmd = ['nvcc', '--shared', '-cudart', 'shared', '-o', 'lib.so']\n"
        )
        (rd / BETA12_HUMMING_CODEGEN_REL).write_bytes(
            b"link_cmd = ['nvcc', '--shared', '-cudart', 'shared', '-o', 'hum.so']\n"
        )
        (rd / BETA12_LOADER_CACHE_RS_REL).write_bytes(
            b"pub const PACK_CACHE_KEY_DOMAIN_V3: &[u8] = b\"SM75PACK_CACHE_KEY_V3\\0\";\n"
        )
        (rd / BETA12_SCHEDULER_RS_REL).write_bytes(
            b"fn snap_prefill_chunk_for_ssd(start_pos: usize, end_pos: usize, _ssd_interval: usize) -> usize {\n"
            b"    // Mid-prefill ssd_interval next_grid clamp removed in beta12.\n"
            b"    end_pos\n"
            b"}\n"
        )
        b12_ok = check_beta12_contracts(rd)
        check(b12_ok["passed"], f"clean beta12 contract failed: {b12_ok}")
        check(
            parse_args(["--contracts-v022-only"]).contracts_beta12_only is True,
            "--contracts-v022-only flag parse failed",
        )
        check(
            parse_args(["--contracts-beta12-only"]).contracts_beta12_only is True,
            "--contracts-beta12-only flag parse failed",
        )
        check(
            main(["--contracts-v022-only", "--rt-root", str(rd)]) == 0,
            "--contracts-v022-only must pass on clean v0.2.2 contract tree",
        )
        check(
            main(["--contracts-beta12-only", "--rt-root", str(rd)]) == 0,
            "--contracts-beta12-only must pass on clean v0.2.2 contract tree",
        )

        # Dirty mutations must fail every beta12 invariant
        (rd / C403_BUILD_AOT_REL).write_bytes(b"cmd = ['nvcc', '--shared', '-o', 'lib.so']\n")
        (rd / BETA12_LOADER_CACHE_RS_REL).write_bytes(b"pub const KEY: &[u8] = b\"SM75PACK_CACHE_KEY_V2\\0\";\n")
        (rd / BETA12_SCHEDULER_RS_REL).write_bytes(
            b"fn snap_prefill_chunk_for_ssd(start_pos: usize, end_pos: usize, ssd_interval: usize) -> usize {\n"
            b"    if ssd_interval > 0 { let next_grid = start_pos + ssd_interval; return end_pos.min(next_grid); }\n"
            b"    end_pos\n"
            b"}\n"
        )
        (rd / BETA12_SERVER_ROUTES_RS_REL).write_bytes(b"ctx.enable_prefix_caching = true;\n")
        b12_bad = check_beta12_contracts(rd)
        check(not b12_bad["passed"], "dirty beta12 contract must fail")
        check(
            len(b12_bad["contract_errors"]) >= 4,
            f"expected >=4 beta12 contract errors, got: {b12_bad}",
        )

    # 12. Check 2f Humming registry coverage (catches 0-NVFP4/0-FP8 270-kernel regression)
    full_syms = set(HUMMING_REQUIRED_CABI_SYMBOLS)
    for i in range(HUMMING_DEFAULT_MIN_NVFP4):
        base = f"sm75_humming_nvfp4_dense_n{i}"
        full_syms.update({base, f"{base}_smem_bytes", f"{base}_num_threads", f"{base}_num_ctas_per_sm"})
    for i in range(HUMMING_DEFAULT_MIN_FP8):
        full_syms.add(f"sm75_humming_fp8_dense_n{i}")
    for i in range(HUMMING_DEFAULT_MIN_INT8):
        full_syms.add(f"sm75_humming_int8_g128_dense_n{i}")
    ok_canaries = {
        label: {"expected_bm": exp_bm, "observed_bm": exp_bm}
        for label, *_rest, exp_bm in HUMMING_DISPATCH_CANARIES
    }
    ok_ctypes = {
        "loaded": True,
        "registered_fp_count": HUMMING_DEFAULT_MIN_NVFP4 + HUMMING_DEFAULT_MIN_FP8,
        "registered_int8_count": HUMMING_DEFAULT_MIN_INT8,
        "canaries": ok_canaries,
        "error": None,
    }
    ok_manifest = {
        "skipped_count": 0,
        "skipped": [],
        "generated_fp_count": HUMMING_DEFAULT_MIN_NVFP4 + HUMMING_DEFAULT_MIN_FP8,
        "generated_int8_count": HUMMING_DEFAULT_MIN_INT8,
        "generated": (
            [{"weight_dtype": "NVFP4_E2M1"}] * HUMMING_DEFAULT_MIN_NVFP4
            + [{"weight_dtype": "FP8_E4M3"}] * HUMMING_DEFAULT_MIN_FP8
            + [{"weight_dtype": "INT8_G128"}] * HUMMING_DEFAULT_MIN_INT8
        ),
    }
    h_ok = evaluate_humming_registry_coverage(
        full_syms,
        ctypes_probe=ok_ctypes,
        manifest_data=ok_manifest,
    )
    check(h_ok["passed"], f"full 711-kernel humming coverage must pass: {h_ok}")

    # Real nvcc --shared `.dynsym` layout: bare launchers are LOCAL (absent from nm -D),
    # while `{c_symbol}_smem_bytes` / `_num_threads` / `_num_ctas_per_sm` are GLOBAL.
    dynsym_only = set(HUMMING_REQUIRED_CABI_SYMBOLS)
    for i in range(HUMMING_DEFAULT_MIN_NVFP4):
        b = f"sm75_humming_nvfp4_dense_n{i}"
        dynsym_only.update({f"{b}_smem_bytes", f"{b}_num_threads", f"{b}_num_ctas_per_sm"})
    for i in range(HUMMING_DEFAULT_MIN_FP8):
        b = f"sm75_humming_fp8_dense_n{i}"
        dynsym_only.update({f"{b}_smem_bytes", f"{b}_num_threads", f"{b}_num_ctas_per_sm"})
    for i in range(HUMMING_DEFAULT_MIN_INT8):
        b = f"sm75_humming_int8_g128_dense_n{i}"
        dynsym_only.update({f"{b}_smem_bytes", f"{b}_num_threads", f"{b}_num_ctas_per_sm"})
    h_dyn = evaluate_humming_registry_coverage(
        dynsym_only,
        ctypes_probe=ok_ctypes,
        manifest_data=ok_manifest,
    )
    check(h_dyn["passed"], f"real .dynsym _smem_bytes-only humming coverage must pass: {h_dyn}")

    # Broken 270-kernel regression: 0 NVFP4, 0 FP8, 268 INT8, skipped=443
    broken_syms = set(HUMMING_REQUIRED_CABI_SYMBOLS) | {
        f"sm75_humming_int8_g128_dense_n{i}" for i in range(HUMMING_DEFAULT_MIN_INT8)
    }
    broken_ctypes = {
        "loaded": True,
        "registered_fp_count": 0,
        "registered_int8_count": HUMMING_DEFAULT_MIN_INT8,
        "canaries": {
            label: {"expected_bm": exp_bm, "observed_bm": 0}
            for label, *_rest, exp_bm in HUMMING_DISPATCH_CANARIES
        },
        "error": None,
    }
    broken_manifest = {
        "skipped_count": 443,
        "skipped": [{"c_symbol": "sm75_humming_nvfp4_dense_n2048_k2048_rs0_sk1", "skip_reason": ""}],
        "generated_fp_count": 0,
        "generated_int8_count": HUMMING_DEFAULT_MIN_INT8,
        "generated": [{"weight_dtype": "INT8_G128"}] * HUMMING_DEFAULT_MIN_INT8,
    }
    h_bad = evaluate_humming_registry_coverage(
        broken_syms,
        ctypes_probe=broken_ctypes,
        manifest_data=broken_manifest,
    )
    check(not h_bad["passed"], "270-kernel 0-NVFP4/0-FP8 humming regression MUST fail")
    check(len(h_bad["failed_canaries"]) == len(HUMMING_DISPATCH_CANARIES), f"all canaries must fail on 0-FP table: {h_bad}")

    # Narrow profile override (--humming-min-nvfp4 0 --humming-min-fp8 0) passes INT8-only build with 0 skips
    narrow_manifest = {
        "skipped_count": 0,
        "skipped": [],
        "generated_fp_count": 0,
        "generated_int8_count": HUMMING_DEFAULT_MIN_INT8,
        "generated": [{"weight_dtype": "INT8_G128"}] * HUMMING_DEFAULT_MIN_INT8,
    }
    h_narrow = evaluate_humming_registry_coverage(
        broken_syms,
        min_nvfp4=0,
        min_fp8=0,
        min_int8=HUMMING_DEFAULT_MIN_INT8,
        ctypes_probe={"loaded": True, "registered_fp_count": 0, "registered_int8_count": HUMMING_DEFAULT_MIN_INT8, "canaries": {}, "error": None},
        manifest_data=narrow_manifest,
    )
    check(h_narrow["passed"], f"narrow INT8-only floor override must pass: {h_narrow}")

    # Missing required C-ABI symbol must fail
    missing_syms = full_syms - {"sm75_humming_gemm_bm"}
    h_miss = evaluate_humming_registry_coverage(missing_syms, ctypes_probe=ok_ctypes, manifest_data=ok_manifest)
    check(not h_miss["passed"] and "sm75_humming_gemm_bm" in h_miss["missing_cabi_symbols"], "missing sm75_humming_gemm_bm must fail")

    check(parse_args(["--humming-min-nvfp4", "0", "--humming-min-fp8", "0", "--humming-min-int8", "0"]).humming_min_nvfp4 == 0, "--humming-min-* flag parse failed")

    check(main(["--strict", "--max-cu-loc", str(MAX_NEW_CU_LOC + 1), "--hygiene-only"]) == 2, "--strict must reject --max-cu-loc > 1500")

    if failures:
        print("[FAIL] tier0_gate.py --self-test failed:")
        for item in failures:
            print(f"  - {item}")
        return 1
    print("[PASS] tier0_gate.py --self-test: all 5 gate checks + C-403 contracts verified (AOT=0/0, Humming LOCAL=0 STACK<=96, SMEM, ratchet hygiene, 18-profile matrix intact).")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="VLLM-SM75-RT Tier 0 Static, Binary & 18-Profile Config Matrix Gate"
    )
    p.add_argument("--aot-so", type=Path, help="Path to libvllm_sm75_aot.so (strict LOCAL+STACK == 0 B)")
    p.add_argument(
        "--humming-so",
        type=Path,
        help="Optional path to libhumming_sm75_aot.so (strict LOCAL == 0 B, LOCAL+STACK <= 96 B)",
    )
    p.add_argument(
        "--humming-manifest",
        type=Path,
        help="Optional path to humming_aot_manifest.json for skipped_count==0 and per-family consistency verification",
    )
    p.add_argument(
        "--humming-min-nvfp4",
        type=int,
        default=HUMMING_DEFAULT_MIN_NVFP4,
        help=f"Minimum exported NVFP4 Humming launcher symbols under --strict (default: {HUMMING_DEFAULT_MIN_NVFP4})",
    )
    p.add_argument(
        "--humming-min-fp8",
        type=int,
        default=HUMMING_DEFAULT_MIN_FP8,
        help=f"Minimum exported FP8 Humming launcher symbols under --strict (default: {HUMMING_DEFAULT_MIN_FP8})",
    )
    p.add_argument(
        "--humming-min-int8",
        type=int,
        default=HUMMING_DEFAULT_MIN_INT8,
        help=f"Minimum exported INT8_G128 Humming launcher symbols under --strict (default: {HUMMING_DEFAULT_MIN_INT8})",
    )
    p.add_argument(
        "--sm75-rt-bin",
        type=Path,
        help="Optional path to compiled sm75-rt binary (ldd + 18-profile --check-config)",
    )
    p.add_argument(
        "--aot-max-spill",
        type=int,
        default=0,
        help="Maximum allowed LOCAL+STACK bytes per kernel in libvllm_sm75_aot.so (default: 0)",
    )
    p.add_argument(
        "--humming-max-local",
        type=int,
        default=HUMMING_DEFAULT_MAX_LOCAL_BYTES,
        help=f"Strict maximum allowed LOCAL bytes per Humming kernel (default: {HUMMING_DEFAULT_MAX_LOCAL_BYTES})",
    )
    p.add_argument(
        "--humming-max-spill",
        type=int,
        default=HUMMING_DEFAULT_MAX_SPILL_BYTES,
        help=f"Maximum allowed LOCAL+STACK bytes per Humming kernel (default: {HUMMING_DEFAULT_MAX_SPILL_BYTES})",
    )
    p.add_argument(
        "--max-smem-bytes",
        type=int,
        default=SM75_MAX_STATIC_SMEM_BYTES,
        help=f"Hard SM75 static SMEM ceiling in bytes per kernel (default: {SM75_MAX_STATIC_SMEM_BYTES})",
    )
    p.add_argument(
        "--smem-warn-bytes",
        type=int,
        default=SM75_SMEM_WARN_BYTES,
        help=f"Warning threshold for static SMEM in bytes per kernel (default: {SM75_SMEM_WARN_BYTES})",
    )
    p.add_argument(
        "--fail-on-smem-warn",
        action="store_true",
        help="Fail the gate if any kernel exceeds --smem-warn-bytes",
    )
    p.add_argument(
        "--max-cu-loc",
        type=int,
        default=MAX_NEW_CU_LOC,
        help=f"Maximum allowed LOC for new/non-legacy .cu files (default: {MAX_NEW_CU_LOC})",
    )
    p.add_argument(
        "--strict",
        action="store_true",
        help="Enforce strict v0.3.0 policy (AOT LOCAL+STACK=0, Humming LOCAL=0 and STACK<=96)",
    )
    p.add_argument(
        "--rt-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Path to rt/ directory for CRLF, __pycache__, .cu LOC ratchet, and extern \"C\" hygiene check",
    )
    p.add_argument(
        "--hygiene-only",
        action="store_true",
        help="Run only Check 5 static source-tree & ratchet hygiene checks (no GPU/cuobjdump/ldd required)",
    )
    p.add_argument(
        "--contracts-v022-only",
        "--contracts-beta12-only",
        dest="contracts_beta12_only",
        action="store_true",
        help="Run only Check 5f static v0.2.2 release contracts (for staged Standard container verification without Ultra sources)",
    )
    p.add_argument(
        "--skip-hygiene",
        action="store_true",
        help="Skip Check 5 source tree hygiene check (useful inside staged container builds)",
    )
    p.add_argument("--json-report", type=Path, help="Write structured JSON report to this path")
    p.add_argument(
        "--self-test",
        action="store_true",
        help="Run offline unit self-tests on all Tier 0 gate validators and exit",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        return run_self_test()

    if args.hygiene_only and args.skip_hygiene:
        print("[TIER0][FAIL] --hygiene-only and --skip-hygiene cannot be combined.", file=sys.stderr)
        return 2
    if args.contracts_beta12_only and (args.hygiene_only or args.skip_hygiene):
        print(
            "[TIER0][FAIL] --contracts-beta12-only cannot be combined with --hygiene-only or --skip-hygiene.",
            file=sys.stderr,
        )
        return 2

    for flag, val in (
        ("--aot-max-spill", args.aot_max_spill),
        ("--humming-max-local", args.humming_max_local),
        ("--humming-max-spill", args.humming_max_spill),
        ("--humming-min-nvfp4", args.humming_min_nvfp4),
        ("--humming-min-fp8", args.humming_min_fp8),
        ("--humming-min-int8", args.humming_min_int8),
        ("--max-smem-bytes", args.max_smem_bytes),
        ("--smem-warn-bytes", args.smem_warn_bytes),
        ("--max-cu-loc", args.max_cu_loc),
    ):
        if val < 0:
            print(f"[TIER0][FAIL] {flag} must be >= 0 (got {val}).", file=sys.stderr)
            return 2

    if args.strict and (
        args.aot_max_spill != 0
        or args.humming_max_local != HUMMING_DEFAULT_MAX_LOCAL_BYTES
        or args.humming_max_spill > HUMMING_DEFAULT_MAX_SPILL_BYTES
        or args.max_cu_loc > MAX_NEW_CU_LOC
    ):
        print(
            f"[TIER0][FAIL] --strict requires --aot-max-spill=0, "
            f"--humming-max-local={HUMMING_DEFAULT_MAX_LOCAL_BYTES}, "
            f"--humming-max-spill<={HUMMING_DEFAULT_MAX_SPILL_BYTES}, and "
            f"--max-cu-loc<={MAX_NEW_CU_LOC}.",
            file=sys.stderr,
        )
        return 2

    report: dict[str, Any] = {
        "gate": "tier0",
        "strict": bool(args.strict),
        "passed": True,
        "checks": {},
    }

    def record(key: str, result: dict[str, Any]) -> None:
        report["checks"][key] = result
        status = "PASS" if result.get("passed") else "FAIL"
        detail = result.get("error") or "ok"
        print(f"[TIER0][{status}] {key}: {detail}", flush=True)
        for w in result.get("warnings", ()):
            print(f"[TIER0][WARN] {key}: {w}", flush=True)
        if not result.get("passed"):
            for v in result.get("local_violations", ()):
                if isinstance(v, dict) and "local_bytes" in v:
                    print(f"[TIER0][DETAIL] {key} local: {format_kernel_violation(v)}", flush=True)
            for v in result.get("violations", ()):
                if isinstance(v, dict) and "local_bytes" in v:
                    print(f"[TIER0][DETAIL] {key} spill: {format_kernel_violation(v)}", flush=True)
            for v in result.get("smem_violations", ()):
                if isinstance(v, dict) and "local_bytes" in v:
                    print(f"[TIER0][DETAIL] {key} smem: {format_kernel_violation(v)}", flush=True)
            report["passed"] = False

    if not args.hygiene_only and not args.contracts_beta12_only:
        # Check 1, 2, 3 on libvllm_sm75_aot.so
        if args.aot_so is not None:
            record("check1_elf_arch_aot_so", check_elf_arch(args.aot_so))
            record(
                "check2_zero_spill_aot_so",
                check_zero_spill(
                    args.aot_so,
                    max_spill_bytes=args.aot_max_spill,
                    strict_max_local_bytes=0,
                    max_smem_bytes=args.max_smem_bytes,
                    smem_warn_bytes=args.smem_warn_bytes,
                    fail_on_smem_warn=args.fail_on_smem_warn,
                    required_kernels=(
                        (C403_REQUIRED_DEVICE_KERNELS + BETA9_REQUIRED_DEVICE_KERNELS)
                        if args.strict
                        else ()
                    ),
                ),
            )
            if args.strict:
                record("check2b_c403_abi_symbols_aot_so", check_c403_binary_symbols(args.aot_so))
                record("check2c_beta9_abi_symbols_aot_so", check_beta9_binary_symbols(args.aot_so))
                record("check2d_beta10_abi_symbols_aot_so", check_beta10_binary_symbols(args.aot_so))
                record("check2e_beta11_abi_symbols_aot_so", check_beta11_binary_symbols(args.aot_so))
            record(
                "check3_ldd_aot_so",
                check_ldd_zero_python_torch(args.aot_so, require_shared_cudart=args.strict),
            )

        # Check 1, 2, 2f, 3 on libhumming_sm75_aot.so
        if args.humming_so is not None:
            record("check1_elf_arch_humming_so", check_elf_arch(args.humming_so))
            record(
                "check2_zero_spill_humming_so",
                check_zero_spill(
                    args.humming_so,
                    max_spill_bytes=args.humming_max_spill,
                    strict_max_local_bytes=args.humming_max_local,
                    max_smem_bytes=args.max_smem_bytes,
                    smem_warn_bytes=args.smem_warn_bytes,
                    fail_on_smem_warn=args.fail_on_smem_warn,
                ),
            )
            if args.strict or args.humming_manifest is not None:
                record(
                    "check2f_humming_registry_coverage",
                    check_humming_registry_coverage(
                        args.humming_so,
                        manifest_path=args.humming_manifest,
                        min_nvfp4=args.humming_min_nvfp4,
                        min_fp8=args.humming_min_fp8,
                        min_int8=args.humming_min_int8,
                    ),
                )
            record(
                "check3_ldd_humming_so",
                check_ldd_zero_python_torch(args.humming_so, require_shared_cudart=args.strict),
            )

        # Check 3 & Check 4 on sm75-rt binary
        if args.sm75_rt_bin is not None:
            record("check3_ldd_sm75_rt_bin", check_ldd_zero_python_torch(args.sm75_rt_bin))
            record("check4_config_matrix_18", check_config_matrix(args.sm75_rt_bin))

    # Check 5 Source Tree & Ratchet Hygiene + Static Release Contracts
    if args.contracts_beta12_only:
        record(
            "check5f_beta12_contracts",
            check_beta12_contracts(args.rt_root),
        )
    elif args.hygiene_only or not args.skip_hygiene:
        record(
            "check5_source_tree_hygiene",
            check_source_hygiene(args.rt_root, max_cu_loc=args.max_cu_loc),
        )
        record(
            "check5b_c403_kernel_contracts",
            check_c403_kernel_contracts(args.rt_root, max_cu_loc=args.max_cu_loc),
        )
        record(
            "check5c_beta9_kernel_contracts",
            check_beta9_kernel_contracts(args.rt_root, max_cu_loc=args.max_cu_loc),
        )
        record(
            "check5d_beta10_contracts",
            check_beta10_contracts(args.rt_root, max_cu_loc=args.max_cu_loc),
        )
        record(
            "check5e_beta11_contracts",
            check_beta11_contracts(args.rt_root, max_cu_loc=args.max_cu_loc),
        )
        record(
            "check5f_beta12_contracts",
            check_beta12_contracts(args.rt_root),
        )

    if not report["checks"]:
        print(
            "[TIER0][FAIL] No checks selected. Provide --aot-so / --humming-so / --sm75-rt-bin or omit --skip-hygiene.",
            file=sys.stderr,
        )
        return 2

    if args.json_report:
        args.json_report.parent.mkdir(parents=True, exist_ok=True)
        args.json_report.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )

    passed_n = sum(1 for c in report["checks"].values() if c.get("passed"))
    total_n = len(report["checks"])
    overall = "PASS" if report["passed"] else "FAIL"
    print(f"[TIER0] Overall={overall} ({passed_n}/{total_n} checks passed)", flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
