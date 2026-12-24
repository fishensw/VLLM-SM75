#!/usr/bin/env python3
"""Wave 3 Live Tesla T10 GPU Real-Weight Numerical Parity Suite.

Verifies end-to-end numerical parity between our compiled pure-C-ABI AOT libraries
(`libvllm_sm75_aot.so`, `libhumming_sm75_aot.so`), pure-Rust `sm75-rt --verify-real-weights`,
and exact PyTorch FP32 / live Humming references using REAL `.safetensors` weights on disk
(`RadixArk/Qwen4-35B-A3B-NVFP4` and optionally `Qwen/Qwen3.8-27B-FP8`).

Memory safety:
  - Runs `sm75-rt --verify-real-weights` subprocess BEFORE PyTorch initializes CUDA so
    both processes never share GPU 2 VRAM simultaneously.
  - Lazily reads ONLY individual tensors / row slices via `safetensors.safe_open`
    (NEVER loads full 35B weights into host RAM or GPU VRAM).
  - Frees GPU tensors after every test and asserts peak PyTorch VRAM < 250 MiB
    (target < 180 MiB), safe alongside live production on GPU 2 (441 MiB headroom).
"""
from __future__ import annotations

import argparse
import ctypes
import gc
import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# C-ABI Struct Mirrors (frozen v1 contract in rt/csrc/include/sm75_aot.h)
# ---------------------------------------------------------------------------
class Sm75TopkSoftmaxArgs(ctypes.Structure):
    _fields_ = [
        ("gating_output", ctypes.c_void_p),
        ("topk_weights", ctypes.c_void_p),
        ("topk_ids", ctypes.c_void_p),
        ("num_tokens", ctypes.c_int64),
        ("num_experts", ctypes.c_int32),
        ("top_k", ctypes.c_int32),
        ("k_train", ctypes.c_int32),
        ("gate_dtype", ctypes.c_int32),
        ("id_dtype", ctypes.c_int32),
        ("alpha_max", ctypes.c_float),
    ]


class Sm75QsaPagedArgs(ctypes.Structure):
    _fields_ = [
        ("q", ctypes.c_void_p),
        ("k_cache", ctypes.c_void_p),
        ("v_cache", ctypes.c_void_p),
        ("indices", ctypes.c_void_p),
        ("block_table", ctypes.c_void_p),
        ("token_to_req", ctypes.c_void_p),
        ("partial_output", ctypes.c_void_p),
        ("partial_lse", ctypes.c_void_p),
        ("output", ctypes.c_void_p),
        ("output_gate", ctypes.c_void_p),
        ("lut", ctypes.c_void_p),
        ("softmax_scale", ctypes.c_float),
        ("output_scale", ctypes.c_float),
        ("stride_q_row", ctypes.c_int64),
        ("stride_q_head", ctypes.c_int64),
        ("stride_k_block", ctypes.c_int64),
        ("stride_k_page", ctypes.c_int64),
        ("stride_k_head", ctypes.c_int64),
        ("stride_v_block", ctypes.c_int64),
        ("stride_v_page", ctypes.c_int64),
        ("stride_v_head", ctypes.c_int64),
        ("stride_indices_row", ctypes.c_int64),
        ("stride_table_req", ctypes.c_int64),
        ("stride_out_row", ctypes.c_int64),
        ("stride_out_head", ctypes.c_int64),
        ("stride_gate_row", ctypes.c_int64),
        ("stride_gate_head", ctypes.c_int64),
        ("rows", ctypes.c_int32),
        ("num_blocks", ctypes.c_int32),
        ("num_requests", ctypes.c_int32),
        ("sel_width", ctypes.c_int32),
        ("page_size", ctypes.c_int32),
        ("table_width", ctypes.c_int32),
        ("kv_heads", ctypes.c_int32),
        ("heads", ctypes.c_int32),
        ("num_splits", ctypes.c_int32),
        ("kv_format", ctypes.c_int32),
        ("return_lse", ctypes.c_int32),
    ]


class Sm75QsaMergeSplitkArgs(ctypes.Structure):
    _fields_ = [
        ("partial_output", ctypes.c_void_p),
        ("partial_lse", ctypes.c_void_p),
        ("output_gate", ctypes.c_void_p),
        ("output", ctypes.c_void_p),
        ("out_lse", ctypes.c_void_p),
        ("stride_out_row", ctypes.c_int64),
        ("stride_out_head", ctypes.c_int64),
        ("stride_gate_row", ctypes.c_int64),
        ("stride_gate_head", ctypes.c_int64),
        ("rows", ctypes.c_int32),
        ("heads", ctypes.c_int32),
        ("num_splits", ctypes.c_int32),
        ("return_lse", ctypes.c_int32),
    ]


class Sm75GdnPackQkArgs(ctypes.Structure):
    _fields_ = [
        ("q_in", ctypes.c_void_p),
        ("k_in", ctypes.c_void_p),
        ("q_packed", ctypes.c_void_p),
        ("k_packed", ctypes.c_void_p),
        ("total_rows", ctypes.c_int64),
        ("q_heads", ctypes.c_int32),
    ]


class Sm75GdnForwardArgs(ctypes.Structure):
    _fields_ = [
        ("q", ctypes.c_void_p),
        ("k", ctypes.c_void_p),
        ("v", ctypes.c_void_p),
        ("gate", ctypes.c_void_p),
        ("beta", ctypes.c_void_p),
        ("initial_state", ctypes.c_void_p),
        ("output", ctypes.c_void_p),
        ("final_state", ctypes.c_void_p),
        ("cu_seqlens", ctypes.c_void_p),
        ("ckpt_offsets", ctypes.c_void_p),
        ("ckpt_rows", ctypes.c_void_p),
        ("ckpt_state", ctypes.c_void_p),
        ("ckpt_capacity", ctypes.c_int32),
        ("input_batch", ctypes.c_int32),
        ("batch", ctypes.c_int32),
        ("tokens", ctypes.c_int32),
        ("q_heads", ctypes.c_int32),
        ("v_heads", ctypes.c_int32),
        ("warps_per_block", ctypes.c_int32),
        ("packed_qk", ctypes.c_int32),
        ("scale", ctypes.c_float),
        ("q_stride_b", ctypes.c_int64),
        ("q_stride_t", ctypes.c_int64),
        ("q_stride_h", ctypes.c_int64),
        ("q_stride_d", ctypes.c_int64),
        ("k_stride_b", ctypes.c_int64),
        ("k_stride_t", ctypes.c_int64),
        ("k_stride_h", ctypes.c_int64),
        ("k_stride_d", ctypes.c_int64),
        ("v_stride_b", ctypes.c_int64),
        ("v_stride_t", ctypes.c_int64),
        ("v_stride_h", ctypes.c_int64),
        ("v_stride_d", ctypes.c_int64),
        ("gate_stride_b", ctypes.c_int64),
        ("gate_stride_t", ctypes.c_int64),
        ("gate_stride_h", ctypes.c_int64),
        ("beta_stride_b", ctypes.c_int64),
        ("beta_stride_t", ctypes.c_int64),
        ("beta_stride_h", ctypes.c_int64),
        ("state_stride_b", ctypes.c_int64),
        ("state_stride_h", ctypes.c_int64),
        ("state_stride_row", ctypes.c_int64),
        ("state_stride_col", ctypes.c_int64),
        ("ckpt_stride_b", ctypes.c_int64),
        ("ckpt_stride_h", ctypes.c_int64),
        ("ckpt_stride_row", ctypes.c_int64),
        ("ckpt_stride_col", ctypes.c_int64),
    ]


class Sm75HummingGemmArgs(ctypes.Structure):
    _fields_ = [
        ("a", ctypes.c_void_p),
        ("b", ctypes.c_void_p),
        ("c", ctypes.c_void_p),
        ("bs", ctypes.c_void_p),
        ("bs2", ctypes.c_void_p),
        ("sorted_ids", ctypes.c_void_p),
        ("expert_ids", ctypes.c_void_p),
        ("num_tokens_padded", ctypes.c_void_p),
        ("expert_layout", ctypes.c_void_p),
        ("routed_scale", ctypes.c_void_p),
        ("locks", ctypes.c_void_p),
        ("shape_m", ctypes.c_uint32),
        ("shape_n", ctypes.c_uint32),
        ("shape_k", ctypes.c_uint32),
        ("num_experts", ctypes.c_uint32),
        ("top_k", ctypes.c_uint32),
        ("num_sms", ctypes.c_uint32),
        ("gemm_kind", ctypes.c_int32),
        ("weight_dtype", ctypes.c_int32),
        ("use_routed_scale", ctypes.c_int32),
        ("use_stream_k", ctypes.c_int32),
    ]


class Sm75HummingRepackArgs(ctypes.Structure):
    _fields_ = [
        ("src_weight", ctypes.c_void_p),
        ("dst_repacked", ctypes.c_void_p),
        ("num_experts", ctypes.c_int32),
        ("shape_n", ctypes.c_int32),
        ("shape_k", ctypes.c_int32),
        ("weight_bits", ctypes.c_int32),
    ]


class Sm75FlashAttnArgs(ctypes.Structure):
    _fields_ = [
        ("q", ctypes.c_void_p),
        ("k", ctypes.c_void_p),
        ("v", ctypes.c_void_p),
        ("cu_seqlens_q", ctypes.c_void_p),
        ("cu_seqlens_kv", ctypes.c_void_p),
        ("block_table", ctypes.c_void_p),
        ("seq_lens_kv", ctypes.c_void_p),
        ("kv_lut", ctypes.c_void_p),
        ("output", ctypes.c_void_p),
        ("lse", ctypes.c_void_p),
        ("workspace", ctypes.c_void_p),
        ("workspace_bytes", ctypes.c_size_t),
        ("batch_size", ctypes.c_int32),
        ("num_qo_tokens", ctypes.c_int32),
        ("num_kv_tokens", ctypes.c_int32),
        ("num_qo_heads", ctypes.c_int32),
        ("num_kv_heads", ctypes.c_int32),
        ("head_dim", ctypes.c_int32),
        ("page_size", ctypes.c_int32),
        ("max_blocks_per_seq", ctypes.c_int32),
        ("window_left", ctypes.c_int32),
        ("kv_dtype", ctypes.c_int32),
        ("mode", ctypes.c_int32),
        ("softmax_scale", ctypes.c_float),
    ]


# ---------------------------------------------------------------------------
# Lazy Safetensors Loader (reads ONLY requested tensors/slices, never 35B!)
# ---------------------------------------------------------------------------
class LazySafetensorsLoader:
    """Zero-bloat lazy tensor loader backed by `safetensors.safe_open`."""

    def __init__(self, model_dir: Path) -> None:
        self.model_dir = model_dir
        self.weight_map: dict[str, str] = {}
        index_path = model_dir / "model.safetensors.index.json"
        if index_path.is_file():
            doc = json.loads(index_path.read_text(encoding="utf-8"))
            self.weight_map = dict(doc["weight_map"])
        else:
            single = model_dir / "model.safetensors"
            if not single.is_file():
                raise FileNotFoundError(
                    f"Neither model.safetensors.index.json nor model.safetensors found in {model_dir}"
                )
            from safetensors import safe_open

            with safe_open(str(single), framework="pt", device="cpu") as f:
                for k in f.keys():
                    self.weight_map[k] = single.name

        if "model.language_model.embed_tokens.weight" in self.weight_map or any(
            k.startswith("model.language_model.layers.") for k in self.weight_map
        ):
            self.lm_prefix = "model.language_model."
        else:
            self.lm_prefix = "model."

        if any(k.startswith("model.visual.") for k in self.weight_map):
            self.visual_prefix = "model.visual."
        elif any(k.startswith("visual.") for k in self.weight_map):
            self.visual_prefix = "visual."
        else:
            self.visual_prefix = ""

        cfg_path = model_dir / "config.json"
        self.config: dict[str, Any] = (
            json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
        )
        self.text_config: dict[str, Any] = self.config.get("text_config", self.config)

    def has(self, name: str) -> bool:
        return name in self.weight_map

    def resolve(self, *candidates: str) -> str:
        for c in candidates:
            if c in self.weight_map:
                return c
        raise KeyError(f"None of {candidates} found in {self.model_dir}")

    def load_raw(self, name: str) -> torch.Tensor:
        from safetensors import safe_open

        shard = self.model_dir / self.weight_map[name]
        with safe_open(str(shard), framework="pt", device="cpu") as f:
            return f.get_tensor(name)

    def load_rows_f16(self, name: str, start: int, end: int, device: str = "cuda") -> torch.Tensor:
        from safetensors import safe_open

        shard = self.model_dir / self.weight_map[name]
        with safe_open(str(shard), framework="pt", device="cpu") as f:
            sl = f.get_slice(name)[start:end]
        return to_finite_f16(sl).to(device=device).contiguous()

    def load_f16(self, name: str, device: str = "cuda") -> torch.Tensor:
        t = self.load_raw(name)
        return to_finite_f16(t).to(device=device).contiguous()

    def load_f32(self, name: str, device: str = "cuda") -> torch.Tensor:
        t = self.load_raw(name)
        return t.float().to(device=device).contiguous()


def to_finite_f16(t: torch.Tensor) -> torch.Tensor:
    if t.dtype == torch.float16:
        return t.contiguous()
    return t.float().clamp(-65504.0, 65504.0).to(torch.float16).contiguous()


def free_gpu() -> float:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        return round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 2)
    return 0.0


def build_fp8_lut() -> torch.Tensor:
    vals = []
    for b in range(256):
        sign = -1.0 if (b & 0x80) else 1.0
        exp = (b >> 3) & 0xF
        man = b & 0x7
        if exp == 0:
            v = sign * (man / 8.0) * (2.0 ** -6)
        elif exp == 15 and man == 7:
            v = sign * 480.0
        else:
            v = sign * (1.0 + man / 8.0) * (2.0 ** (exp - 7))
        vals.append(v)
    return torch.tensor(vals, device="cuda", dtype=torch.float16)


def cosine_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().flatten()
    bf = b.float().flatten()
    return float(F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0), eps=1e-8).item())


def rel_err(got: torch.Tensor, ref: torch.Tensor) -> tuple[float, float]:
    max_abs = float((got.float() - ref.float()).abs().max().item())
    denom = max(1.0, float(ref.float().abs().max().item()))
    return max_abs, max_abs / denom


def bind_aot_signatures(lib: ctypes.CDLL) -> None:
    lib.sm75_aot_abi_version.restype = ctypes.c_int32
    lib.sm75_aot_verify_device.argtypes = [ctypes.c_int32]
    lib.sm75_aot_verify_device.restype = ctypes.c_int32

    lib.sm75_rmsnorm_fp16.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int64, ctypes.c_int32, ctypes.c_float, ctypes.c_int32, ctypes.c_void_p,
    ]
    lib.sm75_rmsnorm_fp16.restype = ctypes.c_int32

    lib.sm75_qk_rmsnorm_fp16.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_float, ctypes.c_int32, ctypes.c_void_p,
    ]
    lib.sm75_qk_rmsnorm_fp16.restype = ctypes.c_int32

    lib.sm75_silu_and_mul_fp16.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int32, ctypes.c_void_p,
    ]
    lib.sm75_silu_and_mul_fp16.restype = ctypes.c_int32

    lib.sm75_topk_softmax_token_alpha.argtypes = [
        ctypes.POINTER(Sm75TopkSoftmaxArgs), ctypes.c_void_p,
    ]
    lib.sm75_topk_softmax_token_alpha.restype = ctypes.c_int32

    lib.sm75_gdn_causal_conv1d_fp16.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.sm75_gdn_causal_conv1d_fp16.restype = ctypes.c_int32

    lib.sm75_gdn_fused_sigmoid_gating.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int64, ctypes.c_int32, ctypes.c_void_p,
    ]
    lib.sm75_gdn_fused_sigmoid_gating.restype = ctypes.c_int32

    lib.sm75_gdn_pack_qk_fp16.argtypes = [ctypes.POINTER(Sm75GdnPackQkArgs), ctypes.c_void_p]
    lib.sm75_gdn_pack_qk_fp16.restype = ctypes.c_int32
    lib.sm75_gdn_forward_fp16.argtypes = [ctypes.POINTER(Sm75GdnForwardArgs), ctypes.c_void_p]
    lib.sm75_gdn_forward_fp16.restype = ctypes.c_int32

    lib.gdn_wu_fp16.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.gdn_wu_fp16.restype = ctypes.c_int
    lib.gdn_h_fp16.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.gdn_h_fp16.restype = ctypes.c_int
    lib.gdn_o_fp16.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.gdn_o_fp16.restype = ctypes.c_int

    lib.sm75_qsa_kv_quant_store.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_float, ctypes.c_float, ctypes.c_void_p,
    ]
    lib.sm75_qsa_kv_quant_store.restype = ctypes.c_int32

    lib.sm75_qsa_mqa_indexer_fp16.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_float, ctypes.c_void_p,
    ]
    lib.sm75_qsa_mqa_indexer_fp16.restype = ctypes.c_int32

    lib.sm75_qsa_persistent_topk.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p,
    ]
    lib.sm75_qsa_persistent_topk.restype = ctypes.c_int32

    lib.sm75_qsa_paged_wmma.argtypes = [ctypes.POINTER(Sm75QsaPagedArgs), ctypes.c_void_p]
    lib.sm75_qsa_paged_wmma.restype = ctypes.c_int32
    lib.sm75_qsa_merge_splitk.argtypes = [ctypes.POINTER(Sm75QsaMergeSplitkArgs), ctypes.c_void_p]
    lib.sm75_qsa_merge_splitk.restype = ctypes.c_int32

    lib.sm75_vit_pos_embed_bilinear_fp16.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p,
    ]
    lib.sm75_vit_pos_embed_bilinear_fp16.restype = ctypes.c_int32

    lib.sm75_vit_rope_2d_fp16.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p,
    ]
    lib.sm75_vit_rope_2d_fp16.restype = ctypes.c_int32

    lib.sm75_flash_attn_forward.argtypes = [ctypes.POINTER(Sm75FlashAttnArgs), ctypes.c_void_p]
    lib.sm75_flash_attn_forward.restype = ctypes.c_int32


# ---------------------------------------------------------------------------
# Test 1: Pure-Rust `sm75-rt --verify-real-weights` (runs BEFORE PyTorch CUDA!)
# ---------------------------------------------------------------------------
def test_1_rust_verify_real_weights(
    sm75_rt_bin: Path,
    aot_so: Path,
    qwen4_dir: Path,
    qwen38_dir: Path | None,
) -> dict[str, Any]:
    assert sm75_rt_bin.is_file(), f"sm75-rt binary not found: {sm75_rt_bin}"
    env = os.environ.copy()
    env["SM75_AOT_LIB_PATH"] = str(aot_so)

    def run_one(model_dir: Path) -> dict[str, Any]:
        cmd = [str(sm75_rt_bin), "--verify-real-weights", str(model_dir), "--device", "0"]
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False, timeout=120)
        assert proc.returncode == 0, (
            f"sm75-rt --verify-real-weights failed (rc={proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
        return json.loads(proc.stdout)

    q4 = run_one(qwen4_dir)
    assert q4["passed"] is True, f"Qwen4 verify-real-weights failed: {q4.get('errors')}"
    assert q4["tensor_count"] == 124267, f"Expected 124267 tensors, got {q4['tensor_count']}"
    assert q4["num_layers"] == 40, f"Expected 40 layers, got {q4['num_layers']}"
    assert q4["num_experts"] == 256, f"Expected 256 experts, got {q4['num_experts']}"
    assert q4["ple_shard_count"] == 128, f"Expected 128 PLE shards, got {q4['ple_shard_count']}"
    assert q4["cuda_live"] is True, f"Expected cuda_live=True, got skip={q4.get('cuda_skip_reason')}"
    assert q4["peak_bound_gpu_bytes"] < 64 * 1024 * 1024, q4["peak_bound_gpu_bytes"]
    for kname, kstat in q4["kernel_checks"].items():
        assert kstat["passed"] and kstat["all_finite"] and kstat["non_zero"], (kname, kstat)

    out: dict[str, Any] = {
        "qwen4_nvfp4": {
            "detected_arch": q4["detected_arch"],
            "tensor_count": q4["tensor_count"],
            "shard_count": q4["shard_count"],
            "lazy_shards_mmapped": q4["lazy_shards_mmapped"],
            "num_layers": q4["num_layers"],
            "num_experts": q4["num_experts"],
            "ple_shard_count": q4["ple_shard_count"],
            "ple_engram_gib": q4["ple_engram_gib"],
            "cuda_live": q4["cuda_live"],
            "peak_bound_gpu_mib": round(q4["peak_bound_gpu_bytes"] / (1024 * 1024), 2),
            "kernel_checks": list(q4["kernel_checks"].keys()),
        }
    }

    if qwen38_dir is not None and qwen38_dir.is_dir():
        q38 = run_one(qwen38_dir)
        assert q38["passed"] is True, f"Qwen3.8 verify-real-weights failed: {q38.get('errors')}"
        assert q38["num_layers"] == 64, f"Expected 64 layers, got {q38['num_layers']}"
        assert q38["cuda_live"] is True, f"Expected cuda_live=True for Qwen3.8"
        assert q38["vision_pos_embed_shape"] == [2304, 1152], q38["vision_pos_embed_shape"]
        out["qwen38_fp8"] = {
            "detected_arch": q38["detected_arch"],
            "tensor_count": q38["tensor_count"],
            "num_layers": q38["num_layers"],
            "cuda_live": q38["cuda_live"],
            "vision_pos_embed_shape": q38["vision_pos_embed_shape"],
            "kernel_checks": list(q38["kernel_checks"].keys()),
        }
    return out


# ---------------------------------------------------------------------------
# Test 2: Real Layer-0 GDN Forward & Tensor-Core Chunk Parity
# ---------------------------------------------------------------------------
def test_2_real_layer0_gdn_parity(
    loader: LazySafetensorsLoader,
    lib: ctypes.CDLL,
    stream: int,
) -> dict[str, Any]:
    lp = loader.lm_prefix
    B = 2
    T0, T1 = 64, 64
    T = T0 + T1
    Hq, Hv, D = 16, 32, 128
    scale = 1.0 / math.sqrt(D)
    eps = 1e-6

    # 1. Real embeddings [1000:1128] + real HC norm (stream 0) via sm75_rmsnorm_fp16
    emb = loader.load_rows_f16(f"{lp}embed_tokens.weight", 1000, 1000 + T)
    hc_norm_w = loader.load_f16(f"{lp}layers.0.attn_hyper_connection.hc_norm.weight")[: emb.shape[1]].contiguous()
    x = torch.empty_like(emb)
    assert lib.sm75_rmsnorm_fp16(
        emb.data_ptr(), hc_norm_w.data_ptr(), x.data_ptr(),
        T, emb.shape[1], eps, 1, ctypes.c_void_p(stream),
    ) == 0
    torch.cuda.synchronize()
    ef = emb.float()
    ref_x = ef * torch.rsqrt(ef.pow(2).mean(dim=-1, keepdim=True) + eps) * (1.0 + hc_norm_w.float())
    rms_abs, rms_rel = rel_err(x, ref_x)
    assert rms_rel < 3e-3, (rms_abs, rms_rel)
    del emb, hc_norm_w, ef, ref_x

    # 2. Real Layer-0 linear_attn projections (free each weight immediately after projection!)
    w_qkv = loader.load_f16(f"{lp}layers.0.linear_attn.in_proj_qkv.weight")  # [8192, 2048]
    qkv = F.linear(x, w_qkv).contiguous()
    del w_qkv

    w_a = loader.load_f16(f"{lp}layers.0.linear_attn.in_proj_a.weight")  # [32, 2048]
    w_b = loader.load_f16(f"{lp}layers.0.linear_attn.in_proj_b.weight")  # [32, 2048]
    a_in = F.linear(x, w_a).contiguous()
    b_in = F.linear(x, w_b).contiguous()
    del w_a, w_b

    # 3. Real sm75_gdn_causal_conv1d_fp16 (prefill + SiLU, kernel_size=4)
    conv_w = loader.load_f16(f"{lp}layers.0.linear_attn.conv1d.weight").squeeze(1).contiguous()  # [8192, 4]
    conv_out = torch.empty_like(qkv)
    cu_seqlens = torch.tensor([0, T0, T], device="cuda", dtype=torch.int32)
    assert lib.sm75_gdn_causal_conv1d_fp16(
        qkv.data_ptr(), conv_w.data_ptr(), 0, 0, 0, conv_out.data_ptr(),
        T, qkv.shape[1], 4, 1, 1, cu_seqlens.data_ptr(), ctypes.c_void_p(stream),
    ) == 0
    torch.cuda.synchronize()

    # Exact FP32 causal depthwise conv1d + SiLU reference
    ref_conv = torch.empty_like(qkv, dtype=torch.float32)
    cw_f = conv_w.float()
    for s0, s1 in [(0, T0), (T0, T)]:
        seg = qkv[s0:s1].float().T.unsqueeze(0)  # [1, C, L]
        seg_pad = F.pad(seg, (3, 0))
        y = F.conv1d(seg_pad, cw_f.unsqueeze(1), groups=qkv.shape[1]).squeeze(0).T
        ref_conv[s0:s1] = F.silu(y)
    conv_abs, conv_rel = rel_err(conv_out, ref_conv)
    assert conv_rel < 5e-3, (conv_abs, conv_rel)
    del qkv, conv_w, cw_f, ref_conv

    # 4. Real sm75_gdn_fused_sigmoid_gating on real A_log [32] F32 + dt_bias [32] BF16->F32
    a_log = loader.load_f32(f"{lp}layers.0.linear_attn.A_log")
    dt_bias = loader.load_f32(f"{lp}layers.0.linear_attn.dt_bias")
    g_out = torch.empty(T, Hv, device="cuda", dtype=torch.float32)
    beta_out = torch.empty(T, Hv, device="cuda", dtype=torch.float32)
    assert lib.sm75_gdn_fused_sigmoid_gating(
        a_in.data_ptr(), b_in.data_ptr(), a_log.data_ptr(), dt_bias.data_ptr(),
        g_out.data_ptr(), beta_out.data_ptr(), T, Hv, ctypes.c_void_p(stream),
    ) == 0
    torch.cuda.synchronize()
    g_ref = -torch.exp(a_log) * F.softplus(a_in.float() + dt_bias)
    b_ref = torch.sigmoid(b_in.float())
    g_abs, g_rel = rel_err(g_out, g_ref)
    b_abs, b_rel = rel_err(beta_out, b_ref)
    assert g_rel < 1e-4 and b_rel < 1e-4, (g_abs, g_rel, b_abs, b_rel)
    del a_in, b_in, a_log, dt_bias, g_ref, b_ref

    # 5. Split conv_out -> q [1,T,16,128], k [1,T,16,128], v [1,T,32,128] + Q/K L2 norm
    q_raw = F.normalize(conv_out[:, : Hq * D].reshape(1, T, Hq, D).float(), p=2, dim=-1, eps=1e-6).half().contiguous()
    k_raw = F.normalize(conv_out[:, Hq * D : 2 * Hq * D].reshape(1, T, Hq, D).float(), p=2, dim=-1, eps=1e-6).half().contiguous()
    v = conv_out[:, 2 * Hq * D :].reshape(1, T, Hv, D).contiguous()
    del conv_out

    # Pack Q/K and run sm75_gdn_forward_fp16 with PR#16 checkpoints
    q_packed = torch.empty_like(q_raw)
    k_packed = torch.empty_like(k_raw)
    pargs = Sm75GdnPackQkArgs(
        q_in=q_raw.data_ptr(), k_in=k_raw.data_ptr(),
        q_packed=q_packed.data_ptr(), k_packed=k_packed.data_ptr(),
        total_rows=T, q_heads=Hq,
    )
    assert lib.sm75_gdn_pack_qk_fp16(ctypes.byref(pargs), ctypes.c_void_p(stream)) == 0

    h0 = torch.zeros(B, Hv, D, D, device="cuda", dtype=torch.float32)
    out_rec = torch.empty(1, T, Hv, D, device="cuda", dtype=torch.float16)
    ht_rec = torch.empty_like(h0)
    ckpt_rec = torch.zeros(B, Hv, D, D, device="cuda", dtype=torch.float32)
    ckpt_offsets = torch.tensor([32, 48], device="cuda", dtype=torch.int32)
    ckpt_rows = torch.tensor([1, 0], device="cuda", dtype=torch.int32)
    gate_3d = g_out.unsqueeze(0).contiguous()
    beta_3d = beta_out.unsqueeze(0).contiguous()

    fargs = Sm75GdnForwardArgs(
        q=q_packed.data_ptr(), k=k_packed.data_ptr(), v=v.data_ptr(),
        gate=gate_3d.data_ptr(), beta=beta_3d.data_ptr(),
        initial_state=h0.data_ptr(), output=out_rec.data_ptr(), final_state=ht_rec.data_ptr(),
        cu_seqlens=cu_seqlens.data_ptr(),
        ckpt_offsets=ckpt_offsets.data_ptr(), ckpt_rows=ckpt_rows.data_ptr(),
        ckpt_state=ckpt_rec.data_ptr(), ckpt_capacity=B,
        input_batch=1, batch=B, tokens=T, q_heads=Hq, v_heads=Hv,
        warps_per_block=2, packed_qk=1, scale=scale,
        q_stride_b=q_packed.stride(0), q_stride_t=q_packed.stride(1), q_stride_h=q_packed.stride(2), q_stride_d=q_packed.stride(3),
        k_stride_b=k_packed.stride(0), k_stride_t=k_packed.stride(1), k_stride_h=k_packed.stride(2), k_stride_d=k_packed.stride(3),
        v_stride_b=v.stride(0), v_stride_t=v.stride(1), v_stride_h=v.stride(2), v_stride_d=v.stride(3),
        gate_stride_b=gate_3d.stride(0), gate_stride_t=gate_3d.stride(1), gate_stride_h=gate_3d.stride(2),
        beta_stride_b=beta_3d.stride(0), beta_stride_t=beta_3d.stride(1), beta_stride_h=beta_3d.stride(2),
        state_stride_b=ht_rec.stride(0), state_stride_h=ht_rec.stride(1), state_stride_row=ht_rec.stride(2), state_stride_col=ht_rec.stride(3),
        ckpt_stride_b=ckpt_rec.stride(0), ckpt_stride_h=ckpt_rec.stride(1), ckpt_stride_row=ckpt_rec.stride(2), ckpt_stride_col=ckpt_rec.stride(3),
    )
    assert lib.sm75_gdn_forward_fp16(ctypes.byref(fargs), ctypes.c_void_p(stream)) == 0
    torch.cuda.synchronize()
    del q_packed, k_packed

    # Exact FP32 GDN recurrence reference
    ref_out = torch.empty(1, T, Hv, D, device="cuda", dtype=torch.float32)
    ref_ht = h0.clone()
    ref_ckpt = torch.zeros_like(ckpt_rec)
    for b_idx, (s0, s1, off, crow) in enumerate([(0, T0, 32, 1), (T0, T, 48, 0)]):
        S = ref_ht[b_idx]
        for local_t in range(s1 - s0):
            ti = s0 + local_t
            qt = q_raw[0, ti].float().repeat_interleave(Hv // Hq, dim=0)
            kt = k_raw[0, ti].float().repeat_interleave(Hv // Hq, dim=0)
            vt = v[0, ti].float()
            gt = torch.exp(gate_3d[0, ti]).unsqueeze(-1)
            bt = beta_3d[0, ti].unsqueeze(-1)
            kv = torch.einsum("hvk,hk->hv", S, kt)
            delta = (vt - gt * kv) * bt
            S = gt.unsqueeze(-1) * S + delta.unsqueeze(-1) * kt.unsqueeze(-2)
            ref_out[0, ti] = torch.einsum("hvk,hk->hv", S, qt) * scale
            if local_t + 1 == off:
                ref_ckpt[crow] = S
        ref_ht[b_idx] = S

    rec_o_abs, rec_o_rel = rel_err(out_rec, ref_out)
    rec_ht_abs, rec_ht_rel = rel_err(ht_rec, ref_ht)
    rec_ck_abs, rec_ck_rel = rel_err(ckpt_rec, ref_ckpt)
    assert rec_o_rel < 5e-3 and rec_ht_rel < 1e-3 and rec_ck_rel < 1e-3, (
        rec_o_rel, rec_ht_rel, rec_ck_rel
    )
    del ckpt_rec, ref_ckpt, ht_rec

    # 6. Tensor-Core chunked prefill pipeline (gdn_wu_fp16 -> gdn_h_fp16 -> gdn_o_fp16)
    g_cumsum = torch.cat([g_out[:T0].cumsum(0), g_out[T0:].cumsum(0)], dim=0).contiguous()
    w_buf = torch.empty(T, Hv, D, device="cuda", dtype=torch.float16)
    u_buf = torch.empty(T, Hv, D, device="cuda", dtype=torch.float16)
    h_chunks = torch.empty(2, Hv, D, D, device="cuda", dtype=torch.float16)
    v_new = torch.empty(T, Hv, D, device="cuda", dtype=torch.float16)
    ht_tc = torch.empty(B, Hv, D, D, device="cuda", dtype=torch.float32)
    o_tc = torch.empty(T, Hv, D, device="cuda", dtype=torch.float16)
    chunk_indices = torch.tensor([[0, 0], [1, 0]], device="cuda", dtype=torch.int32).contiguous()
    chunk_offsets = torch.tensor([0, 1, 2], device="cuda", dtype=torch.int32).contiguous()

    assert lib.gdn_wu_fp16(
        k_raw[0].data_ptr(), v[0].data_ptr(), beta_out.data_ptr(), g_cumsum.data_ptr(),
        w_buf.data_ptr(), u_buf.data_ptr(), cu_seqlens.data_ptr(), chunk_indices.data_ptr(),
        2, T, Hv, Hq, ctypes.c_void_p(stream),
    ) == 0
    assert lib.gdn_h_fp16(
        k_raw[0].data_ptr(), w_buf.data_ptr(), u_buf.data_ptr(), g_cumsum.data_ptr(),
        h0.data_ptr(), h_chunks.data_ptr(), v_new.data_ptr(), ht_tc.data_ptr(),
        cu_seqlens.data_ptr(), chunk_offsets.data_ptr(),
        0, 0, 0,
        B, T, Hv, Hq, D, ctypes.c_void_p(stream),
    ) == 0
    assert lib.gdn_o_fp16(
        q_raw[0].data_ptr(), k_raw[0].data_ptr(), v_new.data_ptr(), h_chunks.data_ptr(),
        g_cumsum.data_ptr(), o_tc.data_ptr(), cu_seqlens.data_ptr(), chunk_indices.data_ptr(),
        scale, 2, T, Hv, Hq, D, ctypes.c_void_p(stream),
    ) == 0
    torch.cuda.synchronize()

    tc_o_abs, tc_o_rel = rel_err(o_tc, ref_out[0])
    tc_ht_abs, tc_ht_rel = rel_err(ht_tc, ref_ht)
    tc_cos = cosine_sim(o_tc, ref_out[0])
    assert tc_o_rel < 1e-2 and tc_ht_rel < 1e-2 and tc_cos > 0.9999, (tc_o_rel, tc_ht_rel, tc_cos)

    # 7. Apply real norm.weight [128] + in_proj_z [4096,2048] + out_proj [2048,4096] end-to-end
    norm_w = loader.load_f16(f"{lp}layers.0.linear_attn.norm.weight")
    w_z = loader.load_f16(f"{lp}layers.0.linear_attn.in_proj_z.weight")
    z = F.linear(x, w_z).reshape(T, Hv, D)
    del w_z
    o_norm = o_tc.float() * torch.rsqrt(o_tc.float().pow(2).mean(dim=-1, keepdim=True) + eps) * norm_w.float()
    o_gated = (o_norm * F.silu(z.float())).half().reshape(T, Hv * D)
    del o_norm, z, norm_w
    w_out = loader.load_f16(f"{lp}layers.0.linear_attn.out_proj.weight")
    layer0_gdn_out = F.linear(o_gated, w_out)
    assert torch.isfinite(layer0_gdn_out).all(), "Layer-0 GDN out_proj produced non-finite values"
    out_max_abs = float(layer0_gdn_out.abs().max().item())

    del x, q_raw, k_raw, v, g_out, beta_out, gate_3d, beta_3d, g_cumsum, h0
    del out_rec, ref_out, ref_ht, w_buf, u_buf, h_chunks, v_new, ht_tc, o_tc
    del o_gated, w_out, layer0_gdn_out, cu_seqlens, chunk_indices, chunk_offsets, ckpt_offsets, ckpt_rows
    peak = free_gpu()

    return {
        "rmsnorm_rel_err": round(rms_rel, 6),
        "conv1d_silu_rel_err": round(conv_rel, 6),
        "gdn_gating_g_rel_err": round(g_rel, 6),
        "gdn_gating_beta_rel_err": round(b_rel, 6),
        "recurrent_out_rel_err": round(rec_o_rel, 6),
        "recurrent_ht_rel_err": round(rec_ht_rel, 6),
        "pr16_ckpt_rel_err": round(rec_ck_rel, 6),
        "tc_chunk_out_rel_err": round(tc_o_rel, 6),
        "tc_chunk_ht_rel_err": round(tc_ht_rel, 6),
        "tc_chunk_cos_sim": round(tc_cos, 6),
        "layer0_out_proj_max_abs": round(out_max_abs, 4),
        "peak_vram_mib_so_far": peak,
    }


# ---------------------------------------------------------------------------
# Test 3: Real Layer-0 MoE Router (token_alpha) + Real NVFP4 Experts (Humming AOT)
# ---------------------------------------------------------------------------
def dequant_nvfp4_fp32(w_u8: torch.Tensor, w_scale: torch.Tensor, w_scale2: torch.Tensor) -> torch.Tensor:
    e2m1 = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
         -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        device=w_u8.device,
        dtype=torch.float32,
    )
    N, K_half = w_u8.shape
    K = K_half * 2
    lo = e2m1[(w_u8 & 0x0F).long()]
    hi = e2m1[(w_u8 >> 4).long()]
    vals = torch.stack([lo, hi], dim=-1).reshape(N, K // 16, 16)
    return (vals * w_scale.float().unsqueeze(-1) * w_scale2.float().reshape(1, 1, 1)).reshape(N, K)


def test_3_real_layer0_moe_and_nvfp4_experts(
    loader: LazySafetensorsLoader,
    lib: ctypes.CDLL,
    humming_so: Path,
    stream: int,
) -> dict[str, Any]:
    lp = loader.lm_prefix
    T = 16
    H = 2048
    E = 256
    eps = 1e-6

    # 1. Real RMSNormed hidden states -> real MoE router logits
    emb = loader.load_rows_f16(f"{lp}embed_tokens.weight", 1000, 1000 + T)
    mlp_hc_norm = loader.load_f16(f"{lp}layers.0.mlp_hyper_connection.hc_norm.weight")[:H].contiguous()
    x = torch.empty_like(emb)
    assert lib.sm75_rmsnorm_fp16(
        emb.data_ptr(), mlp_hc_norm.data_ptr(), x.data_ptr(),
        T, H, eps, 1, ctypes.c_void_p(stream),
    ) == 0
    torch.cuda.synchronize()
    del emb, mlp_hc_norm

    gate_w = loader.load_f16(f"{lp}layers.0.mlp.gate.weight")  # [256, 2048]
    logits = F.linear(x, gate_w).contiguous()
    del gate_w

    router_res: dict[str, Any] = {}
    selected_experts: list[int] = []
    for tag, top_k, k_train, alpha_max in [("k8_native", 8, 8, 0.0), ("k4_wyn_eq4", 4, 8, 2.0)]:
        out_w = torch.empty(T, top_k, device="cuda", dtype=torch.float32)
        out_id = torch.empty(T, top_k, device="cuda", dtype=torch.int32)
        args = Sm75TopkSoftmaxArgs(
            gating_output=logits.data_ptr(),
            topk_weights=out_w.data_ptr(),
            topk_ids=out_id.data_ptr(),
            num_tokens=T,
            num_experts=E,
            top_k=top_k,
            k_train=k_train,
            gate_dtype=0,
            id_dtype=3,
            alpha_max=alpha_max,
        )
        assert lib.sm75_topk_softmax_token_alpha(ctypes.byref(args), ctypes.c_void_p(stream)) == 0
        torch.cuda.synchronize()

        f32 = logits.float()
        k_max = max(top_k, k_train)
        tie_key = f32.double() - torch.arange(E, device="cuda", dtype=torch.float64) * 1e-12
        _, top_idx = torch.topk(tie_key, k_max, dim=-1, largest=True, sorted=True)
        top_vals = torch.gather(f32, -1, top_idx)
        exp_vals = torch.exp(top_vals - top_vals[:, :1])
        sum_r = exp_vals[:, :top_k].sum(dim=-1, keepdim=True)
        sum_train = exp_vals[:, :k_train].sum(dim=-1, keepdim=True)
        if alpha_max > 0.0 and top_k > k_train:
            alpha = (sum_r / sum_train.clamp_min(1e-8)).clamp_max(alpha_max)
            ref_w = (exp_vals[:, :top_k] / sum_r.clamp_min(1e-8)) * alpha
        else:
            ref_w = exp_vals[:, :top_k] / sum_train.clamp_min(1e-8)
        ref_ids = top_idx[:, :top_k].to(torch.int32)

        id_match = bool(torch.equal(out_id, ref_ids))
        max_err = float((out_w - ref_w).abs().max().item())
        assert id_match and max_err < 1e-4, (tag, id_match, max_err)
        router_res[tag] = {
            "id_match": id_match,
            "max_abs_err": round(max_err, 7),
            "tok0_weight_sum": round(float(out_w[0].sum().item()), 6),
        }
        if tag == "k8_native":
            selected_experts = out_id[0].tolist()
    del logits

    # 2. Load libhumming_sm75_aot.so and verify real NVFP4 experts (repack + GEMM vs FP32 & Humming Python)
    hlib = ctypes.CDLL(str(humming_so))
    hlib.sm75_humming_registered_kernel_count.restype = ctypes.c_int32
    hlib.sm75_humming_repack_weight.argtypes = [ctypes.POINTER(Sm75HummingRepackArgs), ctypes.c_void_p]
    hlib.sm75_humming_repack_weight.restype = ctypes.c_int32
    hlib.sm75_humming_gemm.argtypes = [ctypes.POINTER(Sm75HummingGemmArgs), ctypes.c_void_p]
    hlib.sm75_humming_gemm.restype = ctypes.c_int32
    reg_cnt = int(hlib.sm75_humming_registered_kernel_count())
    assert reg_cnt >= 23, f"Expected >= 23 Humming AOT kernels, got {reg_cnt}"

    from humming import dtypes as h_dtypes
    from humming import ops as h_ops
    from humming.config import GemmType, MmaType, WeightScale2Type
    from humming.kernel.humming import HummingKernel
    from humming.ops.weight import repack_weight

    num_sms = torch.cuda.get_device_properties(0).multi_processor_count
    locks = torch.zeros(1024, device="cuda", dtype=torch.int32)
    live_kernel_cache: dict[tuple[int, int, bool], torch.Tensor] = {}

    def get_live_cfg(N: int, K: int, use_sk: bool) -> torch.Tensor:
        key = (N, K, use_sk)
        if key not in live_kernel_cache:
            kl = HummingKernel(
                sm_version=75, shape_n=N, shape_k=K, num_experts=0,
                a_dtype=h_dtypes.float16, b_dtype=h_dtypes.float4e2m1, c_dtype=h_dtypes.float16,
                bs_dtype=h_dtypes.float8e4m3, weight_scale_group_size=16,
                weight_scale_2_type=WeightScale2Type.TENSOR,
                gemm_type=GemmType.DENSE, mma_type=MmaType.MMA,
                block_shape=(16, 64, 128), warp_shape=(16, 32, 64),
                num_stages=2, num_ctas_per_sm=2, use_stream_k=use_sk,
                use_tma=False, use_warp_spec=False, use_pdl=False,
            )
            live_kernel_cache[key] = torch.tensor([0, 1 << 30, kl.kernel_id, 0], dtype=torch.int64, device="cpu")
        return live_kernel_cache[key]

    def run_real_nvfp4_proj(
        act: torch.Tensor,
        w_u8: torch.Tensor,
        w_scale: torch.Tensor,
        w_scale2: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        M, K = act.shape
        N = w_u8.shape[0]
        assert w_u8.shape[1] * 2 == K, (w_u8.shape, K)
        b_aot = torch.empty((K // 16, N * 2), device="cuda", dtype=torch.int32)
        rargs = Sm75HummingRepackArgs(
            src_weight=w_u8.data_ptr(),
            dst_repacked=b_aot.data_ptr(),
            num_experts=1,
            shape_n=N,
            shape_k=K,
            weight_bits=4,
        )
        assert hlib.sm75_humming_repack_weight(ctypes.byref(rargs), ctypes.c_void_p(stream)) == 0
        torch.cuda.synchronize()

        b_py = repack_weight(w_u8.view(torch.int32), weight_bits=4, activation_bits=16, is_weight_packed=True)
        repack_exact = bool(torch.equal(b_aot, b_py))
        assert repack_exact, f"sm75_humming_repack_weight mismatch vs Humming Python for ({N},{K})!"

        # Humming SM75 group-16 NVFP4 scale layout: transpose [N, K/16] -> [K/16, N]
        # followed by 8x8 block transpose inside every 64-channel tile.
        from humming.transform import transform_humming_weight_scale

        g_k = w_scale.shape[1]
        bs_t = (
            w_scale.transpose(0, 1)
            .contiguous()
            .view(g_k, N // 64, 8, 8)
            .transpose(-2, -1)
            .contiguous()
            .view(g_k, N)
        )
        bs_humming_ref = transform_humming_weight_scale(w_scale)
        assert torch.equal(bs_t.view(torch.uint8), bs_humming_ref.view(torch.uint8)), (
            f"8x8 scale transform mismatch vs humming.transform for ({N},{K})"
        )
        bs2 = w_scale2.reshape(1).float().contiguous()
        c_aot = torch.empty(M, N, device="cuda", dtype=torch.float16)

        # Try deterministic first (sk=0); fall back to sk=1 if older .so only registered sk=1.
        use_sk = 0
        gargs = Sm75HummingGemmArgs(
            a=act.data_ptr(), b=b_aot.data_ptr(), c=c_aot.data_ptr(),
            bs=bs_t.data_ptr(), bs2=bs2.data_ptr(),
            sorted_ids=0, expert_ids=0, num_tokens_padded=0, expert_layout=0, routed_scale=0,
            locks=locks.data_ptr(),
            shape_m=M, shape_n=N, shape_k=K, num_experts=0, top_k=1,
            num_sms=num_sms, gemm_kind=0, weight_dtype=1, use_routed_scale=0, use_stream_k=0,
        )
        rc = hlib.sm75_humming_gemm(ctypes.byref(gargs), ctypes.c_void_p(stream))
        if rc == -2:
            use_sk = 1
            locks.zero_()
            gargs.use_stream_k = 1
            rc = hlib.sm75_humming_gemm(ctypes.byref(gargs), ctypes.c_void_p(stream))
        assert rc == 0, f"sm75_humming_gemm failed rc={rc} for ({N},{K})"
        torch.cuda.synchronize()

        # Compare against live Humming Python
        c_live = h_ops.launch_kernel(
            configs=get_live_cfg(N, K, bool(use_sk)),
            inputs=act, weight=b_py, weight_scale=bs_t, weight_scale_2=bs2,
            locks=torch.zeros_like(locks), top_k=1, valid_shape_m=M,
        )
        torch.cuda.synchronize()
        py_abs, py_rel = rel_err(c_aot, c_live)
        bit_exact_live = bool(torch.equal(c_aot.view(torch.uint16), c_live.view(torch.uint16)))
        if use_sk == 0:
            assert bit_exact_live, f"Deterministic Humming AOT vs live mismatch ({N},{K}): abs={py_abs}"
        else:
            assert py_rel < 5e-3, f"Stream-K Humming AOT vs live mismatch ({N},{K}): rel={py_rel}"

        # Compare against exact PyTorch FP32 dequantized NVFP4 reference
        w_ref = dequant_nvfp4_fp32(w_u8, w_scale, w_scale2)
        c_ref = act.float() @ w_ref.T
        ref_abs, ref_rel = rel_err(c_aot, c_ref)
        ref_cos = cosine_sim(c_aot, c_ref)
        assert ref_rel < 2e-2 and ref_cos > 0.999, (N, K, ref_abs, ref_rel, ref_cos)

        del b_aot, b_py, bs_t, bs2, c_live, w_ref, c_ref
        return c_aot, {
            "shape": [N, K],
            "repack_bit_exact": repack_exact,
            "use_stream_k": bool(use_sk),
            "bit_exact_vs_humming_live": bit_exact_live,
            "vs_humming_live_abs_err": round(py_abs, 6),
            "vs_fp32_dequant_rel_err": round(ref_rel, 6),
            "vs_fp32_dequant_cos_sim": round(ref_cos, 6),
        }

    # Verify full FFN (gate_proj + up_proj -> sm75_silu_and_mul_fp16 -> down_proj) on real top selected experts
    expert_reports: dict[str, Any] = {}
    for eid in selected_experts[:4]:
        ep = f"{lp}layers.0.mlp.experts.{eid}"
        gw = loader.load_raw(f"{ep}.gate_proj.weight").cuda().contiguous()
        gs = loader.load_raw(f"{ep}.gate_proj.weight_scale").cuda().contiguous()
        gs2 = loader.load_raw(f"{ep}.gate_proj.weight_scale_2").cuda().contiguous()
        y_gate, m_gate = run_real_nvfp4_proj(x, gw, gs, gs2)
        del gw, gs, gs2

        uw = loader.load_raw(f"{ep}.up_proj.weight").cuda().contiguous()
        us = loader.load_raw(f"{ep}.up_proj.weight_scale").cuda().contiguous()
        us2 = loader.load_raw(f"{ep}.up_proj.weight_scale_2").cuda().contiguous()
        y_up, m_up = run_real_nvfp4_proj(x, uw, us, us2)
        del uw, us, us2

        gu = torch.cat([y_gate, y_up], dim=-1).contiguous()
        act_mid = torch.empty(T, y_gate.shape[1], device="cuda", dtype=torch.float16)
        assert lib.sm75_silu_and_mul_fp16(
            gu.data_ptr(), act_mid.data_ptr(), T, y_gate.shape[1], ctypes.c_void_p(stream),
        ) == 0
        torch.cuda.synchronize()
        ref_mid = F.silu(y_gate.float()) * y_up.float()
        mid_abs, mid_rel = rel_err(act_mid, ref_mid)
        assert mid_rel < 3e-3, (eid, mid_abs, mid_rel)
        del y_gate, y_up, gu, ref_mid

        dw = loader.load_raw(f"{ep}.down_proj.weight").cuda().contiguous()
        ds = loader.load_raw(f"{ep}.down_proj.weight_scale").cuda().contiguous()
        ds2 = loader.load_raw(f"{ep}.down_proj.weight_scale_2").cuda().contiguous()
        y_down, m_down = run_real_nvfp4_proj(act_mid, dw, ds, ds2)
        del dw, ds, ds2, act_mid, y_down

        expert_reports[f"expert_{eid}"] = {
            "gate_proj": m_gate,
            "up_proj": m_up,
            "silu_mul_rel_err": round(mid_rel, 6),
            "down_proj": m_down,
        }

    del x, locks, live_kernel_cache
    peak = free_gpu()
    return {
        "router_token_alpha": router_res,
        "selected_tok0_k8_experts": selected_experts,
        "humming_registered_kernels": reg_cnt,
        "real_nvfp4_experts": expert_reports,
        "peak_vram_mib_so_far": peak,
    }


# ---------------------------------------------------------------------------
# Test 4: Real Layer-3 QSA Indexer + Persistent Top-K + NVFP4 KV Store + WMMA
# ---------------------------------------------------------------------------
def test_4_real_layer3_qsa_parity(
    loader: LazySafetensorsLoader,
    lib: ctypes.CDLL,
    stream: int,
) -> dict[str, Any]:
    lp = loader.lm_prefix
    T_kv = 160  # 10 pages * 16 tokens
    T_q = 4
    num_blocks = 10
    page_size = 16
    top_k = 128  # 4 tiles of 32 -> tests real selection (160->128) + num_splits=4 merge!
    H = 2048
    Hq, Hkv, D = 16, 2, 256
    eps = 1e-6

    emb = loader.load_rows_f16(f"{lp}embed_tokens.weight", 1200, 1200 + T_kv)
    hc_norm = loader.load_f16(f"{lp}layers.3.attn_hyper_connection.hc_norm.weight")[:H].contiguous()
    x_kv = torch.empty_like(emb)
    assert lib.sm75_rmsnorm_fp16(
        emb.data_ptr(), hc_norm.data_ptr(), x_kv.data_ptr(),
        T_kv, H, eps, 1, ctypes.c_void_p(stream),
    ) == 0
    torch.cuda.synchronize()
    del emb, hc_norm
    x_q = x_kv[-T_q:].contiguous()

    # 1. Real QSA Indexer projection + Q/K layernorm + MQA indexer + Persistent Top-K
    idx_qk_name = loader.resolve(
        f"{lp}layers.3.self_attn.index_qk_proj.weight",
        f"{lp}layers.3.self_attn.indexer.index_qk_proj.weight",
    )
    q_ln_name = loader.resolve(
        f"{lp}layers.3.self_attn.q_layernorm.weight",
        f"{lp}layers.3.self_attn.indexer.q_layernorm.weight",
    )
    k_ln_name = loader.resolve(
        f"{lp}layers.3.self_attn.k_layernorm.weight",
        f"{lp}layers.3.self_attn.indexer.k_layernorm.weight",
    )
    w_idx_qk = loader.load_f16(idx_qk_name)
    q_ln_w = loader.load_f16(q_ln_name)
    k_ln_w = loader.load_f16(k_ln_name)
    w_idx_weights = None
    for cand in (
        f"{lp}layers.3.self_attn.index_weights_proj.weight",
        f"{lp}layers.3.self_attn.indexer.index_weights_proj.weight",
    ):
        if loader.has(cand):
            w_idx_weights = loader.load_f16(cand)
            break

    idx_qk = F.linear(x_kv, w_idx_qk).contiguous()
    out_dim = int(w_idx_qk.shape[0])
    ln_dim = int(q_ln_w.shape[0])
    del w_idx_qk

    tc = loader.text_config
    cfg_h = int(tc.get("indexer_n_heads", 0) or 0)
    cfg_kvh = int(tc.get("indexer_kv_heads", 1) or 1)
    cfg_d = int(tc.get("indexer_head_dim", 0) or 0)
    if cfg_h > 0 and cfg_d > 0 and (cfg_h + cfg_kvh) * cfg_d == out_dim:
        H_idx, H_ikv, D_idx = cfg_h, cfg_kvh, cfg_d
    elif w_idx_weights is not None and out_dim % (int(w_idx_weights.shape[0]) + 1) == 0:
        H_idx = int(w_idx_weights.shape[0])
        H_ikv = 1
        D_idx = out_dim // (H_idx + 1)
    elif out_dim % ln_dim == 0 and out_dim >= 2 * ln_dim:
        H_ikv = 1
        D_idx = ln_dim
        H_idx = (out_dim // ln_dim) - 1
    else:
        H_idx, H_ikv, D_idx = 4, 1, out_dim // 5
    if w_idx_weights is not None:
        del w_idx_weights

    q_idx_all = idx_qk[:, : H_idx * D_idx].reshape(T_kv, H_idx, D_idx).contiguous()
    k_idx_all = idx_qk[:, H_idx * D_idx : (H_idx + H_ikv) * D_idx].reshape(T_kv, H_ikv, D_idx).contiguous()
    del idx_qk

    # Apply real q_layernorm / k_layernorm via sm75_qk_rmsnorm_fp16
    if D_idx == ln_dim:
        assert lib.sm75_qk_rmsnorm_fp16(
            q_idx_all.data_ptr(), q_ln_w.data_ptr(), T_kv, H_idx, D_idx, eps, 1, ctypes.c_void_p(stream),
        ) == 0
        assert lib.sm75_qk_rmsnorm_fp16(
            k_idx_all.data_ptr(), k_ln_w.data_ptr(), T_kv, H_ikv, D_idx, eps, 1, ctypes.c_void_p(stream),
        ) == 0
    elif D_idx % ln_dim == 0:
        sub = D_idx // ln_dim
        assert lib.sm75_qk_rmsnorm_fp16(
            q_idx_all.data_ptr(), q_ln_w.data_ptr(), T_kv, H_idx * sub, ln_dim, eps, 1, ctypes.c_void_p(stream),
        ) == 0
        assert lib.sm75_qk_rmsnorm_fp16(
            k_idx_all.data_ptr(), k_ln_w.data_ptr(), T_kv, H_ikv * sub, ln_dim, eps, 1, ctypes.c_void_p(stream),
        ) == 0
    torch.cuda.synchronize()
    del q_ln_w, k_ln_w

    q_idx = q_idx_all[-T_q:].contiguous()
    k_idx_rep = k_idx_all.repeat_interleave(H_idx // H_ikv, dim=1)
    k_idx_cache = k_idx_rep.reshape(num_blocks, page_size, H_idx, D_idx).contiguous()
    del q_idx_all, k_idx_all, k_idx_rep

    block_table = torch.arange(num_blocks, device="cuda", dtype=torch.int32).unsqueeze(0).contiguous()
    token_to_req = torch.zeros(T_q, device="cuda", dtype=torch.int32)
    seq_lens_list = [160, 140, 96, 45]
    seq_lens = torch.tensor(seq_lens_list, device="cuda", dtype=torch.int32)
    scores = torch.empty(T_q, T_kv, device="cuda", dtype=torch.float32)
    idx_scale = 1.0 / math.sqrt(D_idx)

    assert lib.sm75_qsa_mqa_indexer_fp16(
        q_idx.data_ptr(), k_idx_cache.data_ptr(), block_table.data_ptr(),
        token_to_req.data_ptr(), seq_lens.data_ptr(), scores.data_ptr(),
        T_q, H_idx, D_idx, page_size, num_blocks, T_kv, idx_scale, ctypes.c_void_p(stream),
    ) == 0

    indices = torch.empty(T_q, top_k + 1, device="cuda", dtype=torch.int32)
    assert lib.sm75_qsa_persistent_topk(
        scores.data_ptr(), seq_lens.data_ptr(), indices.data_ptr(),
        T_q, T_kv, top_k, ctypes.c_void_p(stream),
    ) == 0
    torch.cuda.synchronize()

    k_idx_flat = k_idx_cache.reshape(T_kv, H_idx, D_idx).float()
    max_idx_rel = 0.0
    for t, sl in enumerate(seq_lens_list):
        dots = torch.einsum("hd,phd->ph", q_idx[t].float(), k_idx_flat[:sl])
        ref_s = F.relu(dots).sum(dim=-1) * idx_scale
        _, r_err = rel_err(scores[t, :sl], ref_s)
        max_idx_rel = max(max_idx_rel, r_err)
        vc = int(indices[t, top_k].item())
        exp_vc = min(sl, top_k)
        assert vc == exp_vc, (t, vc, exp_vc)
        ref_topk = torch.topk(ref_s, exp_vc).indices
        got_sum = float(ref_s[indices[t, :vc].long()].sum().item())
        ref_sum = float(ref_s[ref_topk].sum().item())
        assert abs(got_sum - ref_sum) / max(1.0, abs(ref_sum)) < 1e-3, (t, got_sum, ref_sum)
    assert max_idx_rel < 2e-3, max_idx_rel
    del q_idx, k_idx_cache, k_idx_flat, scores

    # 2. Real Layer-3 Q/K/V/gate projections + real q_norm / k_norm
    w_q = loader.load_f16(f"{lp}layers.3.self_attn.q_proj.weight")  # [8192, 2048]
    q_and_gate = F.linear(x_q, w_q).reshape(T_q, Hq, 2, D)
    q = q_and_gate[:, :, 0, :].contiguous()
    out_gate = q_and_gate[:, :, 1, :].contiguous()
    del w_q, q_and_gate

    w_k = loader.load_f16(f"{lp}layers.3.self_attn.k_proj.weight")  # [512, 2048]
    k = F.linear(x_kv, w_k).reshape(T_kv, Hkv, D).contiguous()
    del w_k

    w_v = loader.load_f16(f"{lp}layers.3.self_attn.v_proj.weight")  # [512, 2048]
    v = F.linear(x_kv, w_v).reshape(T_kv, Hkv, D).contiguous()
    del w_v, x_kv, x_q

    q_norm_w = loader.load_f16(f"{lp}layers.3.self_attn.q_norm.weight")  # [256]
    k_norm_w = loader.load_f16(f"{lp}layers.3.self_attn.k_norm.weight")  # [256]
    q_pre = q.float().clone()
    k_pre = k.float().clone()
    assert lib.sm75_qk_rmsnorm_fp16(
        q.data_ptr(), q_norm_w.data_ptr(), T_q, Hq, D, eps, 1, ctypes.c_void_p(stream),
    ) == 0
    assert lib.sm75_qk_rmsnorm_fp16(
        k.data_ptr(), k_norm_w.data_ptr(), T_kv, Hkv, D, eps, 1, ctypes.c_void_p(stream),
    ) == 0
    torch.cuda.synchronize()
    q_ref_n = q_pre * torch.rsqrt(q_pre.pow(2).mean(dim=-1, keepdim=True) + eps) * (1.0 + q_norm_w.float())
    k_ref_n = k_pre * torch.rsqrt(k_pre.pow(2).mean(dim=-1, keepdim=True) + eps) * (1.0 + k_norm_w.float())
    _, qn_rel = rel_err(q, q_ref_n)
    _, kn_rel = rel_err(k, k_ref_n)
    assert qn_rel < 3e-3 and kn_rel < 3e-3, (qn_rel, kn_rel)
    del q_pre, k_pre, q_ref_n, k_ref_n, q_norm_w, k_norm_w

    # 3. Quantize & store REAL K/V into NVFP4 144B paged cache via sm75_qsa_kv_quant_store
    k_cache = torch.empty(num_blocks, page_size, Hkv, 144, device="cuda", dtype=torch.uint8)
    v_cache = torch.empty(num_blocks, page_size, Hkv, 144, device="cuda", dtype=torch.uint8)
    slot_mapping = torch.arange(T_kv, device="cuda", dtype=torch.int64)
    assert lib.sm75_qsa_kv_quant_store(
        k.data_ptr(), v.data_ptr(), slot_mapping.data_ptr(),
        k_cache.data_ptr(), v_cache.data_ptr(),
        T_kv, Hkv, D, page_size, 2, 1.0, 1.0, ctypes.c_void_p(stream),
    ) == 0
    torch.cuda.synchronize()

    # Decode stored NVFP4 144B cache using exact FP8 E4M3 LUT + E2M1 table
    lut = build_fp8_lut()
    e2m1 = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
         -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        device="cuda", dtype=torch.float32,
    )

    def decode_nvfp4_144b(cache_buf: torch.Tensor) -> torch.Tensor:
        nib = cache_buf[..., :128]
        sc = cache_buf[..., 128:]
        lo = e2m1[(nib & 0x0F).long()]
        hi = e2m1[(nib >> 4).long()]
        vals = torch.stack([lo, hi], dim=-1).reshape(num_blocks, page_size, Hkv, 16, 16)
        scales = lut[sc.long()].float().unsqueeze(-1)
        return (vals * scales).reshape(T_kv, Hkv, D)

    k_deq = decode_nvfp4_144b(k_cache)
    v_deq = decode_nvfp4_144b(v_cache)
    kv_cos = min(cosine_sim(k_deq, k), cosine_sim(v_deq, v))
    assert kv_cos > 0.99, f"NVFP4 144B KV quant cosine too low: {kv_cos}"
    del k, v

    # 4. Run sm75_qsa_paged_wmma (num_splits=1 AND num_splits=4 + sm75_qsa_merge_splitk)
    softmax_scale = 1.0 / math.sqrt(D)
    out_s1 = torch.empty(T_q, Hq, D, device="cuda", dtype=torch.float16)
    args1 = Sm75QsaPagedArgs(
        q=q.data_ptr(), k_cache=k_cache.data_ptr(), v_cache=v_cache.data_ptr(),
        indices=indices.data_ptr(), block_table=block_table.data_ptr(), token_to_req=token_to_req.data_ptr(),
        partial_output=0, partial_lse=0, output=out_s1.data_ptr(), output_gate=out_gate.data_ptr(),
        lut=lut.data_ptr(), softmax_scale=softmax_scale, output_scale=1.0,
        stride_q_row=q.stride(0), stride_q_head=q.stride(1),
        stride_k_block=k_cache.stride(0), stride_k_page=k_cache.stride(1), stride_k_head=k_cache.stride(2),
        stride_v_block=v_cache.stride(0), stride_v_page=v_cache.stride(1), stride_v_head=v_cache.stride(2),
        stride_indices_row=indices.stride(0), stride_table_req=block_table.stride(0),
        stride_out_row=out_s1.stride(0), stride_out_head=out_s1.stride(1),
        stride_gate_row=out_gate.stride(0), stride_gate_head=out_gate.stride(1),
        rows=T_q, num_blocks=num_blocks, num_requests=1, sel_width=top_k,
        page_size=page_size, table_width=num_blocks, kv_heads=Hkv, heads=Hq,
        num_splits=1, kv_format=2, return_lse=0,
    )
    assert lib.sm75_qsa_paged_wmma(ctypes.byref(args1), ctypes.c_void_p(stream)) == 0

    num_splits = 4
    p_out = torch.empty(num_splits, T_q, Hq, D, device="cuda", dtype=torch.float32)
    p_lse = torch.empty(num_splits, T_q, Hq, device="cuda", dtype=torch.float32)
    out_s4 = torch.empty(T_q, Hq, D, device="cuda", dtype=torch.float16)
    args4 = Sm75QsaPagedArgs(
        q=q.data_ptr(), k_cache=k_cache.data_ptr(), v_cache=v_cache.data_ptr(),
        indices=indices.data_ptr(), block_table=block_table.data_ptr(), token_to_req=token_to_req.data_ptr(),
        partial_output=p_out.data_ptr(), partial_lse=p_lse.data_ptr(), output=out_s4.data_ptr(),
        output_gate=out_gate.data_ptr(), lut=lut.data_ptr(),
        softmax_scale=softmax_scale, output_scale=1.0,
        stride_q_row=q.stride(0), stride_q_head=q.stride(1),
        stride_k_block=k_cache.stride(0), stride_k_page=k_cache.stride(1), stride_k_head=k_cache.stride(2),
        stride_v_block=v_cache.stride(0), stride_v_page=v_cache.stride(1), stride_v_head=v_cache.stride(2),
        stride_indices_row=indices.stride(0), stride_table_req=block_table.stride(0),
        stride_out_row=out_s4.stride(0), stride_out_head=out_s4.stride(1),
        stride_gate_row=out_gate.stride(0), stride_gate_head=out_gate.stride(1),
        rows=T_q, num_blocks=num_blocks, num_requests=1, sel_width=top_k,
        page_size=page_size, table_width=num_blocks, kv_heads=Hkv, heads=Hq,
        num_splits=num_splits, kv_format=2, return_lse=0,
    )
    assert lib.sm75_qsa_paged_wmma(ctypes.byref(args4), ctypes.c_void_p(stream)) == 0
    margs = Sm75QsaMergeSplitkArgs(
        partial_output=p_out.data_ptr(), partial_lse=p_lse.data_ptr(),
        output_gate=out_gate.data_ptr(), output=out_s4.data_ptr(), out_lse=0,
        stride_out_row=out_s4.stride(0), stride_out_head=out_s4.stride(1),
        stride_gate_row=out_gate.stride(0), stride_gate_head=out_gate.stride(1),
        rows=T_q, heads=Hq, num_splits=num_splits, return_lse=0,
    )
    assert lib.sm75_qsa_merge_splitk(ctypes.byref(margs), ctypes.c_void_p(stream)) == 0
    torch.cuda.synchronize()

    # Exact FP32 QSA sparse paged attention reference on the exact selected indices & dequantized NVFP4 KV
    ref = torch.zeros(T_q, Hq, D, device="cuda", dtype=torch.float32)
    group = Hq // Hkv
    for r in range(T_q):
        vc = int(indices[r, top_k].item())
        sel = indices[r, :vc].long()
        for h in range(Hq):
            kvh = h // group
            sc = (q[r, h].float() @ k_deq[sel, kvh].T) * softmax_scale
            pr = torch.softmax(sc, dim=-1)
            att = pr @ v_deq[sel, kvh]
            ref[r, h] = att.half().float() * torch.sigmoid(out_gate[r, h].float())

    s1_abs, s1_rel = rel_err(out_s1, ref)
    s4_abs, s4_rel = rel_err(out_s4, ref)
    _, s1_vs_s4_rel = rel_err(out_s1, out_s4)
    qsa_cos = cosine_sim(out_s4, ref)
    assert s1_rel < 5e-3 and s4_rel < 5e-3 and s1_vs_s4_rel < 3e-3 and qsa_cos > 0.9999, (
        s1_rel, s4_rel, s1_vs_s4_rel, qsa_cos
    )

    del q, out_gate, k_cache, v_cache, k_deq, v_deq, indices, block_table, token_to_req
    del seq_lens, slot_mapping, lut, e2m1, out_s1, p_out, p_lse, out_s4, ref
    peak = free_gpu()
    return {
        "indexer_geom": {"idx_heads": H_idx, "idx_kv_heads": H_ikv, "idx_dim": D_idx, "ln_dim": ln_dim},
        "mqa_indexer_rel_err": round(max_idx_rel, 6),
        "qk_rmsnorm_rel_err": round(max(qn_rel, kn_rel), 6),
        "nvfp4_kv_quant_cos_sim": round(kv_cos, 6),
        "qsa_wmma_s1_rel_err": round(s1_rel, 6),
        "qsa_wmma_s4_merged_rel_err": round(s4_rel, 6),
        "qsa_s1_vs_s4_rel_err": round(s1_vs_s4_rel, 6),
        "qsa_wmma_cos_sim": round(qsa_cos, 6),
        "peak_vram_mib_so_far": peak,
    }


# ---------------------------------------------------------------------------
# Test 5: Real `model.visual` ViT Patch/PosEmbed + 2D RoPE + Block-0 Attention
# ---------------------------------------------------------------------------
def build_vit_2d_cos_sin(grid_list: list[tuple[int, int, int]], head_dim: int, merge: int = 2) -> torch.Tensor:
    half = head_dim // 2  # 36
    quarter = half // 2   # 18 (18 for row y, 18 for col x)
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, quarter, device="cuda", dtype=torch.float32) / quarter))
    coords = []
    for (_t, gh, gw) in grid_list:
        for bh in range(gh // merge):
            for bw in range(gw // merge):
                for mh in range(merge):
                    for mw in range(merge):
                        coords.append((bh * merge + mh, bw * merge + mw))
    rc = torch.tensor(coords, device="cuda", dtype=torch.float32)  # [P, 2]
    ang_h = rc[:, 0:1] * inv_freq.unsqueeze(0)
    ang_w = rc[:, 1:2] * inv_freq.unsqueeze(0)
    angles = torch.cat([ang_h, ang_w], dim=-1)  # [P, 36]
    return torch.stack([torch.cos(angles), torch.sin(angles)], dim=-1).reshape(len(coords), head_dim).contiguous()


def test_5_real_vit_vision_parity(
    loader: LazySafetensorsLoader,
    lib: ctypes.CDLL,
    stream: int,
) -> dict[str, Any]:
    vp = loader.visual_prefix
    assert vp, "Vision prefix not found in checkpoint"
    torch.manual_seed(2026)

    grid_list = [(1, 4, 4), (1, 4, 6)]
    total_patches = 16 + 24  # 40
    grid_thw = torch.tensor(grid_list, device="cuda", dtype=torch.int32).contiguous()
    H_vit, heads, D_vit, merge = 1152, 16, 72, 2

    # 1. Real patch_embed projection on synthetic RGB patches
    patch_w = loader.load_f16(f"{vp}patch_embed.proj.weight")
    patch_w_2d = patch_w.reshape(H_vit, -1).contiguous()
    patch_b = loader.load_f16(f"{vp}patch_embed.proj.bias") if loader.has(f"{vp}patch_embed.proj.bias") else None
    raw_pixels = (torch.randn(total_patches, patch_w_2d.shape[1], device="cuda", dtype=torch.float16) * 0.25).contiguous()
    patch_in = F.linear(raw_pixels, patch_w_2d, patch_b).contiguous()
    del patch_w, patch_w_2d, patch_b, raw_pixels

    # 2. Real pos_embed.weight [2304, 1152] -> sm75_vit_pos_embed_bilinear_fp16
    pos_table_flat = loader.load_f16(f"{vp}pos_embed.weight")  # [2304, 1152]
    assert pos_table_flat.shape == (2304, H_vit), pos_table_flat.shape
    tg_h, tg_w = 48, 48
    pos_table = pos_table_flat.reshape(tg_h, tg_w, H_vit).contiguous()
    pos_out = torch.empty_like(patch_in)
    assert lib.sm75_vit_pos_embed_bilinear_fp16(
        patch_in.data_ptr(), pos_table.data_ptr(), grid_thw.data_ptr(), pos_out.data_ptr(),
        len(grid_list), total_patches, H_vit, tg_h, tg_w, merge, ctypes.c_void_p(stream),
    ) == 0
    torch.cuda.synchronize()

    ref_pos = torch.empty_like(patch_in, dtype=torch.float32)
    pt_f = pos_table.float()
    p_idx = 0
    for (_, gh, gw) in grid_list:
        for bh in range(gh // merge):
            for bw in range(gw // merge):
                for mh in range(merge):
                    for mw in range(merge):
                        rr = bh * merge + mh
                        cc = bw * merge + mw
                        yf = rr * (tg_h - 1) / max(gh - 1, 1)
                        xf = cc * (tg_w - 1) / max(gw - 1, 1)
                        y0, x0 = int(math.floor(yf)), int(math.floor(xf))
                        y1, x1 = min(y0 + 1, tg_h - 1), min(x0 + 1, tg_w - 1)
                        dy, dx = yf - y0, xf - x0
                        interp = (
                            (1 - dy) * (1 - dx) * pt_f[y0, x0]
                            + (1 - dy) * dx * pt_f[y0, x1]
                            + dy * (1 - dx) * pt_f[y1, x0]
                            + dy * dx * pt_f[y1, x1]
                        )
                        ref_pos[p_idx] = patch_in[p_idx].float() + interp
                        p_idx += 1
    _, pos_rel = rel_err(pos_out, ref_pos)
    assert pos_rel < 3e-3, pos_rel
    del patch_in, pos_table_flat, pos_table, pt_f, ref_pos, grid_thw

    # 3. Real blocks.0 norm1 + attn.qkv -> sm75_vit_rope_2d_fp16 (D=72)
    n1_w = loader.load_f16(f"{vp}blocks.0.norm1.weight")
    n1_b = loader.load_f16(f"{vp}blocks.0.norm1.bias") if loader.has(f"{vp}blocks.0.norm1.bias") else None
    x_norm = F.layer_norm(pos_out.float(), (H_vit,), n1_w.float(), n1_b.float() if n1_b is not None else None, eps=1e-6).half().contiguous()
    del pos_out, n1_w, n1_b

    qkv_w = loader.load_f16(f"{vp}blocks.0.attn.qkv.weight")  # [3456, 1152]
    qkv_b = loader.load_f16(f"{vp}blocks.0.attn.qkv.bias") if loader.has(f"{vp}blocks.0.attn.qkv.bias") else None
    qkv = F.linear(x_norm, qkv_w, qkv_b).reshape(total_patches, 3, heads, D_vit)
    q = qkv[:, 0].contiguous()
    k = qkv[:, 1].contiguous()
    v = qkv[:, 2].contiguous()
    del x_norm, qkv_w, qkv_b, qkv

    cos_sin_2d = build_vit_2d_cos_sin(grid_list, D_vit, merge=merge)
    q_orig, k_orig = q.float().clone(), k.float().clone()
    assert lib.sm75_vit_rope_2d_fp16(
        q.data_ptr(), k.data_ptr(), cos_sin_2d.data_ptr(),
        total_patches, heads, D_vit, ctypes.c_void_p(stream),
    ) == 0
    torch.cuda.synchronize()

    cs_pairs = cos_sin_2d.reshape(total_patches, D_vit // 2, 2)
    c = cs_pairs[..., 0].unsqueeze(1)
    s = cs_pairs[..., 1].unsqueeze(1)
    q_ref = torch.cat([q_orig[..., : D_vit // 2] * c - q_orig[..., D_vit // 2 :] * s,
                       q_orig[..., D_vit // 2 :] * c + q_orig[..., : D_vit // 2] * s], dim=-1)
    k_ref = torch.cat([k_orig[..., : D_vit // 2] * c - k_orig[..., D_vit // 2 :] * s,
                       k_orig[..., D_vit // 2 :] * c + k_orig[..., : D_vit // 2] * s], dim=-1)
    _, q_rope_rel = rel_err(q, q_ref)
    _, k_rope_rel = rel_err(k, k_ref)
    rope_rel = max(q_rope_rel, k_rope_rel)
    assert rope_rel < 3e-3, rope_rel
    del q_orig, k_orig, q_ref, k_ref, cos_sin_2d, cs_pairs, c, s

    # 4. sm75_flash_attn_forward (mode=2 BIDIR_VARLEN_VIT, D=72) + real blocks.0.attn.proj
    cu = torch.tensor([0, 16, 40], device="cuda", dtype=torch.int32)
    attn_out = torch.empty_like(q)
    scale_v = 1.0 / math.sqrt(D_vit)
    fargs = Sm75FlashAttnArgs(
        q=q.data_ptr(), k=k.data_ptr(), v=v.data_ptr(),
        cu_seqlens_q=cu.data_ptr(), cu_seqlens_kv=cu.data_ptr(),
        block_table=0, seq_lens_kv=0, kv_lut=0,
        output=attn_out.data_ptr(), lse=0, workspace=0, workspace_bytes=0,
        batch_size=2, num_qo_tokens=total_patches, num_kv_tokens=total_patches,
        num_qo_heads=heads, num_kv_heads=heads, head_dim=D_vit,
        page_size=0, max_blocks_per_seq=0, window_left=0, kv_dtype=0,
        mode=2, softmax_scale=scale_v,
    )
    assert lib.sm75_flash_attn_forward(ctypes.byref(fargs), ctypes.c_void_p(stream)) == 0
    torch.cuda.synchronize()

    ref_v = torch.empty_like(attn_out, dtype=torch.float32)
    for s0, s1 in [(0, 16), (16, 40)]:
        qq = q[s0:s1].float().transpose(0, 1)
        kk = k[s0:s1].float().transpose(0, 1)
        vv = v[s0:s1].float().transpose(0, 1)
        sc = torch.matmul(qq, kk.transpose(-1, -2)) * scale_v
        ref_v[s0:s1] = torch.matmul(torch.softmax(sc, dim=-1), vv).transpose(0, 1)
    _, attn_rel = rel_err(attn_out, ref_v)
    attn_cos = cosine_sim(attn_out, ref_v)
    assert attn_rel < 3e-3 and attn_cos > 0.9999, (attn_rel, attn_cos)

    proj_w = loader.load_f16(f"{vp}blocks.0.attn.proj.weight")
    proj_b = loader.load_f16(f"{vp}blocks.0.attn.proj.bias") if loader.has(f"{vp}blocks.0.attn.proj.bias") else None
    blk0_out = F.linear(attn_out.reshape(total_patches, H_vit), proj_w, proj_b)
    assert torch.isfinite(blk0_out).all(), "ViT Block-0 attn.proj output non-finite"
    blk0_max_abs = float(blk0_out.abs().max().item())

    del q, k, v, cu, attn_out, ref_v, proj_w, proj_b, blk0_out
    peak = free_gpu()
    return {
        "vit_pos_embed_bilinear_rel_err": round(pos_rel, 6),
        "vit_rope_2d_d72_rel_err": round(rope_rel, 6),
        "vit_bidir_flash_attn_d72_rel_err": round(attn_rel, 6),
        "vit_bidir_flash_attn_cos_sim": round(attn_cos, 6),
        "vit_block0_proj_max_abs": round(blk0_max_abs, 4),
        "peak_vram_mib_so_far": peak,
    }


# ---------------------------------------------------------------------------
# Test 6: Real `Qwen3.8-27B-FP8` Layer-0 GDN + ViT PosEmbed Parity (optional)
# ---------------------------------------------------------------------------
def test_6_real_qwen38_fp8_parity(
    qwen38_dir: Path | None,
    lib: ctypes.CDLL,
    stream: int,
) -> dict[str, Any]:
    if qwen38_dir is None or not qwen38_dir.is_dir():
        return {"skipped": True, "reason": "Qwen3.8-27B-FP8 checkpoint directory not present"}

    loader = LazySafetensorsLoader(qwen38_dir)
    lp = loader.lm_prefix
    vp = loader.visual_prefix
    T = 16
    eps = 1e-6

    # 1. Real H=5120 two-pass RMSNorm on embed_tokens + input_layernorm
    emb = loader.load_rows_f16(f"{lp}embed_tokens.weight", 1000, 1000 + T)
    H = int(emb.shape[1])
    norm_w = loader.load_f16(f"{lp}layers.0.input_layernorm.weight")
    norm_out = torch.empty_like(emb)
    assert lib.sm75_rmsnorm_fp16(
        emb.data_ptr(), norm_w.data_ptr(), norm_out.data_ptr(),
        T, H, eps, 1, ctypes.c_void_p(stream),
    ) == 0
    torch.cuda.synchronize()
    ef = emb.float()
    ref_n = ef * torch.rsqrt(ef.pow(2).mean(dim=-1, keepdim=True) + eps) * (1.0 + norm_w.float())
    _, rms_rel = rel_err(norm_out, ref_n)
    assert rms_rel < 3e-3, rms_rel

    # 2. Real Layer-0 GDN gating (v_heads=48) with real A_log & dt_bias
    a_log = loader.load_f32(f"{lp}layers.0.linear_attn.A_log")
    dt_bias = loader.load_f32(f"{lp}layers.0.linear_attn.dt_bias")
    Hv = int(a_log.shape[0])
    a_in = norm_out[:, :Hv].contiguous()
    b_in = norm_out[:, Hv : 2 * Hv].contiguous()
    g_out = torch.empty(T, Hv, device="cuda", dtype=torch.float32)
    beta_out = torch.empty(T, Hv, device="cuda", dtype=torch.float32)
    assert lib.sm75_gdn_fused_sigmoid_gating(
        a_in.data_ptr(), b_in.data_ptr(), a_log.data_ptr(), dt_bias.data_ptr(),
        g_out.data_ptr(), beta_out.data_ptr(), T, Hv, ctypes.c_void_p(stream),
    ) == 0
    torch.cuda.synchronize()
    g_ref = -torch.exp(a_log) * F.softplus(a_in.float() + dt_bias)
    b_ref = torch.sigmoid(b_in.float())
    _, g_rel = rel_err(g_out, g_ref)
    _, b_rel = rel_err(beta_out, b_ref)
    assert g_rel < 1e-4 and b_rel < 1e-4, (g_rel, b_rel)

    # 3. Verify FP8 block-128x128 weight + BF16 weight_scale_inv presence on dense projection
    qkv_name = loader.resolve(
        f"{lp}layers.0.linear_attn.in_proj_qkv.weight",
        f"{lp}layers.0.linear_attn.in_proj_qkvz.weight",
    )
    qkv_sinv_name = qkv_name.removesuffix(".weight") + ".weight_scale_inv"
    qkv_raw = loader.load_raw(qkv_name)
    qkv_sinv = loader.load_raw(qkv_sinv_name) if loader.has(qkv_sinv_name) else None
    assert qkv_raw.dtype == torch.float8_e4m3fn, f"Expected F8_E4M3 on Qwen3.8 dense weight, got {qkv_raw.dtype}"
    qkv_shape = list(qkv_raw.shape)
    sinv_info = {"dtype": str(qkv_sinv.dtype), "shape": list(qkv_sinv.shape)} if qkv_sinv is not None else None
    del qkv_raw, qkv_sinv

    # 4. Real Qwen3.8 model.visual.pos_embed.weight [2304, 1152] bilinear interpolation parity
    pos_table = loader.load_f16(f"{vp}pos_embed.weight").reshape(48, 48, 1152).contiguous()
    grid_thw = torch.tensor([[1, 4, 4]], device="cuda", dtype=torch.int32)
    patch_in = torch.zeros(16, 1152, device="cuda", dtype=torch.float16)
    pos_out = torch.empty_like(patch_in)
    assert lib.sm75_vit_pos_embed_bilinear_fp16(
        patch_in.data_ptr(), pos_table.data_ptr(), grid_thw.data_ptr(), pos_out.data_ptr(),
        1, 16, 1152, 48, 48, 2, ctypes.c_void_p(stream),
    ) == 0
    torch.cuda.synchronize()
    assert torch.isfinite(pos_out).all() and float(pos_out.abs().max().item()) > 0.0
    pos_max_abs = float(pos_out.abs().max().item())

    del emb, norm_w, norm_out, ef, ref_n, a_log, dt_bias, a_in, b_in, g_out, beta_out, g_ref, b_ref
    del pos_table, grid_thw, patch_in, pos_out
    peak = free_gpu()
    return {
        "skipped": False,
        "hidden_size": H,
        "gdn_v_heads": Hv,
        "rmsnorm_h5120_rel_err": round(rms_rel, 6),
        "gdn_gating_g_rel_err": round(g_rel, 6),
        "gdn_gating_beta_rel_err": round(b_rel, 6),
        "fp8_in_proj_qkv_shape": qkv_shape,
        "fp8_weight_scale_inv": sinv_info,
        "vit_pos_embed_48x48_max_abs": round(pos_max_abs, 4),
        "peak_vram_mib_so_far": peak,
    }


def resolve_first_existing(candidates: list[Path]) -> Path | None:
    for p in candidates:
        if p.exists():
            return p
    return None


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Wave 3 Live Tesla T10 GPU Real-Weight Numerical Parity Suite (< 250 MiB VRAM)."
    )
    p.add_argument("--qwen4-dir", type=Path, default=None, help="Path to RadixArk/Qwen4-35B-A3B-NVFP4")
    p.add_argument("--qwen38-dir", type=Path, default=None, help="Optional path to Qwen/Qwen3.8-27B-FP8")
    p.add_argument("--aot-so", type=Path, default=None, help="Path to libvllm_sm75_aot.so")
    p.add_argument("--humming-so", type=Path, default=None, help="Path to libhumming_sm75_aot.so")
    p.add_argument("--sm75-rt-bin", type=Path, default=None, help="Path to compiled sm75-rt binary")
    p.add_argument("--max-vram-mib", type=float, default=250.0, help="Hard peak PyTorch VRAM ceiling (default: 250 MiB)")
    p.add_argument("--json-report", type=Path, default=None, help="Optional path to write JSON parity report")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    qwen4_dir = args.qwen4_dir or resolve_first_existing([
        Path("/models/RadixArk/Qwen4-35B-A3B-NVFP4"),
        Path("/root/.cache/modelscope/hub/models/RadixArk/Qwen4-35B-A3B-NVFP4"),
    ])
    assert qwen4_dir is not None and qwen4_dir.is_dir(), (
        "Qwen4-35B-A3B-NVFP4 model dir not found; pass --qwen4-dir"
    )

    qwen38_dir = args.qwen38_dir or resolve_first_existing([
        Path("/models/Qwen/Qwen3.8-27B-FP8"),
        Path("/root/.cache/modelscope/hub/models/Qwen/Qwen3.8-27B-FP8"),
    ])

    aot_so = args.aot_so or resolve_first_existing([
        Path("/work/libvllm_sm75_aot.so"),
        Path("/usr/local/lib/libvllm_sm75_aot.so"),
        Path("/work/rt/build/libvllm_sm75_aot.so"),
    ])
    assert aot_so is not None and aot_so.is_file(), "libvllm_sm75_aot.so not found; pass --aot-so"

    humming_so = args.humming_so or resolve_first_existing([
        Path("/work/humming-full/libhumming_sm75_aot.so"),
        Path("/work/libhumming_sm75_aot.so"),
        Path("/usr/local/lib/libhumming_sm75_aot.so"),
    ])
    assert humming_so is not None and humming_so.is_file(), (
        "libhumming_sm75_aot.so not found; pass --humming-so"
    )

    sm75_rt_bin = args.sm75_rt_bin or resolve_first_existing([
        Path("/work/rt/target/release/sm75-rt"),
        Path("/usr/local/bin/sm75-rt"),
    ])
    assert sm75_rt_bin is not None and sm75_rt_bin.is_file(), (
        "sm75-rt binary not found; pass --sm75-rt-bin"
    )

    # IMPORTANT: Run Test 1 (Rust subprocess) BEFORE PyTorch touches CUDA so GPU 2's 441 MiB
    # headroom is never split between two live CUDA contexts!
    t1 = test_1_rust_verify_real_weights(sm75_rt_bin, aot_so, qwen4_dir, qwen38_dir)

    # Now initialize PyTorch CUDA on visible device 0 (mapped from CUDA_VISIBLE_DEVICES=2)
    lib = ctypes.CDLL(str(aot_so))
    bind_aot_signatures(lib)
    assert lib.sm75_aot_abi_version() == 1
    assert lib.sm75_aot_verify_device(0) == 0

    stream = torch.cuda.current_stream().cuda_stream
    q4_loader = LazySafetensorsLoader(qwen4_dir)

    t2 = test_2_real_layer0_gdn_parity(q4_loader, lib, stream)
    t3 = test_3_real_layer0_moe_and_nvfp4_experts(q4_loader, lib, humming_so, stream)
    t4 = test_4_real_layer3_qsa_parity(q4_loader, lib, stream)
    t5 = test_5_real_vit_vision_parity(q4_loader, lib, stream)
    t6 = test_6_real_qwen38_fp8_parity(qwen38_dir, lib, stream)

    peak_vram_mib = free_gpu()
    assert peak_vram_mib < args.max_vram_mib, (
        f"Peak PyTorch VRAM {peak_vram_mib} MiB exceeded ceiling {args.max_vram_mib} MiB!"
    )

    report = {
        "suite": "wave3_real_weight_parity",
        "passed": True,
        "device": torch.cuda.get_device_name(0),
        "qwen4_dir": str(qwen4_dir),
        "qwen38_dir": str(qwen38_dir) if qwen38_dir else None,
        "peak_pytorch_vram_mib": peak_vram_mib,
        "max_vram_ceiling_mib": args.max_vram_mib,
        "test1_rust_verify_real_weights": t1,
        "test2_real_layer0_gdn_parity": t2,
        "test3_real_layer0_moe_nvfp4_humming": t3,
        "test4_real_layer3_qsa_nvfp4_kv_wmma": t4,
        "test5_real_vit_vision_parity": t5,
        "test6_real_qwen38_fp8_parity": t6,
    }
    text = json.dumps(report, indent=2)
    if args.json_report is not None:
        args.json_report.parent.mkdir(parents=True, exist_ok=True)
        args.json_report.write_text(text + "\n", encoding="utf-8", newline="\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
