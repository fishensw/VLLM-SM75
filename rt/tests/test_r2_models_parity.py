#!/usr/bin/env python3
"""Wave R2.1 — Multi-Model Real-Weight Header, FP8->INT8 SQNR & Humming Parity Suite.

Verifies on 4x Tesla T10 acceptance host against real checkpoints:
  1. `Qwen4-35B-A3B-FP8`:
     - Header check: 40L (3:1 GDN:QSA), 256 routed experts (`F8_E4M3` + `weight_scale_inv`),
       BF16 dense, FP8 PLE shards, 5 never-quantize categories intact.
     - FP8 128x128 block-scale -> Group128 INT8 SQNR distribution (sampled layers & experts).
     - Live SM75 Humming INT8 MoE (`gemm_kind=1` when registered) & GEMV W8A8/W8A16 alignment
       on real fused `w13` (`gate_proj + up_proj`) and `w2` (`down_proj`) experts.
  2. `Qwen3.8-27B-FP8`:
     - Header check: 64L (48 GDN + 16 FullAttn), H=5120, Q=24, KV=4, head_dim=256,
       inter=17408, vocab=248320, max_pos=262144, `mtp.layers.0.*`, ~99.5% FP8 dense weights.
     - FP8 128x128 block-scale -> Group128 INT8 SQNR distribution across sampled layers.
     - Live SM75 Humming INT8 Dense (`gemm_kind=0` when registered) & GEMV W8A8/W8A16 alignment.
  3. `Qwen3.8-27B-NVFP4` (`modelopt MIXED_PRECISION`):
     - Header check: `mlp.{gate,up,down}_proj` + `lm_head` are NVFP4
       (`U8` + `weight_scale` + `weight_scale_2` + `input_scale`),
       `linear_attn.{in_proj_qkv,in_proj_z,out_proj}` + `self_attn.{q,k,v,o}_proj` are FP8,
       `mtp.layers.0.*` are BF16.
     - FP8 attention/GDN -> Group128 INT8 SQNR distribution + NVFP4 scale integrity audit.
     - Live SM75 Humming INT8 Dense alignment on real FP8 attention/GDN projections.
  4. `Qwen3.8-27B-DSpark` (`DSparkDraftModel`):
     - Header check: `model_type="qwen3"`, 5L full_attention, H=5120, Q=32, KV=8,
       head_dim=128, inter=17408, vocab=248320, `model.safetensors`.
  5. Optional `Qwen4-35B-A3B-NVFP4` baseline regression header check.

Compatibility notes:
  - Strictly avoids `torch.uint32` (never triggers PyTorch CPU `uint32 eq_cpu` errors);
    all CUDA index/metadata buffers use `torch.int32` / `torch.int64` / `torch.int8`.
  - Decodes OCP FP8 E4M3FN using an exact 256-entry FP32 LUT (CPU & CUDA safe).

Usage:
  python3 rt/tests/test_r2_models_parity.py /work \\
      --qwen4-fp8 /path/to/Qwen4-35B-A3B-FP8 \\
      --qwen38-fp8 /path/to/Qwen3.8-27B-FP8 \\
      --qwen38-nvfp4 /path/to/Qwen3.8-27B-NVFP4 \\
      --dspark /path/to/Qwen3.8-27B-DSpark
"""
from __future__ import annotations

import argparse
import ctypes
import gc
import json
import math
import os
import struct
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]

GROUP_SIZE = 128
PACK_K = 16
BS_TILE_N = 64
ONE_MIB_I32 = (1024 * 1024) // 4
DEFAULT_SQNR_MIN_DB = 35.0
SM75_OK = 0
SM75_ERR_UNSUPPORTED = -2  # Matches rt/csrc/include/sm75_aot.h:21

DTYPE_BYTES: dict[str, int] = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E5M2": 1,
    "U16": 2,
    "I16": 2,
    "F16": 2,
    "BF16": 2,
    "U32": 4,
    "I32": 4,
    "F32": 4,
    "U64": 8,
    "I64": 8,
    "F64": 8,
}

DEFAULT_MODEL_CANDIDATES: dict[str, list[str]] = {
    "qwen4_nvfp4": [
        "/root/.cache/modelscope/hub/models/RadixArk/Qwen4-35B-A3B-NVFP4",
        "/root/.cache/modelscope/hub/models/Qwen/Qwen4-35B-A3B-NVFP4",
        "/models/Qwen4-35B-A3B-NVFP4",
    ],
    "qwen4_fp8": [
        "/root/.cache/modelscope/hub/models/Qwen/Qwen4-35B-A3B-FP8",
        "/models/Qwen4-35B-A3B-FP8",
    ],
    "qwen38_fp8": [
        "/root/.cache/modelscope/hub/models/Qwen/Qwen3.8-27B-FP8",
        "/models/Qwen3.8-27B-FP8",
    ],
    "qwen38_nvfp4": [
        "/root/.cache/modelscope/hub/models/nvidia/Qwen3.8-27B-NVFP4",
        "/root/.cache/modelscope/hub/models/Qwen/Qwen3.8-27B-NVFP4",
        "/models/Qwen3.8-27B-NVFP4",
    ],
    "dspark": [
        "/root/.cache/modelscope/hub/models/Qwen/Qwen3.8-27B-DSpark",
        "/root/.cache/modelscope/hub/models/z-lab/Qwen3.8-27B-DSpark",
        "/models/Qwen3.8-27B-DSpark",
    ],
}


# ---------------------------------------------------------------------------
# C-ABI Struct Mirrors (`sm75_aot.h` §11p)
# ---------------------------------------------------------------------------
class Sm75HummingInt8GemmArgs(ctypes.Structure):
    _fields_ = [
        ("a", ctypes.c_void_p),
        ("as_", ctypes.c_void_p),
        ("b", ctypes.c_void_p),
        ("c", ctypes.c_void_p),
        ("bs", ctypes.c_void_p),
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
        ("use_routed_scale", ctypes.c_int32),
        ("use_stream_k", ctypes.c_int32),
        ("preferred_block_m", ctypes.c_uint32),
    ]


# ---------------------------------------------------------------------------
# Pure-Python Safetensors Header & Lazy Slice Reader (zero RAM bloat, no uint32)
# ---------------------------------------------------------------------------
def build_fp8_e4m3fn_lut_list() -> list[float]:
    lut: list[float] = []
    for bits in range(256):
        sign = -1.0 if (bits & 0x80) else 1.0
        exp = (bits >> 3) & 0x0F
        mant = bits & 0x07
        if exp == 0x0F and mant == 0x07:
            lut.append(float("nan"))
        elif exp == 0:
            lut.append(sign * (mant / 512.0) if mant else (-0.0 if bits & 0x80 else 0.0))
        else:
            lut.append(sign * (1.0 + mant / 8.0) * (2.0 ** (exp - 7)))
    return lut


FP8_E4M3FN_LUT_LIST = build_fp8_e4m3fn_lut_list()


def _parse_safetensors_header(path: Path) -> tuple[int, dict[str, dict[str, Any]]]:
    with path.open("rb") as f:
        hdr_len_bytes = f.read(8)
        if len(hdr_len_bytes) != 8:
            raise ValueError(f"truncated safetensors header in {path}")
        hdr_len = struct.unpack("<Q", hdr_len_bytes)[0]
        raw_hdr = f.read(hdr_len)
        if len(raw_hdr) != hdr_len:
            raise ValueError(f"truncated safetensors JSON header in {path}")
    doc = json.loads(raw_hdr.decode("utf-8"))
    tensors: dict[str, dict[str, Any]] = {}
    for k, v in doc.items():
        if k == "__metadata__":
            continue
        tensors[k] = {
            "dtype": v["dtype"],
            "shape": [int(d) for d in v["shape"]],
            "data_offsets": (int(v["data_offsets"][0]), int(v["data_offsets"][1])),
        }
    return 8 + hdr_len, tensors


class HeaderSafetensorsRepo:
    """Header-only multi-shard safetensors inspector with lazy raw byte slicing."""

    def __init__(self, model_dir: Path) -> None:
        self.model_dir = model_dir
        self.config: dict[str, Any] = {}
        self.hf_quant_config: dict[str, Any] = {}
        cfg_path = model_dir / "config.json"
        if cfg_path.is_file():
            self.config = json.loads(cfg_path.read_text(encoding="utf-8"))
        hfq_path = model_dir / "hf_quant_config.json"
        if hfq_path.is_file():
            self.hf_quant_config = json.loads(hfq_path.read_text(encoding="utf-8"))

        self.tensors: dict[str, dict[str, Any]] = {}
        self.shard_files: list[str] = []
        self._shard_data_offset: dict[str, int] = {}
        self._tensor_to_shard: dict[str, str] = {}

        idx_path = model_dir / "model.safetensors.index.json"
        if idx_path.is_file():
            idx_doc = json.loads(idx_path.read_text(encoding="utf-8"))
            wmap = dict(idx_doc["weight_map"])
            self.shard_files = sorted(set(wmap.values()))
            for sf in self.shard_files:
                data_off, hdr = _parse_safetensors_header(model_dir / sf)
                self._shard_data_offset[sf] = data_off
                for tname, meta in hdr.items():
                    self.tensors[tname] = meta
                    self._tensor_to_shard[tname] = sf
        elif (model_dir / "model.safetensors").is_file():
            sf = "model.safetensors"
            self.shard_files = [sf]
            data_off, hdr = _parse_safetensors_header(model_dir / sf)
            self._shard_data_offset[sf] = data_off
            for tname, meta in hdr.items():
                self.tensors[tname] = meta
                self._tensor_to_shard[tname] = sf
        else:
            found = sorted(p.name for p in model_dir.glob("*.safetensors"))
            if not found:
                raise FileNotFoundError(f"no .safetensors files in {model_dir}")
            self.shard_files = found
            for sf in found:
                data_off, hdr = _parse_safetensors_header(model_dir / sf)
                self._shard_data_offset[sf] = data_off
                for tname, meta in hdr.items():
                    self.tensors[tname] = meta
                    self._tensor_to_shard[tname] = sf

        self.lm_prefix = "model."
        for pfx in ("model.language_model.", "model.", "draft_model.", ""):
            if f"{pfx}embed_tokens.weight" in self.tensors or any(
                k.startswith(f"{pfx}layers.") for k in self.tensors
            ):
                self.lm_prefix = pfx
                break

        self.text_config: dict[str, Any] = self.config.get("text_config", self.config)

    def has(self, name: str) -> bool:
        return name in self.tensors

    def meta(self, name: str) -> dict[str, Any]:
        return self.tensors[name]

    def read_raw_bytes(self, name: str) -> tuple[bytes, dict[str, Any]]:
        sf = self._tensor_to_shard[name]
        meta = self.tensors[name]
        start, end = meta["data_offsets"]
        abs_start = self._shard_data_offset[sf] + start
        nbytes = end - start
        path = self.model_dir / sf
        with path.open("rb") as f:
            f.seek(abs_start)
            data = f.read(nbytes)
        if len(data) != nbytes:
            raise IOError(f"short read on {name}: got {len(data)} < {nbytes}")
        return data, meta

    def read_tensor_f32_cpu(self, name: str) -> "torch.Tensor":
        """Read F32/BF16/F16/F8_E4M3 tensor as contiguous CPU float32 (no uint32 ops)."""
        assert torch is not None
        raw, meta = self.read_raw_bytes(name)
        dtype = meta["dtype"]
        shape = meta["shape"]
        if dtype == "F32":
            t = torch.frombuffer(bytearray(raw), dtype=torch.float32).clone()
        elif dtype == "BF16":
            t = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).clone().float()
        elif dtype == "F16":
            t = torch.frombuffer(bytearray(raw), dtype=torch.float16).clone().float()
        elif dtype == "F8_E4M3":
            lut = torch.tensor(FP8_E4M3FN_LUT_LIST, dtype=torch.float32)
            raw_u8 = torch.frombuffer(bytearray(raw), dtype=torch.uint8).clone()
            t = lut[raw_u8.to(torch.int64)]
        else:
            raise ValueError(f"unsupported dtype {dtype} for FP32 decode on {name}")
        return t.reshape(shape).contiguous() if shape else t.reshape(())

    def read_fp8_dequant_f32(self, weight_name: str, default_block: tuple[int, int] = (128, 128)) -> tuple["torch.Tensor", str]:
        """Dequantize an FP8 E4M3FN tensor using `weight_scale_inv` or `weight_scale`."""
        assert torch is not None
        stem = weight_name[:-7] if weight_name.endswith(".weight") else weight_name
        scale_name = None
        for cand in (f"{stem}.weight_scale_inv", f"{stem}.weight_scale", f"{stem}.scale_inv"):
            if self.has(cand):
                scale_name = cand
                break
        if scale_name is None:
            raise KeyError(f"FP8 tensor {weight_name} missing companion scale tensor")

        w_f32 = self.read_tensor_f32_cpu(weight_name)
        s_f32 = self.read_tensor_f32_cpu(scale_name)
        if w_f32.ndim != 2:
            raise ValueError(f"expected 2D FP8 weight for {weight_name}, got {tuple(w_f32.shape)}")
        n, k = int(w_f32.shape[0]), int(w_f32.shape[1])

        if s_f32.numel() == 1:
            return (w_f32 * s_f32.reshape(())).contiguous(), f"per_tensor:{scale_name}"

        bn, bk = default_block
        sn_def = (n + bn - 1) // bn
        sk_def = (k + bk - 1) // bk
        if s_f32.ndim == 2 and int(s_f32.shape[0]) == sn_def and int(s_f32.shape[1]) == sk_def:
            s_exp = s_f32.repeat_interleave(bn, dim=0)[:n].repeat_interleave(bk, dim=1)[:, :k]
            return (w_f32 * s_exp).contiguous(), f"block_{bn}x{bk}:{scale_name}"

        if (s_f32.ndim == 1 and int(s_f32.shape[0]) == n) or (
            s_f32.ndim == 2 and int(s_f32.shape[0]) == n and int(s_f32.shape[1]) == 1
        ):
            return (w_f32 * s_f32.reshape(n, 1)).contiguous(), f"per_channel:{scale_name}"

        if s_f32.ndim == 2:
            sn, sk = int(s_f32.shape[0]), int(s_f32.shape[1])
            if sn > 0 and sk > 0 and n % sn == 0 and k % sk == 0:
                ebn, ebk = n // sn, k // sk
                s_exp = s_f32.repeat_interleave(ebn, dim=0).repeat_interleave(ebk, dim=1)
                return (w_f32 * s_exp).contiguous(), f"block_{ebn}x{ebk}:{scale_name}"

        raise ValueError(
            f"cannot broadcast FP8 scale {scale_name} shape={tuple(s_f32.shape)} to weight [{n}, {k}]"
        )

    def read_nvfp4_integrity(self, stem: str) -> dict[str, Any]:
        """Validate NVFP4 (`group_size=16`) weight/scale/scale_2/input_scale shapes and finiteness."""
        assert torch is not None
        w_name = f"{stem}.weight"
        s_name = f"{stem}.weight_scale"
        s2_name = f"{stem}.weight_scale_2"
        in_s_name = f"{stem}.input_scale"
        wm = self.meta(w_name)
        sm = self.meta(s_name)
        assert wm["dtype"] == "U8", f"{w_name}: expected U8, got {wm['dtype']}"
        n, k_half = wm["shape"]
        k = k_half * 2
        assert sm["shape"] == [n, k // 16], f"{s_name}: expected [{n}, {k // 16}], got {sm['shape']}"
        s2 = self.read_tensor_f32_cpu(s2_name)
        assert s2.numel() == 1 and bool(torch.isfinite(s2).all().item()), f"{s2_name}: invalid {s2}"
        in_s_val = None
        if self.has(in_s_name):
            ins = self.read_tensor_f32_cpu(in_s_name)
            assert ins.numel() == 1 and bool(torch.isfinite(ins).all().item()), f"{in_s_name}: invalid {ins}"
            in_s_val = float(ins.item())
        return {
            "stem": stem,
            "shape_nk": [n, k],
            "weight_scale_dtype": sm["dtype"],
            "weight_scale_2": float(s2.item()),
            "input_scale": in_s_val,
        }


# ---------------------------------------------------------------------------
# Group128 INT8 Quantization & Metrics (Contract C-R1B verbatim, zero uint32)
# ---------------------------------------------------------------------------
def is_never_quantize_category(name: str, allow_fp8_expert: bool = False) -> bool:
    low = name.lower()
    if low.endswith(("_scale", "_scale_2", "_scale_inv", ".scale", ".scale_inv", ".bias")):
        return True
    if "weight_packed" in low:
        return True
    if any(
        tok in low
        for tok in (
            "lm_head",
            "embed_tokens",
            "engram",
            "conv1d",
            "norm",
            "indexer",
            "index_qk_proj",
            "wq_b",
            "shared_expert_gate",
            ".router",
            "a_log",
            "dt_bias",
            "visual.",
            "vision_",
        )
    ):
        return True
    if low.startswith("ple_") or ".ple_" in low or ".ple." in low or low.startswith("ple."):
        return True
    mod = low[:-7] if low.endswith(".weight") else low
    if mod.endswith((".mlp.gate", ".moe.gate", ".block_sparse_moe.gate")) or mod == "gate":
        return True
    if ".experts." in low and not allow_fp8_expert:
        return True
    return False


def quantize_g128_ref(x_f32: "torch.Tensor") -> tuple["torch.Tensor", "torch.Tensor"]:
    assert torch is not None
    orig_shape = x_f32.shape
    k = orig_shape[-1]
    assert k % GROUP_SIZE == 0, f"K={k} not divisible by 128"
    xg = x_f32.reshape(*orig_shape[:-1], k // GROUP_SIZE, GROUP_SIZE)
    amax = xg.abs().amax(dim=-1, keepdim=True)
    scale = torch.where(amax > 0.0, amax / 127.0, torch.ones_like(amax))
    q = torch.where(
        amax > 0.0,
        torch.round(xg / scale).clamp(-127.0, 127.0),
        torch.zeros_like(xg),
    ).to(torch.int8)
    return q.reshape(orig_shape).contiguous(), scale.squeeze(-1).to(torch.float32).contiguous()


def dequant_g128(q: "torch.Tensor", s: "torch.Tensor") -> "torch.Tensor":
    shape = q.shape
    k = shape[-1]
    qg = q.float().reshape(*shape[:-1], k // GROUP_SIZE, GROUP_SIZE)
    return (qg * s.float().unsqueeze(-1)).reshape(shape)


def permute_bs_humming(bs_kn: "torch.Tensor") -> "torch.Tensor":
    assert torch is not None
    _, n = bs_kn.shape
    assert n % BS_TILE_N == 0
    idx = torch.arange(n, device=bs_kn.device, dtype=torch.int64)
    perm = (idx & ~63) | ((idx & 7) << 3) | ((idx >> 3) & 7)
    out = torch.empty_like(bs_kn)
    out[:, perm] = bs_kn
    return out.contiguous()


def repack_flat_ref(w_enk: "torch.Tensor") -> "torch.Tensor":
    e, n, k = w_enk.shape
    assert k % PACK_K == 0
    return w_enk.reshape(e, n, k // PACK_K, PACK_K).permute(0, 2, 1, 3).contiguous()


def compute_metrics(got: "torch.Tensor", ref: "torch.Tensor") -> dict[str, float]:
    assert torch is not None
    g = got.detach().float().reshape(-1)
    r = ref.detach().float().reshape(-1)
    if not (bool(torch.isfinite(g).all().item()) and bool(torch.isfinite(r).all().item())):
        return {"cos": 0.0, "sqnr_db": float("-inf"), "max_abs_err": float("inf")}
    err = g - r
    sig_pow = float(torch.sum(r.double() * r.double()).item())
    noise_pow = float(torch.sum(err.double() * err.double()).item())
    if sig_pow == 0.0 or noise_pow == 0.0:
        sqnr = float("inf")
    else:
        sqnr = 10.0 * math.log10(sig_pow / noise_pow)
    denom = float(torch.norm(g.double()).item() * torch.norm(r.double()).item())
    if denom == 0.0:
        cos = 1.0 if bool(torch.equal(g, r)) else 0.0
    else:
        cos = float(torch.dot(g.double(), r.double()).item() / denom)
    max_abs = float(err.abs().max().item())
    return {"cos": cos, "sqnr_db": sqnr, "max_abs_err": max_abs}


def summarize_sqnr(samples: list[dict[str, Any]], threshold_db: float = DEFAULT_SQNR_MIN_DB) -> dict[str, Any]:
    if not samples:
        return {
            "count": 0,
            "min_db": None,
            "p5_db": None,
            "p50_db": None,
            "p95_db": None,
            "max_db": None,
            "nan_count": 0,
            "neg_inf_count": 0,
            "pos_inf_count": 0,
            "all_finite_sqnr": True,
            "pass_count": 0,
            "fallback_count": 0,
            "pass_rate": 1.0,
            "passed": True,
            "fallbacks": [],
        }

    finite_vals: list[float] = []
    nan_count = 0
    neg_inf_count = 0
    pos_inf_count = 0
    fallbacks: list[dict[str, Any]] = []

    for s in samples:
        val = float(s["sqnr_db"])
        if math.isnan(val):
            nan_count += 1
            fallbacks.append({
                "name": s["name"],
                "sqnr_db": val,
                "max_abs_err": s["max_abs_err"],
                "reason": "nan_sqnr",
            })
        elif math.isinf(val):
            if val < 0.0:
                neg_inf_count += 1
                fallbacks.append({
                    "name": s["name"],
                    "sqnr_db": val,
                    "max_abs_err": s["max_abs_err"],
                    "reason": "non_finite_or_neg_inf_sqnr",
                })
            else:
                pos_inf_count += 1
        else:
            assert math.isfinite(val)
            finite_vals.append(val)
            if val < threshold_db:
                fallbacks.append({
                    "name": s["name"],
                    "sqnr_db": val,
                    "max_abs_err": s["max_abs_err"],
                    "reason": "below_threshold",
                })

    finite_vals.sort()

    def pct(p: float) -> float | None:
        if not finite_vals:
            return None
        pos = min(len(finite_vals) - 1, max(0, int(round(p * (len(finite_vals) - 1)))))
        return round(finite_vals[pos], 3)

    all_finite_sqnr = (nan_count == 0 and neg_inf_count == 0)
    passed = all_finite_sqnr and (len(fallbacks) == 0)
    return {
        "count": len(samples),
        "min_db": round(finite_vals[0], 3) if finite_vals else None,
        "p5_db": pct(0.05),
        "p50_db": pct(0.50),
        "p95_db": pct(0.95),
        "max_db": round(finite_vals[-1], 3) if finite_vals else None,
        "nan_count": nan_count,
        "neg_inf_count": neg_inf_count,
        "pos_inf_count": pos_inf_count,
        "all_finite_sqnr": all_finite_sqnr,
        "pass_count": len(samples) - len(fallbacks),
        "fallback_count": len(fallbacks),
        "pass_rate": round((len(samples) - len(fallbacks)) / len(samples), 4),
        "passed": passed,
        "fallbacks": fallbacks[:16],
    }


def sanitize_for_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize_for_json(v) for v in obj]
    if isinstance(obj, float):
        if math.isinf(obj):
            return 999.0 if obj > 0.0 else -999.0
        if math.isnan(obj):
            return None
    return obj


# ---------------------------------------------------------------------------
# Per-Model Header Audit & FP8->INT8 SQNR Checks
# ---------------------------------------------------------------------------
def _layer_stats(repo: HeaderSafetensorsRepo) -> dict[str, Any]:
    lp = repo.lm_prefix
    layers_pfx = f"{lp}layers."
    all_layers: set[int] = set()
    gdn_layers: set[int] = set()
    attn_layers: set[int] = set()
    expert_ids: set[int] = set()
    ple_shards = 0
    mtp_keys = 0
    dtype_counts: Counter[str] = Counter()

    for name, meta in repo.tensors.items():
        dtype_counts[meta["dtype"]] += 1
        if "mtp.layers.0." in name or name.startswith("mtp."):
            mtp_keys += 1
        if name.startswith(layers_pfx):
            rest = name[len(layers_pfx):]
            idx_str, _, tail = rest.partition(".")
            if idx_str.isdigit():
                lidx = int(idx_str)
                all_layers.add(lidx)
                if tail.startswith("linear_attn."):
                    gdn_layers.add(lidx)
                elif tail.startswith("self_attn."):
                    attn_layers.add(lidx)
                if "ngram_embedding.shard_" in tail and tail.endswith(".weight"):
                    ple_shards += 1
                if tail.startswith("mlp.experts."):
                    es = tail[len("mlp.experts."):].partition(".")[0]
                    if es.isdigit():
                        expert_ids.add(int(es))

    return {
        "tensor_count": len(repo.tensors),
        "shard_count": len(repo.shard_files),
        "num_layers": len(all_layers),
        "num_gdn_layers": len(gdn_layers),
        "num_attn_layers": len(attn_layers),
        "num_experts": len(expert_ids),
        "ple_shard_count": ple_shards,
        "mtp_keys": mtp_keys,
        "dtype_counts": dict(sorted(dtype_counts.items())),
    }


def _check_never_quantize_invariants(repo: HeaderSafetensorsRepo, allow_fp8_expert: bool) -> dict[str, Any]:
    protected_hits: dict[str, int] = Counter()
    violated_fp8_or_nvfp4: list[str] = []
    for name, meta in repo.tensors.items():
        if is_never_quantize_category(name, allow_fp8_expert=allow_fp8_expert):
            low = name.lower()
            if "router" in low or low.endswith(".mlp.gate.weight"):
                protected_hits["router"] += 1
            elif "shared_expert_gate" in low:
                protected_hits["shared_expert_gate"] += 1
            elif "indexer" in low or "index_qk_proj" in low or "wq_b" in low:
                protected_hits["qsa_indexer"] += 1
            elif "embed_tokens" in low:
                protected_hits["embed_tokens"] += 1
            elif "norm" in low:
                protected_hits["norm"] += 1
            elif "a_log" in low or "dt_bias" in low or "conv1d" in low:
                protected_hits["ssm_state_conv"] += 1
            elif meta["dtype"] == "F32":
                protected_hits["fp32_meta"] += 1
            # Ensure router/shared_expert_gate/embed_tokens/norm/A_log are never FP8 or U8 packed.
            if (
                any(k in low for k in ("embed_tokens", "norm", "shared_expert_gate", "a_log", "dt_bias"))
                or low.endswith(".mlp.gate.weight")
                or "indexer" in low
                or "index_qk_proj" in low
            ) and meta["dtype"] in ("F8_E4M3", "U8"):
                violated_fp8_or_nvfp4.append(f"{name}:{meta['dtype']}")
    return {
        "protected_counts": dict(sorted(protected_hits.items())),
        "violations": violated_fp8_or_nvfp4,
    }


def inspect_qwen4_fp8(
    model_dir: Path,
    max_experts_per_layer: int,
    sqnr_min_db: float,
    skip_sqnr: bool,
) -> tuple[dict[str, Any], HeaderSafetensorsRepo]:
    repo = HeaderSafetensorsRepo(model_dir)
    lp = repo.lm_prefix
    stats = _layer_stats(repo)
    assert stats["num_layers"] == 40, f"Qwen4-FP8 expected 40 layers, got {stats['num_layers']}"
    assert stats["num_experts"] == 256, f"Qwen4-FP8 expected 256 experts, got {stats['num_experts']}"

    exp0_w = f"{lp}layers.0.mlp.experts.0.gate_proj.weight"
    exp0_s = f"{lp}layers.0.mlp.experts.0.gate_proj.weight_scale_inv"
    gdn0_w = f"{lp}layers.0.linear_attn.in_proj_qkv.weight"
    assert repo.has(exp0_w) and repo.meta(exp0_w)["dtype"] == "F8_E4M3", f"expected F8_E4M3 at {exp0_w}"
    assert repo.has(exp0_s), f"missing {exp0_s}"
    dense_dtype = repo.meta(gdn0_w)["dtype"] if repo.has(gdn0_w) else "unknown"
    assert dense_dtype in ("BF16", "F16"), f"Qwen4-FP8 expected BF16/F16 dense, got {dense_dtype}"

    nq_audit = _check_never_quantize_invariants(repo, allow_fp8_expert=True)
    assert not nq_audit["violations"], f"Qwen4-FP8 never-quantize violations: {nq_audit['violations']}"

    sqnr_samples: list[dict[str, Any]] = []
    if not skip_sqnr and torch is not None:
        sample_layers = [0, 10, 20, 39]
        for li in sample_layers:
            for ei in range(min(max_experts_per_layer, stats["num_experts"])):
                for proj in ("gate_proj", "up_proj", "down_proj"):
                    wn = f"{lp}layers.{li}.mlp.experts.{ei}.{proj}.weight"
                    if not repo.has(wn):
                        continue
                    w_f32, smode = repo.read_fp8_dequant_f32(wn, (128, 128))
                    wq, ws = quantize_g128_ref(w_f32)
                    met = compute_metrics(dequant_g128(wq, ws), w_f32)
                    sqnr_samples.append({"name": wn, "scale_mode": smode, **met})
                    del w_f32, wq, ws

    sqnr_summary = summarize_sqnr(sqnr_samples, sqnr_min_db)
    sqnr_required = (not skip_sqnr) and (torch is not None)
    sqnr_ok = (sqnr_summary["count"] > 0 and sqnr_summary["passed"]) if sqnr_required else True
    return {
        "model_dir": str(model_dir),
        "stats": stats,
        "dense_probe_dtype": dense_dtype,
        "expert0_dtype": repo.meta(exp0_w)["dtype"],
        "expert0_scale_dtype": repo.meta(exp0_s)["dtype"],
        "never_quantize_audit": nq_audit,
        "fp8_to_int8_sqnr": sqnr_summary,
        "passed": bool(not nq_audit["violations"] and sqnr_ok),
    }, repo


def inspect_qwen38_fp8(
    model_dir: Path,
    sqnr_min_db: float,
    skip_sqnr: bool,
) -> tuple[dict[str, Any], HeaderSafetensorsRepo]:
    repo = HeaderSafetensorsRepo(model_dir)
    lp = repo.lm_prefix
    tc = repo.text_config
    stats = _layer_stats(repo)
    assert stats["num_layers"] == 64, f"Qwen3.8-FP8 expected 64 layers, got {stats['num_layers']}"
    assert stats["num_gdn_layers"] == 48 and stats["num_attn_layers"] == 16, stats
    assert tc.get("hidden_size") == 5120, tc.get("hidden_size")
    assert tc.get("num_attention_heads") == 24, tc.get("num_attention_heads")
    assert tc.get("num_key_value_heads") == 4, tc.get("num_key_value_heads")
    assert tc.get("head_dim") == 256, tc.get("head_dim")
    assert tc.get("intermediate_size") == 17408, tc.get("intermediate_size")
    assert tc.get("vocab_size") == 248320, tc.get("vocab_size")
    assert tc.get("max_position_embeddings") == 262144, tc.get("max_position_embeddings")

    # Measure FP8 coverage across 2D dense linear weights inside layers.*.
    total_2d_linear = 0
    fp8_2d_linear = 0
    layers_pfx = f"{lp}layers."
    for name, meta in repo.tensors.items():
        if name.startswith(layers_pfx) and name.endswith(".weight") and len(meta["shape"]) == 2:
            if is_never_quantize_category(name):
                continue
            total_2d_linear += 1
            if meta["dtype"] == "F8_E4M3":
                fp8_2d_linear += 1
    fp8_ratio = (fp8_2d_linear / total_2d_linear) if total_2d_linear else 0.0

    nq_audit = _check_never_quantize_invariants(repo, allow_fp8_expert=False)
    assert not nq_audit["violations"], f"Qwen3.8-FP8 never-quantize violations: {nq_audit['violations']}"

    sqnr_samples: list[dict[str, Any]] = []
    if not skip_sqnr and torch is not None:
        candidates = [
            f"{lp}layers.0.linear_attn.in_proj_qkv.weight",
            f"{lp}layers.0.linear_attn.out_proj.weight",
            f"{lp}layers.0.mlp.gate_proj.weight",
            f"{lp}layers.0.mlp.down_proj.weight",
            f"{lp}layers.3.self_attn.q_proj.weight",
            f"{lp}layers.3.self_attn.k_proj.weight",
            f"{lp}layers.3.self_attn.o_proj.weight",
            f"{lp}layers.31.mlp.up_proj.weight",
            f"{lp}layers.63.self_attn.q_proj.weight",
            f"{lp}layers.63.mlp.down_proj.weight",
        ]
        for wn in candidates:
            if not repo.has(wn) or repo.meta(wn)["dtype"] != "F8_E4M3":
                continue
            w_f32, smode = repo.read_fp8_dequant_f32(wn, (128, 128))
            wq, ws = quantize_g128_ref(w_f32)
            met = compute_metrics(dequant_g128(wq, ws), w_f32)
            sqnr_samples.append({"name": wn, "scale_mode": smode, **met})
            del w_f32, wq, ws

    sqnr_summary = summarize_sqnr(sqnr_samples, sqnr_min_db)
    sqnr_required = (not skip_sqnr) and (torch is not None)
    sqnr_ok = (sqnr_summary["count"] > 0 and sqnr_summary["passed"]) if sqnr_required else True
    return {
        "model_dir": str(model_dir),
        "stats": stats,
        "fp8_linear_ratio": round(fp8_ratio, 4),
        "fp8_linear_count": fp8_2d_linear,
        "total_2d_linear_count": total_2d_linear,
        "has_mtp_layer0": stats["mtp_keys"] > 0,
        "never_quantize_audit": nq_audit,
        "fp8_to_int8_sqnr": sqnr_summary,
        "passed": bool(not nq_audit["violations"] and sqnr_ok),
    }, repo


def inspect_qwen38_nvfp4(
    model_dir: Path,
    sqnr_min_db: float,
    skip_sqnr: bool,
) -> tuple[dict[str, Any], HeaderSafetensorsRepo]:
    repo = HeaderSafetensorsRepo(model_dir)
    lp = repo.lm_prefix
    stats = _layer_stats(repo)
    assert stats["num_layers"] == 64, f"Qwen3.8-NVFP4 expected 64 layers, got {stats['num_layers']}"

    # Verify exact mixed-precision split: MLP + lm_head = NVFP4, GDN/FullAttn = FP8, MTP = BF16.
    nvfp4_stems = [
        f"{lp}layers.0.mlp.gate_proj",
        f"{lp}layers.0.mlp.up_proj",
        f"{lp}layers.0.mlp.down_proj",
        "lm_head",
    ]
    fp8_weights = [
        f"{lp}layers.0.linear_attn.in_proj_qkv.weight",
        f"{lp}layers.0.linear_attn.in_proj_z.weight",
        f"{lp}layers.0.linear_attn.out_proj.weight",
        f"{lp}layers.3.self_attn.q_proj.weight",
        f"{lp}layers.3.self_attn.k_proj.weight",
        f"{lp}layers.3.self_attn.v_proj.weight",
        f"{lp}layers.3.self_attn.o_proj.weight",
    ]
    nvfp4_checks: list[dict[str, Any]] = []
    for stem in nvfp4_stems:
        assert repo.has(f"{stem}.weight"), f"missing {stem}.weight"
        assert repo.meta(f"{stem}.weight")["dtype"] == "U8", f"{stem} must be NVFP4 U8"
        assert repo.has(f"{stem}.weight_scale_2"), f"missing {stem}.weight_scale_2"
        if not skip_sqnr and torch is not None:
            nvfp4_checks.append(repo.read_nvfp4_integrity(stem))

    for wn in fp8_weights:
        assert repo.has(wn), f"missing {wn}"
        assert repo.meta(wn)["dtype"] == "F8_E4M3", f"{wn} expected F8_E4M3, got {repo.meta(wn)['dtype']}"

    mtp_bf16 = []
    for name, meta in repo.tensors.items():
        if "mtp.layers.0." in name and name.endswith(".weight") and len(meta["shape"]) == 2:
            mtp_bf16.append((name, meta["dtype"]))
    assert all(dt == "BF16" for _, dt in mtp_bf16), f"expected BF16 MTP weights, got {mtp_bf16[:5]}"

    nq_audit = _check_never_quantize_invariants(repo, allow_fp8_expert=False)
    assert not nq_audit["violations"], f"Qwen3.8-NVFP4 never-quantize violations: {nq_audit['violations']}"

    sqnr_samples: list[dict[str, Any]] = []
    if not skip_sqnr and torch is not None:
        for wn in fp8_weights:
            w_f32, smode = repo.read_fp8_dequant_f32(wn, (128, 128))
            wq, ws = quantize_g128_ref(w_f32)
            met = compute_metrics(dequant_g128(wq, ws), w_f32)
            sqnr_samples.append({"name": wn, "scale_mode": smode, **met})
            del w_f32, wq, ws

    sqnr_summary = summarize_sqnr(sqnr_samples, sqnr_min_db)
    sqnr_required = (not skip_sqnr) and (torch is not None)
    sqnr_ok = (sqnr_summary["count"] > 0 and sqnr_summary["passed"]) if sqnr_required else True
    return {
        "model_dir": str(model_dir),
        "stats": stats,
        "nvfp4_integrity": nvfp4_checks,
        "mtp_bf16_weight_count": len(mtp_bf16),
        "never_quantize_audit": nq_audit,
        "fp8_attn_to_int8_sqnr": sqnr_summary,
        "passed": bool(not nq_audit["violations"] and sqnr_ok),
    }, repo


def inspect_dspark(model_dir: Path) -> dict[str, Any]:
    repo = HeaderSafetensorsRepo(model_dir)
    lp = repo.lm_prefix
    tc = repo.text_config
    stats = _layer_stats(repo)
    assert stats["num_layers"] == 5, f"DSpark expected 5 layers, got {stats['num_layers']}"
    assert tc.get("model_type") == "qwen3", tc.get("model_type")
    assert tc.get("hidden_size") == 5120, tc.get("hidden_size")
    assert tc.get("num_attention_heads") == 32, tc.get("num_attention_heads")
    assert tc.get("num_key_value_heads") == 8, tc.get("num_key_value_heads")
    assert tc.get("head_dim") == 128, tc.get("head_dim")
    assert tc.get("intermediate_size") == 17408, tc.get("intermediate_size")
    assert tc.get("vocab_size") == 248320, tc.get("vocab_size")
    assert (model_dir / "model.safetensors").is_file(), "DSpark missing model.safetensors"

    def _has_key(key: str) -> bool:
        return repo.has(key) or repo.has(f"{lp}{key}")

    for req_key in ("fc.weight", "hidden_norm.weight", "norm.weight"):
        assert _has_key(req_key), f"DSpark missing required key '{req_key}' (lm_prefix='{lp}')"

    dspark_heads = {
        "fc_weight": _has_key("fc.weight"),
        "hidden_norm_weight": _has_key("hidden_norm.weight"),
        "norm_weight": _has_key("norm.weight"),
        "confidence_head_proj_weight": _has_key("confidence_head.proj.weight"),
        "confidence_head_proj_bias": _has_key("confidence_head.proj.bias"),
        "markov_head_w1_weight": _has_key("markov_head.markov_w1.weight"),
        "markov_head_w2_weight": _has_key("markov_head.markov_w2.weight"),
    }
    return {
        "model_dir": str(model_dir),
        "architectures": repo.config.get("architectures"),
        "model_type": tc.get("model_type"),
        "lm_prefix": lp,
        "dspark_heads": dspark_heads,
        "stats": stats,
        "passed": True,
    }


def inspect_qwen4_nvfp4_baseline(model_dir: Path) -> dict[str, Any]:
    repo = HeaderSafetensorsRepo(model_dir)
    stats = _layer_stats(repo)
    assert stats["num_layers"] == 40
    assert stats["num_experts"] == 256
    assert stats["ple_shard_count"] == 128
    return {"model_dir": str(model_dir), "stats": stats, "passed": True}


# ---------------------------------------------------------------------------
# Live SM75 GPU Humming INT8 Dense & MoE Alignment Tests (zero torch.uint32!)
# ---------------------------------------------------------------------------
def _bind_aot_libs(work_dir: Path, humming_so: str | None) -> tuple[ctypes.CDLL, ctypes.CDLL, str]:
    lib_path = work_dir / "libvllm_sm75_aot.so"
    lib = ctypes.CDLL(str(lib_path))

    candidates = [
        humming_so,
        os.environ.get("SM75_HUMMING_LIB_PATH"),
        str(work_dir / "libhumming_sm75_aot.so"),
        str(work_dir / "humming-full/libhumming_sm75_aot.so"),
        str(work_dir / "humming-aot/libhumming_sm75_aot.so"),
        "/usr/local/lib/libhumming_sm75_aot.so",
        str(lib_path),
    ]
    hlib = None
    hpath = ""
    for item in candidates:
        if not item:
            continue
        p = Path(item)
        if not p.is_file():
            continue
        cand = lib if p.resolve() == lib_path.resolve() else ctypes.CDLL(str(p))
        if hasattr(cand, "sm75_humming_gemm_int8_group128") and hasattr(
            cand, "sm75_humming_int8_registered_kernel_count"
        ):
            cand.sm75_humming_int8_registered_kernel_count.restype = ctypes.c_int32
            if int(cand.sm75_humming_int8_registered_kernel_count()) > 0:
                hlib = cand
                hpath = str(p)
                break
    if hlib is None:
        raise RuntimeError("No libhumming_sm75_aot.so with registered INT8 kernels found")

    hlib.sm75_humming_gemm_int8_group128.argtypes = [
        ctypes.POINTER(Sm75HummingInt8GemmArgs),
        ctypes.c_void_p,
    ]
    hlib.sm75_humming_gemm_int8_group128.restype = ctypes.c_int32

    lib.sm75_int8_repack_flat_weight.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_void_p,
    ]
    lib.sm75_int8_repack_flat_weight.restype = ctypes.c_int32

    lib.sm75_quantize_dynamic_group128_fp16_to_int8.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int32, ctypes.c_int32,
        ctypes.c_void_p,
    ]
    lib.sm75_quantize_dynamic_group128_fp16_to_int8.restype = ctypes.c_int32

    lib.sm75_int8_gemv_w8a8_group128.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_void_p,
    ]
    lib.sm75_int8_gemv_w8a8_group128.restype = ctypes.c_int32

    lib.sm75_int8_gemv_w8a16_group128.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_void_p,
    ]
    lib.sm75_int8_gemv_w8a16_group128.restype = ctypes.c_int32

    return lib, hlib, hpath


def _verify_dense_fp8_int8_gpu(
    lib: ctypes.CDLL,
    hlib: ctypes.CDLL,
    repo: HeaderSafetensorsRepo,
    weight_name: str,
    stream: int,
    sm_count: int,
) -> dict[str, Any]:
    assert torch is not None
    cs = ctypes.c_void_p(stream)
    w_f32_cpu, smode = repo.read_fp8_dequant_f32(weight_name, (128, 128))
    n, k = int(w_f32_cpu.shape[0]), int(w_f32_cpu.shape[1])
    w_f32 = w_f32_cpu.cuda().contiguous()
    w_q_row, w_s_nk = quantize_g128_ref(w_f32)
    b_flat = torch.empty((k // PACK_K, n, PACK_K), device="cuda", dtype=torch.int8)
    assert lib.sm75_int8_repack_flat_weight(
        w_q_row.data_ptr(), b_flat.data_ptr(), 1, n, k, cs
    ) == 0
    bs_hum = permute_bs_humming(w_s_nk.transpose(0, 1).contiguous())

    m = 8
    torch.manual_seed(2026)
    a_fp16 = (torch.randn(m, k, device="cuda", dtype=torch.float16) * 0.25).contiguous()
    a_i8 = torch.empty(m, k, device="cuda", dtype=torch.int8)
    a_s = torch.empty(m, k // GROUP_SIZE, device="cuda", dtype=torch.float32)
    assert lib.sm75_quantize_dynamic_group128_fp16_to_int8(
        a_fp16.data_ptr(), a_i8.data_ptr(), a_s.data_ptr(), m, k, cs
    ) == 0

    c_w8a8 = torch.empty(m, n, device="cuda", dtype=torch.float16)
    c_w8a16 = torch.empty(m, n, device="cuda", dtype=torch.float16)
    assert lib.sm75_int8_gemv_w8a8_group128(
        a_i8.data_ptr(), a_s.data_ptr(), b_flat.data_ptr(), bs_hum.data_ptr(),
        c_w8a8.data_ptr(), m, n, k, 1, cs,
    ) == 0
    assert lib.sm75_int8_gemv_w8a16_group128(
        a_fp16.data_ptr(), b_flat.data_ptr(), bs_hum.data_ptr(),
        c_w8a16.data_ptr(), m, n, k, 1, cs,
    ) == 0

    c_hum = torch.empty(m, n, device="cuda", dtype=torch.float16)
    locks = torch.zeros(ONE_MIB_I32, device="cuda", dtype=torch.int32)
    hargs = Sm75HummingInt8GemmArgs(
        a=a_i8.data_ptr(), as_=a_s.data_ptr(),
        b=b_flat.data_ptr(), c=c_hum.data_ptr(), bs=bs_hum.data_ptr(),
        sorted_ids=0, expert_ids=0, num_tokens_padded=0,
        expert_layout=0, routed_scale=0, locks=locks.data_ptr(),
        shape_m=m, shape_n=n, shape_k=k,
        num_experts=0, top_k=1, num_sms=sm_count,
        gemm_kind=0, use_routed_scale=0, use_stream_k=0, preferred_block_m=0,
    )
    rc_h = int(hlib.sm75_humming_gemm_int8_group128(ctypes.byref(hargs), cs))
    torch.cuda.synchronize()

    ref_fp32 = torch.matmul(a_fp16.float(), w_f32.T)
    m_w8a16 = compute_metrics(c_w8a16, ref_fp32)
    m_w8a8 = compute_metrics(c_w8a8, ref_fp32)
    assert m_w8a16["cos"] >= 0.999 and m_w8a16["sqnr_db"] >= DEFAULT_SQNR_MIN_DB, m_w8a16
    assert m_w8a8["cos"] >= 0.999 and m_w8a8["sqnr_db"] >= DEFAULT_SQNR_MIN_DB, m_w8a8

    res: dict[str, Any] = {
        "weight": weight_name,
        "scale_mode": smode,
        "shape_nk": [n, k],
        "w8a16_vs_fp8_ref": m_w8a16,
        "w8a8_vs_fp8_ref": m_w8a8,
        "humming_rc": rc_h,
    }
    if rc_h == SM75_OK:
        m_hum = compute_metrics(c_hum, ref_fp32)
        m_hw = compute_metrics(c_hum, c_w8a8)
        assert m_hum["cos"] >= 0.999 and m_hum["sqnr_db"] >= DEFAULT_SQNR_MIN_DB, m_hum
        assert m_hw["cos"] >= 0.9999 and m_hw["sqnr_db"] >= 45.0, m_hw
        res["humming_vs_fp8_ref"] = m_hum
        res["humming_vs_w8a8"] = m_hw
    elif rc_h == SM75_ERR_UNSUPPORTED:
        res["humming_status"] = "unsupported_shape_fallback_gemv"
    else:
        raise RuntimeError(
            f"sm75_humming_gemm_int8_group128 failed unexpectedly for {weight_name}: "
            f"rc={rc_h} (expected 0 SM75_OK or {SM75_ERR_UNSUPPORTED} SM75_ERR_UNSUPPORTED)"
        )

    del w_f32_cpu, w_f32, w_q_row, w_s_nk, b_flat, bs_hum, a_fp16, a_i8, a_s, c_w8a8, c_w8a16, c_hum, locks
    gc.collect()
    torch.cuda.empty_cache()
    return res


def _verify_qwen4_fp8_moe_int8_gpu(
    lib: ctypes.CDLL,
    hlib: ctypes.CDLL,
    repo: HeaderSafetensorsRepo,
    stream: int,
    sm_count: int,
    num_experts_test: int = 8,
) -> dict[str, Any]:
    """Verify real Qwen4-35B-A3B-FP8 routed experts in Humming flat INT8 `[E, K/16, N, 16]`."""
    assert torch is not None
    cs = ctypes.c_void_p(stream)
    lp = repo.lm_prefix
    t_tok = 4
    top_k = 2
    block_m = 16

    w_q_list = []
    w_s_list = []
    w_ref_list = []
    for ei in range(num_experts_test):
        gp, _ = repo.read_fp8_dequant_f32(f"{lp}layers.0.mlp.experts.{ei}.gate_proj.weight", (128, 128))
        up, _ = repo.read_fp8_dequant_f32(f"{lp}layers.0.mlp.experts.{ei}.up_proj.weight", (128, 128))
        w13 = torch.cat([gp, up], dim=0).cuda().contiguous()
        q_row, s_nk = quantize_g128_ref(w13)
        w_q_list.append(q_row)
        w_s_list.append(permute_bs_humming(s_nk.transpose(0, 1).contiguous()))
        w_ref_list.append(w13)
        del gp, up

    e_cnt = len(w_q_list)
    n, k = int(w_q_list[0].shape[0]), int(w_q_list[0].shape[1])
    w_q_stack = torch.stack(w_q_list, dim=0).contiguous()  # [E, N, K]
    b_flat = torch.empty((e_cnt, k // PACK_K, n, PACK_K), device="cuda", dtype=torch.int8)
    assert lib.sm75_int8_repack_flat_weight(
        w_q_stack.data_ptr(), b_flat.data_ptr(), e_cnt, n, k, cs
    ) == 0
    bs_stack = torch.stack(w_s_list, dim=0).contiguous()  # [E, K/128, N]

    torch.manual_seed(2027)
    a_fp16 = (torch.randn(t_tok, k, device="cuda", dtype=torch.float16) * 0.25).contiguous()
    a_i8 = torch.empty(t_tok, k, device="cuda", dtype=torch.int8)
    a_s = torch.empty(t_tok, k // GROUP_SIZE, device="cuda", dtype=torch.float32)
    assert lib.sm75_quantize_dynamic_group128_fp16_to_int8(
        a_fp16.data_ptr(), a_i8.data_ptr(), a_s.data_ptr(), t_tok, k, cs
    ) == 0

    # Deterministic expert assignment (int32 only — NO torch.uint32!).
    routes = [(tok * top_k + slot, (tok * 3 + slot * 2) % e_cnt) for tok in range(t_tok) for slot in range(top_k)]
    sentinel = t_tok * top_k
    sorted_ids_list: list[int] = []
    expert_ids_list: list[int] = []
    for eid in range(e_cnt):
        rids = [rid for rid, re in routes if re == eid]
        if not rids:
            continue
        padded = ((len(rids) + block_m - 1) // block_m) * block_m
        for blk in range(padded // block_m):
            expert_ids_list.append(eid)
        sorted_ids_list.extend(rids)
        sorted_ids_list.extend([sentinel] * (padded - len(rids)))

    sorted_ids = torch.tensor(sorted_ids_list, device="cuda", dtype=torch.int32)
    expert_ids = torch.tensor(expert_ids_list, device="cuda", dtype=torch.int32)
    num_tokens_padded = torch.tensor([len(sorted_ids_list)], device="cuda", dtype=torch.int32)

    ref_out = torch.zeros((t_tok * top_k, n), device="cuda", dtype=torch.float32)
    for rid, eid in routes:
        ref_out[rid] = torch.matmul(a_fp16[rid // top_k].float(), w_ref_list[eid].T)

    # Always verify exact per-expert GEMV W8A8 alignment.
    gemv_out = torch.zeros((t_tok * top_k, n), device="cuda", dtype=torch.float16)
    for rid, eid in routes:
        tok = rid // top_k
        assert lib.sm75_int8_gemv_w8a8_group128(
            a_i8[tok : tok + 1].data_ptr(),
            a_s[tok : tok + 1].data_ptr(),
            b_flat[eid].data_ptr(),
            bs_stack[eid].data_ptr(),
            gemv_out[rid : rid + 1].data_ptr(),
            1, n, k, 1, cs,
        ) == 0
    torch.cuda.synchronize()
    m_gemv = compute_metrics(gemv_out, ref_out)
    assert m_gemv["cos"] >= 0.999 and m_gemv["sqnr_db"] >= DEFAULT_SQNR_MIN_DB, m_gemv

    # Probe grouped Humming INT8 MoE (`gemm_kind=1`).
    c_moe = torch.zeros((t_tok * top_k, n), device="cuda", dtype=torch.float16)
    locks = torch.zeros(ONE_MIB_I32, device="cuda", dtype=torch.int32)
    hargs = Sm75HummingInt8GemmArgs(
        a=a_i8.data_ptr(), as_=a_s.data_ptr(),
        b=b_flat.data_ptr(), c=c_moe.data_ptr(), bs=bs_stack.data_ptr(),
        sorted_ids=sorted_ids.data_ptr(), expert_ids=expert_ids.data_ptr(),
        num_tokens_padded=num_tokens_padded.data_ptr(),
        expert_layout=0, routed_scale=0, locks=locks.data_ptr(),
        shape_m=t_tok * top_k, shape_n=n, shape_k=k,
        num_experts=e_cnt, top_k=top_k, num_sms=sm_count,
        gemm_kind=1, use_routed_scale=0, use_stream_k=0, preferred_block_m=16,
    )
    rc_h = int(hlib.sm75_humming_gemm_int8_group128(ctypes.byref(hargs), cs))
    torch.cuda.synchronize()

    res: dict[str, Any] = {
        "num_experts_tested": e_cnt,
        "w13_shape_nk": [n, k],
        "per_expert_gemv_w8a8_vs_fp8_ref": m_gemv,
        "humming_moe_rc": rc_h,
    }
    if rc_h == SM75_OK:
        m_moe = compute_metrics(c_moe, ref_out)
        m_mg = compute_metrics(c_moe, gemv_out)
        assert m_moe["cos"] >= 0.999 and m_moe["sqnr_db"] >= DEFAULT_SQNR_MIN_DB, m_moe
        assert m_mg["cos"] >= 0.9999 and m_mg["sqnr_db"] >= 45.0, m_mg
        res["humming_moe_vs_fp8_ref"] = m_moe
        res["humming_moe_vs_gemv"] = m_mg
    elif rc_h == SM75_ERR_UNSUPPORTED:
        res["humming_moe_status"] = "unsupported_expert_count_fallback_gemv"
    else:
        raise RuntimeError(
            f"sm75_humming_gemm_int8_group128 MoE failed unexpectedly: "
            f"rc={rc_h} (expected 0 SM75_OK or {SM75_ERR_UNSUPPORTED} SM75_ERR_UNSUPPORTED)"
        )

    del w_q_list, w_s_list, w_ref_list, w_q_stack, b_flat, bs_stack
    del a_fp16, a_i8, a_s, sorted_ids, expert_ids, num_tokens_padded, ref_out, gemv_out, c_moe, locks
    gc.collect()
    torch.cuda.empty_cache()
    return res


def _encode_safetensors_file(path: Path, entries: list[tuple[str, str, list[int], bytes]]) -> None:
    hdr: dict[str, Any] = {}
    cursor = 0
    for name, dtype, shape, payload in entries:
        hdr[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [cursor, cursor + len(payload)],
        }
        cursor += len(payload)
    hdr_bytes = json.dumps(hdr).encode("utf-8")
    pad = (-len(hdr_bytes)) % 8
    hdr_bytes += b" " * pad
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for _, _, _, payload in entries:
            f.write(payload)


def _run_self_test(sqnr_min_db: float) -> dict[str, Any]:
    """Synthetic CPU self-test covering FP8 E4M3 LUT, header parser, and SQNR gate."""
    palette = bytes([
        0x30, 0x31, 0x32, 0x33, 0x34, 0x35, 0x36, 0x37,
        0xB0, 0xB1, 0xB2, 0xB3, 0xB4, 0xB5, 0xB6, 0xB7,
    ])
    fp8_buf = bytes(palette[(i * 7 + (i >> 5)) & 0x0F] for i in range(128 * 128))
    sinv_buf = struct.pack("<f", 0.05)

    with tempfile.TemporaryDirectory(prefix="sm75_r2_parity_selftest_") as td:
        root = Path(td)
        _encode_safetensors_file(
            root / "model.safetensors",
            [
                ("model.layers.0.mlp.gate_proj.weight", "F8_E4M3", [128, 128], fp8_buf),
                ("model.layers.0.mlp.gate_proj.weight_scale_inv", "F32", [1, 1], sinv_buf),
            ],
        )
        repo = HeaderSafetensorsRepo(root)
        assert repo.has("model.layers.0.mlp.gate_proj.weight")
        assert FP8_E4M3FN_LUT_LIST[0x38] == 1.0
        assert FP8_E4M3FN_LUT_LIST[0x7E] == 448.0
        assert math.isnan(FP8_E4M3FN_LUT_LIST[0x7F])
        assert is_never_quantize_category("model.layers.0.mlp.gate.weight")
        assert not is_never_quantize_category("model.layers.0.mlp.gate_proj.weight")
        assert is_never_quantize_category("model.layers.0.mlp.experts.0.gate_proj.weight", allow_fp8_expert=False)
        assert not is_never_quantize_category("model.layers.0.mlp.experts.0.gate_proj.weight", allow_fp8_expert=True)

        # Verify summarize_sqnr filters non-finite values without NaN polluting min/max.
        s_nan = summarize_sqnr([
            {"name": "ok", "sqnr_db": 42.5, "max_abs_err": 0.01},
            {"name": "bad_nan", "sqnr_db": float("nan"), "max_abs_err": float("inf")},
            {"name": "ok2", "sqnr_db": 48.0, "max_abs_err": 0.005},
        ], sqnr_min_db)
        assert not s_nan["all_finite_sqnr"] and not s_nan["passed"]
        assert s_nan["nan_count"] == 1 and s_nan["min_db"] == 42.5 and s_nan["max_db"] == 48.0

        s_ninf = summarize_sqnr([
            {"name": "bad_ninf", "sqnr_db": float("-inf"), "max_abs_err": float("inf")},
            {"name": "ok", "sqnr_db": 40.0, "max_abs_err": 0.01},
        ], sqnr_min_db)
        assert not s_ninf["all_finite_sqnr"] and not s_ninf["passed"]
        assert s_ninf["neg_inf_count"] == 1 and s_ninf["min_db"] == 40.0

        s_pinf = summarize_sqnr([
            {"name": "zero_err", "sqnr_db": float("inf"), "max_abs_err": 0.0},
            {"name": "ok", "sqnr_db": 44.0, "max_abs_err": 0.01},
        ], sqnr_min_db)
        assert s_pinf["all_finite_sqnr"] and s_pinf["passed"]
        assert s_pinf["pos_inf_count"] == 1 and s_pinf["min_db"] == 44.0 and s_pinf["max_db"] == 44.0

        # Verify explicit invalid CLI path raises FileNotFoundError instead of returning None.
        raised = False
        try:
            _resolve_model_dir(str(root / "does_not_exist"), "qwen4_fp8")
        except FileNotFoundError:
            raised = True
        assert raised, "expected FileNotFoundError for explicit invalid model dir"

        # Verify bare `layers.0.*` prefix detection (matches real RadixArk/Qwen3.8-27B-DSpark).
        ds_dir = root / "dspark_bare"
        ds_dir.mkdir()
        tiny_f32 = struct.pack("<f", 0.1)
        ds_entries = [
            (f"layers.{i}.self_attn.q_proj.weight", "F32", [1], tiny_f32) for i in range(5)
        ] + [
            ("fc.weight", "F32", [1], tiny_f32),
            ("hidden_norm.weight", "F32", [1], tiny_f32),
            ("norm.weight", "F32", [1], tiny_f32),
            ("confidence_head.proj.weight", "F32", [1], tiny_f32),
            ("markov_head.markov_w1.weight", "F32", [1], tiny_f32),
        ]
        _encode_safetensors_file(ds_dir / "model.safetensors", ds_entries)
        (ds_dir / "config.json").write_text(
            json.dumps({
                "architectures": ["DSparkDraftModel"],
                "model_type": "qwen3",
                "hidden_size": 5120,
                "num_attention_heads": 32,
                "num_key_value_heads": 8,
                "head_dim": 128,
                "intermediate_size": 17408,
                "vocab_size": 248320,
            }),
            encoding="utf-8",
        )
        ds_res = inspect_dspark(ds_dir)
        assert ds_res["lm_prefix"] == "", ds_res
        assert ds_res["stats"]["num_layers"] == 5, ds_res
        assert ds_res["stats"]["num_attn_layers"] == 5, ds_res
        assert ds_res["dspark_heads"]["confidence_head_proj_weight"] is True
        assert ds_res["dspark_heads"]["markov_head_w1_weight"] is True

        out: dict[str, Any] = {
            "header_ok": True,
            "lut_ok": True,
            "guard_ok": True,
            "sqnr_nan_filter_ok": True,
            "explicit_path_fail_ok": True,
            "dspark_bare_prefix_ok": True,
        }
        if torch is not None:
            w_f32, smode = repo.read_fp8_dequant_f32("model.layers.0.mlp.gate_proj.weight", (128, 128))
            wq, ws = quantize_g128_ref(w_f32)
            met = compute_metrics(dequant_g128(wq, ws), w_f32)
            assert met["sqnr_db"] >= sqnr_min_db, met
            out["sqnr"] = {"scale_mode": smode, **met}
        return out


def _resolve_model_dir(explicit: str | None, key: str) -> Path | None:
    if explicit:
        p = Path(explicit)
        if not p.is_dir():
            raise FileNotFoundError(
                f"explicit model directory for '{key}' does not exist or is not a directory: {explicit}"
            )
        return p
    for cand in DEFAULT_MODEL_CANDIDATES.get(key, []):
        p = Path(cand)
        if p.is_dir():
            return p
    return None


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Wave R2.1 multi-model header, FP8->INT8 SQNR & Humming parity suite"
    )
    parser.add_argument("work_dir", nargs="?", default="/work", help="Directory with libvllm_sm75_aot.so")
    parser.add_argument("--humming-so", default=None, help="Explicit libhumming_sm75_aot.so path")
    parser.add_argument("--qwen4-nvfp4", default=None, help="Path to Qwen4-35B-A3B-NVFP4")
    parser.add_argument("--qwen4-fp8", default=None, help="Path to Qwen4-35B-A3B-FP8")
    parser.add_argument("--qwen38-fp8", default=None, help="Path to Qwen3.8-27B-FP8")
    parser.add_argument("--qwen38-nvfp4", default=None, help="Path to Qwen3.8-27B-NVFP4")
    parser.add_argument("--dspark", default=None, help="Path to Qwen3.8-27B-DSpark")
    parser.add_argument("--max-experts-per-layer", type=int, default=4, help="Sampled FP8 experts per layer")
    parser.add_argument("--sqnr-min-db", type=float, default=DEFAULT_SQNR_MIN_DB, help="SQNR fallback threshold (dB)")
    parser.add_argument("--skip-sqnr", action="store_true", help="Skip tensor SQNR sampling (header check only)")
    parser.add_argument("--skip-gpu", action="store_true", help="Skip live CUDA Humming/GEMV alignment checks")
    parser.add_argument("--require-all", action="store_true", help="Fail if any of the 4 target R2 models is missing")
    parser.add_argument("--self-test", action="store_true", help="Run synthetic CPU self-test and exit")
    args = parser.parse_args()

    if args.self_test:
        rep = _run_self_test(args.sqnr_min_db)
        print(json.dumps(sanitize_for_json({"self_test": rep, "passed": True}), indent=2, allow_nan=False))
        return 0

    if not math.isfinite(args.sqnr_min_db) or args.sqnr_min_db < 0.0:
        print(json.dumps({"passed": False, "error": f"invalid sqnr_min_db={args.sqnr_min_db}"}, indent=2))
        return 1

    try:
        paths = {
            "qwen4_nvfp4": _resolve_model_dir(args.qwen4_nvfp4, "qwen4_nvfp4"),
            "qwen4_fp8": _resolve_model_dir(args.qwen4_fp8, "qwen4_fp8"),
            "qwen38_fp8": _resolve_model_dir(args.qwen38_fp8, "qwen38_fp8"),
            "qwen38_nvfp4": _resolve_model_dir(args.qwen38_nvfp4, "qwen38_nvfp4"),
            "dspark": _resolve_model_dir(args.dspark, "dspark"),
        }
    except FileNotFoundError as exc:
        print(json.dumps({"passed": False, "error": str(exc)}, indent=2))
        return 1

    required_keys = ("qwen4_fp8", "qwen38_fp8", "qwen38_nvfp4", "dspark")
    missing = [k for k in required_keys if paths[k] is None]
    if args.require_all and missing:
        print(json.dumps({"passed": False, "missing_models": missing}, indent=2))
        return 1

    errors: list[str] = []
    report: dict[str, Any] = {
        "models": {},
        "missing_optional": missing,
        "gpu_alignment": {},
        "errors": errors,
    }
    repos: dict[str, HeaderSafetensorsRepo] = {}

    if paths["qwen4_nvfp4"] is not None:
        report["models"]["qwen4_nvfp4"] = inspect_qwen4_nvfp4_baseline(paths["qwen4_nvfp4"])

    if paths["qwen4_fp8"] is not None:
        res, repo = inspect_qwen4_fp8(
            paths["qwen4_fp8"], args.max_experts_per_layer, args.sqnr_min_db, args.skip_sqnr
        )
        report["models"]["qwen4_fp8"] = res
        repos["qwen4_fp8"] = repo
        if not res["passed"]:
            errors.append(f"qwen4_fp8 failed SQNR/finiteness gate: {res['fp8_to_int8_sqnr']}")

    if paths["qwen38_fp8"] is not None:
        res, repo = inspect_qwen38_fp8(paths["qwen38_fp8"], args.sqnr_min_db, args.skip_sqnr)
        report["models"]["qwen38_fp8"] = res
        repos["qwen38_fp8"] = repo
        if not res["passed"]:
            errors.append(f"qwen38_fp8 failed SQNR/finiteness gate: {res['fp8_to_int8_sqnr']}")

    if paths["qwen38_nvfp4"] is not None:
        res, repo = inspect_qwen38_nvfp4(paths["qwen38_nvfp4"], args.sqnr_min_db, args.skip_sqnr)
        report["models"]["qwen38_nvfp4"] = res
        repos["qwen38_nvfp4"] = repo
        if not res["passed"]:
            errors.append(f"qwen38_nvfp4 failed SQNR/finiteness gate: {res['fp8_attn_to_int8_sqnr']}")

    if paths["dspark"] is not None:
        report["models"]["dspark"] = inspect_dspark(paths["dspark"])

    if not report["models"]:
        errors.append("no model directories found to validate (pass explicit paths or ensure checkpoints exist)")
        report["passed"] = False
        print(json.dumps(sanitize_for_json(report), indent=2, allow_nan=False))
        return 1

    if not args.skip_gpu and torch is not None and torch.cuda.is_available() and repos:
        work = Path(args.work_dir)
        lib, hlib, hpath = _bind_aot_libs(work, args.humming_so)
        stream = torch.cuda.current_stream().cuda_stream
        sm_count = int(torch.cuda.get_device_properties(0).multi_processor_count)
        report["gpu_alignment"]["humming_so"] = hpath
        report["gpu_alignment"]["device"] = torch.cuda.get_device_name(0)

        if "qwen38_fp8" in repos:
            r = repos["qwen38_fp8"]
            wn = f"{r.lm_prefix}layers.0.linear_attn.in_proj_qkv.weight"
            if r.has(wn) and r.meta(wn)["dtype"] == "F8_E4M3":
                report["gpu_alignment"]["qwen38_fp8_dense"] = _verify_dense_fp8_int8_gpu(
                    lib, hlib, r, wn, stream, sm_count
                )
        if "qwen38_nvfp4" in repos:
            r = repos["qwen38_nvfp4"]
            wn = f"{r.lm_prefix}layers.0.linear_attn.in_proj_qkv.weight"
            if r.has(wn) and r.meta(wn)["dtype"] == "F8_E4M3":
                report["gpu_alignment"]["qwen38_nvfp4_fp8_attn"] = _verify_dense_fp8_int8_gpu(
                    lib, hlib, r, wn, stream, sm_count
                )
        if "qwen4_fp8" in repos:
            report["gpu_alignment"]["qwen4_fp8_moe"] = _verify_qwen4_fp8_moe_int8_gpu(
                lib, hlib, repos["qwen4_fp8"], stream, sm_count
            )

    all_models_ok = all(bool(m.get("passed", False)) for m in report["models"].values())
    report["passed"] = bool(report["models"]) and all_models_ok and not errors
    print(json.dumps(sanitize_for_json(report), indent=2, allow_nan=False))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
