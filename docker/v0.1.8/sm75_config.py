# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unified SM75 optimization profile & override registry for vLLM-SM75.

Single source of truth for all SM75 (Turing / Compute Capability 7.5)
acceleration switches. Instead of duplicating 10+ scattered environment
variables in every launch template, deployments only need:

    VLLM_SM75_PROFILE=auto          # default: enables full SM75 stack on SM75 GPUs
    VLLM_SM75_OVERRIDES='{"gdn_tc": false}'   # optional fine-grained JSON override

Legacy per-feature environment variables (e.g. VLLM_SM75_GDN_TC=0) are still
honored as explicit overrides for backward compatibility and A/B testing.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
from typing import Any

from vllm.logger import init_logger

logger = init_logger(__name__)

VALID_PROFILES = ("auto", "full", "compat", "off")


@dataclass(frozen=True)
class SM75Config:
    profile: str
    resolved_profile: str
    prefer_humming: bool
    qwen4_tuning: bool
    qsa_indexer_cublas: bool
    qsa_indexer_fp16_scores: bool
    qsa_attn_cuda: bool
    qsa_flashinfer_prefill: bool
    fused_fragments: bool
    gdn_warps: int
    direct_dcp: bool
    symm_hc: bool
    draft_local_argmax: bool
    batch_sharded_sampling: bool
    gdn_tc: bool
    gdn_tc_wu: bool
    humming_fp8_dense: bool
    moe_topk_calibration: str
    moe_k_train: int
    moe_alpha_max: float

    def summary(self) -> str:
        calib = (
            f"{self.moe_topk_calibration}(k_train={self.moe_k_train or 'auto'},max={self.moe_alpha_max:g})"
            if self.moe_topk_calibration != "none"
            else "none"
        )
        return (
            f"profile={self.profile}->{self.resolved_profile} "
            f"(humming={int(self.prefer_humming)}, "
            f"humming_fp8_dense={int(self.humming_fp8_dense)}, "
            f"qwen4_tuning={int(self.qwen4_tuning)}, "
            f"qsa_cublas={int(self.qsa_indexer_cublas)}, "
            f"qsa_fp16_scores={int(self.qsa_indexer_fp16_scores)}, "
            f"qsa_cuda={int(self.qsa_attn_cuda)}, "
            f"qsa_fi_prefill={int(self.qsa_flashinfer_prefill)}, "
            f"fused_frag={int(self.fused_fragments)}, "
            f"gdn_warps={self.gdn_warps}, "
            f"direct_dcp={int(self.direct_dcp)}, "
            f"symm_hc={int(self.symm_hc)}, "
            f"draft_local_argmax={int(self.draft_local_argmax)}, "
            f"batch_sharded_sampling={int(self.batch_sharded_sampling)}, "
            f"gdn_tc={int(self.gdn_tc)}, "
            f"gdn_tc_wu={int(self.gdn_tc_wu)}, "
            f"moe_calib={calib})"
        )


_PROFILE_DEFAULTS: dict[str, dict[str, Any]] = {
    "full": {
        "prefer_humming": True,
        "qwen4_tuning": True,
        "qsa_indexer_cublas": True,
        "qsa_indexer_fp16_scores": True,
        "qsa_attn_cuda": True,
        "qsa_flashinfer_prefill": True,
        "fused_fragments": True,
        "gdn_warps": 2,
        "direct_dcp": True,
        "symm_hc": False,
        "draft_local_argmax": True,
        "batch_sharded_sampling": True,
        "gdn_tc": True,
        "gdn_tc_wu": True,
        "humming_fp8_dense": True,
        "moe_topk_calibration": "none",
        "moe_k_train": 0,
        "moe_alpha_max": 0.0,
    },
    "compat": {
        "prefer_humming": False,
        "qwen4_tuning": False,
        "qsa_indexer_cublas": False,
        "qsa_indexer_fp16_scores": False,
        "qsa_attn_cuda": False,
        "qsa_flashinfer_prefill": True,
        "fused_fragments": False,
        "gdn_warps": 2,
        "direct_dcp": False,
        "symm_hc": False,
        "draft_local_argmax": False,
        "batch_sharded_sampling": False,
        "gdn_tc": False,
        "gdn_tc_wu": True,
        "humming_fp8_dense": False,
        "moe_topk_calibration": "none",
        "moe_k_train": 0,
        "moe_alpha_max": 0.0,
    },
    "off": {
        "prefer_humming": False,
        "qwen4_tuning": False,
        "qsa_indexer_cublas": False,
        "qsa_indexer_fp16_scores": False,
        "qsa_attn_cuda": False,
        "qsa_flashinfer_prefill": False,
        "fused_fragments": False,
        "gdn_warps": 4,
        "direct_dcp": False,
        "symm_hc": False,
        "draft_local_argmax": False,
        "batch_sharded_sampling": False,
        "gdn_tc": False,
        "gdn_tc_wu": False,
        "humming_fp8_dense": False,
        "moe_topk_calibration": "none",
        "moe_k_train": 0,
        "moe_alpha_max": 0.0,
    },
}

# Mapping: field name -> (legacy env var, value kind)
_LEGACY_ENV_MAP: dict[str, tuple[str, str]] = {
    "prefer_humming": ("VLLM_SM75_PREFER_HUMMING", "bool"),
    "humming_fp8_dense": ("VLLM_SM75_HUMMING_FP8_DENSE", "bool"),
    "qwen4_tuning": ("VLLM_QWEN4_SM75_TUNING", "bool"),
    "qsa_indexer_cublas": ("VLLM_SM75_QSA_INDEXER_CUBLAS", "bool"),
    "qsa_indexer_fp16_scores": ("VLLM_SM75_QSA_INDEXER_FP16_SCORES", "bool"),
    "qsa_attn_cuda": ("VLLM_SM75_QSA_ATTN_CUDA", "bool"),
    "qsa_flashinfer_prefill": ("VLLM_SM75_QSA_FLASHINFER_PREFILL", "bool"),
    "fused_fragments": ("VLLM_QWEN4_SM75_FUSED_FRAGMENTS", "bool"),
    "gdn_warps": ("VLLM_QWEN4_SM75_GDN_WARPS", "int"),
    "direct_dcp": ("VLLM_SM75_DIRECT_DCP", "bool"),
    "symm_hc": ("VLLM_SM75_SYMM_HC", "bool"),
    "draft_local_argmax": ("VLLM_SM75_DRAFT_LOCAL_ARGMAX", "bool"),
    "batch_sharded_sampling": ("VLLM_SM75_BATCH_SHARDED_SAMPLING", "bool"),
    "gdn_tc": ("VLLM_SM75_GDN_TC", "bool"),
    "gdn_tc_wu": ("VLLM_SM75_GDN_TC_WU", "bool"),
    "moe_topk_calibration": ("VLLM_MOE_TOPK_NORM_CALIBRATION", "str"),
    "moe_k_train": ("VLLM_MOE_K_TRAIN", "int"),
    "moe_alpha_max": ("VLLM_MOE_ALPHA_MAX", "float"),
}

_ALL_TRACKED_ENVS: tuple[str, ...] = (
    "VLLM_SM75_PROFILE",
    "VLLM_SM75_OVERRIDES",
    *(env_name for env_name, _ in _LEGACY_ENV_MAP.values()),
)

_CACHED_KEY: tuple[str | None, ...] | None = None
_CACHED_CFG: SM75Config | None = None
_LOGGED_SUMMARY: str | None = None


def _parse_bool(raw: Any, name: str) -> bool:
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, int):
        return raw != 0
    s = str(raw).strip().lower()
    if s in ("1", "true", "yes", "on"):
        return True
    if s in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"Invalid boolean for {name}: {raw!r}")


def _parse_int(raw: Any, name: str) -> int:
    try:
        return int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid integer for {name}: {raw!r}") from exc


def _parse_float(raw: Any, name: str) -> float:
    try:
        return float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid float for {name}: {raw!r}") from exc


def _parse_value(raw: Any, kind: str, name: str) -> Any:
    if kind == "bool":
        return _parse_bool(raw, name)
    if kind == "int":
        return _parse_int(raw, name)
    if kind == "float":
        return _parse_float(raw, name)
    s = str(raw).strip().lower()
    if name.endswith("moe_topk_calibration") or name == "VLLM_MOE_TOPK_NORM_CALIBRATION":
        if s not in ("none", "token_alpha"):
            raise ValueError(f"Invalid {name}={raw!r}; expected 'none' or 'token_alpha'")
    return s


def _resolve_profile_name(profile: str) -> str:
    p = profile.strip().lower()
    if p not in VALID_PROFILES:
        raise ValueError(
            f"Unsupported VLLM_SM75_PROFILE={profile!r}; expected one of {VALID_PROFILES}"
        )
    if p != "auto":
        return p
    # On SM75 builds (this package only targets SM75), auto resolves to full.
    # Individual call sites still guard on device capability == (7, 5).
    return "full"


def get_sm75_config() -> SM75Config:
    """Return the active SM75 configuration (auto-reloads if env vars change)."""
    global _CACHED_KEY, _CACHED_CFG
    env_key = tuple(os.environ.get(k) for k in _ALL_TRACKED_ENVS)
    if _CACHED_CFG is not None and _CACHED_KEY == env_key:
        return _CACHED_CFG

    profile = (os.environ.get("VLLM_SM75_PROFILE") or "auto").strip().lower()
    resolved = _resolve_profile_name(profile)
    values = dict(_PROFILE_DEFAULTS[resolved])

    # 1. Backward-compatible per-feature env overrides
    for field, (env_name, kind) in _LEGACY_ENV_MAP.items():
        raw = os.environ.get(env_name)
        if raw is None or raw == "":
            continue
        values[field] = _parse_value(raw, kind, env_name)

    # 2. Structured JSON overrides (highest priority)
    raw_overrides = os.environ.get("VLLM_SM75_OVERRIDES")
    if raw_overrides:
        parsed = json.loads(raw_overrides)
        if not isinstance(parsed, dict):
            raise ValueError("VLLM_SM75_OVERRIDES must be a JSON object")
        unknown = sorted(set(parsed) - set(_LEGACY_ENV_MAP))
        if unknown:
            raise ValueError(
                f"Unknown VLLM_SM75_OVERRIDES keys: {unknown}; "
                f"valid keys: {sorted(_LEGACY_ENV_MAP)}"
            )
        for field, val in parsed.items():
            kind = _LEGACY_ENV_MAP[field][1]
            values[field] = _parse_value(val, kind, f"VLLM_SM75_OVERRIDES.{field}")

    cfg = SM75Config(
        profile=profile,
        resolved_profile=resolved,
        **values,
    )
    _CACHED_KEY = env_key
    _CACHED_CFG = cfg
    return cfg


def log_sm75_config_once() -> SM75Config:
    """Log the active SM75 unified configuration once per effective setting."""
    global _LOGGED_SUMMARY
    cfg = get_sm75_config()
    summary = cfg.summary()
    if _LOGGED_SUMMARY != summary:
        _LOGGED_SUMMARY = summary
        logger.info("[vLLM-SM75] %s", summary)
    return cfg


_P2P_CACHE: dict[tuple[int, ...], bool] = {}


def sm75_p2p_ok(device_indices: tuple[int, ...] | list[int] | None = None) -> bool:
    """Return True if every distinct pair in ``device_indices`` supports CUDA P2P."""
    if os.environ.get("NCCL_P2P_DISABLE") == "1":
        return False
    import torch

    if not torch.cuda.is_available():
        return False
    n = torch.cuda.device_count()
    if device_indices is None:
        devs = tuple(range(n))
    else:
        devs = tuple(sorted({int(d) for d in device_indices if 0 <= int(d) < n}))
    if len(devs) < 2:
        return False
    cached = _P2P_CACHE.get(devs)
    if cached is not None:
        return cached
    ok = all(
        torch.cuda.can_device_access_peer(i, j)
        for i in devs
        for j in devs
        if i != j
    )
    _P2P_CACHE[devs] = ok
    return ok
