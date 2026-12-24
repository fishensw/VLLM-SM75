#!/usr/bin/env python3
"""Phase 4 Live Tesla T10 GPU Numerical Parity Suite for all 14 Section 10 Qwen4/Qwen3.8
C-ABI kernels (`rt/csrc/kernels/qwen4_full_ops.cu`) + End-to-End EP4 Humming MoE Indexed.

Verifies every single Section 10 kernel against exact PyTorch FP32/FP64 references using
REAL Safetensors weights (`RadixArk/Qwen4-35B-A3B-NVFP4` and optional `Qwen/Qwen3.8-27B-FP8`)
while strictly keeping peak PyTorch GPU VRAM < 180 MiB (safe on GPU 2 alongside live prod).
"""
from __future__ import annotations

import argparse
import ctypes
import gc
import json
import math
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


# ---------------------------------------------------------------------------
# Helpers & Lazy Safetensors Loader (< 180 MiB VRAM discipline)
# ---------------------------------------------------------------------------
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


def cosine_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().flatten()
    bf = b.float().flatten()
    return float(F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0), eps=1e-8).item())


def rel_err(got: torch.Tensor, ref: torch.Tensor) -> tuple[float, float]:
    max_abs = float((got.float() - ref.float()).abs().max().item())
    denom = max(1.0, float(ref.float().abs().max().item()))
    return max_abs, max_abs / denom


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

    def has(self, name: str) -> bool:
        return name in self.weight_map

    def resolve_optional(self, *candidates: str) -> str | None:
        for c in candidates:
            if c in self.weight_map:
                return c
        return None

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
        return to_finite_f16(self.load_raw(name)).to(device=device).contiguous()


def dequant_nvfp4_fp32(
    w_u8: torch.Tensor,
    w_scale: torch.Tensor,
    w_scale2: torch.Tensor,
) -> torch.Tensor:
    e2m1 = torch.tensor(
        [
            0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
            -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
        ],
        device=w_u8.device,
        dtype=torch.float32,
    )
    N, K_half = w_u8.shape
    K = K_half * 2
    lo = e2m1[(w_u8 & 0x0F).long()]
    hi = e2m1[(w_u8 >> 4).long()]
    vals = torch.stack([lo, hi], dim=-1).reshape(N, K // 16, 16)
    return (vals * w_scale.float().unsqueeze(-1) * w_scale2.float().reshape(1, 1, 1)).reshape(N, K)


def transform_nvfp4_scale_sm75(w_scale: torch.Tensor) -> torch.Tensor:
    """Humming SM75 group-16 NVFP4 scale layout: [N, K/16] -> [K/16, N] with 8x8 tile transpose."""
    N, g_k = w_scale.shape
    return (
        w_scale.transpose(0, 1)
        .contiguous()
        .view(g_k, N // 64, 8, 8)
        .transpose(-2, -1)
        .contiguous()
        .view(g_k, N)
    )


def bind_phase4_signatures(lib: ctypes.CDLL) -> None:
    lib.sm75_aot_abi_version.restype = ctypes.c_int32
    lib.sm75_aot_verify_device.argtypes = [ctypes.c_int32]
    lib.sm75_aot_verify_device.restype = ctypes.c_int32

    lib.sm75_topk_softmax_token_alpha.argtypes = [
        ctypes.POINTER(Sm75TopkSoftmaxArgs), ctypes.c_void_p,
    ]
    lib.sm75_topk_softmax_token_alpha.restype = ctypes.c_int32

    lib.sm75_silu_and_mul_fp16.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int32, ctypes.c_void_p,
    ]
    lib.sm75_silu_and_mul_fp16.restype = ctypes.c_int32

    # Section 10: 14 new Phase 4 C-ABI functions
    lib.sm75_embedding_lookup_hc_fp16.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int64, ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p,
    ]
    lib.sm75_embedding_lookup_hc_fp16.restype = ctypes.c_int32

    lib.sm75_hc_combine_norm_fp16.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int64, ctypes.c_int32, ctypes.c_int32, ctypes.c_float, ctypes.c_void_p,
    ]
    lib.sm75_hc_combine_norm_fp16.restype = ctypes.c_int32

    lib.sm75_hc_silu_div_fp16.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int64, ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p,
    ]
    lib.sm75_hc_silu_div_fp16.restype = ctypes.c_int32

    lib.sm75_hc_gate_mix_fp16.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int64, ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p,
    ]
    lib.sm75_hc_gate_mix_fp16.restype = ctypes.c_int32

    lib.sm75_ple_gate_fp16.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int64, ctypes.c_int32, ctypes.c_int32, ctypes.c_float, ctypes.c_void_p,
    ]
    lib.sm75_ple_gate_fp16.restype = ctypes.c_int32

    lib.sm75_ple_dilated_conv_add_fp16.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p,
    ]
    lib.sm75_ple_dilated_conv_add_fp16.restype = ctypes.c_int32

    lib.sm75_gdn_split_l2norm_fp16.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int64, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_float, ctypes.c_void_p,
    ]
    lib.sm75_gdn_split_l2norm_fp16.restype = ctypes.c_int32

    lib.sm75_gdn_rmsnorm_silu_gate_fp16.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int64, ctypes.c_int32, ctypes.c_int32, ctypes.c_float, ctypes.c_void_p,
    ]
    lib.sm75_gdn_rmsnorm_silu_gate_fp16.restype = ctypes.c_int32

    lib.sm75_gdn_rmsnorm_sigmoid_gate_fp16.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int64, ctypes.c_int32, ctypes.c_int32, ctypes.c_float, ctypes.c_void_p,
    ]
    lib.sm75_gdn_rmsnorm_sigmoid_gate_fp16.restype = ctypes.c_int32

    lib.sm75_qsa_split_qgate_fp16.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int64, ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p,
    ]
    lib.sm75_qsa_split_qgate_fp16.restype = ctypes.c_int32

    lib.sm75_qsa_neox_partial_rope_fp16.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int64, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_float, ctypes.c_void_p,
    ]
    lib.sm75_qsa_neox_partial_rope_fp16.restype = ctypes.c_int32

    lib.sm75_moe_align_ep_tokens.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p,
    ]
    lib.sm75_moe_align_ep_tokens.restype = ctypes.c_int32

    lib.sm75_moe_scatter_add_shared_fp16.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p,
    ]
    lib.sm75_moe_scatter_add_shared_fp16.restype = ctypes.c_int32

    lib.sm75_argmax_with_val_fp16.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p,
    ]
    lib.sm75_argmax_with_val_fp16.restype = ctypes.c_int32

    lib.sm75_fp8_dequant_f16.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32, ctypes.c_void_p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p,
    ]
    lib.sm75_fp8_dequant_f16.restype = ctypes.c_int32


# ---------------------------------------------------------------------------
# Test 1: Real Qwen4 embed_tokens + attn_hyper_connection (4 HC kernels)
# ---------------------------------------------------------------------------
def test_1_real_embed_and_hc_ops(
    loader: LazySafetensorsLoader,
    lib: ctypes.CDLL,
    stream: int,
) -> dict[str, Any]:
    lp = loader.lm_prefix
    torch.manual_seed(101)
    T, H, hc_count = 8, 2048, 4
    eps = 1e-6

    # 1a. sm75_embedding_lookup_hc_fp16 on real embed_tokens rows [0:2048]
    embed_slice = loader.load_rows_f16(f"{lp}embed_tokens.weight", 0, 2048)
    tok_ids = torch.tensor([1, 17, 128, 511, 1000, 1023, 1500, 2047], device="cuda", dtype=torch.int32)
    hc_streams = torch.empty(T, hc_count * H, device="cuda", dtype=torch.float16)
    assert lib.sm75_embedding_lookup_hc_fp16(
        embed_slice.data_ptr(), tok_ids.data_ptr(), hc_streams.data_ptr(),
        T, H, hc_count, ctypes.c_void_p(stream),
    ) == 0
    torch.cuda.synchronize()

    ref_hc = embed_slice[tok_ids.long()].unsqueeze(1).expand(T, hc_count, H).reshape(T, hc_count * H).contiguous()
    embed_bit_exact = bool(torch.equal(hc_streams.view(torch.uint16), ref_hc.view(torch.uint16)))
    assert embed_bit_exact, "sm75_embedding_lookup_hc_fp16 not bit-exact!"
    del embed_slice, tok_ids, ref_hc

    # 1b. Load real Layer-0 attn_hyper_connection weights
    hc_pfx = f"{lp}layers.0.attn_hyper_connection"
    hc_norm_w = loader.load_f16(f"{hc_pfx}.hc_norm.weight")
    w_down = loader.load_f16(f"{hc_pfx}.input_mix_weight_down.weight")
    w_up = loader.load_f16(f"{hc_pfx}.input_mix_weight_up.weight")
    w_inj = loader.load_f16(f"{hc_pfx}.block_inject_weight.weight")
    assert hc_norm_w.numel() == hc_count * H, hc_norm_w.shape

    # Exact ops/hc.py reference helper
    def ref_hc_combine_norm(
        res: torch.Tensor,
        blk: torch.Tensor | None,
        inj_l: torch.Tensor | None,
        nw: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        r3 = res.reshape(T, hc_count, H).float()
        if blk is not None:
            if inj_l is not None:
                inj = (2.0 * torch.sigmoid(inj_l.float() / float(hc_count))).unsqueeze(-1)
            else:
                inj = 1.0
            h_res = (r3 + inj * blk.unsqueeze(1).float()).half()
        else:
            h_res = res.reshape(T, hc_count, H)
        xn = None
        if nw is not None:
            hf = h_res.float()
            rrms = torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + eps)
            xn = (hf * rrms * (1.0 + nw.reshape(1, hc_count, H).float())).half().reshape(T, hc_count * H)
        return h_res.reshape(T, hc_count * H), xn

    # Mode A: .mix() (block_out=NULL, inj_logits=NULL)
    xn_mix = torch.empty_like(hc_streams)
    assert lib.sm75_hc_combine_norm_fp16(
        hc_streams.data_ptr(), 0, 0, hc_norm_w.data_ptr(),
        0, xn_mix.data_ptr(),
        T, H, hc_count, eps, ctypes.c_void_p(stream),
    ) == 0
    torch.cuda.synchronize()
    _, ref_xn_mix = ref_hc_combine_norm(hc_streams, None, None, hc_norm_w)
    mix_abs, mix_rel = rel_err(xn_mix, ref_xn_mix)
    assert mix_rel < 2e-3, (mix_abs, mix_rel)

    # Mode B: fused combine + norm with IN-PLACE aliasing (out_res == residual)
    block_out = (torch.randn(T, H, device="cuda", dtype=torch.float16) * 0.25).contiguous()
    inj_logits = F.linear(xn_mix, w_inj).contiguous()  # [T, 4] (projected from xn [T, 4*H])
    res_inplace = hc_streams.clone()
    xn_fused = torch.empty_like(hc_streams)
    assert lib.sm75_hc_combine_norm_fp16(
        res_inplace.data_ptr(), block_out.data_ptr(), inj_logits.data_ptr(), hc_norm_w.data_ptr(),
        res_inplace.data_ptr(), xn_fused.data_ptr(),
        T, H, hc_count, eps, ctypes.c_void_p(stream),
    ) == 0
    torch.cuda.synchronize()
    ref_res_fused, ref_xn_fused = ref_hc_combine_norm(hc_streams, block_out, inj_logits, hc_norm_w)
    res_abs, res_rel = rel_err(res_inplace, ref_res_fused)
    xn_abs, xn_rel = rel_err(xn_fused, ref_xn_fused)
    assert res_rel < 1e-3 and xn_rel < 2e-3, (res_abs, res_rel, xn_abs, xn_rel)

    # Mode C: .combine() only (norm_w=NULL, out_xn=NULL)
    res_comb = hc_streams.clone()
    assert lib.sm75_hc_combine_norm_fp16(
        res_comb.data_ptr(), block_out.data_ptr(), inj_logits.data_ptr(), 0,
        res_comb.data_ptr(), 0,
        T, H, hc_count, eps, ctypes.c_void_p(stream),
    ) == 0
    torch.cuda.synchronize()
    assert torch.equal(res_comb.view(torch.uint16), res_inplace.view(torch.uint16))

    # 1c. sm75_hc_silu_div_fp16 on real down projection
    down = F.linear(xn_fused, w_down).contiguous()  # [T, lowrank]
    lowrank = int(down.shape[1])
    down_act = torch.empty_like(down)
    assert lib.sm75_hc_silu_div_fp16(
        down.data_ptr(), down_act.data_ptr(), T, lowrank, hc_count, ctypes.c_void_p(stream),
    ) == 0
    torch.cuda.synchronize()
    ref_down_act = F.silu(down.float() / float(hc_count))
    silu_abs, silu_rel = rel_err(down_act, ref_down_act)
    assert silu_rel < 2e-3, (silu_abs, silu_rel)

    # 1d. sm75_hc_gate_mix_fp16 on real up projection
    gate = F.linear(down_act, w_up).contiguous()  # [T, 4 * H]
    mixed_out = torch.empty(T, H, device="cuda", dtype=torch.float16)
    assert lib.sm75_hc_gate_mix_fp16(
        xn_fused.data_ptr(), gate.data_ptr(), mixed_out.data_ptr(),
        T, H, hc_count, ctypes.c_void_p(stream),
    ) == 0
    torch.cuda.synchronize()
    ref_mixed = (
        torch.sigmoid(gate.reshape(T, hc_count, H).float())
        * xn_fused.reshape(T, hc_count, H).float()
    ).sum(dim=1) / float(hc_count)
    gmix_abs, gmix_rel = rel_err(mixed_out, ref_mixed)
    assert gmix_rel < 2e-3, (gmix_abs, gmix_rel)

    del hc_streams, hc_norm_w, w_down, w_up, w_inj, xn_mix, ref_xn_mix
    del block_out, inj_logits, res_inplace, xn_fused, ref_res_fused, ref_xn_fused, res_comb
    del down, down_act, ref_down_act, gate, mixed_out, ref_mixed
    peak = free_gpu()
    return {
        "embedding_lookup_hc_bit_exact": embed_bit_exact,
        "hc_mix_rel_err": round(mix_rel, 6),
        "hc_combine_inplace_rel_err": round(res_rel, 6),
        "hc_combine_norm_xn_rel_err": round(xn_rel, 6),
        "hc_silu_div_rel_err": round(silu_rel, 6),
        "hc_gate_mix_rel_err": round(gmix_rel, 6),
        "hc_lowrank": lowrank,
        "peak_vram_mib_so_far": peak,
    }


# ---------------------------------------------------------------------------
# Test 2: Real Layer-1 PLE Gate + Dilated Causal Conv1d (Prefill + Decode)
# ---------------------------------------------------------------------------
def _load_ple_norm_weight(
    loader: LazySafetensorsLoader,
    ple_pfx: str,
    names: tuple[str, ...],
    expected_len: int,
    seed: int,
) -> tuple[torch.Tensor, str]:
    for cand in names:
        full = f"{ple_pfx}.{cand}"
        if loader.has(full):
            w = loader.load_f16(full).reshape(-1).contiguous()
            if w.numel() == expected_len:
                return w, full
    # Fallback: check per-stream weights like `{cand_base}.0.weight .. 3.weight`
    for cand in names:
        base = cand.removesuffix(".weight")
        parts = [f"{ple_pfx}.{base}.{i}.weight" for i in range(4)]
        if all(loader.has(p) for p in parts):
            w = torch.cat([loader.load_f16(p).reshape(-1) for p in parts], dim=0).contiguous()
            if w.numel() == expected_len:
                return w, f"{ple_pfx}.{base}.0..3.weight"
    g = torch.Generator(device="cuda").manual_seed(seed)
    return (torch.randn(expected_len, device="cuda", generator=g, dtype=torch.float16) * 0.1).contiguous(), "synthetic_fallback"


def test_2_real_layer1_ple_ops(
    loader: LazySafetensorsLoader,
    lib: ctypes.CDLL,
    stream: int,
) -> dict[str, Any]:
    lp = loader.lm_prefix
    ple_pfx = f"{lp}layers.1.ple"
    torch.manual_seed(202)
    H, hc_count = 2048, 4
    C_hc = hc_count * H  # 8192
    eps = 1e-6

    # Load real Layer-1 PLE weights
    w_key = loader.load_f16(f"{ple_pfx}.key_proj.weight")      # [8192, ple_dim]
    w_val = loader.load_f16(f"{ple_pfx}.value_proj.weight")    # [2048, ple_dim]
    conv_w_raw = loader.load_f16(f"{ple_pfx}.conv1d.weight")   # [C, 1, K] or [C, K]
    conv_w = conv_w_raw.squeeze(1).contiguous() if conv_w_raw.ndim == 3 else conv_w_raw.contiguous()
    del conv_w_raw
    C_conv, K = int(conv_w.shape[0]), int(conv_w.shape[1])
    ple_dim = int(w_key.shape[1])
    dilation = 3
    state_len = (K - 1) * dilation  # 9 for K=4, D=3

    nk_w, nk_src = _load_ple_norm_weight(
        loader, ple_pfx, ("norm_key.weight", "key_norm.weight", "k_norm.weight", "norm_k.weight"), C_hc, 203
    )
    nq_w, nq_src = _load_ple_norm_weight(
        loader, ple_pfx, ("norm_query.weight", "query_norm.weight", "q_norm.weight", "norm_q.weight"), C_hc, 204
    )
    nc_w, nc_src = _load_ple_norm_weight(
        loader, ple_pfx, ("norm_conv.weight", "conv_norm.weight", "short_conv_norm.weight"), C_hc, 205
    )

    # 2a. sm75_ple_gate_fp16 on varlen prefill tokens (seq0=12 > state_len, seq1=5 < state_len)
    L0, L1 = 12, 5
    T_pre = L0 + L1
    ple_emb = (torch.randn(T_pre, ple_dim, device="cuda", dtype=torch.float16) * 0.25).contiguous()
    key = F.linear(ple_emb, w_key).contiguous()      # [T_pre, 8192]
    val = F.linear(ple_emb, w_val).contiguous()      # [T_pre, 2048]
    hidden = (torch.randn(T_pre, C_hc, device="cuda", dtype=torch.float16) * 0.25).contiguous()
    del ple_emb, w_key, w_val

    gated_out = torch.empty_like(hidden)
    conv_in = torch.empty_like(hidden)
    assert lib.sm75_ple_gate_fp16(
        key.data_ptr(), val.data_ptr(), hidden.data_ptr(),
        nk_w.data_ptr(), nq_w.data_ptr(), nc_w.data_ptr(),
        gated_out.data_ptr(), conv_in.data_ptr(),
        T_pre, H, hc_count, eps, ctypes.c_void_p(stream),
    ) == 0
    torch.cuda.synchronize()

    # Exact common/ops/ple.py reference
    kf = key.reshape(T_pre, hc_count, H).float()
    qf = hidden.reshape(T_pre, hc_count, H).float()
    vf = val.unsqueeze(1).float()  # [T_pre, 1, H]
    rrms_k = torch.rsqrt(kf.pow(2).mean(dim=-1, keepdim=True) + eps)
    rrms_q = torch.rsqrt(qf.pow(2).mean(dim=-1, keepdim=True) + eps)
    k_n = (kf * rrms_k * (1.0 + nk_w.reshape(1, hc_count, H).float())).half().float()
    q_n = (qf * rrms_q * (1.0 + nq_w.reshape(1, hc_count, H).float())).half().float()
    dot = (k_n * q_n).sum(dim=-1, keepdim=True) / math.sqrt(H)
    sign = torch.sign(dot)
    mag = torch.sqrt(torch.clamp(dot.abs(), min=1e-6))
    g_ref = torch.sigmoid(sign * mag)
    ref_gated = (g_ref * vf).half()
    gf = ref_gated.float()
    rrms_g = torch.rsqrt(gf.pow(2).mean(dim=-1, keepdim=True) + eps)
    ref_conv_in = (gf * rrms_g * (1.0 + nc_w.reshape(1, hc_count, H).float())).half()

    g_abs, g_rel = rel_err(gated_out, ref_gated.reshape(T_pre, C_hc))
    ci_abs, ci_rel = rel_err(conv_in, ref_conv_in.reshape(T_pre, C_hc))
    assert g_rel < 2e-3 and ci_rel < 3e-3, (g_abs, g_rel, ci_abs, ci_rel)
    del key, val, nk_w, nq_w, nc_w, kf, qf, vf, k_n, q_n, ref_gated, ref_conv_in

    # 2b. sm75_ple_dilated_conv_add_fp16: Varlen Prefill (with non-zero initial state!) + 4 Decode steps
    max_seqs = 4
    conv_in_c = conv_in[:, :C_conv].contiguous()
    gated_c = gated_out[:, :C_conv].contiguous()
    hidden_c = hidden[:, :C_conv].contiguous()
    conv_state = (torch.randn(max_seqs, state_len, C_conv, device="cuda", dtype=torch.float16) * 0.1).contiguous()
    conv_state_ref = conv_state.clone()
    hidden_ref = hidden_c.clone()

    state_indices = torch.tensor([2, 0], device="cuda", dtype=torch.int32)
    cu_seqlens = torch.tensor([0, L0, T_pre], device="cuda", dtype=torch.int32)

    assert lib.sm75_ple_dilated_conv_add_fp16(
        conv_in_c.data_ptr(), conv_w.data_ptr(), conv_state.data_ptr(),
        gated_c.data_ptr(), hidden_c.data_ptr(),
        state_indices.data_ptr(), cu_seqlens.data_ptr(),
        T_pre, 2, C_conv, K, dilation, 1, ctypes.c_void_p(stream),
    ) == 0
    torch.cuda.synchronize()

    # Exact PyTorch FP32 reference for chunked varlen dilated causal conv1d + silu + add
    cw_f = conv_w.float()  # [C, K]
    for s_idx, (q0, q1, slot) in enumerate([(0, L0, 2), (L0, T_pre, 0)]):
        hist = conv_state_ref[slot].float()            # [state_len, C]
        seq_x = conv_in_c[q0:q1].float()               # [L, C]
        cat_x = torch.cat([hist, seq_x], dim=0)        # [state_len + L, C]
        L = q1 - q0
        for t_rel in range(L):
            acc = torch.zeros(C_conv, device="cuda", dtype=torch.float32)
            for k in range(K):
                acc = acc + cw_f[:, k] * cat_x[t_rel + k * dilation]
            hidden_ref[q0 + t_rel] = (
                hidden_ref[q0 + t_rel].float() + gated_c[q0 + t_rel].float() + F.silu(acc)
            ).half()
        conv_state_ref[slot] = cat_x[-state_len:].half()

    pre_abs, pre_rel = rel_err(hidden_c, hidden_ref)
    st_pre_exact = bool(torch.equal(conv_state.view(torch.uint16), conv_state_ref.view(torch.uint16)))
    assert pre_rel < 3e-3 and st_pre_exact, (pre_abs, pre_rel, st_pre_exact)

    # 2c. 4 consecutive decode steps using the exact state left by prefill
    max_dec_rel = 0.0
    for step in range(4):
        dec_ci = (torch.randn(2, C_conv, device="cuda", dtype=torch.float16) * 0.2).contiguous()
        dec_g = (torch.randn(2, C_conv, device="cuda", dtype=torch.float16) * 0.2).contiguous()
        dec_h = (torch.randn(2, C_conv, device="cuda", dtype=torch.float16) * 0.2).contiguous()
        dec_h_ref = dec_h.clone()

        assert lib.sm75_ple_dilated_conv_add_fp16(
            dec_ci.data_ptr(), conv_w.data_ptr(), conv_state.data_ptr(),
            dec_g.data_ptr(), dec_h.data_ptr(),
            state_indices.data_ptr(), 0,
            2, 2, C_conv, K, dilation, 0, ctypes.c_void_p(stream),
        ) == 0
        torch.cuda.synchronize()

        for s_idx, slot in enumerate([2, 0]):
            acc = cw_f[:, K - 1] * dec_ci[s_idx].float()
            for k in range(K - 1):
                acc = acc + cw_f[:, k] * conv_state_ref[slot, k * dilation].float()
            dec_h_ref[s_idx] = (dec_h_ref[s_idx].float() + dec_g[s_idx].float() + F.silu(acc)).half()
            conv_state_ref[slot, :-1] = conv_state_ref[slot, 1:].clone()
            conv_state_ref[slot, -1] = dec_ci[s_idx]

        _, d_rel = rel_err(dec_h, dec_h_ref)
        max_dec_rel = max(max_dec_rel, d_rel)
        assert d_rel < 3e-3, (step, d_rel)

    st_dec_exact = bool(torch.equal(conv_state.view(torch.uint16), conv_state_ref.view(torch.uint16)))
    assert st_dec_exact, "PLE conv_state after 4 decode steps mismatched!"

    del hidden, gated_out, conv_in, conv_w, cw_f, conv_in_c, gated_c, hidden_c
    del conv_state, conv_state_ref, hidden_ref, state_indices, cu_seqlens
    peak = free_gpu()
    return {
        "ple_norm_sources": {"key": nk_src, "query": nq_src, "conv": nc_src},
        "ple_conv_shape": [C_conv, K],
        "ple_gate_gated_rel_err": round(g_rel, 6),
        "ple_gate_conv_in_rel_err": round(ci_rel, 6),
        "ple_conv_prefill_rel_err": round(pre_rel, 6),
        "ple_conv_prefill_state_bit_exact": st_pre_exact,
        "ple_conv_decode_4step_max_rel_err": round(max_dec_rel, 6),
        "ple_conv_decode_state_bit_exact": st_dec_exact,
        "peak_vram_mib_so_far": peak,
    }


# ---------------------------------------------------------------------------
# Test 3: GDN Split+L2Norm & GDN RMSNorm+SiLU Gate (Real Layer-0 norm.weight)
# ---------------------------------------------------------------------------
def test_3_gdn_split_l2norm_and_rmsnorm_gate(
    loader: LazySafetensorsLoader,
    lib: ctypes.CDLL,
    stream: int,
) -> dict[str, Any]:
    lp = loader.lm_prefix
    torch.manual_seed(303)
    T, Hq, Hv, D = 16, 16, 32, 128
    eps = 1e-6

    conv_qkv = (torch.randn(T, (2 * Hq + Hv) * D, device="cuda", dtype=torch.float16) * 0.5).contiguous()
    q_out = torch.empty(T, Hq, D, device="cuda", dtype=torch.float16)
    k_out = torch.empty(T, Hq, D, device="cuda", dtype=torch.float16)
    v_out = torch.empty(T, Hv, D, device="cuda", dtype=torch.float16)

    assert lib.sm75_gdn_split_l2norm_fp16(
        conv_qkv.data_ptr(), q_out.data_ptr(), k_out.data_ptr(), v_out.data_ptr(),
        T, Hq, Hv, D, eps, ctypes.c_void_p(stream),
    ) == 0
    torch.cuda.synchronize()

    q_raw = conv_qkv[:, : Hq * D].reshape(T, Hq, D).float()
    k_raw = conv_qkv[:, Hq * D : 2 * Hq * D].reshape(T, Hq, D).float()
    v_raw = conv_qkv[:, 2 * Hq * D :].reshape(T, Hv, D).contiguous()
    q_ref = q_raw * torch.rsqrt(q_raw.pow(2).sum(dim=-1, keepdim=True) + eps)
    k_ref = k_raw * torch.rsqrt(k_raw.pow(2).sum(dim=-1, keepdim=True) + eps)
    _, q_rel = rel_err(q_out, q_ref)
    _, k_rel = rel_err(k_out, k_ref)
    v_bit_exact = bool(torch.equal(v_out.view(torch.uint16), v_raw.view(torch.uint16)))
    assert q_rel < 2e-3 and k_rel < 2e-3 and v_bit_exact, (q_rel, k_rel, v_bit_exact)

    # Also test general non-128 head_dim fallback (D=64)
    D_gen = 64
    cq_g = (torch.randn(4, (2 * 4 + 8) * D_gen, device="cuda", dtype=torch.float16) * 0.4).contiguous()
    qg = torch.empty(4, 4, D_gen, device="cuda", dtype=torch.float16)
    kg = torch.empty(4, 4, D_gen, device="cuda", dtype=torch.float16)
    vg = torch.empty(4, 8, D_gen, device="cuda", dtype=torch.float16)
    assert lib.sm75_gdn_split_l2norm_fp16(
        cq_g.data_ptr(), qg.data_ptr(), kg.data_ptr(), vg.data_ptr(),
        4, 4, 8, D_gen, eps, ctypes.c_void_p(stream),
    ) == 0
    torch.cuda.synchronize()
    qg_ref = cq_g[:, : 4 * D_gen].reshape(4, 4, D_gen).float()
    qg_ref = qg_ref * torch.rsqrt(qg_ref.pow(2).sum(dim=-1, keepdim=True) + eps)
    _, qg_rel = rel_err(qg, qg_ref)
    assert qg_rel < 2e-3, qg_rel
    del cq_g, qg, kg, vg, qg_ref

    # Real Layer-0 linear_attn.norm.weight [128] -> sm75_gdn_rmsnorm_silu_gate_fp16
    norm_w = loader.load_f16(f"{lp}layers.0.linear_attn.norm.weight")
    assert norm_w.shape == (D,), norm_w.shape
    o_in = (torch.randn(T, Hv, D, device="cuda", dtype=torch.float16) * 0.4).contiguous()
    z_in = (torch.randn(T, Hv, D, device="cuda", dtype=torch.float16) * 0.6).contiguous()
    o_out = torch.empty_like(o_in)
    assert lib.sm75_gdn_rmsnorm_silu_gate_fp16(
        o_in.data_ptr(), z_in.data_ptr(), norm_w.data_ptr(), o_out.data_ptr(),
        T, Hv, D, eps, ctypes.c_void_p(stream),
    ) == 0
    torch.cuda.synchronize()

    of = o_in.float()
    normed_o = of * torch.rsqrt(of.pow(2).mean(dim=-1, keepdim=True) + eps) * norm_w.float()
    ref_o = normed_o * F.silu(z_in.float())
    _, gdn_norm_rel = rel_err(o_out, ref_o)
    assert gdn_norm_rel < 2e-3, gdn_norm_rel

    # Qwen4 output_gate_type="sigmoid": sm75_gdn_rmsnorm_sigmoid_gate_fp16
    o_sig = torch.empty_like(o_in)
    assert lib.sm75_gdn_rmsnorm_sigmoid_gate_fp16(
        o_in.data_ptr(), z_in.data_ptr(), norm_w.data_ptr(), o_sig.data_ptr(),
        T, Hv, D, eps, ctypes.c_void_p(stream),
    ) == 0
    torch.cuda.synchronize()
    ref_sig = normed_o * torch.sigmoid(z_in.float())
    _, gdn_sig_rel = rel_err(o_sig, ref_sig)
    assert gdn_sig_rel < 2e-3, gdn_sig_rel

    del conv_qkv, q_out, k_out, v_out, q_raw, k_raw, v_raw, q_ref, k_ref
    del norm_w, o_in, z_in, o_out, o_sig, of, normed_o, ref_o, ref_sig
    peak = free_gpu()
    return {
        "gdn_split_l2norm_q_rel_err": round(q_rel, 6),
        "gdn_split_l2norm_k_rel_err": round(k_rel, 6),
        "gdn_split_v_bit_exact": v_bit_exact,
        "gdn_split_d64_fallback_rel_err": round(qg_rel, 6),
        "gdn_rmsnorm_silu_gate_rel_err": round(gdn_norm_rel, 6),
        "gdn_rmsnorm_sigmoid_gate_rel_err": round(gdn_sig_rel, 6),
        "peak_vram_mib_so_far": peak,
    }


# ---------------------------------------------------------------------------
# Test 4: QSA Split Q/Gate + NeoX Partial RoPE (incl. pos = 500,000!)
# ---------------------------------------------------------------------------
def test_4_qsa_split_qgate_and_partial_rope(
    loader: LazySafetensorsLoader,
    lib: ctypes.CDLL,
    stream: int,
) -> dict[str, Any]:
    lp = loader.lm_prefix
    torch.manual_seed(404)
    T = 6
    Hq, Hkv, D, rot_dim = 16, 2, 256, 64
    rope_theta = 10_000_000.0

    # Real Layer-3 Q+Gate projection on real embeddings
    emb = loader.load_rows_f16(f"{lp}embed_tokens.weight", 1200, 1200 + T)
    w_q = loader.load_f16(f"{lp}layers.3.self_attn.q_proj.weight")  # [8192, 2048]
    q_gate_in = F.linear(emb, w_q).reshape(T, Hq, 2, D).contiguous()
    del emb, w_q

    q = torch.empty(T, Hq, D, device="cuda", dtype=torch.float16)
    gate = torch.empty(T, Hq, D, device="cuda", dtype=torch.float16)
    assert lib.sm75_qsa_split_qgate_fp16(
        q_gate_in.data_ptr(), q.data_ptr(), gate.data_ptr(),
        T, Hq, D, ctypes.c_void_p(stream),
    ) == 0
    torch.cuda.synchronize()
    split_exact = bool(
        torch.equal(q.view(torch.uint16), q_gate_in[:, :, 0, :].contiguous().view(torch.uint16))
        and torch.equal(gate.view(torch.uint16), q_gate_in[:, :, 1, :].contiguous().view(torch.uint16))
    )
    assert split_exact, "sm75_qsa_split_qgate_fp16 mismatch!"
    del q_gate_in, gate

    # Partial NeoX RoPE including long context pos = 500,000!
    k = (torch.randn(T, Hkv, D, device="cuda", dtype=torch.float16) * 0.4).contiguous()
    positions = torch.tensor([0, 1, 17, 4096, 131072, 500000], device="cuda", dtype=torch.int32)
    q_orig = q.clone()
    k_orig = k.clone()

    assert lib.sm75_qsa_neox_partial_rope_fp16(
        q.data_ptr(), k.data_ptr(), positions.data_ptr(),
        T, Hq, Hkv, D, rot_dim, rope_theta, ctypes.c_void_p(stream),
    ) == 0
    torch.cuda.synchronize()

    # Exact NeoX partial RoPE reference (FP64 angles so pos=500,000 has zero phase drift)
    half_r = rot_dim // 2
    idx_f64 = torch.arange(0, half_r, device="cuda", dtype=torch.float64)
    inv_freq = torch.pow(torch.tensor(rope_theta, device="cuda", dtype=torch.float64), -2.0 * idx_f64 / float(rot_dim))
    angles = positions.double().unsqueeze(-1) * inv_freq.unsqueeze(0)  # [T, half_r]
    cos_r = torch.cos(angles).float().unsqueeze(1)  # [T, 1, half_r]
    sin_r = torch.sin(angles).float().unsqueeze(1)

    def ref_rope(x: torch.Tensor) -> torch.Tensor:
        x0 = x[..., :half_r].float()
        x1 = x[..., half_r:rot_dim].float()
        y0 = x0 * cos_r - x1 * sin_r
        y1 = x1 * cos_r + x0 * sin_r
        return torch.cat([y0, y1, x[..., rot_dim:].float()], dim=-1)

    q_ref = ref_rope(q_orig)
    k_ref = ref_rope(k_orig)
    _, q_rope_rel = rel_err(q, q_ref)
    _, k_rope_rel = rel_err(k, k_ref)
    _, q_pos500k_rel = rel_err(q[-1], q_ref[-1])
    _, k_pos500k_rel = rel_err(k[-1], k_ref[-1])
    pass_through_exact = bool(
        torch.equal(q[..., rot_dim:].view(torch.uint16), q_orig[..., rot_dim:].view(torch.uint16))
        and torch.equal(k[..., rot_dim:].view(torch.uint16), k_orig[..., rot_dim:].view(torch.uint16))
    )
    assert q_rope_rel < 3e-3 and k_rope_rel < 3e-3 and pass_through_exact, (
        q_rope_rel, k_rope_rel, q_pos500k_rel, k_pos500k_rel, pass_through_exact
    )

    # Also test k_inout = NULL path
    q_only = q_orig.clone()
    assert lib.sm75_qsa_neox_partial_rope_fp16(
        q_only.data_ptr(), 0, positions.data_ptr(),
        T, Hq, 0, D, rot_dim, rope_theta, ctypes.c_void_p(stream),
    ) == 0
    torch.cuda.synchronize()
    assert torch.equal(q_only.view(torch.uint16), q.view(torch.uint16))

    del q, k, q_orig, k_orig, q_only, q_ref, k_ref, positions, idx_f64, inv_freq, angles, cos_r, sin_r
    peak = free_gpu()
    return {
        "qsa_split_qgate_bit_exact": split_exact,
        "qsa_neox_rope_q_rel_err": round(q_rope_rel, 6),
        "qsa_neox_rope_k_rel_err": round(k_rope_rel, 6),
        "qsa_neox_rope_pos500k_q_rel_err": round(q_pos500k_rel, 6),
        "qsa_neox_rope_pos500k_k_rel_err": round(k_pos500k_rel, 6),
        "qsa_rope_pass_through_bit_exact": pass_through_exact,
        "peak_vram_mib_so_far": peak,
    }


# ---------------------------------------------------------------------------
# Test 5: End-to-End EP4 Humming MoE Indexed (align -> w13 -> silu_mul -> w2 -> scatter_add)
# ---------------------------------------------------------------------------
def test_5_ep4_humming_moe_indexed(
    loader: LazySafetensorsLoader,
    lib: ctypes.CDLL,
    humming_so: Path,
    stream: int,
) -> dict[str, Any]:
    lp = loader.lm_prefix
    torch.manual_seed(505)
    T, H, E_total, E_local, top_k, inter = 8, 2048, 256, 64, 8, 512
    block_m = 16
    eps = 1e-6

    # 1. Real Layer-0 RMSNormed embeddings -> real router -> sm75_topk_softmax_token_alpha
    emb = loader.load_rows_f16(f"{lp}embed_tokens.weight", 1000, 1000 + T)
    mlp_hc_norm = loader.load_f16(f"{lp}layers.0.mlp_hyper_connection.hc_norm.weight")[:H].contiguous()
    ef = emb.float()
    x = (ef * torch.rsqrt(ef.pow(2).mean(dim=-1, keepdim=True) + eps) * (1.0 + mlp_hc_norm.float())).half().contiguous()
    del emb, mlp_hc_norm, ef

    gate_w = loader.load_f16(f"{lp}layers.0.mlp.gate.weight")
    router_logits = F.linear(x, gate_w).contiguous()
    del gate_w

    topk_weights = torch.empty(T, top_k, device="cuda", dtype=torch.float32)
    topk_ids = torch.empty(T, top_k, device="cuda", dtype=torch.int32)
    rargs = Sm75TopkSoftmaxArgs(
        gating_output=router_logits.data_ptr(),
        topk_weights=topk_weights.data_ptr(),
        topk_ids=topk_ids.data_ptr(),
        num_tokens=T, num_experts=E_total, top_k=top_k, k_train=top_k,
        gate_dtype=0, id_dtype=3, alpha_max=0.0,
    )
    assert lib.sm75_topk_softmax_token_alpha(ctypes.byref(rargs), ctypes.c_void_p(stream)) == 0
    torch.cuda.synchronize()
    del router_logits

    # Choose EP4 rank with largest number of local routes (always >= T*top_k/4 = 16)
    counts_per_rank = [
        int(((topk_ids >= r * E_local) & (topk_ids < (r + 1) * E_local)).sum().item())
        for r in range(4)
    ]
    ep_rank = max(range(4), key=lambda r: counts_per_rank[r])
    expert_start = ep_rank * E_local
    local_routes = counts_per_rank[ep_rank]
    assert local_routes > 0, counts_per_rank

    # 2. sm75_moe_align_ep_tokens (including empty-rank edge case check!)
    max_padded = T * top_k + E_local * block_m
    sorted_ids = torch.empty(max_padded, device="cuda", dtype=torch.uint32)
    expert_ids = torch.empty(max_padded // block_m, device="cuda", dtype=torch.uint32)
    num_tokens_padded = torch.empty(1, device="cuda", dtype=torch.uint32)

    # Edge case: no local experts (expert_start beyond all topk_ids)
    assert lib.sm75_moe_align_ep_tokens(
        topk_ids.data_ptr(), sorted_ids.data_ptr(), expert_ids.data_ptr(), num_tokens_padded.data_ptr(),
        T, top_k, E_total, E_local, block_m, ctypes.c_void_p(stream),
    ) == 0
    torch.cuda.synchronize()
    assert int(num_tokens_padded.item()) == 0, f"Expected 0 padded tokens on empty rank, got {int(num_tokens_padded.item())}"

    # Real EP4 alignment
    assert lib.sm75_moe_align_ep_tokens(
        topk_ids.data_ptr(), sorted_ids.data_ptr(), expert_ids.data_ptr(), num_tokens_padded.data_ptr(),
        T, top_k, expert_start, E_local, block_m, ctypes.c_void_p(stream),
    ) == 0
    torch.cuda.synchronize()

    n_padded = int(num_tokens_padded.item())
    assert n_padded > 0 and (n_padded % block_m) == 0 and n_padded <= max_padded, n_padded

    # Verify align invariants against CPU reference
    flat_eids = topk_ids.reshape(-1).cpu().tolist()
    sids_cpu = sorted_ids[:n_padded].cpu().tolist()
    eids_cpu = expert_ids[: n_padded // block_m].cpu().tolist()
    expected_local_routes = [i for i, e in enumerate(flat_eids) if expert_start <= e < expert_start + E_local]
    seen_routes: list[int] = []
    sentinel = T * top_k
    for pos, rid in enumerate(sids_cpu):
        blk_e = eids_cpu[pos // block_m]
        if rid != sentinel:
            assert flat_eids[rid] == expert_start + blk_e, (pos, rid, flat_eids[rid], expert_start + blk_e)
            seen_routes.append(rid)
    assert sorted(seen_routes) == sorted(expected_local_routes), "sm75_moe_align_ep_tokens lost/duplicated routes!"

    # 3. Bind libhumming_sm75_aot.so
    hlib = ctypes.CDLL(str(humming_so))
    hlib.sm75_humming_registered_kernel_count.restype = ctypes.c_int32
    hlib.sm75_humming_repack_weight.argtypes = [ctypes.POINTER(Sm75HummingRepackArgs), ctypes.c_void_p]
    hlib.sm75_humming_repack_weight.restype = ctypes.c_int32
    hlib.sm75_humming_gemm.argtypes = [ctypes.POINTER(Sm75HummingGemmArgs), ctypes.c_void_p]
    hlib.sm75_humming_gemm.restype = ctypes.c_int32
    reg_cnt = int(hlib.sm75_humming_registered_kernel_count())
    assert reg_cnt >= 23, f"Expected >= 23 Humming AOT kernels, got {reg_cnt}"

    num_sms = torch.cuda.get_device_properties(0).multi_processor_count
    locks = torch.zeros(1024, device="cuda", dtype=torch.int32)
    active_local_set = {flat_eids[i] - expert_start for i in expected_local_routes}

    # 4. Stage 1 (w13): Load & repack 64 real NVFP4 experts (64+8 = 72 MiB peak!)
    #    Compute exact FP32 dequantized reference for active routes on the fly to keep VRAM < 180 MiB!
    w13_b = torch.empty((E_local, H // 16, (2 * inter) * 2), device="cuda", dtype=torch.int32)
    w13_bs = torch.empty((E_local, H // 16, 2 * inter), device="cuda", dtype=torch.float8_e4m3fn)
    w13_bs2 = torch.empty((E_local,), device="cuda", dtype=torch.float32)

    ref_w13_out = torch.zeros(T * top_k, 2 * inter, device="cuda", dtype=torch.float32)
    for le in range(E_local):
        eid = expert_start + le
        ep = f"{lp}layers.0.mlp.experts.{eid}"
        gw = loader.load_raw(f"{ep}.gate_proj.weight").cuda().contiguous()
        gs = loader.load_raw(f"{ep}.gate_proj.weight_scale").cuda().contiguous()
        gs2 = loader.load_raw(f"{ep}.gate_proj.weight_scale_2").cuda().float().reshape(1)
        uw = loader.load_raw(f"{ep}.up_proj.weight").cuda().contiguous()
        us = loader.load_raw(f"{ep}.up_proj.weight_scale").cuda().contiguous()
        us2 = loader.load_raw(f"{ep}.up_proj.weight_scale_2").cuda().float().reshape(1)

        s2_joint = torch.maximum(gs2, us2).clamp_min(1e-30)
        gs_adj = (gs.float() * (gs2 / s2_joint)).to(torch.float8_e4m3fn)
        us_adj = (us.float() * (us2 / s2_joint)).to(torch.float8_e4m3fn)
        w13_u8 = torch.cat([gw, uw], dim=0).contiguous()          # [1024, 1024]
        w13_sc = torch.cat([gs_adj, us_adj], dim=0).contiguous()  # [1024, 128]
        del gw, gs, gs2, uw, us, us2, gs_adj, us_adj

        rargs_w13 = Sm75HummingRepackArgs(
            src_weight=w13_u8.data_ptr(),
            dst_repacked=w13_b[le].data_ptr(),
            num_experts=1, shape_n=2 * inter, shape_k=H, weight_bits=4,
        )
        assert hlib.sm75_humming_repack_weight(ctypes.byref(rargs_w13), ctypes.c_void_p(stream)) == 0
        w13_bs[le].copy_(transform_nvfp4_scale_sm75(w13_sc))
        w13_bs2[le] = s2_joint[0]

        if le in active_local_set:
            w_ref = dequant_nvfp4_fp32(w13_u8, w13_sc, s2_joint)
            for rid in expected_local_routes:
                if flat_eids[rid] == eid:
                    ref_w13_out[rid] = x[rid // top_k].float() @ w_ref.T
            del w_ref
        del w13_u8, w13_sc, s2_joint
    torch.cuda.synchronize()

    # Run Humming SM75_HUMMING_MOE_INDEXED E=64 w13 (top_k=8)
    c_w13 = torch.zeros(T * top_k, 2 * inter, device="cuda", dtype=torch.float16)
    use_sk_w13 = 0
    gargs_w13 = Sm75HummingGemmArgs(
        a=x.data_ptr(), b=w13_b.data_ptr(), c=c_w13.data_ptr(),
        bs=w13_bs.data_ptr(), bs2=w13_bs2.data_ptr(),
        sorted_ids=sorted_ids.data_ptr(), expert_ids=expert_ids.data_ptr(),
        num_tokens_padded=num_tokens_padded.data_ptr(), expert_layout=0, routed_scale=0,
        locks=locks.data_ptr(),
        shape_m=T * top_k, shape_n=2 * inter, shape_k=H,
        num_experts=E_local, top_k=top_k, num_sms=num_sms,
        gemm_kind=1, weight_dtype=1, use_routed_scale=0, use_stream_k=0,
    )
    rc = hlib.sm75_humming_gemm(ctypes.byref(gargs_w13), ctypes.c_void_p(stream))
    if rc == -2:
        use_sk_w13 = 1
        locks.zero_()
        gargs_w13.use_stream_k = 1
        rc = hlib.sm75_humming_gemm(ctypes.byref(gargs_w13), ctypes.c_void_p(stream))
    assert rc == 0, f"Humming MoE E64 w13 failed rc={rc}"
    torch.cuda.synchronize()

    # Free w13 weights immediately BEFORE loading w2 to stay well under 180 MiB VRAM!
    del w13_b, w13_bs, w13_bs2
    free_gpu()

    local_idx_t = torch.tensor(expected_local_routes, device="cuda", dtype=torch.long)
    _, w13_rel = rel_err(c_w13[local_idx_t], ref_w13_out[local_idx_t])
    w13_cos = cosine_sim(c_w13[local_idx_t], ref_w13_out[local_idx_t])
    assert w13_rel < 2e-2 and w13_cos > 0.999, (w13_rel, w13_cos)

    # 5. sm75_silu_and_mul_fp16 on [T * top_k, 1024] -> [T * top_k, 512]
    act_mid = torch.empty(T * top_k, inter, device="cuda", dtype=torch.float16)
    assert lib.sm75_silu_and_mul_fp16(
        c_w13.data_ptr(), act_mid.data_ptr(), T * top_k, inter, ctypes.c_void_p(stream),
    ) == 0
    torch.cuda.synchronize()
    ref_mid = F.silu(ref_w13_out[:, :inter]) * ref_w13_out[:, inter:]
    del c_w13, ref_w13_out

    # 6. Stage 2 (w2): Load & repack 64 real NVFP4 down_proj experts (32+4 = 36 MiB!)
    w2_b = torch.empty((E_local, inter // 16, H * 2), device="cuda", dtype=torch.int32)
    w2_bs = torch.empty((E_local, inter // 16, H), device="cuda", dtype=torch.float8_e4m3fn)
    w2_bs2 = torch.empty((E_local,), device="cuda", dtype=torch.float32)

    flat_w = topk_weights.reshape(T * top_k).contiguous()
    ref_w2_out = torch.zeros(T * top_k, H, device="cuda", dtype=torch.float32)
    for le in range(E_local):
        eid = expert_start + le
        ep = f"{lp}layers.0.mlp.experts.{eid}"
        dw = loader.load_raw(f"{ep}.down_proj.weight").cuda().contiguous()
        ds = loader.load_raw(f"{ep}.down_proj.weight_scale").cuda().contiguous()
        ds2 = loader.load_raw(f"{ep}.down_proj.weight_scale_2").cuda().float().reshape(1)

        rargs_w2 = Sm75HummingRepackArgs(
            src_weight=dw.data_ptr(),
            dst_repacked=w2_b[le].data_ptr(),
            num_experts=1, shape_n=H, shape_k=inter, weight_bits=4,
        )
        assert hlib.sm75_humming_repack_weight(ctypes.byref(rargs_w2), ctypes.c_void_p(stream)) == 0
        w2_bs[le].copy_(transform_nvfp4_scale_sm75(ds))
        w2_bs2[le] = ds2[0]

        if le in active_local_set:
            w_ref = dequant_nvfp4_fp32(dw, ds, ds2)
            for rid in expected_local_routes:
                if flat_eids[rid] == eid:
                    ref_w2_out[rid] = (ref_mid[rid] @ w_ref.T) * flat_w[rid]
            del w_ref
        del dw, ds, ds2
    torch.cuda.synchronize()
    del ref_mid

    # Poison non-local rows with NaN so scatter_add proves it NEVER reads non-local rows!
    c_w2 = torch.full((T * top_k, H), float("nan"), device="cuda", dtype=torch.float16)
    locks.zero_()
    gargs_w2 = Sm75HummingGemmArgs(
        a=act_mid.data_ptr(), b=w2_b.data_ptr(), c=c_w2.data_ptr(),
        bs=w2_bs.data_ptr(), bs2=w2_bs2.data_ptr(),
        sorted_ids=sorted_ids.data_ptr(), expert_ids=expert_ids.data_ptr(),
        num_tokens_padded=num_tokens_padded.data_ptr(), expert_layout=0,
        routed_scale=flat_w.data_ptr(),
        locks=locks.data_ptr(),
        shape_m=T * top_k, shape_n=H, shape_k=inter,
        num_experts=E_local, top_k=1, num_sms=num_sms,
        gemm_kind=1, weight_dtype=1, use_routed_scale=1, use_stream_k=0,
    )
    rc2 = hlib.sm75_humming_gemm(ctypes.byref(gargs_w2), ctypes.c_void_p(stream))
    assert rc2 == 0, f"Humming MoE E64 w2 failed rc={rc2}"
    torch.cuda.synchronize()
    del w2_b, w2_bs, w2_bs2, act_mid

    _, w2_rel = rel_err(c_w2[local_idx_t], ref_w2_out[local_idx_t])
    w2_cos = cosine_sim(c_w2[local_idx_t], ref_w2_out[local_idx_t])
    assert w2_rel < 3e-2 and w2_cos > 0.999, (w2_rel, w2_cos)

    # 7. sm75_moe_scatter_add_shared_fp16 (with real shared_expert_gate if present + without shared)
    shared_out = (torch.randn(T, H, device="cuda", dtype=torch.float16) * 0.2).contiguous()
    sg_name = f"{lp}layers.0.mlp.shared_expert_gate.weight"
    if loader.has(sg_name):
        w_sg = loader.load_f16(sg_name)
        shared_gate_logit = F.linear(x, w_sg).reshape(T).contiguous()
        del w_sg
    else:
        shared_gate_logit = (torch.randn(T, device="cuda", dtype=torch.float16) * 0.5).contiguous()

    out_with_shared = torch.empty(T, H, device="cuda", dtype=torch.float16)
    assert lib.sm75_moe_scatter_add_shared_fp16(
        c_w2.data_ptr(), topk_ids.data_ptr(),
        shared_out.data_ptr(), shared_gate_logit.data_ptr(),
        out_with_shared.data_ptr(),
        T, top_k, H, expert_start, E_local, ctypes.c_void_p(stream),
    ) == 0
    out_no_shared = torch.empty(T, H, device="cuda", dtype=torch.float16)
    assert lib.sm75_moe_scatter_add_shared_fp16(
        c_w2.data_ptr(), topk_ids.data_ptr(),
        0, 0,
        out_no_shared.data_ptr(),
        T, top_k, H, expert_start, E_local, ctypes.c_void_p(stream),
    ) == 0
    torch.cuda.synchronize()

    assert torch.isfinite(out_with_shared).all(), "NaN leaked from non-local MoE rows!"
    assert torch.isfinite(out_no_shared).all(), "NaN leaked from non-local MoE rows (no-shared)!"

    ref_routed = torch.zeros(T, H, device="cuda", dtype=torch.float32)
    for t in range(T):
        for r in range(top_k):
            rid = t * top_k + r
            if expert_start <= flat_eids[rid] < expert_start + E_local:
                ref_routed[t] = ref_routed[t] + ref_w2_out[rid]
    ref_shared = ref_routed + torch.sigmoid(shared_gate_logit.float()).unsqueeze(-1) * shared_out.float()

    _, scat_no_sh_rel = rel_err(out_no_shared, ref_routed)
    _, scat_sh_rel = rel_err(out_with_shared, ref_shared)
    scat_cos = cosine_sim(out_with_shared, ref_shared)
    assert scat_no_sh_rel < 3e-2 and scat_sh_rel < 3e-2 and scat_cos > 0.999, (
        scat_no_sh_rel, scat_sh_rel, scat_cos
    )

    del x, topk_weights, topk_ids, sorted_ids, expert_ids, num_tokens_padded, locks
    del local_idx_t, flat_w, ref_w2_out, c_w2, shared_out, shared_gate_logit
    del out_with_shared, out_no_shared, ref_routed, ref_shared
    peak = free_gpu()
    return {
        "ep4_rank_tested": ep_rank,
        "expert_start": expert_start,
        "local_routes": local_routes,
        "num_tokens_padded": n_padded,
        "empty_rank_zero_padded": True,
        "w13_use_stream_k": bool(use_sk_w13),
        "w13_vs_fp32_rel_err": round(w13_rel, 6),
        "w13_vs_fp32_cos_sim": round(w13_cos, 6),
        "w2_routed_scale_vs_fp32_rel_err": round(w2_rel, 6),
        "w2_routed_scale_vs_fp32_cos_sim": round(w2_cos, 6),
        "scatter_add_no_shared_rel_err": round(scat_no_sh_rel, 6),
        "scatter_add_with_shared_rel_err": round(scat_sh_rel, 6),
        "scatter_add_cos_sim": round(scat_cos, 6),
        "non_local_nan_isolated": True,
        "peak_vram_mib_so_far": peak,
    }


# ---------------------------------------------------------------------------
# Test 6: Argmax With Value (vocab=62080 TP4 shard) + FP8 Block Dequant (128x128)
# ---------------------------------------------------------------------------
def test_6_argmax_with_val_and_fp8_dequant(
    qwen38_dir: Path | None,
    lib: ctypes.CDLL,
    stream: int,
) -> dict[str, Any]:
    torch.manual_seed(606)

    # 6a. sm75_argmax_with_val_fp16 (vocab=62080 = 248320 / 4, vocab_offset=124160)
    B, V, vocab_offset = 4, 62080, 124160
    logits = (torch.randn(B, V, device="cuda", dtype=torch.float16) * 2.0).contiguous()
    expected_local = [0, 31040, 62079, 1234]
    expected_vals = [18.5, 24.25, 31.0, 15.0]
    for b, (idx, val) in enumerate(zip(expected_local, expected_vals)):
        logits[b, idx] = torch.tensor(val, device="cuda", dtype=torch.float16)
    # Inject an exact tie on batch row 3 at a larger index -> smaller index (1234) MUST win!
    logits[3, 50000] = torch.tensor(expected_vals[3], device="cuda", dtype=torch.float16)

    out_ids = torch.empty(B, device="cuda", dtype=torch.int32)
    out_vals = torch.empty(B, device="cuda", dtype=torch.float32)
    assert lib.sm75_argmax_with_val_fp16(
        logits.data_ptr(), out_ids.data_ptr(), out_vals.data_ptr(),
        B, V, vocab_offset, ctypes.c_void_p(stream),
    ) == 0
    torch.cuda.synchronize()

    expected_global = [vocab_offset + idx for idx in expected_local]
    assert out_ids.tolist() == expected_global, (out_ids.tolist(), expected_global)
    assert out_vals.tolist() == expected_vals, (out_vals.tolist(), expected_vals)
    del logits, out_ids, out_vals

    # Also test scalar path (non-multiple-of-8 vocab=62083)
    logits_odd = (torch.randn(2, 62083, device="cuda", dtype=torch.float16)).contiguous()
    logits_odd[0, 62082] = torch.tensor(22.0, device="cuda", dtype=torch.float16)
    logits_odd[1, 7] = torch.tensor(19.5, device="cuda", dtype=torch.float16)
    odd_ids = torch.empty(2, device="cuda", dtype=torch.int32)
    odd_vals = torch.empty(2, device="cuda", dtype=torch.float32)
    assert lib.sm75_argmax_with_val_fp16(
        logits_odd.data_ptr(), odd_ids.data_ptr(), odd_vals.data_ptr(),
        2, 62083, 100, ctypes.c_void_p(stream),
    ) == 0
    torch.cuda.synchronize()
    assert odd_ids.tolist() == [62182, 107] and odd_vals.tolist() == [22.0, 19.5]
    del logits_odd, odd_ids, odd_vals

    # 6b. sm75_fp8_dequant_f16: Exhaustive all-254 finite E4M3FN bytes with 128x128 blocks (BF16 & FP32 scales)
    rows, cols, br, bc = 256, 256, 128, 128
    # All non-NaN E4M3FN byte values (exclude 0x7F and 0xFF)
    valid_bytes = [b for b in range(256) if (b & 0x7F) != 0x7F]
    pat = torch.tensor(valid_bytes, device="cuda", dtype=torch.uint8)
    idx_grid = torch.arange(rows * cols, device="cuda", dtype=torch.long) % len(valid_bytes)
    src_u8 = pat[idx_grid].reshape(rows, cols).contiguous()
    src_fp8 = src_u8.view(torch.float8_e4m3fn)

    scale_f32 = torch.tensor([[0.25, 1.5], [0.0625, 2.0]], device="cuda", dtype=torch.float32).contiguous()
    scale_bf16 = scale_f32.to(torch.bfloat16).contiguous()

    fp8_res: dict[str, Any] = {}
    for tag, sc_t, is_bf16 in [("fp32_scale", scale_f32, 0), ("bf16_scale", scale_bf16, 1)]:
        dst = torch.empty(rows, cols, device="cuda", dtype=torch.float16)
        assert lib.sm75_fp8_dequant_f16(
            src_u8.data_ptr(), sc_t.data_ptr(), is_bf16, dst.data_ptr(),
            rows, cols, br, bc, ctypes.c_void_p(stream),
        ) == 0
        torch.cuda.synchronize()

        sc_exp = sc_t.float().repeat_interleave(br, dim=0).repeat_interleave(bc, dim=1)
        ref = (src_fp8.float() * sc_exp).half()
        bit_exact = bool(torch.equal(dst.view(torch.uint16), ref.view(torch.uint16)))
        abs_e, rel_e = rel_err(dst, ref)
        assert bit_exact, (tag, abs_e, rel_e)
        fp8_res[tag] = {"bit_exact": bit_exact, "max_abs_err": abs_e}
        del dst, sc_exp, ref

    # Scalar unaligned shape check (130x131, block 128x128)
    src_odd = src_u8[:130, :131].contiguous()
    dst_odd = torch.empty(130, 131, device="cuda", dtype=torch.float16)
    assert lib.sm75_fp8_dequant_f16(
        src_odd.data_ptr(), scale_bf16.data_ptr(), 1, dst_odd.data_ptr(),
        130, 131, br, bc, ctypes.c_void_p(stream),
    ) == 0
    torch.cuda.synchronize()
    sc_exp_odd = scale_bf16.float().repeat_interleave(br, dim=0).repeat_interleave(bc, dim=1)[:130, :131]
    ref_odd = (src_odd.view(torch.float8_e4m3fn).float() * sc_exp_odd).half()
    assert torch.equal(dst_odd.view(torch.uint16), ref_odd.view(torch.uint16))
    fp8_res["unaligned_130x131_bit_exact"] = True
    del src_u8, src_fp8, pat, idx_grid, scale_f32, scale_bf16, src_odd, dst_odd, sc_exp_odd, ref_odd

    # Optional real Qwen3.8-27B-FP8 512x512 block dequant check
    if qwen38_dir is not None and qwen38_dir.is_dir():
        q38 = LazySafetensorsLoader(qwen38_dir)
        lp38 = q38.lm_prefix
        qkv_name = q38.resolve_optional(
            f"{lp38}layers.0.linear_attn.in_proj_qkv.weight",
            f"{lp38}layers.0.linear_attn.in_proj_qkvz.weight",
        )
        if qkv_name is not None:
            sinv_name = qkv_name.removesuffix(".weight") + ".weight_scale_inv"
            if q38.has(sinv_name):
                from safetensors import safe_open

                shard_w = q38.model_dir / q38.weight_map[qkv_name]
                shard_s = q38.model_dir / q38.weight_map[sinv_name]
                with safe_open(str(shard_w), framework="pt", device="cpu") as fw:
                    w_sl = fw.get_slice(qkv_name)[:512, :512].cuda().contiguous()
                with safe_open(str(shard_s), framework="pt", device="cpu") as fs:
                    s_sl = fs.get_slice(sinv_name)[:4, :4].cuda().contiguous()
                is_bf16 = 1 if s_sl.dtype == torch.bfloat16 else 0
                dst_real = torch.empty(512, 512, device="cuda", dtype=torch.float16)
                assert lib.sm75_fp8_dequant_f16(
                    w_sl.view(torch.uint8).data_ptr(), s_sl.data_ptr(), is_bf16, dst_real.data_ptr(),
                    512, 512, 128, 128, ctypes.c_void_p(stream),
                ) == 0
                torch.cuda.synchronize()
                ref_real = (
                    w_sl.float() * s_sl.float().repeat_interleave(128, dim=0).repeat_interleave(128, dim=1)
                ).half()
                real_exact = bool(torch.equal(dst_real.view(torch.uint16), ref_real.view(torch.uint16)))
                assert real_exact, "Real Qwen3.8 FP8 128x128 block dequant mismatch!"
                fp8_res["real_qwen38_512x512_bit_exact"] = real_exact
                fp8_res["real_qwen38_scale_dtype"] = str(s_sl.dtype)
                del w_sl, s_sl, dst_real, ref_real

    peak = free_gpu()
    return {
        "argmax_with_val_62080_exact": True,
        "argmax_with_val_tiebreak_exact": True,
        "argmax_with_val_scalar_odd_exact": True,
        "fp8_dequant_f16": fp8_res,
        "peak_vram_mib_so_far": peak,
    }


def resolve_first_existing(candidates: list[Path]) -> Path | None:
    for p in candidates:
        if p.exists():
            return p
    return None


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Phase 4 Live Tesla T10 GPU Parity Suite for all 14 Section 10 Qwen4/Qwen3.8 ops (< 180 MiB VRAM)."
    )
    p.add_argument("--qwen4-dir", type=Path, default=None, help="Path to RadixArk/Qwen4-35B-A3B-NVFP4")
    p.add_argument("--qwen38-dir", type=Path, default=None, help="Optional path to Qwen/Qwen3.8-27B-FP8")
    p.add_argument("--aot-so", type=Path, default=None, help="Path to libvllm_sm75_aot.so")
    p.add_argument("--humming-so", type=Path, default=None, help="Path to libhumming_sm75_aot.so")
    p.add_argument("--max-vram-mib", type=float, default=180.0, help="Hard peak PyTorch VRAM ceiling (default: 180 MiB)")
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

    lib = ctypes.CDLL(str(aot_so))
    bind_phase4_signatures(lib)
    assert lib.sm75_aot_abi_version() == 1
    assert lib.sm75_aot_verify_device(0) == 0

    stream = torch.cuda.current_stream().cuda_stream
    q4_loader = LazySafetensorsLoader(qwen4_dir)

    t1 = test_1_real_embed_and_hc_ops(q4_loader, lib, stream)
    t2 = test_2_real_layer1_ple_ops(q4_loader, lib, stream)
    t3 = test_3_gdn_split_l2norm_and_rmsnorm_gate(q4_loader, lib, stream)
    t4 = test_4_qsa_split_qgate_and_partial_rope(q4_loader, lib, stream)
    t5 = test_5_ep4_humming_moe_indexed(q4_loader, lib, humming_so, stream)
    t6 = test_6_argmax_with_val_and_fp8_dequant(qwen38_dir, lib, stream)

    peak_vram_mib = free_gpu()
    assert peak_vram_mib < args.max_vram_mib, (
        f"Peak PyTorch VRAM {peak_vram_mib} MiB exceeded ceiling {args.max_vram_mib} MiB!"
    )

    report = {
        "suite": "phase4_qwen4_ops_parity",
        "passed": True,
        "device": torch.cuda.get_device_name(0),
        "aot_so": str(aot_so),
        "humming_so": str(humming_so),
        "qwen4_dir": str(qwen4_dir),
        "qwen38_dir": str(qwen38_dir) if qwen38_dir else None,
        "peak_pytorch_vram_mib": peak_vram_mib,
        "max_vram_ceiling_mib": args.max_vram_mib,
        "test1_real_embed_and_hc_ops": t1,
        "test2_real_layer1_ple_ops": t2,
        "test3_gdn_split_l2norm_and_rmsnorm_gate": t3,
        "test4_qsa_split_qgate_and_partial_rope": t4,
        "test5_ep4_humming_moe_indexed": t5,
        "test6_argmax_with_val_and_fp8_dequant": t6,
    }
    text = json.dumps(report, indent=2)
    if args.json_report is not None:
        args.json_report.parent.mkdir(parents=True, exist_ok=True)
        args.json_report.write_text(text + "\n", encoding="utf-8", newline="\n")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
