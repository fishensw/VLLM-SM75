#!/usr/bin/env python3
"""Wave R1-B.2 Turbo Live Tesla T10 GPU Numerical Parity & Microbenchmark Suite
for SM75 native INT8 Group128, §11q fused HC, and upgraded DFlash2/TopK kernels.

Covers:
  - Legacy Contract C-R1B 8 C-ABI symbols:
      sm75_humming_gemm_int8_group128 (+ sm75_humming_int8_registered_kernel_count)
      sm75_int8_gemv_w8a8_group128
      sm75_int8_gemv_w8a16_group128
      sm75_quantize_dynamic_group128_fp16_to_int8
      sm75_rmsnorm_to_int8_g128
      sm75_hc_mix_to_int8_g128
      sm75_silu_mul_to_int8_g128
      sm75_int8_repack_flat_weight
  - Section A: 5-tier Qwen4 shapes GEMV W8A16 & W8A8 parity + latency_us + effective_bw_gbps.
  - Section B: Humming m8n8k16 Stream-K (use_stream_k=1 vs 0 vs __dp4a GEMV) with 1 MiB locks.
  - Section C: §11q 4 new fused HC kernels + FP16 reference cross-checks & 2-kernel latency:
      sm75_hc_down_inj_gemv_w8a16 + sm75_hc_up_gate_mix_gemv_w8a16
      sm75_hc_combine_norm_to_int8_g128 (vs sm75_hc_combine_norm_fp16 + dynamic quant)
      sm75_hc_silu_div_to_int8_g128 (vs sm75_hc_silu_div_fp16 + dynamic quant)
  - Section D: Upgraded DFlash2 SWA & Top-K Vocab:
      sm75_dflash2_swa_attn_scaled_fp16 (window=2048, kv_len=16/512/131072, q_len=8, causal=0/1)
      sm75_topk_vocab_fp16 (vocab=62080, M=1/7/8, K=1/4/8, bit-exact tie-break + latency)

Usage (on 4x Tesla T10 acceptance host):
  python3 rt/tests/test_r1b_int8_parity.py /work [--humming-so PATH] [--skip-bench]
"""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
from pathlib import Path

import torch
import torch.nn.functional as F

GROUP_SIZE = 128
PACK_K = 16
ONE_MIB_I32 = (1024 * 1024) // 4


class Sm75HummingInt8GemmArgs(ctypes.Structure):
    """Mirrors `Sm75HummingInt8GemmArgs` from `sm75_aot.h` §11p.

    Note: C field `as` is named `as_` in Python because `as` is a keyword.
    """

    _fields_ = [
        ("a", ctypes.c_void_p),                 # const int8_t* [M, K]
        ("as_", ctypes.c_void_p),               # const float*  [M, K/128]
        ("b", ctypes.c_void_p),                 # const int8_t* [E?, K/16, N, 16]
        ("c", ctypes.c_void_p),                 # void*         FP16 [M, N]
        ("bs", ctypes.c_void_p),                # const float*  [E?, K/128, N] (8x8 permuted)
        ("sorted_ids", ctypes.c_void_p),        # const uint32_t*
        ("expert_ids", ctypes.c_void_p),        # const uint32_t*
        ("num_tokens_padded", ctypes.c_void_p), # const uint32_t*
        ("expert_layout", ctypes.c_void_p),     # const uint32_t*
        ("routed_scale", ctypes.c_void_p),      # const void*
        ("locks", ctypes.c_void_p),             # int32_t*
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


def bind_signatures(lib: ctypes.CDLL, hlib: ctypes.CDLL) -> None:
    # Humming INT8 AOT dispatch
    hlib.sm75_humming_gemm_int8_group128.argtypes = [
        ctypes.POINTER(Sm75HummingInt8GemmArgs),
        ctypes.c_void_p,
    ]
    hlib.sm75_humming_gemm_int8_group128.restype = ctypes.c_int32

    hlib.sm75_humming_int8_registered_kernel_count.argtypes = []
    hlib.sm75_humming_int8_registered_kernel_count.restype = ctypes.c_int32

    # §11p INT8 GEMV & fused quantize ops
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

    lib.sm75_quantize_dynamic_group128_fp16_to_int8.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int32, ctypes.c_int32,
        ctypes.c_void_p,
    ]
    lib.sm75_quantize_dynamic_group128_fp16_to_int8.restype = ctypes.c_int32

    lib.sm75_rmsnorm_to_int8_g128.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int32, ctypes.c_int32,
        ctypes.c_float, ctypes.c_int32,
        ctypes.c_void_p,
    ]
    lib.sm75_rmsnorm_to_int8_g128.restype = ctypes.c_int32

    lib.sm75_hc_mix_to_int8_g128.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_float, ctypes.c_int32,
        ctypes.c_void_p,
    ]
    lib.sm75_hc_mix_to_int8_g128.restype = ctypes.c_int32

    lib.sm75_silu_mul_to_int8_g128.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int32, ctypes.c_int32,
        ctypes.c_void_p,
    ]
    lib.sm75_silu_mul_to_int8_g128.restype = ctypes.c_int32

    lib.sm75_int8_repack_flat_weight.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_void_p,
    ]
    lib.sm75_int8_repack_flat_weight.restype = ctypes.c_int32

    # §11q 4 fused HC kernels + §10b FP16 references
    lib.sm75_hc_down_inj_gemv_w8a16.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32,
        ctypes.c_void_p,
    ]
    lib.sm75_hc_down_inj_gemv_w8a16.restype = ctypes.c_int32

    lib.sm75_hc_up_gate_mix_gemv_w8a16.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32,
        ctypes.c_void_p,
    ]
    lib.sm75_hc_up_gate_mix_gemv_w8a16.restype = ctypes.c_int32

    lib.sm75_hc_combine_norm_to_int8_g128.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_float,
        ctypes.c_void_p,
    ]
    lib.sm75_hc_combine_norm_to_int8_g128.restype = ctypes.c_int32

    lib.sm75_hc_silu_div_to_int8_g128.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_void_p,
    ]
    lib.sm75_hc_silu_div_to_int8_g128.restype = ctypes.c_int32

    lib.sm75_hc_combine_norm_fp16.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int64, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_float,
        ctypes.c_void_p,
    ]
    lib.sm75_hc_combine_norm_fp16.restype = ctypes.c_int32

    lib.sm75_hc_silu_div_fp16.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int64, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_void_p,
    ]
    lib.sm75_hc_silu_div_fp16.restype = ctypes.c_int32

    # Upgraded DFlash2 SWA & Top-K Vocab (exact sm75_aot.h §11n / §11g)
    lib.sm75_dflash2_swa_attn_scaled_fp16.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_float, ctypes.c_float,
        ctypes.c_void_p,
    ]
    lib.sm75_dflash2_swa_attn_scaled_fp16.restype = ctypes.c_int32

    lib.sm75_topk_vocab_fp16.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_void_p,
    ]
    lib.sm75_topk_vocab_fp16.restype = ctypes.c_int32


def compute_metrics(got: torch.Tensor, ref: torch.Tensor) -> dict[str, float]:
    g = got.detach().float().reshape(-1)
    r = ref.detach().float().reshape(-1)
    err = g - r
    sig_pow = float(torch.sum(r.double() * r.double()).item())
    noise_pow = float(torch.sum(err.double() * err.double()).item())
    if sig_pow == 0.0 or noise_pow == 0.0:
        sqnr = float("inf")
    else:
        sqnr = 10.0 * math.log10(sig_pow / noise_pow)
    denom = float(torch.norm(g.double()).item() * torch.norm(r.double()).item())
    if denom == 0.0:
        cos = 1.0 if torch.equal(g, r) else 0.0
    else:
        cos = float(torch.dot(g.double(), r.double()).item() / denom)
    max_abs = float(err.abs().max().item())
    return {"cos": cos, "sqnr_db": sqnr, "max_abs_err": max_abs}


def assert_parity(
    name: str,
    got: torch.Tensor,
    ref: torch.Tensor,
    min_cos: float = 0.999,
    min_sqnr: float = 35.0,
) -> dict[str, float]:
    m = compute_metrics(got, ref)
    assert m["cos"] >= min_cos, f"{name} cosine {m['cos']:.6f} < {min_cos} ({m})"
    assert m["sqnr_db"] >= min_sqnr, f"{name} SQNR {m['sqnr_db']:.2f} dB < {min_sqnr} dB ({m})"
    return m


def quantize_g128_ref(x_f32: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric group-128 reference matching Contract C-R1B verbatim."""
    orig_shape = x_f32.shape
    k = orig_shape[-1]
    assert k % GROUP_SIZE == 0
    xg = x_f32.reshape(*orig_shape[:-1], k // GROUP_SIZE, GROUP_SIZE)
    amax = xg.abs().amax(dim=-1, keepdim=True)
    scale = torch.where(amax > 0.0, amax / 127.0, torch.ones_like(amax))
    q = torch.where(
        amax > 0.0,
        torch.round(xg / scale).clamp(-127.0, 127.0),
        torch.zeros_like(xg),
    ).to(torch.int8)
    return q.reshape(orig_shape).contiguous(), scale.squeeze(-1).to(torch.float32).contiguous()


def dequant_g128(q: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    shape = q.shape
    k = shape[-1]
    qg = q.float().reshape(*shape[:-1], k // GROUP_SIZE, GROUP_SIZE)
    return (qg * s.float().unsqueeze(-1)).reshape(shape)


def permute_bs_humming(bs_kn: torch.Tensor) -> torch.Tensor:
    """Apply involutive 8x8 block transpose inside every 64-channel tile of `[K/128, N]`."""
    _, n = bs_kn.shape
    assert n % 64 == 0
    idx = torch.arange(n, device=bs_kn.device, dtype=torch.long)
    perm = (idx & ~63) | ((idx & 7) << 3) | ((idx >> 3) & 7)
    out = torch.empty_like(bs_kn)
    out[:, perm] = bs_kn
    return out.contiguous()


def repack_flat_ref(w_enk: torch.Tensor) -> torch.Tensor:
    """Reference `[E, N, K]` -> `[E, K/16, N, 16]` Humming flat INT8 layout."""
    e, n, k = w_enk.shape
    assert k % PACK_K == 0
    return w_enk.reshape(e, n, k // PACK_K, PACK_K).permute(0, 2, 1, 3).contiguous()


def matmul_deq_chunked(
    a_f32: torch.Tensor, w_q_row: torch.Tensor, w_s_nk: torch.Tensor, chunk_n: int = 4096,
) -> torch.Tensor:
    """Memory-frugal FP32 reference `a_f32 @ dequant(w_q_row, w_s_nk).T` for huge N (e.g. lm_head)."""
    m, k = a_f32.shape
    n = w_q_row.shape[0]
    out = torch.empty((m, n), device=a_f32.device, dtype=torch.float32)
    for n0 in range(0, n, chunk_n):
        n1 = min(n0 + chunk_n, n)
        w_chunk = dequant_g128(w_q_row[n0:n1], w_s_nk[n0:n1])
        out[:, n0:n1] = torch.matmul(a_f32, w_chunk.T)
    return out


def bench_event_ms(fn, warmup: int = 5, iters: int = 30) -> float:
    for _ in range(warmup):
        rc = fn()
        if rc is not None:
            assert rc == 0, f"benchmark kernel failed during warmup with rc={rc}"
    torch.cuda.synchronize()
    ev_start = torch.cuda.Event(enable_timing=True)
    ev_end = torch.cuda.Event(enable_timing=True)
    ev_start.record()
    for _ in range(iters):
        fn()
    ev_end.record()
    torch.cuda.synchronize()
    return float(ev_start.elapsed_time(ev_end)) / float(iters)


def sanitize_for_json(obj):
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


def prepare_single_weight(
    lib: ctypes.CDLL,
    n: int,
    k: int,
    stream: int,
    seed: int = 303,
    keep_fp32: bool = True,
):
    """Quantize once and emit a single `b_flat` + `bs_plain` + `bs_humming`."""
    torch.manual_seed(seed)
    std = 1.0 / math.sqrt(k)
    if keep_fp32:
        w_f32 = torch.randn(n, k, device="cuda", dtype=torch.float32) * std
        w_q_row, w_s_nk = quantize_g128_ref(w_f32)
        w_deq = dequant_g128(w_q_row, w_s_nk)
    else:
        w_f32 = None
        w_deq = None
        w_q_row = torch.empty((n, k), device="cuda", dtype=torch.int8)
        w_s_nk = torch.empty((n, k // GROUP_SIZE), device="cuda", dtype=torch.float32)
        chunk = 4096
        for n0 in range(0, n, chunk):
            n1 = min(n0 + chunk, n)
            wc = torch.randn(n1 - n0, k, device="cuda", dtype=torch.float32) * std
            qc, sc = quantize_g128_ref(wc)
            w_q_row[n0:n1].copy_(qc)
            w_s_nk[n0:n1].copy_(sc)
            del wc, qc, sc

    b_flat = torch.empty((k // PACK_K, n, PACK_K), device="cuda", dtype=torch.int8)
    rc = lib.sm75_int8_repack_flat_weight(
        w_q_row.data_ptr(), b_flat.data_ptr(), 1, n, k, ctypes.c_void_p(stream),
    )
    assert rc == 0, f"repack failed rc={rc}"
    bs_plain = w_s_nk.transpose(0, 1).contiguous()
    bs_humming = permute_bs_humming(bs_plain)
    torch.cuda.synchronize()
    return w_f32, w_deq, w_q_row, w_s_nk, b_flat, bs_plain, bs_humming


def _effective_bw_stats(ms: float, n: int, k: int, m: int) -> dict[str, float]:
    """Effective bytes per Contract R1-B.2: N*K + (K/128)*N*4 + M*K*2 + M*N*2."""
    eff_bytes = n * k + (k // GROUP_SIZE) * n * 4 + m * k * 2 + m * n * 2
    s = ms * 1e-3
    bw_gbps = (eff_bytes / s) / 1e9 if s > 0.0 else 0.0
    tflops = ((2.0 * m * n * k) / s) / 1e12 if s > 0.0 else 0.0
    return {
        "latency_us": round(ms * 1000.0, 2),
        "effective_bw_gbps": round(bw_gbps, 2),
        "tflops": round(tflops, 2),
    }


def test_int8_repack_flat_weight(lib: ctypes.CDLL, stream: int) -> dict:
    torch.manual_seed(101)
    results = {}
    for label, e, n, k in [("dense", 1, 4096, 2048), ("moe", 4, 512, 2048)]:
        src = torch.randint(-127, 128, (e, n, k), device="cuda", dtype=torch.int8).contiguous()
        dst = torch.empty((e, k // PACK_K, n, PACK_K), device="cuda", dtype=torch.int8)
        rc = lib.sm75_int8_repack_flat_weight(
            src.data_ptr(), dst.data_ptr(), e, n, k, ctypes.c_void_p(stream),
        )
        assert rc == 0, f"sm75_int8_repack_flat_weight({label}) rc={rc}"
        torch.cuda.synchronize()
        ref = repack_flat_ref(src)
        exact = bool(torch.equal(dst, ref))
        assert exact, f"repack flat mismatch for {label}"
        results[label] = {"bit_exact": exact}
    return results


def test_fused_quant_kernels(lib: ctypes.CDLL, stream: int) -> dict:
    torch.manual_seed(202)
    report: dict = {}

    # 1. Dynamic FP16 -> INT8 Group128 (incl. an explicit all-zero group).
    quant_cases = {}
    for m, k in [(1, 2048), (8, 2048), (37, 2048)]:
        x = (torch.randn(m, k, device="cuda", dtype=torch.float16) * 0.4).contiguous()
        if m == 8:
            x[3, 256:384] = 0.0
        q_out = torch.empty(m, k, device="cuda", dtype=torch.int8)
        s_out = torch.empty(m, k // GROUP_SIZE, device="cuda", dtype=torch.float32)
        rc = lib.sm75_quantize_dynamic_group128_fp16_to_int8(
            x.data_ptr(), q_out.data_ptr(), s_out.data_ptr(), m, k, ctypes.c_void_p(stream),
        )
        assert rc == 0, f"sm75_quantize_dynamic_group128_fp16_to_int8(M={m}) rc={rc}"
        torch.cuda.synchronize()

        q_ref, s_ref = quantize_g128_ref(x.float())
        deq_got = dequant_g128(q_out, s_out)
        met = assert_parity(f"quant_dyn_M{m}", deq_got, x.float())
        if m == 8:
            assert float(s_out[3, 2].item()) == 1.0, f"zero group scale must be 1.0, got {s_out[3, 2].item()}"
            assert bool((q_out[3, 256:384] == 0).all().item())
        s_err = float((s_out - s_ref).abs().max().item())
        q_diff = int((q_out.int() - q_ref.int()).abs().max().item())
        assert s_err < 1e-5 and q_diff <= 1, (m, s_err, q_diff)
        quant_cases[f"M={m}_K={k}"] = {**met, "scale_max_err": s_err, "q_max_diff": q_diff}
    report["quantize_dynamic_g128"] = quant_cases

    # 2. RMSNorm -> INT8 Group128 (both add_unit_offset=0/1, incl. K=8192 twopass).
    rms_cases = {}
    eps = 1e-6
    for add_unit in (0, 1):
        for m, k in [(1, 2048), (8, 2048), (16, 2048), (4, 8192)]:
            x = (torch.randn(m, k, device="cuda", dtype=torch.float16) * 0.5).contiguous()
            w = (torch.randn(k, device="cuda", dtype=torch.float16) * 0.2).contiguous()
            q_out = torch.empty(m, k, device="cuda", dtype=torch.int8)
            s_out = torch.empty(m, k // GROUP_SIZE, device="cuda", dtype=torch.float32)
            rc = lib.sm75_rmsnorm_to_int8_g128(
                x.data_ptr(), w.data_ptr(), q_out.data_ptr(), s_out.data_ptr(),
                m, k, eps, add_unit, ctypes.c_void_p(stream),
            )
            assert rc == 0, f"sm75_rmsnorm_to_int8_g128(unit={add_unit},M={m},K={k}) rc={rc}"
            torch.cuda.synchronize()
            xf = x.float()
            wf = (1.0 + w.float()) if add_unit else w.float()
            ref = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * wf
            met = assert_parity(f"rmsnorm_int8_u{add_unit}_M{m}_K{k}", dequant_g128(q_out, s_out), ref)
            rms_cases[f"unit={add_unit}_M={m}_K={k}"] = met
    report["rmsnorm_to_int8_g128"] = rms_cases

    # 3. HC Pre-Mix (+ optional beta_pre + optional RMSNorm) -> INT8 Group128.
    hc_cases = {}
    hc_count = 4
    hc_configs = [
        (8, 2048, False, 0, True),
        (8, 2048, False, 1, True),
        (8, 2048, True, 0, True),
        (8, 2048, True, 1, True),
        (4, 8192, True, 1, True),
        (8, 2048, True, 0, False),
    ]
    for m, k, use_beta, add_unit, use_norm in hc_configs:
        streams = (torch.randn(m, hc_count, k, device="cuda", dtype=torch.float16) * 0.4).contiguous()
        alpha = torch.softmax(torch.randn(m, hc_count, device="cuda", dtype=torch.float32), dim=-1).contiguous()
        beta = (torch.rand(m, device="cuda", dtype=torch.float32) * 0.5 + 0.75).contiguous() if use_beta else None
        w = (torch.randn(k, device="cuda", dtype=torch.float16) * 0.2 + (0.0 if add_unit else 1.0)).contiguous() if use_norm else None
        q_out = torch.empty(m, k, device="cuda", dtype=torch.int8)
        s_out = torch.empty(m, k // GROUP_SIZE, device="cuda", dtype=torch.float32)
        rc = lib.sm75_hc_mix_to_int8_g128(
            streams.data_ptr(), alpha.data_ptr(),
            beta.data_ptr() if beta is not None else 0,
            w.data_ptr() if w is not None else 0,
            q_out.data_ptr(), s_out.data_ptr(),
            m, k, hc_count, eps, add_unit, ctypes.c_void_p(stream),
        )
        assert rc == 0, f"sm75_hc_mix_to_int8_g128(M={m},K={k},beta={use_beta},unit={add_unit},norm={use_norm}) rc={rc}"
        torch.cuda.synchronize()
        mixed = torch.einsum("mc,mck->mk", alpha, streams.float())
        if beta is not None:
            mixed = mixed * beta.unsqueeze(-1)
        if w is not None:
            wf = (1.0 + w.float()) if add_unit else w.float()
            ref = mixed * torch.rsqrt(mixed.pow(2).mean(dim=-1, keepdim=True) + eps) * wf
        else:
            ref = mixed
        tag = f"M={m}_K={k}_beta={int(use_beta)}_unit={add_unit}_norm={int(use_norm)}"
        met = assert_parity(f"hc_mix_int8_{tag}", dequant_g128(q_out, s_out), ref)
        hc_cases[tag] = met
    report["hc_mix_to_int8_g128"] = hc_cases

    # 4. SiLU*Mul -> INT8 Group128.
    silu_cases = {}
    for m, inter in [(1, 512), (8, 512), (33, 2048)]:
        gu = (torch.randn(m, 2 * inter, device="cuda", dtype=torch.float16) * 0.5).contiguous()
        q_out = torch.empty(m, inter, device="cuda", dtype=torch.int8)
        s_out = torch.empty(m, inter // GROUP_SIZE, device="cuda", dtype=torch.float32)
        rc = lib.sm75_silu_mul_to_int8_g128(
            gu.data_ptr(), q_out.data_ptr(), s_out.data_ptr(),
            m, inter, ctypes.c_void_p(stream),
        )
        assert rc == 0, f"sm75_silu_mul_to_int8_g128(M={m},inter={inter}) rc={rc}"
        torch.cuda.synchronize()
        ref = F.silu(gu[:, :inter].float()) * gu[:, inter:].float()
        met = assert_parity(f"silu_mul_int8_M{m}_I{inter}", dequant_g128(q_out, s_out), ref)
        silu_cases[f"M={m}_I={inter}"] = met
    report["silu_mul_to_int8_g128"] = silu_cases

    return report


def test_single_weight_three_kernel_consistency(
    lib: ctypes.CDLL, hlib: ctypes.CDLL, stream: int,
) -> dict:
    n, k = 4096, 2048
    sm_count = torch.cuda.get_device_properties(0).multi_processor_count
    w_f32, w_deq, _, _, b_flat, bs_plain, bs_humming = prepare_single_weight(
        lib, n, k, stream, seed=303, keep_fp32=True,
    )
    locks = torch.zeros(ONE_MIB_I32, device="cuda", dtype=torch.int32)
    reg_count = int(hlib.sm75_humming_int8_registered_kernel_count())

    cases = {}
    for m in (1, 4, 8, 512):
        torch.manual_seed(400 + m)
        a_fp16 = (torch.randn(m, k, device="cuda", dtype=torch.float16) * 0.4).contiguous()
        a_i8 = torch.empty(m, k, device="cuda", dtype=torch.int8)
        a_s = torch.empty(m, k // GROUP_SIZE, device="cuda", dtype=torch.float32)
        assert lib.sm75_quantize_dynamic_group128_fp16_to_int8(
            a_fp16.data_ptr(), a_i8.data_ptr(), a_s.data_ptr(), m, k, ctypes.c_void_p(stream),
        ) == 0

        c_hum = torch.empty(m, n, device="cuda", dtype=torch.float16)
        c_w8a8 = torch.empty(m, n, device="cuda", dtype=torch.float16)
        c_w8a8_plain = torch.empty(m, n, device="cuda", dtype=torch.float16)
        c_w8a16 = torch.empty(m, n, device="cuda", dtype=torch.float16)
        c_w8a16_plain = torch.empty(m, n, device="cuda", dtype=torch.float16)

        locks.zero_()
        hargs = Sm75HummingInt8GemmArgs(
            a=a_i8.data_ptr(), as_=a_s.data_ptr(),
            b=b_flat.data_ptr(), c=c_hum.data_ptr(), bs=bs_humming.data_ptr(),
            sorted_ids=0, expert_ids=0, num_tokens_padded=0,
            expert_layout=0, routed_scale=0, locks=locks.data_ptr(),
            shape_m=m, shape_n=n, shape_k=k,
            num_experts=0, top_k=1, num_sms=sm_count,
            gemm_kind=0, use_routed_scale=0, use_stream_k=0, preferred_block_m=0,
        )
        rc_h = hlib.sm75_humming_gemm_int8_group128(ctypes.byref(hargs), ctypes.c_void_p(stream))
        assert rc_h == 0, f"sm75_humming_gemm_int8_group128(M={m}) rc={rc_h}"

        assert lib.sm75_int8_gemv_w8a8_group128(
            a_i8.data_ptr(), a_s.data_ptr(), b_flat.data_ptr(), bs_humming.data_ptr(),
            c_w8a8.data_ptr(), m, n, k, 1, ctypes.c_void_p(stream),
        ) == 0
        assert lib.sm75_int8_gemv_w8a8_group128(
            a_i8.data_ptr(), a_s.data_ptr(), b_flat.data_ptr(), bs_plain.data_ptr(),
            c_w8a8_plain.data_ptr(), m, n, k, 0, ctypes.c_void_p(stream),
        ) == 0
        assert lib.sm75_int8_gemv_w8a16_group128(
            a_fp16.data_ptr(), b_flat.data_ptr(), bs_humming.data_ptr(),
            c_w8a16.data_ptr(), m, n, k, 1, ctypes.c_void_p(stream),
        ) == 0
        assert lib.sm75_int8_gemv_w8a16_group128(
            a_fp16.data_ptr(), b_flat.data_ptr(), bs_plain.data_ptr(),
            c_w8a16_plain.data_ptr(), m, n, k, 0, ctypes.c_void_p(stream),
        ) == 0
        torch.cuda.synchronize()

        ref_fp32 = torch.matmul(a_fp16.float(), w_f32.T)
        ref_w8a8 = torch.matmul(dequant_g128(a_i8, a_s), w_deq.T)

        m_hum_ref = assert_parity(f"humming_vs_fp32_M{m}", c_hum, ref_fp32)
        m_w8a8_ref = assert_parity(f"gemv_w8a8_vs_fp32_M{m}", c_w8a8, ref_fp32)
        m_w8a16_ref = assert_parity(f"gemv_w8a16_vs_fp32_M{m}", c_w8a16, ref_fp32)
        m_hum_vs_w8a8 = assert_parity(f"humming_vs_gemv_w8a8_M{m}", c_hum, c_w8a8, min_cos=0.9999, min_sqnr=45.0)
        m_w8a8_vs_w8a16 = assert_parity(f"gemv_w8a8_vs_w8a16_M{m}", c_w8a8, c_w8a16)
        m_hum_vs_w8a16 = assert_parity(f"humming_vs_gemv_w8a16_M{m}", c_hum, c_w8a16)
        m_hum_vs_deq = assert_parity(f"humming_vs_w8a8_deq_M{m}", c_hum, ref_w8a8, min_cos=0.9999, min_sqnr=45.0)

        w8a8_perm_diff = float((c_w8a8.float() - c_w8a8_plain.float()).abs().max().item())
        w8a16_perm_diff = float((c_w8a16.float() - c_w8a16_plain.float()).abs().max().item())
        assert w8a8_perm_diff == 0.0, f"W8A8 bs perm mismatch: {w8a8_perm_diff}"
        assert w8a16_perm_diff == 0.0, f"W8A16 bs perm mismatch: {w8a16_perm_diff}"

        cases[f"M={m}"] = {
            "humming_vs_fp32": m_hum_ref,
            "gemv_w8a8_vs_fp32": m_w8a8_ref,
            "gemv_w8a16_vs_fp32": m_w8a16_ref,
            "humming_vs_gemv_w8a8": m_hum_vs_w8a8,
            "gemv_w8a8_vs_gemv_w8a16": m_w8a8_vs_w8a16,
            "humming_vs_gemv_w8a16": m_hum_vs_w8a16,
            "humming_vs_w8a8_deq": m_hum_vs_deq,
            "bs_perm_bit_exact": True,
        }

    del b_flat, bs_plain, bs_humming, w_f32, w_deq, locks
    torch.cuda.empty_cache()
    return {"registered_int8_kernels": reg_count, "shape": [n, k], "cases": cases}


def test_section_a_gemv_sweep(lib: ctypes.CDLL, stream: int, skip_bench: bool) -> dict:
    """Section A: 5-tier Qwen4 shapes W8A16 & W8A8 parity + bandwidth/latency sweep."""
    cs = ctypes.c_void_p(stream)
    shapes = [
        ("shared_w13_or_hc_down_2k", 256, 2048),
        ("hc_w_down", 256, 8192),
        ("qsa_qkv", 2560, 2048),
        ("gdn_qkvz", 3072, 2048),
        ("dense_4k", 4096, 2048),
        ("hc_w_up", 8192, 256),
        ("lm_head", 62080, 2048),
    ]
    report: dict = {}

    for idx, (label, n, k) in enumerate(shapes):
        is_huge = n > 16384
        _, w_deq, w_q_row, w_s_nk, b_flat, _, bs_hum = prepare_single_weight(
            lib, n, k, stream, seed=700 + idx, keep_fp32=not is_huge,
        )
        shape_res: dict = {"n": n, "k": k, "cases": {}}
        for m in (1, 4, 8):
            torch.manual_seed(800 + idx * 10 + m)
            a_fp16 = (torch.randn(m, k, device="cuda", dtype=torch.float16) * 0.4).contiguous()
            a_i8 = torch.empty(m, k, device="cuda", dtype=torch.int8)
            a_s = torch.empty(m, k // GROUP_SIZE, device="cuda", dtype=torch.float32)
            assert lib.sm75_quantize_dynamic_group128_fp16_to_int8(
                a_fp16.data_ptr(), a_i8.data_ptr(), a_s.data_ptr(), m, k, cs,
            ) == 0
            c_w8a16 = torch.empty(m, n, device="cuda", dtype=torch.float16)
            c_w8a8 = torch.empty(m, n, device="cuda", dtype=torch.float16)

            rc_16 = lib.sm75_int8_gemv_w8a16_group128(
                a_fp16.data_ptr(), b_flat.data_ptr(), bs_hum.data_ptr(),
                c_w8a16.data_ptr(), m, n, k, 1, cs,
            )
            assert rc_16 == 0, f"W8A16 {label} N={n} K={k} M={m} rc={rc_16}"

            rc_8 = lib.sm75_int8_gemv_w8a8_group128(
                a_i8.data_ptr(), a_s.data_ptr(), b_flat.data_ptr(), bs_hum.data_ptr(),
                c_w8a8.data_ptr(), m, n, k, 1, cs,
            )
            assert rc_8 == 0, f"W8A8 {label} N={n} K={k} M={m} rc={rc_8}"
            torch.cuda.synchronize()

            if is_huge:
                ref_w8a16 = matmul_deq_chunked(a_fp16.float(), w_q_row, w_s_nk)
                ref_w8a8 = matmul_deq_chunked(dequant_g128(a_i8, a_s), w_q_row, w_s_nk)
            else:
                ref_w8a16 = torch.matmul(a_fp16.float(), w_deq.T)
                ref_w8a8 = torch.matmul(dequant_g128(a_i8, a_s), w_deq.T)

            m_16 = assert_parity(
                f"secA_w8a16_{label}_M{m}", c_w8a16, ref_w8a16, min_cos=0.99999, min_sqnr=45.0,
            )
            m_8_deq = assert_parity(
                f"secA_w8a8_vs_deq_{label}_M{m}", c_w8a8, ref_w8a8, min_cos=0.9995, min_sqnr=35.0,
            )
            m_8_a16 = assert_parity(
                f"secA_w8a8_vs_w8a16_{label}_M{m}", c_w8a8, ref_w8a16, min_cos=0.9995, min_sqnr=35.0,
            )

            entry: dict = {
                "w8a16_cos": m_16["cos"],
                "w8a16_sqnr_db": m_16["sqnr_db"],
                "w8a8_vs_deq_cos": m_8_deq["cos"],
                "w8a8_vs_w8a16_cos": m_8_a16["cos"],
            }
            if not skip_bench:
                ms_16 = bench_event_ms(
                    lambda: lib.sm75_int8_gemv_w8a16_group128(
                        a_fp16.data_ptr(), b_flat.data_ptr(), bs_hum.data_ptr(),
                        c_w8a16.data_ptr(), m, n, k, 1, cs,
                    ),
                    warmup=5,
                    iters=25 if is_huge else 40,
                )
                ms_8 = bench_event_ms(
                    lambda: lib.sm75_int8_gemv_w8a8_group128(
                        a_i8.data_ptr(), a_s.data_ptr(), b_flat.data_ptr(), bs_hum.data_ptr(),
                        c_w8a8.data_ptr(), m, n, k, 1, cs,
                    ),
                    warmup=5,
                    iters=25 if is_huge else 40,
                )
                entry["w8a16_perf"] = _effective_bw_stats(ms_16, n, k, m)
                entry["w8a8_perf"] = _effective_bw_stats(ms_8, n, k, m)
            shape_res["cases"][f"M={m}"] = entry

        report[f"{label}_{n}x{k}"] = shape_res
        del w_deq, w_q_row, w_s_nk, b_flat, bs_hum
        torch.cuda.empty_cache()

    return report


def test_section_b_humming_stream_k(
    lib: ctypes.CDLL, hlib: ctypes.CDLL, stream: int, skip_bench: bool,
) -> dict:
    """Section B: Humming m8n8k16 Stream-K (use_stream_k=1 vs 0 vs __dp4a GEMV)."""
    cs = ctypes.c_void_p(stream)
    sm_count = torch.cuda.get_device_properties(0).multi_processor_count
    locks = torch.zeros(ONE_MIB_I32, device="cuda", dtype=torch.int32)
    shapes = [
        ("hc_w_down", 256, 8192),
        ("shared_w13", 256, 2048),
        ("qsa_qkv", 2560, 2048),
        ("gdn_qkvz", 3072, 2048),
    ]
    report: dict = {}

    for idx, (label, n, k) in enumerate(shapes):
        _, _, _, _, b_flat, _, bs_hum = prepare_single_weight(
            lib, n, k, stream, seed=900 + idx, keep_fp32=False,
        )
        shape_res: dict = {"n": n, "k": k, "cases": {}}
        for m in (16, 32, 1280):
            torch.manual_seed(950 + idx * 100 + m)
            a_fp16 = (torch.randn(m, k, device="cuda", dtype=torch.float16) * 0.4).contiguous()
            a_i8 = torch.empty(m, k, device="cuda", dtype=torch.int8)
            a_s = torch.empty(m, k // GROUP_SIZE, device="cuda", dtype=torch.float32)
            assert lib.sm75_quantize_dynamic_group128_fp16_to_int8(
                a_fp16.data_ptr(), a_i8.data_ptr(), a_s.data_ptr(), m, k, cs,
            ) == 0

            c_sk1 = torch.empty(m, n, device="cuda", dtype=torch.float16)
            c_sk0 = torch.empty(m, n, device="cuda", dtype=torch.float16)
            c_gemv = torch.empty(m, n, device="cuda", dtype=torch.float16)

            args_sk1 = Sm75HummingInt8GemmArgs(
                a=a_i8.data_ptr(), as_=a_s.data_ptr(),
                b=b_flat.data_ptr(), c=c_sk1.data_ptr(), bs=bs_hum.data_ptr(),
                sorted_ids=0, expert_ids=0, num_tokens_padded=0,
                expert_layout=0, routed_scale=0, locks=locks.data_ptr(),
                shape_m=m, shape_n=n, shape_k=k,
                num_experts=0, top_k=1, num_sms=sm_count,
                gemm_kind=0, use_routed_scale=0, use_stream_k=1, preferred_block_m=0,
            )
            args_sk0 = Sm75HummingInt8GemmArgs(
                a=a_i8.data_ptr(), as_=a_s.data_ptr(),
                b=b_flat.data_ptr(), c=c_sk0.data_ptr(), bs=bs_hum.data_ptr(),
                sorted_ids=0, expert_ids=0, num_tokens_padded=0,
                expert_layout=0, routed_scale=0, locks=locks.data_ptr(),
                shape_m=m, shape_n=n, shape_k=k,
                num_experts=0, top_k=1, num_sms=sm_count,
                gemm_kind=0, use_routed_scale=0, use_stream_k=0, preferred_block_m=0,
            )

            locks.zero_()
            rc1 = hlib.sm75_humming_gemm_int8_group128(ctypes.byref(args_sk1), cs)
            assert rc1 == 0, f"Humming sk=1 {label} N={n} K={k} M={m} rc={rc1}"
            locks_max_abs_after = None
            if n <= 512:
                torch.cuda.synchronize()
                locks_max_abs_after = int(locks.abs().max().item())
                assert locks_max_abs_after == 0, (
                    f"Stream-K locks not self-reset for {label} N={n} K={k} M={m}: "
                    f"locks_max_abs_after={locks_max_abs_after}"
                )
            rc0 = hlib.sm75_humming_gemm_int8_group128(ctypes.byref(args_sk0), cs)
            assert rc0 == 0, f"Humming sk=0 {label} N={n} K={k} M={m} rc={rc0}"
            rc_g = lib.sm75_int8_gemv_w8a8_group128(
                a_i8.data_ptr(), a_s.data_ptr(), b_flat.data_ptr(), bs_hum.data_ptr(),
                c_gemv.data_ptr(), m, n, k, 1, cs,
            )
            assert rc_g == 0, f"GEMV W8A8 {label} N={n} K={k} M={m} rc={rc_g}"
            torch.cuda.synchronize()

            m_1_0 = assert_parity(f"secB_sk1_vs_sk0_{label}_M{m}", c_sk1, c_sk0, min_cos=0.9999, min_sqnr=45.0)
            m_1_g = assert_parity(f"secB_sk1_vs_gemv_{label}_M{m}", c_sk1, c_gemv, min_cos=0.9999, min_sqnr=45.0)

            entry: dict = {
                "sk1_vs_sk0_cos": m_1_0["cos"],
                "sk1_vs_sk0_sqnr_db": m_1_0["sqnr_db"],
                "sk1_vs_gemv_cos": m_1_g["cos"],
                "sk1_vs_gemv_sqnr_db": m_1_g["sqnr_db"],
            }
            if n <= 512:
                entry["locks_max_abs_after"] = locks_max_abs_after
            else:
                entry["sk1_fallback_to_sk0"] = True
            if not skip_bench:
                locks.zero_()
                iters = 20 if m >= 1280 else 40
                ms_sk1 = bench_event_ms(
                    lambda: hlib.sm75_humming_gemm_int8_group128(ctypes.byref(args_sk1), cs),
                    warmup=5, iters=iters,
                )
                ms_sk0 = bench_event_ms(
                    lambda: hlib.sm75_humming_gemm_int8_group128(ctypes.byref(args_sk0), cs),
                    warmup=5, iters=iters,
                )
                entry["sk1_latency_us"] = round(ms_sk1 * 1000.0, 2)
                entry["sk0_latency_us"] = round(ms_sk0 * 1000.0, 2)
                entry["speedup_sk1_vs_sk0"] = round(ms_sk0 / ms_sk1, 3) if ms_sk1 > 0.0 else 0.0
            shape_res["cases"][f"M={m}"] = entry

        report[f"{label}_{n}x{k}"] = shape_res
        del b_flat, bs_hum
        torch.cuda.empty_cache()

    del locks
    torch.cuda.empty_cache()
    return report


def test_section_c_fused_hc_11q(lib: ctypes.CDLL, stream: int, skip_bench: bool) -> dict:
    """Section C: §11q 4 new fused HC kernels + FP16 reference parity & latency."""
    cs = ctypes.c_void_p(stream)
    hidden_size = 2048
    hc_count = 4
    hc_hidden = hidden_size * hc_count  # 8192
    lowrank = 256
    split_k = 4
    eps = 1e-6

    report: dict = {}

    # C1. sm75_hc_down_inj_gemv_w8a16 + sm75_hc_up_gate_mix_gemv_w8a16
    _, wd_deq, _, _, wd_flat, _, wd_bs = prepare_single_weight(
        lib, lowrank, hc_hidden, stream, seed=1101, keep_fp32=True,
    )
    _, wu_deq, _, _, wu_flat, _, wu_bs = prepare_single_weight(
        lib, hc_hidden, lowrank, stream, seed=1102, keep_fp32=True,
    )
    torch.manual_seed(1103)
    w_inj = (torch.randn(hc_count, hc_hidden, device="cuda", dtype=torch.float16) * (1.0 / math.sqrt(hc_hidden))).contiguous()

    c1_cases: dict = {}
    hc_2k_m1_us = None
    for m in (1, 2, 4, 8):
        torch.manual_seed(1110 + m)
        x_norm = (torch.randn(m, hc_count, hidden_size, device="cuda", dtype=torch.float16) * 0.4).contiguous()
        x_flat_f32 = x_norm.reshape(m, hc_hidden).float()

        down_sum_ref = torch.matmul(x_flat_f32, wd_deq.T)
        down_act_ref = F.silu(down_sum_ref.half().float() / float(hc_count))
        gate_ref = torch.matmul(down_act_ref, wu_deq.T).reshape(m, hc_count, hidden_size).half().float()
        block_in_ref = (torch.sigmoid(gate_ref) * x_norm.float()).sum(dim=1) / float(hc_count)
        inj_ref = torch.matmul(x_flat_f32, w_inj.float().T)

        down_partial = torch.empty(split_k, m, lowrank, device="cuda", dtype=torch.float32)
        out_inj = torch.empty(m, hc_count, device="cuda", dtype=torch.float16)
        out_block_in = torch.empty(m, hidden_size, device="cuda", dtype=torch.float16)

        for with_inj in (True, False):
            rc_d = lib.sm75_hc_down_inj_gemv_w8a16(
                x_norm.data_ptr(), wd_flat.data_ptr(), wd_bs.data_ptr(),
                w_inj.data_ptr() if with_inj else 0,
                down_partial.data_ptr(),
                out_inj.data_ptr() if with_inj else 0,
                m, hc_hidden, lowrank, hc_count, 1, split_k, cs,
            )
            assert rc_d == 0, f"hc_down_inj_gemv_w8a16(M={m},inj={with_inj}) rc={rc_d}"

            rc_u = lib.sm75_hc_up_gate_mix_gemv_w8a16(
                down_partial.data_ptr(), wu_flat.data_ptr(), wu_bs.data_ptr(),
                x_norm.data_ptr(), out_block_in.data_ptr(),
                m, hidden_size, lowrank, hc_count, 1, split_k, cs,
            )
            assert rc_u == 0, f"hc_up_gate_mix_gemv_w8a16(M={m},inj={with_inj}) rc={rc_u}"
            torch.cuda.synchronize()

            m_blk = assert_parity(
                f"hc_up_gate_mix_M{m}_inj{int(with_inj)}", out_block_in, block_in_ref,
                min_cos=0.9999, min_sqnr=40.0,
            )
            entry = {"block_in_cos": m_blk["cos"], "block_in_sqnr_db": m_blk["sqnr_db"]}
            if with_inj:
                m_inj = assert_parity(
                    f"hc_out_inj_M{m}", out_inj, inj_ref, min_cos=0.9999, min_sqnr=40.0,
                )
                entry["out_inj_cos"] = m_inj["cos"]
                entry["out_inj_sqnr_db"] = m_inj["sqnr_db"]

            if not skip_bench and with_inj:
                def _run_pair() -> int:
                    r0 = lib.sm75_hc_down_inj_gemv_w8a16(
                        x_norm.data_ptr(), wd_flat.data_ptr(), wd_bs.data_ptr(),
                        w_inj.data_ptr(), down_partial.data_ptr(), out_inj.data_ptr(),
                        m, hc_hidden, lowrank, hc_count, 1, split_k, cs,
                    )
                    if r0 != 0:
                        return r0
                    return lib.sm75_hc_up_gate_mix_gemv_w8a16(
                        down_partial.data_ptr(), wu_flat.data_ptr(), wu_bs.data_ptr(),
                        x_norm.data_ptr(), out_block_in.data_ptr(),
                        m, hidden_size, lowrank, hc_count, 1, split_k, cs,
                    )

                pair_us = bench_event_ms(_run_pair, warmup=10, iters=60) * 1000.0
                entry["pair_latency_us"] = round(pair_us, 2)
                if m == 1:
                    hc_2k_m1_us = round(pair_us, 2)
                    entry["target_m1_us"] = 20.0
                    entry["meets_target_m1"] = pair_us <= 20.0
            c1_cases[f"M={m}_inj={int(with_inj)}"] = entry

    report["hc_down_inj_and_up_gate_mix_w8a16"] = c1_cases
    del wd_deq, wd_flat, wd_bs, wu_deq, wu_flat, wu_bs, w_inj
    torch.cuda.empty_cache()

    # C2. sm75_hc_combine_norm_to_int8_g128 vs sm75_hc_combine_norm_fp16 + dynamic quant
    c2_cases: dict = {}
    modes = [
        ("combine_with_inj", True, True, "separate"),
        ("combine_unit_inj", True, False, "separate"),
        ("combine_inplace_alias", True, True, "alias"),
        ("mix_inplace_alias", False, False, "alias"),
        ("mix_no_out_res", False, False, "none"),
    ]
    for m in (1, 8, 32):
        torch.manual_seed(1200 + m)
        res_src = (torch.randn(m, hc_count * hidden_size, device="cuda", dtype=torch.float16) * 0.4).contiguous()
        blk_src = (torch.randn(m, hidden_size, device="cuda", dtype=torch.float16) * 0.3).contiguous()
        inj_src = (torch.randn(m, hc_count, device="cuda", dtype=torch.float16) * 0.5).contiguous()
        norm_w = (torch.randn(hc_count * hidden_size, device="cuda", dtype=torch.float16) * 0.2 + 1.0).contiguous()

        for mode_name, has_blk, has_inj, out_res_mode in modes:
            res_fused = res_src.clone()
            res_ref = res_src.clone()
            if out_res_mode == "separate":
                out_res_f = torch.empty_like(res_src)
                out_res_r = torch.empty_like(res_src)
                ptr_res_f = out_res_f.data_ptr()
                ptr_res_r = out_res_r.data_ptr()
            elif out_res_mode == "alias":
                out_res_f = res_fused
                out_res_r = res_ref
                ptr_res_f = res_fused.data_ptr()
                ptr_res_r = res_ref.data_ptr()
            else:
                out_res_f = None
                out_res_r = None
                ptr_res_f = 0
                ptr_res_r = 0

            xn_f = torch.empty_like(res_src)
            xn_r = torch.empty_like(res_src)
            q_f = torch.empty(m, hc_count * hidden_size, device="cuda", dtype=torch.int8)
            s_f = torch.empty(m, (hc_count * hidden_size) // GROUP_SIZE, device="cuda", dtype=torch.float32)
            q_r = torch.empty_like(q_f)
            s_r = torch.empty_like(s_f)

            rc_f = lib.sm75_hc_combine_norm_to_int8_g128(
                res_fused.data_ptr(),
                blk_src.data_ptr() if has_blk else 0,
                inj_src.data_ptr() if has_inj else 0,
                norm_w.data_ptr(),
                ptr_res_f, xn_f.data_ptr(), q_f.data_ptr(), s_f.data_ptr(),
                m, hidden_size, hc_count, eps, cs,
            )
            assert rc_f == 0, f"hc_combine_norm_to_int8_g128({mode_name},M={m}) rc={rc_f}"

            rc_r1 = lib.sm75_hc_combine_norm_fp16(
                res_ref.data_ptr(),
                blk_src.data_ptr() if has_blk else 0,
                inj_src.data_ptr() if has_inj else 0,
                norm_w.data_ptr(),
                ptr_res_r, xn_r.data_ptr(),
                m, hidden_size, hc_count, eps, cs,
            )
            assert rc_r1 == 0, f"hc_combine_norm_fp16({mode_name},M={m}) rc={rc_r1}"
            rc_r2 = lib.sm75_quantize_dynamic_group128_fp16_to_int8(
                xn_r.data_ptr(), q_r.data_ptr(), s_r.data_ptr(),
                m, hc_count * hidden_size, cs,
            )
            assert rc_r2 == 0, f"dynamic_quant ref({mode_name},M={m}) rc={rc_r2}"
            torch.cuda.synchronize()

            m_xn = assert_parity(
                f"hc_cn_xn_{mode_name}_M{m}", xn_f, xn_r, min_cos=0.99999, min_sqnr=50.0,
            )
            m_q = assert_parity(
                f"hc_cn_qdeq_{mode_name}_M{m}",
                dequant_g128(q_f, s_f), dequant_g128(q_r, s_r),
                min_cos=0.99999, min_sqnr=45.0,
            )
            q_diff = int((q_f.int() - q_r.int()).abs().max().item())
            s_err = float((s_f - s_r).abs().max().item())
            assert q_diff <= 1, f"hc_combine_norm_to_int8 q_diff={q_diff} > 1 ({mode_name}, M={m})"
            assert s_err < 1e-5, f"hc_combine_norm_to_int8 s_err={s_err} ({mode_name}, M={m})"

            res_cos = 1.0
            if out_res_f is not None and out_res_r is not None:
                m_res = assert_parity(
                    f"hc_cn_res_{mode_name}_M{m}", out_res_f, out_res_r, min_cos=0.99999, min_sqnr=50.0,
                )
                res_cos = m_res["cos"]

            c2_cases[f"{mode_name}_M={m}"] = {
                "out_res_cos": res_cos,
                "x_norm_cos": m_xn["cos"],
                "q_deq_cos": m_q["cos"],
                "q_max_diff": q_diff,
                "s_max_err": s_err,
            }
    report["hc_combine_norm_to_int8_g128"] = c2_cases

    # C3. sm75_hc_silu_div_to_int8_g128 vs sm75_hc_silu_div_fp16 + dynamic quant
    c3_cases: dict = {}
    for m in (1, 32, 1280):
        torch.manual_seed(1300 + m)
        down = (torch.randn(m, lowrank, device="cuda", dtype=torch.float16) * 0.5).contiguous()
        y_ref = torch.empty_like(down)
        q_f = torch.empty(m, lowrank, device="cuda", dtype=torch.int8)
        s_f = torch.empty(m, lowrank // GROUP_SIZE, device="cuda", dtype=torch.float32)
        q_r = torch.empty_like(q_f)
        s_r = torch.empty_like(s_f)

        rc_f = lib.sm75_hc_silu_div_to_int8_g128(
            down.data_ptr(), q_f.data_ptr(), s_f.data_ptr(), m, lowrank, hc_count, cs,
        )
        assert rc_f == 0, f"hc_silu_div_to_int8_g128(M={m}) rc={rc_f}"
        rc_r1 = lib.sm75_hc_silu_div_fp16(
            down.data_ptr(), y_ref.data_ptr(), m, lowrank, hc_count, cs,
        )
        assert rc_r1 == 0, f"hc_silu_div_fp16(M={m}) rc={rc_r1}"
        rc_r2 = lib.sm75_quantize_dynamic_group128_fp16_to_int8(
            y_ref.data_ptr(), q_r.data_ptr(), s_r.data_ptr(), m, lowrank, cs,
        )
        assert rc_r2 == 0, f"dynamic_quant ref silu_div(M={m}) rc={rc_r2}"
        torch.cuda.synchronize()

        m_q = assert_parity(
            f"hc_silu_div_qdeq_M{m}",
            dequant_g128(q_f, s_f), dequant_g128(q_r, s_r),
            min_cos=0.99999, min_sqnr=45.0,
        )
        q_diff = int((q_f.int() - q_r.int()).abs().max().item())
        s_err = float((s_f - s_r).abs().max().item())
        assert q_diff <= 1, f"hc_silu_div_to_int8 q_diff={q_diff} > 1 (M={m})"
        assert s_err < 1e-5, f"hc_silu_div_to_int8 s_err={s_err} (M={m})"
        c3_cases[f"M={m}"] = {
            "q_deq_cos": m_q["cos"],
            "q_max_diff": q_diff,
            "s_max_err": s_err,
        }
    report["hc_silu_div_to_int8_g128"] = c3_cases
    report["hc_2kernel_m1_us"] = hc_2k_m1_us
    return report


def test_section_d_dflash2_swa_and_topk_vocab(
    lib: ctypes.CDLL, stream: int, skip_bench: bool,
) -> dict:
    """Section D: Upgraded sm75_dflash2_swa_attn_scaled_fp16 & sm75_topk_vocab_fp16."""
    cs = ctypes.c_void_p(stream)
    report: dict = {}

    # D1. sm75_dflash2_swa_attn_scaled_fp16 (window=2048, kv_len=16/512/131072, q_len=8, causal=0/1)
    batch_size = 1
    q_len = 8
    q_heads = 16
    kv_heads = 2
    head_dim = 128
    window_size = 2048
    gqa_ratio = q_heads // kv_heads
    scale = 1.0 / math.sqrt(head_dim)

    torch.manual_seed(1401)
    q_blk = (torch.randn(batch_size, q_len, q_heads, head_dim, device="cuda", dtype=torch.float16) * 0.3).contiguous()
    k_blk = (torch.randn(batch_size, q_len, kv_heads, head_dim, device="cuda", dtype=torch.float16) * 0.3).contiguous()
    v_blk = (torch.randn(batch_size, q_len, kv_heads, head_dim, device="cuda", dtype=torch.float16) * 0.3).contiguous()
    k_ring = (torch.randn(batch_size, window_size, kv_heads, head_dim, device="cuda", dtype=torch.float16) * 0.3).contiguous()
    v_ring = (torch.randn(batch_size, window_size, kv_heads, head_dim, device="cuda", dtype=torch.float16) * 0.3).contiguous()
    out_blk = torch.empty_like(q_blk)

    swa_cases: dict = {}
    swa_131k_max_ms = None
    for kv_len in (16, 512, 131072):
        ctx_lens = torch.tensor([kv_len], device="cuda", dtype=torch.int32)
        for causal in (0, 1):
            rc = lib.sm75_dflash2_swa_attn_scaled_fp16(
                q_blk.data_ptr(), k_blk.data_ptr(), v_blk.data_ptr(),
                k_ring.data_ptr(), v_ring.data_ptr(),
                0, ctx_lens.data_ptr(), 0, out_blk.data_ptr(),
                batch_size, q_len, q_heads, kv_heads, head_dim,
                window_size, causal, 0.0, 0.0, cs,
            )
            assert rc == 0, f"dflash2_swa_attn_scaled_fp16(kv={kv_len},causal={causal}) rc={rc}"
            torch.cuda.synchronize()

            # Exact reference matching gdn_spec_ops.cu:1702-1750 ring + block SWA indexing.
            ref = torch.empty_like(out_blk, dtype=torch.float32)
            for qi in range(q_len):
                ctx_start = max(0, kv_len + qi + 1 - window_size)
                ring_slots = torch.arange(ctx_start, kv_len, device="cuda", dtype=torch.long) % window_size
                blk_start = max(0, qi + 1 - window_size)
                blk_end = (qi + 1) if causal else min(q_len, qi + window_size)
                k_parts = [k_ring[0, ring_slots]] if ring_slots.numel() > 0 else []
                v_parts = [v_ring[0, ring_slots]] if ring_slots.numel() > 0 else []
                if blk_end > blk_start:
                    k_parts.append(k_blk[0, blk_start:blk_end])
                    v_parts.append(v_blk[0, blk_start:blk_end])
                k_cat = torch.cat(k_parts, dim=0).float()  # [K_tot, kv_heads, D]
                v_cat = torch.cat(v_parts, dim=0).float()
                for kvh in range(kv_heads):
                    qh0 = kvh * gqa_ratio
                    qh1 = qh0 + gqa_ratio
                    qq = q_blk[0, qi, qh0:qh1].float()  # [gqa, D]
                    sc = (qq @ k_cat[:, kvh].T) * scale
                    ref[0, qi, qh0:qh1] = torch.softmax(sc, dim=-1) @ v_cat[:, kvh]

            met = assert_parity(
                f"dflash2_swa_kv{kv_len}_c{causal}", out_blk, ref, min_cos=0.9999, min_sqnr=45.0,
            )
            assert met["max_abs_err"] < 5e-3, f"dflash2_swa max_abs_err {met['max_abs_err']} >= 5e-3"
            entry: dict = {**met}
            if not skip_bench and kv_len == 131072:
                ms = bench_event_ms(
                    lambda: lib.sm75_dflash2_swa_attn_scaled_fp16(
                        q_blk.data_ptr(), k_blk.data_ptr(), v_blk.data_ptr(),
                        k_ring.data_ptr(), v_ring.data_ptr(),
                        0, ctx_lens.data_ptr(), 0, out_blk.data_ptr(),
                        batch_size, q_len, q_heads, kv_heads, head_dim,
                        window_size, causal, 0.0, 0.0, cs,
                    ),
                    warmup=10, iters=50,
                )
                entry["latency_ms"] = round(ms, 4)
                entry["target_ms"] = 0.30
                entry["meets_target"] = ms <= 0.30
                swa_131k_max_ms = ms if swa_131k_max_ms is None else max(swa_131k_max_ms, ms)
            swa_cases[f"kv={kv_len}_causal={causal}"] = entry

    report["dflash2_swa_attn_scaled_fp16"] = {
        "window_size": window_size,
        "q_len": q_len,
        "q_heads": q_heads,
        "kv_heads": kv_heads,
        "head_dim": head_dim,
        "cases": swa_cases,
        "kv131k_max_ms": round(swa_131k_max_ms, 4) if swa_131k_max_ms is not None else None,
    }
    del q_blk, k_blk, v_blk, k_ring, v_ring, out_blk
    torch.cuda.empty_cache()

    # D2. sm75_topk_vocab_fp16 (vocab=62080, M=1/7/8, K=1/4/8, bit-exact tie-break)
    vocab = 62080
    topk_cases: dict = {}
    topk_m7_k4_ms = None
    for m in (1, 7, 8):
        torch.manual_seed(1500 + m)
        logits = (torch.randn(m, vocab, device="cuda", dtype=torch.float16) * 0.5).contiguous()
        # Inject exact FP16 ties spanning distinct vocab splits; lower token_id MUST win.
        peak_val = torch.tensor(12.5, device="cuda", dtype=torch.float16)
        sec_val = torch.tensor(9.25, device="cuda", dtype=torch.float16)
        tie_ids_hi = [500, 12345, 31000, 55000]
        tie_ids_lo = [77, 19999, 44444]
        for b in range(m):
            for tid in tie_ids_hi:
                logits[b, tid] = peak_val
            for tid in tie_ids_lo:
                logits[b, tid] = sec_val

        # Build exact FP32-value-desc, token_id-asc reference per row.
        ref_ids_all = torch.empty((m, 8), device="cpu", dtype=torch.int32)
        ref_vals_all = torch.empty((m, 8), device="cpu", dtype=torch.float32)
        logits_cpu = logits.float().cpu()
        for b in range(m):
            row = logits_cpu[b]
            # Sort token IDs ascending implicitly, then stable sort values descending.
            _, order = torch.sort(row, descending=True, stable=True)
            top_idx = order[:8]
            ref_ids_all[b] = top_idx.to(torch.int32)
            ref_vals_all[b] = row[top_idx]

        for k_top in (1, 4, 8):
            out_ids = torch.empty((m, k_top), device="cuda", dtype=torch.int32)
            out_vals = torch.empty((m, k_top), device="cuda", dtype=torch.float32)
            rc = lib.sm75_topk_vocab_fp16(
                logits.data_ptr(), out_ids.data_ptr(), out_vals.data_ptr(),
                m, vocab, 0, k_top, cs,
            )
            assert rc == 0, f"sm75_topk_vocab_fp16(M={m},K={k_top}) rc={rc}"
            torch.cuda.synchronize()

            got_ids = out_ids.cpu()
            got_vals = out_vals.cpu()
            exp_ids = ref_ids_all[:, :k_top]
            exp_vals = ref_vals_all[:, :k_top]
            ids_exact = bool(torch.equal(got_ids, exp_ids))
            vals_exact = bool(torch.equal(got_vals.view(torch.int32), exp_vals.view(torch.int32)))
            assert ids_exact, f"topk ids mismatch M={m} K={k_top}: got={got_ids[0].tolist()} exp={exp_ids[0].tolist()}"
            assert vals_exact, f"topk vals bit mismatch M={m} K={k_top}: got={got_vals[0].tolist()} exp={exp_vals[0].tolist()}"

            entry = {"ids_bit_exact": ids_exact, "vals_bit_exact": vals_exact}
            if not skip_bench and m == 7 and k_top == 4:
                ms = bench_event_ms(
                    lambda: lib.sm75_topk_vocab_fp16(
                        logits.data_ptr(), out_ids.data_ptr(), out_vals.data_ptr(),
                        m, vocab, 0, k_top, cs,
                    ),
                    warmup=10, iters=60,
                )
                topk_m7_k4_ms = ms
                entry["latency_ms"] = round(ms, 4)
                entry["target_ms"] = 0.08
                entry["meets_target"] = ms <= 0.08
            topk_cases[f"M={m}_K={k_top}"] = entry

    report["topk_vocab_fp16"] = {
        "vocab_size": vocab,
        "cases": topk_cases,
        "m7_k4_ms": round(topk_m7_k4_ms, 4) if topk_m7_k4_ms is not None else None,
    }
    torch.cuda.empty_cache()
    return report


def resolve_humming_int8_lib(
    work: Path, lib_path: Path, lib: ctypes.CDLL, explicit_so: str | None,
) -> tuple[ctypes.CDLL, str, int]:
    """Probe Humming INT8 AOT sidecar libs in priority order and require int8_count > 0."""
    env_so = os.environ.get("SM75_HUMMING_LIB_PATH")
    raw_candidates: list[Path] = []
    for item in (
        explicit_so,
        env_so,
        str(work / "libhumming_sm75_aot.so"),
        str(work / "humming-full/libhumming_sm75_aot.so"),
        str(work / "humming-aot/libhumming_sm75_aot.so"),
        "/usr/local/lib/libhumming_sm75_aot.so",
        str(lib_path),
    ):
        if item and str(item).strip():
            raw_candidates.append(Path(item))

    seen: set[str] = set()
    probes: list[str] = []
    lib_resolved = str(lib_path.resolve()) if lib_path.exists() else str(lib_path)

    for cand_path in raw_candidates:
        key = str(cand_path.resolve()) if cand_path.exists() else str(cand_path)
        if key in seen:
            continue
        seen.add(key)

        if key == lib_resolved:
            cand = lib
        elif not cand_path.is_file():
            probes.append(f"{cand_path} -> missing")
            continue
        else:
            try:
                cand = ctypes.CDLL(str(cand_path))
            except OSError as exc:
                probes.append(f"{cand_path} -> load_error({exc})")
                continue

        if not hasattr(cand, "sm75_humming_gemm_int8_group128"):
            probes.append(f"{cand_path} -> missing sm75_humming_gemm_int8_group128")
            continue
        if not hasattr(cand, "sm75_humming_int8_registered_kernel_count"):
            probes.append(f"{cand_path} -> missing sm75_humming_int8_registered_kernel_count")
            continue

        cand.sm75_humming_int8_registered_kernel_count.argtypes = []
        cand.sm75_humming_int8_registered_kernel_count.restype = ctypes.c_int32
        int8_count = int(cand.sm75_humming_int8_registered_kernel_count())
        probes.append(f"{cand_path} -> int8_count={int8_count}")
        if int8_count > 0:
            return cand, str(cand_path), int8_count

    probe_summary = "; ".join(probes)
    raise RuntimeError(
        f"No Humming INT8 AOT library with sm75_humming_int8_registered_kernel_count() > 0 found. "
        f"Probed: [{probe_summary}]"
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Wave R1-B.2 Turbo SM75 INT8 / §11q HC / DFlash2 parity & microbenchmark suite"
    )
    parser.add_argument("work_dir", nargs="?", default="/work", help="Directory containing libvllm_sm75_aot.so")
    parser.add_argument("--humming-so", default=None, help="Explicit path to libhumming_sm75_aot.so sidecar")
    parser.add_argument("--skip-bench", action="store_true", help="Skip latency/bandwidth microbenchmarks")
    args = parser.parse_args()

    work = Path(args.work_dir)
    lib_path = work / "libvllm_sm75_aot.so"
    lib = ctypes.CDLL(str(lib_path))
    hlib, hlib_path, hlib_int8_count = resolve_humming_int8_lib(work, lib_path, lib, args.humming_so)

    bind_signatures(lib, hlib)
    stream = torch.cuda.current_stream().cuda_stream

    repack_res = test_int8_repack_flat_weight(lib, stream)
    fused_quant_res = test_fused_quant_kernels(lib, stream)
    single_w_res = test_single_weight_three_kernel_consistency(lib, hlib, stream)
    sec_a_res = test_section_a_gemv_sweep(lib, stream, args.skip_bench)
    sec_b_res = test_section_b_humming_stream_k(lib, hlib, stream, args.skip_bench)
    sec_c_res = test_section_c_fused_hc_11q(lib, stream, args.skip_bench)
    sec_d_res = test_section_d_dflash2_swa_and_topk_vocab(lib, stream, args.skip_bench)

    latency_targets = {}
    latency_targets_passed = None
    if not args.skip_bench:
        hc_us = sec_c_res.get("hc_2kernel_m1_us")
        swa_ms = sec_d_res["dflash2_swa_attn_scaled_fp16"].get("kv131k_max_ms")
        topk_ms = sec_d_res["topk_vocab_fp16"].get("m7_k4_ms")
        latency_targets = {
            "hc_2kernel_m1_us": {"measured": hc_us, "target_max": 20.0, "pass": hc_us is not None and hc_us <= 20.0},
            "dflash2_swa_131k_ms": {"measured": swa_ms, "target_max": 0.30, "pass": swa_ms is not None and swa_ms <= 0.30},
            "topk_vocab_m7_k4_ms": {"measured": topk_ms, "target_max": 0.08, "pass": topk_ms is not None and topk_ms <= 0.08},
        }
        latency_targets_passed = all(v["pass"] for v in latency_targets.values())

    parity_passed = True
    all_passed = bool(parity_passed and (latency_targets_passed is not False))

    report: dict = {
        "parity_passed": parity_passed,
        "latency_targets_passed": latency_targets_passed,
        "all_passed": all_passed,
        "device": torch.cuda.get_device_name(0),
        "humming_so": hlib_path,
        "humming_int8_registered_count": hlib_int8_count,
        "repack_flat_weight": repack_res,
        "fused_quant_kernels": fused_quant_res,
        "single_weight_three_kernel_consistency": single_w_res,
        "section_a_gemv_sweep": sec_a_res,
        "section_b_humming_stream_k": sec_b_res,
        "section_c_fused_hc_11q": sec_c_res,
        "section_d_dflash2_swa_and_topk_vocab": sec_d_res,
        "latency_targets": latency_targets,
    }
    print(json.dumps(sanitize_for_json(report), indent=2, allow_nan=False))
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
