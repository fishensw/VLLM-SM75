#!/usr/bin/env python3
"""Phase 0 GPU Numerical Parity & Bit-Exact Verification Suite for libvllm_sm75_aot.so
and libhumming_sm75_proto.so.

Designed to consume < 40 MiB VRAM on GPU 0 so it can run safely alongside live production.
"""
from __future__ import annotations

import ctypes
import json
import math
import sys
from pathlib import Path

import torch


# ---------------------------------------------------------------------------
# C-ABI Struct Mirrors (must match rt/csrc/include/sm75_aot.h v1 verbatim)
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


def test_topk_softmax(lib: ctypes.CDLL, stream: int) -> dict:
    results = {}
    lib.sm75_topk_softmax_token_alpha.argtypes = [ctypes.POINTER(Sm75TopkSoftmaxArgs), ctypes.c_void_p]
    lib.sm75_topk_softmax_token_alpha.restype = ctypes.c_int32

    torch.manual_seed(42)
    cases = [
        ("k4_f16_i32", 256, 4, 8, torch.float16, 0, torch.int32, 3, 0.0),
        ("k8_f16_i32", 256, 8, 8, torch.float16, 0, torch.int32, 3, 0.0),
        ("k16_f16_i64_cap", 256, 16, 8, torch.float16, 0, torch.int64, 4, 1.5),
        ("k4_f32_i32_e512", 512, 4, 8, torch.float32, 1, torch.int32, 3, 0.0),
    ]
    for name, E, top_k, k_train, g_dt, g_enum, id_dt, id_enum, alpha_max in cases:
        T = 17
        # Spread logits slightly to avoid FP16 tie ambiguity
        logits = (torch.randn(T, E, device="cuda", dtype=torch.float32) * 2.5).to(g_dt)
        out_w = torch.empty(T, top_k, device="cuda", dtype=torch.float32)
        out_id = torch.empty(T, top_k, device="cuda", dtype=id_dt)

        args = Sm75TopkSoftmaxArgs(
            gating_output=logits.data_ptr(),
            topk_weights=out_w.data_ptr(),
            topk_ids=out_id.data_ptr(),
            num_tokens=T,
            num_experts=E,
            top_k=top_k,
            k_train=k_train,
            gate_dtype=g_enum,
            id_dtype=id_enum,
            alpha_max=alpha_max,
        )
        rc = lib.sm75_topk_softmax_token_alpha(ctypes.byref(args), ctypes.c_void_p(stream))
        assert rc == 0, f"topk_softmax failed rc={rc}"
        torch.cuda.synchronize()

        # Reference Watch Your Norms Eq. 4 in FP32 (with deterministic smaller-index tie-break)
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
        ref_ids = top_idx[:, :top_k].to(id_dt)

        id_match = bool(torch.equal(out_id, ref_ids))
        max_err = float((out_w - ref_w).abs().max().item())
        assert id_match, f"{name}: topk_ids mismatch!"
        assert max_err < 1e-5, f"{name}: max_err={max_err}"
        results[name] = {"id_match": id_match, "max_abs_err": max_err}
    return results


def test_gdn_forward_and_chunk(lib: ctypes.CDLL, stream: int) -> dict:
    lib.sm75_gdn_pack_qk_fp16.argtypes = [ctypes.POINTER(Sm75GdnPackQkArgs), ctypes.c_void_p]
    lib.sm75_gdn_pack_qk_fp16.restype = ctypes.c_int32
    lib.sm75_gdn_forward_fp16.argtypes = [ctypes.POINTER(Sm75GdnForwardArgs), ctypes.c_void_p]
    lib.sm75_gdn_forward_fp16.restype = ctypes.c_int32

    torch.manual_seed(7)
    B = 2
    T0, T1 = 64, 64
    T = T0 + T1
    Hq, Hv, D = 2, 4, 128
    scale = 1.0 / math.sqrt(D)

    q_raw = (torch.randn(1, T, Hq, D, device="cuda", dtype=torch.float16) * 0.2).contiguous()
    k_raw = (torch.randn(1, T, Hq, D, device="cuda", dtype=torch.float16) * 0.2).contiguous()
    v = (torch.randn(1, T, Hv, D, device="cuda", dtype=torch.float16) * 0.2).contiguous()
    gate = (-torch.rand(1, T, Hv, device="cuda", dtype=torch.float32) * 0.3 - 0.05).contiguous()
    beta = (torch.rand(1, T, Hv, device="cuda", dtype=torch.float32) * 0.4 + 0.1).contiguous()
    h0 = (torch.randn(B, Hv, D, D, device="cuda", dtype=torch.float32) * 0.05).contiguous()
    cu_seqlens = torch.tensor([0, T0, T], device="cuda", dtype=torch.int32)
    ckpt_offsets = torch.tensor([32, 48], device="cuda", dtype=torch.int32)
    ckpt_rows = torch.tensor([1, 0], device="cuda", dtype=torch.int32)

    # 1. Verify sm75_gdn_pack_qk_fp16 bit-exactness
    q_packed = torch.empty_like(q_raw)
    k_packed = torch.empty_like(k_raw)
    pargs = Sm75GdnPackQkArgs(
        q_in=q_raw.data_ptr(),
        k_in=k_raw.data_ptr(),
        q_packed=q_packed.data_ptr(),
        k_packed=k_packed.data_ptr(),
        total_rows=T,
        q_heads=Hq,
    )
    assert lib.sm75_gdn_pack_qk_fp16(ctypes.byref(pargs), ctypes.c_void_p(stream)) == 0
    torch.cuda.synchronize()
    q_ref_pack = q_raw.reshape(1, T, Hq, 8, 16).transpose(-1, -2).contiguous().flatten(-2)
    k_ref_pack = k_raw.reshape(1, T, Hq, 8, 16).transpose(-1, -2).contiguous().flatten(-2)
    pack_err = float(max((q_packed - q_ref_pack).abs().max().item(), (k_packed - k_ref_pack).abs().max().item()))
    assert pack_err == 0.0, f"pack_qk not bit-exact: {pack_err}"

    # 2. Run packed_qk=1 and packed_qk=0 with PR#16 checkpoints
    def run_gdn(q_t, k_t, packed_flag):
        out = torch.empty(1, T, Hv, D, device="cuda", dtype=torch.float16)
        ht = torch.empty_like(h0)
        ckpt = torch.zeros(B, Hv, D, D, device="cuda", dtype=torch.float32)
        fargs = Sm75GdnForwardArgs(
            q=q_t.data_ptr(), k=k_t.data_ptr(), v=v.data_ptr(),
            gate=gate.data_ptr(), beta=beta.data_ptr(),
            initial_state=h0.data_ptr(), output=out.data_ptr(), final_state=ht.data_ptr(),
            cu_seqlens=cu_seqlens.data_ptr(),
            ckpt_offsets=ckpt_offsets.data_ptr(), ckpt_rows=ckpt_rows.data_ptr(),
            ckpt_state=ckpt.data_ptr(), ckpt_capacity=B,
            input_batch=1, batch=B, tokens=T, q_heads=Hq, v_heads=Hv,
            warps_per_block=2, packed_qk=packed_flag, scale=scale,
            q_stride_b=q_t.stride(0), q_stride_t=q_t.stride(1), q_stride_h=q_t.stride(2), q_stride_d=q_t.stride(3),
            k_stride_b=k_t.stride(0), k_stride_t=k_t.stride(1), k_stride_h=k_t.stride(2), k_stride_d=k_t.stride(3),
            v_stride_b=v.stride(0), v_stride_t=v.stride(1), v_stride_h=v.stride(2), v_stride_d=v.stride(3),
            gate_stride_b=gate.stride(0), gate_stride_t=gate.stride(1), gate_stride_h=gate.stride(2),
            beta_stride_b=beta.stride(0), beta_stride_t=beta.stride(1), beta_stride_h=beta.stride(2),
            state_stride_b=ht.stride(0), state_stride_h=ht.stride(1), state_stride_row=ht.stride(2), state_stride_col=ht.stride(3),
            ckpt_stride_b=ckpt.stride(0), ckpt_stride_h=ckpt.stride(1), ckpt_stride_row=ckpt.stride(2), ckpt_stride_col=ckpt.stride(3),
        )
        assert lib.sm75_gdn_forward_fp16(ctypes.byref(fargs), ctypes.c_void_p(stream)) == 0
        torch.cuda.synchronize()
        return out, ht, ckpt

    out_p, ht_p, ckpt_p = run_gdn(q_packed, k_packed, 1)
    out_r, ht_r, ckpt_r = run_gdn(q_raw, k_raw, 0)
    packed_vs_raw = float(max(
        (out_p - out_r).abs().max().item(),
        (ht_p - ht_r).abs().max().item(),
        (ckpt_p - ckpt_r).abs().max().item(),
    ))
    assert packed_vs_raw < 1e-5, f"packed vs raw mismatch: {packed_vs_raw}"

    # Exact FP32 reference for GDN recurrence
    ref_out = torch.empty(1, T, Hv, D, device="cuda", dtype=torch.float32)
    ref_ht = h0.clone()
    ref_ckpt = torch.zeros_like(ckpt_p)
    for b_idx, (s0, s1, off, crow) in enumerate([(0, T0, 32, 1), (T0, T, 48, 0)]):
        S = ref_ht[b_idx] # [Hv, D(v), D(k)]
        for local_t in range(s1 - s0):
            ti = s0 + local_t
            qt = q_raw[0, ti].float().repeat_interleave(Hv // Hq, dim=0) # [Hv, D]
            kt = k_raw[0, ti].float().repeat_interleave(Hv // Hq, dim=0)
            vt = v[0, ti].float()
            gt = torch.exp(gate[0, ti]).unsqueeze(-1) # [Hv, 1]
            bt = beta[0, ti].unsqueeze(-1)
            kv = torch.einsum("hvk,hk->hv", S, kt)
            delta = (vt - gt * kv) * bt
            S = gt.unsqueeze(-1) * S + delta.unsqueeze(-1) * kt.unsqueeze(-2)
            ref_out[0, ti] = torch.einsum("hvk,hk->hv", S, qt) * scale
            if local_t + 1 == off:
                ref_ckpt[crow] = S
        ref_ht[b_idx] = S

    out_err = float((out_p.float() - ref_out).abs().max().item())
    ht_err = float((ht_p - ref_ht).abs().max().item())
    ckpt_err = float((ckpt_p - ref_ckpt).abs().max().item())
    assert out_err < 2e-3 and ht_err < 1e-4 and ckpt_err < 1e-4, (out_err, ht_err, ckpt_err)

    # 3. Also exercise gdn_wu_fp16 -> gdn_h_fp16 -> gdn_o_fp16 tensor-core chunked pipeline!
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

    # Single-chunk-per-seq (T0=64, T1=64 -> NT_total=2), compute chunk-local cumsum of gate
    g_2d = gate[0].contiguous() # [T, Hv]
    g_cumsum = torch.cat([g_2d[:64].cumsum(0), g_2d[64:].cumsum(0)], dim=0).contiguous()
    beta_2d = beta[0].contiguous()
    q_3d = q_raw[0].contiguous()
    k_3d = k_raw[0].contiguous()
    v_3d = v[0].contiguous()
    w_buf = torch.empty(T, Hv, D, device="cuda", dtype=torch.float16)
    u_buf = torch.empty(T, Hv, D, device="cuda", dtype=torch.float16)
    h_chunks = torch.empty(2, Hv, D, D, device="cuda", dtype=torch.float16)
    v_new = torch.empty(T, Hv, D, device="cuda", dtype=torch.float16)
    ht_tc = torch.empty(B, Hv, D, D, device="cuda", dtype=torch.float32)
    o_tc = torch.empty(T, Hv, D, device="cuda", dtype=torch.float16)
    chunk_indices = torch.tensor([[0, 0], [1, 0]], device="cuda", dtype=torch.int32).contiguous()
    chunk_offsets = torch.tensor([0, 1, 2], device="cuda", dtype=torch.int32).contiguous()

    assert lib.gdn_wu_fp16(
        k_3d.data_ptr(), v_3d.data_ptr(), beta_2d.data_ptr(), g_cumsum.data_ptr(),
        w_buf.data_ptr(), u_buf.data_ptr(), cu_seqlens.data_ptr(), chunk_indices.data_ptr(),
        2, T, Hv, Hq, ctypes.c_void_p(stream)) == 0
    assert lib.gdn_h_fp16(
        k_3d.data_ptr(), w_buf.data_ptr(), u_buf.data_ptr(), g_cumsum.data_ptr(),
        h0.data_ptr(), h_chunks.data_ptr(), v_new.data_ptr(), ht_tc.data_ptr(),
        cu_seqlens.data_ptr(), chunk_offsets.data_ptr(),
        0, 0, 0,
        B, T, Hv, Hq, D, ctypes.c_void_p(stream)) == 0
    assert lib.gdn_o_fp16(
        q_3d.data_ptr(), k_3d.data_ptr(), v_new.data_ptr(), h_chunks.data_ptr(),
        g_cumsum.data_ptr(), o_tc.data_ptr(), cu_seqlens.data_ptr(), chunk_indices.data_ptr(),
        scale, 2, T, Hv, Hq, D, ctypes.c_void_p(stream)) == 0
    torch.cuda.synchronize()
    tc_o_err = float((o_tc.float() - ref_out[0]).abs().max().item())
    tc_ht_err = float((ht_tc - ref_ht).abs().max().item())
    assert tc_o_err < 5e-3 and tc_ht_err < 5e-3, (tc_o_err, tc_ht_err)

    return {
        "pack_qk_max_err": pack_err,
        "packed_vs_raw_err": packed_vs_raw,
        "recurrent_out_err": out_err,
        "recurrent_ht_err": ht_err,
        "pr16_ckpt_err": ckpt_err,
        "tc_chunk_out_err": tc_o_err,
        "tc_chunk_ht_err": tc_ht_err,
    }


def build_fp8_lut() -> torch.Tensor:
    # Exact FP8 E4M3fn byte -> FP16 LUT (matching qsa.py)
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


def test_qsa_wmma_and_merge(lib: ctypes.CDLL, stream: int) -> dict:
    lib.sm75_qsa_paged_wmma.argtypes = [ctypes.POINTER(Sm75QsaPagedArgs), ctypes.c_void_p]
    lib.sm75_qsa_paged_wmma.restype = ctypes.c_int32
    lib.sm75_qsa_merge_splitk.argtypes = [ctypes.POINTER(Sm75QsaMergeSplitkArgs), ctypes.c_void_p]
    lib.sm75_qsa_merge_splitk.restype = ctypes.c_int32

    torch.manual_seed(123)
    rows, heads, kv_heads, D = 3, 8, 2, 256
    num_blocks, page_size, table_width = 8, 16, 8
    sel_width = 128 # 4 tiles of 32 -> supports num_splits=4
    softmax_scale = 1.0 / math.sqrt(D)
    output_scale = 1.0

    q = (torch.randn(rows, heads, D, device="cuda", dtype=torch.float16) * 0.3).contiguous()
    gate = (torch.randn(rows, heads, D, device="cuda", dtype=torch.float16) * 0.5).contiguous()
    block_table = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7]], device="cuda", dtype=torch.int32).contiguous()
    token_to_req = torch.zeros(rows, device="cuda", dtype=torch.int32)
    indices = torch.full((rows, sel_width + 1), -1, device="cuda", dtype=torch.int32)
    valid_counts = [96, 128, 45]
    for r, vc in enumerate(valid_counts):
        indices[r, :vc] = torch.arange(vc, device="cuda", dtype=torch.int32)
        indices[r, sel_width] = vc
    lut = build_fp8_lut()

    # Decode helper for reference check
    def run_format(name: str, kv_format: int, k_cache: torch.Tensor, v_cache: torch.Tensor, k_f32: torch.Tensor, v_f32: torch.Tensor):
        out_s1 = torch.empty(rows, heads, D, device="cuda", dtype=torch.float16)
        args1 = Sm75QsaPagedArgs(
            q=q.data_ptr(), k_cache=k_cache.data_ptr(), v_cache=v_cache.data_ptr(),
            indices=indices.data_ptr(), block_table=block_table.data_ptr(), token_to_req=token_to_req.data_ptr(),
            partial_output=0, partial_lse=0, output=out_s1.data_ptr(), output_gate=gate.data_ptr(),
            lut=lut.data_ptr() if kv_format != 0 else 0,
            softmax_scale=softmax_scale, output_scale=output_scale,
            stride_q_row=q.stride(0), stride_q_head=q.stride(1),
            stride_k_block=k_cache.stride(0), stride_k_page=k_cache.stride(1), stride_k_head=k_cache.stride(2),
            stride_v_block=v_cache.stride(0), stride_v_page=v_cache.stride(1), stride_v_head=v_cache.stride(2),
            stride_indices_row=indices.stride(0), stride_table_req=block_table.stride(0),
            stride_out_row=out_s1.stride(0), stride_out_head=out_s1.stride(1),
            stride_gate_row=gate.stride(0), stride_gate_head=gate.stride(1),
            rows=rows, num_blocks=num_blocks, num_requests=1, sel_width=sel_width,
            page_size=page_size, table_width=table_width, kv_heads=kv_heads, heads=heads,
            num_splits=1, kv_format=kv_format, return_lse=0,
        )
        assert lib.sm75_qsa_paged_wmma(ctypes.byref(args1), ctypes.c_void_p(stream)) == 0

        # Split-K = 4 + pure CUDA sm75_qsa_merge_splitk
        num_splits = 4
        p_out = torch.empty(num_splits, rows, heads, D, device="cuda", dtype=torch.float32)
        p_lse = torch.empty(num_splits, rows, heads, device="cuda", dtype=torch.float32)
        out_s4 = torch.empty(rows, heads, D, device="cuda", dtype=torch.float16)
        args4 = Sm75QsaPagedArgs(
            q=q.data_ptr(), k_cache=k_cache.data_ptr(), v_cache=v_cache.data_ptr(),
            indices=indices.data_ptr(), block_table=block_table.data_ptr(), token_to_req=token_to_req.data_ptr(),
            partial_output=p_out.data_ptr(), partial_lse=p_lse.data_ptr(), output=out_s4.data_ptr(),
            output_gate=gate.data_ptr(), lut=lut.data_ptr() if kv_format != 0 else 0,
            softmax_scale=softmax_scale, output_scale=output_scale,
            stride_q_row=q.stride(0), stride_q_head=q.stride(1),
            stride_k_block=k_cache.stride(0), stride_k_page=k_cache.stride(1), stride_k_head=k_cache.stride(2),
            stride_v_block=v_cache.stride(0), stride_v_page=v_cache.stride(1), stride_v_head=v_cache.stride(2),
            stride_indices_row=indices.stride(0), stride_table_req=block_table.stride(0),
            stride_out_row=out_s4.stride(0), stride_out_head=out_s4.stride(1),
            stride_gate_row=gate.stride(0), stride_gate_head=gate.stride(1),
            rows=rows, num_blocks=num_blocks, num_requests=1, sel_width=sel_width,
            page_size=page_size, table_width=table_width, kv_heads=kv_heads, heads=heads,
            num_splits=num_splits, kv_format=kv_format, return_lse=0,
        )
        assert lib.sm75_qsa_paged_wmma(ctypes.byref(args4), ctypes.c_void_p(stream)) == 0
        margs = Sm75QsaMergeSplitkArgs(
            partial_output=p_out.data_ptr(), partial_lse=p_lse.data_ptr(),
            output_gate=gate.data_ptr(), output=out_s4.data_ptr(), out_lse=0,
            stride_out_row=out_s4.stride(0), stride_out_head=out_s4.stride(1),
            stride_gate_row=gate.stride(0), stride_gate_head=gate.stride(1),
            rows=rows, heads=heads, num_splits=num_splits, return_lse=0,
        )
        assert lib.sm75_qsa_merge_splitk(ctypes.byref(margs), ctypes.c_void_p(stream)) == 0
        torch.cuda.synchronize()

        # Reference FP32 attention + sigmoid gate
        k_flat = k_f32.reshape(num_blocks * page_size, kv_heads, D)
        v_flat = v_f32.reshape(num_blocks * page_size, kv_heads, D)
        ref = torch.zeros(rows, heads, D, device="cuda", dtype=torch.float32)
        group = heads // kv_heads
        for r, vc in enumerate(valid_counts):
            for h in range(heads):
                kvh = h // group
                scores = (q[r, h].float() @ k_flat[:vc, kvh].T) * softmax_scale
                probs = torch.softmax(scores, dim=-1)
                att = (probs @ v_flat[:vc, kvh]) * output_scale
                ref[r, h] = att.half().float() * torch.sigmoid(gate[r, h].float())

        err_s1 = float((out_s1.float() - ref).abs().max().item())
        err_s4 = float((out_s4.float() - ref).abs().max().item())
        s1_vs_s4 = float((out_s1.float() - out_s4.float()).abs().max().item())
        assert err_s1 < 3e-3 and err_s4 < 3e-3 and s1_vs_s4 < 2e-3, (name, err_s1, err_s4, s1_vs_s4)
        return {"err_s1": err_s1, "err_s4_merged": err_s4, "s1_vs_s4": s1_vs_s4}

    res = {}
    # FP16
    k16 = (torch.randn(num_blocks, page_size, kv_heads, D, device="cuda", dtype=torch.float16) * 0.3).contiguous()
    v16 = (torch.randn(num_blocks, page_size, kv_heads, D, device="cuda", dtype=torch.float16) * 0.3).contiguous()
    res["fp16"] = run_format("fp16", 0, k16, v16, k16.float(), v16.float())

    # FP8 (realistic signed E4M3fn activations via torch.float8_e4m3fn)
    k8 = (torch.randn(num_blocks, page_size, kv_heads, D, device="cuda", dtype=torch.float32) * 0.4).to(torch.float8_e4m3fn).view(torch.uint8).contiguous()
    v8 = (torch.randn(num_blocks, page_size, kv_heads, D, device="cuda", dtype=torch.float32) * 0.4).to(torch.float8_e4m3fn).view(torch.uint8).contiguous()
    res["fp8"] = run_format("fp8", 1, k8, v8, lut[k8.long()].float(), lut[v8.long()].float())

    # NVFP4 144B (128B nibbles + 16B FP8 scale per 16 dims)
    e2m1_table = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                               -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
                              device="cuda", dtype=torch.float32)
    def make_nvfp4():
        buf = torch.empty(num_blocks, page_size, kv_heads, 144, device="cuda", dtype=torch.uint8)
        nib = torch.randint(0, 256, (num_blocks, page_size, kv_heads, 128), device="cuda", dtype=torch.uint8)
        sc = torch.randint(24, 56, (num_blocks, page_size, kv_heads, 16), device="cuda", dtype=torch.uint8) # modest positive scales
        buf[..., :128] = nib
        buf[..., 128:] = sc
        lo = e2m1_table[(nib & 0xF).long()]
        hi = e2m1_table[(nib >> 4).long()]
        vals = torch.stack([lo, hi], dim=-1).reshape(num_blocks, page_size, kv_heads, 16, 16)
        scales = lut[sc.long()].float().unsqueeze(-1)
        f32 = (vals * scales).reshape(num_blocks, page_size, kv_heads, 256)
        return buf.contiguous(), f32

    k4, k4_f32 = make_nvfp4()
    v4, v4_f32 = make_nvfp4()
    res["nvfp4_144b"] = run_format("nvfp4_144b", 2, k4, v4, k4_f32, v4_f32)
    return res


def test_humming_aot_bitexact(humming_so: Path, stream: int) -> dict:
    from humming import dtypes, ops
    from humming.config import GemmType, MmaType, WeightScale2Type
    from humming.kernel.humming import HummingKernel
    from humming.ops.weight import repack_weight

    hlib = ctypes.CDLL(str(humming_so))
    argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p,
    ]
    fn_sk = hlib.sm75_humming_nvfp4_dense_n2048_k2048
    fn_sk.argtypes = argtypes
    fn_sk.restype = ctypes.c_int32
    fn_det = hlib.sm75_humming_nvfp4_dense_det_n2048_k2048
    fn_det.argtypes = argtypes
    fn_det.restype = ctypes.c_int32

    N, K = 2048, 2048
    torch.manual_seed(99)
    raw_q = torch.randint(0, 16, (N, K), device="cuda", dtype=torch.int32)
    b_packed = repack_weight(raw_q, weight_bits=4, activation_bits=16, is_weight_packed=False)
    del raw_q
    bs_packed = (torch.rand(K // 16, N, device="cuda", dtype=torch.float32) * 0.5 + 0.1).to(torch.float8_e4m3fn).contiguous()
    bs2 = torch.tensor([0.25], device="cuda", dtype=torch.float32)

    def make_live(use_stream_k: bool):
        kl = HummingKernel(
            sm_version=75, shape_n=N, shape_k=K, num_experts=0,
            a_dtype=dtypes.float16, b_dtype=dtypes.float4e2m1, c_dtype=dtypes.float16,
            bs_dtype=dtypes.float8e4m3, weight_scale_group_size=16,
            weight_scale_2_type=WeightScale2Type.TENSOR,
            gemm_type=GemmType.DENSE, mma_type=MmaType.MMA,
            block_shape=(16, 64, 128), warp_shape=(16, 32, 64),
            num_stages=2, num_ctas_per_sm=2, use_stream_k=use_stream_k,
            use_tma=False, use_warp_spec=False, use_pdl=False,
        )
        return torch.tensor([0, 1 << 30, kl.kernel_id, 0], dtype=torch.int64, device="cpu")

    cfg_sk = make_live(True)
    cfg_det = make_live(False)
    num_sms = torch.cuda.get_device_properties(0).multi_processor_count
    locks = torch.zeros(1024, device="cuda", dtype=torch.int32)

    out = {"deterministic_nostreamk": {}, "stream_k": {}}
    for M in (1, 4, 16, 64):
        A = (torch.randn(M, K, device="cuda", dtype=torch.float16) * 0.2).contiguous()

        # 1. Deterministic (use_stream_k=False): require strict bit-for-bit equality (0.0)
        C_live_det = ops.launch_kernel(
            configs=cfg_det, inputs=A, weight=b_packed, weight_scale=bs_packed,
            weight_scale_2=bs2, locks=torch.zeros_like(locks), top_k=1, valid_shape_m=M,
        )
        C_aot_det = torch.empty(M, N, device="cuda", dtype=torch.float16)
        rc = fn_det(
            A.data_ptr(), b_packed.data_ptr(), C_aot_det.data_ptr(),
            bs_packed.data_ptr(), bs2.data_ptr(),
            0, 0, 0, 0, 0, torch.zeros_like(locks).data_ptr(),
            M, 1, num_sms, ctypes.c_void_p(stream),
        )
        assert rc == 0, f"Humming AOT det launch failed rc={rc}"
        torch.cuda.synchronize()
        diff_det = float((C_aot_det - C_live_det).abs().max().item())
        exact_det = bool(torch.equal(C_aot_det.view(torch.uint16), C_live_det.view(torch.uint16)))
        assert diff_det == 0.0 and exact_det, f"M={M}: det diff={diff_det}, exact={exact_det}"
        out["deterministic_nostreamk"][f"M={M}"] = {"max_abs_diff": diff_det, "bit_exact": exact_det}

        # 2. Stream-K (use_stream_k=True): compare against live repeat non-determinism (<= 1 FP16 ULP)
        C_sk1 = ops.launch_kernel(
            configs=cfg_sk, inputs=A, weight=b_packed, weight_scale=bs_packed,
            weight_scale_2=bs2, locks=torch.zeros_like(locks), top_k=1, valid_shape_m=M,
        )
        C_sk2 = ops.launch_kernel(
            configs=cfg_sk, inputs=A, weight=b_packed, weight_scale=bs_packed,
            weight_scale_2=bs2, locks=torch.zeros_like(locks), top_k=1, valid_shape_m=M,
        )
        C_aot_sk = torch.empty(M, N, device="cuda", dtype=torch.float16)
        rc = fn_sk(
            A.data_ptr(), b_packed.data_ptr(), C_aot_sk.data_ptr(),
            bs_packed.data_ptr(), bs2.data_ptr(),
            0, 0, 0, 0, 0, torch.zeros_like(locks).data_ptr(),
            M, 1, num_sms, ctypes.c_void_p(stream),
        )
        assert rc == 0, f"Humming AOT sk launch failed rc={rc}"
        torch.cuda.synchronize()
        live_repeat = float((C_sk1 - C_sk2).abs().max().item())
        aot_vs_live = float((C_aot_sk - C_sk1).abs().max().item())
        aot_vs_det = float((C_aot_sk - C_live_det).abs().max().item())
        max_mag = float(C_sk1.abs().max().item())
        assert aot_vs_live <= max(live_repeat * 2.0, 0.01), (M, aot_vs_live, live_repeat)
        out["stream_k"][f"M={M}"] = {
            "aot_vs_live_max_diff": aot_vs_live,
            "live_repeat_max_diff": live_repeat,
            "aot_vs_det_max_diff": aot_vs_det,
            "rel_err": round(aot_vs_live / max(max_mag, 1e-6), 6),
        }
    return out


def main() -> int:
    work = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/work")
    aot_so = work / "libvllm_sm75_aot.so"
    humming_so = work / "humming-proto" / "libhumming_sm75_proto.so"

    lib = ctypes.CDLL(str(aot_so))
    lib.sm75_aot_abi_version.restype = ctypes.c_int32
    lib.sm75_aot_verify_device.argtypes = [ctypes.c_int32]
    lib.sm75_aot_verify_device.restype = ctypes.c_int32

    abi = lib.sm75_aot_abi_version()
    dev_rc = lib.sm75_aot_verify_device(0)
    assert abi == 1, f"Unexpected ABI version: {abi}"
    assert dev_rc == 0, f"sm75_aot_verify_device(0) failed: {dev_rc}"

    stream = torch.cuda.current_stream().cuda_stream
    report = {
        "device": torch.cuda.get_device_name(0),
        "abi_version": abi,
        "verify_device_0": dev_rc,
        "topk_softmax_0b_lmem": test_topk_softmax(lib, stream),
        "gdn_forward_and_chunk": test_gdn_forward_and_chunk(lib, stream),
        "qsa_wmma_and_merge": test_qsa_wmma_and_merge(lib, stream),
        "humming_aot_vs_live": test_humming_aot_bitexact(humming_so, stream),
        "peak_vram_mib": round(torch.cuda.max_memory_allocated(0) / (1024 * 1024), 2),
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
