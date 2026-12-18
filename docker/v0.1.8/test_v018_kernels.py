#!/usr/bin/env python3
"""GPU kernel correctness & numerical equivalence tests for vLLM-SM75 v0.1.8."""
from __future__ import annotations

import os
import torch


def test_gdn_cols1_and_pr16_checkpoint() -> None:
    import flash_qla_legacy_gdn

    torch.manual_seed(42)
    B, T, Hq, Hv, D = 2, 128, 4, 8, 128
    q = torch.randn((1, B * T, Hq, D), device="cuda", dtype=torch.float16) * 0.1
    k = torch.randn((1, B * T, Hq, D), device="cuda", dtype=torch.float16) * 0.1
    v = torch.randn((1, B * T, Hv, D), device="cuda", dtype=torch.float16) * 0.1
    gate = -torch.rand((1, B * T, Hv), device="cuda", dtype=torch.float32) * 0.5
    beta = torch.rand((1, B * T, Hv), device="cuda", dtype=torch.float32) * 0.5
    h0 = torch.randn((B, Hv, D, D), device="cuda", dtype=torch.float32) * 0.05
    cu = torch.tensor([0, T, 2 * T], device="cuda", dtype=torch.int32)
    ckpt_off = torch.tensor([64, 96], device="cuda", dtype=torch.int32)
    ckpt_rows = torch.tensor([1, 0], device="cuda", dtype=torch.int32)
    ckpt_state = torch.zeros((2, Hv, D, D), device="cuda", dtype=torch.float32)

    os.environ["VLLM_QWEN4_SM75_GDN_WARPS"] = "2"
    out_w2, st_w2 = flash_qla_legacy_gdn.gdn_forward_varlen(
        q, k, v, gate, beta, h0.clone(), D**-0.5, cu, ckpt_off, ckpt_rows, ckpt_state
    )

    # Pure FP32 reference for sequence 0 (up to 64 and full 128)
    s = h0[0].clone()
    ref_out = torch.empty((T, Hv, D), device="cuda", dtype=torch.float32)
    ref_ckpt0 = None
    for t in range(T):
        g = torch.exp(gate[0, t])[:, None, None]
        bt = beta[0, t][:, None]
        qt = q[0, t].float().repeat_interleave(Hv // Hq, dim=0)
        kt = k[0, t].float().repeat_interleave(Hv // Hq, dim=0)
        vt = v[0, t].float()
        kv = torch.einsum("hcd,hd->hc", s, kt)
        delta = (vt - g.squeeze(-1) * kv) * bt
        s = g * s + delta[:, :, None] * kt[:, None, :]
        ref_out[t] = torch.einsum("hcd,hd->hc", s, qt) * (D**-0.5)
        if t + 1 == 64:
            ref_ckpt0 = s.clone()

    out_err = (out_w2[0, :T].float() - ref_out).abs().max().item()
    st_err = (st_w2[0] - s).abs().max().item()
    ckpt_err = (ckpt_state[1] - ref_ckpt0).abs().max().item()
    assert out_err < 2e-3, f"GDN output err too high: {out_err}"
    assert st_err < 1e-4, f"GDN final state err too high: {st_err}"
    assert ckpt_err < 1e-4, f"GDN PR#16 checkpoint err too high: {ckpt_err}"
    print(f"[OK] GDN COLS=1 WARPS=2 + PR#16 checkpoint: out={out_err:.2e} st={st_err:.2e} ckpt={ckpt_err:.2e}")


def test_qsa_wmma_fp8_and_nvfp4() -> None:
    from vllm.models.qwen4_exp.nvidia.ops.qsa import qsa_sparse_paged_attention

    torch.manual_seed(7)
    rows, heads, dim, page_size, num_pages = 32, 8, 256, 64, 8
    topk = 128
    k_raw = (torch.randn((num_pages, page_size, 1, dim), device="cuda", dtype=torch.float16) * 0.5).to(torch.float8_e4m3fn).view(torch.uint8)
    v_raw = (torch.randn((num_pages, page_size, 1, dim), device="cuda", dtype=torch.float16) * 0.5).to(torch.float8_e4m3fn).view(torch.uint8)
    q_fp8 = (torch.randn((rows, heads, dim), device="cuda", dtype=torch.float16) * 0.5).to(torch.float8_e4m3fn)
    block_table = torch.arange(num_pages, device="cuda", dtype=torch.int32).unsqueeze(0)
    token_to_req = torch.zeros(rows, device="cuda", dtype=torch.int32)
    idx = torch.randint(0, num_pages * page_size, (rows, topk), device="cuda", dtype=torch.int32)
    counts = torch.full((rows,), topk, device="cuda", dtype=torch.int32)
    k_scale, v_scale = 0.75, 1.25

    os.environ["VLLM_SM75_QSA_ATTN_CUDA"] = "0"
    out_ref, lse_ref = qsa_sparse_paged_attention(
        q_fp8, k_raw, v_raw, idx, block_table, token_to_req, True,
        k_scale=k_scale, v_scale=v_scale, valid_counts=counts,
        local_logical_indices=True, return_lse=True,
    )
    os.environ["VLLM_SM75_QSA_ATTN_CUDA"] = "1"
    out_wmma, lse_wmma = qsa_sparse_paged_attention(
        q_fp8, k_raw, v_raw, idx, block_table, token_to_req, True,
        k_scale=k_scale, v_scale=v_scale, valid_counts=counts,
        local_logical_indices=True, return_lse=True,
    )
    out_err = (out_wmma - out_ref).abs().max().item()
    lse_err = (lse_wmma - lse_ref).abs().max().item()
    assert out_err < 1e-2 and lse_err < 2e-2, f"QSA FP8 WMMA mismatch: out={out_err} lse={lse_err}"
    print(f"[OK] QSA FP8 WMMA vs Triton: out={out_err:.2e} lse={lse_err:.2e}")

    # Test NVFP4 144-byte KV cache path
    k_nv = torch.randint(0, 255, (num_pages, page_size, 1, 144), device="cuda", dtype=torch.uint8)
    v_nv = torch.randint(0, 255, (num_pages, page_size, 1, 144), device="cuda", dtype=torch.uint8)
    # Keep E4M3 scale bytes finite (0x38 = 1.0, 0x30 = 0.5)
    k_nv[..., 128:] = 0x38
    v_nv[..., 128:] = 0x38
    q_fp16 = torch.randn((rows, heads, dim), device="cuda", dtype=torch.float16) * 0.25
    os.environ["VLLM_SM75_QSA_ATTN_CUDA"] = "0"
    out_nv_ref, lse_nv_ref = qsa_sparse_paged_attention(
        q_fp16, k_nv, v_nv, idx, block_table, token_to_req, True,
        valid_counts=counts, local_logical_indices=True, return_lse=True, nvfp4=True,
    )
    os.environ["VLLM_SM75_QSA_ATTN_CUDA"] = "1"
    out_nv_wmma, lse_nv_wmma = qsa_sparse_paged_attention(
        q_fp16, k_nv, v_nv, idx, block_table, token_to_req, True,
        valid_counts=counts, local_logical_indices=True, return_lse=True, nvfp4=True,
    )
    nv_out_err = (out_nv_wmma - out_nv_ref).abs().max().item()
    nv_lse_err = (lse_nv_wmma - lse_nv_ref).abs().max().item()
    assert nv_out_err < 2e-2 and nv_lse_err < 2e-2, f"QSA NVFP4 WMMA mismatch: out={nv_out_err} lse={nv_lse_err}"
    print(f"[OK] QSA NVFP4 WMMA vs Triton: out={nv_out_err:.2e} lse={nv_lse_err:.2e}")

    # Test Opt 4: Decode (use_prefill_config=False) + real CUDA Graph capture/replay (M=1,4,8,32)
    from vllm.models.qwen4_exp.nvidia.ops.qsa_sm75_paged import _fp8_lut

    for is_nv in (True, False):
        _fp8_lut(torch.device("cuda"), is_nv)
    for m_dec in (1, 4, 8, 32):
        idx_d = torch.randint(0, num_pages * page_size, (m_dec, topk), device="cuda", dtype=torch.int32)
        cnt_d = torch.full((m_dec,), topk, device="cuda", dtype=torch.int32)
        t2r_d = torch.zeros(m_dec, device="cuda", dtype=torch.int32)
        q_nv_d = torch.randn((m_dec, heads, dim), device="cuda", dtype=torch.float16) * 0.25
        os.environ["VLLM_SM75_QSA_ATTN_CUDA"] = "0"
        ref_d, ref_lse_d = qsa_sparse_paged_attention(
            q_nv_d, k_nv, v_nv, idx_d, block_table, t2r_d, False,
            valid_counts=cnt_d, local_logical_indices=True, return_lse=True, nvfp4=True,
        )
        os.environ["VLLM_SM75_QSA_ATTN_CUDA"] = "1"
        _ = qsa_sparse_paged_attention(
            q_nv_d, k_nv, v_nv, idx_d, block_table, t2r_d, False,
            valid_counts=cnt_d, local_logical_indices=True, return_lse=True, nvfp4=True,
        )
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            cg_out, cg_lse = qsa_sparse_paged_attention(
                q_nv_d, k_nv, v_nv, idx_d, block_table, t2r_d, False,
                valid_counts=cnt_d, local_logical_indices=True, return_lse=True, nvfp4=True,
            )
        g.replay()
        err_d = (cg_out - ref_d).abs().max().item()
        lse_err_d = (cg_lse - ref_lse_d).abs().max().item()
        assert err_d < 2e-2 and lse_err_d < 2e-2, f"QSA NVFP4 WMMA decode CG M={m_dec} mismatch: {err_d}, {lse_err_d}"
    print("[OK] QSA NVFP4 WMMA Decode CUDA Graph capture/replay (M=1,4,8,32) parity vs Triton")


def test_qsa_indexer_cublas() -> None:
    import time
    from vllm.models.qwen4_exp.nvidia.ops.qsa_indexer import _prefill_logits, _prefill_logits_cublas

    torch.manual_seed(11)
    rows, heads, dim, page_size, num_pages = 300, 4, 128, 64, 16
    width = num_pages * page_size
    q = torch.randn((rows, heads, dim), device="cuda", dtype=torch.float16) * 0.2
    k_cache = torch.randn((num_pages, page_size, 1, dim), device="cuda", dtype=torch.float16) * 0.2
    page_table = torch.arange(num_pages, device="cuda", dtype=torch.int32).unsqueeze(0)
    qsl = torch.tensor([0, rows], device="cuda", dtype=torch.int32)
    vis = torch.full((rows,), width, device="cuda", dtype=torch.int32)
    ws_ref = torch.empty(rows * width, device="cuda", dtype=torch.float32)
    ws_cb = torch.empty(rows * width, device="cuda", dtype=torch.float32)

    ref = _prefill_logits(q, k_cache, page_table, qsl, vis, ws_ref, rows, width, 0, rows)
    cb = ws_cb.view(rows, width)
    for fp16_flag in ("0", "1"):
        os.environ["VLLM_SM75_QSA_INDEXER_FP16_SCORES"] = fp16_flag
        _prefill_logits_cublas(q, k_cache, page_table, [0, rows], vis.tolist(), cb, 0, rows)
        err = (cb - ref).abs().max().item()
        assert err < (3e-2 if fp16_flag == "1" else 2e-2), f"QSA Indexer cuBLAS (fp16={fp16_flag}) mismatch: {err}"
        ref_top = ref.topk(128, dim=-1).indices
        cb_top = cb.topk(128, dim=-1).indices
        overlap = sum(len(set(a.tolist()) & set(b.tolist())) for a, b in zip(ref_top, cb_top)) / (rows * 128)
        assert overlap >= 0.99, f"QSA Indexer FP16 top-128 overlap too low: {overlap:.4f}"
        print(f"[OK] QSA Indexer cuBLAS (fp16_scores={fp16_flag}) vs Triton: max_abs={err:.2e} top128_recall={overlap:.4f}")
    os.environ.pop("VLLM_SM75_QSA_INDEXER_FP16_SCORES", None)

    # Speed comparison at 32K compressed columns (256 rows x 4096 cols)
    rows_b, pages_b = 256, 64
    w_b = pages_b * page_size
    qb = torch.randn((rows_b, heads, dim), device="cuda", dtype=torch.float16) * 0.2
    kb = torch.randn((pages_b, page_size, 1, dim), device="cuda", dtype=torch.float16) * 0.2
    ptb = torch.arange(pages_b, device="cuda", dtype=torch.int32).unsqueeze(0)
    vis_b = [w_b] * rows_b
    out_b = torch.empty((rows_b, w_b), device="cuda", dtype=torch.float32)
    timings = {}
    for flag in ("0", "1"):
        os.environ["VLLM_SM75_QSA_INDEXER_FP16_SCORES"] = flag
        for _ in range(3):
            _prefill_logits_cublas(qb, kb, ptb, [0, rows_b], vis_b, out_b, 0, rows_b)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(20):
            _prefill_logits_cublas(qb, kb, ptb, [0, rows_b], vis_b, out_b, 0, rows_b)
        torch.cuda.synchronize()
        timings[flag] = (time.perf_counter() - t0) * 1000 / 20
    os.environ.pop("VLLM_SM75_QSA_INDEXER_FP16_SCORES", None)
    print(f"[BENCH] QSA Indexer cuBLAS (256x4096): fp32={timings['0']:.3f} ms vs fp16_fused={timings['1']:.3f} ms ({timings['0']/timings['1']:.2f}x)")


def test_gdn_tc_v035_checkpoints_and_speed() -> None:
    import time
    import flash_qla_legacy_gdn
    from vllm.third_party.flash_linear_attention.ops import chunk as fla_chunk
    from vllm.third_party.flash_linear_attention.ops import sm75_gdn_tc
    from vllm.third_party.flash_linear_attention.ops.index import (
        prepare_chunk_indices,
        prepare_chunk_offsets,
    )

    torch.manual_seed(123)
    # 4 variable-length sequences testing: o_c=0 (skip), o_c=64 (mid), o_c=128 (mid), o_c=96 (non-multiple skip)
    seqlens = [128, 192, 256, 160]
    T = sum(seqlens)
    N, Hg, H, K, V = len(seqlens), 4, 8, 128, 128
    q = torch.randn((1, T, Hg, K), device="cuda", dtype=torch.float16) * 0.1
    k = torch.randn((1, T, Hg, K), device="cuda", dtype=torch.float16) * 0.1
    v = torch.randn((1, T, H, V), device="cuda", dtype=torch.float16) * 0.1
    g = -torch.rand((1, T, H), device="cuda", dtype=torch.float32) * 0.4
    beta = torch.rand((1, T, H), device="cuda", dtype=torch.float32) * 0.5
    h0 = torch.randn((N, H, V, K), device="cuda", dtype=torch.float32) * 0.05
    cu = torch.tensor([0, 128, 320, 576, 736], device="cuda", dtype=torch.int32)
    ci = prepare_chunk_indices(cu, 64)
    co = prepare_chunk_offsets(cu, 64)
    ckpt_off = torch.tensor([0, 64, 128, 96], device="cuda", dtype=torch.int32)

    # 1. Stock Triton reference (before installing gdn_tc)
    sentinel = -7.25
    ref_ckpt_fp32 = torch.full((N, H, V, K), sentinel, device="cuda", dtype=torch.float32)
    ref_out, ref_st = fla_chunk.chunk_gated_delta_rule(
        q=q, k=k, v=v, g=g, beta=beta, initial_state=h0.clone(),
        output_final_state=True, cu_seqlens=cu, chunk_indices=ci, chunk_offsets=co,
        checkpoint_state=ref_ckpt_fp32, checkpoint_offsets=ckpt_off,
    )
    ref_ckpt_fp16 = torch.full((N, H, V, K), sentinel, device="cuda", dtype=torch.float16)
    fla_chunk.chunk_gated_delta_rule(
        q=q, k=k, v=v, g=g, beta=beta, initial_state=h0.clone(),
        output_final_state=False, cu_seqlens=cu, chunk_indices=ci, chunk_offsets=co,
        checkpoint_state=ref_ckpt_fp16, checkpoint_offsets=ckpt_off,
    )

    # 2. Install SM75 gdn_tc and compare FP32 & FP16 checkpoint export + untouched sentinel rows
    assert sm75_gdn_tc.install() is True
    tc_ckpt_fp32 = torch.full((N, H, V, K), sentinel, device="cuda", dtype=torch.float32)
    tc_out, tc_st = fla_chunk.chunk_gated_delta_rule(
        q=q, k=k, v=v, g=g, beta=beta, initial_state=h0.clone(),
        output_final_state=True, cu_seqlens=cu, chunk_indices=ci, chunk_offsets=co,
        checkpoint_state=tc_ckpt_fp32, checkpoint_offsets=ckpt_off,
    )
    tc_ckpt_fp16 = torch.full((N, H, V, K), sentinel, device="cuda", dtype=torch.float16)
    fla_chunk.chunk_gated_delta_rule(
        q=q, k=k, v=v, g=g, beta=beta, initial_state=h0.clone(),
        output_final_state=False, cu_seqlens=cu, chunk_indices=ci, chunk_offsets=co,
        checkpoint_state=tc_ckpt_fp16, checkpoint_offsets=ckpt_off,
    )

    out_err = (tc_out.float() - ref_out.float()).abs().max().item()
    st_err = (tc_st - ref_st).abs().max().item()
    ckpt32_err = (tc_ckpt_fp32[1:3] - ref_ckpt_fp32[1:3]).abs().max().item()
    ckpt16_err = (tc_ckpt_fp16[1:3].float() - ref_ckpt_fp16[1:3].float()).abs().max().item()
    # Rows 0 (o_c=0) and 3 (o_c=96, non-multiple of 64) must remain untouched sentinel
    assert (tc_ckpt_fp32[0] == sentinel).all() and (tc_ckpt_fp32[3] == sentinel).all()
    assert (tc_ckpt_fp16[0] == sentinel).all() and (tc_ckpt_fp16[3] == sentinel).all()
    assert out_err < 2e-3 and st_err < 2e-3 and ckpt32_err < 2e-3 and ckpt16_err < 3e-3, (
        f"gdn_tc mismatch: out={out_err} st={st_err} ckpt32={ckpt32_err} ckpt16={ckpt16_err}"
    )
    print(
        f"[OK] GDN_TC v0.35 checkpoint parity vs Triton: "
        f"out={out_err:.2e} st={st_err:.2e} ckpt32={ckpt32_err:.2e} ckpt16={ckpt16_err:.2e}"
    )

    # 3. Single-layer 4096-token kernel speed check: gdn_tc vs flashqla_legacy
    L = 4096
    qb = torch.randn((1, L, Hg, K), device="cuda", dtype=torch.float16) * 0.1
    kb = torch.randn((1, L, Hg, K), device="cuda", dtype=torch.float16) * 0.1
    vb = torch.randn((1, L, H, V), device="cuda", dtype=torch.float16) * 0.1
    gb = -torch.rand((1, L, H), device="cuda", dtype=torch.float32) * 0.2
    bb = torch.rand((1, L, H), device="cuda", dtype=torch.float32) * 0.5
    h0b = torch.zeros((1, H, V, K), device="cuda", dtype=torch.float32)
    cub = torch.tensor([0, L], device="cuda", dtype=torch.int32)
    cib = prepare_chunk_indices(cub, 64)
    cob = prepare_chunk_offsets(cub, 64)
    for _ in range(3):
        fla_chunk.chunk_gated_delta_rule(qb, kb, vb, gb, bb, initial_state=h0b, output_final_state=True, cu_seqlens=cub, chunk_indices=cib, chunk_offsets=cob)
        flash_qla_legacy_gdn.gdn_forward_varlen(qb, kb, vb, gb, bb, h0b.clone(), K**-0.5, cub)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(20):
        fla_chunk.chunk_gated_delta_rule(qb, kb, vb, gb, bb, initial_state=h0b, output_final_state=True, cu_seqlens=cub, chunk_indices=cib, chunk_offsets=cob)
    torch.cuda.synchronize()
    tc_ms = (time.perf_counter() - t0) * 1000 / 20
    t0 = time.perf_counter()
    for _ in range(20):
        flash_qla_legacy_gdn.gdn_forward_varlen(qb, kb, vb, gb, bb, h0b.clone(), K**-0.5, cub)
    torch.cuda.synchronize()
    qla_ms = (time.perf_counter() - t0) * 1000 / 20
    print(f"[BENCH] 1-layer 4096-tok GDN prefill: gdn_tc={tc_ms:.3f} ms vs flashqla_legacy={qla_ms:.3f} ms ({qla_ms / tc_ms:.2f}x)")


def test_qsa_fp8_lut_and_moe_token_alpha_zero_sync() -> None:
    from vllm.models.qwen4_exp.nvidia.ops.qsa_sm75_paged import _fp8_lut
    from vllm.model_executor.layers.fused_moe.router.fused_topk_router import apply_topk_norm_calibration_
    from vllm.model_executor.layers.fused_moe.router import sm75_topk_softmax
    from vllm.utils import gpu_sync_debug

    cpu_codes = torch.arange(256, dtype=torch.int16, device="cpu")
    ref_fp8 = ((cpu_codes & 0x80) << 8) | ((cpu_codes & 0x78) << 7) | ((cpu_codes & 7) << 7)
    ref_nvfp4 = cpu_codes.to(torch.uint8).view(torch.float8_e4m3fn).half()

    torch.manual_seed(99)
    logits_gpu = torch.randn((16, 256), device="cuda", dtype=torch.float16)
    probs_ref = torch.softmax(logits_gpu.float(), dim=-1)
    top_p4, top_i4 = probs_ref.topk(4, dim=-1, sorted=True)
    top_p16, top_i16 = probs_ref.topk(16, dim=-1, sorted=True)
    sum_t8 = probs_ref.topk(8, dim=-1).values.sum(dim=-1, keepdim=True)
    ref_k4 = top_p4 / sum_t8
    ref_k16 = top_p16 / sum_t8
    alpha16_cap = (top_p16.sum(dim=-1, keepdim=True) / sum_t8).clamp_max(1.25)
    ref_k16_cap = (top_p16 / top_p16.sum(dim=-1, keepdim=True)) * alpha16_cap

    w_k4 = top_p4 / top_p4.sum(dim=-1, keepdim=True)
    w_k16 = top_p16 / top_p16.sum(dim=-1, keepdim=True)
    fw_k4 = torch.empty((16, 4), device="cuda", dtype=torch.float32)
    fi_k4 = torch.empty((16, 4), device="cuda", dtype=torch.int32)
    fw_k16 = torch.empty((16, 16), device="cuda", dtype=torch.float32)
    fi_k16 = torch.empty((16, 16), device="cuda", dtype=torch.int32)
    fw_k16_cap = torch.empty((16, 16), device="cuda", dtype=torch.float32)
    fi_k16_cap = torch.empty((16, 16), device="cuda", dtype=torch.int32)

    os.environ["VLLM_GPU_SYNC_CHECK"] = "error"
    gpu_sync_debug.enable_gpu_sync_check()
    _fp8_lut.cache_clear()
    lut_fp8 = _fp8_lut(torch.device("cuda"), False)
    lut_nvfp4 = _fp8_lut(torch.device("cuda"), True)
    apply_topk_norm_calibration_(w_k4, logits_gpu, 4, 8, renormalize=True, scoring_func="softmax")
    apply_topk_norm_calibration_(w_k16, logits_gpu, 16, 8, renormalize=True, scoring_func="softmax")
    sm75_topk_softmax.fused_topk_softmax_token_alpha(fw_k4, fi_k4, logits_gpu, 8, 0.0)
    sm75_topk_softmax.fused_topk_softmax_token_alpha(fw_k16, fi_k16, logits_gpu, 8, 0.0)
    sm75_topk_softmax.fused_topk_softmax_token_alpha(fw_k16_cap, fi_k16_cap, logits_gpu, 8, 1.25)
    with gpu_sync_debug.gpu_sync_allowed():
        assert torch.equal(lut_fp8.view(torch.int16).cpu(), ref_fp8), "QSA FP8 LUT mismatch"
        finite = torch.isfinite(ref_nvfp4)
        assert torch.equal(lut_nvfp4.view(torch.int16).cpu()[finite], ref_nvfp4.view(torch.int16)[finite]), (
            "QSA NVFP4 LUT finite entries mismatch"
        )
        assert (w_k4 - ref_k4).abs().max().item() < 1e-5, "token_alpha k=4 GPU mismatch"
        assert (w_k16 - ref_k16).abs().max().item() < 1e-5, "token_alpha k=16 GPU mismatch"
        # Tie-safe check: selected logits match exactly & expert sets match (CUDA topk tie order is non-deterministic)
        assert torch.equal(logits_gpu.gather(1, fi_k4.long()), logits_gpu.gather(1, top_i4)), "fused k=4 logits mismatch"
        assert torch.equal(logits_gpu.gather(1, fi_k16.long()), logits_gpu.gather(1, top_i16)), "fused k=16 logits mismatch"
        for r in range(logits_gpu.shape[0]):
            assert set(fi_k4[r].tolist()) == set(top_i4[r].tolist()), f"fused k=4 id set mismatch row {r}"
            assert set(fi_k16[r].tolist()) == set(top_i16[r].tolist()), f"fused k=16 id set mismatch row {r}"
        assert (fw_k4 - ref_k4).abs().max().item() < 1e-5, "fused sm75_topk_softmax k=4 weights mismatch"
        assert (fw_k16 - ref_k16).abs().max().item() < 1e-5, "fused sm75_topk_softmax k=16 weights mismatch"
        assert (fw_k16_cap - ref_k16_cap).abs().max().item() < 1e-5, "fused sm75_topk_softmax alpha_max cap mismatch"
    print("[OK] QSA _fp8_lut + Fused sm75_topk_softmax token_alpha (k=4/k=16/cap) zero-sync under VLLM_GPU_SYNC_CHECK=error")


def main() -> None:
    test_gdn_cols1_and_pr16_checkpoint()
    test_qsa_wmma_fp8_and_nvfp4()
    test_qsa_indexer_cublas()
    test_gdn_tc_v035_checkpoints_and_speed()
    test_qsa_fp8_lut_and_moe_token_alpha_zero_sync()
    print("[ALL PASS] v0.1.8 GPU kernel equivalence checks passed.")


if __name__ == "__main__":
    main()
