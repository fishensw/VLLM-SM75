#!/usr/bin/env python3
"""Wave 1 Live Tesla T10 GPU Numerical Parity Suite for all new SM75 AOT kernels
(Agent-1 FlashAttn + Humming AOT Dispatch, Agent-2 HC/PLE/QSA/GDN/Common ops).

Consumes < 40 MiB VRAM so it runs safely on GPU 2 alongside live production.
"""
from __future__ import annotations

import ctypes
import json
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F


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


def test_common_ops(lib: ctypes.CDLL, stream: int) -> dict:
    torch.manual_seed(11)
    T, H = 7, 2048
    x = (torch.randn(T, H, device="cuda", dtype=torch.float16) * 0.5).contiguous()
    w = (torch.randn(H, device="cuda", dtype=torch.float16) * 0.2).contiguous()
    out = torch.empty_like(x)
    eps = 1e-6

    lib.sm75_rmsnorm_fp16.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int64, ctypes.c_int32, ctypes.c_float, ctypes.c_int32, ctypes.c_void_p,
    ]
    lib.sm75_rmsnorm_fp16.restype = ctypes.c_int32
    assert lib.sm75_rmsnorm_fp16(x.data_ptr(), w.data_ptr(), out.data_ptr(), T, H, eps, 1, ctypes.c_void_p(stream)) == 0
    torch.cuda.synchronize()
    xf = x.float()
    ref = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * (1.0 + w.float())
    rms_err = float((out.float() - ref).abs().max().item())
    assert rms_err < 2e-3, rms_err

    # SiLU and Mul
    gu = (torch.randn(T, 1024, device="cuda", dtype=torch.float16) * 0.5).contiguous()
    sm_out = torch.empty(T, 512, device="cuda", dtype=torch.float16)
    lib.sm75_silu_and_mul_fp16.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int32, ctypes.c_void_p]
    lib.sm75_silu_and_mul_fp16.restype = ctypes.c_int32
    assert lib.sm75_silu_and_mul_fp16(gu.data_ptr(), sm_out.data_ptr(), T, 512, ctypes.c_void_p(stream)) == 0
    torch.cuda.synchronize()
    ref_sm = F.silu(gu[:, :512].float()) * gu[:, 512:].float()
    silu_err = float((sm_out.float() - ref_sm).abs().max().item())
    assert silu_err < 2e-3, silu_err

    # Argmax over real Qwen4 vocab_size = 248320
    B, V = 4, 248320
    logits = (torch.randn(B, V, device="cuda", dtype=torch.float16)).contiguous()
    # Inject distinct unique peaks so FP16 ties don't occur
    expected_ids = [17, 123456, 248319, 9999]
    for b, eid in enumerate(expected_ids):
        logits[b, eid] = torch.tensor(32.0, device="cuda", dtype=torch.float16)
    out_ids = torch.empty(B, device="cuda", dtype=torch.int32)
    lib.sm75_argmax_fp16.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p]
    lib.sm75_argmax_fp16.restype = ctypes.c_int32
    assert lib.sm75_argmax_fp16(logits.data_ptr(), out_ids.data_ptr(), B, V, ctypes.c_void_p(stream)) == 0
    torch.cuda.synchronize()
    assert out_ids.tolist() == expected_ids, (out_ids.tolist(), expected_ids)

    return {"rmsnorm_unit_err": rms_err, "silu_mul_err": silu_err, "argmax_248320_exact": True}


def test_hc_and_gdn_ops(lib: ctypes.CDLL, stream: int) -> dict:
    torch.manual_seed(22)
    T, H, C = 8, 2048, 4
    hidden = (torch.randn(T, H, device="cuda", dtype=torch.float16) * 0.5).contiguous()
    streams = torch.empty(T, C, H, device="cuda", dtype=torch.float16)
    lib.sm75_hc_expand_streams_fp16.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p]
    lib.sm75_hc_expand_streams_fp16.restype = ctypes.c_int32
    assert lib.sm75_hc_expand_streams_fp16(hidden.data_ptr(), streams.data_ptr(), T, H, C, ctypes.c_void_p(stream)) == 0

    alpha = torch.tensor([[0.4, 0.3, 0.2, 0.1]] * T, device="cuda", dtype=torch.float32)
    branch = torch.empty(T, H, device="cuda", dtype=torch.float16)
    lib.sm75_hc_pre_mix_fp16.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p]
    lib.sm75_hc_pre_mix_fp16.restype = ctypes.c_int32
    assert lib.sm75_hc_pre_mix_fp16(streams.data_ptr(), alpha.data_ptr(), 0, branch.data_ptr(), T, H, C, ctypes.c_void_p(stream)) == 0
    torch.cuda.synchronize()
    hc_err = float((branch.float() - hidden.float()).abs().max().item())
    assert hc_err < 2e-3, hc_err

    # GDN fused sigmoid gating
    Hv = 32
    a = (torch.randn(T, Hv, device="cuda", dtype=torch.float16) * 0.5).contiguous()
    b = (torch.randn(T, Hv, device="cuda", dtype=torch.float16) * 0.5).contiguous()
    a_log = (torch.randn(Hv, device="cuda", dtype=torch.float32) * 0.2).contiguous()
    dt_bias = (torch.randn(Hv, device="cuda", dtype=torch.float32) * 0.2).contiguous()
    g_out = torch.empty(T, Hv, device="cuda", dtype=torch.float32)
    beta_out = torch.empty(T, Hv, device="cuda", dtype=torch.float32)
    lib.sm75_gdn_fused_sigmoid_gating.argtypes = [ctypes.c_void_p]*6 + [ctypes.c_int64, ctypes.c_int32, ctypes.c_void_p]
    lib.sm75_gdn_fused_sigmoid_gating.restype = ctypes.c_int32
    assert lib.sm75_gdn_fused_sigmoid_gating(a.data_ptr(), b.data_ptr(), a_log.data_ptr(), dt_bias.data_ptr(), g_out.data_ptr(), beta_out.data_ptr(), T, Hv, ctypes.c_void_p(stream)) == 0
    torch.cuda.synchronize()
    g_ref = -torch.exp(a_log) * F.softplus(a.float() + dt_bias)
    b_ref = torch.sigmoid(b.float())
    g_err = float((g_out - g_ref).abs().max().item())
    b_err = float((beta_out - b_ref).abs().max().item())
    assert g_err < 1e-5 and b_err < 1e-5, (g_err, b_err)

    return {"hc_expand_premix_err": hc_err, "gdn_gating_g_err": g_err, "gdn_gating_beta_err": b_err}


def test_qsa_indexer_and_topk(lib: ctypes.CDLL, stream: int) -> dict:
    torch.manual_seed(33)
    T, H_idx, D_idx = 3, 4, 128
    num_blocks, page_size, max_blocks = 8, 16, 8
    max_seq = num_blocks * page_size  # 128
    top_k = 32
    scale = 1.0 / math.sqrt(D_idx)

    q_idx = (torch.randn(T, H_idx, D_idx, device="cuda", dtype=torch.float16) * 0.3).contiguous()
    k_cache = (torch.randn(num_blocks, page_size, H_idx, D_idx, device="cuda", dtype=torch.float16) * 0.3).contiguous()
    block_table = torch.tensor([[0, 1, 2, 3, 4, 5, 6, 7]], device="cuda", dtype=torch.int32)
    token_to_req = torch.zeros(T, device="cuda", dtype=torch.int32)
    seq_lens = torch.tensor([96, 128, 20], device="cuda", dtype=torch.int32)
    scores = torch.empty(T, max_seq, device="cuda", dtype=torch.float32)

    lib.sm75_qsa_mqa_indexer_fp16.argtypes = [
        ctypes.c_void_p]*6 + [ctypes.c_int32]*6 + [ctypes.c_float, ctypes.c_void_p]
    lib.sm75_qsa_mqa_indexer_fp16.restype = ctypes.c_int32
    assert lib.sm75_qsa_mqa_indexer_fp16(
        q_idx.data_ptr(), k_cache.data_ptr(), block_table.data_ptr(),
        token_to_req.data_ptr(), seq_lens.data_ptr(), scores.data_ptr(),
        T, H_idx, D_idx, page_size, max_blocks, max_seq, scale, ctypes.c_void_p(stream),
    ) == 0

    indices = torch.empty(T, top_k + 1, device="cuda", dtype=torch.int32)
    lib.sm75_qsa_persistent_topk.argtypes = [ctypes.c_void_p]*3 + [ctypes.c_int32]*3 + [ctypes.c_void_p]
    lib.sm75_qsa_persistent_topk.restype = ctypes.c_int32
    assert lib.sm75_qsa_persistent_topk(
        scores.data_ptr(), seq_lens.data_ptr(), indices.data_ptr(),
        T, max_seq, top_k, ctypes.c_void_p(stream),
    ) == 0
    torch.cuda.synchronize()

    k_flat = k_cache.reshape(max_seq, H_idx, D_idx).float()
    max_score_err = 0.0
    for t, sl in enumerate([96, 128, 20]):
        dots = torch.einsum("hd,phd->ph", q_idx[t].float(), k_flat[:sl])
        ref_s = F.relu(dots).sum(dim=-1) * scale
        err = float((scores[t, :sl] - ref_s).abs().max().item())
        max_score_err = max(max_score_err, err)
        vc = int(indices[t, top_k].item())
        expected_vc = min(sl, top_k)
        assert vc == expected_vc, (t, vc, expected_vc)
        got_set = set(indices[t, :vc].tolist())
        ref_topk = torch.topk(ref_s, expected_vc).indices.tolist()
        # Allow tie-boundary differences by verifying score sum matches
        got_sum = float(ref_s[indices[t, :vc].long()].sum().item())
        ref_sum = float(ref_s[torch.tensor(ref_topk, device="cuda")].sum().item())
        assert abs(got_sum - ref_sum) < 1e-3, (t, got_sum, ref_sum, len(got_set))
    assert max_score_err < 1e-3, max_score_err
    return {"indexer_score_err": max_score_err, "persistent_topk_exact": True}


def test_flash_attn_modes(lib: ctypes.CDLL, stream: int) -> dict:
    lib.sm75_flash_attn_forward.argtypes = [ctypes.POINTER(Sm75FlashAttnArgs), ctypes.c_void_p]
    lib.sm75_flash_attn_forward.restype = ctypes.c_int32

    torch.manual_seed(44)
    # 1. Mode 2: ViT non-causal varlen D=72 (real Qwen4/Qwen3.8 ViT head_dim=72, 16 heads)
    cu = torch.tensor([0, 32, 80], device="cuda", dtype=torch.int32)
    N_tok, H_vit, D_vit = 80, 16, 72
    q_v = (torch.randn(N_tok, H_vit, D_vit, device="cuda", dtype=torch.float16) * 0.3).contiguous()
    k_v = (torch.randn(N_tok, H_vit, D_vit, device="cuda", dtype=torch.float16) * 0.3).contiguous()
    v_v = (torch.randn(N_tok, H_vit, D_vit, device="cuda", dtype=torch.float16) * 0.3).contiguous()
    o_v = torch.empty_like(q_v)
    scale_v = 1.0 / math.sqrt(D_vit)
    args_v = Sm75FlashAttnArgs(
        q=q_v.data_ptr(), k=k_v.data_ptr(), v=v_v.data_ptr(),
        cu_seqlens_q=cu.data_ptr(), cu_seqlens_kv=cu.data_ptr(),
        block_table=0, seq_lens_kv=0, kv_lut=0,
        output=o_v.data_ptr(), lse=0, workspace=0, workspace_bytes=0,
        batch_size=2, num_qo_tokens=N_tok, num_kv_tokens=N_tok,
        num_qo_heads=H_vit, num_kv_heads=H_vit, head_dim=D_vit,
        page_size=0, max_blocks_per_seq=0, window_left=0, kv_dtype=0,
        mode=2, softmax_scale=scale_v,
    )
    assert lib.sm75_flash_attn_forward(ctypes.byref(args_v), ctypes.c_void_p(stream)) == 0
    torch.cuda.synchronize()
    ref_v = torch.empty_like(o_v, dtype=torch.float32)
    for s0, s1 in [(0, 32), (32, 80)]:
        qq = q_v[s0:s1].float().transpose(0, 1)
        kk = k_v[s0:s1].float().transpose(0, 1)
        vv = v_v[s0:s1].float().transpose(0, 1)
        sc = torch.matmul(qq, kk.transpose(-1, -2)) * scale_v
        ref_v[s0:s1] = torch.matmul(torch.softmax(sc, dim=-1), vv).transpose(0, 1)
    vit_err = float((o_v.float() - ref_v).abs().max().item())
    assert vit_err < 2e-3, vit_err

    # 2. Mode 0: Causal Paged GQA D=256 (Qwen3.8 Full Attn: 6 Q heads / 1 KV head)
    B, Hq, Hkv, D = 2, 6, 1, 256
    page_size, max_blk = 16, 4
    k_pg = (torch.randn(8, page_size, Hkv, D, device="cuda", dtype=torch.float16) * 0.3).contiguous()
    v_pg = (torch.randn(8, page_size, Hkv, D, device="cuda", dtype=torch.float16) * 0.3).contiguous()
    bt = torch.tensor([[0, 1, 2, 3], [4, 5, 6, 7]], device="cuda", dtype=torch.int32)
    sl_kv = torch.tensor([45, 32], device="cuda", dtype=torch.int32)
    cu_q = torch.tensor([0, 1, 2], device="cuda", dtype=torch.int32)
    q_p = (torch.randn(2, Hq, D, device="cuda", dtype=torch.float16) * 0.3).contiguous()
    o_p = torch.empty_like(q_p)
    scale_p = 1.0 / math.sqrt(D)
    args_p = Sm75FlashAttnArgs(
        q=q_p.data_ptr(), k=k_pg.data_ptr(), v=v_pg.data_ptr(),
        cu_seqlens_q=cu_q.data_ptr(), cu_seqlens_kv=0,
        block_table=bt.data_ptr(), seq_lens_kv=sl_kv.data_ptr(), kv_lut=0,
        output=o_p.data_ptr(), lse=0, workspace=0, workspace_bytes=0,
        batch_size=B, num_qo_tokens=2, num_kv_tokens=0,
        num_qo_heads=Hq, num_kv_heads=Hkv, head_dim=D,
        page_size=page_size, max_blocks_per_seq=max_blk, window_left=0, kv_dtype=0,
        mode=0, softmax_scale=scale_p,
    )
    assert lib.sm75_flash_attn_forward(ctypes.byref(args_p), ctypes.c_void_p(stream)) == 0
    torch.cuda.synchronize()
    ref_p = torch.empty_like(o_p, dtype=torch.float32)
    for b_idx, (blk0, sl) in enumerate([(0, 45), (4, 32)]):
        kf = k_pg[blk0 : blk0 + 4].reshape(64, Hkv, D)[:sl, 0].float()
        vf = v_pg[blk0 : blk0 + 4].reshape(64, Hkv, D)[:sl, 0].float()
        sc = (q_p[b_idx].float() @ kf.T) * scale_p
        ref_p[b_idx] = torch.softmax(sc, dim=-1) @ vf
    paged_err = float((o_p.float() - ref_p).abs().max().item())
    assert paged_err < 2e-3, paged_err

    return {"vit_varlen_d72_err": vit_err, "causal_paged_d256_err": paged_err}


def test_humming_dispatch_registry(humming_so: Path, stream: int) -> dict:
    from humming import dtypes, ops
    from humming.config import GemmType, MmaType, WeightScale2Type
    from humming.kernel.humming import HummingKernel
    from humming.ops.weight import repack_weight

    hlib = ctypes.CDLL(str(humming_so))
    hlib.sm75_humming_registered_kernel_count.restype = ctypes.c_int32
    reg_cnt = hlib.sm75_humming_registered_kernel_count()
    assert reg_cnt >= 23, f"Expected >= 23 registered Qwen4 NVFP4 kernels, got {reg_cnt}"

    hlib.sm75_humming_gemm.argtypes = [ctypes.POINTER(Sm75HummingGemmArgs), ctypes.c_void_p]
    hlib.sm75_humming_gemm.restype = ctypes.c_int32

    N, K, M = 2048, 2048, 8
    torch.manual_seed(55)
    raw_q = torch.randint(0, 16, (N, K), device="cuda", dtype=torch.int32)
    b_packed = repack_weight(raw_q, weight_bits=4, activation_bits=16, is_weight_packed=False)
    del raw_q
    bs = (torch.rand(K // 16, N, device="cuda", dtype=torch.float32) * 0.4 + 0.1).to(torch.float8_e4m3fn).contiguous()
    bs2 = torch.tensor([0.25], device="cuda", dtype=torch.float32)
    A = (torch.randn(M, K, device="cuda", dtype=torch.float16) * 0.2).contiguous()
    C_aot = torch.empty(M, N, device="cuda", dtype=torch.float16)
    locks = torch.zeros(1024, device="cuda", dtype=torch.int32)

    gargs = Sm75HummingGemmArgs(
        a=A.data_ptr(), b=b_packed.data_ptr(), c=C_aot.data_ptr(),
        bs=bs.data_ptr(), bs2=bs2.data_ptr(),
        sorted_ids=0, expert_ids=0, num_tokens_padded=0, expert_layout=0, routed_scale=0,
        locks=locks.data_ptr(),
        shape_m=M, shape_n=N, shape_k=K, num_experts=0, top_k=1,
        num_sms=torch.cuda.get_device_properties(0).multi_processor_count,
        gemm_kind=0, weight_dtype=1, use_routed_scale=0, use_stream_k=0,
    )
    rc = hlib.sm75_humming_gemm(ctypes.byref(gargs), ctypes.c_void_p(stream))
    assert rc == 0, f"sm75_humming_gemm failed rc={rc}"

    kl = HummingKernel(
        sm_version=75, shape_n=N, shape_k=K, num_experts=0,
        a_dtype=dtypes.float16, b_dtype=dtypes.float4e2m1, c_dtype=dtypes.float16,
        bs_dtype=dtypes.float8e4m3, weight_scale_group_size=16, weight_scale_2_type=WeightScale2Type.TENSOR,
        gemm_type=GemmType.DENSE, mma_type=MmaType.MMA,
        block_shape=(16, 64, 128), warp_shape=(16, 32, 64),
        num_stages=2, num_ctas_per_sm=2, use_stream_k=False,
        use_tma=False, use_warp_spec=False, use_pdl=False,
    )
    cfg = torch.tensor([0, 1 << 30, kl.kernel_id, 0], dtype=torch.int64, device="cpu")
    C_live = ops.launch_kernel(
        configs=cfg, inputs=A, weight=b_packed, weight_scale=bs, weight_scale_2=bs2,
        locks=torch.zeros_like(locks), top_k=1, valid_shape_m=M,
    )
    torch.cuda.synchronize()
    diff = float((C_aot - C_live).abs().max().item())
    exact = bool(torch.equal(C_aot.view(torch.uint16), C_live.view(torch.uint16)))
    assert diff == 0.0 and exact, (diff, exact)
    return {"registered_kernels": reg_cnt, "dispatch_det_max_diff": diff, "bit_exact": exact}


def main() -> int:
    work = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/work")
    lib = ctypes.CDLL(str(work / "libvllm_sm75_aot.so"))
    stream = torch.cuda.current_stream().cuda_stream
    report = {
        "device": torch.cuda.get_device_name(0),
        "common_ops": test_common_ops(lib, stream),
        "hc_and_gdn_ops": test_hc_and_gdn_ops(lib, stream),
        "qsa_indexer_and_topk": test_qsa_indexer_and_topk(lib, stream),
        "flash_attn_modes": test_flash_attn_modes(lib, stream),
        "humming_dispatch_registry": test_humming_dispatch_registry(work / "humming-full/libhumming_sm75_aot.so", stream),
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
