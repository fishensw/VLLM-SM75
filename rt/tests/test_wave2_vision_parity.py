#!/usr/bin/env python3
"""Wave 2 Live Tesla T10 GPU Numerical Parity Suite for Vision ViT CUDA kernels
(`rt/csrc/kernels/vision_vit.cu`: bilinear pos_embed, 2D RoPE D=72, DeepStack inject).
"""
from __future__ import annotations

import ctypes
import json
import math
import sys
from pathlib import Path

import torch


def test_vision_vit_kernels(lib: ctypes.CDLL, stream: int) -> dict:
    torch.manual_seed(77)

    # 1. sm75_vit_pos_embed_bilinear_fp16 (2 images, spatial_merge_size=2, table 48x48, H=1152)
    lib.sm75_vit_pos_embed_bilinear_fp16.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p,
    ]
    lib.sm75_vit_pos_embed_bilinear_fp16.restype = ctypes.c_int32

    grid_thw = torch.tensor([[1, 4, 4], [1, 4, 6]], device="cuda", dtype=torch.int32).contiguous()
    total_patches = 16 + 24
    H, tg_h, tg_w, merge = 1152, 48, 48, 2
    patch_in = (torch.randn(total_patches, H, device="cuda", dtype=torch.float16) * 0.3).contiguous()
    pos_table = (torch.randn(tg_h, tg_w, H, device="cuda", dtype=torch.float16) * 0.1).contiguous()
    out = torch.empty_like(patch_in)

    assert lib.sm75_vit_pos_embed_bilinear_fp16(
        patch_in.data_ptr(), pos_table.data_ptr(), grid_thw.data_ptr(), out.data_ptr(),
        2, total_patches, H, tg_h, tg_w, merge, ctypes.c_void_p(stream),
    ) == 0
    torch.cuda.synchronize()

    # Exact FP32 reference matching spatial-merge window ordering (h/merge, w/merge, merge, merge)
    ref_pos = torch.empty_like(patch_in, dtype=torch.float32)
    pt_f = pos_table.float()
    p_idx = 0
    for (_, gh, gw) in [(1, 4, 4), (1, 4, 6)]:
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
    pos_err = float((out.float() - ref_pos).abs().max().item())
    assert pos_err < 2e-3, pos_err

    # 2. sm75_vit_rope_2d_fp16 (head_dim=72, num_heads=16)
    lib.sm75_vit_rope_2d_fp16.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p,
    ]
    lib.sm75_vit_rope_2d_fp16.restype = ctypes.c_int32

    heads, D = 16, 72
    q = (torch.randn(total_patches, heads, D, device="cuda", dtype=torch.float16) * 0.4).contiguous()
    k = (torch.randn(total_patches, heads, D, device="cuda", dtype=torch.float16) * 0.4).contiguous()
    q_orig, k_orig = q.clone(), k.clone()
    angles = torch.randn(total_patches, D // 2, device="cuda", dtype=torch.float32)
    cos_sin = torch.stack([torch.cos(angles), torch.sin(angles)], dim=-1).reshape(total_patches, D).contiguous()
    assert lib.sm75_vit_rope_2d_fp16(
        q.data_ptr(), k.data_ptr(), cos_sin.data_ptr(),
        total_patches, heads, D, ctypes.c_void_p(stream),
    ) == 0
    torch.cuda.synchronize()
    c = torch.cos(angles).unsqueeze(1)
    s = torch.sin(angles).unsqueeze(1)
    q1, q2 = q_orig.float()[..., : D // 2], q_orig.float()[..., D // 2 :]
    q_ref = torch.cat([q1 * c - q2 * s, q2 * c + q1 * s], dim=-1)
    k1, k2 = k_orig.float()[..., : D // 2], k_orig.float()[..., D // 2 :]
    k_ref = torch.cat([k1 * c - k2 * s, k2 * c + k1 * s], dim=-1)
    rope_err = float(max((q.float() - q_ref).abs().max().item(), (k.float() - k_ref).abs().max().item()))
    assert rope_err < 2e-3, rope_err

    # 3. sm75_vit_deepstack_inject_fp16 (including -1 HC-SP masked indices!)
    lib.sm75_vit_deepstack_inject_fp16.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p,
    ]
    lib.sm75_vit_deepstack_inject_fp16.restype = ctypes.c_int32

    seq_len, H_text = 64, 2048
    hidden = (torch.randn(seq_len, H_text, device="cuda", dtype=torch.float16) * 0.3).contiguous()
    hidden_ref = hidden.float().clone()
    vis = (torch.randn(10, H_text, device="cuda", dtype=torch.float16) * 0.2).contiguous()
    indices = torch.tensor([2, 3, -1, 5, 6, -1, 12, 13, 14, 15], device="cuda", dtype=torch.int32)
    assert lib.sm75_vit_deepstack_inject_fp16(
        hidden.data_ptr(), vis.data_ptr(), indices.data_ptr(),
        10, H_text, ctypes.c_void_p(stream),
    ) == 0
    torch.cuda.synchronize()
    for i, idx in enumerate(indices.tolist()):
        if idx >= 0:
            hidden_ref[idx] += vis[i].float()
    ds_err = float((hidden.float() - hidden_ref).abs().max().item())
    assert ds_err < 2e-3, ds_err

    return {
        "vit_pos_embed_bilinear_err": pos_err,
        "vit_rope_2d_d72_err": rope_err,
        "vit_deepstack_inject_hc_sp_err": ds_err,
    }


def main() -> int:
    work = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/work")
    lib = ctypes.CDLL(str(work / "libvllm_sm75_aot.so"))
    stream = torch.cuda.current_stream().cuda_stream
    report = {
        "device": torch.cuda.get_device_name(0),
        "vision_vit_kernels": test_vision_vit_kernels(lib, stream),
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
