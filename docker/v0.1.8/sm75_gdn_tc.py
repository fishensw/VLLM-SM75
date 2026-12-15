# SPDX-License-Identifier: Apache-2.0
"""SM75 Tensor-Core GDN chunked prefill (mma.sync m16n8k8 + ldmatrix) for vLLM 0.35+.

Adapted from cookjohn/vllm-turing (290fa9c) and lichangfeng-1/vllm-sm75-gpustack-backend,
updated for vLLM 0.35.0 with native `checkpoint_state` and `checkpoint_offsets` export
inside `gdn_h_fp16` and AOT-compiled `libgdn_chunk.so`.
"""
from __future__ import annotations

import ctypes
import logging
import os

import torch

logger = logging.getLogger(__name__)

_lib = None
_orig: dict[str, object] = {}
_installed = False
WU = True


def _so_path() -> str:
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "libgdn_chunk.so")


def lib():
    global _lib
    if _lib is None:
        so = _so_path()
        if not os.path.isfile(so):
            raise FileNotFoundError(f"Missing AOT SM75 GDN TC library: {so}")
        loaded = ctypes.CDLL(so)
        # gdn_h_fp16(k, w, u, g, h0, h, v_new, ht, cu_seqlens, chunk_offsets,
        #            ckpt_state, ckpt_offsets, ckpt_is_fp16, N, T, H, Hg, V, stream)
        loaded.gdn_h_fp16.argtypes = (
            [ctypes.c_void_p] * 12 + [ctypes.c_int] * 6 + [ctypes.c_void_p]
        )
        loaded.gdn_h_fp16.restype = ctypes.c_int
        # gdn_o_fp16(q, k, v, h, g, o, cu_seqlens, chunk_indices, scale, NT, T, H, Hg, V, stream)
        loaded.gdn_o_fp16.argtypes = (
            [ctypes.c_void_p] * 8 + [ctypes.c_float] + [ctypes.c_int] * 5 + [ctypes.c_void_p]
        )
        loaded.gdn_o_fp16.restype = ctypes.c_int
        # gdn_wu_fp16(k, v, beta, g, w, u, cu_seqlens, chunk_indices, NT, T, H, Hg, stream)
        loaded.gdn_wu_fp16.argtypes = (
            [ctypes.c_void_p] * 8 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
        )
        loaded.gdn_wu_fp16.restype = ctypes.c_int
        _lib = loaded
    return _lib


def _ptr(t: torch.Tensor | None):
    return t.data_ptr() if t is not None else None


def _i32(t: torch.Tensor | None) -> torch.Tensor | None:
    if t is None:
        return None
    if t.dtype == torch.int32 and t.is_contiguous():
        return t
    return t.to(torch.int32).contiguous()


def chunk_gated_delta_rule_fwd_h(
    k: torch.Tensor,
    w: torch.Tensor,
    u: torch.Tensor,
    g: torch.Tensor | None = None,
    gk: torch.Tensor | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    chunk_size: int = 64,
    save_new_value: bool = True,
    cu_seqlens: torch.Tensor | None = None,
    chunk_indices: torch.Tensor | None = None,
    chunk_offsets: torch.Tensor | None = None,
    use_exp2: bool = False,
    checkpoint_state: torch.Tensor | None = None,
    checkpoint_offsets: torch.Tensor | None = None,
):
    B, T, Hg, K = k.shape
    H, V = u.shape[-2], u.shape[-1]
    ckpt_ok = checkpoint_state is None or (
        checkpoint_offsets is not None
        and checkpoint_state.is_contiguous()
        and checkpoint_state.dtype in (torch.float32, torch.float16)
    )
    if not (
        k.dtype == torch.float16
        and w.dtype == k.dtype
        and u.dtype == k.dtype
        and g is not None
        and g.dtype == torch.float32
        and gk is None
        and not use_exp2
        and K == 128
        and V % 64 == 0
        and chunk_size == 64
        and save_new_value
        and k.is_contiguous()
        and w.is_contiguous()
        and u.is_contiguous()
        and g.is_contiguous()
        and H % Hg == 0
        and ckpt_ok
    ):
        return _orig["h"](
            k,
            w,
            u,
            g=g,
            gk=gk,
            initial_state=initial_state,
            output_final_state=output_final_state,
            chunk_size=chunk_size,
            save_new_value=save_new_value,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_offsets=chunk_offsets,
            use_exp2=use_exp2,
            checkpoint_state=checkpoint_state,
            checkpoint_offsets=checkpoint_offsets,
        )

    from vllm.third_party.flash_linear_attention.ops.index import (
        prepare_chunk_indices,
        prepare_chunk_offsets,
    )

    if cu_seqlens is None:
        N, NT = B, (T + 63) // 64
    else:
        N = len(cu_seqlens) - 1
        if chunk_indices is None:
            chunk_indices = prepare_chunk_indices(cu_seqlens, 64)
        NT = len(chunk_indices)
        if chunk_offsets is None:
            chunk_offsets = prepare_chunk_offsets(cu_seqlens, 64)

    h = k.new_empty(B, NT, H, V, K)
    final_state = (
        k.new_empty(N, H, V, K, dtype=torch.float32) if output_final_state else None
    )
    v_new = torch.empty_like(u)
    h0 = initial_state
    if h0 is not None and (h0.dtype != torch.float32 or not h0.is_contiguous()):
        h0 = h0.float().contiguous()

    cu_i32 = _i32(cu_seqlens)
    co_i32 = _i32(chunk_offsets)
    ckpt_off_i32 = _i32(checkpoint_offsets) if checkpoint_state is not None else None
    ckpt_is_fp16 = (
        1
        if (checkpoint_state is not None and checkpoint_state.dtype == torch.float16)
        else 0
    )

    rc = lib().gdn_h_fp16(
        _ptr(k),
        _ptr(w),
        _ptr(u),
        _ptr(g),
        _ptr(h0),
        _ptr(h),
        _ptr(v_new),
        _ptr(final_state),
        _ptr(cu_i32),
        _ptr(co_i32),
        _ptr(checkpoint_state),
        _ptr(ckpt_off_i32),
        ckpt_is_fp16,
        N,
        T,
        H,
        Hg,
        V,
        torch.cuda.current_stream().cuda_stream,
    )
    if rc != 0:
        raise RuntimeError(f"gdn_h_fp16 launch failed: {rc}")
    return h, v_new, final_state


def chunk_fwd_o(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    h: torch.Tensor,
    g: torch.Tensor | None = None,
    scale: float | None = None,
    cu_seqlens: torch.Tensor | None = None,
    chunk_indices: torch.Tensor | None = None,
    chunk_size: int = 64,
    core_attn_out: torch.Tensor | None = None,
):
    B, T, Hg, K = q.shape
    H, V = v.shape[-2], v.shape[-1]
    if not (
        q.dtype == torch.float16
        and k.dtype == q.dtype
        and v.dtype == q.dtype
        and h.dtype == q.dtype
        and g is not None
        and g.dtype == torch.float32
        and K == 128
        and V % 64 == 0
        and chunk_size == 64
        and q.is_contiguous()
        and k.is_contiguous()
        and v.is_contiguous()
        and h.is_contiguous()
        and g.is_contiguous()
        and H % Hg == 0
    ):
        return _orig["o"](
            q,
            k,
            v,
            h,
            g=g,
            scale=scale,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_size=chunk_size,
            core_attn_out=core_attn_out,
        )

    from vllm.third_party.flash_linear_attention.ops.index import prepare_chunk_indices

    if cu_seqlens is not None and chunk_indices is None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, 64)
    NT = (T + 63) // 64 * B if cu_seqlens is None else len(chunk_indices)
    if scale is None:
        scale = K**-0.5
    if core_attn_out is not None:
        assert core_attn_out.numel() >= v.numel()
        o = core_attn_out[: v.numel()].view(*v.shape)
    else:
        o = torch.empty_like(v)
    cu_i32 = _i32(cu_seqlens)
    ci_i32 = _i32(chunk_indices)
    rc = lib().gdn_o_fp16(
        _ptr(q),
        _ptr(k),
        _ptr(v),
        _ptr(h),
        _ptr(g),
        _ptr(o),
        _ptr(cu_i32),
        _ptr(ci_i32),
        float(scale),
        NT,
        T,
        H,
        Hg,
        V,
        torch.cuda.current_stream().cuda_stream,
    )
    if rc != 0:
        raise RuntimeError(f"gdn_o_fp16 launch failed: {rc}")
    return o


def gdn_wu(
    k: torch.Tensor,
    v: torch.Tensor,
    beta: torch.Tensor,
    g: torch.Tensor,
    cu_seqlens: torch.Tensor | None = None,
    chunk_indices: torch.Tensor | None = None,
):
    B, T, Hg, K = k.shape
    H = v.shape[-2]
    if cu_seqlens is not None:
        if chunk_indices is None:
            from vllm.third_party.flash_linear_attention.ops.index import (
                prepare_chunk_indices,
            )

            chunk_indices = prepare_chunk_indices(cu_seqlens, 64)
        NT = len(chunk_indices)
    else:
        NT = B * ((T + 63) // 64)
    w = k.new_empty(B, T, H, K)
    u = torch.empty_like(v)
    cu_i32 = _i32(cu_seqlens)
    ci_i32 = _i32(chunk_indices)
    rc = lib().gdn_wu_fp16(
        _ptr(k),
        _ptr(v),
        _ptr(beta),
        _ptr(g),
        _ptr(w),
        _ptr(u),
        _ptr(cu_i32),
        _ptr(ci_i32),
        NT,
        T,
        H,
        Hg,
        torch.cuda.current_stream().cuda_stream,
    )
    if rc != 0:
        raise RuntimeError(f"gdn_wu_fp16 launch failed: {rc}")
    return w, u


def chunk_gated_delta_rule_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor,
    output_final_state: bool,
    cu_seqlens: torch.Tensor | None = None,
    chunk_indices: torch.Tensor | None = None,
    chunk_offsets: torch.Tensor | None = None,
    core_attn_out: torch.Tensor | None = None,
    checkpoint_state: torch.Tensor | None = None,
    checkpoint_offsets: torch.Tensor | None = None,
):
    from vllm.third_party.flash_linear_attention.ops import chunk as fla_chunk

    B, T, Hg, K = k.shape
    H, V = v.shape[-2], v.shape[-1]
    if not (
        k.dtype == torch.float16
        and v.dtype == k.dtype
        and beta.dtype == torch.float32
        and K == 128
        and V == 128
        and H % Hg == 0
        and tuple(beta.shape) == (B, T, H)
        and k.is_contiguous()
        and v.is_contiguous()
        and beta.is_contiguous()
        and (cu_seqlens is None or B == 1)
    ):
        return _orig["fwd"](
            q,
            k,
            v,
            g,
            beta,
            scale,
            initial_state,
            output_final_state,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_offsets=chunk_offsets,
            core_attn_out=core_attn_out,
            checkpoint_state=checkpoint_state,
            checkpoint_offsets=checkpoint_offsets,
        )
    g = fla_chunk.chunk_local_cumsum(
        g, chunk_size=64, cu_seqlens=cu_seqlens, chunk_indices=chunk_indices
    )
    if not g.is_contiguous():
        g = g.contiguous()
    w, u = gdn_wu(k, v, beta, g, cu_seqlens, chunk_indices)
    h, v_new, final_state = fla_chunk.chunk_gated_delta_rule_fwd_h(
        k=k,
        w=w,
        u=u,
        g=g,
        initial_state=initial_state,
        output_final_state=output_final_state,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        chunk_offsets=chunk_offsets,
        checkpoint_state=checkpoint_state,
        checkpoint_offsets=checkpoint_offsets,
    )
    o = fla_chunk.chunk_fwd_o(
        q=q,
        k=k,
        v=v_new,
        h=h,
        g=g,
        scale=scale,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        core_attn_out=core_attn_out,
    )
    if getattr(fla_chunk, "SUPPRESS_LEVEL", 0) < 3:
        return g, o, None, final_state, None, None, None
    return g, o, None, final_state, w, h, v_new


def install() -> bool:
    global WU, _installed
    if _installed:
        return True
    try:
        lib()
    except Exception:  # noqa: BLE001
        logger.exception(
            "SM75 gdn_tc preflight load failed; keeping stock Triton/FLA GDN kernels"
        )
        return False
    from vllm.sm75_config import get_sm75_config

    WU = get_sm75_config().gdn_tc_wu
    from vllm.third_party.flash_linear_attention.ops import chunk as fla_chunk

    _orig["h"] = fla_chunk.chunk_gated_delta_rule_fwd_h
    _orig["o"] = fla_chunk.chunk_fwd_o
    fla_chunk.chunk_gated_delta_rule_fwd_h = chunk_gated_delta_rule_fwd_h
    fla_chunk.chunk_fwd_o = chunk_fwd_o
    if WU:
        _orig["fwd"] = fla_chunk.chunk_gated_delta_rule_fwd
        fla_chunk.chunk_gated_delta_rule_fwd = chunk_gated_delta_rule_fwd
    _installed = True
    logger.info(
        "SM75 Tensor-Core GDN chunk prefill ACTIVE (gdn_tc: mma.sync m16n8k8 + ldmatrix, "
        "wu=%s, v0.35 checkpoint export enabled).",
        WU,
    )
    return True
