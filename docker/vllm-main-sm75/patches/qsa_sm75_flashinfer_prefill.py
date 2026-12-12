"""SM75 QSA prefill acceleration via FlashInfer FA2 TensorCore kernel (vLLM v0.35.0).

Supports both DCP=1 (direct gated output using packed logical indices) and DCP>1
(local-shard FlashInfer FA2 returning FP32 partial output + log2 LSE for
cp_lse_ag_out_rs combination). Zero GPU<->CPU synchronization.
"""
from __future__ import annotations

import os

import torch
from vllm.logger import init_logger
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)


@triton.jit(do_not_specialize=["local_seq"])
def _pack_qsa_local_mask(
    LocalIds,
    LocalCounts,
    Bits,
    stride_ids: tl.constexpr,
    local_seq,
    WIDTH: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    row = tl.program_id(0)
    count = tl.load(LocalCounts + row)
    for start in range(0, WIDTH, BLOCK_T):
        cols = start + tl.arange(0, BLOCK_T)
        valid = cols < count
        tok = tl.load(LocalIds + row * stride_ids + cols, mask=valid, other=-1)
        ok = valid & (tok >= 0) & (tok < local_seq)
        bit = row.to(tl.int64) * local_seq + tl.maximum(tok, 0)
        val = (tl.full((BLOCK_T,), 1, tl.uint32) << (bit % 32).to(tl.uint32)).to(tl.int32)
        tl.atomic_or(Bits + bit // 32, val, mask=ok, sem="relaxed")


@triton.jit(do_not_specialize=["N"])
def _apply_gate(Attention, Gate, Out, N, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    mask = i < N
    a = tl.load(Attention + i, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(Gate + i, mask=mask, other=0.0).to(tl.float32)
    tl.store(Out + i, a * tl.sigmoid(g), mask=mask)


def pack_qsa_local_mask(
    local_indices: torch.Tensor,
    local_counts: torch.Tensor,
    local_seq: int,
) -> torch.Tensor:
    num_rows, width = local_indices.shape
    total_bits = num_rows * local_seq
    bits = torch.zeros(
        (triton.cdiv(total_bits, 32) + 1,),
        device=local_indices.device,
        dtype=torch.int32,
    )
    _pack_qsa_local_mask[(num_rows,)](
        local_indices,
        local_counts,
        bits,
        local_indices.stride(0),
        local_seq,
        WIDTH=width,
        BLOCK_T=256,
        num_warps=4,
    )
    return bits.view(torch.uint8)[: triton.cdiv(total_bits, 8)]


def _gather_contiguous_kv(
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_table: torch.Tensor,
    req_idx: int,
    seq: int,
    k_scale: float | None,
    v_scale: float | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    page_size = key_cache.shape[1]
    num_pages = triton.cdiv(seq, page_size)
    pages = block_table[req_idx, :num_pages].long()
    kk = key_cache[pages].reshape(-1, 1, 256)[:seq]
    vv = value_cache[pages].reshape(-1, 1, 256)[:seq]
    if key_cache.dtype == torch.uint8:
        kk = kk.contiguous().view(torch.float8_e4m3fn).to(torch.float16)
        vv = vv.contiguous().view(torch.float8_e4m3fn).to(torch.float16)
        if k_scale is not None and k_scale != 1.0:
            kk.mul_(float(k_scale))
        if v_scale is not None and v_scale != 1.0:
            vv.mul_(float(v_scale))
    else:
        kk = kk.contiguous()
        vv = vv.contiguous()
    return kk, vv


def try_run_sm75_flashinfer_prefill(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    packed_indices: torch.Tensor,
    block_table: torch.Tensor,
    req_idx: int,
    seq: int,
    output: torch.Tensor,
    output_gate: torch.Tensor,
    scale: float,
    k_scale: float | None = None,
    v_scale: float | None = None,
) -> bool:
    if os.environ.get("VLLM_SM75_QSA_FLASHINFER_PREFILL", "1") != "1":
        return False
    if (
        packed_indices.ndim != 2
        or packed_indices.shape[1] < 2
        or req_idx < 0
        or seq <= 0
        or seq > 16384
        or query.shape[0] < 128
        or query.shape[2] != 256
        or key_cache.shape[2:] != (1, 256)
        or key_cache.dtype not in (torch.float16, torch.uint8)
        or key_cache.dtype != value_cache.dtype
        or not output.is_contiguous()
        or not output_gate.is_contiguous()
        or torch.cuda.is_current_stream_capturing()
    ):
        return False

    from flashinfer import single_prefill_with_kv_cache

    q_fp16 = query if query.dtype == torch.float16 else query.to(torch.float16)
    if not q_fp16.is_contiguous():
        q_fp16 = q_fp16.contiguous()

    kk, vv = _gather_contiguous_kv(
        key_cache, value_cache, block_table, req_idx, seq, k_scale, v_scale
    )
    mask = pack_qsa_local_mask(packed_indices[:, :-1], packed_indices[:, -1], seq)
    attn = single_prefill_with_kv_cache(
        q_fp16,
        kk,
        vv,
        packed_custom_mask=mask,
        sm_scale=float(scale),
        backend="fa2",
        use_fp16_qk_reduction=False,
    )
    if not attn.is_contiguous():
        attn = attn.contiguous()
    n = output.numel()
    _apply_gate[(triton.cdiv(n, 256),)](attn, output_gate, output, n, B=256, num_warps=4)
    logger.info_once(
        "Enabled SM75 QSA FlashInfer FA2 prefill acceleration (seq<=16384)."
    )
    return True


def try_run_sm75_flashinfer_prefill_dcp(
    query_all_heads: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    local_indices: torch.Tensor,
    local_counts: torch.Tensor,
    block_table: torch.Tensor,
    req_idx: int,
    global_seq: int,
    dcp_world_size: int,
    dcp_rank: int,
    interleave_size: int,
    scale: float,
    k_scale: float | None = None,
    v_scale: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Return (partial_out_fp32, partial_lse_log2_fp32) or None to fall back."""
    if os.environ.get("VLLM_SM75_QSA_FLASHINFER_PREFILL", "1") != "1":
        return None
    if (
        req_idx < 0
        or global_seq <= 0
        or global_seq > 16384
        or query_all_heads.shape[0] < 128
        or query_all_heads.shape[2] != 256
        or key_cache.shape[2:] != (1, 256)
        or key_cache.dtype not in (torch.float16, torch.uint8)
        or key_cache.dtype != value_cache.dtype
        or torch.cuda.is_current_stream_capturing()
    ):
        return None

    stride = dcp_world_size * interleave_size
    full_cycles, rem = divmod(global_seq, stride)
    local_seq = full_cycles * interleave_size + min(
        max(rem - dcp_rank * interleave_size, 0), interleave_size
    )
    if local_seq <= 0:
        partial_out = torch.zeros(
            query_all_heads.shape, dtype=torch.float32, device=query_all_heads.device
        )
        partial_lse = torch.full(
            (query_all_heads.shape[0], query_all_heads.shape[1]),
            -float("inf"),
            dtype=torch.float32,
            device=query_all_heads.device,
        )
        return partial_out, partial_lse

    from flashinfer import single_prefill_with_kv_cache

    q_fp16 = (
        query_all_heads
        if query_all_heads.dtype == torch.float16
        else query_all_heads.to(torch.float16)
    )
    if not q_fp16.is_contiguous():
        q_fp16 = q_fp16.contiguous()

    kk, vv = _gather_contiguous_kv(
        key_cache, value_cache, block_table, req_idx, local_seq, k_scale, v_scale
    )
    mask = pack_qsa_local_mask(local_indices, local_counts, local_seq)
    attn, lse = single_prefill_with_kv_cache(
        q_fp16,
        kk,
        vv,
        packed_custom_mask=mask,
        sm_scale=float(scale),
        backend="fa2",
        use_fp16_qk_reduction=False,
        return_lse=True,
    )
    partial_out = attn.to(torch.float32)
    partial_lse = lse.to(torch.float32)
    has_local = local_counts > 0
    partial_out = torch.where(has_local[:, None, None], partial_out, 0.0)
    partial_lse = torch.where(has_local[:, None], partial_lse, -float("inf"))
    logger.info_once(
        "Enabled SM75 QSA FlashInfer FA2 DCP prefill acceleration (seq<=16384)."
    )
    return partial_out, partial_lse
