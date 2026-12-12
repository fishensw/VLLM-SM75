# SPDX-License-Identifier: Apache-2.0
"""Per-request SM75 QSA prefill over DCP-local NVFP4 or E4M3 windows.

The caller owns the one query all-gather, DCP output/LSE collective and gate.
This module performs no collective and never copies GPU metadata to the CPU.
"""

import os

import torch
from vllm.triton_utils import tl, triton

from .qsa_nvfp4_sm75 import _sm75_live_end, gather, workspace

_MODE = os.environ.get("SM75_NVFP4_PREFILL", "auto")
_WINDOW = int(os.environ.get("SM75_NVFP4_WINDOW", "16384"))
if _MODE not in ("auto", "off", "fa2") or _WINDOW not in (8192, 16384):
    raise ValueError("Expected SM75_NVFP4_PREFILL=auto|off|fa2 and SM75_NVFP4_WINDOW=8192|16384")


def local_length(global_seq: int, world: int, rank: int, interleave: int) -> int:
    full, remainder = divmod(global_seq, world * interleave)
    return full * interleave + min(interleave, max(0, remainder - rank * interleave))


@triton.jit(do_not_specialize=["start", "size", "n_pages", "factor"])
def _sm75_fp8_window(src, table, out, live_seq, start, size, n_pages,
                     block_stride, row_stride, factor, WORLD: tl.constexpr,
                     RANK: tl.constexpr, INTERLEAVE: tl.constexpr, PAGE: tl.constexpr):
    row = tl.program_id(0) * 8 + tl.arange(0, 8)
    pos = start + row
    end = _sm75_live_end(live_seq, start + size, WORLD, RANK, INTERLEAVE)
    page = tl.load(table + pos // PAGE, mask=pos < end, other=-1)
    valid = (pos < end) & (page >= 0) & (page < n_pages)
    base = page.to(tl.int64) * block_stride + (pos % PAGE) * row_stride
    col = tl.arange(0, 256)
    raw = tl.load(src + base[:, None] + col[None, :], mask=valid[:, None], other=0)
    # E4M3FN bytes on SM75. Rebase the exponent by 8, keeping the sign and
    # handling subnormals before applying the layer-specific K and V scales.
    byte = raw.to(tl.int32)
    bits = ((byte & 128) << 8) | ((byte & 127) << 7)
    val = bits.to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
    val = tl.where((byte & 127) == 127, float("nan"), val * (256.0 * factor))
    tl.store(out + row[:, None] * 256 + col[None, :], val, mask=row[:, None] < size)


def _fp8_pair(k, v, table, req, start, size, live_seq, world, rank, interleave,
              k_scale, v_scale):
    if not (k.dtype == v.dtype == torch.uint8 and k.shape == v.shape
            and k.shape[2:] == (1, 256) and k.stride(-1) == v.stride(-1) == 1
            and 0 < size <= 16384 and start+size <= table.size(1)*k.shape[1]
            and k_scale is not None and v_scale is not None):
        raise ValueError("Invalid SM75 FP8 window or layer scales")
    pair = workspace(k.device, torch.cuda.current_stream(k.device).cuda_stream)
    for src, dst, factor in zip((k, v), pair.unbind(), (k_scale, v_scale)):
        _sm75_fp8_window[(triton.cdiv(size, 8),)](
            src, table[req], dst, live_seq, start, size, src.size(0),
            src.stride(0), src.stride(1), float(factor), WORLD=world, RANK=rank,
            INTERLEAVE=interleave, PAGE=src.shape[1], num_warps=4)
    return pair[0, :size], pair[1, :size]


@triton.jit(do_not_specialize=["start", "size", "n_pages"])
def _sm75_window_mask(
    ids, counts, table, bits, present, live_seq, row_stride, count_stride, start, size,
    n_pages, WORLD: tl.constexpr, RANK: tl.constexpr, INTERLEAVE: tl.constexpr,
    PAGE: tl.constexpr, WIDTH: tl.constexpr, TILE: tl.constexpr,
):
    # FlashInfer packs the whole [q, k] matrix little-endian, with no row
    # padding. Neighboring rows may therefore share a mask word.
    row = tl.program_id(0)
    count = tl.minimum(tl.load(counts + row * count_stride), WIDTH)
    end = _sm75_live_end(live_seq, start + size, WORLD, RANK, INTERLEAVE)
    keep = 0
    for off in range(0, WIDTH, TILE):
        col = off + tl.arange(0, TILE)
        token = tl.load(ids + row * row_stride + col, mask=col < count, other=-1)
        inside = (token >= start) & (token < end)
        page = tl.load(table + token // PAGE, mask=inside, other=-1)
        good = inside & (page >= 0) & (page < n_pages)
        keep += tl.sum(good.to(tl.int32), axis=0)
        bit = row * size + tl.where(good, token - start, 0)
        word = (tl.full((TILE,), 1, tl.uint32) << (bit & 31).to(tl.uint32)).to(tl.int32)
        tl.atomic_or(bits + bit // 32, word, mask=good, sem="relaxed")
    tl.store(present + row, keep)


@triton.jit
def _sm75_merge_window(
    partial, lse, present, out, out_lse, lse_stride_q, lse_stride_h,
    HEADS: tl.constexpr, FIRST: tl.constexpr,
):
    # One CTA owns both the vector and the scalar LSE of a query/head.
    # Empty FA2 rows can carry backend-specific sentinels or NaNs.
    idx = tl.program_id(0)
    row = idx // HEADS
    cols = idx * 256 + tl.arange(0, 256)
    valid = tl.load(present + row) > 0
    score = tl.load(lse + row * lse_stride_q + (idx % HEADS) * lse_stride_h)
    score = tl.where(valid, score.to(tl.float32), -float("inf"))
    vector = tl.load(partial + cols).to(tl.float32)
    vector = tl.where(valid, vector, 0.0)
    if FIRST:
        tl.store(out + cols, vector)
        tl.store(out_lse + idx, score)
    else:
        prior_score = tl.load(out_lse + idx)
        prior = tl.load(out + cols)
        peak = tl.maximum(score, prior_score)
        # Subtract zero rather than -inf in the double-empty case.
        active = peak > -float("inf")
        center = tl.where(active, peak, 0.0)
        a = tl.math.exp2(prior_score - center)
        b = tl.math.exp2(score - center)
        total = tl.where(active, a + b, 1.0)
        tl.store(out + cols, (prior * a + vector * b) / total)
        tl.store(out_lse + idx, peak + tl.math.log2(total))


def prefill_dcp(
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
    *,
    live_seq: torch.Tensor | None = None,
    fp8: bool = False,
    k_scale: float | None = None,
    v_scale: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """CPU global_seq sizes the launch. GPU live_seq bounds both K/V and mask reads."""
    if ((not fp8 and _MODE == "off") or os.getenv("VLLM_SM75_QSA_FLASHINFER_PREFILL", "1") != "1"
            or req_idx < 0 or global_seq <= 0 or dcp_world_size != 2
            or query_all_heads.shape[0] < 128 or torch.cuda.is_current_stream_capturing()):
        return None
    q = query_all_heads
    if fp8 and q.dtype == torch.float8_e4m3fn:
        q = q.to(torch.float16)
    rows, heads, dim = q.shape
    if not (dim == 256 and q.dtype == torch.float16 and 0 <= dcp_rank < dcp_world_size
            and interleave_size > 0 and 0 <= req_idx < block_table.shape[0]
            and block_table.ndim == local_indices.ndim == 2
            and block_table.stride(1) == local_indices.stride(1) == 1
            and local_indices.shape[0] == rows and local_counts.shape == (rows,)
            and local_indices.dtype == local_counts.dtype == block_table.dtype == torch.int32
            and q.device == local_indices.device == local_counts.device == block_table.device
            and q.device == key_cache.device == value_cache.device):
        raise ValueError("Invalid SM75 per-request prefill metadata")
    length = local_length(global_seq, dcp_world_size, dcp_rank, interleave_size)
    if live_seq is not None:
        length = min(length, block_table.shape[1] * key_cache.shape[1])
    # Very long histories with sparse selections should stay on direct paged
    # Split-K. No per-token scan of GPU metadata is required to select a path.
    if (fp8 or _MODE == "auto") and length > 65536:
        return None
    if length == 0 or not local_indices.shape[1]:
        return (torch.zeros(q.shape, device=q.device, dtype=torch.float32),
                torch.full((rows, heads), -torch.inf, device=q.device, dtype=torch.float32))

    from flashinfer import single_prefill_with_kv_cache

    q = q.contiguous()
    out = torch.empty_like(q, dtype=torch.float32)
    out_lse = torch.empty((rows, heads), device=q.device, dtype=torch.float32)
    # At most 2 MiB packed mask and 4 MiB FA2 output per request tile
    # for 8 heads. Each local history window is gathered once for all tiles.
    chunk = min(rows, 1024)
    bits = torch.empty((triton.cdiv(chunk * min(length, _WINDOW), 32) + 1,),
                       device=q.device, dtype=torch.int32)
    present = torch.empty((chunk,), device=q.device, dtype=torch.int32)
    for start in range(0, length, _WINDOW):
        size = min(_WINDOW, length - start)
        if fp8:
            k, v = _fp8_pair(key_cache, value_cache, block_table, req_idx,
                            start, size, live_seq, dcp_world_size, dcp_rank,
                            interleave_size, k_scale, v_scale)
        else:
            k, v = gather(key_cache, value_cache, block_table, req_idx, size, start=start,
                          live_seq=live_seq, world=dcp_world_size, rank=dcp_rank,
                          interleave=interleave_size)
        for first in range(0, rows, chunk):
            count = min(chunk, rows - first)
            sl = slice(first, first + count)
            words = bits[:triton.cdiv(count * size, 32) + 1]
            words.zero_()
            _sm75_window_mask[(count,)](
                local_indices[sl], local_counts[sl], block_table[req_idx],
                words, present, live_seq, local_indices.stride(0), local_counts.stride(0),
                start, size, key_cache.size(0), WORLD=dcp_world_size, RANK=dcp_rank,
                INTERLEAVE=interleave_size, PAGE=key_cache.size(1),
                WIDTH=local_indices.size(1), TILE=256, num_warps=4)
            mask = words.view(torch.uint8)[:triton.cdiv(count * size, 8)]
            attn, lse = single_prefill_with_kv_cache(
                q[sl], k, v, packed_custom_mask=mask, sm_scale=float(scale),
                backend="fa2", use_fp16_qk_reduction=False, return_lse=True)
            _sm75_merge_window[(count * heads,)](
                attn.contiguous(), lse, present, out[sl], out_lse[sl],
                lse.stride(0), lse.stride(1), HEADS=heads, FIRST=start == 0, num_warps=4)
            del attn, lse
    return out, out_lse
