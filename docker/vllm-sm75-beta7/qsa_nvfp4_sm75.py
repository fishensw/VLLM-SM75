# SPDX-License-Identifier: Apache-2.0
# Adapted from vLLM Qwen4 QSA (#71659, #72087, #73459).
"""SM75 FP16 QSA with a 144-byte NVFP4 row per K or V."""
import os
from functools import lru_cache

import torch
from vllm.triton_utils import tl, triton
from vllm.models.inkling2.nvidia.ops.sconv import _fp32_to_e4m3_sw

PROBE = os.getenv("SM75_NVFP4_PROBE") == "1"


@lru_cache(maxsize=4)
def counters(device):
    if PROBE:
        return torch.zeros(3, dtype=torch.int32, device=device)
    return None


@triton.jit
def _decode_scale(raw):
    # Positive E4M3FN scales. Shift the exponent into F16 and rebias by 8.
    v = (raw.to(tl.uint16) << 7).to(tl.uint16).to(tl.float16, bitcast=True)
    return tl.where(raw == 127, float("nan"), v.to(tl.float32) * 256.0)


@triton.jit
def _sm75_nvfp4_store(cache, src, slots, trace, n_pages, block_stride,
                       row_stride, input_stride, dim_stride, slot_stride,
                       PAGE: tl.constexpr):
    i = tl.program_id(0)
    slot = tl.load(slots + i * slot_stride).to(tl.int64)
    if slot < 0 or slot >= n_pages * PAGE:
        return
    dst = cache + (slot // PAGE) * block_stride + (slot % PAGE) * row_stride
    values = tl.load(src + i.to(tl.int64) * input_stride + tl.arange(0, 256) * dim_stride)
    x = tl.reshape(values.to(tl.float32), (16, 16))
    a = tl.abs(x)
    peak = tl.max(tl.where(a == a, a, float("inf")), axis=1)
    sb = _fp32_to_e4m3_sw(tl.clamp(peak * (1.0 / 6.0), 2.0**-9, 448.0))
    scale = _decode_scale(sb)[:, None]
    # Alternating strict/inclusive boundaries implement ties-to-even.
    m = ((a > 0.25 * scale).to(tl.int32) + (a >= 0.75 * scale).to(tl.int32)
         + (a > 1.25 * scale).to(tl.int32) + (a >= 1.75 * scale).to(tl.int32)
         + (a > 2.5 * scale).to(tl.int32) + (a >= 3.5 * scale).to(tl.int32)
         + (a > 5.0 * scale).to(tl.int32))
    signs = (x.to(tl.uint32, bitcast=True) >> 28) & 8
    even, odd = tl.split(tl.reshape(signs | m, (128, 2)))
    tl.store(dst + tl.arange(0, 128), (even | (odd << 4)).to(tl.uint8))
    tl.store(dst + 128 + tl.arange(0, 16),
             tl.where(peak < float("inf"), sb, 127).to(tl.uint8))
    if trace is not None:
        tl.atomic_add(trace, 1, sem="relaxed")


def store(cache, slots, src):
    if (cache.dtype != torch.uint8 or cache.shape[2:] != (1, 144)
            or cache.stride(-1) != 1 or src.shape[1:] != (1, 256)
            or src.dtype != torch.float16 or slots.ndim != 1
            or slots.numel() > src.size(0)):
        raise ValueError("Invalid SM75 NVFP4 slot, source or cache geometry")
    if slots.numel():
        _sm75_nvfp4_store[(slots.numel(),)](
            cache, src, slots, counters(cache.device), cache.size(0),
            cache.stride(0), cache.stride(1), src.stride(0), src.stride(2),
            slots.stride(0), PAGE=cache.shape[1], num_warps=4)


@triton.jit
def unpack(rows, valid, col):
    # Group pairs into a single contiguous transaction, then interleave nibbles.
    packed = tl.load(rows[:, None] + col[None, :] // 2, mask=valid[:, None], other=0)
    sf = tl.load(rows[:, None] + 128 + col[None, :] // 16, mask=valid[:, None], other=0)
    code = (packed.to(tl.int32) >> (4 * (col[None, :] & 1))) & 15
    mag = code & 7
    bits = tl.where(mag < 2, mag * 0x3800, (14 << 10) + (mag << 9))
    signed = (bits | ((code & 8) << 12)).to(tl.uint16)
    return (signed.to(tl.float16, bitcast=True) * _decode_scale(sf)).to(tl.float16)


@triton.jit
def _sm75_live_end(live_seq, upper, WORLD: tl.constexpr, RANK: tl.constexpr,
                   INTERLEAVE: tl.constexpr):
    # Async scheduling may only have an upper bound on the host. Read the
    # actual global length on device, then apply the DCP ownership rule.
    if live_seq is None:
        return upper
    else:
        seq = tl.maximum(tl.load(live_seq), 0)
        stride = WORLD * INTERLEAVE
        tail = tl.maximum(0, seq % stride - RANK * INTERLEAVE)
        length = seq // stride * INTERLEAVE + tl.minimum(INTERLEAVE, tail)
        return tl.minimum(upper, length)


@triton.jit(do_not_specialize=["start", "n", "pages"])
def _sm75_nvfp4_gather(src, table, out, trace, live_seq, start, n, pages,
                        stride_b, stride_t, WORLD: tl.constexpr, RANK: tl.constexpr,
                        INTERLEAVE: tl.constexpr, PAGE: tl.constexpr, TILE: tl.constexpr):
    i = tl.program_id(0) * TILE + tl.arange(0, TILE)
    # A local window usually starts *inside* a physical page (16384 % 640).
    logical = start + i
    end = _sm75_live_end(live_seq, start + n, WORLD, RANK, INTERLEAVE)
    page = tl.load(table + logical // PAGE, mask=logical < end, other=-1)
    valid = (page >= 0) & (page < pages) & (logical < end)
    rows = src + page.to(tl.int64) * stride_b + (logical % PAGE) * stride_t
    col = tl.arange(0, 256)
    tile = unpack(rows, valid, col)
    tl.store(out + i[:, None] * 256 + col[None, :], tile, mask=i[:, None] < n)
    if trace is not None:
        tl.atomic_add(trace + 2, tl.sum(valid.to(tl.int32), axis=0), sem="relaxed")


@lru_cache(maxsize=4)
def workspace(device, stream):
    # Bound each local shard, reused on the same stream across all QSA layers.
    return torch.empty((2, 16384, 1, 256), dtype=torch.float16, device=device)


def gather(k, v, table, req, n, *, start=0, live_seq=None, world=1, rank=0, interleave=1):
    """Materialize local [start, start + n). Reused on the next gather on this stream."""
    if not (0 < n <= 16384 and k.shape == v.shape and k.shape[2:] == (1, 144)
            and k.dtype == v.dtype == torch.uint8 and table.stride(-1) == 1
            and k.stride(-1) == v.stride(-1) == 1 and start >= 0
            and 0 <= rank < world and interleave > 0
            and (live_seq is None or (live_seq.ndim == 0 and live_seq.dtype == torch.int32
                                      and live_seq.device == k.device))
            and 0 <= req < table.shape[0] and start + n <= table.shape[1] * k.shape[1]):
        raise ValueError("Invalid NVFP4 prefill table or local length")
    pair = workspace(k.device, torch.cuda.current_stream(k.device).cuda_stream)
    for src, out in zip((k, v), pair.unbind()):
        _sm75_nvfp4_gather[(triton.cdiv(n, 8),)](
            src, table[req], out, counters(k.device), live_seq, start, n, src.size(0),
            src.stride(0), src.stride(1), WORLD=world, RANK=rank,
            INTERLEAVE=interleave, PAGE=src.size(1), TILE=8)
    return pair[0, :n], pair[1, :n]
