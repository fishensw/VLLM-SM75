#!/usr/bin/env python3
"""v0.2.1 Wave Q1 Live GPU Bit-Exact Parity & Race Regression Suite.

Tests `libvllm_sm75_aot.so` directly via `ctypes` + `libcudart.so` with ZERO
PyTorch or third-party dependencies (pure Python standard library only):
  1. `sm75_apply_rep_penalty_and_sample_fp16`
     - `out_topk_ids` + `out_topk_vals` extraction mode with `penalty_token_ids=NULL`
     - `out_topk_ids` + `out_topk_vals` extraction mode with non-NULL repetition penalty
       (including duplicate penalty IDs, out-of-shard IDs, positive/negative/`-0.0`/`-inf`)
     - Fused sample + extract edge cases (greedy `temp=0`, stochastic `temp>0`, `-inf`/NaN)
  2. `sm75_topk_vocab_fp16` (if exported by the library)
     - Covers split-vocab (`K <= 32`), fallback-split (`K > 32`), and single-CTA paths
       (`vocab_size = 1024`, `batch_size = 9` at `62080`, and odd `vocab_size = 1029`)
  3. `sm75_vocab_row_lse_fp16` (if exported by the library)
     - Verifies exact `out_max` and relative error `< 1e-3` on `out_sum_exp` and LSE
  4. `sm75_argmax_with_val_fp16` (if exported by the library)
     - Sanity bit-exact parity against Top-1 reference

Specifically targets the `block_fp16_fast_topk_range` (`eff_k <= 32`) SMEM data-race
regression by placing extreme peaks exclusively across warps 1..7 at varied lane/sub
offsets, plus exact FP16 tie-breaking (smaller index wins), `-0.0` vs `+0.0`, `-inf`,
and `NaN` ordering.

Usage:
  python3 -B rt/tests/test_v021_topk_parity.py [--lib PATH] [--cudart PATH] [--device N]
  python3 -B rt/tests/test_v021_topk_parity.py --self-test-cpu
"""
from __future__ import annotations

import argparse
from array import array
import ctypes
import ctypes.util
import glob
import heapq
import json
import math
import os
from pathlib import Path
import random
import struct
import sys
import time
from typing import Any


SM75_OK = 0
CUDA_MEMCPY_HOST_TO_DEVICE = 1
CUDA_MEMCPY_DEVICE_TO_HOST = 2

FP16_POS_ZERO = 0x0000
FP16_NEG_ZERO = 0x8000
FP16_POS_INF = 0x7C00
FP16_NEG_INF = 0xFC00
FP16_QNAN = 0x7E00
FP16_NEG_QNAN = 0xFE01

DEFAULT_VOCAB_SIZES = (1024, 62080)
DEFAULT_BATCH_SIZES = (1, 4)
DEFAULT_EXTRACT_KS = (1, 8, 20, 32, 64, 128, 256)
DEFAULT_VOCAB_OFFSETS = (0, 62080)


# ---------------------------------------------------------------------------
# Pure-stdlib IEEE-754 FP16 / FP32 helpers (zero PyTorch / NumPy dependency)
# ---------------------------------------------------------------------------
def f32_round(x: float) -> float:
    """Round a Python float to IEEE-754 binary32."""
    return struct.unpack("<f", struct.pack("<f", x))[0]


def f32_to_u32(x: float) -> int:
    """Reinterpret IEEE-754 binary32 float as uint32 bits."""
    return struct.unpack("<I", struct.pack("<f", x))[0]


def f32_to_f16_u16(x: float) -> int:
    """Convert float to IEEE-754 binary16 raw uint16 bits (matching __float2half_rn)."""
    if math.isnan(x):
        return FP16_QNAN
    if math.isinf(x):
        return FP16_NEG_INF if math.copysign(1.0, x) < 0.0 else FP16_POS_INF
    if x == 0.0:
        return FP16_NEG_ZERO if math.copysign(1.0, x) < 0.0 else FP16_POS_ZERO
    # FP16 max finite is 65504.0; round-to-nearest-even overflows at >= 65520.0.
    if abs(x) >= 65520.0:
        return FP16_NEG_INF if x < 0.0 else FP16_POS_INF
    return struct.unpack("<H", struct.pack("<e", x))[0]


def f16_u16_to_f32(bits: int) -> float:
    """Convert binary16 raw uint16 bits to exact Python float (binary32 value)."""
    return struct.unpack("<e", struct.pack("<H", bits & 0xFFFF))[0]


def unpack_f16_row_to_floats(raw_u16: array) -> tuple[float, ...]:
    """Unpack an array('H') of binary16 bit patterns to exact float values."""
    return struct.unpack(f"<{len(raw_u16)}e", raw_u16.tobytes())


def cpu_apply_rep_penalty_row(
    raw_u16: array,
    penalty_tokens: list[int],
    rep_penalty: float,
    vocab_offset: int,
) -> array:
    """Reference in-place repetition penalty matching apply_rep_penalty_and_sample_fp16_kernel."""
    out = array("H", raw_u16)
    rp = f32_round(rep_penalty)
    if rp <= 0.0 or rp == 1.0 or not penalty_tokens:
        return out
    inv_rp = f32_round(1.0 / rp)
    vocab_size = len(out)
    seen: set[int] = set()
    for tok in penalty_tokens:
        local = tok - vocab_offset
        if 0 <= local < vocab_size and tok not in seen:
            seen.add(tok)
            v = f16_u16_to_f32(out[local])
            if v > 0.0:
                v_new = f32_round(v * inv_rp)
            else:
                v_new = f32_round(v * rp)
            out[local] = f32_to_f16_u16(v_new)
    return out


def cpu_topk_reference_row(
    raw_u16: array,
    top_k: int,
    vocab_offset: int,
) -> tuple[list[int], list[float], list[int]]:
    """Independent CPU FP32 Top-K reference (descending value, smaller index tie-break).

    Returns (global_ids, vals_f32, vals_u32_bits).
    Rules matching IEEE-754 + contract:
      - Finite values ordered descending (`-0.0 == +0.0`, smaller local_idx wins).
      - `+inf` above all finite values; `-inf` below all finite values.
      - `NaN` strictly below `-inf`, smaller local_idx wins.
      - `vals_f32` preserves exact `__half2float(row[local_idx])` bit pattern (including `-0.0`).
      - If `top_k > vocab_size`, trailing slots padded with `(vocab_offset, -inf)`.
    """
    n = len(raw_u16)
    eff_k = min(top_k, n)
    vals = unpack_f16_row_to_floats(raw_u16)

    def sort_key(idx: int) -> tuple[int, float, int]:
        v = vals[idx]
        if v == v:  # non-NaN
            return (1, v, -idx)
        return (0, 0.0, -idx)

    top_local = heapq.nlargest(eff_k, range(n), key=sort_key)
    ids: list[int] = [vocab_offset + i for i in top_local]
    out_vals: list[float] = [vals[i] for i in top_local]
    out_bits: list[int] = [f32_to_u32(vals[i]) for i in top_local]

    neg_inf_bits = f32_to_u32(float("-inf"))
    while len(ids) < top_k:
        ids.append(vocab_offset)
        out_vals.append(float("-inf"))
        out_bits.append(neg_inf_bits)
    return ids, out_vals, out_bits


def cpu_row_lse_reference(raw_u16: array) -> tuple[float, float]:
    """Exact FP64 reference for sm75_vocab_row_lse_fp16 (out_max, out_sum_exp)."""
    vals = unpack_f16_row_to_floats(raw_u16)
    max_v = float("-inf")
    pos_inf_cnt = 0
    for v in vals:
        if math.isnan(v) or v == float("-inf"):
            continue
        if v == float("inf"):
            pos_inf_cnt += 1
        elif v > max_v:
            max_v = v
    if pos_inf_cnt > 0:
        return float("inf"), float(pos_inf_cnt)
    if max_v == float("-inf"):
        return float("-inf"), 0.0
    sum_exp = 0.0
    for v in vals:
        if math.isnan(v) or v == float("-inf"):
            continue
        sum_exp += math.exp(v - max_v)
    return max_v, sum_exp


def compare_topk_bit_exact(
    got_ids: list[int],
    got_vals: list[float],
    got_bits: list[int],
    ref_ids: list[int],
    ref_vals: list[float],
    ref_bits: list[int],
    context: str,
) -> None:
    """Assert 100% bit-exact parity for Top-K ids and FP32 value bit patterns."""
    if len(got_ids) != len(ref_ids) or len(got_bits) != len(ref_bits):
        raise AssertionError(
            f"[{context}] length mismatch: got=({len(got_ids)}, {len(got_bits)}) "
            f"ref=({len(ref_ids)}, {len(ref_bits)})"
        )
    for pos, (gi, ri, gv, rv, gb, rb) in enumerate(
        zip(got_ids, ref_ids, got_vals, ref_vals, got_bits, ref_bits)
    ):
        if gi != ri:
            raise AssertionError(
                f"[{context}] id mismatch at rank {pos}: got_id={gi} (val={gv!r}, bits=0x{gb:08x}) "
                f"vs ref_id={ri} (val={rv!r}, bits=0x{rb:08x})"
            )
        if math.isnan(rv):
            if not math.isnan(gv):
                raise AssertionError(
                    f"[{context}] NaN mismatch at rank {pos}: got={gv!r} (0x{gb:08x}) expected NaN"
                )
        elif gb != rb:
            raise AssertionError(
                f"[{context}] val bit mismatch at rank {pos} (id={gi}): "
                f"got={gv!r} (0x{gb:08x}) vs ref={rv!r} (0x{rb:08x})"
            )


# ---------------------------------------------------------------------------
# Adversarial & Realistic FP16 Input Generators
# ---------------------------------------------------------------------------
def build_adversarial_batch(
    batch_size: int,
    vocab_size: int,
    seed: int,
) -> list[array]:
    """Build FP16 rows covering positive/negative, ties, warp 1..7 peaks, -0.0, -inf.

    Row patterns (cycled across batch rows):
      row % 4 == 0: Warp 1..7 extreme peaks ONLY (warp 0 strictly depressed <= -2.0)
                    + exact cross-warp ties + `-0.0` + `-inf` -> direct race detector!
      row % 4 == 1: Mixed positive/negative random + dense ties across all 8 warps
                    + extreme positive (up to 65504.0) & negative (-65504.0) + `-inf`
      row % 4 == 2: Zero-frontier stress: top values are ONLY `-0.0` and `+0.0` placed
                    in alternating order across warps 0..7, rest negative & `-inf`
      row % 4 == 3: Sparse `-inf`-dominant row: only 12 finite values (all in warps 1..7)
                    + `-0.0` + rest `-inf`, forcing `-inf` ties into Top-K when K > 12
    """
    rng = random.Random(seed)
    rows: list[array] = []

    for b in range(batch_size):
        mode = b % 4
        if mode == 0:
            # Base: warp 0 indices (idx % 2048 < 256) strictly <= -2.0;
            # other indices in [-12.0, 2.0].
            base_vals = [0] * vocab_size
            for i in range(vocab_size):
                in_warp0 = (i & 2047) < 256
                if in_warp0:
                    v = rng.uniform(-14.0, -2.5)
                else:
                    v = rng.uniform(-12.0, 2.0)
                base_vals[i] = f32_to_f16_u16(v)
            row = array("H", base_vals)

            # Inject -inf and -0.0 across warps.
            for idx in range(13, vocab_size, 197):
                row[idx] = FP16_NEG_INF
            for idx in range(29, vocab_size, 251):
                row[idx] = FP16_NEG_ZERO

            # Inject extreme peaks strictly in warps 1..7 at varied lane & uint4 sub-offsets!
            # Remember: thread tid = warp*32 + lane reads uint4 at vi = tid + 256*k ->
            # local indices [warp*256 + lane*8 + sub + 2048*k].
            peak_specs = [
                (1, 0, 0, 65504.0),
                (2, 7, 3, 1024.0),
                (3, 15, 5, 512.0),
                (4, 23, 7, 256.0),
                (5, 31, 1, 128.0),
                (6, 11, 6, 96.5),
                (7, 19, 2, 88.25),
                (1, 30, 4, 72.0),
                (2, 1, 7, 64.5),
                (3, 28, 0, 55.25),
                (5, 5, 3, 44.0),
                (6, 22, 5, 39.5),
                (7, 3, 6, 33.75),
                (4, 14, 1, 29.25),
            ]
            for warp_id, lane_id, sub_id, val in peak_specs:
                idx = warp_id * 256 + lane_id * 8 + sub_id
                if idx < vocab_size:
                    row[idx] = f32_to_f16_u16(val)
                else:
                    # For vocab_size == 1024 (warps 0..3 active), fold into warps 1..3.
                    folded_w = 1 + ((warp_id - 1) % 3)
                    fidx = folded_w * 256 + lane_id * 8 + sub_id
                    if fidx < vocab_size and f16_u16_to_f32(row[fidx]) < 25.0:
                        row[fidx] = f32_to_f16_u16(val)

            # Inject exact ties across warps 1..7 (and higher 2048-strides for 62080).
            tie_hi = f32_to_f16_u16(24.5)
            tie_mid = f32_to_f16_u16(18.25)
            for k_t in range(16):
                w = 1 + (k_t % (7 if vocab_size >= 2048 else 3))
                stride_blk = (k_t // 7) * 2048 if vocab_size >= 4096 else 0
                idx = stride_blk + w * 256 + ((k_t * 17) % 240)
                if idx < vocab_size:
                    row[idx] = tie_hi if (k_t % 2 == 0) else tie_mid

            # Also sprinkle high-end peaks near the end of vocab (tail & last chunks).
            if vocab_size > 2048:
                for tail_off, val in (
                    (vocab_size - 1, 41.5),
                    (vocab_size - 7, 41.5),
                    (vocab_size - 33, 37.25),
                    (vocab_size // 2 + 257, 49.0),
                    (vocab_size // 2 + 773, 49.0),
                ):
                    row[tail_off] = f32_to_f16_u16(val)

        elif mode == 1:
            # Mixed positive/negative logits + dense ties across ALL 8 warps including warp 0.
            row = array("H", (f32_to_f16_u16(rng.uniform(-16.0, 10.0)) for _ in range(vocab_size)))
            for idx in range(7, vocab_size, 311):
                row[idx] = FP16_NEG_INF
            for idx in range(11, vocab_size, 223):
                row[idx] = FP16_NEG_ZERO
            for idx in range(19, vocab_size, 229):
                row[idx] = FP16_POS_ZERO
            # Dense ties of 48 identical entries spanning all warps (exercises tie-break in K=32/64/256).
            tie_v = f32_to_f16_u16(15.75)
            step = max(1, vocab_size // 53)
            for m in range(48):
                idx = (m * step + (m % 7)) % vocab_size
                row[idx] = tie_v
            # Extreme finite extremes across warps.
            for w in range(min(8, max(1, vocab_size // 256))):
                idx = w * 256 + (w * 9 + 3)
                if idx < vocab_size:
                    row[idx] = f32_to_f16_u16(20.0 + w * 3.5)
            row[vocab_size - 2] = f32_to_f16_u16(-65504.0)
            row[min(vocab_size - 1, 777)] = f32_to_f16_u16(65504.0)

        elif mode == 2:
            # Zero-frontier stress: max values are -0.0 and +0.0 interleaved across warps;
            # all other values strictly negative or -inf!
            row = array("H", (f32_to_f16_u16(rng.uniform(-25.0, -0.125)) for _ in range(vocab_size)))
            for idx in range(5, vocab_size, 17):
                row[idx] = FP16_NEG_INF
            # Place 40 alternating -0.0 and +0.0 across warps 0..7 (exact tie-break by index!).
            zero_positions: list[int] = []
            max_w = 8 if vocab_size >= 2048 else 4
            for z in range(40):
                w = z % max_w
                blk = (z // max_w) * 2048 if vocab_size >= 12288 else 0
                idx = blk + w * 256 + ((z * 13 + 3) % 248)
                if idx < vocab_size:
                    zero_positions.append(idx)
            for rank_z, idx in enumerate(sorted(set(zero_positions))):
                # Alternate -0.0 and +0.0 so both orderings (-0.0 before +0.0 and vice versa) appear.
                row[idx] = FP16_NEG_ZERO if (rank_z % 2 == 0) else FP16_POS_ZERO

        else:
            # Sparse -inf-dominant row: mostly -inf, with 12 finite values in warps 1..7 + -0.0.
            row = array("H", [FP16_NEG_INF] * vocab_size)
            finite_spots = [
                (259, 9.5),
                (517, 9.5),
                (771, 4.25),
                (300, -0.0),
                (600, 0.0),
                (899, -1.5),
                (950, -12.0),
            ]
            if vocab_size >= 2048:
                finite_spots.extend([
                    (1027, 19.25),
                    (1291, 19.25),
                    (1555, 14.0),
                    (1819, 11.5),
                    (vocab_size - 3, 22.0),
                ])
            for idx, val in finite_spots:
                if idx < vocab_size:
                    row[idx] = f32_to_f16_u16(val)
        rows.append(row)

    return rows


def build_lse_batch(
    batch_size: int,
    vocab_size: int,
    seed: int,
) -> list[array]:
    """Build FP16 rows for sm75_vocab_row_lse_fp16 parity testing."""
    rng = random.Random(seed)
    rows: list[array] = []
    for b in range(batch_size):
        mode = b % 4
        if mode == 0:
            # Moderate logits [-8, +8] + peaks in warps 1..7 + -0.0 + -inf.
            row = array("H", (f32_to_f16_u16(rng.uniform(-8.0, 6.0)) for _ in range(vocab_size)))
            for idx in range(11, vocab_size, 173):
                row[idx] = FP16_NEG_INF
            for idx in range(23, vocab_size, 211):
                row[idx] = FP16_NEG_ZERO
            for w in range(1, min(8, max(2, vocab_size // 256))):
                idx = w * 256 + w * 11 + 5
                if idx < vocab_size:
                    row[idx] = f32_to_f16_u16(9.5 + 0.5 * w)
        elif mode == 1:
            # Large peaks across warps 1..7 testing rescaling stability (up to 65504.0).
            row = array("H", (f32_to_f16_u16(rng.uniform(-20.0, 20.0)) for _ in range(vocab_size)))
            row[min(vocab_size - 1, 777)] = f32_to_f16_u16(65504.0)
            row[min(vocab_size - 1, 333)] = f32_to_f16_u16(65504.0)
            row[min(vocab_size - 1, 100)] = FP16_NEG_INF
            row[min(vocab_size - 1, 200)] = FP16_NEG_ZERO
        elif mode == 2:
            # All negative + -0.0 + +0.0 + -inf.
            row = array("H", (f32_to_f16_u16(rng.uniform(-15.0, -0.25)) for _ in range(vocab_size)))
            for idx in range(0, vocab_size, 37):
                row[idx] = FP16_NEG_INF
            row[min(vocab_size - 1, 260)] = FP16_NEG_ZERO
            row[min(vocab_size - 1, 520)] = FP16_POS_ZERO
        else:
            # Nearly all -inf with sparse finite spikes across warps.
            row = array("H", [FP16_NEG_INF] * vocab_size)
            for k in range(16):
                idx = (k * max(1, vocab_size // 17) + 3) % vocab_size
                row[idx] = f32_to_f16_u16(-4.0 + 0.75 * k)
        rows.append(row)
    return rows


def build_penalty_inputs(
    batch_size: int,
    vocab_size: int,
    vocab_offset: int,
    rows: list[array],
) -> tuple[list[list[int]], list[int], list[float], int]:
    """Build realistic repetition-penalty arrays with duplicates & out-of-shard tokens.

    Targets top peaks from each row so repetition penalty visibly reshuffles the Top-K
    ranking (positive peaks shrink, negative values become more negative, duplicates
    are applied strictly ONCE, and out-of-shard tokens are ignored).
    """
    max_penalty_len = 24
    pen_ids_2d: list[list[int]] = []
    pen_lens: list[int] = []
    rep_pens: list[float] = []

    rp_choices = (1.25, 1.5, 2.0, 1.125)
    for b in range(batch_size):
        # Find top 6 local indices of this row to penalize some peaks + some negatives.
        top_ids, _, _ = cpu_topk_reference_row(rows[b], min(8, vocab_size), 0)
        p_list: list[int] = []
        # Include duplicates of top peak to test duplicate-safe penalty logic.
        if top_ids:
            g0 = vocab_offset + top_ids[0]
            p_list.extend([g0, g0, g0])
        for loc in top_ids[1:5]:
            p_list.append(vocab_offset + loc)
        # Include a negative / -0.0 / -inf local index.
        for loc in (0, 13, 29, min(vocab_size - 1, 259), vocab_size - 1):
            p_list.append(vocab_offset + loc)
        # Include out-of-shard tokens (must be ignored by kernel).
        p_list.append(-1)
        if vocab_offset > 0:
            p_list.append(vocab_offset - 1)
            p_list.append(0)
        p_list.append(vocab_offset + vocab_size)
        p_list.append(vocab_offset + vocab_size + 77)
        # Repeat an earlier local token near the end to test non-adjacent duplicates.
        if len(top_ids) > 2:
            p_list.append(vocab_offset + top_ids[2])

        p_list = p_list[:max_penalty_len]
        plen = len(p_list)
        padded = p_list + [-1] * (max_penalty_len - plen)
        pen_ids_2d.append(padded)
        pen_lens.append(plen)
        rep_pens.append(rp_choices[b % len(rp_choices)])

    return pen_ids_2d, pen_lens, rep_pens, max_penalty_len


# ---------------------------------------------------------------------------
# CUDA Runtime & AOT Library Loader via ctypes (Zero PyTorch)
# ---------------------------------------------------------------------------
def resolve_aot_lib_path(explicit: str | None) -> Path:
    """Locate libvllm_sm75_aot.so from --lib, env var, or default build paths."""
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit))
    for env_key in ("VLLM_SM75_AOT_SO", "SM75_AOT_LIB"):
        env_val = os.environ.get(env_key)
        if env_val:
            candidates.append(Path(env_val))

    here = Path(__file__).resolve()
    if len(here.parents) >= 3:
        candidates.append(here.parents[1] / "build" / "libvllm_sm75_aot.so")
        candidates.append(here.parents[2] / "libvllm_sm75_aot.so")
    candidates.extend([
        Path("/work/libvllm_sm75_aot.so"),
        Path("/work/rt/build/libvllm_sm75_aot.so"),
        Path("/usr/local/lib/libvllm_sm75_aot.so"),
        Path.cwd() / "libvllm_sm75_aot.so",
        Path.cwd() / "rt" / "build" / "libvllm_sm75_aot.so",
    ])

    for p in candidates:
        if p.is_file():
            return p
    searched = ", ".join(str(p) for p in candidates)
    raise FileNotFoundError(f"libvllm_sm75_aot.so not found; pass --lib PATH. Searched: {searched}")


def load_libcudart(explicit: str | None) -> tuple[ctypes.CDLL, str]:
    """Load libcudart.so via ctypes without PyTorch."""
    names: list[str] = []
    if explicit:
        names.append(explicit)
    found = ctypes.util.find_library("cudart")
    if found:
        names.append(found)
    names.extend([
        "libcudart.so",
        "libcudart.so.13",
        "libcudart.so.12",
        "libcudart.so.11.0",
        "/usr/local/cuda/lib64/libcudart.so",
        "/usr/local/cuda/lib64/libcudart.so.13",
        "/usr/local/cuda/lib64/libcudart.so.12",
        "/usr/local/cuda/targets/x86_64-linux/lib/libcudart.so",
    ])
    for pattern in (
        "/usr/local/cuda*/lib64/libcudart.so*",
        "/usr/lib/x86_64-linux-gnu/libcudart.so*",
        "/usr/lib64/libcudart.so*",
    ):
        for match in sorted(glob.glob(pattern)):
            if match not in names:
                names.append(match)

    errors: list[str] = []
    for name in names:
        try:
            lib = ctypes.CDLL(name)
            return lib, name
        except OSError as exc:
            errors.append(f"{name}: {exc}")
    raise OSError("Failed to load libcudart.so; pass --cudart PATH. Tried: " + "; ".join(errors[:8]))


class CudaRuntime:
    """Thin ctypes wrapper around libcudart.so."""

    def __init__(self, explicit_path: str | None = None, device: int | None = None) -> None:
        self.lib, self.path = load_libcudart(explicit_path)

        self.lib.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
        self.lib.cudaMalloc.restype = ctypes.c_int

        self.lib.cudaFree.argtypes = [ctypes.c_void_p]
        self.lib.cudaFree.restype = ctypes.c_int

        self.lib.cudaMemcpy.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int,
        ]
        self.lib.cudaMemcpy.restype = ctypes.c_int

        self.lib.cudaMemset.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]
        self.lib.cudaMemset.restype = ctypes.c_int

        self.lib.cudaStreamCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        self.lib.cudaStreamCreate.restype = ctypes.c_int

        self.lib.cudaStreamSynchronize.argtypes = [ctypes.c_void_p]
        self.lib.cudaStreamSynchronize.restype = ctypes.c_int

        self.lib.cudaStreamDestroy.argtypes = [ctypes.c_void_p]
        self.lib.cudaStreamDestroy.restype = ctypes.c_int

        self.lib.cudaDeviceSynchronize.argtypes = []
        self.lib.cudaDeviceSynchronize.restype = ctypes.c_int

        self.lib.cudaGetLastError.argtypes = []
        self.lib.cudaGetLastError.restype = ctypes.c_int

        self.lib.cudaGetErrorString.argtypes = [ctypes.c_int]
        self.lib.cudaGetErrorString.restype = ctypes.c_char_p

        self.lib.cudaSetDevice.argtypes = [ctypes.c_int]
        self.lib.cudaSetDevice.restype = ctypes.c_int

        self.lib.cudaGetDevice.argtypes = [ctypes.POINTER(ctypes.c_int)]
        self.lib.cudaGetDevice.restype = ctypes.c_int

        if device is not None:
            self.check(self.lib.cudaSetDevice(device), f"cudaSetDevice({device})")
        cur_dev = ctypes.c_int(-1)
        self.check(self.lib.cudaGetDevice(ctypes.byref(cur_dev)), "cudaGetDevice")
        self.device_id = cur_dev.value

        stream = ctypes.c_void_p(0)
        self.check(self.lib.cudaStreamCreate(ctypes.byref(stream)), "cudaStreamCreate")
        self.stream = stream

    def check(self, code: int, op: str) -> None:
        if code != 0:
            msg_b = self.lib.cudaGetErrorString(code)
            msg = msg_b.decode("utf-8", errors="replace") if msg_b else str(code)
            raise RuntimeError(f"CUDA error in {op}: code={code} ({msg})")

    def malloc(self, nbytes: int) -> ctypes.c_void_p:
        ptr = ctypes.c_void_p(0)
        alloc_bytes = max(1, nbytes)
        self.check(self.lib.cudaMalloc(ctypes.byref(ptr), alloc_bytes), f"cudaMalloc({alloc_bytes})")
        return ptr

    def free(self, ptr: ctypes.c_void_p | None) -> None:
        if ptr and ptr.value:
            self.check(self.lib.cudaFree(ptr), "cudaFree")

    def memset(self, ptr: ctypes.c_void_p, value: int, nbytes: int) -> None:
        if nbytes > 0:
            self.check(self.lib.cudaMemset(ptr, value, nbytes), f"cudaMemset({nbytes})")

    def h2d(self, dst_dev: ctypes.c_void_p, data: bytes) -> None:
        if not data:
            return
        buf = ctypes.create_string_buffer(data, len(data))
        self.check(
            self.lib.cudaMemcpy(dst_dev, ctypes.cast(buf, ctypes.c_void_p), len(data), CUDA_MEMCPY_HOST_TO_DEVICE),
            f"cudaMemcpy(H2D, {len(data)})",
        )

    def d2h(self, src_dev: ctypes.c_void_p, nbytes: int) -> bytes:
        if nbytes <= 0:
            return b""
        buf = ctypes.create_string_buffer(nbytes)
        self.check(
            self.lib.cudaMemcpy(ctypes.cast(buf, ctypes.c_void_p), src_dev, nbytes, CUDA_MEMCPY_DEVICE_TO_HOST),
            f"cudaMemcpy(D2H, {nbytes})",
        )
        return buf.raw

    def sync(self) -> None:
        self.check(self.lib.cudaStreamSynchronize(self.stream), "cudaStreamSynchronize")
        self.check(self.lib.cudaGetLastError(), "cudaGetLastError")

    def close(self) -> None:
        if getattr(self, "stream", None) and self.stream.value:
            self.lib.cudaStreamDestroy(self.stream)
            self.stream = ctypes.c_void_p(0)


class DeviceBuffer:
    """RAII wrapper for a single CUDA device allocation."""

    def __init__(self, cuda: CudaRuntime, nbytes: int, init_bytes: bytes | None = None) -> None:
        self.cuda = cuda
        self.nbytes = nbytes
        self.ptr = cuda.malloc(nbytes)
        if init_bytes is not None:
            cuda.h2d(self.ptr, init_bytes)

    def upload(self, data: bytes) -> None:
        if len(data) > self.nbytes:
            raise ValueError(f"upload size {len(data)} exceeds buffer {self.nbytes}")
        self.cuda.h2d(self.ptr, data)

    def download(self, nbytes: int | None = None) -> bytes:
        n = self.nbytes if nbytes is None else nbytes
        return self.cuda.d2h(self.ptr, n)

    def fill_poison(self, byte_val: int = 0xA5) -> None:
        self.cuda.memset(self.ptr, byte_val, self.nbytes)

    def close(self) -> None:
        if self.ptr and self.ptr.value:
            self.cuda.free(self.ptr)
            self.ptr = ctypes.c_void_p(0)

    def __enter__(self) -> "DeviceBuffer":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def bind_aot_symbols(lib: ctypes.CDLL) -> dict[str, bool]:
    """Bind C-ABI signatures strictly matching rt/csrc/include/sm75_aot.h."""
    present: dict[str, bool] = {}

    if hasattr(lib, "sm75_aot_abi_version"):
        lib.sm75_aot_abi_version.argtypes = []
        lib.sm75_aot_abi_version.restype = ctypes.c_int32
        present["sm75_aot_abi_version"] = True
    else:
        present["sm75_aot_abi_version"] = False

    if not hasattr(lib, "sm75_apply_rep_penalty_and_sample_fp16"):
        raise AttributeError("Required symbol sm75_apply_rep_penalty_and_sample_fp16 not exported")
    lib.sm75_apply_rep_penalty_and_sample_fp16.argtypes = [
        ctypes.c_void_p,  # logits_inout
        ctypes.c_void_p,  # penalty_token_ids
        ctypes.c_void_p,  # penalty_lens
        ctypes.c_void_p,  # rep_penalties
        ctypes.c_void_p,  # temperatures
        ctypes.c_void_p,  # top_ks
        ctypes.c_void_p,  # top_ps
        ctypes.c_void_p,  # min_ps
        ctypes.c_void_p,  # seeds
        ctypes.c_void_p,  # out_token_ids
        ctypes.c_void_p,  # out_probs
        ctypes.c_void_p,  # out_topk_ids
        ctypes.c_void_p,  # out_topk_vals
        ctypes.c_int32,   # batch_size
        ctypes.c_int32,   # vocab_size
        ctypes.c_int32,   # vocab_offset
        ctypes.c_int32,   # max_penalty_len
        ctypes.c_int32,   # extract_k
        ctypes.c_void_p,  # stream
    ]
    lib.sm75_apply_rep_penalty_and_sample_fp16.restype = ctypes.c_int32
    present["sm75_apply_rep_penalty_and_sample_fp16"] = True

    if hasattr(lib, "sm75_topk_vocab_fp16"):
        lib.sm75_topk_vocab_fp16.argtypes = [
            ctypes.c_void_p,  # logits
            ctypes.c_void_p,  # out_ids
            ctypes.c_void_p,  # out_vals
            ctypes.c_int32,   # batch_size
            ctypes.c_int32,   # vocab_size
            ctypes.c_int32,   # vocab_offset
            ctypes.c_int32,   # top_k
            ctypes.c_void_p,  # stream
        ]
        lib.sm75_topk_vocab_fp16.restype = ctypes.c_int32
        present["sm75_topk_vocab_fp16"] = True
    else:
        present["sm75_topk_vocab_fp16"] = False

    if hasattr(lib, "sm75_vocab_row_lse_fp16"):
        lib.sm75_vocab_row_lse_fp16.argtypes = [
            ctypes.c_void_p,  # logits
            ctypes.c_void_p,  # out_max
            ctypes.c_void_p,  # out_sum_exp
            ctypes.c_int32,   # num_rows
            ctypes.c_int32,   # vocab_local
            ctypes.c_void_p,  # stream
        ]
        lib.sm75_vocab_row_lse_fp16.restype = ctypes.c_int32
        present["sm75_vocab_row_lse_fp16"] = True
    else:
        present["sm75_vocab_row_lse_fp16"] = False

    if hasattr(lib, "sm75_argmax_with_val_fp16"):
        lib.sm75_argmax_with_val_fp16.argtypes = [
            ctypes.c_void_p,  # logits
            ctypes.c_void_p,  # out_ids
            ctypes.c_void_p,  # out_vals
            ctypes.c_int32,   # batch_size
            ctypes.c_int32,   # vocab_size
            ctypes.c_int32,   # vocab_offset
            ctypes.c_void_p,  # stream
        ]
        lib.sm75_argmax_with_val_fp16.restype = ctypes.c_int32
        present["sm75_argmax_with_val_fp16"] = True
    else:
        present["sm75_argmax_with_val_fp16"] = False

    return present


def pack_rows_fp16(rows: list[array]) -> bytes:
    return b"".join(r.tobytes() for r in rows)


def pack_i32(vals: list[int]) -> bytes:
    return struct.pack(f"<{len(vals)}i", *vals)


def pack_f32(vals: list[float]) -> bytes:
    return struct.pack(f"<{len(vals)}f", *vals)


def pack_u64(vals: list[int]) -> bytes:
    return struct.pack(f"<{len(vals)}Q", *vals)


def unpack_topk_outputs(
    ids_bytes: bytes,
    vals_bytes: bytes,
    batch_size: int,
    k: int,
) -> tuple[list[list[int]], list[list[float]], list[list[int]]]:
    total = batch_size * k
    ids_flat = struct.unpack(f"<{total}i", ids_bytes)
    vals_flat = struct.unpack(f"<{total}f", vals_bytes)
    bits_flat = struct.unpack(f"<{total}I", vals_bytes)
    ids_rows = [list(ids_flat[b * k:(b + 1) * k]) for b in range(batch_size)]
    vals_rows = [list(vals_flat[b * k:(b + 1) * k]) for b in range(batch_size)]
    bits_rows = [list(bits_flat[b * k:(b + 1) * k]) for b in range(batch_size)]
    return ids_rows, vals_rows, bits_rows


# ---------------------------------------------------------------------------
# GPU Test Suites
# ---------------------------------------------------------------------------
def run_apply_rep_penalty_and_topk_matrix(
    lib: ctypes.CDLL,
    cuda: CudaRuntime,
    has_topk_vocab: bool,
    has_argmax_val: bool,
) -> dict[str, Any]:
    """Full matrix for sm75_apply_rep_penalty_and_sample_fp16 (NULL & non-NULL penalty)
    and sm75_topk_vocab_fp16 across vocab_size, batch_size, vocab_offset, and extract_k."""
    max_k = max(DEFAULT_EXTRACT_KS)
    cases_passed = 0
    topk_vocab_passed = 0
    argmax_passed = 0

    for vocab_size in DEFAULT_VOCAB_SIZES:
        for batch_size in DEFAULT_BATCH_SIZES:
            rows = build_adversarial_batch(
                batch_size, vocab_size, seed=202601 + vocab_size * 17 + batch_size
            )
            raw_logits_bytes = pack_rows_fp16(rows)

            # Precompute CPU Top-256 reference once for penalty_token_ids=NULL (local_idx).
            ref_nopen_local = [cpu_topk_reference_row(r, max_k, 0) for r in rows]

            with (
                DeviceBuffer(cuda, len(raw_logits_bytes), raw_logits_bytes) as d_logits,
                DeviceBuffer(cuda, batch_size * max_k * 4) as d_out_ids,
                DeviceBuffer(cuda, batch_size * max_k * 4) as d_out_vals,
            ):
                for vocab_offset in DEFAULT_VOCAB_OFFSETS:
                    # --- (A) penalty_token_ids = NULL ---
                    d_logits.upload(raw_logits_bytes)
                    for k in DEFAULT_EXTRACT_KS:
                        d_out_ids.fill_poison()
                        d_out_vals.fill_poison()
                        rc = lib.sm75_apply_rep_penalty_and_sample_fp16(
                            d_logits.ptr,
                            None, None, None,  # penalty_token_ids, penalty_lens, rep_penalties
                            None, None, None, None, None,  # temps, top_ks, top_ps, min_ps, seeds
                            None, None,  # out_token_ids, out_probs
                            d_out_ids.ptr,
                            d_out_vals.ptr,
                            batch_size,
                            vocab_size,
                            vocab_offset,
                            0,
                            k,
                            cuda.stream,
                        )
                        if rc != SM75_OK:
                            raise AssertionError(
                                f"sm75_apply_rep_penalty_and_sample_fp16(NULL pen, V={vocab_size}, "
                                f"B={batch_size}, off={vocab_offset}, K={k}) returned rc={rc}"
                            )
                        cuda.sync()
                        g_ids, g_vals, g_bits = unpack_topk_outputs(
                            d_out_ids.download(batch_size * k * 4),
                            d_out_vals.download(batch_size * k * 4),
                            batch_size,
                            k,
                        )
                        for b in range(batch_size):
                            r_local_ids, r_vals, r_bits = ref_nopen_local[b]
                            r_ids = [vocab_offset + x for x in r_local_ids[:k]]
                            compare_topk_bit_exact(
                                g_ids[b], g_vals[b], g_bits[b],
                                r_ids, r_vals[:k], r_bits[:k],
                                f"sample_extract(no_pen,V={vocab_size},B={batch_size},b={b},off={vocab_offset},K={k})",
                            )
                        cases_passed += 1

                        # --- (B) sm75_topk_vocab_fp16 (if exported) ---
                        if has_topk_vocab:
                            d_out_ids.fill_poison()
                            d_out_vals.fill_poison()
                            rc_tk = lib.sm75_topk_vocab_fp16(
                                d_logits.ptr,
                                d_out_ids.ptr,
                                d_out_vals.ptr,
                                batch_size,
                                vocab_size,
                                vocab_offset,
                                k,
                                cuda.stream,
                            )
                            if rc_tk != SM75_OK:
                                raise AssertionError(
                                    f"sm75_topk_vocab_fp16(V={vocab_size},B={batch_size},"
                                    f"off={vocab_offset},K={k}) returned rc={rc_tk}"
                                )
                            cuda.sync()
                            tk_ids, tk_vals, tk_bits = unpack_topk_outputs(
                                d_out_ids.download(batch_size * k * 4),
                                d_out_vals.download(batch_size * k * 4),
                                batch_size,
                                k,
                            )
                            for b in range(batch_size):
                                r_local_ids, r_vals, r_bits = ref_nopen_local[b]
                                r_ids = [vocab_offset + x for x in r_local_ids[:k]]
                                compare_topk_bit_exact(
                                    tk_ids[b], tk_vals[b], tk_bits[b],
                                    r_ids, r_vals[:k], r_bits[:k],
                                    f"topk_vocab(V={vocab_size},B={batch_size},b={b},off={vocab_offset},K={k})",
                                )
                            topk_vocab_passed += 1

                    # --- (C) sm75_argmax_with_val_fp16 sanity (if exported) ---
                    if has_argmax_val:
                        d_out_ids.fill_poison()
                        d_out_vals.fill_poison()
                        rc_am = lib.sm75_argmax_with_val_fp16(
                            d_logits.ptr,
                            d_out_ids.ptr,
                            d_out_vals.ptr,
                            batch_size,
                            vocab_size,
                            vocab_offset,
                            cuda.stream,
                        )
                        if rc_am != SM75_OK:
                            raise AssertionError(f"sm75_argmax_with_val_fp16 rc={rc_am}")
                        cuda.sync()
                        am_ids, am_vals, am_bits = unpack_topk_outputs(
                            d_out_ids.download(batch_size * 4),
                            d_out_vals.download(batch_size * 4),
                            batch_size,
                            1,
                        )
                        for b in range(batch_size):
                            r_local_ids, r_vals, r_bits = ref_nopen_local[b]
                            compare_topk_bit_exact(
                                am_ids[b], am_vals[b], am_bits[b],
                                [vocab_offset + r_local_ids[0]], [r_vals[0]], [r_bits[0]],
                                f"argmax_with_val(V={vocab_size},B={batch_size},b={b},off={vocab_offset})",
                            )
                        argmax_passed += 1

                    # --- (D) penalty_token_ids != NULL (with duplicates + out-of-shard) ---
                    pen_ids_2d, pen_lens, rep_pens, max_pen_len = build_penalty_inputs(
                        batch_size, vocab_size, vocab_offset, rows
                    )
                    pen_rows_ref = [
                        cpu_apply_rep_penalty_row(
                            rows[b], pen_ids_2d[b][:pen_lens[b]], rep_pens[b], vocab_offset
                        )
                        for b in range(batch_size)
                    ]
                    ref_pen = [
                        cpu_topk_reference_row(pen_rows_ref[b], max_k, vocab_offset)
                        for b in range(batch_size)
                    ]
                    flat_pen_ids = [tok for prow in pen_ids_2d for tok in prow]

                    with (
                        DeviceBuffer(cuda, len(flat_pen_ids) * 4, pack_i32(flat_pen_ids)) as d_pen_ids,
                        DeviceBuffer(cuda, batch_size * 4, pack_i32(pen_lens)) as d_pen_lens,
                        DeviceBuffer(cuda, batch_size * 4, pack_f32(rep_pens)) as d_rep_pens,
                    ):
                        for k in DEFAULT_EXTRACT_KS:
                            # Must re-upload fresh logits before every in-place rep-penalty call!
                            d_logits.upload(raw_logits_bytes)
                            d_out_ids.fill_poison()
                            d_out_vals.fill_poison()
                            rc = lib.sm75_apply_rep_penalty_and_sample_fp16(
                                d_logits.ptr,
                                d_pen_ids.ptr,
                                d_pen_lens.ptr,
                                d_rep_pens.ptr,
                                None, None, None, None, None,
                                None, None,
                                d_out_ids.ptr,
                                d_out_vals.ptr,
                                batch_size,
                                vocab_size,
                                vocab_offset,
                                max_pen_len,
                                k,
                                cuda.stream,
                            )
                            if rc != SM75_OK:
                                raise AssertionError(
                                    f"sm75_apply_rep_penalty_and_sample_fp16(pen, V={vocab_size}, "
                                    f"B={batch_size}, off={vocab_offset}, K={k}) returned rc={rc}"
                                )
                            cuda.sync()
                            g_ids, g_vals, g_bits = unpack_topk_outputs(
                                d_out_ids.download(batch_size * k * 4),
                                d_out_vals.download(batch_size * k * 4),
                                batch_size,
                                k,
                            )
                            for b in range(batch_size):
                                r_ids, r_vals, r_bits = ref_pen[b]
                                compare_topk_bit_exact(
                                    g_ids[b], g_vals[b], g_bits[b],
                                    r_ids[:k], r_vals[:k], r_bits[:k],
                                    f"sample_extract(pen,V={vocab_size},B={batch_size},b={b},off={vocab_offset},K={k})",
                                )
                            cases_passed += 1

    return {
        "apply_rep_penalty_and_sample_cases": cases_passed,
        "topk_vocab_cases": topk_vocab_passed,
        "argmax_with_val_cases": argmax_passed,
    }


def run_edge_and_race_stress_tests(
    lib: ctypes.CDLL,
    cuda: CudaRuntime,
    has_topk_vocab: bool,
    stress_iters: int,
) -> dict[str, Any]:
    """Targeted regression tests for:
      1. Repeated SMEM race stress at eff_k in (1, 8, 20, 32) with peaks strictly in warps 1..7.
      2. NaN vs -inf ordering (`-inf` must strictly beat `NaN`) + non-finite softmax safety.
      3. Non-multiple-of-8 vocab_size (1029) exercising pre/tail scalar paths.
      4. `batch_size = 9` at `vocab_size = 62080, K = 20` forcing `topk_vocab_fp16_kernel` Sub-path A.
      5. Fused sample + extract (`out_token_ids` + `out_probs` + `out_topk_ids` + `out_topk_vals`).
    """
    checks = 0

    # 1. Repeated SMEM race stress at V=62080, B=4 (all rows mode-0: warp 0 depressed, peaks in warps 1..7)
    vocab_stress = 62080
    batch_stress = 4
    stress_rows = [build_adversarial_batch(1, vocab_stress, seed=9000 + b)[0] for b in range(batch_stress)]
    stress_bytes = pack_rows_fp16(stress_rows)
    stress_ref = [cpu_topk_reference_row(r, 32, 62080) for r in stress_rows]
    with (
        DeviceBuffer(cuda, len(stress_bytes), stress_bytes) as d_logits,
        DeviceBuffer(cuda, batch_stress * 32 * 4) as d_ids,
        DeviceBuffer(cuda, batch_stress * 32 * 4) as d_vals,
    ):
        for it in range(stress_iters):
            for k in (1, 8, 20, 32):
                d_ids.fill_poison()
                d_vals.fill_poison()
                rc = lib.sm75_apply_rep_penalty_and_sample_fp16(
                    d_logits.ptr,
                    None, None, None, None, None, None, None, None,
                    None, None, d_ids.ptr, d_vals.ptr,
                    batch_stress, vocab_stress, 62080, 0, k, cuda.stream,
                )
                if rc != SM75_OK:
                    raise AssertionError(f"race stress rc={rc} iter={it} k={k}")
                cuda.sync()
                g_ids, g_vals, g_bits = unpack_topk_outputs(
                    d_ids.download(batch_stress * k * 4),
                    d_vals.download(batch_stress * k * 4),
                    batch_stress,
                    k,
                )
                for b in range(batch_stress):
                    r_ids, r_vals, r_bits = stress_ref[b]
                    compare_topk_bit_exact(
                        g_ids[b], g_vals[b], g_bits[b],
                        r_ids[:k], r_vals[:k], r_bits[:k],
                        f"race_stress(iter={it},b={b},K={k})",
                    )
                checks += 1

    # 2. NaN vs -inf ordering & fused sampling safety (both K <= 32 and K > 32)
    vocab_nan = 1024
    # Row 0: 4 finite values in warps 1..3, NaN at idx 0..7, -inf elsewhere -> -inf MUST beat NaN!
    row_nan = array("H", [FP16_NEG_INF] * vocab_nan)
    for idx in range(8):
        row_nan[idx] = FP16_QNAN if (idx % 2 == 0) else FP16_NEG_QNAN
    row_nan[260] = f32_to_f16_u16(3.5)
    row_nan[520] = f32_to_f16_u16(-0.0)
    row_nan[780] = f32_to_f16_u16(0.0)
    row_nan[900] = f32_to_f16_u16(-7.0)
    # Row 1: all -inf except NaN at idx 0..3 -> tests all-non-finite softmax guard (must not return NaN prob)
    row_all_ninf = array("H", [FP16_NEG_INF] * vocab_nan)
    for idx in range(4):
        row_all_ninf[idx] = FP16_QNAN
    nan_rows = [row_nan, row_all_ninf]
    nan_bytes = pack_rows_fp16(nan_rows)
    nan_ref = [cpu_topk_reference_row(r, 64, 0) for r in nan_rows]

    with (
        DeviceBuffer(cuda, len(nan_bytes), nan_bytes) as d_logits,
        DeviceBuffer(cuda, 2 * 64 * 4) as d_ids,
        DeviceBuffer(cuda, 2 * 64 * 4) as d_vals,
        DeviceBuffer(cuda, 2 * 4) as d_tok,
        DeviceBuffer(cuda, 2 * 4) as d_prob,
        DeviceBuffer(cuda, 2 * 4, pack_f32([0.7, 0.7])) as d_temp,
        DeviceBuffer(cuda, 2 * 4, pack_i32([20, 20])) as d_topk,
        DeviceBuffer(cuda, 2 * 8, pack_u64([12345, 67890])) as d_seed,
    ):
        for k in (20, 64):
            d_ids.fill_poison()
            d_vals.fill_poison()
            rc = lib.sm75_apply_rep_penalty_and_sample_fp16(
                d_logits.ptr,
                None, None, None,
                d_temp.ptr, d_topk.ptr, None, None, d_seed.ptr,
                d_tok.ptr, d_prob.ptr,
                d_ids.ptr, d_vals.ptr,
                2, vocab_nan, 0, 0, k, cuda.stream,
            )
            if rc != SM75_OK:
                raise AssertionError(f"nan_vs_ninf sample rc={rc} k={k}")
            cuda.sync()
            g_ids, g_vals, g_bits = unpack_topk_outputs(
                d_ids.download(2 * k * 4), d_vals.download(2 * k * 4), 2, k
            )
            probs = struct.unpack("<2f", d_prob.download(8))
            toks = struct.unpack("<2i", d_tok.download(8))
            for b in range(2):
                r_ids, r_vals, r_bits = nan_ref[b]
                compare_topk_bit_exact(
                    g_ids[b], g_vals[b], g_bits[b],
                    r_ids[:k], r_vals[:k], r_bits[:k],
                    f"nan_vs_ninf(b={b},K={k})",
                )
                if math.isnan(probs[b]) or not (0.0 <= probs[b] <= 1.0):
                    raise AssertionError(f"non-finite/invalid sampled prob b={b} K={k}: {probs[b]!r}")
                if toks[b] not in g_ids[b][:20]:
                    raise AssertionError(f"sampled token {toks[b]} not in top-20 {g_ids[b][:20]}")
            checks += 1

    # 3. Non-multiple-of-8 vocab_size = 1029 (exercises pre_elems/tail_elems alignment paths)
    vocab_odd = 1029
    odd_rows = build_adversarial_batch(4, vocab_odd, seed=7711)
    odd_bytes = pack_rows_fp16(odd_rows)
    odd_ref = [cpu_topk_reference_row(r, 64, 62080) for r in odd_rows]
    with (
        DeviceBuffer(cuda, len(odd_bytes), odd_bytes) as d_logits,
        DeviceBuffer(cuda, 4 * 64 * 4) as d_ids,
        DeviceBuffer(cuda, 4 * 64 * 4) as d_vals,
    ):
        for k in (1, 20, 32, 64):
            rc = lib.sm75_apply_rep_penalty_and_sample_fp16(
                d_logits.ptr,
                None, None, None, None, None, None, None, None,
                None, None, d_ids.ptr, d_vals.ptr,
                4, vocab_odd, 62080, 0, k, cuda.stream,
            )
            if rc != SM75_OK:
                raise AssertionError(f"odd_vocab sample rc={rc} k={k}")
            cuda.sync()
            g_ids, g_vals, g_bits = unpack_topk_outputs(
                d_ids.download(4 * k * 4), d_vals.download(4 * k * 4), 4, k
            )
            for b in range(4):
                r_ids, r_vals, r_bits = odd_ref[b]
                compare_topk_bit_exact(
                    g_ids[b], g_vals[b], g_bits[b],
                    r_ids[:k], r_vals[:k], r_bits[:k],
                    f"odd_vocab(V={vocab_odd},b={b},K={k})",
                )
            checks += 1

            if has_topk_vocab:
                rc_tk = lib.sm75_topk_vocab_fp16(
                    d_logits.ptr, d_ids.ptr, d_vals.ptr,
                    4, vocab_odd, 62080, k, cuda.stream,
                )
                if rc_tk != SM75_OK:
                    raise AssertionError(f"odd_vocab topk_vocab rc={rc_tk} k={k}")
                cuda.sync()
                g_ids, g_vals, g_bits = unpack_topk_outputs(
                    d_ids.download(4 * k * 4), d_vals.download(4 * k * 4), 4, k
                )
                for b in range(4):
                    r_ids, r_vals, r_bits = odd_ref[b]
                    compare_topk_bit_exact(
                        g_ids[b], g_vals[b], g_bits[b],
                        r_ids[:k], r_vals[:k], r_bits[:k],
                        f"odd_vocab_topk(V={vocab_odd},b={b},K={k})",
                    )
                checks += 1

    # 4. batch_size = 9 (> kTopkSplitMaxBatch=8) at V=62080, K=20 forces single-CTA Sub-path A in sm75_topk_vocab_fp16
    if has_topk_vocab:
        b9_rows = build_adversarial_batch(9, 62080, seed=9909)
        b9_bytes = pack_rows_fp16(b9_rows)
        b9_ref = [cpu_topk_reference_row(r, 20, 0) for r in b9_rows]
        with (
            DeviceBuffer(cuda, len(b9_bytes), b9_bytes) as d_logits,
            DeviceBuffer(cuda, 9 * 20 * 4) as d_ids,
            DeviceBuffer(cuda, 9 * 20 * 4) as d_vals,
        ):
            rc = lib.sm75_topk_vocab_fp16(
                d_logits.ptr, d_ids.ptr, d_vals.ptr, 9, 62080, 0, 20, cuda.stream
            )
            if rc != SM75_OK:
                raise AssertionError(f"topk_vocab B=9 V=62080 K=20 rc={rc}")
            cuda.sync()
            g_ids, g_vals, g_bits = unpack_topk_outputs(
                d_ids.download(9 * 20 * 4), d_vals.download(9 * 20 * 4), 9, 20
            )
            for b in range(9):
                r_ids, r_vals, r_bits = b9_ref[b]
                compare_topk_bit_exact(
                    g_ids[b], g_vals[b], g_bits[b],
                    r_ids, r_vals, r_bits,
                    f"topk_vocab_single_cta(V=62080,B=9,b={b},K=20)",
                )
            checks += 1

    return {"edge_and_stress_checks": checks, "stress_iters": stress_iters}


def run_vocab_row_lse_tests(
    lib: ctypes.CDLL,
    cuda: CudaRuntime,
) -> dict[str, Any]:
    """Parity test for sm75_vocab_row_lse_fp16 across vec8, split-vocab, and scalar paths."""
    cases = 0
    max_rel_sum_err = 0.0
    max_rel_lse_err = 0.0

    for vocab_size in (1024, 62080, 1029):
        for batch_size in DEFAULT_BATCH_SIZES:
            rows = build_lse_batch(batch_size, vocab_size, seed=5500 + vocab_size * 7 + batch_size)
            raw_bytes = pack_rows_fp16(rows)
            refs = [cpu_row_lse_reference(r) for r in rows]

            with (
                DeviceBuffer(cuda, len(raw_bytes), raw_bytes) as d_logits,
                DeviceBuffer(cuda, batch_size * 4) as d_max,
                DeviceBuffer(cuda, batch_size * 4) as d_sum,
            ):
                d_max.fill_poison()
                d_sum.fill_poison()
                rc = lib.sm75_vocab_row_lse_fp16(
                    d_logits.ptr, d_max.ptr, d_sum.ptr, batch_size, vocab_size, cuda.stream
                )
                if rc != SM75_OK:
                    raise AssertionError(
                        f"sm75_vocab_row_lse_fp16(V={vocab_size},B={batch_size}) rc={rc}"
                    )
                cuda.sync()
                got_max = struct.unpack(f"<{batch_size}f", d_max.download(batch_size * 4))
                got_sum = struct.unpack(f"<{batch_size}f", d_sum.download(batch_size * 4))

                for b in range(batch_size):
                    rm, rs = refs[b]
                    gm, gs = got_max[b], got_sum[b]
                    ctx = f"vocab_row_lse(V={vocab_size},B={batch_size},b={b})"
                    if gm != rm:
                        raise AssertionError(f"[{ctx}] out_max mismatch: got={gm!r} ref={rm!r}")
                    if rs == 0.0:
                        if gs != 0.0:
                            raise AssertionError(f"[{ctx}] out_sum_exp expected 0.0, got={gs!r}")
                    else:
                        rel_sum = abs(gs - rs) / max(abs(rs), 1e-12)
                        max_rel_sum_err = max(max_rel_sum_err, rel_sum)
                        if rel_sum >= 1e-3:
                            raise AssertionError(
                                f"[{ctx}] out_sum_exp rel_err={rel_sum:.6g} >= 1e-3 "
                                f"(got={gs!r}, ref={rs!r})"
                            )
                        if math.isfinite(rm) and gs > 0.0:
                            got_lse = gm + math.log(gs)
                            ref_lse = rm + math.log(rs)
                            rel_lse = abs(got_lse - ref_lse) / max(abs(ref_lse), 1.0)
                            max_rel_lse_err = max(max_rel_lse_err, rel_lse)
                            if rel_lse >= 1e-3:
                                raise AssertionError(
                                    f"[{ctx}] lse rel_err={rel_lse:.6g} >= 1e-3 "
                                    f"(got={got_lse!r}, ref={ref_lse!r})"
                                )
                cases += 1

    return {
        "lse_cases": cases,
        "max_rel_sum_exp_err": max_rel_sum_err,
        "max_rel_lse_err": max_rel_lse_err,
    }


def run_cpu_self_test() -> dict[str, Any]:
    """Validate pure-stdlib FP16 bit logic, CPU Top-K tie-break, rep-penalty, and LSE offline."""
    t0 = time.perf_counter()

    # Check -0.0 vs +0.0 tie-break & bit preservation
    row_z = array("H", [
        f32_to_f16_u16(-2.0),
        FP16_NEG_ZERO,
        FP16_POS_ZERO,
        FP16_NEG_INF,
        FP16_QNAN,
        FP16_NEG_ZERO,
    ])
    ids, vals, bits = cpu_topk_reference_row(row_z, 6, 100)
    assert ids == [101, 102, 105, 100, 103, 104], f"unexpected tie/NaN order: {ids}"
    assert bits[0] == 0x80000000 and bits[1] == 0x00000000 and bits[2] == 0x80000000
    assert vals[4] == float("-inf") and math.isnan(vals[5])

    # Check duplicate-safe repetition penalty
    row_p = array("H", [f32_to_f16_u16(10.0), f32_to_f16_u16(-4.0), f32_to_f16_u16(6.0)])
    pen_out = cpu_apply_rep_penalty_row(row_p, [100, 100, 101, 99, 103], 2.0, 100)
    assert [f16_u16_to_f32(x) for x in pen_out] == [5.0, -8.0, 6.0]

    # Exercise full 62080 generator + CPU Top-256 + LSE timing
    rows_big = build_adversarial_batch(4, 62080, seed=42)
    for r in rows_big:
        r_ids, r_vals, r_bits = cpu_topk_reference_row(r, 256, 62080)
        assert len(r_ids) == 256 and len(r_vals) == 256 and len(r_bits) == 256
    lse_rows = build_lse_batch(4, 62080, seed=43)
    for r in lse_rows:
        m, s = cpu_row_lse_reference(r)
        assert not math.isnan(m) and not math.isnan(s) and s >= 0.0

    elapsed = round(time.perf_counter() - t0, 3)
    return {"cpu_self_test": "PASS", "elapsed_s": elapsed}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="v0.2.1 Wave Q1 live GPU bit-exact Top-K & LSE parity suite (zero PyTorch)."
    )
    p.add_argument(
        "--lib", "--aot-so", dest="lib", default=None,
        help="Path to libvllm_sm75_aot.so (auto-detected if omitted)",
    )
    p.add_argument(
        "--cudart", default=None,
        help="Optional explicit path to libcudart.so",
    )
    p.add_argument(
        "--device", type=int, default=None,
        help="Optional CUDA device index (respects CUDA_VISIBLE_DEVICES by default)",
    )
    p.add_argument(
        "--stress-iters", type=int, default=16,
        help="Iterations for repeated warp 1..7 SMEM race stress loop (default: 16)",
    )
    p.add_argument(
        "--json-out", type=Path, default=None,
        help="Optional path to write JSON summary report",
    )
    p.add_argument(
        "--self-test-cpu", action="store_true",
        help="Run CPU reference self-test only (no GPU required)",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if args.self_test_cpu:
        res = run_cpu_self_test()
        print(json.dumps(res, indent=2))
        return 0

    t0 = time.perf_counter()
    lib_path = resolve_aot_lib_path(args.lib)
    cuda = CudaRuntime(explicit_path=args.cudart, device=args.device)
    try:
        lib = ctypes.CDLL(str(lib_path))
        symbols = bind_aot_symbols(lib)
        abi_ver = lib.sm75_aot_abi_version() if symbols["sm75_aot_abi_version"] else -1

        matrix_res = run_apply_rep_penalty_and_topk_matrix(
            lib,
            cuda,
            has_topk_vocab=symbols["sm75_topk_vocab_fp16"],
            has_argmax_val=symbols["sm75_argmax_with_val_fp16"],
        )
        stress_res = run_edge_and_race_stress_tests(
            lib,
            cuda,
            has_topk_vocab=symbols["sm75_topk_vocab_fp16"],
            stress_iters=args.stress_iters,
        )
        lse_res: dict[str, Any] = {"skipped": True}
        if symbols["sm75_vocab_row_lse_fp16"]:
            lse_res = run_vocab_row_lse_tests(lib, cuda)

        report = {
            "status": "PASS",
            "lib": str(lib_path),
            "cudart": cuda.path,
            "device": cuda.device_id,
            "abi_version": abi_ver,
            "exported_symbols": symbols,
            "matrix": matrix_res,
            "edge_and_stress": stress_res,
            "vocab_row_lse": lse_res,
            "elapsed_s": round(time.perf_counter() - t0, 3),
        }
        if args.json_out is not None:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

        print(json.dumps(report, indent=2))
        return 0
    finally:
        cuda.close()


if __name__ == "__main__":
    sys.exit(main())
