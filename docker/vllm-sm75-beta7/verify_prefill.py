# SPDX-License-Identifier: Apache-2.0
"""Single-GPU SM75 DCP prefill acceptance, using an independent sparse reference.

Run in the patched image, with CUDA graphs disabled for this standalone fixture.
The two DCP shards are checked independently, then recombined against one
attention over the union. This does not replace a four-rank collective test.
"""
import argparse
import json
import math
import os

import torch
from vllm.models.qwen4_exp.nvidia.ops.qsa_prefill_sm75 import prefill_dcp

PAGE = 640
DIM = 256
HEADS = 8
WIDTH = 2052
SCALE = DIM ** -0.5


def decode(src, lut, scales):
    """Expand only the rows needed by the eager reference."""
    packed = src[..., :128]
    codes = torch.stack((packed & 15, packed >> 4), dim=-1).flatten(-2)
    factors = scales[src[..., 128:].long()].repeat_interleave(16, dim=-1)
    return lut[codes.long()] * factors


def reference(q, keys, vals, keep):
    scores = (q.float() @ keys.transpose(-1, -2)) * SCALE
    scores = scores.masked_fill(~keep[:, None, :], -torch.inf)
    weights = torch.where(keep[:, None, :], scores.softmax(-1), 0.0)
    return weights @ vals, scores.logsumexp(-1) / math.log(2.0)


def check(got, expected, label):
    result, lse = got
    target, target_lse = expected
    assert result.dtype == lse.dtype == torch.float32
    assert torch.isfinite(result).all(), label
    assert torch.equal(torch.isneginf(lse), torch.isneginf(target_lse)), label
    assert torch.isfinite(lse[torch.isfinite(target_lse)]).all(), label
    torch.testing.assert_close(result, target, atol=.004, rtol=.002, msg=lambda m: label + " output " + m)
    torch.testing.assert_close(lse, target_lse, atol=.002, rtol=.001, msg=lambda m: label + " LSE " + m)
    return [float((result - target).abs().amax()),
            float((lse - target_lse).abs().nan_to_num().amax())]


def verify_case(q, k, v, table, req, seq, interleave, lut, scales, *, upper=None):
    rows = len(q)
    states, refs, errors = [], [], []
    # Include the first and last token around page and window limits.
    boundary = [0, 1, 639, 640, 641, 8191, 8192, 8193, 16383, 16384, 16385, 32767, 32768]
    for rank in range(2):
        positions = torch.arange(seq, dtype=torch.long)
        positions = positions[(positions // interleave) % 2 == rank]
        local_n = len(positions)
        # Deliberately unsorted, unique, and different on each shard.
        selected = sorted({x for x in boundary if x < local_n} | {local_n - 1} |
                          set(range(11 + rank, local_n, max(1, local_n // 27))))
        indices = torch.tensor(selected, dtype=torch.int32)
        idx = indices[torch.randperm(len(indices))].expand(rows, -1).clone()
        # Last row touches the very last valid slot. Empty rows and windows
        # must not pollute other rows' local normalization.
        causal = torch.arange(seq - rows, seq)[:, None]
        active = positions[idx.long()] <= causal
        active[0] = False
        active[1 + rank] = False
        active[3] = idx[3] == 0
        active[4] &= idx[4] >= 8192
        active[5] &= idx[5] >= 16384
        active[6:-1] &= torch.rand(rows - 7, len(indices)) > .2
        idx = idx.gather(1, active.int().argsort(dim=1, descending=True, stable=True))
        counts = active.int().sum(dim=1, dtype=torch.int32).cuda()
        compact = idx.long().cuda()
        keep = torch.arange(idx.size(1), device=q.device)[None, :] < counts[:, None]
        ids = torch.full((rows, WIDTH), -1, dtype=torch.int32, device=q.device)
        ids[:, :idx.size(1)] = compact.masked_fill(~keep, -1).int()
        physical = table[req, compact // PAGE].long()
        keep &= (physical >= 0) & (physical < k.size(0))
        physical = physical.clamp(0, k.size(0) - 1)
        off = compact % PAGE
        keys = decode(k[physical, off, 0], lut, scales)
        vals = decode(v[physical, off, 0], lut, scales)
        refs.append((keys, vals, keep))
        call_k, call_v = k, v
        options = {}
        if upper is not None:
            # A padded GPU sequence can end before its CPU upper bound.
            # Place a poisoned ID *inside* the declared count on every row.
            # Both normalization and K/V loads must respect the live length.
            shadow = torch.empty((len(k), PAGE * 288 + 128), device=k.device, dtype=k.dtype)
            call_k, call_v = shadow[:, :PAGE*288].view(len(k), PAGE, 1, 288).split(144, -1)
            future = torch.arange(local_n, table.size(1) * PAGE, device=k.device)
            pages = table[req, future // PAGE].long()
            for buf, src in ((call_k, k), (call_v, v)):
                buf.copy_(src)
                buf[pages, future % PAGE, 0, 128:] = 0x7f
            ids.scatter_(1, counts.long()[:, None], local_n)
            counts = counts + 1
            options["live_seq"] = torch.tensor(seq, dtype=torch.int32, device=q.device)
        got = prefill_dcp(q, call_k, call_v, ids, counts, table, req, upper or seq,
                          2, rank, interleave, SCALE, **options)
        label = f"seq={seq} req={req} rank={rank} local={local_n} upper={upper}"
        if got is None:
            raise AssertionError(label + " candidate returned None")
        errors.append(check(got, reference(q, keys, vals, keep), label))
        states.append(tuple(x.clone() for x in got))

    a, b = states
    normalizer = torch.logaddexp2(a[1], b[1])
    def weighted(state):
        weights = torch.exp2(state[1] - normalizer).nan_to_num()
        return state[0] * weights[..., None]
    merged = weighted(a) + weighted(b)
    union = [torch.cat(z, dim=1) for z in zip(*refs)]
    errors.append(check((merged, normalizer), reference(q, *union), f"seq={seq} merged"))
    print(json.dumps(dict(seq=seq, req=req, interleave=interleave, upper=upper,
                          max_output_error=max(e[0] for e in errors),
                          max_log2_lse_error=max(e[1] for e in errors))), flush=True)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=128)
    parser.add_argument("--live-only", action="store_true", help="Recheck just the padded sequence case.")
    args = parser.parse_args()
    assert 128 <= args.rows <= 4096
    assert torch.cuda.get_device_capability() == (7, 5)
    torch.manual_seed(75)
    torch.backends.cuda.matmul.allow_tf32 = False
    lut = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float32, device="cuda")
    lut = torch.cat((lut, -lut))
    scales = torch.arange(127, dtype=torch.uint8).view(torch.float8_e4m3fn).float().cuda()
    pages = 52
    # The two request tables are disjoint non-contiguous physical permutations.
    table = torch.randperm(2 * pages, dtype=torch.int32, device="cuda").reshape(2, pages)
    buf = torch.randint(256, (2 * pages, PAGE * 288 + 128), dtype=torch.uint8, device="cuda")
    k, v = buf[:, :PAGE * 288].view(2 * pages, PAGE, 1, 288).split(144, dim=-1)
    for cache in (k, v):
        cache[..., 128:].random_(28, 45)
    initial = buf.clone()
    qs = torch.randn((2, args.rows, HEADS, DIM), dtype=torch.float16, device="cuda") * .8
    verify_case(qs[1], k, v, table, 1, 32769, 1, lut, scales, upper=32897)
    if args.live_only:
        assert torch.equal(initial, buf)
        print("PASS live sequence bound and poisoned future slots")
        return
    for i, edge in enumerate((16384, 32768, 65536)):
        for delta in (-1, 0, 1):
            req = (i + delta) % 2
            verify_case(qs[req], k, v, table, req, edge + delta, 1, lut, scales)
    # The same row boundaries with a different interleave and two invalid pages.
    # Neither the sentinel nor the out-of-bounds page may enter the softmax.
    holes = table.clone()
    holes[1, 1] = -1
    holes[1, 12] = len(k)
    verify_case(qs[1], k, v, holes, 1, 32769, 4, lut, scales)
    assert torch.equal(initial, buf), "prefill modified compressed pages or sentinels"
    print("PASS numerical prefill and log2 LSE", args.rows, os.getenv("SM75_NVFP4_WINDOW","default"))


if __name__ == "__main__":
    main()
