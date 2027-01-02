#!/usr/bin/env python3
"""Measure streaming gaps and prefix reuse during a concurrent replay."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import sys
from threading import Event
from time import monotonic

import http_client


def generate(args, prompt, limit, ready=None):
    body = dict(
        model=args.model, prompt=prompt, temperature=0, seed=42, stream=True,
        stream_options={"include_usage": True}, max_tokens=limit, ignore_eos=True,
    )
    started = monotonic()
    times, parts = [], []
    usage = {}
    with http_client.post(args.url, body, timeout=180, stream=True) as response:
        if response.status_code != 200:
            raise RuntimeError(f"HTTP {response.status_code}: {response.text[:300]}")
        for line in response.iter_lines(decode_unicode=True):
            if not line.startswith("data: "):
                continue
            if line == "data: [DONE]":
                break
            item = json.loads(line[6:])
            if "error" in item:
                raise RuntimeError(str(item["error"]))
            usage = item.get("usage") or usage
            for choice in item.get("choices", []):
                if choice.get("text"):
                    times.append(monotonic())
                    parts.append(choice["text"])
                    if len(times) == 20 and ready is not None:
                        ready.set()
    if len(times) < 2 or not usage:
        raise RuntimeError("Expected multiple completion chunks and final usage")
    gaps = sorted((b - a) * 1000 for a, b in zip(times, times[1:]))
    stats = {
        "usage": usage,
        "ttft_ms": round((times[0] - started) * 1000, 2),
        "chunks": len(times),
        "chunk_gap_ms": {
            f"p{p}": round(gaps[len(gaps) * p // 100], 3) for p in (50, 95, 99)
        },
        "max_gap_ms": round(gaps[-1], 3),
    }
    return stats, "".join(parts), times


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--url", default="http://127.0.0.1:18081/v1/completions")
    parser.add_argument("--tag", required=True, help="Use a fresh tag for a cold prefix")
    parser.add_argument("--solo", action="store_true")
    args = parser.parse_args()
    prompt = args.tag + "\n" + "Silver valley, golden sky. " * 480
    prompt += "\nThe city of Paris is located in"
    ready = Event()
    with ThreadPoolExecutor(1) as pool:
        pending = pool.submit(generate, args, prompt, 512, ready)
        if not args.solo:
            while not ready.wait(0.1):
                if pending.done():
                    pending.result()
                    raise RuntimeError("Source ended before 20 chunks")
            peer, reply, arrivals = generate(args, prompt, 32)
        source, text, times = pending.result()
    report = {"model": args.model, "tag": args.tag, "source": source}
    if not args.solo:
        report.update(
            replay=peer,
            same_prefix=text.startswith(reply),
            overlap=arrivals[0] < times[-1],
        )
    print(json.dumps(report, ensure_ascii=False))
    if not args.solo and not (
        report["same_prefix"] and report["overlap"]
        and peer["usage"].get("prompt_tokens_details", {}).get("cached_tokens", 0)
    ):
        raise RuntimeError("Replay missed, diverged or did not overlap. Check rank logs.")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, http_client.RequestException) as exc:
        print(exc, file=sys.stderr)
        sys.exit(1)
