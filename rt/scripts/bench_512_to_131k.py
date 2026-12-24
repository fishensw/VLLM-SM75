#!/usr/bin/env python3
"""VLLM-SM75-RT Cold-Prefill & Decode Benchmark Harness (512 -> 131K, C=1 / C=4).

Pure Python 3 stdlib (zero external pip dependencies). Benchmarks any OpenAI-compatible
`/v1/chat/completions` streaming SSE endpoint across context tiers
`[512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072]`.

Features:
  - Deterministic unique per-request prefix salt at token 0 (prevents prefix caching
    from inflating cold-prefill speed; pass `--allow-prefix-cache` to test cache hits).
  - 1-shot live tokenizer auto-calibration (`max_tokens=1`) so prompts closely match
    exact target token lengths without external tokenizers.
  - Exact SSE timing for TTFT (ms), mean ITL (ms), Prefill speed (tok/s), Decode speed
    (tok/s, accurate under multi-token DFlash2/MTP speculative SSE chunks via
    `stream_options.include_usage`), aggregate concurrent tok/s, and success rate `ok/C`.
  - Side-by-side Markdown delta comparison (`--compare-json <baseline.json>`) with
    automated G2 PASS/FAIL verdict.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import datetime
import hashlib
import http.client
import json
import os
import socket
import ssl
import statistics
import sys
import threading
import time
import urllib.parse
from pathlib import Path
from typing import Any

DEFAULT_LENGTHS = (512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072)

# Diverse technical sentences so BPE tokenization stays representative (non-degenerate).
CORPUS_SENTENCES: tuple[str, ...] = (
    "Distributed storage clusters replicate write-ahead logs across independent failure domains while verifying block checksums during background scrubbing cycles.",
    "Modern GPU schedulers overlap asynchronous memory copies with warp-level matrix multiply-accumulate pipelines to sustain high streaming multiprocessor occupancy.",
    "Deterministic telemetry pipelines record per-request queueing delay, prefill latency, inter-token intervals, and paged cache utilization without introducing lock contention.",
    "Compiler register allocation balances instruction-level parallelism against shared memory capacity so hot inner loops avoid local memory spills entirely.",
    "Optical transceivers monitor lane signal integrity and forward error correction counters across top-of-rack switches during sustained all-reduce collective phases.",
    "Maritime hydrographers calibrate multibeam sonar arrays for salinity and temperature gradients before charting deep continental shelf canyons.",
    "Structural engineers evaluate prestressed concrete bridge decks under cyclic thermal expansion, wind-induced vortex shedding, and heavy freight loading.",
    "Botanical archives catalog alpine flora specimens by elevation zone, soil mineralogy, flowering phenology, and long-term precipitation anomalies.",
    "Relational query optimizers estimate join cardinality using multi-column histograms and adaptive runtime feedback to select hash versus merge execution plans.",
    "Acoustic researchers measure reverberation decay across octave bands to tune concert hall diffusers and minimize standing-wave coloration.",
    "Metallurgical testing inspects grain boundary precipitation in nickel superalloys after prolonged thermal cycling inside industrial gas turbines.",
    "Orbital mechanics analysts propagate ephemeris trajectories while accounting for solar radiation pressure, atmospheric drag, and zonal gravitational harmonics.",
    "Filesystem journaling layers enforce strict write ordering between metadata allocation bitmaps and extent trees to guarantee crash-consistent recovery.",
    "Power management controllers transition idle accelerators into low-voltage sleep states while preserving rapid wake-up responsiveness for bursty traffic.",
    "Numerical linear algebra routines accumulate partial inner products in single precision before casting final projections back to compact storage formats.",
    "Packet capture engines map ring buffers directly into user space to inspect transport headers at line rate with minimal kernel context switching.",
)


def parse_length_token(spec: str) -> int:
    raw = spec.strip().upper()
    if raw.endswith("K"):
        return int(round(float(raw[:-1]) * 1024))
    if raw.endswith("M"):
        return int(round(float(raw[:-1]) * 1024 * 1024))
    return int(raw)


def parse_lengths_csv(raw: str) -> list[int]:
    out = [parse_length_token(tok) for tok in raw.split(",") if tok.strip()]
    if not out or any(v <= 0 for v in out):
        raise ValueError(f"invalid --lengths value: {raw!r}")
    return out


def make_prefix_salt(
    run_id: str,
    target_len: int,
    repeat_idx: int,
    req_idx: int,
    seed: int,
) -> str:
    """Deterministic unique prefix salt placed at token 0 to defeat prefix caching."""
    tag = f"{run_id}:{target_len}:{repeat_idx}:{req_idx}:{seed}"
    digest = hashlib.sha256(tag.encode("utf-8")).hexdigest()[:16]
    return f"[bench-salt-{digest}-L{target_len}-R{repeat_idx}-C{req_idx}] "


def build_prompt_text(
    target_tokens: int,
    *,
    salt: str,
    tokens_per_word: float = 1.32,
    overhead_tokens: int = 44,
    seed: int = 42,
) -> str:
    """Assemble deterministic varied prose targeting `target_tokens` prompt tokens."""
    header = (
        f"{salt}Technical Archive Digest (target={target_tokens} tokens). "
        "Read the following numbered engineering entries carefully.\n\n"
    )
    footer = (
        "\n\nInstruction: Write a thorough, continuous technical analysis summarizing the "
        "key engineering themes across the entries above in at least 350 words of plain prose "
        "without stopping early."
    )
    frame_words = len(header.split()) + len(footer.split())
    body_budget_tokens = max(16, target_tokens - overhead_tokens - int(round(frame_words * tokens_per_word)))
    target_body_words = max(12, int(body_budget_tokens / max(0.3, tokens_per_word)))

    n_sent = len(CORPUS_SENTENCES)
    parts: list[str] = []
    words_so_far = 0
    idx = (seed * 31 + target_tokens) % n_sent
    entry_no = 1
    while words_so_far < target_body_words:
        s1 = CORPUS_SENTENCES[idx % n_sent]
        s2 = CORPUS_SENTENCES[(idx + 5) % n_sent]
        line = f"Entry {entry_no:05d}: {s1} {s2}\n"
        w_cnt = len(line.split())
        if words_so_far + w_cnt > target_body_words and parts:
            rem = target_body_words - words_so_far
            if rem > 3:
                parts.append(" ".join(line.split()[:rem]) + ".\n")
            break
        parts.append(line)
        words_so_far += w_cnt
        idx = (idx + 7) % n_sent
        entry_no += 1

    return header + "".join(parts) + footer


def _open_connection(
    parsed_url: urllib.parse.ParseResult,
    timeout: float,
    insecure: bool = False,
) -> http.client.HTTPConnection:
    host = parsed_url.hostname
    if not host:
        raise ValueError(f"invalid URL (missing host): {parsed_url.geturl()}")
    if parsed_url.scheme == "https":
        port = parsed_url.port or 443
        ctx = ssl._create_unverified_context() if insecure else ssl.create_default_context()
        conn: http.client.HTTPConnection = http.client.HTTPSConnection(
            host, port, timeout=timeout, context=ctx
        )
    elif parsed_url.scheme == "http":
        port = parsed_url.port or 80
        conn = http.client.HTTPConnection(host, port, timeout=timeout)
    else:
        raise ValueError(f"unsupported URL scheme: {parsed_url.scheme!r}")
    conn.connect()
    if conn.sock is not None:
        try:
            conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass
    return conn


def _join_path(base_path: str, suffix: str) -> str:
    b = base_path.rstrip("/")
    s = suffix if suffix.startswith("/") else "/" + suffix
    return b + s


def discover_model_id(
    base_url: str,
    api_key: str | None,
    timeout: float = 20.0,
    insecure: bool = False,
) -> tuple[str, int | None]:
    """Query GET /v1/models and return (model_id, max_model_len_or_None)."""
    parsed = urllib.parse.urlparse(base_url)
    path = _join_path(parsed.path, "/v1/models")
    headers = {"Accept": "application/json", "Connection": "close"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    conn = _open_connection(parsed, timeout=timeout, insecure=insecure)
    try:
        conn.request("GET", path, headers=headers)
        resp = conn.getresponse()
        body = resp.read().decode("utf-8", errors="replace")
        if resp.status != 200:
            raise RuntimeError(f"GET {path} failed (HTTP {resp.status}): {body[:200]}")
        data = json.loads(body)
        items = data.get("data") or []
        if not items or not isinstance(items[0], dict) or not items[0].get("id"):
            raise RuntimeError(f"GET {path} returned empty model list: {body[:200]}")
        first = items[0]
        max_len = first.get("max_model_len")
        return str(first["id"]), (int(max_len) if isinstance(max_len, int) and max_len > 0 else None)
    finally:
        conn.close()


def fetch_spec_decode_snapshot(
    base_url: str,
    api_key: str | None,
    timeout: float = 3.0,
    insecure: bool = False,
) -> dict[str, Any] | None:
    """Best-effort non-fatal GET /monitor/spec_decode telemetry fetch."""
    parsed = urllib.parse.urlparse(base_url)
    path = _join_path(parsed.path, "/monitor/spec_decode")
    headers = {"Accept": "application/json", "Connection": "close"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
        headers["x-api-key-hash"] = hashlib.sha256(api_key.encode("utf-8")).hexdigest()
    conn: http.client.HTTPConnection | None = None
    try:
        conn = _open_connection(parsed, timeout=timeout, insecure=insecure)
        conn.request("GET", path, headers=headers)
        resp = conn.getresponse()
        body = resp.read().decode("utf-8", errors="replace")
        if resp.status != 200:
            return None
        data = json.loads(body)
        return data if isinstance(data, dict) else None
    except Exception:
        return None
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass


def format_spec_decode_summary(spec_snapshot: Any) -> str | None:
    """Format a 1-line speculative decoding summary when num_draft_tokens > 0."""
    if not isinstance(spec_snapshot, dict):
        return None
    raw_draft_tokens = spec_snapshot.get("num_draft_tokens", 0)
    if isinstance(raw_draft_tokens, bool) or not isinstance(raw_draft_tokens, (int, float)):
        return None
    draft_tokens = int(raw_draft_tokens)
    if draft_tokens <= 0:
        return None

    method = str(spec_snapshot.get("method") or "unknown")
    raw_drafts = spec_snapshot.get("num_drafts", 0)
    drafts = int(raw_drafts) if isinstance(raw_drafts, (int, float)) and not isinstance(raw_drafts, bool) else 0
    raw_accepted = spec_snapshot.get("num_accepted_tokens", 0)
    accepted = int(raw_accepted) if isinstance(raw_accepted, (int, float)) and not isinstance(raw_accepted, bool) else 0

    raw_mal = spec_snapshot.get("mean_acceptance_length")
    if isinstance(raw_mal, (int, float)) and not isinstance(raw_mal, bool):
        mal = float(raw_mal)
    else:
        mal = (1.0 + (accepted / drafts)) if drafts > 0 else 1.0

    raw_rate = spec_snapshot.get("draft_acceptance_rate")
    if isinstance(raw_rate, (int, float)) and not isinstance(raw_rate, bool):
        rate_pct = float(raw_rate) * 100.0
    else:
        rate_pct = (accepted / float(draft_tokens)) * 100.0

    return (
        f"Spec decode ({method}): "
        f"mean_acceptance_length={mal:.2f}, "
        f"draft_acceptance_rate={rate_pct:.1f}%, "
        f"drafts={drafts}, accepted={accepted}"
    )


def parse_sse_chunk_payload(payload_str: str) -> dict[str, Any] | None:
    """Parse one SSE `data: ...` payload string; returns None on `[DONE]` or invalid JSON."""
    s = payload_str.strip()
    if not s or s == "[DONE]":
        return None
    try:
        obj = json.loads(s)
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def chunk_has_generated_token(chunk: dict[str, Any]) -> bool:
    """Return True iff an OpenAI ChatCompletionChunk carries newly generated token content."""
    choices = chunk.get("choices")
    if not isinstance(choices, list) or not choices:
        return False
    first = choices[0]
    if not isinstance(first, dict):
        return False
    delta = first.get("delta")
    if not isinstance(delta, dict):
        return False
    content = delta.get("content")
    if isinstance(content, str) and len(content) > 0:
        return True
    reasoning = delta.get("reasoning_content")
    if isinstance(reasoning, str) and len(reasoning) > 0:
        return True
    tool_calls = delta.get("tool_calls")
    if isinstance(tool_calls, list) and len(tool_calls) > 0:
        return True
    return False


def build_chat_payload(
    *,
    model: str,
    prompt: str,
    max_tokens: int,
    stream: bool,
    thinking_mode: str = "default",
    ignore_eos: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "top_p": 1.0,
        "max_tokens": max_tokens,
        "seed": seed,
        "stream": stream,
    }
    if stream:
        payload["stream_options"] = {"include_usage": True}
    if thinking_mode == "off":
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    elif thinking_mode == "on":
        payload["chat_template_kwargs"] = {"enable_thinking": True}
    if ignore_eos:
        payload["ignore_eos"] = True
    return payload


def run_single_stream_request(
    *,
    base_url: str,
    api_key: str | None,
    payload: dict[str, Any],
    timeout: float,
    insecure: bool = False,
    start_barrier: threading.Barrier | None = None,
) -> dict[str, Any]:
    """Execute one streaming SSE `/v1/chat/completions` call and return timing metrics."""
    parsed = urllib.parse.urlparse(base_url)
    path = _join_path(parsed.path, "/v1/chat/completions")
    body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
        "Connection": "close",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    if start_barrier is not None:
        try:
            start_barrier.wait(timeout=30.0)
        except threading.BrokenBarrierError:
            pass

    conn: http.client.HTTPConnection | None = None
    start_t = time.perf_counter()
    first_token_t: float | None = None
    last_token_t: float | None = None
    prev_token_t: float | None = None
    chunk_itls_s: list[float] = []
    stream_chunks = 0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    cached_tokens: int = 0
    finish_reason: str | None = None

    try:
        conn = _open_connection(parsed, timeout=timeout, insecure=insecure)
        start_t = time.perf_counter()
        conn.request("POST", path, body=body_bytes, headers=headers)
        resp = conn.getresponse()
        if resp.status != 200:
            err_body = resp.read().decode("utf-8", errors="replace")
            return {
                "ok": False,
                "http_status": resp.status,
                "error": f"HTTP {resp.status}: {err_body[:240]}",
                "start_t": start_t,
                "end_t": time.perf_counter(),
            }

        while True:
            raw_line = resp.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or line.startswith(":"):
                continue
            if not line.startswith("data:"):
                continue
            data_str = line[5:].lstrip()
            if data_str == "[DONE]":
                break
            chunk = parse_sse_chunk_payload(data_str)
            if chunk is None:
                continue

            usage = chunk.get("usage")
            if isinstance(usage, dict):
                if isinstance(usage.get("prompt_tokens"), int):
                    prompt_tokens = usage["prompt_tokens"]
                if isinstance(usage.get("completion_tokens"), int):
                    completion_tokens = usage["completion_tokens"]
                ptd = usage.get("prompt_tokens_details")
                if isinstance(ptd, dict) and isinstance(ptd.get("cached_tokens"), int):
                    cached_tokens = ptd["cached_tokens"]

            choices = chunk.get("choices")
            if isinstance(choices, list) and choices and isinstance(choices[0], dict):
                fr = choices[0].get("finish_reason")
                if fr is not None:
                    finish_reason = str(fr)

            if chunk_has_generated_token(chunk):
                now = time.perf_counter()
                stream_chunks += 1
                if first_token_t is None:
                    first_token_t = now
                else:
                    assert prev_token_t is not None
                    chunk_itls_s.append(now - prev_token_t)
                prev_token_t = now
                last_token_t = now

        end_t = time.perf_counter()
    except Exception as exc:
        return {
            "ok": False,
            "http_status": 0,
            "error": f"{type(exc).__name__}: {exc}",
            "start_t": start_t,
            "end_t": time.perf_counter(),
        }
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass

    if first_token_t is None or last_token_t is None:
        return {
            "ok": False,
            "http_status": 200,
            "error": "stream completed with zero generated token chunks",
            "start_t": start_t,
            "end_t": end_t,
        }

    gen_tokens = completion_tokens if (completion_tokens is not None and completion_tokens > 0) else stream_chunks
    ttft_s = max(1e-9, first_token_t - start_t)
    decode_s = max(0.0, last_token_t - first_token_t)
    e2e_s = max(1e-9, end_t - start_t)

    if gen_tokens > 1 and decode_s > 0.0:
        decode_tok_s = (gen_tokens - 1) / decode_s
        mean_itl_ms = (decode_s / (gen_tokens - 1)) * 1000.0
    else:
        decode_tok_s = 0.0
        mean_itl_ms = 0.0

    chunk_itl_ms = (statistics.fmean(chunk_itls_s) * 1000.0) if chunk_itls_s else 0.0
    eff_prompt_tokens = prompt_tokens if (prompt_tokens is not None and prompt_tokens > 0) else 0
    prefill_tok_s = (eff_prompt_tokens / ttft_s) if eff_prompt_tokens > 0 else 0.0

    return {
        "ok": True,
        "http_status": 200,
        "prompt_tokens": eff_prompt_tokens,
        "gen_tokens": gen_tokens,
        "stream_chunks": stream_chunks,
        "cached_tokens": cached_tokens,
        "finish_reason": finish_reason,
        "start_t": start_t,
        "first_token_t": first_token_t,
        "last_token_t": last_token_t,
        "end_t": end_t,
        "ttft_ms": ttft_s * 1000.0,
        "decode_s": decode_s,
        "e2e_s": e2e_s,
        "mean_itl_ms": mean_itl_ms,
        "chunk_itl_ms": chunk_itl_ms,
        "prefill_tok_s": prefill_tok_s,
        "decode_tok_s": decode_tok_s,
    }


def calibrate_tokenizer_ratio(
    *,
    base_url: str,
    api_key: str | None,
    model: str,
    thinking_mode: str,
    timeout: float,
    insecure: bool,
) -> tuple[float, int]:
    """Send two tiny formatted probes (short & ~400t) to fit (tokens_per_word, overhead_tokens)."""
    short_prompt = build_prompt_text(96, salt="[bench-calib-short] ", tokens_per_word=1.32, overhead_tokens=44, seed=1)
    long_prompt = build_prompt_text(512, salt="[bench-calib-long] ", tokens_per_word=1.32, overhead_tokens=44, seed=2)

    w_short = len(short_prompt.split())
    w_long = len(long_prompt.split())

    r1 = run_single_stream_request(
        base_url=base_url,
        api_key=api_key,
        payload=build_chat_payload(
            model=model, prompt=short_prompt, max_tokens=2, stream=True, thinking_mode=thinking_mode
        ),
        timeout=timeout,
        insecure=insecure,
    )
    r2 = run_single_stream_request(
        base_url=base_url,
        api_key=api_key,
        payload=build_chat_payload(
            model=model, prompt=long_prompt, max_tokens=2, stream=True, thinking_mode=thinking_mode
        ),
        timeout=timeout,
        insecure=insecure,
    )
    if r1.get("ok") and r2.get("ok"):
        t1 = int(r1.get("prompt_tokens", 0))
        t2 = int(r2.get("prompt_tokens", 0))
        dw = w_long - w_short
        if t2 > t1 > 0 and dw > 20:
            tpw = (t2 - t1) / float(dw)
            overhead = max(0, int(round(t1 - tpw * w_short)))
            tpw = max(0.5, min(3.0, tpw))
            return tpw, overhead
    return 1.32, 44


def aggregate_tier_results(
    target_len: int,
    concurrency: int,
    runs: list[dict[str, Any]],
) -> dict[str, Any]:
    """Aggregate per-request measurements for one `(length, concurrency)` benchmark wave."""
    total = len(runs)
    ok_runs = [r for r in runs if r.get("ok")]
    ok_cnt = len(ok_runs)
    errors = [str(r.get("error", "unknown")) for r in runs if not r.get("ok")]

    if ok_cnt == 0:
        return {
            "target_len": target_len,
            "concurrency": concurrency,
            "ok": 0,
            "total": total,
            "prompt_tokens_mean": 0.0,
            "gen_tokens_mean": 0.0,
            "cached_tokens_total": 0,
            "ttft_ms": 0.0,
            "ttft_p95_ms": 0.0,
            "mean_itl_ms": 0.0,
            "prefill_tok_s": 0.0,
            "decode_tok_s": 0.0,
            "agg_prefill_tok_s": 0.0,
            "agg_decode_tok_s": 0.0,
            "agg_e2e_tok_s": 0.0,
            "errors": errors[:8],
        }

    prompt_mean = statistics.fmean(r["prompt_tokens"] for r in ok_runs)
    gen_mean = statistics.fmean(r["gen_tokens"] for r in ok_runs)
    cached_sum = sum(int(r.get("cached_tokens", 0)) for r in ok_runs)
    ttfts = sorted(r["ttft_ms"] for r in ok_runs)
    ttft_mean = statistics.fmean(ttfts)
    ttft_p95 = ttfts[min(len(ttfts) - 1, int(0.95 * len(ttfts)))]
    itl_vals = [r["mean_itl_ms"] for r in ok_runs if r["mean_itl_ms"] > 0]
    mean_itl = statistics.fmean(itl_vals) if itl_vals else 0.0
    prefill_mean = statistics.fmean(r["prefill_tok_s"] for r in ok_runs)
    decode_vals = [r["decode_tok_s"] for r in ok_runs if r["decode_tok_s"] > 0]
    decode_mean = statistics.fmean(decode_vals) if decode_vals else 0.0

    # True wall-clock aggregate throughput across concurrent streams
    if concurrency == 1 and ok_cnt == 1:
        agg_prefill = prefill_mean
        agg_decode = decode_mean
    else:
        batch_start = min(r["start_t"] for r in ok_runs)
        max_first = max(r["first_token_t"] for r in ok_runs)
        min_first = min(r["first_token_t"] for r in ok_runs)
        max_last = max(r["last_token_t"] for r in ok_runs)
        prefill_win = max(1e-9, max_first - batch_start)
        decode_win = max(1e-9, max_last - min_first)
        agg_prefill = sum(r["prompt_tokens"] for r in ok_runs) / prefill_win
        total_decode_steps = sum(max(0, r["gen_tokens"] - 1) for r in ok_runs)
        agg_decode = (total_decode_steps / decode_win) if total_decode_steps > 0 else 0.0

    wall_span = max(1e-9, max(r["end_t"] for r in ok_runs) - min(r["start_t"] for r in ok_runs))
    agg_e2e = sum(r["gen_tokens"] for r in ok_runs) / wall_span

    return {
        "target_len": target_len,
        "concurrency": concurrency,
        "ok": ok_cnt,
        "total": total,
        "prompt_tokens_mean": round(prompt_mean, 1),
        "gen_tokens_mean": round(gen_mean, 1),
        "cached_tokens_total": cached_sum,
        "ttft_ms": round(ttft_mean, 2),
        "ttft_p95_ms": round(ttft_p95, 2),
        "mean_itl_ms": round(mean_itl, 3),
        "prefill_tok_s": round(prefill_mean, 1),
        "decode_tok_s": round(decode_mean, 2),
        "agg_prefill_tok_s": round(agg_prefill, 1),
        "agg_decode_tok_s": round(agg_decode, 2),
        "agg_e2e_tok_s": round(agg_e2e, 2),
        "errors": errors[:8],
    }


def merge_repeat_tiers(
    target_len: int,
    concurrency: int,
    repeat_tiers: list[dict[str, Any]],
) -> dict[str, Any]:
    """Merge repeated waves for the same length using median for latency/speed metrics."""
    if len(repeat_tiers) == 1:
        return repeat_tiers[0]
    ok_sum = sum(t["ok"] for t in repeat_tiers)
    tot_sum = sum(t["total"] for t in repeat_tiers)
    valid = [t for t in repeat_tiers if t["ok"] > 0]
    if not valid:
        merged = dict(repeat_tiers[0])
        merged["ok"] = 0
        merged["total"] = tot_sum
        return merged

    def med(key: str) -> float:
        return statistics.median(float(t[key]) for t in valid)

    all_errors: list[str] = []
    for t in repeat_tiers:
        all_errors.extend(t.get("errors") or [])

    return {
        "target_len": target_len,
        "concurrency": concurrency,
        "ok": ok_sum,
        "total": tot_sum,
        "prompt_tokens_mean": round(med("prompt_tokens_mean"), 1),
        "gen_tokens_mean": round(med("gen_tokens_mean"), 1),
        "cached_tokens_total": sum(int(t.get("cached_tokens_total", 0)) for t in repeat_tiers),
        "ttft_ms": round(med("ttft_ms"), 2),
        "ttft_p95_ms": round(max(float(t["ttft_p95_ms"]) for t in valid), 2),
        "mean_itl_ms": round(med("mean_itl_ms"), 3),
        "prefill_tok_s": round(med("prefill_tok_s"), 1),
        "decode_tok_s": round(med("decode_tok_s"), 2),
        "agg_prefill_tok_s": round(med("agg_prefill_tok_s"), 1),
        "agg_decode_tok_s": round(med("agg_decode_tok_s"), 2),
        "agg_e2e_tok_s": round(med("agg_e2e_tok_s"), 2),
        "errors": all_errors[:8],
    }


def render_markdown_table(report: dict[str, Any]) -> str:
    label = report.get("label", "target")
    model = report.get("model", "")
    conc = report.get("concurrency", 1)
    max_tok = report.get("max_tokens", 128)
    cold = not report.get("allow_prefix_cache", False)
    lines = [
        f"### Benchmark Results: `{label}` (model=`{model}`, C={conc}, max_tokens={max_tok}, cold_prefill={cold})",
        "",
        "| Target Len | Prompt Tok | Gen Tok | TTFT (ms) | Mean ITL (ms) | Prefill (tok/s) | Decode (tok/s) | Agg Decode (tok/s) | Cached Tok | OK/C |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for row in report.get("tiers", []):
        lines.append(
            f"| {row['target_len']} | {row['prompt_tokens_mean']:.0f} | {row['gen_tokens_mean']:.0f} "
            f"| {row['ttft_ms']:.2f} | {row['mean_itl_ms']:.2f} "
            f"| {row['prefill_tok_s']:.1f} | {row['decode_tok_s']:.2f} "
            f"| {row['agg_decode_tok_s']:.2f} | {row.get('cached_tokens_total', 0)} "
            f"| {row['ok']}/{row['total']} |"
        )
    tiers = report.get("tiers", [])
    by_len = {int(t["target_len"]): t for t in tiers if t.get("ok", 0) > 0}
    notes: list[str] = []
    if 512 in by_len and 131072 in by_len:
        delta_itl = by_len[131072]["mean_itl_ms"] - by_len[512]["mean_itl_ms"]
        notes.append(f"- Long-context Decode ITL drift (`131K - 512`): `{delta_itl:+.2f} ms`")
    spec_summary = format_spec_decode_summary(report.get("spec_decode_snapshot"))
    if spec_summary is not None:
        notes.append(f"- {spec_summary}")
    if notes:
        lines.append("")
        lines.extend(notes)
    return "\n".join(lines)


def _fmt_pct_delta(cand: float, base: float) -> str:
    if base <= 0.0:
        return "n/a"
    pct = ((cand - base) / base) * 100.0
    return f"{pct:+.1f}%"


def compare_reports(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    *,
    tolerance: float = 0.0,
    min_prefill_ratio: float | None = None,
    min_decode_ratio: float | None = None,
    max_ttft_ratio: float | None = None,
) -> dict[str, Any]:
    """Compare candidate benchmark report against baseline report under G2 gate rules."""
    p_min = (1.0 - tolerance) if min_prefill_ratio is None else min_prefill_ratio
    d_min = (1.0 - tolerance) if min_decode_ratio is None else min_decode_ratio
    t_max = (1.0 + tolerance) if max_ttft_ratio is None else max_ttft_ratio

    base_map = {int(r["target_len"]): r for r in baseline.get("tiers", [])}
    cand_map = {int(r["target_len"]): r for r in candidate.get("tiers", [])}
    common_lens = sorted(set(base_map.keys()) & set(cand_map.keys()))

    rows: list[dict[str, Any]] = []
    all_passed = len(common_lens) > 0
    for length in common_lens:
        b = base_map[length]
        c = cand_map[length]
        reasons: list[str] = []
        if c["ok"] < c["total"] or c["ok"] == 0:
            reasons.append(f"success={c['ok']}/{c['total']}")
        if b["ok"] == 0:
            reasons.append("baseline_failed")
        else:
            if b["prefill_tok_s"] > 0 and c["prefill_tok_s"] < b["prefill_tok_s"] * p_min:
                reasons.append(
                    f"prefill {c['prefill_tok_s']:.1f} < {b['prefill_tok_s'] * p_min:.1f}"
                )
            if b["decode_tok_s"] > 0 and c["decode_tok_s"] < b["decode_tok_s"] * d_min:
                reasons.append(
                    f"decode {c['decode_tok_s']:.2f} < {b['decode_tok_s'] * d_min:.2f}"
                )
            if b["agg_decode_tok_s"] > 0 and c["agg_decode_tok_s"] < b["agg_decode_tok_s"] * d_min:
                reasons.append(
                    f"agg_decode {c['agg_decode_tok_s']:.2f} < {b['agg_decode_tok_s'] * d_min:.2f}"
                )
            if b["ttft_ms"] > 0 and c["ttft_ms"] > b["ttft_ms"] * t_max:
                reasons.append(
                    f"ttft {c['ttft_ms']:.2f}ms > {b['ttft_ms'] * t_max:.2f}ms"
                )

        row_pass = len(reasons) == 0
        if not row_pass:
            all_passed = False
        rows.append({
            "target_len": length,
            "base_ttft_ms": b["ttft_ms"],
            "cand_ttft_ms": c["ttft_ms"],
            "ttft_delta": _fmt_pct_delta(c["ttft_ms"], b["ttft_ms"]),
            "base_prefill_tok_s": b["prefill_tok_s"],
            "cand_prefill_tok_s": c["prefill_tok_s"],
            "prefill_delta": _fmt_pct_delta(c["prefill_tok_s"], b["prefill_tok_s"]),
            "base_decode_tok_s": b["decode_tok_s"],
            "cand_decode_tok_s": c["decode_tok_s"],
            "decode_delta": _fmt_pct_delta(c["decode_tok_s"], b["decode_tok_s"]),
            "base_agg_decode_tok_s": b["agg_decode_tok_s"],
            "cand_agg_decode_tok_s": c["agg_decode_tok_s"],
            "agg_delta": _fmt_pct_delta(c["agg_decode_tok_s"], b["agg_decode_tok_s"]),
            "passed": row_pass,
            "reasons": reasons,
        })

    return {
        "gate": "G2",
        "passed": all_passed,
        "baseline_label": baseline.get("label", "baseline"),
        "candidate_label": candidate.get("label", "candidate"),
        "thresholds": {
            "min_prefill_ratio": p_min,
            "min_decode_ratio": d_min,
            "max_ttft_ratio": t_max,
        },
        "compared_lengths": common_lens,
        "rows": rows,
    }


def render_comparison_markdown(comp: dict[str, Any]) -> str:
    b_lbl = comp["baseline_label"]
    c_lbl = comp["candidate_label"]
    verdict = "PASS" if comp["passed"] else "FAIL"
    lines = [
        f"### G2 A/B Delta Comparison: `{b_lbl}` vs `{c_lbl}` — **[{verdict}]**",
        "",
        "| Length | Base TTFT (ms) | Cand TTFT (ms) | TTFT Δ | Base Prefill | Cand Prefill | Prefill Δ | Base Decode | Cand Decode | Decode Δ | Base Agg | Cand Agg | Agg Δ | Verdict |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for r in comp["rows"]:
        tag = "PASS" if r["passed"] else f"FAIL ({'; '.join(r['reasons'])})"
        lines.append(
            f"| {r['target_len']} | {r['base_ttft_ms']:.2f} | {r['cand_ttft_ms']:.2f} | {r['ttft_delta']} "
            f"| {r['base_prefill_tok_s']:.1f} | {r['cand_prefill_tok_s']:.1f} | {r['prefill_delta']} "
            f"| {r['base_decode_tok_s']:.2f} | {r['cand_decode_tok_s']:.2f} | {r['decode_delta']} "
            f"| {r['base_agg_decode_tok_s']:.2f} | {r['cand_agg_decode_tok_s']:.2f} | {r['agg_delta']} "
            f"| {tag} |"
        )
    lines.append("")
    lines.append(
        f"**G2 Gate Verdict**: `{verdict}` "
        f"(passed {sum(1 for r in comp['rows'] if r['passed'])}/{len(comp['rows'])} context tiers)"
    )
    return "\n".join(lines)


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    api_key = args.api_key or os.environ.get("VLLM_API_KEY") or None
    model_id = args.model
    server_max_len: int | None = None
    if not model_id:
        model_id, server_max_len = discover_model_id(
            args.url, api_key, timeout=min(30.0, args.timeout), insecure=args.insecure
        )
        print(f"[INFO] Auto-discovered model: {model_id} (max_model_len={server_max_len})", flush=True)

    lengths = parse_lengths_csv(args.lengths)
    run_id = args.run_id or datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    if args.warmup > 0:
        for w in range(args.warmup):
            wp = build_prompt_text(64, salt=f"[warmup-{run_id}-{w}] ", seed=args.seed + w)
            wres = run_single_stream_request(
                base_url=args.url,
                api_key=api_key,
                payload=build_chat_payload(
                    model=model_id,
                    prompt=wp,
                    max_tokens=16,
                    stream=True,
                    thinking_mode=args.thinking,
                    ignore_eos=args.ignore_eos,
                    seed=args.seed,
                ),
                timeout=args.timeout,
                insecure=args.insecure,
            )
            if not wres.get("ok"):
                print(f"[WARN] Warmup request {w + 1}/{args.warmup} failed: {wres.get('error')}", file=sys.stderr)

    if args.calibrate:
        tpw, overhead = calibrate_tokenizer_ratio(
            base_url=args.url,
            api_key=api_key,
            model=model_id,
            thinking_mode=args.thinking,
            timeout=min(60.0, args.timeout),
            insecure=args.insecure,
        )
        print(f"[INFO] Calibrated tokenizer ratio: tokens_per_word={tpw:.3f}, overhead_tokens={overhead}", flush=True)
    else:
        tpw, overhead = 1.32, 44

    tiers: list[dict[str, Any]] = []
    for target_len in lengths:
        effective_target = target_len
        if server_max_len is not None and effective_target + args.max_tokens + 32 > server_max_len:
            effective_target = max(64, server_max_len - args.max_tokens - 32)
            print(
                f"[WARN] Clamping prompt target {target_len} -> {effective_target} "
                f"to fit server max_model_len={server_max_len}",
                file=sys.stderr,
            )

        repeat_results: list[dict[str, Any]] = []
        for rep in range(args.repeats):
            prompts: list[str] = []
            for req_idx in range(args.concurrency):
                if args.allow_prefix_cache:
                    salt = f"[bench-cached-L{target_len}] "
                else:
                    salt = make_prefix_salt(run_id, target_len, rep, req_idx, args.seed)
                prompts.append(
                    build_prompt_text(
                        effective_target,
                        salt=salt,
                        tokens_per_word=tpw,
                        overhead_tokens=overhead,
                        seed=args.seed if args.allow_prefix_cache else (args.seed + req_idx * 17 + rep * 97),
                    )
                )

            barrier = threading.Barrier(args.concurrency) if args.concurrency > 1 else None
            wave_runs: list[dict[str, Any]] = []
            if args.concurrency == 1:
                wave_runs.append(
                    run_single_stream_request(
                        base_url=args.url,
                        api_key=api_key,
                        payload=build_chat_payload(
                            model=model_id,
                            prompt=prompts[0],
                            max_tokens=args.max_tokens,
                            stream=True,
                            thinking_mode=args.thinking,
                            ignore_eos=args.ignore_eos,
                            seed=args.seed,
                        ),
                        timeout=args.timeout,
                        insecure=args.insecure,
                    )
                )
            else:
                with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
                    futs = [
                        pool.submit(
                            run_single_stream_request,
                            base_url=args.url,
                            api_key=api_key,
                            payload=build_chat_payload(
                                model=model_id,
                                prompt=prompts[i],
                                max_tokens=args.max_tokens,
                                stream=True,
                                thinking_mode=args.thinking,
                                ignore_eos=args.ignore_eos,
                                seed=args.seed + i,
                            ),
                            timeout=args.timeout,
                            insecure=args.insecure,
                            start_barrier=barrier,
                        )
                        for i in range(args.concurrency)
                    ]
                    for fut in futs:
                        wave_runs.append(fut.result())

            repeat_results.append(aggregate_tier_results(target_len, args.concurrency, wave_runs))

        merged = merge_repeat_tiers(target_len, args.concurrency, repeat_results)
        tiers.append(merged)
        print(
            f"[LEN {target_len:>6d}] prompt={merged['prompt_tokens_mean']:>7.0f} "
            f"gen={merged['gen_tokens_mean']:>4.0f} TTFT={merged['ttft_ms']:>8.2f}ms "
            f"ITL={merged['mean_itl_ms']:>6.2f}ms Prefill={merged['prefill_tok_s']:>7.1f} tok/s "
            f"Decode={merged['decode_tok_s']:>6.2f} tok/s Agg={merged['agg_decode_tok_s']:>7.2f} tok/s "
            f"ok={merged['ok']}/{merged['total']}"
            + (f" cached={merged['cached_tokens_total']}" if merged["cached_tokens_total"] > 0 else ""),
            flush=True,
        )
        if not args.allow_prefix_cache and merged["cached_tokens_total"] > 0:
            print(
                f"[WARN] Cold-prefill run observed cached_tokens={merged['cached_tokens_total']} at len={target_len}",
                file=sys.stderr,
            )

    report: dict[str, Any] = {
        "schema": "sm75-rt-bench-v1",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "run_id": run_id,
        "label": args.label,
        "url": args.url,
        "model": model_id,
        "concurrency": args.concurrency,
        "max_tokens": args.max_tokens,
        "repeats": args.repeats,
        "allow_prefix_cache": bool(args.allow_prefix_cache),
        "thinking": args.thinking,
        "tokenizer_calibration": {"tokens_per_word": round(tpw, 4), "overhead_tokens": overhead},
        "tiers": tiers,
    }
    spec_snapshot = fetch_spec_decode_snapshot(
        args.url,
        api_key,
        timeout=3.0,
        insecure=args.insecure,
    )
    if spec_snapshot is not None:
        report["spec_decode_snapshot"] = spec_snapshot
    return report


def run_self_test() -> int:
    """Offline self-test verifying SSE chunk parser, salt uniqueness, metrics, and G2 comparator."""
    failures: list[str] = []

    def check(cond: bool, msg: str) -> None:
        if not cond:
            failures.append(msg)

    # 1. Prefix salt uniqueness and determinism
    s1 = make_prefix_salt("run1", 4096, 0, 0, 42)
    s2 = make_prefix_salt("run1", 4096, 0, 1, 42)
    s3 = make_prefix_salt("run1", 4096, 0, 0, 42)
    check(s1 == s3 and s1 != s2, "salt determinism/uniqueness failed")

    # 2. SSE chunk token detection (role-only vs content vs reasoning_content vs usage-only)
    c_role = parse_sse_chunk_payload('{"choices":[{"index":0,"delta":{"role":"assistant"}}]}')
    c_think = parse_sse_chunk_payload('{"choices":[{"index":0,"delta":{"reasoning_content":"Step 1"}}]}')
    c_text = parse_sse_chunk_payload('{"choices":[{"index":0,"delta":{"content":"Hello"}}]}')
    c_usage = parse_sse_chunk_payload('{"choices":[],"usage":{"prompt_tokens":512,"completion_tokens":128}}')
    check(c_role is not None and not chunk_has_generated_token(c_role), "role-only chunk falsely counted")
    check(c_think is not None and chunk_has_generated_token(c_think), "reasoning_content chunk missed")
    check(c_text is not None and chunk_has_generated_token(c_text), "content chunk missed")
    check(c_usage is not None and not chunk_has_generated_token(c_usage), "usage-only chunk falsely counted")
    check(parse_sse_chunk_payload("[DONE]") is None, "[DONE] should return None")

    # 3. Tier aggregation & C=4 aggregate math
    runs_c4 = [
        {
            "ok": True,
            "prompt_tokens": 4096,
            "gen_tokens": 128,
            "cached_tokens": 0,
            "start_t": 10.0,
            "first_token_t": 11.0,
            "last_token_t": 12.27,
            "end_t": 12.28,
            "ttft_ms": 1000.0,
            "mean_itl_ms": 10.0,
            "prefill_tok_s": 4096.0,
            "decode_tok_s": 100.0,
        }
        for _ in range(4)
    ]
    agg = aggregate_tier_results(4096, 4, runs_c4)
    check(agg["ok"] == 4 and agg["total"] == 4, "C=4 ok count mismatch")
    check(abs(agg["agg_decode_tok_s"] - 400.0) < 0.5, f"expected agg_decode ~400, got {agg['agg_decode_tok_s']}")

    # 4. G2 comparison PASS and FAIL verdicts
    base_rep = {
        "label": "beta11",
        "model": "qwen4",
        "concurrency": 1,
        "max_tokens": 128,
        "tiers": [
            {"target_len": 512, "ok": 1, "total": 1, "prompt_tokens_mean": 512, "gen_tokens_mean": 128, "ttft_ms": 218.9, "mean_itl_ms": 13.34, "prefill_tok_s": 2339.0, "decode_tok_s": 75.22, "agg_decode_tok_s": 75.22},
            {"target_len": 131072, "ok": 1, "total": 1, "prompt_tokens_mean": 131072, "gen_tokens_mean": 128, "ttft_ms": 30300.0, "mean_itl_ms": 14.08, "prefill_tok_s": 4323.0, "decode_tok_s": 71.14, "agg_decode_tok_s": 71.14},
        ],
    }
    good_cand = {
        "label": "sm75-rt",
        "model": "qwen4",
        "concurrency": 1,
        "max_tokens": 128,
        "tiers": [
            {"target_len": 512, "ok": 1, "total": 1, "prompt_tokens_mean": 512, "gen_tokens_mean": 128, "ttft_ms": 145.0, "mean_itl_ms": 8.50, "prefill_tok_s": 3531.0, "decode_tok_s": 117.65, "agg_decode_tok_s": 117.65},
            {"target_len": 131072, "ok": 1, "total": 1, "prompt_tokens_mean": 131072, "gen_tokens_mean": 128, "ttft_ms": 23000.0, "mean_itl_ms": 8.95, "prefill_tok_s": 5698.8, "decode_tok_s": 111.73, "agg_decode_tok_s": 111.73},
        ],
    }
    bad_cand = {
        "label": "sm75-rt-cliff",
        "model": "qwen4",
        "concurrency": 1,
        "max_tokens": 128,
        "tiers": [
            {"target_len": 512, "ok": 1, "total": 1, "prompt_tokens_mean": 512, "gen_tokens_mean": 128, "ttft_ms": 150.0, "mean_itl_ms": 10.0, "prefill_tok_s": 3400.0, "decode_tok_s": 100.0, "agg_decode_tok_s": 100.0},
            {"target_len": 131072, "ok": 1, "total": 1, "prompt_tokens_mean": 131072, "gen_tokens_mean": 128, "ttft_ms": 38000.0, "mean_itl_ms": 33.47, "prefill_tok_s": 3448.0, "decode_tok_s": 29.99, "agg_decode_tok_s": 29.99},
        ],
    }
    comp_ok = compare_reports(base_rep, good_cand)
    comp_bad = compare_reports(base_rep, bad_cand)
    check(comp_ok["passed"] is True, "expected good candidate to PASS G2")
    check(comp_bad["passed"] is False, "expected 131K cliff candidate to FAIL G2")
    md_table = render_markdown_table(good_cand)
    md_comp = render_comparison_markdown(comp_ok)
    check("| 131072 |" in md_table and "**[PASS]**" in md_comp, "markdown rendering failed")

    # 5. Prompt generation sanity
    p_512 = build_prompt_text(512, salt=s1)
    check(p_512.startswith(s1) and len(p_512) > 500, "prompt builder sanity check failed")

    # 6. Speculative acceptance telemetry summary & non-fatal fetch fallback
    spec_active = {
        "method": "dflash2",
        "num_drafts": 100,
        "num_draft_tokens": 700,
        "num_accepted_tokens": 420,
        "draft_acceptance_rate": 0.6,
        "mean_acceptance_length": 5.2,
    }
    spec_inactive = {
        "method": "off",
        "num_drafts": 0,
        "num_draft_tokens": 0,
        "num_accepted_tokens": 0,
        "draft_acceptance_rate": 0.0,
        "mean_acceptance_length": 1.0,
    }
    cand_with_spec = dict(good_cand, spec_decode_snapshot=spec_active)
    cand_no_spec = dict(good_cand, spec_decode_snapshot=spec_inactive)
    md_with_spec = render_markdown_table(cand_with_spec)
    md_no_spec = render_markdown_table(cand_no_spec)
    check(
        "Spec decode (dflash2): mean_acceptance_length=5.20, draft_acceptance_rate=60.0%, drafts=100, accepted=420"
        in md_with_spec,
        f"spec summary missing in markdown: {md_with_spec}",
    )
    check("Spec decode (" not in md_no_spec, "zero-draft spec snapshot should not emit summary line")
    check(
        fetch_spec_decode_snapshot("unsupported://127.0.0.1:8000", None, timeout=0.1) is None,
        "fetch_spec_decode_snapshot must be non-fatal on transport/URL error",
    )

    if failures:
        for f in failures:
            print(f"[SELF-TEST FAIL] {f}", file=sys.stderr)
        return 1
    print("[SELF-TEST PASS] bench_512_to_131k.py: SSE, calibration math, salt, C=4 agg, G2 comparator, spec telemetry OK.")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Cold-prefill & decode streaming SSE benchmark (512 -> 131K) with G2 delta comparator."
    )
    p.add_argument("--url", default="http://127.0.0.1:8000", help="OpenAI-compatible server base URL.")
    p.add_argument("--api-key", default=None, help="Bearer token (falls back to $VLLM_API_KEY).")
    p.add_argument("--model", default=None, help="Model ID (auto-discovered from /v1/models if omitted).")
    p.add_argument("--label", default="sm75-rt", help="Label stored in JSON report & tables (e.g. beta11, sm75-rt).")
    p.add_argument(
        "--lengths",
        default=",".join(str(x) for x in DEFAULT_LENGTHS),
        help="Comma-separated prompt token lengths (default: 512..131072; supports K/M suffixes).",
    )
    p.add_argument("--concurrency", type=int, default=1, help="Concurrent streaming requests per wave (e.g. 1 or 4).")
    p.add_argument("--max-tokens", type=int, default=128, help="Generated tokens per request (default: 128).")
    p.add_argument("--repeats", type=int, default=1, help="Repeated waves per length tier (median reported).")
    p.add_argument("--warmup", type=int, default=1, help="Warmup streaming requests before measurement (default: 1).")
    p.add_argument("--timeout", type=float, default=180.0, help="Per-request HTTP/SSE socket timeout in seconds.")
    p.add_argument("--seed", type=int, default=42, help="Deterministic RNG/salt seed.")
    p.add_argument("--run-id", default=None, help="Optional unique run identifier baked into per-request prefix salt.")
    p.add_argument(
        "--allow-prefix-cache",
        action="store_true",
        help="Disable per-request prefix salt to intentionally measure prefix-cache hits.",
    )
    p.add_argument(
        "--thinking",
        choices=("default", "on", "off"),
        default="default",
        help="Optional chat_template_kwargs.enable_thinking override.",
    )
    p.add_argument("--ignore-eos", action="store_true", help="Send ignore_eos=true (vLLM-compatible endpoints).")
    p.add_argument("--no-calibrate", dest="calibrate", action="store_false", default=True, help="Skip 1-shot tokenizer calibration.")
    p.add_argument("--insecure", action="store_true", help="Skip TLS certificate verification for https:// endpoints.")
    p.add_argument("--json-out", type=Path, default=None, help="Write full structured JSON benchmark report to path.")
    p.add_argument("--compare-json", type=Path, default=None, help="Baseline JSON report to compare against (G2 delta table).")
    p.add_argument(
        "--candidate-json",
        type=Path,
        default=None,
        help="Offline mode: load candidate JSON from file instead of running live benchmark (use with --compare-json).",
    )
    p.add_argument("--tolerance", type=float, default=0.0, help="Allowed fractional regression tolerance for G2 (default: 0.0).")
    p.add_argument("--min-prefill-ratio", type=float, default=None, help="Override G2 min cand/base prefill ratio.")
    p.add_argument("--min-decode-ratio", type=float, default=None, help="Override G2 min cand/base decode ratio.")
    p.add_argument("--max-ttft-ratio", type=float, default=None, help="Override G2 max cand/base TTFT ratio.")
    p.add_argument("--self-test", action="store_true", help="Run offline self-test and exit.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        return run_self_test()

    if args.concurrency < 1:
        print("ERROR: --concurrency must be >= 1", file=sys.stderr)
        return 2
    if args.max_tokens < 1:
        print("ERROR: --max-tokens must be >= 1", file=sys.stderr)
        return 2

    if args.candidate_json is not None:
        report = json.loads(args.candidate_json.read_text(encoding="utf-8"))
    else:
        report = run_benchmark(args)

    print()
    print(render_markdown_table(report))

    exit_code = 0
    for tier in report.get("tiers", []):
        if tier.get("ok", 0) < tier.get("total", 0) or tier.get("ok", 0) == 0:
            exit_code = 1

    if args.compare_json is not None:
        baseline = json.loads(args.compare_json.read_text(encoding="utf-8"))
        comp = compare_reports(
            baseline,
            report,
            tolerance=args.tolerance,
            min_prefill_ratio=args.min_prefill_ratio,
            min_decode_ratio=args.min_decode_ratio,
            max_ttft_ratio=args.max_ttft_ratio,
        )
        report["comparison"] = comp
        print()
        print(render_comparison_markdown(comp))
        if not comp["passed"]:
            exit_code = 1

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
        print(f"\n[INFO] Wrote JSON report to {args.json_out}")

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
