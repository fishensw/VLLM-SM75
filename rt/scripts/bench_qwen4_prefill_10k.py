#!/usr/bin/env python3
"""VLLM-SM75-RT Track I: Qwen4 10K+ Lossless Prefill & Zero-Regression Gate Benchmark.

Pure Python 3 stdlib (zero third-party pip dependencies; safe under `python3 -B`).

Benchmarks an OpenAI-compatible `/v1/chat/completions` streaming SSE endpoint across
context lengths `[512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072]` at
concurrency tiers `C=1` and `C=4` (configurable via `--concurrencies`).

Hard Gate Modes (`--gate-mode qwen4-fp8|qwen4-nvfp4|qwen4-nvfp4-spec`, `--gate-profile v0210|v0220`):
  - Profile `v0210` (default, backwards-compatible):
      * qwen4-fp8   : 8K-65K Prefill >= 8,500 tok/s, Decode C=1 >= 107.1 tok/s
      * qwen4-nvfp4 : 8K-65K Prefill >= 8,200 tok/s, Decode C=1 >= 112.5, C=4 Agg >= 299.0
      * DFlash2-7   : 131K ITL <= 21.4 ms (enforced when active or --check-dflash-itl)
  - Profile `v0220` (4x Tesla T10 100% lossless FP16+FP32 Gate 3 targets):
      * qwen4-fp8        : 8K-65K >= 10,500, 131K >= 9,800, Decode C=1 >= 107.0
      * qwen4-nvfp4      : 8K-65K >= 10,800, 131K >= 10,000, Plain C=1 >= 125.0, C=4 Agg >= 360.0
      * qwen4-nvfp4-spec : (or `qwen4-nvfp4` with DFlash2-7/MTP3 active)
                           C=1 >= 250.0, C=4 Agg >= 400.0, 131K ITL <= 19.5 ms
  - Any failing gate exits non-zero and prints a red ANSI-highlighted diff table.

Optional `pr/08` Mixed Packed Prefill Coalescing (`--mixed-coalesce-test`):
  - Launches 4 active decode streams, then fires 4 staggered 2048-token fresh prompts
    spaced 15-25 ms apart to measure aggregate TTFT and decode ITL continuity.

Optional A/B Diff Mode (`--ab-report <json_a> <json_b>`):
  - Diffs two saved JSON reports (e.g. `2-MB Full AR` vs `Coarse SP4-HC`, or
    `MoE FP32` vs `FP16-Prescaled`) across prefill, decode, ITL, and layer buckets.

Optional Layer Profiling (`SM75_PROFILE_LAYERS=1`):
  - Pass `--profile-log <path>` or `--docker-container <name>` to parse `[profile-layers]`
    lines emitted by `sm75-rt` and output a 5-bucket attribution table
    (AllReduce / MoE / Dense / QSA / PLE) alongside raw categories.

Outputs structured JSON (`--json-out`) and clean Markdown summary (`--md-out`).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import datetime
import hashlib
import http.client
import http.server
import json
import os
import re
import socket
import ssl
import statistics
import subprocess
import sys
import threading
import time
import urllib.parse
from pathlib import Path
from typing import Any

DEFAULT_LENGTHS: tuple[int, ...] = (
    512,
    1024,
    2048,
    4096,
    8192,
    16384,
    32768,
    65536,
    131072,
)
DEFAULT_CONCURRENCIES: tuple[int, ...] = (1, 4)
DEFAULT_PREFILL_GATE_LENGTHS: tuple[int, ...] = (8192, 16384, 32768, 65536)
FLAT_CURVE_STEADY_LENGTHS: tuple[int, ...] = (8192, 16384, 32768, 65536, 131072)
FLAT_CURVE_SSD_DELTA_LENGTHS: tuple[int, ...] = (4096, 8192, 16384, 32768, 65536, 131072)

# Track I Gate 3 hard thresholds (v0.2.1.0 default, backwards-compatible).
GATE_DEFAULTS: dict[str, dict[str, float | None]] = {
    "qwen4-fp8": {
        "min_prefill_tok_s": 8500.0,
        "min_prefill_131k_tok_s": None,
        "min_decode_c1_tok_s": 107.1,
        "min_decode_c4_agg_tok_s": None,
        "max_dflash_131k_itl_ms": 21.4,
    },
    "qwen4-nvfp4": {
        "min_prefill_tok_s": 8200.0,
        "min_prefill_131k_tok_s": None,
        "min_decode_c1_tok_s": 112.5,
        "min_decode_c4_agg_tok_s": 299.0,
        "max_dflash_131k_itl_ms": 21.4,
    },
}

# Versioned gate profiles (`--gate-profile v0210|v0220`).
GATE_PROFILES: dict[str, dict[str, dict[str, float | None]]] = {
    "v0210": {
        "qwen4-fp8": dict(GATE_DEFAULTS["qwen4-fp8"]),
        "qwen4-nvfp4": dict(GATE_DEFAULTS["qwen4-nvfp4"]),
        "qwen4-nvfp4-spec": {
            "min_prefill_tok_s": 8200.0,
            "min_prefill_131k_tok_s": None,
            "min_decode_c1_tok_s": 112.5,
            "min_decode_c4_agg_tok_s": 299.0,
            "max_dflash_131k_itl_ms": 21.4,
        },
    },
    "v0220": {
        "qwen4-fp8": {
            "min_prefill_tok_s": 10500.0,
            "min_prefill_131k_tok_s": 9800.0,
            "min_decode_c1_tok_s": 107.0,
            "min_decode_c4_agg_tok_s": None,
            "max_dflash_131k_itl_ms": 19.5,
        },
        "qwen4-nvfp4": {
            "min_prefill_tok_s": 10800.0,
            "min_prefill_131k_tok_s": 10000.0,
            "min_decode_c1_tok_s": 125.0,
            "min_decode_c4_agg_tok_s": 360.0,
            "max_dflash_131k_itl_ms": 19.5,
            "min_spec_c1_tok_s": 250.0,
            "min_spec_c4_agg_tok_s": 400.0,
        },
        "qwen4-nvfp4-spec": {
            "min_prefill_tok_s": 10800.0,
            "min_prefill_131k_tok_s": 10000.0,
            "min_decode_c1_tok_s": 250.0,
            "min_decode_c4_agg_tok_s": 400.0,
            "max_dflash_131k_itl_ms": 19.5,
        },
    },
}

ANSI_RESET = "\033[0m"
ANSI_BOLD_RED = "\033[1;31m"
ANSI_RED = "\033[31m"
ANSI_BOLD_GREEN = "\033[1;32m"
ANSI_YELLOW = "\033[33m"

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

# Regex matching `sm75-rt` LayerProfiler log lines in `qwen4_full.rs`.
_PROFILE_HEADER_RE = re.compile(
    r"\[profile-layers\]\s+mode=(?P<mode>\S+)\s+step=(?P<step>\d+)\s+"
    r"seqs=(?P<seqs>\d+)\s+toks=(?P<toks>\d+)\s+max_vis=(?P<max_vis>-?\d+)\s+"
    r"total=(?P<total>[0-9.]+)ms\s*\|\s*(?P<body>.*)"
)
_PROFILE_KV_RE = re.compile(r"(?P<key>[a-zA-Z0-9_]+)=(?P<val>[0-9.]+)(?:ms)?(?:\([0-9.]+%\))?")
_SPEC_COUNTER_RE = re.compile(
    r'^sm75_spec_accounting_tokens_total\{[^}]*stage="(?P<stage>[^"]+)"[^}]*\}\s+(?P<val>[0-9.eE+-]+)\s*$'
)
_AR_ROUTE_RE = re.compile(r"\bprefill_ar_route=(?P<route>[A-Za-z0-9_.:/-]+)")
_CAP_TOKS_RE = re.compile(r"\bcap_toks=(?P<cap>\d+)")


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
        raise ValueError(f"invalid lengths CSV: {raw!r}")
    return out


def parse_ints_csv(raw: str) -> list[int]:
    out = [int(tok.strip()) for tok in raw.split(",") if tok.strip()]
    if not out or any(v <= 0 for v in out):
        raise ValueError(f"invalid integer CSV: {raw!r}")
    return out


def make_prefix_salt(
    run_id: str,
    target_len: int,
    repeat_idx: int,
    req_idx: int,
    concurrency: int,
    seed: int,
) -> str:
    tag = f"{run_id}:{target_len}:{concurrency}:{repeat_idx}:{req_idx}:{seed}"
    digest = hashlib.sha256(tag.encode("utf-8")).hexdigest()[:16]
    return f"[q4-salt-{digest}-L{target_len}-C{concurrency}-R{repeat_idx}-I{req_idx}] "


def build_prompt_text(
    target_tokens: int,
    *,
    salt: str,
    tokens_per_word: float = 1.32,
    overhead_tokens: int = 44,
    seed: int = 42,
) -> str:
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
    body_budget_tokens = max(
        16, target_tokens - overhead_tokens - int(round(frame_words * tokens_per_word))
    )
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


def fetch_spec_metrics_counters(
    base_url: str,
    api_key: str | None,
    timeout: float = 3.0,
    insecure: bool = False,
) -> dict[str, float] | None:
    parsed = urllib.parse.urlparse(base_url)
    path = _join_path(parsed.path, "/metrics")
    headers = {"Accept": "text/plain", "Connection": "close"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    conn: http.client.HTTPConnection | None = None
    try:
        conn = _open_connection(parsed, timeout=timeout, insecure=insecure)
        conn.request("GET", path, headers=headers)
        resp = conn.getresponse()
        if resp.status != 200:
            return None
        body = resp.read().decode("utf-8", errors="replace")
        out: dict[str, float] = {}
        for line in body.splitlines():
            m = _SPEC_COUNTER_RE.match(line.strip())
            if m:
                stage = m.group("stage")
                out[stage] = out.get(stage, 0.0) + float(m.group("val"))
        return out or None
    except Exception:
        return None
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass


def parse_sse_chunk_payload(payload_str: str) -> dict[str, Any] | None:
    s = payload_str.strip()
    if not s or s == "[DONE]":
        return None
    try:
        obj = json.loads(s)
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def chunk_has_generated_token(chunk: dict[str, Any]) -> bool:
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
    record_token_times: bool = False,
    first_token_event: threading.Event | None = None,
) -> dict[str, Any]:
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
    token_times_s: list[float] = []
    stream_chunks = 0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    cached_tokens = 0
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
            if not line or line.startswith(":") or not line.startswith("data:"):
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
                if record_token_times:
                    token_times_s.append(now)
                if first_token_t is None:
                    first_token_t = now
                    if first_token_event is not None:
                        first_token_event.set()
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

    chunk_itl_ms = (statistics.fmean(chunk_itls_s) * 1000.0) if chunk_itls_s else mean_itl_ms
    eff_prompt_tokens = prompt_tokens if (prompt_tokens is not None and prompt_tokens > 0) else 0
    prefill_tok_s = (eff_prompt_tokens / ttft_s) if eff_prompt_tokens > 0 else 0.0

    res_obj: dict[str, Any] = {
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
    if record_token_times:
        res_obj["token_times_s"] = token_times_s
    return res_obj


def calibrate_tokenizer_ratio(
    *,
    base_url: str,
    api_key: str | None,
    model: str,
    thinking_mode: str,
    timeout: float,
    insecure: bool,
) -> tuple[float, int]:
    short_prompt = build_prompt_text(96, salt="[q4-calib-short] ", seed=1)
    long_prompt = build_prompt_text(512, salt="[q4-calib-long] ", seed=2)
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
            tpw = max(0.5, min(3.0, (t2 - t1) / float(dw)))
            overhead = max(0, int(round(t1 - tpw * w_short)))
            return tpw, overhead
    return 1.32, 44


def aggregate_tier_results(
    target_len: int,
    concurrency: int,
    runs: list[dict[str, Any]],
) -> dict[str, Any]:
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
            "chunk_itl_ms": 0.0,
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
    citl_vals = [r.get("chunk_itl_ms", r["mean_itl_ms"]) for r in ok_runs if r.get("chunk_itl_ms", r["mean_itl_ms"]) > 0]
    chunk_itl = statistics.fmean(citl_vals) if citl_vals else mean_itl
    prefill_mean = statistics.fmean(r["prefill_tok_s"] for r in ok_runs)
    decode_vals = [r["decode_tok_s"] for r in ok_runs if r["decode_tok_s"] > 0]
    decode_mean = statistics.fmean(decode_vals) if decode_vals else 0.0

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
        "chunk_itl_ms": round(chunk_itl, 3),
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
        return statistics.median(float(t.get(key, 0.0)) for t in valid)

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
        "chunk_itl_ms": round(med("chunk_itl_ms"), 3),
        "prefill_tok_s": round(med("prefill_tok_s"), 1),
        "decode_tok_s": round(med("decode_tok_s"), 2),
        "agg_prefill_tok_s": round(med("agg_prefill_tok_s"), 1),
        "agg_decode_tok_s": round(med("agg_decode_tok_s"), 2),
        "agg_e2e_tok_s": round(med("agg_e2e_tok_s"), 2),
        "errors": all_errors[:8],
    }


def parse_profile_layers_log(log_text: str) -> dict[str, Any]:
    """Parse `SM75_PROFILE_LAYERS=1` `[profile-layers]` lines into 5-bucket attribution."""
    prefill_samples: list[dict[str, Any]] = []
    decode_samples: list[dict[str, Any]] = []
    graph_samples: list[dict[str, Any]] = []

    for raw_line in log_text.splitlines():
        m = _PROFILE_HEADER_RE.search(raw_line)
        if not m:
            continue
        mode = m.group("mode")
        total_ms = float(m.group("total"))
        kv: dict[str, float] = {}
        for km in _PROFILE_KV_RE.finditer(m.group("body")):
            kv[km.group("key")] = float(km.group("val"))
        rec = {
            "mode": mode,
            "step": int(m.group("step")),
            "seqs": int(m.group("seqs")),
            "toks": int(m.group("toks")),
            "max_vis": int(m.group("max_vis")),
            "total_ms": total_ms,
            "metrics": kv,
        }
        if "graph" in mode:
            graph_samples.append(rec)
        elif "prefill" in mode:
            prefill_samples.append(rec)
        else:
            decode_samples.append(rec)

    def summarize_group(samples: list[dict[str, Any]]) -> dict[str, Any] | None:
        if not samples:
            return None
        totals = [s["total_ms"] for s in samples]
        mean_total = statistics.fmean(totals)
        raw_keys = sorted({k for s in samples for k in s["metrics"].keys()})
        raw_means = {
            k: round(statistics.fmean(s["metrics"].get(k, 0.0) for s in samples), 3)
            for k in raw_keys
        }

        def sum_keys(*names: str) -> float:
            return round(sum(raw_means.get(n, 0.0) for n in names), 3)

        buckets = {
            "AllReduce": sum_keys("comm_ar", "allreduce", "ar"),
            "MoE": sum_keys("moe_routed", "moe_shared", "moe"),
            "Dense": sum_keys("gdn_proj_and_core", "hc", "lm_head_and_sample", "dense"),
            "QSA": sum_keys("qsa_proj_and_indexer", "qsa_attn_and_dcp", "qsa"),
            "PLE": sum_keys("embed_ple", "ple"),
        }
        bucket_pct = {
            k: round((v / mean_total * 100.0) if mean_total > 0 else 0.0, 1)
            for k, v in buckets.items()
        }
        return {
            "count": len(samples),
            "mean_total_ms": round(mean_total, 3),
            "max_toks": max(s["toks"] for s in samples),
            "buckets_ms": buckets,
            "buckets_pct": bucket_pct,
            "raw_means_ms": raw_means,
        }

    graph_summary = None
    if graph_samples:
        graph_summary = {
            "count": len(graph_samples),
            "mean_total_ms": round(statistics.fmean(s["total_ms"] for s in graph_samples), 3),
            "mean_graph_gpu_ms": round(
                statistics.fmean(s["metrics"].get("graph_gpu_ms", 0.0) for s in graph_samples), 3
            ),
            "mean_host_ms": round(
                statistics.fmean(s["metrics"].get("host_ms", 0.0) for s in graph_samples), 3
            ),
            "mean_ple_ms": round(
                statistics.fmean(s["metrics"].get("ple_ms", 0.0) for s in graph_samples), 3
            ),
            "mean_h2d_ms": round(
                statistics.fmean(s["metrics"].get("h2d_ms", 0.0) for s in graph_samples), 3
            ),
        }

    return {
        "total_matched_lines": len(prefill_samples) + len(decode_samples) + len(graph_samples),
        "prefill": summarize_group(prefill_samples),
        "decode_eager": summarize_group(decode_samples),
        "decode_graph": graph_summary,
    }


def load_profile_log_text(profile_log: Path | None, docker_container: str | None, tail_lines: int) -> str | None:
    if profile_log is not None:
        return profile_log.read_text(encoding="utf-8", errors="replace")
    if docker_container:
        proc = subprocess.run(
            ["docker", "logs", "--tail", str(max(1, tail_lines)), docker_container],
            capture_output=True,
            text=True,
            check=False,
        )
        return (proc.stdout or "") + "\n" + (proc.stderr or "")
    return None


def parse_ar_route_log_telemetry(log_text: str) -> dict[str, Any]:
    """Extract `prefill_ar_route` and `cap_toks` observations from engine logs."""
    route_counts: dict[str, int] = {}
    cap_toks_seen: list[int] = []
    last_route: str | None = None
    last_cap_toks: int | None = None
    for raw_line in log_text.splitlines():
        rm = _AR_ROUTE_RE.search(raw_line)
        if rm:
            route = rm.group("route")
            route_counts[route] = route_counts.get(route, 0) + 1
            last_route = route
        cm = _CAP_TOKS_RE.search(raw_line)
        if cm:
            cap = int(cm.group("cap"))
            cap_toks_seen.append(cap)
            last_cap_toks = cap
    unique_caps = sorted(set(cap_toks_seen))
    return {
        "prefill_ar_route": last_route,
        "route_counts": route_counts,
        "cap_toks": last_cap_toks,
        "cap_toks_seen": unique_caps,
    }


def probe_gpu_clocks(timeout_s: float = 3.0) -> list[dict[str, Any]] | None:
    """Query `nvidia-smi` SM/memory clocks and power/temp (returns None if unavailable)."""
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,clocks.sm,clocks.mem,power.draw,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except Exception:
        return None
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    rows: list[dict[str, Any]] = []
    for line in proc.stdout.splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) < 5:
            continue
        try:
            rows.append({
                "index": int(parts[0]),
                "sm_mhz": float(parts[1]),
                "mem_mhz": float(parts[2]),
                "power_w": float(parts[3]),
                "temp_c": float(parts[4]),
            })
        except ValueError:
            continue
    return rows or None


def collect_ar_route_telemetry(
    *,
    ar_route_ab: bool = False,
    ar_route_override: str | None = None,
    clock_profile: str | None = None,
    probe_clocks: bool = False,
    profile_text: str | None = None,
    env: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Collect active `SM75_PREFILL_AR_ROUTE`, `prefill_ar_route`, `cap_toks`, and clock profile."""
    src_env = os.environ if env is None else env
    env_route = (src_env.get("SM75_PREFILL_AR_ROUTE") or "").strip() or None
    env_clock = (src_env.get("SM75_CLOCK_PROFILE") or "").strip() or None
    log_obs = parse_ar_route_log_telemetry(profile_text) if profile_text else {
        "prefill_ar_route": None,
        "route_counts": {},
        "cap_toks": None,
        "cap_toks_seen": [],
    }
    clocks = probe_gpu_clocks() if (probe_clocks or ar_route_ab) else None
    resolved_clock_profile = (clock_profile or env_clock or "").strip() or None
    if resolved_clock_profile is None and clocks:
        if all(6100.0 <= g["mem_mhz"] <= 6500.0 for g in clocks):
            resolved_clock_profile = "stock-6300"
    active_route = ar_route_override or env_route or log_obs["prefill_ar_route"] or "auto"
    return {
        "ar_route_ab": bool(ar_route_ab),
        "SM75_PREFILL_AR_ROUTE": ar_route_override or env_route or "unset",
        "prefill_ar_route": log_obs["prefill_ar_route"] or active_route,
        "route_counts": log_obs["route_counts"],
        "cap_toks": log_obs["cap_toks"],
        "cap_toks_seen": log_obs["cap_toks_seen"],
        "clock_profile": resolved_clock_profile or "unknown",
        "gpu_clocks": clocks,
    }


def render_ar_route_markdown(tel: dict[str, Any]) -> str:
    lines = [
        "### P2P / AR Route Telemetry",
        "",
        f"- `SM75_PREFILL_AR_ROUTE`: `{tel.get('SM75_PREFILL_AR_ROUTE', 'unset')}` | "
        f"`prefill_ar_route`: `{tel.get('prefill_ar_route', 'auto')}` | "
        f"`cap_toks`: `{tel.get('cap_toks') if tel.get('cap_toks') is not None else 'n/a'}` | "
        f"clock_profile: `{tel.get('clock_profile', 'unknown')}` | "
        f"ar_route_ab: `{bool(tel.get('ar_route_ab', False))}`",
    ]
    caps = tel.get("cap_toks_seen") or []
    if len(caps) > 1:
        lines.append(f"- Observed `cap_toks` values: `{caps}`")
    rc = tel.get("route_counts") or {}
    if rc:
        lines.append("- Route log counts: " + ", ".join(f"`{k}={v}`" for k, v in sorted(rc.items())))
    clocks = tel.get("gpu_clocks") or []
    if clocks:
        clk_s = ", ".join(
            f"GPU{g['index']}: sm={g['sm_mhz']:.0f}MHz mem={g['mem_mhz']:.0f}MHz {g['power_w']:.1f}W {g['temp_c']:.0f}C"
            for g in clocks
        )
        lines.append(f"- Live clocks (`nvidia-smi`): {clk_s}")
    return "\n".join(lines)


def _detect_dflash_active(report: dict[str, Any], spec_mode: str) -> bool:
    if spec_mode in ("dflash2", "mtp3"):
        return True
    if spec_mode == "off":
        return False
    snap = report.get("spec_decode_snapshot")
    if isinstance(snap, dict):
        method = str(snap.get("method") or "").lower()
        drafts = snap.get("num_draft_tokens", 0)
        if ("dflash" in method or "mtp" in method) and isinstance(drafts, (int, float)) and drafts > 0:
            return True
    return False


def _resolve_gate_profile(gate_profile: str) -> str:
    return "v0210" if gate_profile == "default" else gate_profile


def evaluate_gates(
    report: dict[str, Any],
    *,
    gate_mode: str,
    gate_profile: str = "v0210",
    min_prefill_tok_s: float | None = None,
    min_prefill_131k_tok_s: float | None = None,
    prefill_gate_concurrency: int = 1,
    prefill_gate_lengths: tuple[int, ...] = DEFAULT_PREFILL_GATE_LENGTHS,
    prefill_use_agg: bool = False,
    min_decode_c1: float | None = None,
    min_decode_c4_agg: float | None = None,
    decode_gate_stat: str = "min",
    decode_gate_lengths: tuple[int, ...] | None = None,
    check_dflash_itl: bool = False,
    max_dflash_131k_itl_ms: float | None = None,
    itl_metric: str = "auto",
    spec_mode: str = "auto",
    allow_missing_tiers: bool = False,
) -> dict[str, Any]:
    """Evaluate Track I Prefill + Strict Zero-Regression Decode hard gates."""
    profile_key = _resolve_gate_profile(gate_profile)
    profile_map = GATE_PROFILES[profile_key]
    defaults = profile_map[gate_mode]

    dflash_active = check_dflash_itl or _detect_dflash_active(report, spec_mode)
    spec_mode_active = (gate_mode == "qwen4-nvfp4-spec") or (
        profile_key == "v0220" and gate_mode == "qwen4-nvfp4" and _detect_dflash_active(report, spec_mode)
    )

    prefill_thr = defaults["min_prefill_tok_s"] if min_prefill_tok_s is None else min_prefill_tok_s
    prefill_131k_thr = (
        defaults.get("min_prefill_131k_tok_s") if min_prefill_131k_tok_s is None else min_prefill_131k_tok_s
    )
    dec_c1_default = (
        defaults["min_spec_c1_tok_s"]
        if (spec_mode_active and defaults.get("min_spec_c1_tok_s") is not None)
        else defaults["min_decode_c1_tok_s"]
    )
    dec_c4_default = (
        defaults["min_spec_c4_agg_tok_s"]
        if (spec_mode_active and defaults.get("min_spec_c4_agg_tok_s") is not None)
        else defaults["min_decode_c4_agg_tok_s"]
    )
    dec_c1_thr = dec_c1_default if min_decode_c1 is None else min_decode_c1
    dec_c4_thr = dec_c4_default if min_decode_c4_agg is None else min_decode_c4_agg
    dflash_thr = defaults["max_dflash_131k_itl_ms"] if max_dflash_131k_itl_ms is None else max_dflash_131k_itl_ms
    dec_c1_label = "Decode Spec C=1" if spec_mode_active else "Decode C=1"
    dec_c4_label = "Decode Spec C=4 Agg" if spec_mode_active else "Decode C=4 Agg"

    by_c_and_len: dict[int, dict[int, dict[str, Any]]] = {}
    for row in report.get("tiers", []):
        c = int(row.get("concurrency", 1))
        ln = int(row.get("target_len", 0))
        by_c_and_len.setdefault(c, {})[ln] = row

    checks: list[dict[str, Any]] = []

    def add_check(
        name: str,
        category: str,
        target: str,
        measured: float | None,
        threshold: float,
        op: str,
        unit: str,
        status: str,
        detail: str = "",
    ) -> None:
        if measured is None:
            delta_str = "n/a"
        else:
            diff = measured - threshold
            pct = (diff / threshold * 100.0) if threshold > 0 else 0.0
            delta_str = f"{diff:+.2f} {unit} ({pct:+.1f}%)"
        checks.append({
            "name": name,
            "category": category,
            "target": target,
            "measured": round(measured, 3) if measured is not None else None,
            "threshold": round(threshold, 3),
            "op": op,
            "unit": unit,
            "delta": delta_str,
            "status": status,
            "detail": detail,
        })

    # 1. Request completeness check across all executed tiers.
    for row in report.get("tiers", []):
        if row.get("ok", 0) < row.get("total", 0) or row.get("ok", 0) == 0:
            add_check(
                name=f"C={row.get('concurrency')} L={row.get('target_len')} ok/C",
                category="reliability",
                target=f"C={row.get('concurrency')} L={row.get('target_len')}",
                measured=float(row.get("ok", 0)),
                threshold=float(row.get("total", 1)),
                op="==",
                unit="reqs",
                status="FAIL",
                detail="; ".join(row.get("errors") or [])[:120],
            )

    # 2. Prefill 8K-65K hard gate.
    assert prefill_thr is not None
    p_rows = by_c_and_len.get(prefill_gate_concurrency, {})
    p_key = "agg_prefill_tok_s" if (prefill_use_agg or prefill_gate_concurrency > 1) else "prefill_tok_s"
    found_prefill = 0
    for ln in prefill_gate_lengths:
        row = p_rows.get(ln)
        if row is None:
            continue
        found_prefill += 1
        val = float(row.get(p_key, 0.0)) if row.get("ok", 0) > 0 else 0.0
        ok = row.get("ok", 0) > 0 and val >= prefill_thr
        add_check(
            name=f"Prefill C={prefill_gate_concurrency} L={ln}",
            category="prefill",
            target=f"C={prefill_gate_concurrency} L={ln} ({p_key})",
            measured=val,
            threshold=prefill_thr,
            op=">=",
            unit="tok/s",
            status="PASS" if ok else "FAIL",
        )
    if found_prefill == 0:
        add_check(
            name=f"Prefill C={prefill_gate_concurrency} 8K-65K",
            category="prefill",
            target=f"C={prefill_gate_concurrency} lengths={list(prefill_gate_lengths)}",
            measured=None,
            threshold=prefill_thr,
            op=">=",
            unit="tok/s",
            status="SKIP" if allow_missing_tiers else "FAIL",
            detail="no matching prefill tier measured",
        )

    # 2b. Optional 131K prefill gate (enabled by default in `--gate-profile v0220`).
    if prefill_131k_thr is not None:
        row_131k = p_rows.get(131072)
        if row_131k is None:
            add_check(
                name=f"Prefill C={prefill_gate_concurrency} L=131072",
                category="prefill",
                target=f"C={prefill_gate_concurrency} L=131072 ({p_key})",
                measured=None,
                threshold=prefill_131k_thr,
                op=">=",
                unit="tok/s",
                status="SKIP" if allow_missing_tiers else "FAIL",
                detail="missing 131K prefill tier",
            )
        else:
            val_131k = float(row_131k.get(p_key, 0.0)) if row_131k.get("ok", 0) > 0 else 0.0
            ok_131k = row_131k.get("ok", 0) > 0 and val_131k >= prefill_131k_thr
            add_check(
                name=f"Prefill C={prefill_gate_concurrency} L=131072",
                category="prefill",
                target=f"C={prefill_gate_concurrency} L=131072 ({p_key})",
                measured=val_131k,
                threshold=prefill_131k_thr,
                op=">=",
                unit="tok/s",
                status="PASS" if ok_131k else "FAIL",
            )

    # 3. Decode strict zero-regression gate: C=1.
    def eval_decode_concurrency(
        conc: int,
        thr: float,
        metric_key: str,
        label: str,
    ) -> None:
        c_rows = by_c_and_len.get(conc, {})
        cand_rows = [
            r
            for ln, r in sorted(c_rows.items())
            if r.get("ok", 0) > 0 and (decode_gate_lengths is None or ln in decode_gate_lengths)
        ]
        if not cand_rows:
            add_check(
                name=label,
                category="decode_zero_regression",
                target=f"C={conc} ({metric_key})",
                measured=None,
                threshold=thr,
                op=">=",
                unit="tok/s",
                status="SKIP" if allow_missing_tiers else "FAIL",
                detail=f"missing C={conc} tier",
            )
            return
        vals = [(int(r["target_len"]), float(r.get(metric_key, 0.0))) for r in cand_rows]
        if decode_gate_stat == "median":
            measured = statistics.median(v for _, v in vals)
            worst_len = min(vals, key=lambda kv: kv[1])[0]
            detail = f"median over {len(vals)} tiers (lowest L={worst_len})"
        else:
            worst_len, measured = min(vals, key=lambda kv: kv[1])
            detail = f"min over {len(vals)} tiers (worst L={worst_len})"
        ok = measured >= thr
        add_check(
            name=label,
            category="decode_zero_regression",
            target=f"C={conc} {decode_gate_stat} ({metric_key})",
            measured=measured,
            threshold=thr,
            op=">=",
            unit="tok/s",
            status="PASS" if ok else "FAIL",
            detail=detail,
        )

    if dec_c1_thr is not None:
        eval_decode_concurrency(1, dec_c1_thr, "decode_tok_s", dec_c1_label)
    if dec_c4_thr is not None:
        eval_decode_concurrency(4, dec_c4_thr, "agg_decode_tok_s", dec_c4_label)

    # 4. DFlash2-7 / MTP3 131K ITL gate.
    if (dflash_active or spec_mode_active) and dflash_thr is not None:
        c1_131k = by_c_and_len.get(1, {}).get(131072)
        if c1_131k is None or c1_131k.get("ok", 0) == 0:
            add_check(
                name="Spec 131K ITL" if spec_mode_active else "DFlash2-7 131K ITL",
                category="decode_zero_regression",
                target="C=1 L=131072",
                measured=None,
                threshold=dflash_thr,
                op="<=",
                unit="ms",
                status="SKIP" if allow_missing_tiers else "FAIL",
                detail="missing C=1 131072 tier for spec 131K ITL check",
            )
        else:
            m_itl = float(c1_131k.get("mean_itl_ms", 0.0))
            c_itl = float(c1_131k.get("chunk_itl_ms", m_itl))
            if itl_metric == "chunk":
                val, used_key = c_itl, "chunk_itl_ms"
            elif itl_metric == "mean":
                val, used_key = m_itl, "mean_itl_ms"
            else:
                if c_itl > m_itl * 1.15:
                    val, used_key = c_itl, "chunk_itl_ms(round)"
                else:
                    val, used_key = m_itl, "mean_itl_ms"
            ok = val > 0.0 and val <= dflash_thr
            add_check(
                name="Spec 131K ITL" if spec_mode_active else "DFlash2-7 131K ITL",
                category="decode_zero_regression",
                target=f"C=1 L=131072 ({used_key})",
                measured=val,
                threshold=dflash_thr,
                op="<=",
                unit="ms",
                status="PASS" if ok else "FAIL",
                detail=f"mean_itl={m_itl:.2f}ms chunk_itl={c_itl:.2f}ms",
            )
    elif dflash_thr is not None:
        add_check(
            name="DFlash2-7 131K ITL",
            category="decode_zero_regression",
            target="C=1 L=131072",
            measured=None,
            threshold=dflash_thr,
            op="<=",
            unit="ms",
            status="SKIP",
            detail="DFlash2/MTP3 not active (pass --spec-mode dflash2|mtp3 or --check-dflash-itl to enforce)",
        )

    passed = all(c["status"] != "FAIL" for c in checks)
    return {
        "gate_mode": gate_mode,
        "gate_profile": profile_key,
        "spec_mode_active": spec_mode_active,
        "passed": passed,
        "failed_count": sum(1 for c in checks if c["status"] == "FAIL"),
        "passed_count": sum(1 for c in checks if c["status"] == "PASS"),
        "skipped_count": sum(1 for c in checks if c["status"] == "SKIP"),
        "thresholds": {
            "min_prefill_tok_s": prefill_thr,
            "min_prefill_131k_tok_s": prefill_131k_thr,
            "prefill_gate_concurrency": prefill_gate_concurrency,
            "prefill_gate_lengths": list(prefill_gate_lengths),
            "min_decode_c1_tok_s": dec_c1_thr,
            "min_decode_c4_agg_tok_s": dec_c4_thr,
            "decode_gate_stat": decode_gate_stat,
            "max_dflash_131k_itl_ms": dflash_thr,
        },
        "checks": checks,
    }


def evaluate_flat_curve_gate(
    report: dict[str, Any],
    min_4k_ratio: float = 0.95,
    min_4k_tok_s: float = 7400.0,
    min_steady_tok_s: float = 7500.0,
    ssd_off_report: dict[str, Any] | None = None,
    max_ssd_ttft_delta_pct: float = 2.0,
    concurrency: int = 1,
    allow_missing_tiers: bool = False,
) -> dict[str, Any]:
    """Evaluate C-405 flat-curve prefill (no 4K/steady cliff) and SSD zero-TTFT-tax gates."""
    by_c_and_len: dict[int, dict[int, dict[str, Any]]] = {}
    for row in report.get("tiers", []):
        c = int(row.get("concurrency", 1))
        ln = int(row.get("target_len", 0))
        by_c_and_len.setdefault(c, {})[ln] = row
    c_rows = by_c_and_len.get(concurrency, {})
    p_key = "agg_prefill_tok_s" if concurrency > 1 else "prefill_tok_s"

    checks: list[dict[str, Any]] = []

    def add_check(
        name: str,
        category: str,
        target: str,
        measured: float | None,
        threshold: float,
        op: str,
        unit: str,
        status: str,
        detail: str = "",
    ) -> None:
        if measured is None:
            delta_str = "n/a"
        elif unit == "%":
            delta_str = f"{measured - threshold:+.2f} pp"
        else:
            diff = measured - threshold
            pct = (diff / threshold * 100.0) if threshold > 0 else 0.0
            delta_str = f"{diff:+.2f} {unit} ({pct:+.1f}%)"
        checks.append({
            "name": name,
            "category": category,
            "target": target,
            "measured": round(measured, 4) if measured is not None else None,
            "threshold": round(threshold, 4),
            "op": op,
            "unit": unit,
            "delta": delta_str,
            "status": status,
            "detail": detail,
        })

    # 1. 4K vs 2K zero-cliff ratio + 4K absolute floor.
    r_2k = c_rows.get(2048)
    r_4k = c_rows.get(4096)
    pf_2k = float(r_2k.get(p_key, 0.0)) if (r_2k is not None and r_2k.get("ok", 0) > 0) else None
    pf_4k = float(r_4k.get(p_key, 0.0)) if (r_4k is not None and r_4k.get("ok", 0) > 0) else None

    if r_2k is None or r_4k is None:
        missing = [str(ln) for ln, rr in ((2048, r_2k), (4096, r_4k)) if rr is None]
        add_check(
            name=f"Flat-Curve 4K/2K Ratio (C={concurrency})",
            category="flat_curve",
            target=f"C={concurrency} L=4096/2048 ({p_key})",
            measured=None,
            threshold=min_4k_ratio,
            op=">=",
            unit="x",
            status="SKIP" if allow_missing_tiers else "FAIL",
            detail=f"missing tier(s): {','.join(missing)}",
        )
    elif pf_2k is None or pf_2k <= 0.0 or pf_4k is None:
        add_check(
            name=f"Flat-Curve 4K/2K Ratio (C={concurrency})",
            category="flat_curve",
            target=f"C={concurrency} L=4096/2048 ({p_key})",
            measured=0.0,
            threshold=min_4k_ratio,
            op=">=",
            unit="x",
            status="FAIL",
            detail="2K or 4K tier failed or reported zero prefill throughput",
        )
    else:
        ratio = pf_4k / pf_2k
        min_rel = min_4k_ratio * pf_2k
        add_check(
            name=f"Flat-Curve 4K/2K Ratio (C={concurrency})",
            category="flat_curve",
            target=f"C={concurrency} L=4096/2048 ({p_key})",
            measured=ratio,
            threshold=min_4k_ratio,
            op=">=",
            unit="x",
            status="PASS" if ratio >= min_4k_ratio else "FAIL",
            detail=f"4K={pf_4k:.1f} vs 2K={pf_2k:.1f} (min={min_rel:.1f} tok/s)",
        )

    if r_4k is None:
        add_check(
            name=f"Flat-Curve 4K Floor (C={concurrency})",
            category="flat_curve",
            target=f"C={concurrency} L=4096 ({p_key})",
            measured=None,
            threshold=min_4k_tok_s,
            op=">=",
            unit="tok/s",
            status="SKIP" if allow_missing_tiers else "FAIL",
            detail="missing 4K tier",
        )
    else:
        val_4k = pf_4k if pf_4k is not None else 0.0
        ok_4k = r_4k.get("ok", 0) > 0 and val_4k >= min_4k_tok_s
        add_check(
            name=f"Flat-Curve 4K Floor (C={concurrency})",
            category="flat_curve",
            target=f"C={concurrency} L=4096 ({p_key})",
            measured=val_4k,
            threshold=min_4k_tok_s,
            op=">=",
            unit="tok/s",
            status="PASS" if ok_4k else "FAIL",
        )

    # 2. Steady-state 8K / 16K / 32K / 65K / 131K must stay flat above min_steady_tok_s.
    for ln in FLAT_CURVE_STEADY_LENGTHS:
        row = c_rows.get(ln)
        if row is None:
            add_check(
                name=f"Flat-Curve Steady L={ln} (C={concurrency})",
                category="flat_curve",
                target=f"C={concurrency} L={ln} ({p_key})",
                measured=None,
                threshold=min_steady_tok_s,
                op=">=",
                unit="tok/s",
                status="SKIP" if allow_missing_tiers else "FAIL",
                detail=f"missing L={ln} steady-state tier",
            )
            continue
        val = float(row.get(p_key, 0.0)) if row.get("ok", 0) > 0 else 0.0
        ok = row.get("ok", 0) > 0 and val >= min_steady_tok_s
        add_check(
            name=f"Flat-Curve Steady L={ln} (C={concurrency})",
            category="flat_curve",
            target=f"C={concurrency} L={ln} ({p_key})",
            measured=val,
            threshold=min_steady_tok_s,
            op=">=",
            unit="tok/s",
            status="PASS" if ok else "FAIL",
        )

    # 3. Optional SSD-ON vs SSD-OFF TTFT overhead check across 4K..131K.
    ssd_ttft_deltas: list[dict[str, Any]] = []
    max_delta_pct: float | None = None
    if ssd_off_report is not None:
        off_by_c_and_len: dict[int, dict[int, dict[str, Any]]] = {}
        for row in ssd_off_report.get("tiers", []):
            c = int(row.get("concurrency", 1))
            ln = int(row.get("target_len", 0))
            off_by_c_and_len.setdefault(c, {})[ln] = row
        off_rows = off_by_c_and_len.get(concurrency, {})

        for ln in FLAT_CURVE_SSD_DELTA_LENGTHS:
            on_r = c_rows.get(ln)
            off_r = off_rows.get(ln)
            if on_r is None or off_r is None:
                missing_src = [nm for nm, rr in (("ssd_on", on_r), ("ssd_off", off_r)) if rr is None]
                status = "SKIP" if allow_missing_tiers else "FAIL"
                add_check(
                    name=f"SSD TTFT Delta L={ln} (C={concurrency})",
                    category="ssd_ttft_delta",
                    target=f"C={concurrency} L={ln} (ttft_ms)",
                    measured=None,
                    threshold=max_ssd_ttft_delta_pct,
                    op="<=",
                    unit="%",
                    status=status,
                    detail=f"missing tier in {','.join(missing_src)}",
                )
                continue
            on_ok = on_r.get("ok", 0) > 0
            off_ok = off_r.get("ok", 0) > 0
            on_ttft = float(on_r.get("ttft_ms", 0.0))
            off_ttft = float(off_r.get("ttft_ms", 0.0))
            if not on_ok or not off_ok or off_ttft <= 0.0 or on_ttft <= 0.0:
                add_check(
                    name=f"SSD TTFT Delta L={ln} (C={concurrency})",
                    category="ssd_ttft_delta",
                    target=f"C={concurrency} L={ln} (ttft_ms)",
                    measured=None,
                    threshold=max_ssd_ttft_delta_pct,
                    op="<=",
                    unit="%",
                    status="FAIL",
                    detail=f"invalid TTFT (on={on_ttft:.2f}ms ok={on_ok}, off={off_ttft:.2f}ms ok={off_ok})",
                )
                continue
            delta_ms = on_ttft - off_ttft
            delta_pct = (delta_ms / off_ttft) * 100.0
            ok = delta_pct <= max_ssd_ttft_delta_pct
            if max_delta_pct is None or delta_pct > max_delta_pct:
                max_delta_pct = delta_pct
            ssd_ttft_deltas.append({
                "target_len": ln,
                "ssd_off_ttft_ms": round(off_ttft, 2),
                "ssd_on_ttft_ms": round(on_ttft, 2),
                "delta_ms": round(delta_ms, 2),
                "delta_pct": round(delta_pct, 2),
                "status": "PASS" if ok else "FAIL",
            })
            add_check(
                name=f"SSD TTFT Delta L={ln} (C={concurrency})",
                category="ssd_ttft_delta",
                target=f"C={concurrency} L={ln} (ttft_ms)",
                measured=delta_pct,
                threshold=max_ssd_ttft_delta_pct,
                op="<=",
                unit="%",
                status="PASS" if ok else "FAIL",
                detail=f"off={off_ttft:.2f}ms -> on={on_ttft:.2f}ms ({delta_ms:+.2f}ms)",
            )

    passed = all(c["status"] != "FAIL" for c in checks)
    return {
        "schema": "sm75-rt-flat-curve-gate-v1",
        "concurrency": concurrency,
        "passed": passed,
        "failed_count": sum(1 for c in checks if c["status"] == "FAIL"),
        "passed_count": sum(1 for c in checks if c["status"] == "PASS"),
        "skipped_count": sum(1 for c in checks if c["status"] == "SKIP"),
        "thresholds": {
            "min_4k_ratio": min_4k_ratio,
            "min_4k_tok_s": min_4k_tok_s,
            "min_steady_tok_s": min_steady_tok_s,
            "max_ssd_ttft_delta_pct": max_ssd_ttft_delta_pct,
        },
        "ssd_off_compared": ssd_off_report is not None,
        "ssd_off_label": (ssd_off_report.get("label") if isinstance(ssd_off_report, dict) else None),
        "ssd_ttft_max_delta_pct": round(max_delta_pct, 3) if max_delta_pct is not None else None,
        "ssd_ttft_deltas": ssd_ttft_deltas,
        "checks": checks,
    }


def render_flat_curve_markdown(flat_gate: dict[str, Any], *, ansi: bool = False) -> str:
    verdict = "PASS" if flat_gate["passed"] else "FAIL"
    c_num = flat_gate.get("concurrency", 1)
    header = (
        f"### Flat-Curve & SSD TTFT Delta Gate (`C={c_num}`): "
        f"**[{verdict}]** ({flat_gate['passed_count']} passed, {flat_gate['failed_count']} failed, {flat_gate['skipped_count']} skipped)"
    )
    if ansi:
        v_col = ANSI_BOLD_GREEN if flat_gate["passed"] else ANSI_BOLD_RED
        header = (
            f"{v_col}=== Flat-Curve & SSD TTFT Delta Gate (C={c_num}): [{verdict}] "
            f"({flat_gate['passed_count']} pass / {flat_gate['failed_count']} fail / {flat_gate['skipped_count']} skip) ==={ANSI_RESET}"
        )
    lines = [
        header,
        "",
        "| Check | Measured | Threshold | Delta | Status | Detail |",
        "| :--- | ---: | ---: | ---: | :---: | :--- |",
    ]
    for c in flat_gate["checks"]:
        if c["measured"] is None:
            meas_s = "n/a"
        elif c["unit"] == "x":
            meas_s = f"{c['measured']:.3f}x"
        elif c["unit"] == "%":
            meas_s = f"{c['measured']:+.2f}%"
        else:
            meas_s = f"{c['measured']:.2f} {c['unit']}"
        if c["unit"] == "x":
            thr_s = f"{c['op']} {c['threshold']:.3f}x"
        elif c["unit"] == "%":
            thr_s = f"{c['op']} {c['threshold']:.2f}%"
        else:
            thr_s = f"{c['op']} {c['threshold']:.2f} {c['unit']}"
        row = f"| {c['name']} | {meas_s} | {thr_s} | {c['delta']} | {c['status']} | {c['detail']} |"
        if ansi:
            if c["status"] == "FAIL":
                row = f"{ANSI_BOLD_RED}{row}{ANSI_RESET}"
            elif c["status"] == "SKIP":
                row = f"{ANSI_YELLOW}{row}{ANSI_RESET}"
        lines.append(row)

    deltas = flat_gate.get("ssd_ttft_deltas") or []
    if deltas:
        lim = float(flat_gate.get("thresholds", {}).get("max_ssd_ttft_delta_pct", 2.0))
        off_lbl = flat_gate.get("ssd_off_label") or "ssd-off"
        lines.extend([
            "",
            f"#### SSD-ON vs SSD-OFF (`{off_lbl}`) TTFT Delta (4K..131K, limit `<= {lim:.2f}%`)",
            "",
            "| Length | SSD-OFF TTFT (ms) | SSD-ON TTFT (ms) | Delta (ms) | Delta (%) | Limit | Status |",
            "|---:|---:|---:|---:|---:|---:|:---:|",
        ])
        for d in deltas:
            drow = (
                f"| {d['target_len']} | {d['ssd_off_ttft_ms']:.2f} | {d['ssd_on_ttft_ms']:.2f} "
                f"| {d['delta_ms']:+.2f} | {d['delta_pct']:+.2f}% | <= {lim:.2f}% | {d['status']} |"
            )
            if ansi and d["status"] == "FAIL":
                drow = f"{ANSI_BOLD_RED}{drow}{ANSI_RESET}"
            lines.append(drow)
    return "\n".join(lines)


def render_gate_table(gate: dict[str, Any], *, ansi: bool = False) -> str:
    verdict = "PASS" if gate["passed"] else "FAIL"
    prof_tag = f" / {gate['gate_profile']}" if gate.get("gate_profile") else ""
    header = (
        f"### Hard Gate Verdict (`{gate['gate_mode']}{prof_tag}`): "
        f"**[{verdict}]** ({gate['passed_count']} passed, {gate['failed_count']} failed, {gate['skipped_count']} skipped)"
    )
    if ansi:
        v_col = ANSI_BOLD_GREEN if gate["passed"] else ANSI_BOLD_RED
        header = (
            f"{v_col}=== Hard Gate Verdict ({gate['gate_mode']}{prof_tag}): [{verdict}] "
            f"({gate['passed_count']} pass / {gate['failed_count']} fail / {gate['skipped_count']} skip) ==={ANSI_RESET}"
        )
    lines = [
        header,
        "",
        "| Check | Measured | Threshold | Delta | Status | Detail |",
        "| :--- | ---: | ---: | ---: | :---: | :--- |",
    ]
    for c in gate["checks"]:
        meas_s = f"{c['measured']:.2f} {c['unit']}" if c["measured"] is not None else "n/a"
        thr_s = f"{c['op']} {c['threshold']:.2f} {c['unit']}"
        row = f"| {c['name']} | {meas_s} | {thr_s} | {c['delta']} | {c['status']} | {c['detail']} |"
        if ansi:
            if c["status"] == "FAIL":
                row = f"{ANSI_BOLD_RED}{row}{ANSI_RESET}"
            elif c["status"] == "SKIP":
                row = f"{ANSI_YELLOW}{row}{ANSI_RESET}"
        lines.append(row)
    return "\n".join(lines)


def render_profile_markdown(profile: dict[str, Any]) -> str:
    lines = [
        "### Layer Attribution (`SM75_PROFILE_LAYERS=1`)",
        "",
        f"- Matched `[profile-layers]` lines: `{profile['total_matched_lines']}`",
    ]
    for key, title in (("prefill", "Prefill Breakdown"), ("decode_eager", "Decode Eager Breakdown")):
        grp = profile.get(key)
        if not grp:
            continue
        lines.extend([
            "",
            f"#### {title} (samples={grp['count']}, mean_total=`{grp['mean_total_ms']:.3f} ms`, max_toks=`{grp['max_toks']}`)",
            "",
            "| Bucket | Mean (ms) | Share (%) |",
            "| :--- | ---: | ---: |",
        ])
        for bucket in ("AllReduce", "MoE", "Dense", "QSA", "PLE"):
            ms = grp["buckets_ms"].get(bucket, 0.0)
            pct = grp["buckets_pct"].get(bucket, 0.0)
            lines.append(f"| {bucket} | {ms:.3f} | {pct:.1f}% |")
        raw_items = ", ".join(f"`{k}={v:.3f}ms`" for k, v in grp["raw_means_ms"].items())
        if raw_items:
            lines.append("")
            lines.append(f"- Raw categories: {raw_items}")
    gs = profile.get("decode_graph")
    if gs:
        lines.extend([
            "",
            f"#### Decode Graph Summary (samples={gs['count']})",
            f"- total=`{gs['mean_total_ms']:.3f} ms` | graph_gpu=`{gs['mean_graph_gpu_ms']:.3f} ms` "
            f"| host=`{gs['mean_host_ms']:.3f} ms` (ple=`{gs['mean_ple_ms']:.3f} ms`, h2d=`{gs['mean_h2d_ms']:.3f} ms`)",
        ])
    return "\n".join(lines)


def render_mixed_coalesce_markdown(mc: dict[str, Any]) -> str:
    verdict = "PASS" if mc.get("passed") else "FAIL"
    lines = [
        f"### Mixed Packed Prefill Coalescing (`pr/08`): **[{verdict}]**",
        "",
        f"- Active decode streams: `{mc['decode_ok']}/{mc['decode_total']}` | "
        f"Staggered fresh prefills: `{mc['prefill_ok']}/{mc['prefill_total']}` x `{mc['prefill_prompt_len']}` tok "
        f"(stagger=`{mc['stagger_ms']:.1f} ms`, HTTP 5xx=`{mc['five_xx_count']}`)",
        "",
        "| Metric | Value |",
        "| :--- | ---: |",
        f"| Aggregate TTFT Wall Span | {mc['agg_ttft_wall_ms']:.2f} ms |",
        f"| Mean / P95 / Max Prefill TTFT | {mc['mean_ttft_ms']:.2f} / {mc['p95_ttft_ms']:.2f} / {mc['max_ttft_ms']:.2f} ms |",
        f"| Effective Agg Prefill Throughput | {mc['agg_prefill_tok_s']:.1f} tok/s |",
        f"| Decode Steady Mean ITL | {mc['decode_steady_mean_itl_ms']:.2f} ms |",
        f"| Decode During-Prefill Mean / P95 / Max ITL | {mc['decode_during_mean_itl_ms']:.2f} / {mc['decode_during_p95_itl_ms']:.2f} / {mc['decode_during_max_itl_ms']:.2f} ms |",
        f"| ITL Continuity Spike Ratio (max / steady) | {mc['itl_spike_ratio']:.2f}x |",
    ]
    bd = mc.get("baseline_diff")
    if isinstance(bd, dict):
        lines.extend([
            "",
            f"- vs uncoalesced baseline: agg_ttft `{bd['agg_ttft_wall_ms_delta']:+.2f} ms` ({bd['agg_ttft_wall_pct']:+.1f}%), "
            f"mean_ttft `{bd['mean_ttft_ms_delta']:+.2f} ms` ({bd['mean_ttft_pct']:+.1f}%), "
            f"during_max_itl `{bd['decode_during_max_itl_ms_delta']:+.2f} ms` ({bd['decode_during_max_itl_pct']:+.1f}%)",
        ])
    return "\n".join(lines)


def run_mixed_coalesce_test(
    *,
    base_url: str,
    api_key: str | None,
    model: str,
    decode_streams: int = 4,
    decode_prompt_len: int = 128,
    decode_max_tokens: int = 192,
    prefill_count: int = 4,
    prefill_prompt_len: int = 2048,
    prefill_max_tokens: int = 32,
    stagger_ms: float = 20.0,
    prewarm_ms: float = 80.0,
    thinking_mode: str = "default",
    ignore_eos: bool = True,
    timeout: float = 180.0,
    seed: int = 42,
    run_id: str = "coalesce",
    insecure: bool = False,
    baseline_json: Path | None = None,
) -> dict[str, Any]:
    """Test `pr/08` packed prefill coalescing alongside active decode streams."""
    ready_events = [threading.Event() for _ in range(decode_streams)]
    decode_results: list[dict[str, Any]] = []
    prefill_results: list[dict[str, Any]] = []

    def _run_decode(idx: int) -> dict[str, Any]:
        prompt = build_prompt_text(
            decode_prompt_len,
            salt=f"[q4-coal-dec-{run_id}-{idx}] ",
            seed=seed + 100 + idx,
        )
        try:
            return run_single_stream_request(
                base_url=base_url,
                api_key=api_key,
                payload=build_chat_payload(
                    model=model,
                    prompt=prompt,
                    max_tokens=decode_max_tokens,
                    stream=True,
                    thinking_mode=thinking_mode,
                    ignore_eos=ignore_eos,
                    seed=seed + idx,
                ),
                timeout=timeout,
                insecure=insecure,
                record_token_times=True,
                first_token_event=ready_events[idx],
            )
        finally:
            ready_events[idx].set()

    def _run_prefill(idx: int, delay_s: float) -> dict[str, Any]:
        if delay_s > 0.0:
            time.sleep(delay_s)
        prompt = build_prompt_text(
            prefill_prompt_len,
            salt=f"[q4-coal-pf-{run_id}-{idx}-{time.perf_counter_ns()}] ",
            seed=seed + 500 + idx * 17,
        )
        return run_single_stream_request(
            base_url=base_url,
            api_key=api_key,
            payload=build_chat_payload(
                model=model,
                prompt=prompt,
                max_tokens=prefill_max_tokens,
                stream=True,
                thinking_mode=thinking_mode,
                ignore_eos=False,
                seed=seed + 500 + idx,
            ),
            timeout=timeout,
            insecure=insecure,
        )

    total_workers = max(1, decode_streams + prefill_count)
    with concurrent.futures.ThreadPoolExecutor(max_workers=total_workers) as pool:
        dec_futs = [pool.submit(_run_decode, i) for i in range(decode_streams)]
        wait_deadline = time.monotonic() + min(30.0, timeout)
        for ev in ready_events:
            rem = max(0.05, wait_deadline - time.monotonic())
            ev.wait(timeout=rem)
        if prewarm_ms > 0.0:
            time.sleep(prewarm_ms / 1000.0)

        pf_window_start = time.perf_counter()
        pf_futs = [pool.submit(_run_prefill, i, (i * stagger_ms) / 1000.0) for i in range(prefill_count)]
        prefill_results = [f.result() for f in pf_futs]
        decode_results = [f.result() for f in dec_futs]

    ok_pf = [r for r in prefill_results if r.get("ok")]
    ok_dec = [r for r in decode_results if r.get("ok")]
    five_xx = sum(1 for r in (prefill_results + decode_results) if 500 <= int(r.get("http_status", 0)) < 600)

    if ok_pf:
        first_submit = min(r["start_t"] for r in ok_pf)
        last_first_tok = max(r["first_token_t"] for r in ok_pf)
        agg_ttft_wall_ms = max(1e-6, (last_first_tok - first_submit) * 1000.0)
        ttfts = sorted(r["ttft_ms"] for r in ok_pf)
        mean_ttft_ms = statistics.fmean(ttfts)
        sum_ttft_ms = sum(ttfts)
        p95_ttft_ms = ttfts[min(len(ttfts) - 1, int(0.95 * len(ttfts)))]
        max_ttft_ms = ttfts[-1]
        total_pf_toks = sum(int(r.get("prompt_tokens", 0)) for r in ok_pf)
        agg_pf_tps = total_pf_toks / (agg_ttft_wall_ms / 1000.0)
        pf_window_end = last_first_tok
    else:
        agg_ttft_wall_ms = 0.0
        mean_ttft_ms = 0.0
        sum_ttft_ms = 0.0
        p95_ttft_ms = 0.0
        max_ttft_ms = 0.0
        total_pf_toks = 0
        agg_pf_tps = 0.0
        pf_window_end = pf_window_start

    steady_itls_ms: list[float] = []
    during_itls_ms: list[float] = []
    for r in ok_dec:
        times = r.get("token_times_s") or []
        for a, b in zip(times, times[1:]):
            dt_ms = (b - a) * 1000.0
            if b >= pf_window_start and a <= pf_window_end:
                during_itls_ms.append(dt_ms)
            else:
                steady_itls_ms.append(dt_ms)

    def _p95(vals: list[float]) -> float:
        if not vals:
            return 0.0
        s = sorted(vals)
        return s[min(len(s) - 1, int(0.95 * len(s)))]

    steady_mean = statistics.fmean(steady_itls_ms) if steady_itls_ms else 0.0
    during_mean = statistics.fmean(during_itls_ms) if during_itls_ms else 0.0
    during_p95 = _p95(during_itls_ms)
    during_max = max(during_itls_ms) if during_itls_ms else 0.0
    ref_base = steady_mean if steady_mean > 0.0 else (during_mean if during_mean > 0.0 else 0.0)
    spike_ratio = (during_max / ref_base) if ref_base > 0.0 else 0.0

    result: dict[str, Any] = {
        "decode_streams": decode_streams,
        "decode_ok": len(ok_dec),
        "decode_total": len(decode_results),
        "prefill_count": prefill_count,
        "prefill_ok": len(ok_pf),
        "prefill_total": len(prefill_results),
        "prefill_prompt_len": prefill_prompt_len,
        "prefill_prompt_tokens_total": total_pf_toks,
        "stagger_ms": stagger_ms,
        "five_xx_count": five_xx,
        "agg_ttft_wall_ms": round(agg_ttft_wall_ms, 2),
        "mean_ttft_ms": round(mean_ttft_ms, 2),
        "sum_ttft_ms": round(sum_ttft_ms, 2),
        "p95_ttft_ms": round(p95_ttft_ms, 2),
        "max_ttft_ms": round(max_ttft_ms, 2),
        "agg_prefill_tok_s": round(agg_pf_tps, 1),
        "decode_steady_samples": len(steady_itls_ms),
        "decode_during_samples": len(during_itls_ms),
        "decode_steady_mean_itl_ms": round(steady_mean, 3),
        "decode_during_mean_itl_ms": round(during_mean, 3),
        "decode_during_p95_itl_ms": round(during_p95, 3),
        "decode_during_max_itl_ms": round(during_max, 3),
        "itl_spike_ratio": round(spike_ratio, 3),
        "passed": (
            five_xx == 0
            and len(ok_pf) == prefill_count
            and len(ok_dec) == decode_streams
        ),
        "errors": [
            str(r.get("error")) for r in (prefill_results + decode_results) if not r.get("ok")
        ][:8],
    }

    if baseline_json is not None and baseline_json.exists():
        b_raw = json.loads(baseline_json.read_text(encoding="utf-8"))
        b_mc = b_raw.get("mixed_coalesce", b_raw)
        if isinstance(b_mc, dict):
            def _diff_pair(cur: float, base: float) -> tuple[float, float]:
                d = cur - base
                p = (d / base * 100.0) if base > 0 else 0.0
                return round(d, 2), round(p, 1)

            dw_d, dw_p = _diff_pair(result["agg_ttft_wall_ms"], float(b_mc.get("agg_ttft_wall_ms", 0.0)))
            mt_d, mt_p = _diff_pair(result["mean_ttft_ms"], float(b_mc.get("mean_ttft_ms", 0.0)))
            im_d, im_p = _diff_pair(result["decode_during_max_itl_ms"], float(b_mc.get("decode_during_max_itl_ms", 0.0)))
            result["baseline_diff"] = {
                "baseline_path": str(baseline_json),
                "agg_ttft_wall_ms_delta": dw_d,
                "agg_ttft_wall_pct": dw_p,
                "mean_ttft_ms_delta": mt_d,
                "mean_ttft_pct": mt_p,
                "decode_during_max_itl_ms_delta": im_d,
                "decode_during_max_itl_pct": im_p,
            }
    return result


def compute_ab_diff(report_a: dict[str, Any], report_b: dict[str, Any]) -> dict[str, Any]:
    """Compute exact A/B diff between two saved `sm75-rt-qwen4-prefill-10k-v1` JSON reports."""
    tiers_a = {(int(r.get("concurrency", 1)), int(r.get("target_len", 0))): r for r in report_a.get("tiers", [])}
    tiers_b = {(int(r.get("concurrency", 1)), int(r.get("target_len", 0))): r for r in report_b.get("tiers", [])}
    all_keys = sorted(set(tiers_a) | set(tiers_b))

    def _metric_delta(a_val: float | None, b_val: float | None) -> dict[str, float | None]:
        if a_val is None or b_val is None:
            return {"a": a_val, "b": b_val, "delta": None, "pct": None}
        d = b_val - a_val
        pct = (d / a_val * 100.0) if a_val != 0.0 else None
        return {
            "a": round(a_val, 3),
            "b": round(b_val, 3),
            "delta": round(d, 3),
            "pct": round(pct, 2) if pct is not None else None,
        }

    metric_fields = (
        "prefill_tok_s",
        "agg_prefill_tok_s",
        "decode_tok_s",
        "agg_decode_tok_s",
        "ttft_ms",
        "mean_itl_ms",
        "chunk_itl_ms",
    )
    rows: list[dict[str, Any]] = []
    for c, ln in all_keys:
        ra = tiers_a.get((c, ln))
        rb = tiers_b.get((c, ln))
        row: dict[str, Any] = {
            "concurrency": c,
            "target_len": ln,
            "present_a": ra is not None,
            "present_b": rb is not None,
            "metrics": {},
        }
        for mf in metric_fields:
            va = float(ra[mf]) if (ra is not None and mf in ra) else None
            vb = float(rb[mf]) if (rb is not None and mf in rb) else None
            row["metrics"][mf] = _metric_delta(va, vb)
        rows.append(row)

    def _avg_pct(pred, mf: str) -> float | None:
        pcts = [
            float(r["metrics"][mf]["pct"])
            for r in rows
            if pred(r) and r["metrics"][mf]["pct"] is not None
        ]
        return round(statistics.fmean(pcts), 2) if pcts else None

    summary = {
        "prefill_8k_65k_c1_pct": _avg_pct(lambda r: r["concurrency"] == 1 and 8192 <= r["target_len"] <= 65536, "prefill_tok_s"),
        "prefill_131k_c1_pct": _avg_pct(lambda r: r["concurrency"] == 1 and r["target_len"] == 131072, "prefill_tok_s"),
        "decode_c1_pct": _avg_pct(lambda r: r["concurrency"] == 1, "decode_tok_s"),
        "decode_c4_agg_pct": _avg_pct(lambda r: r["concurrency"] == 4, "agg_decode_tok_s"),
        "itl_131k_c1_pct": _avg_pct(lambda r: r["concurrency"] == 1 and r["target_len"] == 131072, "mean_itl_ms"),
    }

    profile_diff: dict[str, Any] | None = None
    pa = report_a.get("profile_layers")
    pb = report_b.get("profile_layers")
    if isinstance(pa, dict) and isinstance(pb, dict):
        profile_diff = {}
        for grp_key in ("prefill", "decode_eager"):
            ga = pa.get(grp_key)
            gb = pb.get(grp_key)
            if isinstance(ga, dict) and isinstance(gb, dict):
                ba = ga.get("buckets_ms") or {}
                bb = gb.get("buckets_ms") or {}
                profile_diff[grp_key] = {
                    bkt: _metric_delta(float(ba.get(bkt, 0.0)), float(bb.get(bkt, 0.0)))
                    for bkt in ("AllReduce", "MoE", "Dense", "QSA", "PLE")
                }

    return {
        "schema": "sm75-rt-qwen4-ab-diff-v1",
        "label_a": report_a.get("label", "A"),
        "label_b": report_b.get("label", "B"),
        "model_a": report_a.get("model", ""),
        "model_b": report_b.get("model", ""),
        "ar_route_a": report_a.get("ar_route_telemetry"),
        "ar_route_b": report_b.get("ar_route_telemetry"),
        "summary_pct_b_vs_a": summary,
        "tiers": rows,
        "profile_layers_diff": profile_diff,
    }


def render_ab_diff_report(diff: dict[str, Any], *, ansi: bool = False) -> str:
    la = diff["label_a"]
    lb = diff["label_b"]
    lines = [
        f"### Qwen4 A/B Diff Report: `{la}` (A) vs `{lb}` (B)",
        "",
    ]
    ara = diff.get("ar_route_a")
    arb = diff.get("ar_route_b")
    if isinstance(ara, dict) or isinstance(arb, dict):
        def _rt_line(tag: str, obj: dict[str, Any] | None) -> str:
            if not isinstance(obj, dict):
                return f"- {tag}: n/a"
            return (
                f"- {tag}: `SM75_PREFILL_AR_ROUTE={obj.get('SM75_PREFILL_AR_ROUTE', 'unset')}`, "
                f"`prefill_ar_route={obj.get('prefill_ar_route', 'auto')}`, "
                f"`cap_toks={obj.get('cap_toks') if obj.get('cap_toks') is not None else 'n/a'}`, "
                f"`clock_profile={obj.get('clock_profile', 'unknown')}`"
            )
        lines.extend([_rt_line("Route A", ara), _rt_line("Route B", arb), ""])
    lines.extend([
        "| C | Len | Prefill A -> B (Δ%) | Decode A -> B (Δ%) | Agg Dec A -> B (Δ%) | Mean ITL A -> B (Δ%) | Chunk ITL A -> B (Δ%) |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ])

    def _fmt(entry: dict[str, float | None], dec: int = 1) -> str:
        a, b, pct = entry["a"], entry["b"], entry["pct"]
        if a is None or b is None:
            return "n/a"
        ps = f"{pct:+.1f}%" if pct is not None else "n/a"
        return f"{a:.{dec}f} -> {b:.{dec}f} ({ps})"

    for r in diff["tiers"]:
        m = r["metrics"]
        row_s = (
            f"| {r['concurrency']} | {r['target_len']} "
            f"| {_fmt(m['prefill_tok_s'], 1)} | {_fmt(m['decode_tok_s'], 2)} "
            f"| {_fmt(m['agg_decode_tok_s'], 2)} | {_fmt(m['mean_itl_ms'], 2)} "
            f"| {_fmt(m['chunk_itl_ms'], 2)} |"
        )
        if ansi:
            pf_pct = m["prefill_tok_s"]["pct"]
            if pf_pct is not None and pf_pct >= 2.0:
                row_s = f"{ANSI_BOLD_GREEN}{row_s}{ANSI_RESET}"
            elif pf_pct is not None and pf_pct <= -2.0:
                row_s = f"{ANSI_RED}{row_s}{ANSI_RESET}"
        lines.append(row_s)

    sm = diff["summary_pct_b_vs_a"]
    lines.extend([
        "",
        "#### Summary (Mean Δ% B vs A)",
        f"- 8K-65K C=1 Prefill: `{sm['prefill_8k_65k_c1_pct']}%` | 131K C=1 Prefill: `{sm['prefill_131k_c1_pct']}%`",
        f"- C=1 Decode: `{sm['decode_c1_pct']}%` | C=4 Agg Decode: `{sm['decode_c4_agg_pct']}%` | 131K C=1 Mean ITL: `{sm['itl_131k_c1_pct']}%`",
    ])

    pd = diff.get("profile_layers_diff")
    if isinstance(pd, dict) and pd:
        lines.extend(["", "#### Layer Attribution Bucket Diff (ms, B vs A)"])
        for grp_key, bkts in pd.items():
            lines.extend([
                "",
                f"**{grp_key}**",
                "| Bucket | A (ms) | B (ms) | Delta (ms) | Δ% |",
                "| :--- | ---: | ---: | ---: | ---: |",
            ])
            for bkt, d in bkts.items():
                ps = f"{d['pct']:+.1f}%" if d["pct"] is not None else "n/a"
                lines.append(f"| {bkt} | {d['a']:.3f} | {d['b']:.3f} | {d['delta']:+.3f} | {ps} |")
    return "\n".join(lines)


def render_markdown_report(report: dict[str, Any]) -> str:
    label = report.get("label", "qwen4-10k")
    model = report.get("model", "")
    cold = not report.get("allow_prefix_cache", False)
    lines = [
        f"### Qwen4 10K+ Prefill Benchmark: `{label}` (model=`{model}`, cold_prefill={cold}, max_tokens={report.get('max_tokens', 128)})",
        "",
        "| C | Target Len | Prompt Tok | Gen Tok | TTFT (ms) | Mean ITL (ms) | Chunk ITL (ms) | Prefill (tok/s) | Agg Prefill | Decode (tok/s) | Agg Decode | Cached | OK/C |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for r in report.get("tiers", []):
        lines.append(
            f"| {r.get('concurrency', 1)} | {r['target_len']} | {r['prompt_tokens_mean']:.0f} "
            f"| {r['gen_tokens_mean']:.0f} | {r['ttft_ms']:.2f} | {r['mean_itl_ms']:.2f} "
            f"| {r.get('chunk_itl_ms', r['mean_itl_ms']):.2f} | {r['prefill_tok_s']:.1f} "
            f"| {r.get('agg_prefill_tok_s', r['prefill_tok_s']):.1f} | {r['decode_tok_s']:.2f} "
            f"| {r['agg_decode_tok_s']:.2f} | {r.get('cached_tokens_total', 0)} | {r['ok']}/{r['total']} |"
        )
    spec_snap = report.get("spec_decode_snapshot")
    if isinstance(spec_snap, dict) and int(spec_snap.get("num_draft_tokens", 0) or 0) > 0:
        lines.append("")
        lines.append(
            f"- Spec decode (`{spec_snap.get('method', 'unknown')}`): "
            f"mean_acceptance_length=`{float(spec_snap.get('mean_acceptance_length', 0.0)):.2f}`, "
            f"draft_acceptance_rate=`{float(spec_snap.get('draft_acceptance_rate', 0.0)) * 100.0:.1f}%`, "
            f"drafts=`{spec_snap.get('num_drafts', 0)}`, accepted=`{spec_snap.get('num_accepted_tokens', 0)}`"
        )
    spec_delta = report.get("spec_accounting_delta")
    if isinstance(spec_delta, dict) and spec_delta.get("proposed", 0.0) > 0:
        acc_rate = spec_delta.get("accepted", 0.0) / spec_delta["proposed"] * 100.0
        lines.append(
            f"- Spec accounting delta (`/metrics`): proposed=`{spec_delta.get('proposed', 0):.0f}`, "
            f"accepted=`{spec_delta.get('accepted', 0):.0f}` (`{acc_rate:.1f}%`), "
            f"delivered=`{spec_delta.get('delivered', 0):.0f}`, verified=`{spec_delta.get('verified', 0):.0f}`"
        )
    if report.get("gate") is not None:
        lines.append("")
        lines.append(render_gate_table(report["gate"], ansi=False))
    if report.get("flat_curve_gate") is not None:
        lines.append("")
        lines.append(render_flat_curve_markdown(report["flat_curve_gate"], ansi=False))
    if report.get("mixed_coalesce") is not None:
        lines.append("")
        lines.append(render_mixed_coalesce_markdown(report["mixed_coalesce"]))
    if report.get("profile_layers") is not None:
        lines.append("")
        lines.append(render_profile_markdown(report["profile_layers"]))
    if report.get("ar_route_telemetry") is not None:
        lines.append("")
        lines.append(render_ar_route_markdown(report["ar_route_telemetry"]))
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
    concurrencies = parse_ints_csv(args.concurrencies)
    run_id = args.run_id or datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    if args.warmup > 0:
        for w in range(args.warmup):
            wp = build_prompt_text(64, salt=f"[q4-warmup-{run_id}-{w}] ", seed=args.seed + w)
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
                print(f"[WARN] Warmup {w + 1}/{args.warmup} failed: {wres.get('error')}", file=sys.stderr)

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

    spec_before = fetch_spec_metrics_counters(args.url, api_key, insecure=args.insecure)
    tiers: list[dict[str, Any]] = []

    for conc in concurrencies:
        print(f"[INFO] === Running concurrency C={conc} ===", flush=True)
        for target_len in lengths:
            eff_target = target_len
            if server_max_len is not None and eff_target + args.max_tokens + 32 > server_max_len:
                eff_target = max(64, server_max_len - args.max_tokens - 32)
                print(
                    f"[WARN] Clamping target_len {target_len} -> {eff_target} "
                    f"to fit max_model_len={server_max_len}",
                    file=sys.stderr,
                )

            repeat_results: list[dict[str, Any]] = []
            for rep in range(args.repeats):
                prompts: list[str] = []
                for req_idx in range(conc):
                    if args.allow_prefix_cache:
                        salt = f"[q4-cached-L{target_len}] "
                    else:
                        salt = make_prefix_salt(run_id, target_len, rep, req_idx, conc, args.seed)
                    prompts.append(
                        build_prompt_text(
                            eff_target,
                            salt=salt,
                            tokens_per_word=tpw,
                            overhead_tokens=overhead,
                            seed=(
                                args.seed
                                if args.allow_prefix_cache
                                else (args.seed + req_idx * 17 + rep * 97 + conc * 131)
                            ),
                        )
                    )

                wave_runs: list[dict[str, Any]] = []
                if conc == 1:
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
                    barrier = threading.Barrier(conc)
                    with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as pool:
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
                            for i in range(conc)
                        ]
                        for fut in futs:
                            wave_runs.append(fut.result())
                repeat_results.append(aggregate_tier_results(target_len, conc, wave_runs))

            merged = merge_repeat_tiers(target_len, conc, repeat_results)
            tiers.append(merged)
            print(
                f"[C={conc} LEN={target_len:>6d}] prompt={merged['prompt_tokens_mean']:>7.0f} "
                f"TTFT={merged['ttft_ms']:>8.2f}ms ITL={merged['mean_itl_ms']:>6.2f}ms "
                f"cITL={merged['chunk_itl_ms']:>6.2f}ms Prefill={merged['prefill_tok_s']:>8.1f} tok/s "
                f"Decode={merged['decode_tok_s']:>6.2f} Agg={merged['agg_decode_tok_s']:>7.2f} "
                f"ok={merged['ok']}/{merged['total']}",
                flush=True,
            )

    spec_after = fetch_spec_metrics_counters(args.url, api_key, insecure=args.insecure)
    spec_delta: dict[str, float] | None = None
    if spec_before and spec_after:
        spec_delta = {
            k: round(max(0.0, spec_after.get(k, 0.0) - spec_before.get(k, 0.0)), 1)
            for k in sorted(set(spec_before) | set(spec_after))
        }

    report: dict[str, Any] = {
        "schema": "sm75-rt-qwen4-prefill-10k-v1",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "run_id": run_id,
        "label": args.label,
        "url": args.url,
        "model": model_id,
        "concurrencies": concurrencies,
        "lengths": lengths,
        "max_tokens": args.max_tokens,
        "repeats": args.repeats,
        "allow_prefix_cache": bool(args.allow_prefix_cache),
        "thinking": args.thinking,
        "tokenizer_calibration": {"tokens_per_word": round(tpw, 4), "overhead_tokens": overhead},
        "tiers": tiers,
    }
    snap = fetch_spec_decode_snapshot(args.url, api_key, insecure=args.insecure)
    if snap is not None:
        report["spec_decode_snapshot"] = snap
    if spec_delta is not None:
        report["spec_accounting_delta"] = spec_delta
    return report


def run_self_test() -> int:
    failures: list[str] = []

    def check(cond: bool, msg: str) -> None:
        if not cond:
            failures.append(msg)

    # 1. Exact Qwen4 NVFP4 passing report
    def mk_tier(c: int, ln: int, pf: float, dec: float, agg_d: float, mitl: float, citl: float) -> dict[str, Any]:
        return {
            "target_len": ln,
            "concurrency": c,
            "ok": c,
            "total": c,
            "prompt_tokens_mean": float(ln),
            "gen_tokens_mean": 128.0,
            "cached_tokens_total": 0,
            "ttft_ms": ln / pf * 1000.0,
            "ttft_p95_ms": ln / pf * 1000.0,
            "mean_itl_ms": mitl,
            "chunk_itl_ms": citl,
            "prefill_tok_s": pf,
            "decode_tok_s": dec,
            "agg_prefill_tok_s": pf * (1.0 if c == 1 else 1.2),
            "agg_decode_tok_s": agg_d,
            "agg_e2e_tok_s": agg_d * 0.9,
            "errors": [],
        }

    nvfp4_ok = {
        "label": "qwen4-nvfp4-pass",
        "model": "qwen4-nvfp4",
        "max_tokens": 128,
        "spec_decode_snapshot": {"method": "dflash2", "num_draft_tokens": 700, "num_drafts": 100, "num_accepted_tokens": 420, "mean_acceptance_length": 5.2, "draft_acceptance_rate": 0.6},
        "tiers": [
            mk_tier(1, 512, 5200.0, 114.2, 114.2, 8.75, 19.5),
            mk_tier(1, 8192, 8900.0, 113.8, 113.8, 8.79, 19.8),
            mk_tier(1, 16384, 9200.0, 113.4, 113.4, 8.82, 20.1),
            mk_tier(1, 32768, 9450.0, 113.1, 113.1, 8.84, 20.4),
            mk_tier(1, 65536, 9300.0, 112.9, 112.9, 8.86, 20.8),
            mk_tier(1, 131072, 9100.0, 112.6, 112.6, 8.88, 21.1),
            mk_tier(4, 512, 5100.0, 76.0, 304.0, 13.1, 22.0),
            mk_tier(4, 8192, 7800.0, 75.5, 302.0, 13.2, 22.3),
        ],
    }
    g_ok = evaluate_gates(nvfp4_ok, gate_mode="qwen4-nvfp4")
    check(g_ok["passed"] is True, f"expected NVFP4 pass, got {g_ok}")

    # 2. Regression case: Decode C=1 drops below 112.5, C=4 < 299, DFlash2-7 131K ITL > 21.4
    nvfp4_bad = json.loads(json.dumps(nvfp4_ok))
    nvfp4_bad["tiers"][5]["decode_tok_s"] = 111.9
    nvfp4_bad["tiers"][5]["chunk_itl_ms"] = 22.0
    nvfp4_bad["tiers"][7]["agg_decode_tok_s"] = 297.5
    nvfp4_bad["tiers"][2]["prefill_tok_s"] = 7950.0
    g_bad = evaluate_gates(nvfp4_bad, gate_mode="qwen4-nvfp4")
    check(g_bad["passed"] is False and g_bad["failed_count"] == 4, f"expected 4 failures, got {g_bad}")
    ansi_tbl = render_gate_table(g_bad, ansi=True)
    check(ANSI_BOLD_RED in ansi_tbl and "FAIL" in ansi_tbl, "expected red ANSI diff table on FAIL")

    # 3. FP8 gate check (default 8500 and x16 override 10500)
    fp8_rep = {
        "label": "qwen4-fp8",
        "model": "qwen4-fp8",
        "tiers": [
            mk_tier(1, 8192, 9100.0, 107.5, 107.5, 9.3, 9.3),
            mk_tier(1, 16384, 9600.0, 107.3, 107.3, 9.3, 9.3),
            mk_tier(1, 32768, 9900.0, 107.2, 107.2, 9.3, 9.3),
            mk_tier(1, 65536, 9800.0, 107.1, 107.1, 9.3, 9.3),
        ],
    }
    check(evaluate_gates(fp8_rep, gate_mode="qwen4-fp8")["passed"] is True, "FP8 8500 gate should pass")
    check(
        evaluate_gates(fp8_rep, gate_mode="qwen4-fp8", min_prefill_tok_s=10500.0)["passed"] is False,
        "FP8 x16 10500 override should fail when prefill is 9100-9900",
    )

    # 4. Exact `sm75-rt` SM75_PROFILE_LAYERS=1 log parser
    sample_log = "\n".join([
        "2026-12-25T01:00:00Z INFO sm75_models: [profile-layers] mode=prefill step=1 seqs=1 toks=4096 max_vis=0 total=420.000ms | "
        "embed_ple=10.000ms(2.4%) hc=8.000ms(1.9%) gdn_proj_and_core=62.000ms(14.8%) "
        "qsa_proj_and_indexer=24.000ms(5.7%) qsa_attn_and_dcp=26.000ms(6.2%) "
        "moe_routed=100.000ms(23.8%) moe_shared=20.000ms(4.8%) comm_ar=160.000ms(38.1%) "
        "lm_head_and_sample=10.000ms(2.4%)",
        "2026-12-25T01:00:01Z INFO sm75_models: [profile-layers] mode=decode_graph step=32 seqs=1 toks=1 max_vis=0 total=9.250ms | "
        "ple_ms=0.120 h2d_ms=0.050 graph_gpu_ms=8.850 finalize_ms=0.230 host_ms=0.400 "
        "(set SM75_PROFILE_DISABLE_GRAPH=1 for per-step eager category breakdown)",
    ])
    parsed = parse_profile_layers_log(sample_log)
    check(parsed["total_matched_lines"] == 2, f"expected 2 parsed profile lines, got {parsed}")
    pf = parsed["prefill"]
    check(pf is not None, "prefill profile group missing")
    if pf is not None:
        check(abs(pf["buckets_ms"]["AllReduce"] - 160.0) < 1e-6, "AllReduce bucket mismatch")
        check(abs(pf["buckets_ms"]["MoE"] - 120.0) < 1e-6, "MoE bucket mismatch")
        check(abs(pf["buckets_ms"]["Dense"] - 80.0) < 1e-6, "Dense bucket mismatch")
        check(abs(pf["buckets_ms"]["QSA"] - 50.0) < 1e-6, "QSA bucket mismatch")
        check(abs(pf["buckets_ms"]["PLE"] - 10.0) < 1e-6, "PLE bucket mismatch")
    md = render_markdown_report({**nvfp4_ok, "gate": g_ok, "profile_layers": parsed})
    check("Layer Attribution" in md and "| AllReduce | 160.000 |" in md, "profile markdown missing")

    # 5. `--gate-profile v0220` thresholds (FP8, NVFP4 plain, NVFP4 spec)
    fp8_v0220_ok = {
        "label": "qwen4-fp8-v0220",
        "model": "qwen4-fp8",
        "tiers": [
            mk_tier(1, 8192, 10600.0, 107.2, 107.2, 9.3, 9.3),
            mk_tier(1, 16384, 10700.0, 107.1, 107.1, 9.3, 9.3),
            mk_tier(1, 32768, 10850.0, 107.0, 107.0, 9.3, 9.3),
            mk_tier(1, 65536, 10900.0, 107.0, 107.0, 9.3, 9.3),
            mk_tier(1, 131072, 9850.0, 107.0, 107.0, 9.3, 9.3),
        ],
    }
    check(
        evaluate_gates(fp8_v0220_ok, gate_mode="qwen4-fp8", gate_profile="v0220")["passed"] is True,
        "v0220 FP8 passing fixture failed",
    )
    fp8_v0220_bad = json.loads(json.dumps(fp8_v0220_ok))
    fp8_v0220_bad["tiers"][4]["prefill_tok_s"] = 9700.0
    fp8_v0220_bad["tiers"][3]["decode_tok_s"] = 106.5
    g_fp8_bad = evaluate_gates(fp8_v0220_bad, gate_mode="qwen4-fp8", gate_profile="v0220")
    check(g_fp8_bad["passed"] is False and g_fp8_bad["failed_count"] == 2, f"v0220 FP8 bad mismatch: {g_fp8_bad}")

    nvfp4_plain_v0220 = {
        "label": "qwen4-nvfp4-plain-v0220",
        "model": "qwen4-nvfp4",
        "tiers": [
            mk_tier(1, 8192, 10900.0, 126.0, 126.0, 7.9, 7.9),
            mk_tier(1, 16384, 11100.0, 125.5, 125.5, 7.9, 7.9),
            mk_tier(1, 32768, 11200.0, 125.2, 125.2, 7.9, 7.9),
            mk_tier(1, 65536, 11000.0, 125.0, 125.0, 7.9, 7.9),
            mk_tier(1, 131072, 10100.0, 125.0, 125.0, 8.0, 8.0),
            mk_tier(4, 8192, 10850.0, 91.0, 364.0, 11.0, 11.0),
        ],
    }
    check(
        evaluate_gates(nvfp4_plain_v0220, gate_mode="qwen4-nvfp4", gate_profile="v0220")["passed"] is True,
        "v0220 NVFP4 plain fixture failed",
    )
    nvfp4_plain_bad = json.loads(json.dumps(nvfp4_plain_v0220))
    nvfp4_plain_bad["tiers"][5]["agg_decode_tok_s"] = 355.0
    check(
        evaluate_gates(nvfp4_plain_bad, gate_mode="qwen4-nvfp4", gate_profile="v0220")["passed"] is False,
        "v0220 NVFP4 plain C=4 < 360 must fail",
    )

    nvfp4_spec_v0220 = {
        "label": "qwen4-nvfp4-spec-v0220",
        "model": "qwen4-nvfp4",
        "spec_decode_snapshot": {"method": "mtp3", "num_draft_tokens": 300, "num_drafts": 100, "num_accepted_tokens": 220},
        "tiers": [
            mk_tier(1, 8192, 11000.0, 255.0, 255.0, 3.9, 15.0),
            mk_tier(1, 16384, 11100.0, 254.0, 254.0, 3.9, 15.2),
            mk_tier(1, 32768, 11200.0, 252.0, 252.0, 4.0, 16.0),
            mk_tier(1, 65536, 11100.0, 251.0, 251.0, 4.0, 17.5),
            mk_tier(1, 131072, 10050.0, 250.0, 250.0, 4.0, 19.2),
            mk_tier(4, 8192, 10900.0, 102.0, 408.0, 9.8, 19.0),
        ],
    }
    check(
        evaluate_gates(nvfp4_spec_v0220, gate_mode="qwen4-nvfp4-spec", gate_profile="v0220")["passed"] is True,
        "v0220 NVFP4 spec fixture failed",
    )
    check(
        evaluate_gates(nvfp4_spec_v0220, gate_mode="qwen4-nvfp4", gate_profile="v0220")["passed"] is True,
        "v0220 auto-detected MTP3 spec under qwen4-nvfp4 failed",
    )
    nvfp4_spec_bad = json.loads(json.dumps(nvfp4_spec_v0220))
    nvfp4_spec_bad["tiers"][4]["chunk_itl_ms"] = 19.9
    nvfp4_spec_bad["tiers"][5]["agg_decode_tok_s"] = 395.0
    g_spec_bad = evaluate_gates(nvfp4_spec_bad, gate_mode="qwen4-nvfp4-spec", gate_profile="v0220")
    check(g_spec_bad["passed"] is False and g_spec_bad["failed_count"] == 2, f"v0220 spec bad mismatch: {g_spec_bad}")

    # 6. `--ab-report` diff helper + profile bucket diff
    rep_a = {**fp8_v0220_ok, "label": "2MB-Full-AR", "profile_layers": parsed}
    rep_b = json.loads(json.dumps(rep_a))
    rep_b["label"] = "Coarse-SP4-HC"
    rep_b["tiers"][0]["prefill_tok_s"] = 11660.0
    rep_b["profile_layers"]["prefill"]["buckets_ms"]["AllReduce"] = 120.0
    ab = compute_ab_diff(rep_a, rep_b)
    ab_md = render_ab_diff_report(ab, ansi=False)
    check(ab["tiers"][0]["metrics"]["prefill_tok_s"]["delta"] == 1060.0, f"ab delta mismatch: {ab['tiers'][0]}")
    check("AllReduce | 160.000 | 120.000 | -40.000" in ab_md, "ab profile diff table missing")

    # 7. `--mixed-coalesce-test` offline mock SSE server check
    class _MockCoalesceHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        def log_message(self, format: str, *args: Any) -> None:
            return
        def do_POST(self) -> None:
            clen = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(clen).decode("utf-8"))
            max_tok = int(req.get("max_tokens", 8))
            n_emit = min(max_tok, 8)
            ptoks = max(64, int(round(len(str(req["messages"][0]["content"]).split()) * 1.32)))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()
            for i in range(n_emit):
                chunk = {"choices": [{"index": 0, "delta": {"content": f"t{i} "}}]}
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                self.wfile.flush()
                time.sleep(0.01)
            fin = {
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": ptoks, "completion_tokens": n_emit},
            }
            self.wfile.write(f"data: {json.dumps(fin)}\n\ndata: [DONE]\n\n".encode("utf-8"))
            self.wfile.flush()

    msrv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockCoalesceHandler)
    mport = msrv.server_address[1]
    mt = threading.Thread(target=msrv.serve_forever, daemon=True)
    mt.start()
    try:
        mc = run_mixed_coalesce_test(
            base_url=f"http://127.0.0.1:{mport}",
            api_key=None,
            model="mock-qwen4",
            decode_streams=4,
            decode_prompt_len=64,
            decode_max_tokens=8,
            prefill_count=4,
            prefill_prompt_len=512,
            prefill_max_tokens=4,
            stagger_ms=15.0,
            prewarm_ms=10.0,
            timeout=15.0,
        )
        check(mc["passed"] is True and mc["prefill_ok"] == 4 and mc["decode_ok"] == 4, f"coalesce mock failed: {mc}")
        mc_md = render_mixed_coalesce_markdown(mc)
        check("Mixed Packed Prefill Coalescing" in mc_md, "coalesce markdown missing")
    finally:
        msrv.shutdown()
        msrv.server_close()
        mt.join(timeout=2.0)

    # 8. `--ar-route-ab` P2P/AR route & clock telemetry check
    route_log = "\n".join([
        "INFO sm75_models: prefill_ar_route=pcie_ring cap_toks=12288 step=1",
        "INFO sm75_models: prefill_ar_route=p2p_direct cap_toks=12288 step=2",
        "INFO sm75_models: prefill_ar_route=p2p_direct cap_toks=6144 step=3",
    ])
    tel_a = collect_ar_route_telemetry(
        ar_route_ab=True,
        clock_profile="stock-6300",
        probe_clocks=False,
        profile_text=route_log,
        env={"SM75_PREFILL_AR_ROUTE": "pcie_ring"},
    )
    tel_b = collect_ar_route_telemetry(
        ar_route_ab=True,
        clock_profile="stock-6300",
        probe_clocks=False,
        profile_text="INFO sm75_models: prefill_ar_route=p2p_direct cap_toks=12288 step=1",
        env={"SM75_PREFILL_AR_ROUTE": "p2p_direct"},
    )
    check(tel_a["SM75_PREFILL_AR_ROUTE"] == "pcie_ring", f"unexpected SM75_PREFILL_AR_ROUTE: {tel_a}")
    check(tel_a["prefill_ar_route"] == "p2p_direct" and tel_a["route_counts"]["p2p_direct"] == 2, f"route parse mismatch: {tel_a}")
    check(tel_a["cap_toks_seen"] == [6144, 12288], f"cap_toks_seen mismatch: {tel_a}")
    check(tel_a["clock_profile"] == "stock-6300", f"clock_profile mismatch: {tel_a}")
    ab_rt = compute_ab_diff({**rep_a, "ar_route_telemetry": tel_a}, {**rep_b, "ar_route_telemetry": tel_b})
    ab_rt_md = render_ab_diff_report(ab_rt, ansi=False)
    check("SM75_PREFILL_AR_ROUTE=pcie_ring" in ab_rt_md and "stock-6300" in ab_rt_md, "AR route A/B markdown missing")
    md_rt = render_markdown_report({**nvfp4_ok, "ar_route_telemetry": tel_a})
    check("P2P / AR Route Telemetry" in md_rt and "cap_toks" in md_rt, "AR route markdown section missing")

    # 9. C-405 `--flat-curve-gate` & SSD zero-TTFT-tax gate (PASS + FAIL + CLI offline round-trip)
    import tempfile

    fc_pass_tiers = [
        mk_tier(1, 2048, 7800.0, 112.0, 112.0, 8.9, 8.9),
        mk_tier(1, 4096, 7650.0, 112.0, 112.0, 8.9, 8.9),
        mk_tier(1, 8192, 7900.0, 112.0, 112.0, 8.9, 8.9),
        mk_tier(1, 16384, 8050.0, 112.0, 112.0, 8.9, 8.9),
        mk_tier(1, 32768, 8200.0, 112.0, 112.0, 8.9, 8.9),
        mk_tier(1, 65536, 8100.0, 112.0, 112.0, 8.9, 8.9),
        mk_tier(1, 131072, 7850.0, 112.0, 112.0, 8.9, 8.9),
    ]
    fc_off_rep = {"label": "ssd-off", "tiers": json.loads(json.dumps(fc_pass_tiers))}
    fc_on_pass = {"label": "ssd-on-flat", "tiers": json.loads(json.dumps(fc_pass_tiers))}
    for row in fc_on_pass["tiers"]:
        if int(row["target_len"]) >= 4096:
            row["ttft_ms"] = round(float(row["ttft_ms"]) * 1.008, 2)
    fc_g_pass = evaluate_flat_curve_gate(
        fc_on_pass,
        min_4k_ratio=0.95,
        min_4k_tok_s=7400.0,
        min_steady_tok_s=7500.0,
        ssd_off_report=fc_off_rep,
        max_ssd_ttft_delta_pct=2.0,
    )
    check(fc_g_pass["passed"] is True and fc_g_pass["failed_count"] == 0, f"flat-curve PASS fixture failed: {fc_g_pass}")
    check(
        fc_g_pass["ssd_ttft_max_delta_pct"] is not None and fc_g_pass["ssd_ttft_max_delta_pct"] <= 0.85,
        f"expected ~0.8% SSD delta, got {fc_g_pass['ssd_ttft_max_delta_pct']}",
    )
    fc_md_pass = render_markdown_report({**fc_on_pass, "flat_curve_gate": fc_g_pass})
    check(
        "Flat-Curve & SSD TTFT Delta Gate" in fc_md_pass and "SSD-ON vs SSD-OFF" in fc_md_pass,
        "flat-curve markdown section missing",
    )

    # FAIL case: 4K cliff (7938 -> 4308), 8K steady dip (7100), and +16% SSD TTFT delta
    fc_fail_base = [
        mk_tier(1, 2048, 7938.0, 112.0, 112.0, 8.9, 8.9),
        mk_tier(1, 4096, 4308.0, 112.0, 112.0, 8.9, 8.9),
        mk_tier(1, 8192, 7100.0, 112.0, 112.0, 8.9, 8.9),
        mk_tier(1, 16384, 7900.0, 112.0, 112.0, 8.9, 8.9),
        mk_tier(1, 32768, 8000.0, 112.0, 112.0, 8.9, 8.9),
        mk_tier(1, 65536, 7950.0, 112.0, 112.0, 8.9, 8.9),
        mk_tier(1, 131072, 7800.0, 112.0, 112.0, 8.9, 8.9),
    ]
    fc_on_fail = {"label": "ssd-on-cliff", "tiers": json.loads(json.dumps(fc_fail_base))}
    fc_off_fail = {"label": "ssd-off-ref", "tiers": json.loads(json.dumps(fc_fail_base))}
    for row in fc_on_fail["tiers"]:
        if int(row["target_len"]) >= 4096:
            row["ttft_ms"] = round(float(row["ttft_ms"]) * 1.16, 2)
    fc_g_fail = evaluate_flat_curve_gate(
        fc_on_fail,
        min_4k_ratio=0.95,
        min_4k_tok_s=7400.0,
        min_steady_tok_s=7500.0,
        ssd_off_report=fc_off_fail,
        max_ssd_ttft_delta_pct=2.0,
    )
    check(
        fc_g_fail["passed"] is False and fc_g_fail["failed_count"] == 9,
        f"expected 9 failures (4K ratio, 4K floor, 8K steady, 6x SSD +16%), got {fc_g_fail}",
    )
    fc_ansi_fail = render_flat_curve_markdown(fc_g_fail, ansi=True)
    check(ANSI_BOLD_RED in fc_ansi_fail and "+16.00%" in fc_ansi_fail, "flat-curve FAIL ANSI table missing")

    with tempfile.TemporaryDirectory() as td:
        import contextlib
        import io

        p_on_ok = Path(td) / "on_ok.json"
        p_off_ok = Path(td) / "off_ok.json"
        p_on_bad = Path(td) / "on_bad.json"
        p_off_bad = Path(td) / "off_bad.json"
        p_on_ok.write_text(json.dumps(fc_on_pass), encoding="utf-8")
        p_off_ok.write_text(json.dumps(fc_off_rep), encoding="utf-8")
        p_on_bad.write_text(json.dumps(fc_on_fail), encoding="utf-8")
        p_off_bad.write_text(json.dumps(fc_off_fail), encoding="utf-8")
        buf_ok = io.StringIO()
        buf_bad = io.StringIO()
        with contextlib.redirect_stdout(buf_ok):
            rc_ok = main(["--offline-json", str(p_on_ok), "--flat-curve-gate", "--ssd-off-json", str(p_off_ok), "--no-color"])
        with contextlib.redirect_stdout(buf_bad):
            rc_bad = main(["--offline-json", str(p_on_bad), "--flat-curve-gate", "--ssd-off-json", str(p_off_bad), "--no-color"])
        check(rc_ok == 0 and "**[PASS]**" in buf_ok.getvalue(), f"expected CLI flat-curve PASS exit 0, got {rc_ok}")
        check(rc_bad == 1 and "**[FAIL]**" in buf_bad.getvalue(), f"expected CLI flat-curve FAIL exit 1, got {rc_bad}")

    if failures:
        for f in failures:
            print(f"[SELF-TEST FAIL] {f}", file=sys.stderr)
        return 1
    print("[SELF-TEST PASS] bench_qwen4_prefill_10k.py: v0210/v0220 gates, flat-curve & SSD TTFT delta gates, ANSI red diff, spec ITL, A/B diff, AR-route/clock telemetry, coalescing, profile parser OK.")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Track I Qwen4 10K+ lossless Prefill & Decode strict zero-regression benchmark."
    )
    p.add_argument("--url", default="http://127.0.0.1:8000", help="OpenAI-compatible server base URL.")
    p.add_argument("--api-key", default=None, help="Bearer token (falls back to $VLLM_API_KEY).")
    p.add_argument("--model", default=None, help="Model ID (auto-discovered from /v1/models if omitted).")
    p.add_argument("--label", default="qwen4-v0210", help="Label stored in JSON/Markdown reports.")
    p.add_argument(
        "--lengths",
        default=",".join(str(x) for x in DEFAULT_LENGTHS),
        help="Comma-separated prompt token lengths (default: 512..131072; supports K/M suffixes).",
    )
    p.add_argument(
        "--concurrencies",
        default="1,4",
        help="Comma-separated concurrency waves to sweep (default: 1,4).",
    )
    p.add_argument("--max-tokens", type=int, default=128, help="Generated tokens per request (default: 128).")
    p.add_argument("--repeats", type=int, default=1, help="Repeated waves per (C, length) tier (median reported).")
    p.add_argument("--warmup", type=int, default=1, help="Warmup streaming requests before sweep (default: 1).")
    p.add_argument("--timeout", type=float, default=300.0, help="Per-request HTTP/SSE timeout in seconds.")
    p.add_argument("--seed", type=int, default=42, help="Deterministic salt/request seed.")
    p.add_argument("--run-id", default=None, help="Unique run identifier for per-request cold-prefill salt.")
    p.add_argument("--allow-prefix-cache", action="store_true", help="Disable prefix salt to test cache hits.")
    p.add_argument("--thinking", choices=("default", "on", "off"), default="default", help="enable_thinking override.")
    p.add_argument("--ignore-eos", action="store_true", help="Send ignore_eos=true.")
    p.add_argument("--no-calibrate", dest="calibrate", action="store_false", default=True, help="Skip tokenizer calibration.")
    p.add_argument("--insecure", action="store_true", help="Skip TLS cert verification for https:// URLs.")
    p.add_argument(
        "--gate-mode",
        choices=("none", "qwen4-fp8", "qwen4-nvfp4", "qwen4-nvfp4-spec"),
        default="none",
        help="Hard acceptance gate mode: qwen4-fp8, qwen4-nvfp4, or qwen4-nvfp4-spec.",
    )
    p.add_argument(
        "--gate-profile",
        choices=("default", "v0210", "v0220"),
        default="v0210",
        help="Gate threshold profile: v0210/default (legacy) or v0220 (lossless FP16+FP32 Gate 3 targets).",
    )
    p.add_argument(
        "--min-prefill-tok-s",
        type=float,
        default=None,
        help="Override 8K-65K prefill gate threshold (e.g. 10500 for full x16, 14000 for 8xT10 C=4).",
    )
    p.add_argument(
        "--min-prefill-131k-tok-s",
        type=float,
        default=None,
        help="Override 131K prefill gate threshold (v0220 defaults: fp8=9800, nvfp4=10000).",
    )
    p.add_argument(
        "--prefill-gate-concurrency",
        type=int,
        default=1,
        help="Concurrency tier checked by the prefill gate (default: 1; use 4 for 8xT10 TP8+EP4+DCP4).",
    )
    p.add_argument(
        "--prefill-gate-lengths",
        default="8192,16384,32768,65536",
        help="Comma-separated lengths enforced by the prefill gate (default: 8K-65K).",
    )
    p.add_argument("--prefill-use-agg", action="store_true", help="Check agg_prefill_tok_s instead of per-request mean.")
    p.add_argument("--min-decode-c1", type=float, default=None, help="Override C=1 decode zero-regression floor (tok/s).")
    p.add_argument("--min-decode-c4-agg", type=float, default=None, help="Override C=4 agg decode zero-regression floor (tok/s).")
    p.add_argument(
        "--decode-gate-stat",
        choices=("min", "median"),
        default="min",
        help="Statistic across decode lengths for zero-regression check (default: min).",
    )
    p.add_argument(
        "--decode-gate-lengths",
        default=None,
        help="Optional CSV subset of lengths to check for decode gate (default: all measured lengths).",
    )
    p.add_argument(
        "--spec-mode",
        choices=("auto", "off", "dflash2", "mtp3"),
        default="auto",
        help="Whether DFlash2-7/MTP3 spec & 131K ITL gates apply (default: auto-detect via /monitor/spec_decode).",
    )
    p.add_argument("--check-dflash-itl", action="store_true", help="Force-enforce spec 131K ITL ceiling check.")
    p.add_argument("--max-dflash-131k-itl-ms", type=float, default=None, help="Override spec 131K ITL ceiling (ms).")
    p.add_argument(
        "--itl-metric",
        choices=("auto", "chunk", "mean"),
        default="auto",
        help="ITL metric used for DFlash2-7 131K check (auto picks chunk_itl_ms for multi-token rounds).",
    )
    p.add_argument("--allow-missing-tiers", action="store_true", help="Treat missing gate tiers as SKIP instead of FAIL.")
    p.add_argument(
        "--flat-curve-gate",
        action="store_true",
        help="Enforce C-405 flat-curve prefill gate (4K vs 2K zero cliff, 8K..131K steady floor, optional SSD TTFT delta).",
    )
    p.add_argument(
        "--ssd-off-json",
        type=Path,
        default=None,
        help="Optional SSD-OFF baseline JSON report for 4K..131K TTFT overhead check (<= --max-ssd-ttft-delta-pct).",
    )
    p.add_argument("--min-4k-ratio", type=float, default=0.95, help="Min prefill(4096)/prefill(2048) ratio (default: 0.95).")
    p.add_argument("--min-4k-tok-s", type=float, default=7400.0, help="Min 4K prefill throughput floor in tok/s (default: 7400).")
    p.add_argument("--min-steady-tok-s", type=float, default=7500.0, help="Min 8K..131K steady-state prefill floor in tok/s (default: 7500).")
    p.add_argument("--max-ssd-ttft-delta-pct", type=float, default=2.0, help="Max SSD-ON vs SSD-OFF TTFT overhead %% across 4K..131K (default: 2.0).")
    p.add_argument(
        "--mixed-coalesce-test",
        action="store_true",
        help="Run pr/08 mixed packed prefill coalescing test (4 active decode + 4 staggered 2048-tok prefills).",
    )
    p.add_argument("--coalesce-decode-streams", type=int, default=4, help="Active decode streams for --mixed-coalesce-test.")
    p.add_argument("--coalesce-decode-max-tokens", type=int, default=192, help="Max tokens per decode stream in coalesce test.")
    p.add_argument("--coalesce-prefill-count", type=int, default=4, help="Staggered fresh prefill count in coalesce test.")
    p.add_argument("--coalesce-prompt-len", type=int, default=2048, help="Fresh prefill prompt length in coalesce test.")
    p.add_argument("--coalesce-stagger-ms", type=float, default=20.0, help="Stagger spacing (ms, 15-25ms typical).")
    p.add_argument("--coalesce-prewarm-ms", type=float, default=80.0, help="Decode warm-in delay before prefill burst (ms).")
    p.add_argument("--coalesce-baseline-json", type=Path, default=None, help="Optional uncoalesced baseline JSON for diff.")
    p.add_argument(
        "--ab-report",
        nargs=2,
        type=Path,
        metavar=("JSON_A", "JSON_B"),
        default=None,
        help="Diff two saved JSON reports (e.g. 2-MB Full AR vs Coarse SP4-HC, or MoE FP32 vs FP16-Prescaled).",
    )
    p.add_argument("--profile-log", type=Path, default=None, help="Path to container log containing SM75_PROFILE_LAYERS=1 lines.")
    p.add_argument("--docker-container", default=None, help="Optional Docker container name to inspect via `docker logs`.")
    p.add_argument("--profile-tail", type=int, default=2000, help="Lines to read from --docker-container (default: 2000).")
    p.add_argument(
        "--ar-route-ab",
        action="store_true",
        help="Enable P2P/AR route A/B telemetry capture (SM75_PREFILL_AR_ROUTE, prefill_ar_route, cap_toks, GPU clocks).",
    )
    p.add_argument("--ar-route", default=None, help="Explicit SM75_PREFILL_AR_ROUTE label override for reports.")
    p.add_argument("--clock-profile", default=None, help="Optional clock profile label for reports (e.g. stock-6300).")
    p.add_argument("--probe-clocks", action="store_true", help="Probe live GPU SM/mem clocks via nvidia-smi.")
    p.add_argument("--offline-json", type=Path, default=None, help="Re-evaluate gates & render reports from saved JSON.")
    p.add_argument("--json-out", type=Path, default=None, help="Output JSON report path.")
    p.add_argument("--md-out", type=Path, default=None, help="Output clean Markdown summary report path.")
    p.add_argument("--no-color", action="store_true", help="Disable ANSI color highlighting on stdout gate table.")
    p.add_argument("--self-test", action="store_true", help="Run offline self-test and exit.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        return run_self_test()

    if args.ab_report is not None:
        path_a, path_b = args.ab_report
        rep_a = json.loads(path_a.read_text(encoding="utf-8"))
        rep_b = json.loads(path_b.read_text(encoding="utf-8"))
        diff = compute_ab_diff(rep_a, rep_b)
        ab_md = render_ab_diff_report(diff, ansi=not args.no_color)
        print(ab_md)
        if args.json_out is not None:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(
                json.dumps(diff, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
            )
            print(f"\n[INFO] Wrote A/B diff JSON: {args.json_out}")
        if args.md_out is not None:
            args.md_out.parent.mkdir(parents=True, exist_ok=True)
            args.md_out.write_text(
                render_ab_diff_report(diff, ansi=False) + "\n", encoding="utf-8", newline="\n"
            )
            print(f"[INFO] Wrote A/B diff Markdown: {args.md_out}")
        return 0

    if args.max_tokens < 1:
        print("ERROR: --max-tokens must be >= 1", file=sys.stderr)
        return 2

    if args.ssd_off_json is not None and not args.ssd_off_json.exists():
        print(f"ERROR: --ssd-off-json not found: {args.ssd_off_json}", file=sys.stderr)
        return 2

    if args.offline_json is not None:
        report = json.loads(args.offline_json.read_text(encoding="utf-8"))
    else:
        report = run_benchmark(args)

    if args.mixed_coalesce_test and args.offline_json is None:
        api_key = args.api_key or os.environ.get("VLLM_API_KEY") or None
        mc = run_mixed_coalesce_test(
            base_url=args.url,
            api_key=api_key,
            model=str(report.get("model") or args.model or ""),
            decode_streams=args.coalesce_decode_streams,
            decode_max_tokens=args.coalesce_decode_max_tokens,
            prefill_count=args.coalesce_prefill_count,
            prefill_prompt_len=args.coalesce_prompt_len,
            stagger_ms=args.coalesce_stagger_ms,
            prewarm_ms=args.coalesce_prewarm_ms,
            thinking_mode=args.thinking,
            ignore_eos=True,
            timeout=args.timeout,
            seed=args.seed,
            run_id=str(report.get("run_id") or "coalesce"),
            insecure=args.insecure,
            baseline_json=args.coalesce_baseline_json,
        )
        report["mixed_coalesce"] = mc

    profile_text = load_profile_log_text(args.profile_log, args.docker_container, args.profile_tail)
    if profile_text is not None:
        report["profile_layers"] = parse_profile_layers_log(profile_text)

    if (
        args.ar_route_ab
        or args.ar_route
        or args.clock_profile
        or args.probe_clocks
        or os.environ.get("SM75_PREFILL_AR_ROUTE")
        or (profile_text is not None and ("prefill_ar_route=" in profile_text or "cap_toks=" in profile_text))
    ):
        report["ar_route_telemetry"] = collect_ar_route_telemetry(
            ar_route_ab=args.ar_route_ab,
            ar_route_override=args.ar_route,
            clock_profile=args.clock_profile,
            probe_clocks=args.probe_clocks,
            profile_text=profile_text,
        )

    exit_code = 0
    for tier in report.get("tiers", []):
        if tier.get("ok", 0) < tier.get("total", 0) or tier.get("ok", 0) == 0:
            exit_code = 1
    if isinstance(report.get("mixed_coalesce"), dict) and not report["mixed_coalesce"].get("passed", True):
        exit_code = 1

    print()
    print(render_markdown_report({k: v for k, v in report.items() if k not in ("gate", "flat_curve_gate")}))

    if args.gate_mode != "none":
        pf_lens = tuple(parse_lengths_csv(args.prefill_gate_lengths))
        dec_lens = tuple(parse_lengths_csv(args.decode_gate_lengths)) if args.decode_gate_lengths else None
        gate = evaluate_gates(
            report,
            gate_mode=args.gate_mode,
            gate_profile=args.gate_profile,
            min_prefill_tok_s=args.min_prefill_tok_s,
            min_prefill_131k_tok_s=args.min_prefill_131k_tok_s,
            prefill_gate_concurrency=args.prefill_gate_concurrency,
            prefill_gate_lengths=pf_lens,
            prefill_use_agg=args.prefill_use_agg,
            min_decode_c1=args.min_decode_c1,
            min_decode_c4_agg=args.min_decode_c4_agg,
            decode_gate_stat=args.decode_gate_stat,
            decode_gate_lengths=dec_lens,
            check_dflash_itl=args.check_dflash_itl,
            max_dflash_131k_itl_ms=args.max_dflash_131k_itl_ms,
            itl_metric=args.itl_metric,
            spec_mode=args.spec_mode,
            allow_missing_tiers=args.allow_missing_tiers,
        )
        report["gate"] = gate
        print()
        print(render_gate_table(gate, ansi=not args.no_color))
        if not gate["passed"]:
            exit_code = 1

    if args.flat_curve_gate or args.ssd_off_json is not None:
        ssd_off_report = (
            json.loads(args.ssd_off_json.read_text(encoding="utf-8"))
            if args.ssd_off_json is not None
            else None
        )
        flat_gate = evaluate_flat_curve_gate(
            report,
            min_4k_ratio=args.min_4k_ratio,
            min_4k_tok_s=args.min_4k_tok_s,
            min_steady_tok_s=args.min_steady_tok_s,
            ssd_off_report=ssd_off_report,
            max_ssd_ttft_delta_pct=args.max_ssd_ttft_delta_pct,
            concurrency=args.prefill_gate_concurrency,
            allow_missing_tiers=args.allow_missing_tiers,
        )
        report["flat_curve_gate"] = flat_gate
        print()
        print(render_flat_curve_markdown(flat_gate, ansi=not args.no_color))
        if not flat_gate["passed"]:
            exit_code = 1

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
        )
        print(f"\n[INFO] Wrote JSON report: {args.json_out}")

    if args.md_out is not None:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(
            render_markdown_report(report) + "\n", encoding="utf-8", newline="\n"
        )
        print(f"[INFO] Wrote Markdown summary: {args.md_out}")

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
