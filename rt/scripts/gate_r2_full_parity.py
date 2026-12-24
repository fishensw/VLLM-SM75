#!/usr/bin/env python3
"""VLLM-SM75-RT Wave R2 Gate 3 Full Parity & Feature Acceptance Suite.

Pure Python 3 stdlib (zero external pip dependencies). Pure LF, RFC-8259 JSON output.

Covers all 5 Wave R2 Gate 3 acceptance checks:
  1. `prefix`:     64K repeated prefix TTFT < 0.5s & cached_tokens > 0.
  2. `cpu-kv`:     16 GiB CPU KV pressure eviction & re-hit verifying
                   gpu_to_cpu_bytes_delta > 0 AND cpu_to_gpu_bytes_delta > 0.
  3. `model`:      4 models (Qwen4-NVFP4, Qwen4-FP8, Qwen3.8-27B-FP8, Qwen3.8-27B-NVFP4)
                   + DSpark-7 / MTP3 correctness, throughput & spec decode stats.
  4. `multimodal`: Deterministic PNG base64 generation (1 image, 8 images cold + warm
                   prefix hit, and 9-image HTTP 400 negative test).
  5. `topology`:   `--check-config` 8-GPU TP8+DCP4 & DP=2x(TP4+EP4+DCP2) validation
                   plus invalid-EP negative check (zero physical GPUs required).

Usage:
  python3 rt/scripts/gate_r2_full_parity.py --suite all --url http://127.0.0.1:8000 \\
      --sm75-rt-bin ./rt/target/release/sm75-rt --json-out gate_r2.json
  python3 rt/scripts/gate_r2_full_parity.py --suite prefix --url http://127.0.0.1:8000
  python3 rt/scripts/gate_r2_full_parity.py --self-test
"""
from __future__ import annotations

import argparse
import base64
import datetime
import http.client
import json
import math
import re
import ssl
import struct
import subprocess
import sys
import time
import urllib.parse
import zlib
from pathlib import Path
from typing import Any

FOUR_MODEL_MATRIX: tuple[dict[str, str], ...] = (
    {"label": "Qwen4-NVFP4", "arch": "qwen4", "quant": "nvfp4"},
    {"label": "Qwen4-FP8", "arch": "qwen4", "quant": "fp8"},
    {"label": "Qwen3.8-27B-FP8", "arch": "qwen38", "quant": "fp8"},
    {"label": "Qwen3.8-27B-NVFP4", "arch": "qwen38", "quant": "nvfp4"},
)

ARCHIVE_SENTENCES: tuple[str, ...] = (
    "Distributed Turing inference schedules chunked prefill batches alongside CUDA graph decode steps without stalling active sequences.",
    "Decoupled KV pools separate main attention pages from unpadded FP16 sparse indexer keys and GDN recurrent state slots.",
    "Direct peer-to-peer reductions avoid NCCL graph capture barriers while preserving cross-root-complex bandwidth during large prefills.",
    "Radix prefix caching keys immutable token blocks and multimodal SHA-256 digests to reuse both text and image KV pages.",
    "Tier-2 pinned host RAM offload streams evicted GPU KV pages asynchronously without touching tmpfs or shared memory.",
    "Mixed-precision loading verifies per-tensor SQNR before enabling INT8 Group128 projections and preserves FP16 fallback paths.",
    "Speculative verification evaluates draft blocks in parallel and rolls back GDN and PLE ring slots deterministically on mismatch.",
    "Dynamic smart resize maps arbitrary input photos to factor-32 grids matching 2x2 spatial-merge ViT patch token counts.",
)

METRIC_LINE_RE = re.compile(
    r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{([^}]*)\})?\s+([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)$"
)


def _join_path(base_path: str, suffix: str) -> str:
    b = base_path.rstrip("/")
    s = suffix if suffix.startswith("/") else "/" + suffix
    return b + s


def _open_conn(
    base_url: str,
    timeout: float,
    insecure: bool,
) -> tuple[http.client.HTTPConnection, str]:
    parsed = urllib.parse.urlparse(base_url)
    host = parsed.hostname
    if not host:
        raise ValueError(f"invalid URL: {base_url!r}")
    if parsed.scheme == "https":
        ctx = ssl._create_unverified_context() if insecure else ssl.create_default_context()
        conn: http.client.HTTPConnection = http.client.HTTPSConnection(
            host, parsed.port or 443, timeout=timeout, context=ctx
        )
    elif parsed.scheme == "http":
        conn = http.client.HTTPConnection(host, parsed.port or 80, timeout=timeout)
    else:
        raise ValueError(f"unsupported URL scheme: {parsed.scheme!r}")
    return conn, parsed.path


def _http_request(
    base_url: str,
    endpoint_suffix: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    api_key: str | None = None,
    timeout: float = 180.0,
    insecure: bool = False,
) -> tuple[int, str]:
    conn, base_path = _open_conn(base_url, timeout, insecure)
    path = _join_path(base_path, endpoint_suffix)
    headers = {"Accept": "*/*", "Connection": "close"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    body_bytes: bytes | None = None
    if payload is not None:
        body_bytes = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
    try:
        conn.request(method, path, body=body_bytes, headers=headers)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", errors="replace")
        return resp.status, raw
    finally:
        conn.close()


def _http_json(
    base_url: str,
    endpoint_suffix: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    api_key: str | None = None,
    timeout: float = 180.0,
    insecure: bool = False,
) -> tuple[int, Any, str]:
    status, raw = _http_request(
        base_url,
        endpoint_suffix,
        method=method,
        payload=payload,
        api_key=api_key,
        timeout=timeout,
        insecure=insecure,
    )
    try:
        parsed = json.loads(raw) if raw.strip() else None
    except json.JSONDecodeError:
        parsed = None
    return status, parsed, raw


def _http_sse_chat(
    base_url: str,
    payload: dict[str, Any],
    *,
    api_key: str | None = None,
    timeout: float = 300.0,
    insecure: bool = False,
) -> dict[str, Any]:
    """Send streaming `/v1/chat/completions` and measure exact TTFT + decode throughput + usage."""
    stream_payload = dict(payload)
    stream_payload["stream"] = True
    stream_payload["stream_options"] = {"include_usage": True}

    conn, base_path = _open_conn(base_url, timeout, insecure)
    path = _join_path(base_path, "/v1/chat/completions")
    headers = {
        "Accept": "text/event-stream",
        "Content-Type": "application/json",
        "Connection": "close",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    body_bytes = json.dumps(stream_payload, ensure_ascii=False, allow_nan=False).encode("utf-8")

    t0 = time.perf_counter()
    first_token_at: float | None = None
    last_token_at: float | None = None
    text_parts: list[str] = []
    reasoning_parts: list[str] = []
    usage: dict[str, Any] = {}
    chunk_count = 0
    raw_err = ""
    status = 0

    try:
        conn.request("POST", path, body=body_bytes, headers=headers)
        resp = conn.getresponse()
        status = resp.status
        if status != 200:
            raw_err = resp.read().decode("utf-8", errors="replace")
        else:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if not data or data == "[DONE]":
                    if data == "[DONE]":
                        break
                    continue
                try:
                    obj = json.loads(data)
                except json.JSONDecodeError:
                    continue
                if isinstance(obj.get("usage"), dict):
                    usage = obj["usage"]
                choices = obj.get("choices") or []
                if choices and isinstance(choices[0], dict):
                    delta = choices[0].get("delta") or {}
                    c = delta.get("content")
                    r = delta.get("reasoning_content")
                    if c or r:
                        now = time.perf_counter()
                        if first_token_at is None:
                            first_token_at = now
                        last_token_at = now
                        chunk_count += 1
                        if c:
                            text_parts.append(str(c))
                        if r:
                            reasoning_parts.append(str(r))
    finally:
        conn.close()

    total_s = max(1e-6, time.perf_counter() - t0)
    ttft_s = (first_token_at - t0) if first_token_at is not None else total_s
    decode_s = (
        max(1e-6, last_token_at - first_token_at)
        if (first_token_at is not None and last_token_at is not None and last_token_at > first_token_at)
        else total_s
    )
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    completion_tokens = int(usage.get("completion_tokens") or 0)
    details = usage.get("prompt_tokens_details") or {}
    cached_tokens = int(details.get("cached_tokens") or 0) if isinstance(details, dict) else 0
    decode_tok_s = (
        (max(0, completion_tokens - 1) / decode_s)
        if completion_tokens > 1
        else (completion_tokens / total_s)
    )

    return {
        "status": status,
        "error": raw_err[:300] if status != 200 else None,
        "ttft_s": round(ttft_s, 6),
        "total_s": round(total_s, 6),
        "decode_tok_s": round(decode_tok_s, 3),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "cached_tokens": cached_tokens,
        "chunk_count": chunk_count,
        "content": "".join(text_parts),
        "reasoning": "".join(reasoning_parts),
        "usage": usage,
    }


def parse_prometheus_metrics(text: str) -> dict[str, float]:
    """Sum numeric values per Prometheus metric family name across all labels."""
    totals: dict[str, float] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        m = METRIC_LINE_RE.match(line)
        if not m:
            continue
        name = m.group(1)
        val = float(m.group(3))
        if not math.isfinite(val):
            continue
        totals[name] = totals.get(name, 0.0) + val
    return totals


def scrape_metrics(
    base_url: str,
    *,
    timeout: float = 30.0,
    insecure: bool = False,
) -> dict[str, float]:
    status, body = _http_request(base_url, "/metrics", method="GET", timeout=timeout, insecure=insecure)
    if status != 200:
        return {}
    return parse_prometheus_metrics(body)


def discover_model_id(
    base_url: str,
    api_key: str | None,
    timeout: float = 20.0,
    insecure: bool = False,
) -> str:
    status, data, raw = _http_json(
        base_url, "/v1/models", method="GET", api_key=api_key, timeout=timeout, insecure=insecure
    )
    if status != 200 or not isinstance(data, dict):
        raise RuntimeError(f"GET /v1/models failed (HTTP {status}): {raw[:200]}")
    items = data.get("data") or []
    if not items or not isinstance(items[0], dict) or not items[0].get("id"):
        raise RuntimeError(f"GET /v1/models returned no models: {raw[:200]}")
    return str(items[0]["id"])


def make_deterministic_png_bytes(width: int, height: int, seed: int) -> bytes:
    """Pure-stdlib RGB8 PNG encoder (no Pillow / numpy required)."""
    if width <= 0 or height <= 0:
        raise ValueError(f"invalid PNG dimensions: {width}x{height}")

    raw_rows = bytearray()
    for y in range(height):
        raw_rows.append(0)  # filter type 0 (None)
        for x in range(width):
            r = (seed * 37 + x * 7 + y * 3) & 0xFF
            g = (seed * 53 + x * 5 + y * 11) & 0xFF
            b = (seed * 97 + (x ^ y) * 13) & 0xFF
            raw_rows.extend((r, g, b))

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(bytes(raw_rows), level=6)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")


def make_png_data_url(width: int, height: int, seed: int) -> str:
    b64 = base64.b64encode(make_deterministic_png_bytes(width, height, seed)).decode("ascii")
    return f"data:image/png;base64,{b64}"


def build_long_text_prompt(
    target_tokens: int,
    *,
    session_tag: str,
    tokens_per_word: float = 1.32,
) -> str:
    header = f"[R2-GATE-SESSION:{session_tag}]\nReference engineering archive follows:\n\n"
    target_words = max(32, int(round(target_tokens / max(0.3, tokens_per_word))))
    chunks = [header]
    words = len(header.split())
    idx = 0
    n_s = len(ARCHIVE_SENTENCES)
    while words < target_words:
        s1 = ARCHIVE_SENTENCES[idx % n_s]
        s2 = ARCHIVE_SENTENCES[(idx * 3 + 1) % n_s]
        line = f"Section {idx:05d} [{session_tag}]: {s1} {s2}\n"
        chunks.append(line)
        words += len(line.split())
        idx += 1
    return "".join(chunks)


def calibrate_tokens_per_word(
    base_url: str,
    model: str,
    api_key: str | None,
    timeout: float,
    insecure: bool,
) -> float:
    p1 = build_long_text_prompt(256, session_tag="cal-a", tokens_per_word=1.32)
    p2 = build_long_text_prompt(1024, session_tag="cal-b", tokens_per_word=1.32)
    w1, w2 = len(p1.split()), len(p2.split())
    toks: list[int] = []
    for p in (p1, p2):
        st, data, _ = _http_json(
            base_url,
            "/v1/chat/completions",
            method="POST",
            payload={
                "model": model,
                "messages": [{"role": "user", "content": p}],
                "temperature": 0.0,
                "max_tokens": 1,
                "stream": False,
                "chat_template_kwargs": {"enable_thinking": False},
            },
            api_key=api_key,
            timeout=timeout,
            insecure=insecure,
        )
        if st != 200 or not isinstance(data, dict):
            return 1.32
        usage = data.get("usage") or {}
        toks.append(int(usage.get("prompt_tokens") or 0))
    if toks[1] > toks[0] and w2 > w1:
        ratio = (toks[1] - toks[0]) / float(w2 - w1)
        if 0.4 <= ratio <= 4.0:
            return ratio
    return 1.32


def evaluate_prefix_result(
    warm_ttft_s: float,
    cached_tokens: int,
    prefix_hits_delta: float,
    max_warm_ttft_s: float,
) -> dict[str, Any]:
    passed = warm_ttft_s < max_warm_ttft_s and cached_tokens > 0
    return {
        "passed": passed,
        "warm_ttft_s": round(warm_ttft_s, 6),
        "max_warm_ttft_s": max_warm_ttft_s,
        "cached_tokens": int(cached_tokens),
        "metrics_prefix_hits_delta": int(round(prefix_hits_delta)),
    }


def evaluate_cpu_kv_result(
    gpu_to_cpu_delta: float,
    cpu_to_gpu_delta: float,
    rehit_cached_tokens_total: int,
    failed_requests: int,
) -> dict[str, Any]:
    passed = failed_requests == 0 and gpu_to_cpu_delta > 0 and cpu_to_gpu_delta > 0
    return {
        "passed": passed,
        "gpu_to_cpu_bytes_delta": int(round(gpu_to_cpu_delta)),
        "cpu_to_gpu_bytes_delta": int(round(cpu_to_gpu_delta)),
        "rehit_cached_tokens_total": int(rehit_cached_tokens_total),
        "failed_requests": int(failed_requests),
    }


def evaluate_multimodal_result(
    status_1img: int,
    status_8img_cold: int,
    status_8img_warm: int,
    warm_cached_tokens: int,
    prefix_hits_delta: float,
    status_9img: int,
) -> dict[str, Any]:
    prefix_hit_ok = warm_cached_tokens > 0 or prefix_hits_delta > 0
    passed = (
        status_1img == 200
        and status_8img_cold == 200
        and status_8img_warm == 200
        and prefix_hit_ok
        and status_9img == 400
    )
    return {
        "passed": passed,
        "status_1img": status_1img,
        "status_8img_cold": status_8img_cold,
        "status_8img_warm": status_8img_warm,
        "warm_cached_tokens": int(warm_cached_tokens),
        "metrics_prefix_hits_delta": int(round(prefix_hits_delta)),
        "status_9img": status_9img,
    }


def run_suite_prefix(args: argparse.Namespace, model: str, tpw: float) -> dict[str, Any]:
    salt = f"pfx-{int(time.time() * 1000)}"
    shared_prefix = build_long_text_prompt(args.prefix_tokens, session_tag=salt, tokens_per_word=tpw)
    m_before = scrape_metrics(args.url, timeout=30.0, insecure=args.insecure)

    cold = _http_sse_chat(
        args.url,
        {
            "model": model,
            "messages": [{"role": "user", "content": shared_prefix + "\nQuestion: state the first archive section id."}],
            "temperature": 0.0,
            "max_tokens": 16,
            "chat_template_kwargs": {"enable_thinking": False},
        },
        api_key=args.api_key,
        timeout=args.timeout,
        insecure=args.insecure,
    )
    warm = _http_sse_chat(
        args.url,
        {
            "model": model,
            "messages": [{"role": "user", "content": shared_prefix + "\nQuestion: state the last archive section id."}],
            "temperature": 0.0,
            "max_tokens": 16,
            "chat_template_kwargs": {"enable_thinking": False},
        },
        api_key=args.api_key,
        timeout=args.timeout,
        insecure=args.insecure,
    )
    m_after = scrape_metrics(args.url, timeout=30.0, insecure=args.insecure)
    hits_delta = m_after.get("vllm:prefix_cache_hits_total", 0.0) - m_before.get("vllm:prefix_cache_hits_total", 0.0)
    queries_delta = m_after.get("vllm:prefix_cache_queries_total", 0.0) - m_before.get("vllm:prefix_cache_queries_total", 0.0)

    verdict = evaluate_prefix_result(
        warm_ttft_s=float(warm["ttft_s"]),
        cached_tokens=int(warm["cached_tokens"]),
        prefix_hits_delta=hits_delta,
        max_warm_ttft_s=args.max_warm_ttft_s,
    )
    verdict["passed"] = verdict["passed"] and cold["status"] == 200 and warm["status"] == 200
    return {
        "suite": "prefix",
        "target_prefix_tokens": args.prefix_tokens,
        "cold": {
            "status": cold["status"],
            "prompt_tokens": cold["prompt_tokens"],
            "cached_tokens": cold["cached_tokens"],
            "ttft_s": cold["ttft_s"],
            "error": cold["error"],
        },
        "warm": {
            "status": warm["status"],
            "prompt_tokens": warm["prompt_tokens"],
            "cached_tokens": warm["cached_tokens"],
            "ttft_s": warm["ttft_s"],
            "error": warm["error"],
        },
        "metrics_prefix_queries_delta": int(round(queries_delta)),
        **verdict,
    }


def run_suite_cpu_kv(args: argparse.Namespace, model: str, tpw: float) -> dict[str, Any]:
    salt_base = f"cpukv-{int(time.time() * 1000)}"
    m_before = scrape_metrics(args.url, timeout=30.0, insecure=args.insecure)

    prompts = [
        build_long_text_prompt(
            args.cpu_kv_prompt_tokens,
            session_tag=f"{salt_base}-w{i:02d}",
            tokens_per_word=tpw,
        )
        for i in range(args.cpu_kv_waves)
    ]
    failed = 0
    pressure_records: list[dict[str, Any]] = []
    for i, prompt in enumerate(prompts):
        st, data, raw = _http_json(
            args.url,
            "/v1/chat/completions",
            method="POST",
            payload={
                "model": model,
                "messages": [{"role": "user", "content": prompt + "\nReply with OK."}],
                "temperature": 0.0,
                "max_tokens": 8,
                "stream": False,
                "chat_template_kwargs": {"enable_thinking": False},
            },
            api_key=args.api_key,
            timeout=args.timeout,
            insecure=args.insecure,
        )
        if st != 200 or not isinstance(data, dict):
            failed += 1
            pressure_records.append({"wave": i, "status": st, "error": raw[:160]})
        else:
            usage = data.get("usage") or {}
            pressure_records.append({"wave": i, "status": st, "prompt_tokens": usage.get("prompt_tokens")})

    m_mid = scrape_metrics(args.url, timeout=30.0, insecure=args.insecure)

    # Re-submit earliest prompts to force Tier-2 CPU -> GPU KV restore and prefix re-hit.
    rehit_cached = 0
    rehit_records: list[dict[str, Any]] = []
    for i in range(min(args.cpu_kv_rehit_count, len(prompts))):
        st, data, raw = _http_json(
            args.url,
            "/v1/chat/completions",
            method="POST",
            payload={
                "model": model,
                "messages": [{"role": "user", "content": prompts[i] + "\nReply with RESTORED."}],
                "temperature": 0.0,
                "max_tokens": 8,
                "stream": False,
                "chat_template_kwargs": {"enable_thinking": False},
            },
            api_key=args.api_key,
            timeout=args.timeout,
            insecure=args.insecure,
        )
        if st != 200 or not isinstance(data, dict):
            failed += 1
            rehit_records.append({"wave": i, "status": st, "error": raw[:160]})
        else:
            usage = data.get("usage") or {}
            details = usage.get("prompt_tokens_details") or {}
            cached = int(details.get("cached_tokens") or 0) if isinstance(details, dict) else 0
            rehit_cached += cached
            rehit_records.append({"wave": i, "status": st, "cached_tokens": cached})

    m_after = scrape_metrics(args.url, timeout=30.0, insecure=args.insecure)
    gpu_to_cpu_delta = m_after.get("sm75_kv_offload_gpu_to_cpu_bytes_total", 0.0) - m_before.get(
        "sm75_kv_offload_gpu_to_cpu_bytes_total", 0.0
    )
    cpu_to_gpu_delta = m_after.get("sm75_kv_offload_cpu_to_gpu_bytes_total", 0.0) - m_before.get(
        "sm75_kv_offload_cpu_to_gpu_bytes_total", 0.0
    )
    verdict = evaluate_cpu_kv_result(gpu_to_cpu_delta, cpu_to_gpu_delta, rehit_cached, failed)
    return {
        "suite": "cpu-kv",
        "waves": args.cpu_kv_waves,
        "prompt_tokens_per_wave": args.cpu_kv_prompt_tokens,
        "mid_gpu_to_cpu_bytes_delta": int(
            round(
                m_mid.get("sm75_kv_offload_gpu_to_cpu_bytes_total", 0.0)
                - m_before.get("sm75_kv_offload_gpu_to_cpu_bytes_total", 0.0)
            )
        ),
        "vllm_saved_bytes_delta": int(
            round(
                m_after.get("vllm:cpu_kv_offload_saved_bytes_total", 0.0)
                - m_before.get("vllm:cpu_kv_offload_saved_bytes_total", 0.0)
            )
        ),
        "vllm_restored_bytes_delta": int(
            round(
                m_after.get("vllm:cpu_kv_offload_restored_bytes_total", 0.0)
                - m_before.get("vllm:cpu_kv_offload_restored_bytes_total", 0.0)
            )
        ),
        "pressure_records": pressure_records,
        "rehit_records": rehit_records,
        **verdict,
    }


def evaluate_model_throughput(decode_tok_s: float, min_decode_tok_s: float) -> bool:
    return math.isfinite(decode_tok_s) and decode_tok_s > 0.0 and decode_tok_s >= max(0.0, min_decode_tok_s)


def _probe_single_model_endpoint(
    label: str,
    base_url: str,
    model_id: str | None,
    api_key: str | None,
    expected_spec: str | None,
    min_decode_tok_s: float,
    timeout: float,
    insecure: bool,
) -> dict[str, Any]:
    resolved_model = model_id or discover_model_id(base_url, api_key, timeout=min(30.0, timeout), insecure=insecure)
    res_math = _http_sse_chat(
        base_url,
        {
            "model": resolved_model,
            "messages": [{"role": "user", "content": "Compute 17 * 23. Reply with ONLY the integer."}],
            "temperature": 0.0,
            "max_tokens": 32,
            "chat_template_kwargs": {"enable_thinking": False},
        },
        api_key=api_key,
        timeout=timeout,
        insecure=insecure,
    )
    res_bench = _http_sse_chat(
        base_url,
        {
            "model": resolved_model,
            "messages": [
                {
                    "role": "user",
                    "content": "Explain in three concise sentences how tensor parallelism accelerates LLM decoding.",
                }
            ],
            "temperature": 0.0,
            "max_tokens": 96,
            "chat_template_kwargs": {"enable_thinking": True},
        },
        api_key=api_key,
        timeout=timeout,
        insecure=insecure,
    )

    spec_st, spec_data, _ = _http_json(
        base_url, "/monitor/spec_decode", method="GET", api_key=api_key, timeout=20.0, insecure=insecure
    )
    spec_ok = True
    spec_summary: dict[str, Any] | None = None
    if spec_st == 200 and isinstance(spec_data, dict):
        spec_summary = {
            "method": spec_data.get("method"),
            "enabled": spec_data.get("enabled"),
            "num_drafts": spec_data.get("num_drafts"),
            "num_draft_tokens": spec_data.get("num_draft_tokens"),
            "num_accepted_tokens": spec_data.get("num_accepted_tokens"),
            "draft_acceptance_rate": spec_data.get("draft_acceptance_rate"),
            "mean_acceptance_length": spec_data.get("mean_acceptance_length"),
        }
        if expected_spec and expected_spec != "off":
            spec_ok = (
                str(spec_data.get("method") or "").lower() == expected_spec.lower()
                and int(spec_data.get("num_drafts") or 0) >= 1
            )
    elif expected_spec and expected_spec != "off":
        spec_ok = False

    math_correct = "391" in res_math["content"]
    throughput_ok = evaluate_model_throughput(float(res_bench["decode_tok_s"]), float(min_decode_tok_s))
    passed = (
        res_math["status"] == 200
        and res_bench["status"] == 200
        and bool(res_bench["content"] or res_bench["reasoning"])
        and math_correct
        and throughput_ok
        and spec_ok
    )
    return {
        "label": label,
        "url": base_url,
        "model": resolved_model,
        "passed": passed,
        "math_correct": math_correct,
        "math_output": res_math["content"].strip()[:80],
        "bench_ttft_s": res_bench["ttft_s"],
        "bench_decode_tok_s": res_bench["decode_tok_s"],
        "bench_completion_tokens": res_bench["completion_tokens"],
        "spec_expected": expected_spec,
        "spec_ok": spec_ok,
        "spec_decode": spec_summary,
    }


def run_suite_model(args: argparse.Namespace, model: str) -> dict[str, Any]:
    entries: list[dict[str, Any]] = []
    if args.model_endpoints_json is not None:
        cfg_map = json.loads(args.model_endpoints_json.read_text(encoding="utf-8"))
        for spec_item in FOUR_MODEL_MATRIX:
            lbl = spec_item["label"]
            info = cfg_map.get(lbl)
            if not isinstance(info, dict) or not info.get("url"):
                entries.append({"label": lbl, "passed": False, "error": "missing endpoint entry in --model-endpoints-json"})
                continue
            entries.append(
                _probe_single_model_endpoint(
                    label=lbl,
                    base_url=str(info["url"]),
                    model_id=info.get("model"),
                    api_key=info.get("api_key", args.api_key),
                    expected_spec=info.get("spec_method"),
                    min_decode_tok_s=args.min_decode_tok_s,
                    timeout=args.timeout,
                    insecure=args.insecure,
                )
            )
    else:
        entries.append(
            _probe_single_model_endpoint(
                label=model,
                base_url=args.url,
                model_id=model,
                api_key=args.api_key,
                expected_spec=args.spec_expected,
                min_decode_tok_s=args.min_decode_tok_s,
                timeout=args.timeout,
                insecure=args.insecure,
            )
        )
    return {
        "suite": "model",
        "passed": bool(entries) and all(bool(e.get("passed")) for e in entries),
        "expected_four_model_matrix": [m["label"] for m in FOUR_MODEL_MATRIX],
        "results": entries,
    }


def run_suite_multimodal(args: argparse.Namespace, model: str) -> dict[str, Any]:
    size = args.image_size
    urls_8 = [make_png_data_url(size, size, i + 1) for i in range(8)]
    url_extra = make_png_data_url(size, size, 9)

    st1, d1, raw1 = _http_json(
        args.url,
        "/v1/chat/completions",
        method="POST",
        payload={
            "model": model,
            "stream": False,
            "temperature": 0.0,
            "max_tokens": 32,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Briefly describe this single test image."},
                        {"type": "image_url", "image_url": {"url": urls_8[0]}},
                    ],
                }
            ],
        },
        api_key=args.api_key,
        timeout=args.timeout,
        insecure=args.insecure,
    )

    m_before = scrape_metrics(args.url, timeout=30.0, insecure=args.insecure)
    parts_8_prefix: list[dict[str, Any]] = [
        {"type": "text", "text": f"Compare these 8 deterministic test images ({size}x{size}):"}
    ]
    for u in urls_8:
        parts_8_prefix.append({"type": "image_url", "image_url": {"url": u}})

    t_cold = time.perf_counter()
    st8_cold, d8_cold, raw8_cold = _http_json(
        args.url,
        "/v1/chat/completions",
        method="POST",
        payload={
            "model": model,
            "stream": False,
            "temperature": 0.0,
            "max_tokens": 32,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [
                {
                    "role": "user",
                    "content": parts_8_prefix + [{"type": "text", "text": " Summarize pass 1."}],
                }
            ],
        },
        api_key=args.api_key,
        timeout=args.timeout,
        insecure=args.insecure,
    )
    cold_ms = round((time.perf_counter() - t_cold) * 1000.0, 2)

    t_warm = time.perf_counter()
    st8_warm, d8_warm, raw8_warm = _http_json(
        args.url,
        "/v1/chat/completions",
        method="POST",
        payload={
            "model": model,
            "stream": False,
            "temperature": 0.0,
            "max_tokens": 32,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [
                {
                    "role": "user",
                    "content": parts_8_prefix + [{"type": "text", "text": " Summarize pass 2."}],
                }
            ],
        },
        api_key=args.api_key,
        timeout=args.timeout,
        insecure=args.insecure,
    )
    warm_ms = round((time.perf_counter() - t_warm) * 1000.0, 2)
    m_after = scrape_metrics(args.url, timeout=30.0, insecure=args.insecure)

    hits_delta = m_after.get("vllm:prefix_cache_hits_total", 0.0) - m_before.get("vllm:prefix_cache_hits_total", 0.0)
    warm_cached = 0
    if isinstance(d8_warm, dict):
        usage = d8_warm.get("usage") or {}
        details = usage.get("prompt_tokens_details") or {}
        if isinstance(details, dict):
            warm_cached = int(details.get("cached_tokens") or 0)

    parts_9 = list(parts_8_prefix) + [{"type": "image_url", "image_url": {"url": url_extra}}]
    st9, _, raw9 = _http_json(
        args.url,
        "/v1/chat/completions",
        method="POST",
        payload={
            "model": model,
            "stream": False,
            "max_tokens": 8,
            "messages": [{"role": "user", "content": parts_9}],
        },
        api_key=args.api_key,
        timeout=30.0,
        insecure=args.insecure,
    )

    verdict = evaluate_multimodal_result(
        status_1img=st1,
        status_8img_cold=st8_cold,
        status_8img_warm=st8_warm,
        warm_cached_tokens=warm_cached,
        prefix_hits_delta=hits_delta,
        status_9img=st9,
    )
    return {
        "suite": "multimodal",
        "image_size": size,
        "cold_8img_ms": cold_ms,
        "warm_8img_ms": warm_ms,
        "speedup_ratio": round(cold_ms / max(0.01, warm_ms), 3),
        "err_1img": raw1[:160] if st1 != 200 else None,
        "err_8img_cold": raw8_cold[:160] if st8_cold != 200 else None,
        "err_8img_warm": raw8_warm[:160] if st8_warm != 200 else None,
        "err_9img": raw9[:160] if st9 != 400 else None,
        "prompt_tokens_1img": (d1.get("usage") or {}).get("prompt_tokens") if isinstance(d1, dict) else None,
        "prompt_tokens_8img": (d8_cold.get("usage") or {}).get("prompt_tokens") if isinstance(d8_cold, dict) else None,
        **verdict,
    }


def _run_check_config_case(bin_path: str, extra_args: list[str], expect_ok: bool) -> dict[str, Any]:
    cmd = [bin_path, *extra_args, "--check-config"]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError) as exc:
        return {
            "cmd": cmd,
            "returncode": -1,
            "expect_ok": expect_ok,
            "parsed": None,
            "error": f"{type(exc).__name__}: {exc}",
            "stderr_tail": "",
        }
    parsed: dict[str, Any] | None = None
    if proc.returncode == 0:
        try:
            obj = json.loads(proc.stdout)
            if isinstance(obj, dict):
                parsed = obj
        except json.JSONDecodeError:
            parsed = None
    return {
        "cmd": cmd,
        "returncode": proc.returncode,
        "expect_ok": expect_ok,
        "parsed": parsed,
        "error": None,
        "stderr_tail": proc.stderr[-300:] if proc.stderr else "",
    }


def run_suite_topology(args: argparse.Namespace) -> dict[str, Any]:
    bin_path = str(args.sm75_rt_bin)
    checks: list[dict[str, Any]] = []

    c_tp8_q4 = _run_check_config_case(
        bin_path,
        ["--arch", "qwen4", "--quant", "nvfp4", "--kv-cache-dtype", "nvfp4", "--tp", "8", "--ep", "8", "--dcp", "4", "--dp", "1"],
        expect_ok=True,
    )
    tp_q4 = (c_tp8_q4["parsed"] or {}).get("topology_plan") or {}
    c_tp8_q4_ok = (
        c_tp8_q4["error"] is None
        and c_tp8_q4["returncode"] == 0
        and tp_q4.get("world_size") == 8
        and tp_q4.get("num_islands") == 1
        and tp_q4.get("all_islands_disjoint") is True
        and tp_q4.get("qsa_block_m_full") is True
        and tp_q4.get("dcp_qsa_packed_m") == 8
        and tp_q4.get("local_experts_per_rank") == 32
        and tp_q4.get("dual_root_complex") is True
        and int(tp_q4.get("estimated_kv_bytes_per_rank") or 0) > 0
    )
    checks.append({
        "name": "qwen4_tp8_ep8_dcp4",
        "passed": c_tp8_q4_ok,
        "returncode": c_tp8_q4["returncode"],
        "error": c_tp8_q4["error"],
        "topology_plan": tp_q4,
    })

    c_dp2_q4 = _run_check_config_case(
        bin_path,
        ["--arch", "qwen4", "--quant", "nvfp4", "--kv-cache-dtype", "nvfp4", "--tp", "4", "--ep", "4", "--dcp", "2", "--dp", "2"],
        expect_ok=True,
    )
    tp_dp2 = (c_dp2_q4["parsed"] or {}).get("topology_plan") or {}
    isl_dp2 = tp_dp2.get("island_plans") or []
    c_dp2_q4_ok = (
        c_dp2_q4["error"] is None
        and c_dp2_q4["returncode"] == 0
        and tp_dp2.get("world_size") == 8
        and tp_dp2.get("num_islands") == 2
        and tp_dp2.get("all_islands_disjoint") is True
        and tp_dp2.get("dual_root_complex") is True
        and len(isl_dp2) == 2
        and isl_dp2[0].get("device_ids") == [0, 1, 2, 3]
        and isl_dp2[1].get("device_ids") == [4, 5, 6, 7]
        and int(tp_dp2.get("estimated_kv_bytes_per_rank") or 0) > 0
    )
    checks.append({
        "name": "qwen4_dp2_tp4_ep4_dcp2",
        "passed": c_dp2_q4_ok,
        "returncode": c_dp2_q4["returncode"],
        "error": c_dp2_q4["error"],
        "topology_plan": tp_dp2,
    })

    c_tp8_q38 = _run_check_config_case(
        bin_path,
        ["--arch", "qwen38", "--quant", "fp8", "--kv-cache-dtype", "fp8", "--tp", "8", "--dcp", "4", "--dp", "1"],
        expect_ok=True,
    )
    tp_q38 = (c_tp8_q38["parsed"] or {}).get("topology_plan") or {}
    c_tp8_q38_ok = (
        c_tp8_q38["error"] is None
        and c_tp8_q38["returncode"] == 0
        and tp_q38.get("world_size") == 8
        and tp_q38.get("q_heads_per_rank") == 3
        and tp_q38.get("kv_heads_per_rank") == 2
        and tp_q38.get("effective_ep") == 1
        and int(tp_q38.get("estimated_kv_bytes_per_rank") or 0) > 0
    )
    checks.append({
        "name": "qwen38_tp8_dcp4",
        "passed": c_tp8_q38_ok,
        "returncode": c_tp8_q38["returncode"],
        "error": c_tp8_q38["error"],
        "topology_plan": tp_q38,
    })

    c_bad = _run_check_config_case(
        bin_path,
        ["--arch", "qwen4", "--tp", "4", "--ep", "8", "--dcp", "2", "--dp", "2"],
        expect_ok=False,
    )
    checks.append({
        "name": "reject_invalid_ep8_on_tp4",
        "passed": c_bad["error"] is None and c_bad["returncode"] > 0,
        "returncode": c_bad["returncode"],
        "error": c_bad["error"],
    })

    return {
        "suite": "topology",
        "binary": bin_path,
        "passed": all(bool(c["passed"]) for c in checks),
        "checks": checks,
    }


def run_self_test() -> int:
    # 1. Deterministic PNG signature & IHDR dimensions
    png_a = make_deterministic_png_bytes(64, 64, 1)
    png_b = make_deterministic_png_bytes(64, 64, 2)
    assert png_a.startswith(b"\x89PNG\r\n\x1a\n")
    assert png_a == make_deterministic_png_bytes(64, 64, 1)
    assert png_a != png_b
    w, h = struct.unpack(">II", png_a[16:24])
    assert (w, h) == (64, 64)

    # 2. Prometheus parser sums labeled series cleanly and ignores NaN/Inf/comments
    sample_prom = "\n".join(
        [
            "# HELP vllm:prefix_cache_hits_total Hits",
            "# TYPE vllm:prefix_cache_hits_total counter",
            'vllm:prefix_cache_hits_total{engine="0",model_name="m"} 4096',
            'sm75_kv_offload_gpu_to_cpu_bytes_total{engine="0",model_name="m"} 1048576',
            'sm75_kv_offload_cpu_to_gpu_bytes_total{engine="0",model_name="m"} 524288',
            'sm75_dp_island_active_requests{model_name="m",island="0"} 1',
            'sm75_dp_island_active_requests{model_name="m",island="1"} 2',
        ]
    )
    parsed = parse_prometheus_metrics(sample_prom)
    assert parsed["vllm:prefix_cache_hits_total"] == 4096.0
    assert parsed["sm75_kv_offload_gpu_to_cpu_bytes_total"] == 1048576.0
    assert parsed["sm75_kv_offload_cpu_to_gpu_bytes_total"] == 524288.0
    assert parsed["sm75_dp_island_active_requests"] == 3.0

    # 3. Evaluators enforce all Wave R2 Gate 3 thresholds
    assert evaluate_prefix_result(0.21, 65000, 65000, 0.5)["passed"] is True
    assert evaluate_prefix_result(0.75, 65000, 65000, 0.5)["passed"] is False
    assert evaluate_prefix_result(0.10, 0, 0, 0.5)["passed"] is False

    assert evaluate_cpu_kv_result(1024, 512, 16384, 0)["passed"] is True
    assert evaluate_cpu_kv_result(1024, 0, 0, 0)["passed"] is False
    assert evaluate_cpu_kv_result(0, 512, 0, 0)["passed"] is False
    assert evaluate_cpu_kv_result(1024, 512, 0, 1)["passed"] is False

    assert evaluate_multimodal_result(200, 200, 200, 64, 64, 400)["passed"] is True
    assert evaluate_multimodal_result(200, 200, 200, 0, 0, 400)["passed"] is False
    assert evaluate_multimodal_result(200, 200, 200, 64, 64, 200)["passed"] is False

    # 3b. Model throughput positive-floor enforcement
    assert evaluate_model_throughput(0.0, 0.0) is False
    assert evaluate_model_throughput(0.5, 1.0) is False
    assert evaluate_model_throughput(12.5, 1.0) is True

    # 3c. Missing sm75-rt binary yields structured passed=False JSON (no crash, no false-pass)
    missing_topo = run_suite_topology(argparse.Namespace(sm75_rt_bin=Path("__nonexistent_sm75_rt_bin__")))
    assert missing_topo["passed"] is False
    assert all(c["passed"] is False and c["error"] is not None for c in missing_topo["checks"])

    # 4. Strictly RFC-8259 JSON serialization (allow_nan=False)
    report = {
        "schema": "sm75-rt-r2-full-parity-v1",
        "self_test": True,
        "passed": True,
        "png_bytes_len": len(png_a),
        "four_model_matrix": [m["label"] for m in FOUR_MODEL_MATRIX],
    }
    encoded = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    assert json.loads(encoded)["passed"] is True
    print(encoded)
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="VLLM-SM75-RT Wave R2 Gate 3 full parity acceptance suite")
    p.add_argument(
        "--suite",
        choices=("prefix", "cpu-kv", "multimodal", "model", "topology", "all"),
        default="all",
        help="Acceptance suite to run (default: all)",
    )
    p.add_argument("--url", default="http://127.0.0.1:8000", help="Target OpenAI server base URL")
    p.add_argument("--model", default="", help="Model ID (auto-discovered from /v1/models if empty)")
    p.add_argument("--api-key", default=None, help="Optional Bearer API key")
    p.add_argument("--insecure", action="store_true", help="Disable TLS certificate verification")
    p.add_argument("--timeout", type=float, default=300.0, help="Per-request HTTP timeout seconds")
    p.add_argument("--prefix-tokens", type=int, default=65536, help="Repeated prefix target tokens (default: 65536)")
    p.add_argument("--max-warm-ttft-s", type=float, default=0.5, help="Max allowed warm prefix TTFT seconds")
    p.add_argument("--cpu-kv-waves", type=int, default=12, help="Distinct pressure waves for CPU KV offload test")
    p.add_argument("--cpu-kv-prompt-tokens", type=int, default=16384, help="Prompt tokens per CPU KV pressure wave")
    p.add_argument("--cpu-kv-rehit-count", type=int, default=4, help="Earliest waves re-submitted to verify CPU->GPU restore")
    p.add_argument("--image-size", type=int, default=64, help="Square PNG width/height for multimodal suite")
    p.add_argument("--model-endpoints-json", type=Path, default=None, help="Optional JSON map of 4 model endpoints")
    p.add_argument("--spec-expected", default=None, help="Expected spec_method on single --url (e.g. dspark, mtp)")
    p.add_argument("--min-decode-tok-s", type=float, default=1.0, help="Minimum decode tok/s threshold (must be > 0)")
    p.add_argument("--sm75-rt-bin", type=Path, default=Path("sm75-rt"), help="Path to sm75-rt binary for --check-config")
    p.add_argument("--skip-check-config", action="store_true", help="Skip local --check-config step when --suite all")
    p.add_argument("--json-out", type=Path, default=None, help="Optional path to write RFC-8259 JSON report")
    p.add_argument("--self-test", action="store_true", help="Run offline stdlib self-test and exit")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        return run_self_test()

    run_http = args.suite in ("prefix", "cpu-kv", "multimodal", "model", "all")
    model = args.model
    tpw = 1.32
    if run_http and not (args.suite == "model" and args.model_endpoints_json is not None):
        if not model:
            model = discover_model_id(args.url, args.api_key, timeout=min(30.0, args.timeout), insecure=args.insecure)
        if args.suite in ("prefix", "cpu-kv", "all"):
            tpw = calibrate_tokens_per_word(args.url, model, args.api_key, min(60.0, args.timeout), args.insecure)

    suites_out: dict[str, Any] = {}
    if args.suite in ("prefix", "all"):
        suites_out["prefix"] = run_suite_prefix(args, model, tpw)
    if args.suite in ("cpu-kv", "all"):
        suites_out["cpu-kv"] = run_suite_cpu_kv(args, model, tpw)
    if args.suite in ("model", "all"):
        suites_out["model"] = run_suite_model(args, model)
    if args.suite in ("multimodal", "all"):
        suites_out["multimodal"] = run_suite_multimodal(args, model)
    if args.suite == "topology" or (args.suite == "all" and not args.skip_check_config):
        suites_out["topology"] = run_suite_topology(args)

    overall_passed = bool(suites_out) and all(bool(s.get("passed")) for s in suites_out.values())
    report = {
        "schema": "sm75-rt-r2-full-parity-v1",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "suite": args.suite,
        "url": args.url if run_http else None,
        "model": model or None,
        "tokens_per_word_calibrated": round(tpw, 4),
        "passed": overall_passed,
        "suites": suites_out,
    }
    encoded = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(encoded + "\n", encoding="utf-8", newline="\n")
    print(encoded)
    return 0 if overall_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
