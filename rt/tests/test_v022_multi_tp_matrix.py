#!/usr/bin/env python3
"""VLLM-SM75-RT v0.2.2 Multi-TP / DP / Vision / Cancel / Soak / FP8 Verification Matrix.

Pure Python 3 standard library only (zero third-party pip dependencies).
Targets any OpenAI-compatible `sm75-rt` inference endpoint.

Suites:
  tp2       Verify TP=2 live inference parity (Gate B/D smoke, greedy math, tool calling,
            and `sm75_rt_info{tp="2"}`).
  dp2tp2    Verify DP=2 x TP=2 multi-island metrics stability (20x /metrics poll under 4
            concurrent streams asserting `num_requests_running` and `kv_cache_usage_perc`
            do not flap to 0 while active and `dp="2"`), prefix affinity, and >= 1.75x
            aggregate throughput vs optional `--tp2-tps`.
  tp4       Verify TP=4 (EP=2/4) inference + speculative decode (MTP4/DFlash2-7) stability.
  nop2p     Verify TP=4 with `NCCL_P2P_DISABLE=1` inference + speculative decode stability.
  dualrc    Verify simulated dual-RC topology inference + speculative decode stability.
  vision    Send 2 concurrent multimodal requests with distinct stdlib-generated 32x32 PNG
            data-URIs (solid red vs solid blue) verifying multi-GPU device safety and
            non-dropping multi-seq multimodal prefill.
  cancel    Send a 24K-32K prefill SSE request and a non-streaming request, close each TCP
            socket mid-prefill after `--cancel-delay` (0.3s), and assert `/metrics`
            `num_requests_running` returns to 0 within `< --cancel-max-wait` (2.5s).
  soak      Mixed C=4 concurrent workload (2K-32K prompts, shared prefixes, 10% intentional
            mid-stream aborts) for `--soak-minutes` (default 30), checking periodic KV
            usage, prefix hit rate, p50/p99 latency drift (< 5%), zero 5xx, and idle return.
  fp8_int8  Benchmark Decode M=1,4 & Prefill 4K/16K, check zero garble / greedy parity, and
            optionally compare against `--baseline-json`.

Offline self-test:
  python3 rt/tests/test_v022_multi_tp_matrix.py --self-test
"""
from __future__ import annotations

import argparse
import base64
import concurrent.futures
import datetime
import hashlib
import http.client
import http.server
import json
import math
import os
import re
import socket
import socketserver
import ssl
import statistics
import struct
import sys
import threading
import time
import urllib.parse
import zlib
from pathlib import Path
from typing import Any

ALL_SUITES: tuple[str, ...] = (
    "tp2",
    "dp2tp2",
    "tp4",
    "nop2p",
    "dualrc",
    "vision",
    "cancel",
    "soak",
    "fp8_int8",
)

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
)

_PROM_SAMPLE_RE = re.compile(
    r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{([^}]*)\})?\s+([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?|[+-]?Inf|NaN)(?:\s+\d+)?$"
)
_PROM_LABEL_RE = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="((?:\\.|[^"\\])*)"')


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def _parse_url(url: str) -> tuple[str, str, int, str]:
    parsed = urllib.parse.urlparse(url)
    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https"):
        raise ValueError(f"unsupported URL scheme in {url!r}")
    host = parsed.hostname
    if not host:
        raise ValueError(f"missing host in URL {url!r}")
    port = parsed.port or (443 if scheme == "https" else 80)
    base_path = parsed.path.rstrip("/")
    return scheme, host, port, base_path


def _make_conn(
    url: str,
    timeout: float,
    insecure: bool = False,
) -> tuple[http.client.HTTPConnection, str]:
    scheme, host, port, base_path = _parse_url(url)
    if scheme == "https":
        ctx = ssl._create_unverified_context() if insecure else ssl.create_default_context()
        conn: http.client.HTTPConnection = http.client.HTTPSConnection(
            host, port, timeout=timeout, context=ctx
        )
    else:
        conn = http.client.HTTPConnection(host, port, timeout=timeout)
    return conn, base_path


def _auth_headers(api_key: str | None, extra: dict[str, str] | None = None) -> dict[str, str]:
    hdrs: dict[str, str] = {"Accept": "*/*"}
    if api_key:
        hdrs["Authorization"] = f"Bearer {api_key}"
    if extra:
        hdrs.update(extra)
    return hdrs


def http_get_text(
    url: str,
    api_key: str | None = None,
    timeout: float = 15.0,
    insecure: bool = False,
) -> tuple[int, str]:
    conn, path = _make_conn(url, timeout=timeout, insecure=insecure)
    try:
        conn.request("GET", path or "/", headers=_auth_headers(api_key))
        resp = conn.getresponse()
        body = resp.read().decode("utf-8", errors="replace")
        return resp.status, body
    finally:
        conn.close()


def http_get_json(
    url: str,
    api_key: str | None = None,
    timeout: float = 15.0,
    insecure: bool = False,
) -> tuple[int, Any]:
    status, text = http_get_text(url, api_key=api_key, timeout=timeout, insecure=insecure)
    try:
        return status, json.loads(text)
    except json.JSONDecodeError:
        return status, {"raw": text}


def http_post_json(
    base_url: str,
    route: str,
    payload: dict[str, Any],
    api_key: str | None = None,
    timeout: float = 120.0,
    insecure: bool = False,
) -> tuple[int, Any, float]:
    conn, base_path = _make_conn(base_url, timeout=timeout, insecure=insecure)
    raw = json.dumps(payload).encode("utf-8")
    headers = _auth_headers(
        api_key,
        {"Content-Type": "application/json", "Content-Length": str(len(raw))},
    )
    t0 = time.monotonic()
    try:
        conn.request("POST", base_path + route, body=raw, headers=headers)
        resp = conn.getresponse()
        body = resp.read().decode("utf-8", errors="replace")
        elapsed = time.monotonic() - t0
        try:
            data = json.loads(body)
        except json.JSONDecodeError:
            data = {"raw": body}
        return resp.status, data, elapsed
    finally:
        conn.close()


def http_post_sse(
    base_url: str,
    route: str,
    payload: dict[str, Any],
    api_key: str | None = None,
    timeout: float = 120.0,
    insecure: bool = False,
    abort_after_s: float | None = None,
) -> dict[str, Any]:
    """Send a streaming SSE POST request and collect text, timings, and usage."""
    conn, base_path = _make_conn(base_url, timeout=timeout, insecure=insecure)
    raw = json.dumps(payload).encode("utf-8")
    headers = _auth_headers(
        api_key,
        {
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
            "Content-Length": str(len(raw)),
        },
    )
    t0 = time.monotonic()
    ttft_s: float | None = None
    chunks = 0
    text_parts: list[str] = []
    usage: dict[str, Any] = {}
    aborted = False
    status = 0
    error: str | None = None
    try:
        conn.request("POST", base_path + route, body=raw, headers=headers)
        resp = conn.getresponse()
        status = resp.status
        if status != 200:
            body = resp.read().decode("utf-8", errors="replace")
            return {
                "status": status,
                "error": body[:500],
                "elapsed_s": time.monotonic() - t0,
                "ttft_s": None,
                "text": "",
                "completion_tokens": 0,
                "prompt_tokens": 0,
                "aborted": False,
            }
        while True:
            if abort_after_s is not None and (time.monotonic() - t0) >= abort_after_s:
                aborted = True
                break
            line_bytes = resp.readline()
            if not line_bytes:
                break
            line = line_bytes.decode("utf-8", errors="replace").strip()
            if not line or line.startswith(":"):
                continue
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                obj = json.loads(data_str)
            except json.JSONDecodeError:
                continue
            if isinstance(obj.get("usage"), dict):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                piece = delta.get("content") or delta.get("reasoning_content") or ""
                if piece:
                    if ttft_s is None:
                        ttft_s = time.monotonic() - t0
                    text_parts.append(piece)
                    chunks += 1
                elif choices[0].get("text"):
                    if ttft_s is None:
                        ttft_s = time.monotonic() - t0
                    text_parts.append(str(choices[0]["text"]))
                    chunks += 1
    except Exception as exc:  # noqa: BLE001
        error = str(exc)
    finally:
        sock = conn.sock
        if aborted and sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        conn.close()
    elapsed = time.monotonic() - t0
    text = "".join(text_parts)
    comp_tokens = int(usage.get("completion_tokens") or 0)
    if comp_tokens <= 0:
        comp_tokens = chunks if chunks > 0 else (len(text.split()) if text else 0)
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    return {
        "status": status,
        "error": error,
        "elapsed_s": elapsed,
        "ttft_s": ttft_s,
        "text": text,
        "completion_tokens": comp_tokens,
        "prompt_tokens": prompt_tokens,
        "aborted": aborted,
    }


def _force_disconnect_post(
    base_url: str,
    route: str,
    payload: dict[str, Any],
    api_key: str | None = None,
    delay_s: float = 0.3,
    insecure: bool = False,
) -> float:
    """Open a TCP connection, transmit a POST request, wait `delay_s`, and hard-close socket."""
    scheme, host, port, base_path = _parse_url(base_url)
    raw = json.dumps(payload).encode("utf-8")
    hdr_lines = [
        f"POST {base_path + route} HTTP/1.1",
        f"Host: {host}:{port}",
        "Content-Type: application/json",
        f"Content-Length: {len(raw)}",
        "Connection: close",
    ]
    if payload.get("stream"):
        hdr_lines.append("Accept: text/event-stream")
    if api_key:
        hdr_lines.append(f"Authorization: Bearer {api_key}")
    wire = ("\r\n".join(hdr_lines) + "\r\n\r\n").encode("ascii") + raw

    t0 = time.monotonic()
    sock = socket.create_connection((host, port), timeout=10.0)
    if scheme == "https":
        ctx = ssl._create_unverified_context() if insecure else ssl.create_default_context()
        sock = ctx.wrap_socket(sock, server_hostname=host)
    try:
        sock.sendall(wire)
        time.sleep(max(0.01, delay_s))
    finally:
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
        except OSError:
            pass
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        sock.close()
    return time.monotonic() - t0


def parse_prometheus_text(text: str) -> dict[str, list[tuple[dict[str, str], float]]]:
    """Parse Prometheus exposition text into `{metric_name: [(labels_dict, value), ...]}`."""
    parsed: dict[str, list[tuple[dict[str, str], float]]] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        match = _PROM_SAMPLE_RE.match(line)
        if not match:
            continue
        name, label_str, val_str = match.group(1), match.group(2), match.group(3)
        try:
            val = float(val_str)
        except ValueError:
            continue
        if math.isnan(val):
            continue
        labels: dict[str, str] = {}
        if label_str:
            for lm in _PROM_LABEL_RE.finditer(label_str):
                k = lm.group(1)
                v = lm.group(2).replace('\\"', '"').replace("\\\\", "\\").replace("\\n", "\n")
                labels[k] = v
        parsed.setdefault(name, []).append((labels, val))
    return parsed


def metric_sum(parsed: dict[str, list[tuple[dict[str, str], float]]], name: str) -> float | None:
    entries = parsed.get(name)
    if not entries:
        return None
    return sum(v for _, v in entries if math.isfinite(v))


def metric_max(parsed: dict[str, list[tuple[dict[str, str], float]]], name: str) -> float | None:
    entries = parsed.get(name)
    if not entries:
        return None
    vals = [v for _, v in entries if math.isfinite(v)]
    return max(vals) if vals else None


def scrape_metrics(
    metrics_url: str,
    api_key: str | None = None,
    timeout: float = 10.0,
    insecure: bool = False,
) -> tuple[int, dict[str, list[tuple[dict[str, str], float]]]]:
    status, text = http_get_text(metrics_url, api_key=api_key, timeout=timeout, insecure=insecure)
    if status != 200:
        return status, {}
    return status, parse_prometheus_text(text)


def extract_rt_info(parsed: dict[str, list[tuple[dict[str, str], float]]]) -> dict[str, str]:
    entries = parsed.get("sm75_rt_info") or []
    return dict(entries[0][0]) if entries else {}


def make_solid_png_bytes(width: int, height: int, rgb: tuple[int, int, int]) -> bytes:
    """Generate a valid RGB PNG image strictly using Python stdlib (`struct` + `zlib`)."""
    r, g, b = rgb
    scanline = b"\x00" + bytes((r, g, b)) * width
    raw = scanline * height

    def chunk(ctype: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(raw, level=6)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")


def make_solid_png_data_uri(width: int, height: int, rgb: tuple[int, int, int]) -> str:
    b64 = base64.b64encode(make_solid_png_bytes(width, height, rgb)).decode("ascii")
    return f"data:image/png;base64,{b64}"


def build_prompt_tokens(
    target_tokens: int,
    *,
    salt: str = "",
    shared_prefix: str = "",
    seed: int = 42,
) -> str:
    """Generate deterministic varied technical prose approximating `target_tokens`."""
    approx_chars_per_tok = 4.0
    parts: list[str] = []
    if salt:
        parts.append(f"{salt} ")
    if shared_prefix:
        parts.append(shared_prefix)
    used_chars = sum(len(p) for p in parts)
    budget_chars = max(64, int(target_tokens * approx_chars_per_tok) - used_chars - 120)
    out: list[str] = []
    cur = 0
    idx = (seed * 17 + target_tokens) % len(CORPUS_SENTENCES)
    entry = 1
    while cur < budget_chars:
        line = f"Section {entry:05d}: {CORPUS_SENTENCES[idx % len(CORPUS_SENTENCES)]}\n"
        out.append(line)
        cur += len(line)
        idx += 1
        entry += 1
    parts.append("".join(out))
    parts.append("\nSummarize the technical themes above concisely in plain prose.")
    return "".join(parts)


def make_salt(tag: str, seed: int) -> str:
    digest = hashlib.sha256(f"{tag}:{seed}".encode("utf-8")).hexdigest()[:16]
    return f"[salt-{digest}]"


def check_not_garbled(text: str, min_chars: int = 4) -> tuple[bool, str]:
    stripped = text.strip()
    if len(stripped) < min_chars:
        return False, f"output too short ({len(stripped)} chars)"
    if "\ufffd" in stripped:
        return False, "output contains Unicode replacement characters"
    printable = sum(1 for ch in stripped if ch.isprintable() or ch in "\n\r\t")
    ratio = printable / max(1, len(stripped))
    if ratio < 0.95:
        return False, f"low printable ratio {ratio:.3f}"
    words = stripped.split()
    if len(words) >= 24:
        trigrams = [tuple(words[i : i + 3]) for i in range(len(words) - 2)]
        uniq_ratio = len(set(trigrams)) / max(1, len(trigrams))
        if uniq_ratio < 0.20:
            return False, f"suspected repetition collapse (trigram_uniq={uniq_ratio:.3f})"
    return True, "ok"


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * (p / 100.0)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (rank - lo)


def pct_drift(early: float, late: float) -> float:
    if early <= 0.0:
        return 0.0 if late <= 0.0 else 100.0
    return abs(late - early) / early * 100.0


def discover_model(base_url: str, api_key: str | None, timeout: float, insecure: bool) -> str:
    status, data = http_get_json(
        base_url.rstrip("/") + "/v1/models", api_key=api_key, timeout=timeout, insecure=insecure
    )
    if status != 200 or not isinstance(data, dict):
        raise RuntimeError(f"failed to discover model from /v1/models (HTTP {status})")
    items = data.get("data") or []
    if not items or not isinstance(items[0], dict) or not items[0].get("id"):
        raise RuntimeError("no models returned by /v1/models")
    return str(items[0]["id"])


def extract_choice_message(resp_obj: Any) -> dict[str, Any]:
    if not isinstance(resp_obj, dict):
        return {}
    choices = resp_obj.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        return {}
    return choices[0].get("message") or {}


def extract_choice_text(resp_obj: Any) -> str:
    msg = extract_choice_message(resp_obj)
    content = msg.get("content")
    if isinstance(content, str) and content.strip():
        return content
    if isinstance(content, list):
        joined = "".join(str(p.get("text", "")) for p in content if isinstance(p, dict))
        if joined.strip():
            return joined
    reasoning = msg.get("reasoning_content")
    if isinstance(reasoning, str) and reasoning.strip():
        return reasoning
    return content if isinstance(content, str) else ""


def _check_entry(name: str, passed: bool, detail: str) -> dict[str, Any]:
    return {"name": name, "passed": bool(passed), "detail": detail}


def _suite_result(suite: str, checks: list[dict[str, Any]], metrics: dict[str, Any]) -> dict[str, Any]:
    return {
        "suite": suite,
        "passed": all(c["passed"] for c in checks) and bool(checks),
        "checks": checks,
        "metrics": metrics,
        "timestamp_utc": _utc_now(),
    }


def _run_greedy_math_and_smoke(args: argparse.Namespace, model: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    math_prompt = "Compute 17 * 23 + 19 exactly. Reply with only the integer result."
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": math_prompt}],
        "temperature": 0.0,
        "max_tokens": 512,
    }
    st, data, dt = http_post_json(
        args.base_url, "/v1/chat/completions", payload, args.api_key, args.timeout, args.insecure
    )
    txt = extract_choice_text(data)
    checks.append(_check_entry("greedy_math_http", st == 200, f"HTTP {st}, {dt*1000:.1f}ms"))
    checks.append(_check_entry("greedy_math_value", "410" in txt, f"reply={txt.strip()[:80]!r}"))
    ok_g, why_g = check_not_garbled(txt, min_chars=1)
    checks.append(_check_entry("greedy_math_no_garble", ok_g, why_g))

    smoke_prompt = "In two concise sentences, explain why paged KV caching reduces fragmentation."
    smoke_payload = {
        "model": model,
        "messages": [{"role": "user", "content": smoke_prompt}],
        "temperature": 0.0,
        "max_tokens": 256,
    }
    st2, data2, dt2 = http_post_json(
        args.base_url, "/v1/chat/completions", smoke_payload, args.api_key, args.timeout, args.insecure
    )
    txt2 = extract_choice_text(data2)
    ok2, why2 = check_not_garbled(txt2, min_chars=16)
    checks.append(_check_entry("gate_bd_smoke", st2 == 200 and ok2, f"HTTP {st2}, {dt2*1000:.1f}ms, {why2}"))
    return checks, {"math_latency_s": round(dt, 4), "smoke_latency_s": round(dt2, 4)}


def _run_tool_call_check(args: argparse.Namespace, model: str) -> tuple[dict[str, Any], dict[str, Any]]:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": "What is the weather in Tokyo right now? Use the get_weather tool."}],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Fetch current weather for a city.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "city": {"type": "string", "description": "City name"},
                        },
                        "required": ["city"],
                    },
                },
            }
        ],
        "tool_choice": "auto",
        "temperature": 0.0,
        "max_tokens": 128,
    }
    st, data, dt = http_post_json(
        args.base_url, "/v1/chat/completions", payload, args.api_key, args.timeout, args.insecure
    )
    msg = extract_choice_message(data)
    tcs = msg.get("tool_calls") or []
    ok = False
    detail = f"HTTP {st}, tool_calls={len(tcs)}"
    if st == 200 and isinstance(tcs, list) and tcs:
        fn = tcs[0].get("function") or {}
        fn_name = str(fn.get("name") or "")
        fn_args_raw = fn.get("arguments")
        try:
            fn_args = json.loads(fn_args_raw) if isinstance(fn_args_raw, str) else fn_args_raw
            city_ok = isinstance(fn_args, dict) and "tokyo" in json.dumps(fn_args).lower()
            ok = fn_name == "get_weather" and city_ok
            detail = f"fn={fn_name!r}, args={fn_args!r}"
        except (TypeError, json.JSONDecodeError) as exc:
            detail = f"invalid tool JSON arguments: {exc}"
    return _check_entry("tool_calling", ok, detail), {"tool_call_latency_s": round(dt, 4)}


def run_suite_tp2(args: argparse.Namespace, model: str) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    mst, parsed = scrape_metrics(args.metrics_url, args.api_key, 10.0, args.insecure)
    rt_info = extract_rt_info(parsed)
    checks.append(_check_entry("metrics_http_200", mst == 200, f"HTTP {mst}"))
    checks.append(_check_entry("sm75_rt_info_tp2", rt_info.get("tp") == "2", f"rt_info={rt_info}"))

    smoke_checks, smoke_metrics = _run_greedy_math_and_smoke(args, model)
    checks.extend(smoke_checks)
    tc_check, tc_metrics = _run_tool_call_check(args, model)
    checks.append(tc_check)

    # Measure C=4 aggregate throughput on matching workload so dp2tp2 can compute exact >=1.75x ratio.
    shared_prefix = build_prompt_tokens(1536, shared_prefix=f"[tp2-bench-{args.seed}] ", seed=args.seed)
    bench_prompts = [
        f"{shared_prefix}\nRequest variant #{i}: elaborate in 180 words on scheduler fairness."
        for i in range(4)
    ]

    def _call_tp2_stream(prompt_text: str) -> dict[str, Any]:
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt_text}],
            "temperature": 0.0,
            "max_tokens": 192,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        return http_post_sse(
            args.base_url, "/v1/chat/completions", payload, args.api_key, args.timeout, args.insecure
        )

    t0 = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        bench_res = list(pool.map(_call_tp2_stream, bench_prompts))
    wall_s = max(1e-6, time.monotonic() - t0)
    ok_b = sum(1 for r in bench_res if r["status"] == 200 and not r["error"])
    total_comp = sum(int(r["completion_tokens"]) for r in bench_res)
    agg_tps = total_comp / wall_s
    checks.append(_check_entry("tp2_c4_stream_ok", ok_b == 4, f"{ok_b}/4 ok, agg_tps={agg_tps:.2f}"))

    return _suite_result(
        "tp2",
        checks,
        {"rt_info": rt_info, **smoke_metrics, **tc_metrics, "agg_tps": round(agg_tps, 2), "c4_wall_s": round(wall_s, 3)},
    )


def run_suite_dp2tp2(args: argparse.Namespace, model: str) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    mst0, parsed0 = scrape_metrics(args.metrics_url, args.api_key, 10.0, args.insecure)
    rt_info = extract_rt_info(parsed0)
    checks.append(_check_entry("metrics_http_200", mst0 == 200, f"HTTP {mst0}"))
    checks.append(_check_entry("sm75_rt_info_dp2", rt_info.get("dp") == "2", f"rt_info={rt_info}"))

    prefix_hits_0 = metric_sum(parsed0, "vllm:prefix_cache_hits_total") or 0.0
    cached_tok_0 = metric_sum(parsed0, "vllm:prompt_tokens_cached_total") or 0.0
    queries_0 = metric_sum(parsed0, "vllm:prefix_cache_queries_total") or 0.0

    shared_prefix = build_prompt_tokens(1536, shared_prefix=f"[dp2-shared-{args.seed}] ", seed=args.seed)
    prompts = [
        f"{shared_prefix}\nRequest variant #{i}: elaborate in 180 words on scheduler fairness."
        for i in range(4)
    ]

    active_flag = threading.Event()
    active_flag.set()
    poll_samples: list[dict[str, float | None]] = []

    def poller() -> None:
        for _ in range(args.dp_polls):
            if not active_flag.is_set() and len(poll_samples) >= args.dp_polls:
                break
            st_p, pm = scrape_metrics(args.metrics_url, args.api_key, 5.0, args.insecure)
            if st_p == 200:
                poll_samples.append(
                    {
                        "running": metric_sum(pm, "vllm:num_requests_running"),
                        "kv_usage": metric_max(pm, "vllm:kv_cache_usage_perc"),
                        "active_phase": 1.0 if active_flag.is_set() else 0.0,
                    }
                )
            time.sleep(max(0.01, args.dp_poll_interval))

    poll_thread = threading.Thread(target=poller, daemon=True)
    poll_thread.start()

    def call_stream(prompt_text: str) -> dict[str, Any]:
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt_text}],
            "temperature": 0.0,
            "max_tokens": 192,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        return http_post_sse(
            args.base_url, "/v1/chat/completions", payload, args.api_key, args.timeout, args.insecure
        )

    t0 = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(call_stream, prompts))
    wall_s = max(1e-6, time.monotonic() - t0)
    active_flag.clear()
    poll_thread.join(timeout=max(5.0, args.dp_polls * args.dp_poll_interval + 2.0))

    ok_streams = sum(1 for r in results if r["status"] == 200 and not r["error"])
    total_comp_tokens = sum(int(r["completion_tokens"]) for r in results)
    agg_tps = total_comp_tokens / wall_s
    checks.append(_check_entry("concurrent_4_streams_ok", ok_streams == 4, f"{ok_streams}/4 ok"))

    active_samples = [s for s in poll_samples if s["active_phase"] == 1.0]
    running_vals = [float(s["running"]) for s in active_samples if s["running"] is not None]
    kv_vals = [float(s["kv_usage"]) for s in active_samples if s["kv_usage"] is not None]
    saw_running = any(v > 0.0 for v in running_vals)
    running_flaps = 0
    for idx, val in enumerate(running_vals):
        if idx > 0 and val == 0.0 and any(v > 0.0 for v in running_vals[:idx]) and any(v > 0.0 for v in running_vals[idx + 1 :]):
            running_flaps += 1
    kv_flaps = 0
    for idx, val in enumerate(kv_vals):
        if idx > 0 and val == 0.0 and any(v > 0.0 for v in kv_vals[:idx]) and any(v > 0.0 for v in kv_vals[idx + 1 :]):
            kv_flaps += 1

    checks.append(_check_entry("metrics_polled_20x", len(poll_samples) >= args.dp_polls, f"polls={len(poll_samples)}/{args.dp_polls}"))
    checks.append(_check_entry("dp_saw_active_running", saw_running, f"running_samples={running_vals[:10]}"))
    checks.append(_check_entry("dp_running_no_flap_zero", running_flaps == 0, f"running_flaps={running_flaps}"))
    checks.append(_check_entry("dp_kv_no_flap_zero", kv_flaps == 0, f"kv_flaps={kv_flaps}"))

    # Prefix affinity repeat wave using the same shared prefix.
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        repeat_res = list(pool.map(call_stream, prompts[:2]))
    repeat_ok = sum(1 for r in repeat_res if r["status"] == 200 and not r["error"])
    checks.append(_check_entry("prefix_repeat_ok", repeat_ok == 2, f"{repeat_ok}/2 ok"))

    _, parsed1 = scrape_metrics(args.metrics_url, args.api_key, 10.0, args.insecure)
    hits_delta = (metric_sum(parsed1, "vllm:prefix_cache_hits_total") or 0.0) - prefix_hits_0
    cached_delta = (metric_sum(parsed1, "vllm:prompt_tokens_cached_total") or 0.0) - cached_tok_0
    queries_delta = (metric_sum(parsed1, "vllm:prefix_cache_queries_total") or 0.0) - queries_0
    prefix_ok = (hits_delta > 0.0) or (cached_delta > 0.0)
    checks.append(
        _check_entry(
            "dp_prefix_affinity",
            prefix_ok,
            f"hits_delta={hits_delta:.0f}, cached_tok_delta={cached_delta:.0f}, queries_delta={queries_delta:.0f}",
        )
    )

    tp2_ratio: float | None = None
    c8_agg_tps: float | None = None
    if args.tp2_tps and args.tp2_tps > 0:
        # Apples-to-apples per-island saturation (B=4/island -> C=8 across 2 distinct prefixes
        # so both DP islands saturate simultaneously, matching TP=2's B=4 benchmark).
        p_a = build_prompt_tokens(1536, shared_prefix=f"[dp2-sat-A-{args.seed}] ", seed=args.seed + 101)
        p_b = build_prompt_tokens(1536, shared_prefix=f"[dp2-sat-B-{args.seed}] ", seed=args.seed + 202)
        sat_prompts = [
            f"{p_a if i % 2 == 0 else p_b}\nIsland saturation req #{i}: elaborate in 180 words on GPU scheduling."
            for i in range(8)
        ]
        t_sat = time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            sat_res = list(pool.map(call_stream, sat_prompts))
        sat_wall_s = max(1e-6, time.monotonic() - t_sat)
        sat_ok = sum(1 for r in sat_res if r["status"] == 200 and not r["error"])
        sat_tokens = sum(int(r["completion_tokens"]) for r in sat_res)
        c8_agg_tps = sat_tokens / sat_wall_s
        tp2_ratio = c8_agg_tps / args.tp2_tps
        checks.append(
            _check_entry(
                "dp_throughput_vs_tp2_1_75x",
                sat_ok == 8 and tp2_ratio >= 1.75,
                f"c8_ok={sat_ok}/8, agg_tps={c8_agg_tps:.2f} (c4={agg_tps:.2f}), tp2_tps={args.tp2_tps:.2f}, ratio={tp2_ratio:.2f}x",
            )
        )

    return _suite_result(
        "dp2tp2",
        checks,
        {
            "rt_info": rt_info,
            "polls": len(poll_samples),
            "running_flaps": running_flaps,
            "kv_flaps": kv_flaps,
            "total_completion_tokens": total_comp_tokens,
            "c8_agg_tps": round(c8_agg_tps, 2) if c8_agg_tps is not None else None,
            "wall_s": round(wall_s, 4),
            "agg_tps": round(agg_tps, 2),
            "tp2_tps_baseline": args.tp2_tps,
            "tp2_speedup_ratio": round(tp2_ratio, 3) if tp2_ratio is not None else None,
            "prefix_hits_delta": hits_delta,
            "cached_tokens_delta": cached_delta,
        },
    )


def run_suite_tp4_variant(args: argparse.Namespace, model: str, suite_name: str) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    mst0, parsed0 = scrape_metrics(args.metrics_url, args.api_key, 10.0, args.insecure)
    rt_info = extract_rt_info(parsed0)
    checks.append(_check_entry("metrics_http_200", mst0 == 200, f"HTTP {mst0}"))
    checks.append(_check_entry("sm75_rt_info_tp4", rt_info.get("tp") == "4", f"rt_info={rt_info}"))

    drafts_0 = metric_sum(parsed0, "vllm:spec_decode_num_drafts_total") or 0.0
    draft_tok_0 = metric_sum(parsed0, "vllm:spec_decode_num_draft_tokens_total") or 0.0
    accepted_0 = metric_sum(parsed0, "vllm:spec_decode_num_accepted_tokens_total") or 0.0

    # Greedy determinism parity (same prompt twice -> identical final answer 882).
    det_prompt = "Compute 29 * 31 - 17 exactly. Reply with only Answer: <int>."
    det_payload = {
        "model": model,
        "messages": [{"role": "user", "content": det_prompt}],
        "temperature": 0.0,
        "max_tokens": 512,
    }
    st1, d1, dt1 = http_post_json(
        args.base_url, "/v1/chat/completions", det_payload, args.api_key, args.timeout, args.insecure
    )
    st2, d2, dt2 = http_post_json(
        args.base_url, "/v1/chat/completions", det_payload, args.api_key, args.timeout, args.insecure
    )
    t1, t2 = extract_choice_text(d1).strip(), extract_choice_text(d2).strip()
    ok_g, why_g = check_not_garbled(t1, min_chars=3)
    both_882 = ("882" in t1) and ("882" in t2)
    checks.append(
        _check_entry(
            "greedy_determinism_and_math",
            st1 == 200 and st2 == 200 and ok_g and both_882 and t1 == t2,
            f"st=({st1},{st2}), equal={t1 == t2}, both_882={both_882}, {why_g}, r1={t1[:60]!r}, r2={t2[:60]!r}",
        )
    )

    # Concurrent C=4 smoke to stress collectives / P2P / dual-RC path.
    def fire(idx: int) -> tuple[int, bool]:
        pl = {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": f"Worker {idx}: write a single concise sentence describing memory bandwidth.",
                }
            ],
            "temperature": 0.0,
            "max_tokens": 64,
        }
        st, data, _ = http_post_json(
            args.base_url, "/v1/chat/completions", pl, args.api_key, args.timeout, args.insecure
        )
        ok, _ = check_not_garbled(extract_choice_text(data), min_chars=8)
        return st, ok

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        conc_res = list(pool.map(fire, range(4)))
    conc_ok = sum(1 for st, ok in conc_res if st == 200 and ok)
    checks.append(_check_entry("concurrent_c4_stability", conc_ok == 4, f"{conc_ok}/4 ok"))

    _, parsed1 = scrape_metrics(args.metrics_url, args.api_key, 10.0, args.insecure)
    spec_method = rt_info.get("spec_method", "off")
    drafts_delta = (metric_sum(parsed1, "vllm:spec_decode_num_drafts_total") or 0.0) - drafts_0
    draft_tok_delta = (metric_sum(parsed1, "vllm:spec_decode_num_draft_tokens_total") or 0.0) - draft_tok_0
    accepted_delta = (metric_sum(parsed1, "vllm:spec_decode_num_accepted_tokens_total") or 0.0) - accepted_0
    if spec_method and spec_method.lower() not in ("off", "none"):
        spec_ok = drafts_delta > 0 and accepted_delta >= 0 and accepted_delta <= draft_tok_delta
        checks.append(
            _check_entry(
                "speculative_accounting",
                spec_ok,
                f"method={spec_method}, drafts={drafts_delta:.0f}, draft_tok={draft_tok_delta:.0f}, accepted={accepted_delta:.0f}",
            )
        )
    else:
        checks.append(_check_entry("speculative_accounting", True, "spec_method=off (skipped)"))

    hst, _ = http_get_text(args.base_url.rstrip("/") + "/health", args.api_key, 10.0, args.insecure)
    checks.append(_check_entry("post_run_health", hst == 200, f"HTTP {hst}"))

    return _suite_result(
        suite_name,
        checks,
        {
            "rt_info": rt_info,
            "env_nccl_p2p_disable": os.environ.get("NCCL_P2P_DISABLE"),
            "det_latencies_s": [round(dt1, 4), round(dt2, 4)],
            "spec_method": spec_method,
            "spec_drafts_delta": drafts_delta,
            "spec_draft_tokens_delta": draft_tok_delta,
            "spec_accepted_delta": accepted_delta,
        },
    )


def run_suite_vision(args: argparse.Namespace, model: str) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    red_uri = make_solid_png_data_uri(32, 32, (255, 0, 0))
    blue_uri = make_solid_png_data_uri(32, 32, (0, 0, 255))
    barrier = threading.Barrier(2, timeout=10.0)

    def send_vision(label: str, uri: str) -> tuple[str, int, str, float]:
        payload = {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "What is the dominant solid color of this image? Reply with one word (e.g. red or blue).",
                        },
                        {"type": "image_url", "image_url": {"url": uri}},
                    ],
                }
            ],
            "temperature": 0.0,
            "max_tokens": 32,
        }
        try:
            barrier.wait()
        except threading.BrokenBarrierError:
            pass
        st, data, dt = http_post_json(
            args.base_url, "/v1/chat/completions", payload, args.api_key, args.timeout, args.insecure
        )
        return label, st, extract_choice_text(data).strip(), dt

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futures = [
            pool.submit(send_vision, "red", red_uri),
            pool.submit(send_vision, "blue", blue_uri),
        ]
        results = dict((r[0], r) for r in (f.result() for f in futures))

    _, st_r, txt_r, dt_r = results["red"]
    _, st_b, txt_b, dt_b = results["blue"]
    low_r, low_b = txt_r.lower(), txt_b.lower()
    checks.append(_check_entry("vision_both_http_200", st_r == 200 and st_b == 200, f"red={st_r}, blue={st_b}"))
    checks.append(_check_entry("vision_distinct_answers", bool(low_r) and bool(low_b) and low_r != low_b, f"red={txt_r!r}, blue={txt_b!r}"))
    red_ok = ("red" in low_r or "红" in txt_r) and ("blue" not in low_r and "蓝" not in txt_r)
    blue_ok = ("blue" in low_b or "蓝" in txt_b) and ("red" not in low_b and "红" not in txt_b)
    checks.append(_check_entry("vision_red_accurate", red_ok, f"reply={txt_r!r}"))
    checks.append(_check_entry("vision_blue_accurate", blue_ok, f"reply={txt_b!r}"))

    hst, _ = http_get_text(args.base_url.rstrip("/") + "/health", args.api_key, 10.0, args.insecure)
    checks.append(_check_entry("post_vision_health", hst == 200, f"HTTP {hst}"))

    return _suite_result(
        "vision",
        checks,
        {
            "red_reply": txt_r,
            "blue_reply": txt_b,
            "red_latency_s": round(dt_r, 4),
            "blue_latency_s": round(dt_b, 4),
            "image_size": "32x32",
        },
    )


def _wait_running_zero(args: argparse.Namespace) -> tuple[bool, float, float | None]:
    t0 = time.monotonic()
    last_val: float | None = None
    while True:
        st, parsed = scrape_metrics(args.metrics_url, args.api_key, 5.0, args.insecure)
        if st == 200:
            val = metric_sum(parsed, "vllm:num_requests_running")
            last_val = val
            if val is not None and val == 0.0:
                return True, time.monotonic() - t0, last_val
        elapsed = time.monotonic() - t0
        if elapsed >= args.cancel_max_wait:
            return False, elapsed, last_val
        time.sleep(0.05)


def run_suite_cancel(args: argparse.Namespace, model: str) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    timings: dict[str, float] = {}

    for mode, stream in (("sse", True), ("non_stream", False)):
        long_prompt = build_prompt_tokens(
            26624,
            salt=make_salt(f"cancel-{mode}", args.seed),
            seed=args.seed + (1 if stream else 2),
        )
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": long_prompt}],
            "temperature": 0.0,
            "max_tokens": 256,
            "stream": stream,
        }
        send_dt = _force_disconnect_post(
            args.base_url,
            "/v1/chat/completions",
            payload,
            api_key=args.api_key,
            delay_s=args.cancel_delay,
            insecure=args.insecure,
        )
        returned_zero, wait_s, last_running = _wait_running_zero(args)
        timings[f"{mode}_disconnect_after_s"] = round(send_dt, 4)
        timings[f"{mode}_drain_s"] = round(wait_s, 4)
        checks.append(
            _check_entry(
                f"cancel_{mode}_drain_lt_{args.cancel_max_wait}s",
                returned_zero and wait_s < args.cancel_max_wait,
                f"drain={wait_s:.3f}s, last_running={last_running}",
            )
        )

    # Canary request confirming server remains healthy post-cancel.
    canary = {
        "model": model,
        "messages": [{"role": "user", "content": "Reply with OK."}],
        "temperature": 0.0,
        "max_tokens": 16,
    }
    st, data, dt = http_post_json(
        args.base_url, "/v1/chat/completions", canary, args.api_key, args.timeout, args.insecure
    )
    checks.append(
        _check_entry("post_cancel_canary", st == 200 and bool(extract_choice_text(data).strip()), f"HTTP {st}, {dt*1000:.1f}ms")
    )

    return _suite_result("cancel", checks, timings)


def run_suite_soak(args: argparse.Namespace, model: str) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    duration_s = max(0.5, float(args.soak_minutes) * 60.0)
    deadline = time.monotonic() + duration_s
    lengths = (2048, 4096, 8192, 16384, 32768)
    shared_prefixes = [
        build_prompt_tokens(1024, shared_prefix=f"[soak-shared-{i}-{args.seed}] ", seed=args.seed + i)
        for i in range(2)
    ]

    lock = threading.Lock()
    latencies: list[tuple[float, float]] = []  # (monotonic_t, elapsed_s)
    errors_5xx = 0
    errors_other = 0
    completed = 0
    aborted = 0
    req_counter = 0
    kv_samples: list[float] = []
    hit_rates: list[float] = []

    stop_poll = threading.Event()
    _, m0 = scrape_metrics(args.metrics_url, args.api_key, 5.0, args.insecure)
    q0 = metric_sum(m0, "vllm:prefix_cache_queries_total") or 0.0
    h0 = metric_sum(m0, "vllm:prefix_cache_hits_total") or 0.0

    def poll_loop() -> None:
        interval = min(2.0, max(0.05, duration_s / 10.0))
        while not stop_poll.is_set():
            st, pm = scrape_metrics(args.metrics_url, args.api_key, 5.0, args.insecure)
            if st == 200:
                kv = metric_max(pm, "vllm:kv_cache_usage_perc")
                if kv is not None:
                    kv_samples.append(kv)
                q_now = metric_sum(pm, "vllm:prefix_cache_queries_total")
                h_now = metric_sum(pm, "vllm:prefix_cache_hits_total")
                if q_now is not None and h_now is not None and (q_now - q0) > 0:
                    hit_rates.append((h_now - h0) / (q_now - q0))
            stop_poll.wait(interval)

    poll_thread = threading.Thread(target=poll_loop, daemon=True)
    poll_thread.start()

    def worker(worker_id: int) -> None:
        nonlocal errors_5xx, errors_other, completed, aborted, req_counter
        while time.monotonic() < deadline:
            with lock:
                req_idx = req_counter
                req_counter += 1
            prompt_len = lengths[req_idx % len(lengths)]
            use_shared = (req_idx % 2) == 0
            intentional_abort = (req_idx % 10) == 9
            if use_shared:
                prefix = shared_prefixes[req_idx % len(shared_prefixes)]
                prompt = build_prompt_tokens(
                    prompt_len,
                    shared_prefix=prefix,
                    seed=args.seed + req_idx,
                )
            else:
                prompt = build_prompt_tokens(
                    prompt_len,
                    salt=make_salt(f"soak-{worker_id}-{req_idx}", args.seed),
                    seed=args.seed + req_idx,
                )
            payload = {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.0,
                "max_tokens": 96,
                "stream": True,
                "stream_options": {"include_usage": True},
            }
            res = http_post_sse(
                args.base_url,
                "/v1/chat/completions",
                payload,
                args.api_key,
                timeout=args.timeout,
                insecure=args.insecure,
                abort_after_s=0.25 if intentional_abort else None,
            )
            with lock:
                if res["status"] >= 500:
                    errors_5xx += 1
                elif res["aborted"]:
                    aborted += 1
                elif res["status"] == 200 and not res["error"]:
                    completed += 1
                    latencies.append((time.monotonic(), float(res["elapsed_s"])))
                else:
                    errors_other += 1

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(worker, wid) for wid in range(4)]
        for f in futs:
            f.result()

    stop_poll.set()
    poll_thread.join(timeout=5.0)

    # Check post-soak idle return.
    idle_ok, idle_wait_s, last_running = _wait_running_zero(args)

    lat_values = [x[1] for x in sorted(latencies, key=lambda pair: pair[0])]
    mid = len(lat_values) // 2
    if mid >= 1:
        early, late = lat_values[:mid], lat_values[mid:]
        p50_early, p50_late = percentile(early, 50.0), percentile(late, 50.0)
        p99_early, p99_late = percentile(early, 99.0), percentile(late, 99.0)
        p50_signed = ((p50_late - p50_early) / p50_early * 100.0) if p50_early > 0.0 else 0.0
        p99_signed = ((p99_late - p99_early) / p99_early * 100.0) if p99_early > 0.0 else 0.0
        p50_drift = max(0.0, p50_signed)
        p99_drift = max(0.0, p99_signed)
    else:
        p50_early = p50_late = p99_early = p99_late = 0.0
        p50_signed = p99_signed = 0.0
        p50_drift = p99_drift = 0.0

    checks.append(_check_entry("soak_zero_5xx", errors_5xx == 0, f"errors_5xx={errors_5xx}"))
    checks.append(_check_entry("soak_zero_other_errors", errors_other == 0, f"errors_other={errors_other}"))
    checks.append(_check_entry("soak_completed_nonzero", completed > 0, f"completed={completed}, aborted={aborted}, other_err={errors_other}"))
    checks.append(_check_entry("soak_p50_drift_lt_5pct", p50_drift < 5.0, f"early={p50_early:.4f}s, late={p50_late:.4f}s, delta={p50_signed:+.2f}%"))
    checks.append(_check_entry("soak_p99_drift_lt_5pct", p99_drift < 5.0, f"early={p99_early:.4f}s, late={p99_late:.4f}s, delta={p99_signed:+.2f}%"))
    checks.append(_check_entry("soak_post_idle_zero", idle_ok, f"wait={idle_wait_s:.3f}s, last_running={last_running}"))

    return _suite_result(
        "soak",
        checks,
        {
            "duration_s": round(duration_s, 2),
            "completed": completed,
            "aborted": aborted,
            "errors_5xx": errors_5xx,
            "errors_other": errors_other,
            "p50_early_s": round(p50_early, 4),
            "p50_late_s": round(p50_late, 4),
            "p50_drift_pct": round(p50_drift, 3),
            "p99_early_s": round(p99_early, 4),
            "p99_late_s": round(p99_late, 4),
            "p99_drift_pct": round(p99_drift, 3),
            "kv_usage_max": round(max(kv_samples), 4) if kv_samples else None,
            "kv_usage_avg": round(statistics.mean(kv_samples), 4) if kv_samples else None,
            "prefix_hit_rate_last": round(hit_rates[-1], 4) if hit_rates else None,
            "idle_wait_s": round(idle_wait_s, 4),
        },
    )


def _extract_fp8_baseline_metrics(base_doc: Any) -> dict[str, Any]:
    """Extract fp8_int8 metrics from either a full matrix JSON report, suite object, or flat dict."""
    if not isinstance(base_doc, dict):
        return {}
    results = base_doc.get("results")
    if isinstance(results, list):
        for entry in results:
            if (
                isinstance(entry, dict)
                and entry.get("suite") == "fp8_int8"
                and isinstance(entry.get("metrics"), dict)
            ):
                return entry["metrics"]
        return {}
    if isinstance(base_doc.get("metrics"), dict):
        return base_doc["metrics"]
    return base_doc


def run_suite_fp8_int8(args: argparse.Namespace, model: str) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    bench: dict[str, Any] = {}

    def run_decode_wave(concurrency: int, tag: str) -> tuple[float, int, list[dict[str, Any]]]:
        def one(i: int) -> dict[str, Any]:
            prompt = build_prompt_tokens(256, salt=make_salt(f"fp8-{tag}-{i}", args.seed), seed=args.seed + i)
            return http_post_sse(
                args.base_url,
                "/v1/chat/completions",
                {
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.0,
                    "max_tokens": 128,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                },
                args.api_key,
                args.timeout,
                args.insecure,
            )

        t0 = time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
            res = list(pool.map(one, range(concurrency)))
        wall = max(1e-6, time.monotonic() - t0)
        ok = sum(1 for r in res if r["status"] == 200 and not r["error"])
        toks = sum(int(r["completion_tokens"]) for r in res)
        return toks / wall, ok, res

    # Brief warmup so P8->P0 clock ramp-up / first CUDA graph replay does not skew M=1 timing.
    http_post_sse(
        args.base_url,
        "/v1/chat/completions",
        {
            "model": model,
            "messages": [{"role": "user", "content": "Warmup: reply ok."}],
            "temperature": 0.0,
            "max_tokens": 16,
            "stream": True,
        },
        args.api_key,
        args.timeout,
        args.insecure,
    )

    m1_tps, m1_ok, m1_res = run_decode_wave(1, "m1")
    m4_tps, m4_ok, m4_res = run_decode_wave(4, "m4")
    bench["decode_m1_tps"] = round(m1_tps, 2)
    bench["decode_m4_agg_tps"] = round(m4_tps, 2)
    checks.append(_check_entry("fp8_decode_m1_ok", m1_ok == 1, f"{m1_ok}/1 ok, {m1_tps:.2f} tok/s"))
    checks.append(_check_entry("fp8_decode_m4_ok", m4_ok == 4, f"{m4_ok}/4 ok, {m4_tps:.2f} agg tok/s"))

    for tier_name, tok_len in (("4k", 4096), ("16k", 16384)):
        prompt = build_prompt_tokens(tok_len, salt=make_salt(f"fp8-prefill-{tier_name}", args.seed), seed=args.seed)
        res = http_post_sse(
            args.base_url,
            "/v1/chat/completions",
            {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.0,
                "max_tokens": 32,
                "stream": True,
                "stream_options": {"include_usage": True},
            },
            args.api_key,
            args.timeout,
            args.insecure,
        )
        ttft = res["ttft_s"] or res["elapsed_s"]
        eff_prompt_tok = res["prompt_tokens"] or tok_len
        ptps = eff_prompt_tok / max(1e-6, ttft)
        bench[f"prefill_{tier_name}_tps"] = round(ptps, 2)
        bench[f"prefill_{tier_name}_ttft_s"] = round(ttft, 4)
        checks.append(
            _check_entry(
                f"fp8_prefill_{tier_name}_ok",
                res["status"] == 200 and not res["error"],
                f"HTTP {res['status']}, {ptps:.2f} tok/s, TTFT={ttft*1000:.1f}ms",
            )
        )

    # Zero-garble + greedy parity output capture.
    parity_prompt = "Compute 19 * 19 + 39 exactly. Reply with only Answer: <int>."
    p_payload = {
        "model": model,
        "messages": [{"role": "user", "content": parity_prompt}],
        "temperature": 0.0,
        "max_tokens": 512,
    }
    st1, d1, _ = http_post_json(
        args.base_url, "/v1/chat/completions", p_payload, args.api_key, args.timeout, args.insecure
    )
    st2, d2, _ = http_post_json(
        args.base_url, "/v1/chat/completions", p_payload, args.api_key, args.timeout, args.insecure
    )
    out1, out2 = extract_choice_text(d1).strip(), extract_choice_text(d2).strip()
    garble_ok, garble_why = check_not_garbled(out1, min_chars=3)
    checks.append(
        _check_entry(
            "fp8_zero_garble_and_greedy_parity",
            st1 == 200 and st2 == 200 and garble_ok and out1 == out2 and "400" in out1,
            f"parity={out1 == out2}, has_400={'400' in out1}, {garble_why}",
        )
    )
    bench["greedy_output"] = out1

    # Check decode outputs aren't garbled either.
    all_dec_ok = all(check_not_garbled(r["text"], min_chars=4)[0] for r in (m1_res + m4_res))
    checks.append(_check_entry("fp8_decode_outputs_clean", all_dec_ok, f"all_clean={all_dec_ok}"))

    if args.baseline_json is not None:
        base_doc = json.loads(args.baseline_json.read_text(encoding="utf-8"))
        base_metrics = _extract_fp8_baseline_metrics(base_doc)
        deltas: dict[str, float] = {}
        for key in ("decode_m1_tps", "decode_m4_agg_tps", "prefill_4k_tps", "prefill_16k_tps"):
            bval = base_metrics.get(key)
            cval = bench.get(key)
            if isinstance(bval, (int, float)) and not isinstance(bval, bool) and bval > 0 and isinstance(cval, (int, float)):
                deltas[f"{key}_ratio"] = round(cval / bval, 4)
        has_greedy = isinstance(base_metrics.get("greedy_output"), str)
        comparable_count = len(deltas) + (1 if has_greedy else 0)
        checks.append(
            _check_entry(
                "fp8_baseline_comparable_keys",
                comparable_count > 0,
                f"ratio_keys={sorted(deltas.keys())}, has_greedy={has_greedy}",
            )
        )
        bench["baseline_comparison"] = deltas
        if has_greedy:
            base_out = base_metrics["greedy_output"].strip()
            same = base_out == out1
            both_400 = ("400" in base_out) and ("400" in out1)
            bench["baseline_greedy_match"] = same
            bench["baseline_both_400"] = both_400
            checks.append(
                _check_entry(
                    "fp8_baseline_greedy_match",
                    same or both_400,
                    f"exact_match={same}, both_400={both_400}, cur={out1[:50]!r}, base={base_out[:50]!r}",
                )
            )

    return _suite_result("fp8_int8", checks, bench)


def run_suite(name: str, args: argparse.Namespace, model: str) -> dict[str, Any]:
    if name == "tp2":
        return run_suite_tp2(args, model)
    if name == "dp2tp2":
        return run_suite_dp2tp2(args, model)
    if name in ("tp4", "nop2p", "dualrc"):
        return run_suite_tp4_variant(args, model, name)
    if name == "vision":
        return run_suite_vision(args, model)
    if name == "cancel":
        return run_suite_cancel(args, model)
    if name == "soak":
        return run_suite_soak(args, model)
    if name == "fp8_int8":
        return run_suite_fp8_int8(args, model)
    raise ValueError(f"unknown suite: {name}")


class _SelfTestState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.tp = 2
        self.dp = 1
        self.running = 0
        self.kv_usage = 0.0
        self.queries = 0
        self.hits = 0
        self.drafts = 0
        self.draft_tokens = 0
        self.accepted = 0
        self.spec_method = "dflash2"
        self.seen_prefixes: set[str] = set()


class _ThreadedHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def _make_mock_handler(state: _SelfTestState) -> type[http.server.BaseHTTPRequestHandler]:
    class MockHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, code: int, obj: Any) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            if self.path.startswith("/health"):
                self._send_json(200, {"status": "ok", "engine_runtime": "sm75-rt"})
                return
            if self.path.startswith("/v1/models"):
                self._send_json(200, {"data": [{"id": "mock-sm75-model", "max_model_len": 131072}]})
                return
            if self.path.startswith("/metrics"):
                with state.lock:
                    text = (
                        f'sm75_rt_info{{arch="qwen4_moe_35b_a3b",dcp="2",dp="{state.dp}",engine="0",ep="2",kv_dtype="nvfp4",metrics_version="3",model_name="mock",quant="nvfp4_mixed",runtime="sm75-rt",spec_method="{state.spec_method}",tp="{state.tp}",version="v0.2.2-ultra"}} 1\n'
                        f'vllm:num_requests_running{{engine="0",model_name="mock"}} {state.running}\n'
                        f'vllm:kv_cache_usage_perc{{engine="0",model_name="mock"}} {state.kv_usage:.4f}\n'
                        f'vllm:prefix_cache_queries_total{{engine="0",model_name="mock"}} {state.queries}\n'
                        f'vllm:prefix_cache_hits_total{{engine="0",model_name="mock"}} {state.hits}\n'
                        f'vllm:spec_decode_num_drafts_total{{engine="0",model_name="mock"}} {state.drafts}\n'
                        f'vllm:spec_decode_num_draft_tokens_total{{engine="0",model_name="mock"}} {state.draft_tokens}\n'
                        f'vllm:spec_decode_num_accepted_tokens_total{{engine="0",model_name="mock"}} {state.accepted}\n'
                    )
                raw = text.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length") or "0")
            body = self.rfile.read(length) if length else b"{}"
            req = json.loads(body.decode("utf-8"))
            msgs = req.get("messages") or []
            content = msgs[-1].get("content", "") if msgs else ""
            stream = bool(req.get("stream"))
            tools = req.get("tools") or []

            with state.lock:
                state.running += 1
                state.kv_usage = min(0.85, 0.12 * state.running)
                state.drafts += 2
                state.draft_tokens += 14
                state.accepted += 10
                if isinstance(content, str):
                    sig = content[:120]
                    state.queries += 1
                    if sig in state.seen_prefixes:
                        state.hits += 1
                    else:
                        state.seen_prefixes.add(sig)

            try:
                if tools:
                    resp = {
                        "id": "mock-tc",
                        "choices": [
                            {
                                "message": {
                                    "role": "assistant",
                                    "content": None,
                                    "tool_calls": [
                                        {
                                            "id": "call_1",
                                            "type": "function",
                                            "function": {
                                                "name": "get_weather",
                                                "arguments": json.dumps({"city": "Tokyo"}),
                                            },
                                        }
                                    ],
                                }
                            }
                        ],
                    }
                    self._send_json(200, resp)
                    return

                if isinstance(content, list):
                    img_url = ""
                    for part in content:
                        if isinstance(part, dict) and part.get("type") == "image_url":
                            img_url = part.get("image_url", {}).get("url", "")
                    b64 = img_url.split(",", 1)[-1] if "," in img_url else ""
                    png = base64.b64decode(b64) if b64 else b""
                    # Decode center pixel from uncompressed RGB scanline inside IDAT.
                    ans = "unknown"
                    pos = 8
                    while pos + 8 <= len(png):
                        ln = struct.unpack(">I", png[pos : pos + 4])[0]
                        ct = png[pos + 4 : pos + 8]
                        dt = png[pos + 8 : pos + 8 + ln]
                        pos += 12 + ln
                        if ct == b"IDAT":
                            raw_px = zlib.decompress(dt)
                            r, g, b = raw_px[1], raw_px[2], raw_px[3]
                            ans = "red" if (r > g and r > b) else "blue" if (b > r and b > g) else "other"
                            break
                    time.sleep(0.05)
                    self._send_json(
                        200,
                        {"choices": [{"message": {"role": "assistant", "content": ans}}]},
                    )
                    return

                text_in = str(content)
                if "17 * 23 + 19" in text_in:
                    answer = "410"
                elif "29 * 31 - 17" in text_in:
                    answer = "Answer: 882"
                elif "19 * 19 + 39" in text_in:
                    answer = "The exact value is 400."
                else:
                    answer = "Paged KV caching allocates fixed-size memory blocks dynamically to eliminate contiguous reservation waste and improve concurrent throughput."

                if stream:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()
                    words = answer.split()
                    is_soak = ("soak-shared-" in text_in) or (len(text_in) > 7000 and "dp2-shared" not in text_in)
                    for idx, w in enumerate(words):
                        if "dp2-shared" in text_in or is_soak:
                            time.sleep(0.025)
                        else:
                            time.sleep(0.005)
                        tok = w if idx == 0 else " " + w
                        evt = f'data: {json.dumps({"choices": [{"delta": {"content": tok}}]})}\n\n'.encode("utf-8")
                        self.wfile.write(f"{len(evt):x}\r\n".encode("ascii") + evt + b"\r\n")
                        self.wfile.flush()
                    if "dp2-shared" in text_in:
                        time.sleep(0.35)
                    usage_obj = {"usage": {"prompt_tokens": max(16, len(text_in) // 4), "completion_tokens": len(words)}}
                    end_evt = f"data: {json.dumps(usage_obj)}\n\ndata: [DONE]\n\n".encode("utf-8")
                    self.wfile.write(f"{len(end_evt):x}\r\n".encode("ascii") + end_evt + b"\r\n0\r\n\r\n")
                    self.wfile.flush()
                else:
                    if "[salt-" in text_in and len(text_in) > 20000:
                        time.sleep(0.15)
                    self._send_json(
                        200,
                        {
                            "choices": [{"message": {"role": "assistant", "content": answer}}],
                            "usage": {"prompt_tokens": max(16, len(text_in) // 4), "completion_tokens": len(answer.split())},
                        },
                    )
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                return
            finally:
                with state.lock:
                    state.running = max(0, state.running - 1)
                    state.kv_usage = 0.0 if state.running == 0 else min(0.85, 0.12 * state.running)

    return MockHandler


def run_self_test() -> int:
    # 1. PNG generator sanity
    red_png = make_solid_png_bytes(32, 32, (255, 0, 0))
    blue_png = make_solid_png_bytes(32, 32, (0, 0, 255))
    assert red_png.startswith(b"\x89PNG\r\n\x1a\n") and red_png != blue_png
    assert make_solid_png_data_uri(32, 32, (255, 0, 0)).startswith("data:image/png;base64,")

    # 2. Prometheus parser sanity
    pm = parse_prometheus_text(
        '# HELP x y\nsm75_rt_info{tp="2",dp="2",spec_method="dflash2"} 1\nvllm:num_requests_running{engine="0"} 2\nvllm:num_requests_running{engine="1"} 1\n'
    )
    assert metric_sum(pm, "vllm:num_requests_running") == 3.0
    assert extract_rt_info(pm)["dp"] == "2"

    # 3. End-to-end mock server run across all 9 suites
    state = _SelfTestState()
    server = _ThreadedHTTPServer(("127.0.0.1", 0), _make_mock_handler(state))
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{port}"
    try:
        ns = argparse.Namespace(
            base_url=base_url,
            metrics_url=base_url + "/metrics",
            api_key=None,
            model="mock-sm75-model",
            timeout=15.0,
            insecure=False,
            seed=42,
            soak_minutes=0.05,
            tp2_tps=None,
            baseline_json=None,
            cancel_delay=0.05,
            cancel_max_wait=2.5,
            dp_polls=20,
            dp_poll_interval=0.02,
        )
        results = []
        state.tp, state.dp = 2, 1
        results.append(run_suite("tp2", ns, ns.model))
        state.tp, state.dp = 2, 2
        results.append(run_suite("dp2tp2", ns, ns.model))
        state.tp, state.dp = 4, 1
        results.append(run_suite("tp4", ns, ns.model))
        results.append(run_suite("nop2p", ns, ns.model))
        results.append(run_suite("dualrc", ns, ns.model))
        results.append(run_suite("vision", ns, ns.model))
        results.append(run_suite("cancel", ns, ns.model))
        results.append(run_suite("soak", ns, ns.model))
        fp8_res = run_suite("fp8_int8", ns, ns.model)
        results.append(fp8_res)

        # Verify --baseline-json round-trip against the script's own {"results": [...]} schema
        # and verify an empty baseline fails explicitly rather than passing vacuously.
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            wrapped_path = Path(tmpdir) / "baseline_wrapped.json"
            wrapped_path.write_text(
                json.dumps({"schema": "vllm-sm75-rt-v022-multi-tp-matrix-v1", "results": [fp8_res]}),
                encoding="utf-8",
            )
            ns_ab = argparse.Namespace(**{**vars(ns), "baseline_json": wrapped_path})
            fp8_ab = run_suite("fp8_int8", ns_ab, ns.model)
            assert fp8_ab["passed"], f"fp8_int8 wrapped baseline failed: {fp8_ab['checks']}"
            comp = fp8_ab["metrics"].get("baseline_comparison") or {}
            for k in (
                "decode_m1_tps_ratio",
                "decode_m4_agg_tps_ratio",
                "prefill_4k_tps_ratio",
                "prefill_16k_tps_ratio",
            ):
                assert k in comp and comp[k] > 0, f"missing baseline ratio {k}: {comp}"
            assert fp8_ab["metrics"].get("baseline_greedy_match") is True

            empty_path = Path(tmpdir) / "baseline_empty.json"
            empty_path.write_text(json.dumps({"results": []}), encoding="utf-8")
            ns_empty = argparse.Namespace(**{**vars(ns), "baseline_json": empty_path})
            fp8_empty = run_suite("fp8_int8", ns_empty, ns.model)
            assert not fp8_empty["passed"], "empty --baseline-json must fail explicitly"
            bad_ch = [c for c in fp8_empty["checks"] if c["name"] == "fp8_baseline_comparable_keys"]
            assert bad_ch and not bad_ch[0]["passed"]

        failed = [r for r in results if not r["passed"]]
        if failed:
            for r in failed:
                print(f"[SELF-TEST FAIL] {r['suite']}: {r['checks']}", file=sys.stderr)
            return 1
    finally:
        server.shutdown()
        server.server_close()

    print("[SELF-TEST PASS] test_v022_multi_tp_matrix.py: PNG, Prometheus, baseline-json round-trip, and all 9 suites OK.")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="VLLM-SM75-RT v0.2.2 automated multi-TP/DP/vision/cancel/soak/FP8 verification matrix."
    )
    p.add_argument(
        "--suites",
        default=",".join(ALL_SUITES),
        help="Comma-separated suites to run (tp2,dp2tp2,tp4,nop2p,dualrc,vision,cancel,soak,fp8_int8 or 'all').",
    )
    p.add_argument("--base-url", default="http://127.0.0.1:8000", help="OpenAI-compatible server base URL.")
    p.add_argument("--metrics-url", default=None, help="Prometheus /metrics URL (default: <base-url>/metrics).")
    p.add_argument("--api-key", default=None, help="Bearer token (falls back to $VLLM_API_KEY).")
    p.add_argument("--model", default=None, help="Served model ID (auto-discovered from /v1/models if omitted).")
    p.add_argument("--soak-minutes", type=float, default=30.0, help="Soak suite duration in minutes (default: 30).")
    p.add_argument("--tp2-tps", type=float, default=None, help="Baseline TP=2 aggregate tok/s for dp2tp2 >=1.75x check.")
    p.add_argument("--baseline-json", type=Path, default=None, help="Optional baseline JSON for fp8_int8 comparison.")
    p.add_argument("--cancel-delay", type=float, default=0.3, help="Seconds before hard-closing cancel probe sockets.")
    p.add_argument("--cancel-max-wait", type=float, default=2.5, help="Max seconds allowed for running count to hit 0.")
    p.add_argument("--dp-polls", type=int, default=20, help="Number of /metrics polls during dp2tp2 load (default: 20).")
    p.add_argument("--dp-poll-interval", type=float, default=0.25, help="Interval between dp2tp2 /metrics polls.")
    p.add_argument("--timeout", type=float, default=120.0, help="Per-request HTTP timeout in seconds.")
    p.add_argument("--seed", type=int, default=42, help="Deterministic seed.")
    p.add_argument("--insecure", action="store_true", help="Skip TLS certificate verification.")
    p.add_argument("--json-out", type=Path, default=None, help="Write structured JSON report to path.")
    p.add_argument("--self-test", action="store_true", help="Run offline mock-server self-test and exit.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        return run_self_test()

    raw_suites = [s.strip().lower() for s in args.suites.split(",") if s.strip()]
    if raw_suites == ["all"]:
        suites = list(ALL_SUITES)
    else:
        invalid = [s for s in raw_suites if s not in ALL_SUITES]
        if invalid or not raw_suites:
            print(f"ERROR: invalid --suites {raw_suites!r}; valid={ALL_SUITES}", file=sys.stderr)
            return 2
        suites = raw_suites

    args.base_url = args.base_url.rstrip("/")
    args.metrics_url = (args.metrics_url or (args.base_url + "/metrics")).rstrip("/")
    args.api_key = args.api_key if args.api_key is not None else (os.environ.get("VLLM_API_KEY") or None)

    try:
        model = args.model or discover_model(args.base_url, args.api_key, min(30.0, args.timeout), args.insecure)
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: model discovery failed: {exc}", file=sys.stderr)
        return 1

    print(f"[INFO] Running v0.2.2 matrix suites={suites} against {args.base_url} model={model}", flush=True)
    results: list[dict[str, Any]] = []
    for name in suites:
        print(f"[RUN ] suite={name} ...", flush=True)
        try:
            res = run_suite(name, args, model)
        except Exception as exc:  # noqa: BLE001
            res = _suite_result(name, [_check_entry("suite_exception", False, str(exc))], {})
        status_tag = "PASS" if res["passed"] else "FAIL"
        print(f"[{status_tag}] suite={name}", flush=True)
        for ch in res["checks"]:
            mark = "OK  " if ch["passed"] else "FAIL"
            print(f"       {mark} {ch['name']}: {ch['detail']}", flush=True)
        results.append(res)

    overall_passed = all(r["passed"] for r in results)
    report = {
        "schema": "vllm-sm75-rt-v022-multi-tp-matrix-v1",
        "timestamp_utc": _utc_now(),
        "base_url": args.base_url,
        "metrics_url": args.metrics_url,
        "model": model,
        "suites": suites,
        "passed": overall_passed,
        "results": results,
    }
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"[INFO] Wrote JSON report: {args.json_out}", flush=True)

    return 0 if overall_passed else 1


if __name__ == "__main__":
    sys.exit(main())
