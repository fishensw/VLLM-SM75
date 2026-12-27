#!/usr/bin/env python3
"""VLLM-SM75-RT v0.2.2.0: Native Rust L3 V5 O_DIRECT SSD Prefix Cache Verifier.

Pure Python 3 stdlib (zero third-party pip dependencies; safe under `python -B`).

End-to-end live server verification of the L3 V5 `O_DIRECT` SSD Prefix Cache
against an OpenAI-compatible `sm75-rt` endpoint and Prometheus `/metrics`:
  - Tier sweep: `--lengths 32768,131072,262144,524288,1032192` (configurable for
    fast smoke `32768,131072` vs full 1M context runs).
  - Phase 1 (Cold Fill + Needle Plant): sends deterministic multi-needle prompts
    (4 needles at 10% / 35% / 65% / 90% depth; plus a trailing SWA-2048 window
    needle when `--model-arch muse`) to populate the V5 SSD cache on
    `--ssd-cache-dir` (default `/var/cache/sm75-ssd`), then polls
    `/metrics` `sm75_ssd_kv_used_bytes` until the background write coordinator
    stabilizes idle.
  - Phase 2 (L1/L2 Flush + Cold Restart or Evict + V5 Restore): executes
    `--restart-cmd` (or `--evict-only`, optionally invoking `--evict-endpoint` /
    `--flush-cmd`) to prove 100% cold-VRAM restore from SSD, records TTFT,
    effective restore tok/s, `/metrics` `sm75_ssd_kv_restore_mib_per_s` &
    `sm75_ssd_kv_hit_tokens_total`, and verifies 4/4 exact needle recall
    (plus trailing SWA-2048 recall for `muse`) post-restore!

Hard Gate Thresholds:
  - 1M tier (`>= 1,000,000` tokens, e.g. `1032192`):
      * Restore TTFT <= 6.0 s (`--max-1m-restore-s`)
      * Effective restore throughput >= 170,000 tok/s (`--min-1m-restore-tok-s`)
  - Exact needle recall: 4/4 post-SSD restore (+ trailing SWA-2048 for `muse`)
  - Reliability: 0 HTTP 5xx across Phase 1 & Phase 2
  - Backpressure: `sm75_ssd_kv_d2_defer_timeouts_total == 0`
"""
from __future__ import annotations

import argparse
import datetime
import functools
import hashlib
import http.client
import http.server
import json
import os
import random
import re
import socket
import ssl
import subprocess
import sys
import threading
import time
import urllib.parse
from pathlib import Path
from typing import Any

DEFAULT_LENGTHS: tuple[int, ...] = (32768, 131072, 262144, 524288, 1032192)
PHASE1_OVERHEAD_CHECK_LENGTHS: tuple[int, ...] = (4096, 32768, 131072)
DEFAULT_SSD_CACHE_DIR = "/var/cache/sm75-ssd"
NEEDLE_SPECS: tuple[tuple[str, float], ...] = (
    ("N1_10PCT", 0.10),
    ("N2_35PCT", 0.35),
    ("N3_65PCT", 0.65),
    ("N4_90PCT", 0.90),
)
MUSE_SWA_LABEL = "SWA_TAIL_2048"
MUSE_SWA_WINDOW = 2048

CORPUS_SENTENCES: tuple[str, ...] = (
    "Distributed storage engines align block extents to 4096-byte device boundaries so direct IO bypasses double buffering inside the kernel page cache.",
    "Nonvolatile memory express controllers maintain deep submission queues to sustain sequential read bandwidth across concurrent prefix restore streams.",
    "Checksums embedded in each extent footer allow background scrubbers to detect silent media corruption prior to serving restored attention states.",
    "Paged KV allocators map logical sequence blocks onto fixed-size device frames while recycling evicted pages through lock-free free lists.",
    "Asynchronous write coordinators batch completed prefix chunks into contiguous append logs so foreground token decoding avoids tail-latency stalls.",
    "Hybrid sliding-window attention layers retain recent local context inside compact ring buffers while global layers index full archival histories.",
    "Deterministic telemetry pipelines export hit counters, restore bandwidth gauges, and defer-timeout tallies over lightweight text endpoints.",
    "Multi-root-complex GPU servers partition tensor and expert collectives across high-speed peer links to minimize inter-socket synchronization cost.",
    "Journaled metadata indexes persist block content hashes atomically so cold engine restarts recover warm prefix catalogs without rescanning slabs.",
    "Compiler register allocators keep accumulator tiles in registers across inner dot-product loops to prevent costly local memory stack spills.",
    "Acoustic hydrographers compensate multibeam bathymetry sweeps for thermocline refraction before publishing deep-ocean contour charts.",
    "Structural engineers model cyclic fatigue life in bolted steel truss joints under variable wind shear and heavy locomotive axle loads.",
    "Optical network transceivers report pre-FEC bit error rates continuously to identify degrading fiber patch cords ahead of packet loss.",
    "Botanical research stations record alpine treeline migration alongside long-term soil temperature and winter snowpack water-equivalent data.",
    "Metallurgical inspectors verify turbine blade coating adhesion after extended high-pressure thermal cycling tests.",
    "Orbital trajectory analysts propagate satellite ephemerides while correcting for atmospheric drag spikes during solar geomagnetic events.",
)

# Prometheus metric line parser supporting optional label sets and scientific notation.
_PROM_LINE_RE = re.compile(
    r"^(?P<name>[a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{[^}]*\})?\s+(?P<val>[-+]?(?:[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?|inf|Inf|INF|nan|NaN|NAN))(?:\s+[0-9]+)?$"
)

TRACKED_COUNTER_METRICS: tuple[str, ...] = (
    "sm75_ssd_kv_hit_tokens_total",
    "sm75_ssd_kv_d2_defer_timeouts_total",
    "sm75_ssd_kv_restore_errors_total",
    "sm75_ssd_kv_evictions_total",
)
TRACKED_GAUGE_METRICS: tuple[str, ...] = (
    "sm75_ssd_kv_used_bytes",
    "sm75_ssd_kv_restore_mib_per_s",
    "sm75_ssd_kv_inflight_writes",
    "sm75_ssd_kv_pending_writes",
    "sm75_ssd_kv_write_queue_depth",
)


def parse_length_token(spec: str) -> int:
    raw = spec.strip().upper()
    if raw.endswith("K"):
        return int(round(float(raw[:-1]) * 1024))
    if raw.endswith("M"):
        return int(round(float(raw[:-1]) * 1024 * 1024))
    return int(raw)


def parse_lengths_csv(raw: str) -> list[int]:
    vals = [parse_length_token(x) for x in raw.split(",") if x.strip()]
    if not vals or any(v <= 0 for v in vals):
        raise ValueError(f"invalid lengths CSV: {raw!r}")
    return vals


def _join_path(base_path: str, suffix: str) -> str:
    b = base_path.rstrip("/")
    s = suffix if suffix.startswith("/") else "/" + suffix
    return b + s


def _open_conn(
    parsed: urllib.parse.ParseResult,
    timeout: float,
    insecure: bool = False,
) -> http.client.HTTPConnection:
    host = parsed.hostname
    if not host:
        raise ValueError(f"invalid URL: {parsed.geturl()!r}")
    if parsed.scheme == "https":
        ctx = ssl._create_unverified_context() if insecure else ssl.create_default_context()
        conn: http.client.HTTPConnection = http.client.HTTPSConnection(
            host, parsed.port or 443, timeout=timeout, context=ctx
        )
    elif parsed.scheme == "http":
        conn = http.client.HTTPConnection(host, parsed.port or 80, timeout=timeout)
    else:
        raise ValueError(f"unsupported URL scheme: {parsed.scheme!r}")
    conn.connect()
    if conn.sock is not None:
        try:
            conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass
    return conn


def http_get_text(
    base_url: str,
    suffix: str,
    *,
    api_key: str | None = None,
    timeout: float = 10.0,
    insecure: bool = False,
) -> tuple[int, str]:
    parsed = urllib.parse.urlparse(base_url)
    path = _join_path(parsed.path, suffix)
    headers = {"Accept": "*/*", "Connection": "close"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    conn = _open_conn(parsed, timeout=timeout, insecure=insecure)
    try:
        conn.request("GET", path, headers=headers)
        resp = conn.getresponse()
        body = resp.read().decode("utf-8", errors="replace")
        return resp.status, body
    finally:
        conn.close()


def http_post_json(
    base_url: str,
    suffix: str,
    *,
    payload: dict[str, Any] | None = None,
    api_key: str | None = None,
    timeout: float = 30.0,
    insecure: bool = False,
) -> tuple[int, str]:
    parsed = urllib.parse.urlparse(base_url)
    path = _join_path(parsed.path, suffix)
    body_bytes = json.dumps(payload or {}, ensure_ascii=False).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "Connection": "close",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    conn = _open_conn(parsed, timeout=timeout, insecure=insecure)
    try:
        conn.request("POST", path, body=body_bytes, headers=headers)
        resp = conn.getresponse()
        body = resp.read().decode("utf-8", errors="replace")
        return resp.status, body
    finally:
        conn.close()


def discover_model_id(
    base_url: str,
    api_key: str | None,
    *,
    timeout: float = 20.0,
    insecure: bool = False,
) -> tuple[str, int | None]:
    status, body = http_get_text(base_url, "/v1/models", api_key=api_key, timeout=timeout, insecure=insecure)
    if status != 200:
        raise RuntimeError(f"GET /v1/models failed (HTTP {status}): {body[:200]}")
    data = json.loads(body)
    items = data.get("data") or []
    if not items or not isinstance(items[0], dict) or not items[0].get("id"):
        raise RuntimeError(f"GET /v1/models returned empty model list: {body[:200]}")
    max_len = items[0].get("max_model_len")
    return str(items[0]["id"]), (int(max_len) if isinstance(max_len, int) and max_len > 0 else None)


def parse_ssd_metrics(prom_text: str | None) -> dict[str, float]:
    """Extract `sm75_ssd_kv_*` gauges (latest/max) and counters (summed across label sets)."""
    out: dict[str, float] = {}
    if not prom_text:
        return out
    for raw_line in prom_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "sm75_ssd_kv_" not in line:
            continue
        m = _PROM_LINE_RE.match(line)
        if not m:
            continue
        name = m.group("name")
        try:
            val = float(m.group("val"))
        except ValueError:
            continue
        if name in TRACKED_COUNTER_METRICS:
            out[name] = out.get(name, 0.0) + val
        elif name == "sm75_ssd_kv_restore_mib_per_s":
            # Take max observed throughput across ranks/series if multiple exist.
            out[name] = max(out.get(name, 0.0), val)
        else:
            # Sum used_bytes / inflight / pending across ranks/series if labeled per-rank.
            out[name] = out.get(name, 0.0) + val
    return out


def fetch_ssd_metrics(
    base_url: str,
    api_key: str | None,
    *,
    timeout: float = 5.0,
    insecure: bool = False,
) -> dict[str, float]:
    try:
        st, body = http_get_text(base_url, "/metrics", api_key=api_key, timeout=timeout, insecure=insecure)
        if st != 200:
            return {}
        return parse_ssd_metrics(body)
    except Exception:
        return {}


_INFLIGHT_GAUGES: tuple[str, ...] = (
    "sm75_ssd_kv_inflight_writes",
    "sm75_ssd_kv_pending_writes",
    "sm75_ssd_kv_write_queue_depth",
)


def _is_inflight_active(metrics: dict[str, float]) -> bool:
    for key in _INFLIGHT_GAUGES:
        if metrics.get(key, 0.0) > 0.0:
            return True
    return False


def _has_inflight_metric(metrics: dict[str, float]) -> bool:
    return any(key in metrics for key in _INFLIGHT_GAUGES)


def wait_for_ssd_write_idle(
    base_url: str,
    api_key: str | None,
    *,
    baseline_used_bytes: float,
    max_wait_s: float = 60.0,
    poll_interval_s: float = 0.5,
    stable_polls: int = 3,
    min_stable_s: float = 0.0,
    growth_wait_s: float | None = None,
    require_growth: bool = False,
    insecure: bool = False,
) -> dict[str, Any]:
    """Poll `/metrics` `sm75_ssd_kv_used_bytes` until background write coordinator is idle.

    When `min_stable_s > 0` and `/metrics` does not expose any `inflight` gauge,
    requires `sm75_ssd_kv_used_bytes` to remain unchanged for at least `min_stable_s`
    seconds (in addition to `stable_polls`). When `require_growth=True` and
    `used_bytes` has not increased above `baseline_used_bytes` yet, waits up to
    `growth_wait_s` (default `min(max_wait_s, 30.0)`) for movement before counting
    the stable window.
    """
    t0 = time.monotonic()
    deadline = t0 + max(0.0, max_wait_s)
    eff_growth_wait_s = min(max(0.0, max_wait_s), 30.0) if growth_wait_s is None else max(0.0, growth_wait_s)
    prev_used: float | None = None
    stable_cnt = 0
    stable_since: float | None = None
    stable_elapsed_s = 0.0
    polls = 0
    last_metrics: dict[str, float] = {}
    saw_growth = False
    saw_inflight_metric = False
    idle_reached = False

    while True:
        polls += 1
        cur = fetch_ssd_metrics(base_url, api_key, timeout=5.0, insecure=insecure)
        now = time.monotonic()
        if cur:
            last_metrics = cur
            if _has_inflight_metric(cur):
                saw_inflight_metric = True
        cur_used = cur.get("sm75_ssd_kv_used_bytes")
        inflight = _is_inflight_active(cur)

        if cur_used is not None:
            if cur_used > baseline_used_bytes:
                saw_growth = True
            growth_satisfied = (not require_growth) or saw_growth or ((now - t0) >= eff_growth_wait_s)
            if prev_used is not None and cur_used == prev_used and not inflight and growth_satisfied:
                if stable_since is None:
                    stable_since = now
                stable_cnt += 1
                stable_elapsed_s = now - stable_since
            else:
                stable_cnt = 0
                stable_since = None
                stable_elapsed_s = 0.0
            prev_used = cur_used
        else:
            stable_cnt = 0
            stable_since = None
            stable_elapsed_s = 0.0

        eff_min_stable_s = max(0.0, min_stable_s) if not saw_inflight_metric else 0.0
        if stable_cnt >= max(1, stable_polls) and stable_elapsed_s >= eff_min_stable_s:
            idle_reached = True
            break
        if time.monotonic() >= deadline:
            break
        time.sleep(max(0.05, poll_interval_s))

    wait_ms = (time.monotonic() - t0) * 1000.0
    final_used = last_metrics.get("sm75_ssd_kv_used_bytes")
    return {
        "idle_reached": idle_reached,
        "polls": polls,
        "wait_ms": round(wait_ms, 2),
        "stable_elapsed_ms": round(stable_elapsed_s * 1000.0, 2),
        "min_stable_s": round(max(0.0, min_stable_s), 2),
        "growth_wait_s": round(eff_growth_wait_s, 2),
        "has_inflight_metric": saw_inflight_metric,
        "baseline_used_bytes": baseline_used_bytes,
        "final_used_bytes": final_used,
        "used_bytes_delta": (round(final_used - baseline_used_bytes, 1) if final_used is not None else None),
        "saw_growth": saw_growth,
        "last_metrics": last_metrics,
    }


def wait_for_health(
    base_url: str,
    api_key: str | None,
    *,
    timeout_s: float = 300.0,
    insecure: bool = False,
) -> tuple[bool, float]:
    t0 = time.monotonic()
    deadline = t0 + max(1.0, timeout_s)
    while time.monotonic() < deadline:
        try:
            st, _ = http_get_text(base_url, "/health", api_key=api_key, timeout=5.0, insecure=insecure)
            if st == 200:
                return True, (time.monotonic() - t0) * 1000.0
        except Exception:
            pass
        time.sleep(0.5)
    return False, (time.monotonic() - t0) * 1000.0


def build_multi_needle_prompt(
    target_tokens: int,
    *,
    model_arch: str,
    salt: str,
    tokens_per_word: float = 1.56,
    seed: int = 42,
) -> tuple[str, list[dict[str, Any]]]:
    """Build deterministic haystack planting 4 needles (10%/35%/65%/90%) + Muse SWA-2048 tail."""
    rng = random.Random(seed + target_tokens * 37)
    used_keys: set[str] = set()

    def unique_key() -> str:
        while True:
            k = f"{rng.randint(10000000, 99999999)}"
            if k not in used_keys:
                used_keys.add(k)
                return k

    needles: list[dict[str, Any]] = []
    for label, depth in NEEDLE_SPECS:
        key = unique_key()
        needles.append({
            "label": label,
            "depth": depth,
            "passkey": key,
            "is_swa_tail": False,
            "text": f"[ARCHIVE_KEY {label}] The exact 8-digit passkey for {label} is {key}.",
        })

    if model_arch == "muse":
        # Place trailing needle ~640 tokens from prompt end so it sits strictly inside SWA-2048.
        tail_offset_tok = min(640, max(128, target_tokens // 8))
        swa_depth = max(0.92, min(0.995, 1.0 - (tail_offset_tok / float(max(256, target_tokens)))))
        swa_key = unique_key()
        needles.append({
            "label": MUSE_SWA_LABEL,
            "depth": round(swa_depth, 4),
            "passkey": swa_key,
            "is_swa_tail": True,
            "text": f"[ARCHIVE_KEY {MUSE_SWA_LABEL}] The exact 8-digit passkey for {MUSE_SWA_LABEL} is {swa_key}.",
        })

    labels_list = ", ".join(n["label"] for n in needles)
    fmt_hint = " ".join(f"{n['label']}=<8-digit-key>" for n in needles)
    header = f"{salt}V5 SSD Prefix Cache Verification Haystack (target={target_tokens} tokens).\n\n"
    footer = (
        f"\n\nQuestion: Recall the exact 8-digit passkeys for {labels_list}. "
        f"Output ONLY one line in the exact format: {fmt_hint}"
    )

    needle_words = sum(len(n["text"].split()) for n in needles)
    overhead_words = len(header.split()) + len(footer.split()) + needle_words
    body_words = max(80, int((target_tokens - 64) / max(0.3, tokens_per_word)) - overhead_words)

    n_sent = len(CORPUS_SENTENCES)
    paras: list[str] = []
    words = 0
    idx = (seed * 19 + target_tokens) % n_sent
    entry = 1
    while words < body_words:
        s1 = CORPUS_SENTENCES[idx % n_sent]
        s2 = CORPUS_SENTENCES[(idx + 5) % n_sent]
        line = f"Entry {entry:06d}: {s1} {s2}\n"
        paras.append(line)
        words += len(line.split())
        idx = (idx + 7) % n_sent
        entry += 1

    # Insert from back to front so earlier target positions remain exact.
    sorted_needles = sorted(needles, key=lambda n: n["depth"], reverse=True)
    for n in sorted_needles:
        pos = max(0, min(len(paras), int(round(n["depth"] * len(paras)))))
        paras.insert(pos, f"\n{n['text']}\n\n")

    prompt = header + "".join(paras) + footer
    return prompt, needles


def run_chat_stream(
    *,
    base_url: str,
    api_key: str | None,
    model: str,
    prompt: str,
    max_tokens: int,
    timeout: float,
    model_arch: str = "qwen4",
    seed: int = 42,
    insecure: bool = False,
) -> dict[str, Any]:
    parsed = urllib.parse.urlparse(base_url)
    path = _join_path(parsed.path, "/v1/chat/completions")
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "top_p": 1.0,
        "max_tokens": max_tokens,
        "seed": seed,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if model_arch == "qwen4":
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    elif model_arch == "muse":
        payload["reasoning_effort"] = "low"
    body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
        "Connection": "close",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    conn: http.client.HTTPConnection | None = None
    start_t = time.perf_counter()
    first_t: float | None = None
    last_t: float | None = None
    prompt_tokens = 0
    completion_tokens = 0
    cached_tokens = 0
    chunks = 0
    content_parts: list[str] = []
    reasoning_parts: list[str] = []

    try:
        conn = _open_conn(parsed, timeout=timeout, insecure=insecure)
        start_t = time.perf_counter()
        conn.request("POST", path, body=body_bytes, headers=headers)
        resp = conn.getresponse()
        if resp.status != 200:
            err_body = resp.read().decode("utf-8", errors="replace")
            return {
                "ok": False,
                "http_status": resp.status,
                "error": f"HTTP {resp.status}: {err_body[:240]}",
                "ttft_s": 0.0,
                "ttft_ms": 0.0,
                "prompt_tokens": 0,
                "cached_tokens": 0,
                "completion_tokens": 0,
                "content": "",
                "reasoning_content": "",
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
            try:
                obj = json.loads(data_str)
            except json.JSONDecodeError:
                continue
            if not isinstance(obj, dict):
                continue

            usage = obj.get("usage")
            if isinstance(usage, dict):
                if isinstance(usage.get("prompt_tokens"), int):
                    prompt_tokens = usage["prompt_tokens"]
                if isinstance(usage.get("completion_tokens"), int):
                    completion_tokens = usage["completion_tokens"]
                ptd = usage.get("prompt_tokens_details")
                if isinstance(ptd, dict) and isinstance(ptd.get("cached_tokens"), int):
                    cached_tokens = ptd["cached_tokens"]

            choices = obj.get("choices")
            if isinstance(choices, list) and choices and isinstance(choices[0], dict):
                delta = choices[0].get("delta")
                if isinstance(delta, dict):
                    has_tok = False
                    c_txt = delta.get("content")
                    if isinstance(c_txt, str) and c_txt:
                        content_parts.append(c_txt)
                        has_tok = True
                    r_txt = delta.get("reasoning_content")
                    if isinstance(r_txt, str) and r_txt:
                        reasoning_parts.append(r_txt)
                        has_tok = True
                    if has_tok:
                        now = time.perf_counter()
                        chunks += 1
                        if first_t is None:
                            first_t = now
                        last_t = now

        end_t = time.perf_counter()
    except Exception as exc:
        return {
            "ok": False,
            "http_status": 0,
            "error": f"{type(exc).__name__}: {exc}",
            "ttft_s": 0.0,
            "ttft_ms": 0.0,
            "prompt_tokens": 0,
            "cached_tokens": 0,
            "completion_tokens": 0,
            "content": "",
            "reasoning_content": "",
        }
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass

    if first_t is None or last_t is None:
        return {
            "ok": False,
            "http_status": 200,
            "error": "stream completed with zero generated chunks",
            "ttft_s": 0.0,
            "ttft_ms": 0.0,
            "prompt_tokens": prompt_tokens,
            "cached_tokens": cached_tokens,
            "completion_tokens": 0,
            "content": "",
            "reasoning_content": "",
        }

    ttft_s = max(1e-9, first_t - start_t)
    gen_tok = completion_tokens if completion_tokens > 0 else chunks
    return {
        "ok": True,
        "http_status": 200,
        "error": "",
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "completion_tokens": gen_tok,
        "ttft_s": ttft_s,
        "ttft_ms": round(ttft_s * 1000.0, 2),
        "e2e_s": round(max(1e-9, end_t - start_t), 4),
        "effective_tok_s": round(prompt_tokens / ttft_s, 1) if prompt_tokens > 0 else 0.0,
        "content": "".join(content_parts),
        "reasoning_content": "".join(reasoning_parts),
    }


def check_needle_recall(text: str, needles: list[dict[str, Any]]) -> dict[str, Any]:
    core_hits = 0
    core_total = 0
    swa_hits = 0
    swa_total = 0
    details: list[dict[str, Any]] = []
    for n in needles:
        hit = n["passkey"] in text
        if n["is_swa_tail"]:
            swa_total += 1
            if hit:
                swa_hits += 1
        else:
            core_total += 1
            if hit:
                core_hits += 1
        details.append({
            "label": n["label"],
            "depth": n["depth"],
            "is_swa_tail": n["is_swa_tail"],
            "passkey": n["passkey"],
            "hit": hit,
        })
    return {
        "core_hits": core_hits,
        "core_total": core_total,
        "swa_hits": swa_hits,
        "swa_total": swa_total,
        "all_core_recalled": core_hits == core_total and core_total > 0,
        "all_swa_recalled": swa_hits == swa_total,
        "all_recalled": (core_hits == core_total and core_total > 0 and swa_hits == swa_total),
        "details": details,
    }


def perform_flush_or_restart(
    *,
    base_url: str,
    api_key: str | None,
    restart_cmd: str | None,
    evict_only: bool,
    evict_endpoint: str | None,
    flush_cmd: str | None,
    health_timeout_s: float,
    insecure: bool,
) -> dict[str, Any]:
    t0 = time.monotonic()
    info: dict[str, Any] = {
        "mode": "restart" if restart_cmd else ("evict_only" if evict_only else "none"),
        "ok": True,
        "command_rc": None,
        "evict_http_status": None,
        "health_wait_ms": 0.0,
        "detail": "",
    }
    if restart_cmd:
        cmd = restart_cmd.replace("{url}", base_url)
        proc = subprocess.run(cmd, shell=True, capture_output=True, text=True, check=False)
        info["command_rc"] = proc.returncode
        if proc.returncode != 0:
            info["ok"] = False
            info["detail"] = f"restart-cmd failed rc={proc.returncode}: {(proc.stderr or proc.stdout)[:240]}"
            return info
        healthy, wait_ms = wait_for_health(base_url, api_key, timeout_s=health_timeout_s, insecure=insecure)
        info["health_wait_ms"] = round(wait_ms, 2)
        if not healthy:
            info["ok"] = False
            info["detail"] = f"/health did not return 200 within {health_timeout_s}s after restart"
            return info
        info["detail"] = f"restarted and healthy in {wait_ms:.0f}ms"
        return info

    if evict_only:
        parts: list[str] = []
        if evict_endpoint:
            try:
                st, body = http_post_json(base_url, evict_endpoint, api_key=api_key, timeout=30.0, insecure=insecure)
                info["evict_http_status"] = st
                if not (200 <= st < 300):
                    info["ok"] = False
                    info["detail"] = f"evict endpoint HTTP {st}: {body[:200]}"
                    return info
                parts.append(f"evict POST {evict_endpoint} HTTP {st}")
            except Exception as exc:
                info["ok"] = False
                info["detail"] = f"evict endpoint error: {type(exc).__name__}: {exc}"
                return info
        if flush_cmd:
            proc = subprocess.run(flush_cmd, shell=True, capture_output=True, text=True, check=False)
            info["command_rc"] = proc.returncode
            if proc.returncode != 0:
                info["ok"] = False
                info["detail"] = f"flush-cmd failed rc={proc.returncode}: {(proc.stderr or proc.stdout)[:240]}"
                return info
            parts.append("flush-cmd rc=0")
        info["health_wait_ms"] = round((time.monotonic() - t0) * 1000.0, 2)
        info["detail"] = "; ".join(parts) if parts else "evict-only mode (no explicit evict endpoint or flush-cmd)"
        return info

    info["detail"] = "no restart/evict specified (assuming external L1/L2 flush)"
    return info


def extract_phase1_baseline_ttft_ms(baseline_report: dict[str, Any]) -> dict[int, float]:
    """Extract C=1 cold-fill TTFT (ms) keyed by target_len from v5-ssd or qwen4-10k JSON reports."""
    out: dict[int, float] = {}
    for row in baseline_report.get("tiers", []):
        if not isinstance(row, dict):
            continue
        if "concurrency" in row and int(row.get("concurrency", 1)) != 1:
            continue
        ln = row.get("target_len")
        if not isinstance(ln, (int, float)):
            continue
        ln_i = int(ln)
        p1 = row.get("phase1")
        if isinstance(p1, dict):
            if not p1.get("ok", True):
                continue
            ttft_ms = p1.get("ttft_ms")
            if ttft_ms is None and p1.get("ttft_s") is not None:
                ttft_ms = float(p1["ttft_s"]) * 1000.0
        else:
            if "ok" in row and row.get("ok", 0) <= 0:
                continue
            ttft_ms = row.get("ttft_ms")
        if isinstance(ttft_ms, (int, float)) and float(ttft_ms) > 0.0:
            out[ln_i] = float(ttft_ms)
    return out


def evaluate_ssd_gates(
    tiers: list[dict[str, Any]],
    *,
    model_arch: str,
    five_xx_count: int,
    d2_defer_timeouts_total: float,
    d2_defer_timeouts_delta: float,
    max_1m_restore_s: float = 6.0,
    min_1m_restore_tok_s: float = 170000.0,
    min_cached_ratio: float = 0.85,
    require_1m_tier: bool = False,
    max_phase1_ttft_overhead_pct: float | None = None,
    phase1_baseline_ttft_ms: dict[int, float] | None = None,
    post_phase1_drain: dict[str, Any] | None = None,
) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []

    def add(name: str, measured: Any, threshold: str, ok: bool, detail: str = "") -> None:
        checks.append({
            "name": name,
            "measured": measured,
            "threshold": threshold,
            "status": "PASS" if ok else "FAIL",
            "detail": detail,
        })

    add("Zero HTTP 5xx", five_xx_count, "== 0", five_xx_count == 0)
    add(
        "D2 defer timeouts",
        d2_defer_timeouts_total,
        "== 0 (total & delta)",
        (d2_defer_timeouts_total == 0.0 and d2_defer_timeouts_delta == 0.0),
        f"total={d2_defer_timeouts_total:.0f}, delta={d2_defer_timeouts_delta:.0f}",
    )

    found_1m = False
    for t in tiers:
        ln = int(t["target_len"])
        p1_ok = bool(t["phase1"]["ok"])
        p2_ok = bool(t["phase2"]["ok"])
        add(f"L={ln} Phase 1 & 2 HTTP ok", f"p1={p1_ok} p2={p2_ok}", "both True", p1_ok and p2_ok)
        p2_ptok = int(t["phase2"].get("prompt_tokens", 0))
        p2_cached = int(t["phase2"].get("cached_tokens", 0))
        min_req_cached = int(min_cached_ratio * p2_ptok)
        add(
            f"L={ln} Phase 2 SSD Prefix Hit (cached_tokens)",
            f"{p2_cached}/{p2_ptok}",
            f">= {min_req_cached} ({min_cached_ratio * 100.0:.0f}%)",
            p2_ok and p2_ptok > 0 and p2_cached >= min_req_cached,
        )
        rec = t["phase2"]["recall"]
        add(
            f"L={ln} 4/4 Needle Recall (post-SSD)",
            f"{rec['core_hits']}/{rec['core_total']}",
            "== 4/4",
            bool(rec["all_core_recalled"]),
        )
        if model_arch == "muse":
            add(
                f"L={ln} SWA-2048 Tail Recall (post-SSD)",
                f"{rec['swa_hits']}/{rec['swa_total']}",
                f"== {rec['swa_total']}/{rec['swa_total']}",
                bool(rec["all_swa_recalled"]) and rec["swa_total"] > 0,
            )
        if ln >= 1_000_000:
            found_1m = True
            rt_s = float(t["phase2"]["ttft_s"])
            rt_tps = float(t["phase2"]["effective_restore_tok_s"])
            add(
                f"L={ln} 1M Restore Time",
                round(rt_s, 3),
                f"<= {max_1m_restore_s:.2f} s",
                p2_ok and rt_s > 0.0 and rt_s <= max_1m_restore_s,
            )
            add(
                f"L={ln} 1M Restore Throughput",
                round(rt_tps, 1),
                f">= {min_1m_restore_tok_s:.0f} tok/s",
                p2_ok and rt_tps >= min_1m_restore_tok_s,
            )

    phase1_ttft_deltas: list[dict[str, Any]] = []
    if max_phase1_ttft_overhead_pct is not None:
        if post_phase1_drain is not None:
            drain_has_metric = "sm75_ssd_kv_used_bytes" in (post_phase1_drain.get("last_metrics") or {})
            drain_ok = bool(post_phase1_drain.get("idle_reached", False)) if drain_has_metric else True
            add(
                "Phase 1 Post-TTFT SSD Drain (pre-restart)",
                f"idle={post_phase1_drain.get('idle_reached')} used={post_phase1_drain.get('final_used_bytes')}",
                "stabilized before Phase 2",
                drain_ok,
                f"wait_ms={post_phase1_drain.get('wait_ms')}, metrics_present={drain_has_metric}",
            )
        tier_4k = next((t for t in tiers if int(t["target_len"]) == 4096), None)
        if tier_4k is not None:
            w4k = tier_4k.get("write_idle") or {}
            w4k_has_metric = "sm75_ssd_kv_used_bytes" in (w4k.get("last_metrics") or {})
            p1_4k_ok = bool(tier_4k["phase1"]["ok"]) and (bool(w4k.get("idle_reached", False)) if w4k_has_metric else True)
            add(
                "L=4096 Phase 1 Post-TTFT Export",
                f"p1_ok={tier_4k['phase1']['ok']} idle={w4k.get('idle_reached')}",
                "clean finish & export idle",
                p1_4k_ok,
                f"used_bytes={w4k.get('final_used_bytes')}, saw_growth={w4k.get('saw_growth')}",
            )
        if phase1_baseline_ttft_ms is not None:
            matched_cnt = 0
            for t in tiers:
                ln = int(t["target_len"])
                if ln not in phase1_baseline_ttft_ms:
                    continue
                matched_cnt += 1
                base_ms = float(phase1_baseline_ttft_ms[ln])
                cur_ms = float(t["phase1"].get("ttft_ms", 0.0))
                p1_ok = bool(t["phase1"]["ok"]) and base_ms > 0.0 and cur_ms > 0.0
                delta_pct = ((cur_ms - base_ms) / base_ms * 100.0) if (base_ms > 0.0 and cur_ms > 0.0) else 0.0
                ok = p1_ok and delta_pct <= max_phase1_ttft_overhead_pct
                tag = " (4K/32K/131K)" if ln in PHASE1_OVERHEAD_CHECK_LENGTHS else ""
                phase1_ttft_deltas.append({
                    "target_len": ln,
                    "baseline_ttft_ms": round(base_ms, 2),
                    "phase1_ttft_ms": round(cur_ms, 2),
                    "overhead_pct": round(delta_pct, 2),
                    "status": "PASS" if ok else "FAIL",
                })
                add(
                    f"L={ln} Phase 1 TTFT Overhead{tag}",
                    f"{delta_pct:+.2f}%",
                    f"<= {max_phase1_ttft_overhead_pct:.2f}%",
                    ok,
                    f"base={base_ms:.2f}ms -> p1={cur_ms:.2f}ms",
                )
            if matched_cnt == 0:
                add(
                    "Phase 1 TTFT Baseline Overlap",
                    "0 tiers matched",
                    ">= 1 overlapping tier (e.g. 4K/32K/131K)",
                    False,
                    f"baseline lengths={sorted(phase1_baseline_ttft_ms.keys())}",
                )
        else:
            all_p1_clean = all(
                bool(t["phase1"]["ok"])
                and (
                    bool((t.get("write_idle") or {}).get("idle_reached", False))
                    if "sm75_ssd_kv_used_bytes" in ((t.get("write_idle") or {}).get("last_metrics") or {})
                    else True
                )
                for t in tiers
            )
            add(
                "Phase 1 Cold Fill Post-TTFT Export",
                f"{sum(1 for t in tiers if t['phase1']['ok'])}/{len(tiers)} ok",
                "all clean & SSD export idle",
                all_p1_clean and len(tiers) > 0,
                "no --phase1-baseline-json; verified clean Phase 1 + SSD stabilization",
            )

    if require_1m_tier and not found_1m:
        add("1M Tier Present", "missing", ">= 1000000 tokens", False, "required by --require-1m-tier")

    failed = sum(1 for c in checks if c["status"] == "FAIL")
    return {
        "passed": failed == 0,
        "failed_count": failed,
        "passed_count": len(checks) - failed,
        "thresholds": {
            "max_1m_restore_s": max_1m_restore_s,
            "min_1m_restore_tok_s": min_1m_restore_tok_s,
            "min_cached_ratio": min_cached_ratio,
            "required_core_needles": len(NEEDLE_SPECS),
            "require_muse_swa_tail": model_arch == "muse",
            "max_phase1_ttft_overhead_pct": max_phase1_ttft_overhead_pct,
        },
        "phase1_ttft_deltas": phase1_ttft_deltas,
        "checks": checks,
    }


def render_markdown_report(report: dict[str, Any]) -> str:
    verdict = "PASS" if report.get("passed") else "FAIL"
    lines = [
        f"# V5 `O_DIRECT` SSD Prefix Cache Verification — **[{verdict}]**",
        "",
        f"- **Timestamp (UTC)**: `{report.get('timestamp_utc')}`",
        f"- **Model**: `{report.get('model')}` | **Arch**: `{report.get('model_arch')}` | **Flush Mode**: `{report.get('flush', {}).get('mode')}`",
        f"- **SSD Cache Dir**: `{report.get('ssd_cache_dir')}`",
        f"- **HTTP 5xx**: `{report.get('five_xx_count', 0)}` | **D2 Defer Timeouts**: `{report.get('metrics_summary', {}).get('d2_defer_timeouts_total', 0.0):.0f}`",
        f"- **SSD Hit Tokens Delta**: `{report.get('metrics_summary', {}).get('hit_tokens_delta', 0.0):.0f}` | **Peak Restore MiB/s**: `{report.get('metrics_summary', {}).get('restore_mib_per_s_max', 0.0):.1f}`",
    ]
    drain = report.get("post_phase1_drain")
    if isinstance(drain, dict):
        lines.append(
            f"- **Post-P1 SSD Drain (pre-restart)**: `idle={drain.get('idle_reached')}` | "
            f"`used_bytes={drain.get('final_used_bytes')}` | `wait_ms={drain.get('wait_ms')}`"
        )
    lines.extend([
        "",
        "| Target Len | Prompt Tok | P1 TTFT (ms) | Write Idle (ms) | P2 Restore TTFT (s) | Restore (tok/s) | Cached Tok | 4/4 Needles | SWA-2048 |",
        "|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|",
    ])
    for t in report.get("tiers", []):
        rec = t["phase2"]["recall"]
        swa_s = f"{rec['swa_hits']}/{rec['swa_total']}" if report.get("model_arch") == "muse" else "n/a"
        lines.append(
            f"| {t['target_len']} | {t['phase2']['prompt_tokens']} | {t['phase1']['ttft_ms']:.1f} "
            f"| {t['write_idle']['wait_ms']:.1f} | {t['phase2']['ttft_s']:.3f} "
            f"| {t['phase2']['effective_restore_tok_s']:.1f} | {t['phase2']['cached_tokens']} "
            f"| {rec['core_hits']}/{rec['core_total']} | {swa_s} |"
        )
    gate = report.get("gate") or {}
    if gate:
        lines.extend([
            "",
            f"## Gate Checks ({gate.get('passed_count', 0)} pass / {gate.get('failed_count', 0)} fail)",
            "",
            "| Check | Measured | Threshold | Status | Detail |",
            "| :--- | ---: | ---: | :---: | :--- |",
        ])
        for c in gate.get("checks", []):
            lines.append(
                f"| {c['name']} | {c['measured']} | {c['threshold']} | **{c['status']}** | {c.get('detail', '')} |"
            )
    return "\n".join(lines)


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    api_key = args.api_key or os.environ.get("VLLM_API_KEY") or None
    model_id = args.model
    server_max_len: int | None = None
    if not model_id:
        model_id, server_max_len = discover_model_id(args.url, api_key, insecure=args.insecure)
        print(f"[INFO] Auto-discovered model: {model_id} (max_model_len={server_max_len})", flush=True)

    lengths = parse_lengths_csv(args.lengths)
    run_id = args.run_id or datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    ssd_dir = Path(args.ssd_cache_dir)
    ssd_dir_exists = ssd_dir.exists()

    metrics_start = fetch_ssd_metrics(args.url, api_key, insecure=args.insecure)
    five_xx_count = 0
    prepared: list[dict[str, Any]] = []
    last_p1_base_used: float | None = None
    last_p1_has_used_metric = False
    last_p1_cold_ok = False

    print(f"[PHASE 1] Cold fill + needle plant ({len(lengths)} tier(s), arch={args.model_arch})...", flush=True)
    for ln in lengths:
        salt = f"[v5-ssd-{run_id}-L{ln}-S{args.seed}] "
        prompt, needles = build_multi_needle_prompt(
            ln,
            model_arch=args.model_arch,
            salt=salt,
            tokens_per_word=args.tokens_per_word,
            seed=args.seed,
        )
        m_before = fetch_ssd_metrics(args.url, api_key, insecure=args.insecure)
        base_used = m_before.get("sm75_ssd_kv_used_bytes", 0.0)
        p1 = run_chat_stream(
            base_url=args.url,
            api_key=api_key,
            model=model_id,
            prompt=prompt,
            max_tokens=args.max_tokens,
            timeout=args.timeout,
            model_arch=args.model_arch,
            seed=args.seed,
            insecure=args.insecure,
        )
        if 500 <= int(p1.get("http_status", 0)) < 600:
            five_xx_count += 1
        p1_recall = check_needle_recall(p1.get("content", ""), needles)
        last_p1_base_used = base_used
        last_p1_has_used_metric = "sm75_ssd_kv_used_bytes" in m_before
        last_p1_cold_ok = bool(p1["ok"] and p1["cached_tokens"] == 0)
        need_growth = bool(
            last_p1_has_used_metric
            and base_used == 0.0
            and last_p1_cold_ok
        )
        idle_info = wait_for_ssd_write_idle(
            args.url,
            api_key,
            baseline_used_bytes=base_used,
            max_wait_s=args.idle_wait_s,
            poll_interval_s=args.idle_poll_interval_s,
            stable_polls=args.idle_stable_polls,
            require_growth=need_growth,
            insecure=args.insecure,
        )
        print(
            f"  [P1 L={ln:>7d}] ok={p1['ok']} status={p1['http_status']} "
            f"ptok={p1['prompt_tokens']} TTFT={p1['ttft_ms']:.1f}ms "
            f"needles={p1_recall['core_hits']}/{p1_recall['core_total']} "
            f"used_bytes={idle_info['final_used_bytes']} idle={idle_info['idle_reached']}",
            flush=True,
        )
        prepared.append({
            "target_len": ln,
            "prompt": prompt,
            "needles": needles,
            "phase1": {
                "ok": p1["ok"],
                "http_status": p1["http_status"],
                "error": p1["error"],
                "prompt_tokens": p1["prompt_tokens"],
                "cached_tokens": p1["cached_tokens"],
                "completion_tokens": p1["completion_tokens"],
                "ttft_s": round(p1["ttft_s"], 4),
                "ttft_ms": p1["ttft_ms"],
                "effective_prefill_tok_s": p1.get("effective_tok_s", 0.0),
                "recall": p1_recall,
            },
            "write_idle": idle_info,
        })

    # Global stabilization wait so post-TTFT async hashing/writing drains before Phase 2 cold restart.
    # Anchor against the final Phase 1 request's pre-request used_bytes so multi-tier runs (e.g. 1M after 512K)
    # wait up to min(idle_wait_s, 30s) for used_bytes to move if Rayon SHA-256 has not committed yet, and
    # enforce --post-p1-stable-s (default 8.0s) when /metrics does not expose an inflight gauge.
    drain_base_used = (
        last_p1_base_used
        if last_p1_base_used is not None
        else metrics_start.get("sm75_ssd_kv_used_bytes", 0.0)
    )
    post_p1_drain = wait_for_ssd_write_idle(
        args.url,
        api_key,
        baseline_used_bytes=drain_base_used,
        max_wait_s=args.idle_wait_s,
        poll_interval_s=args.idle_poll_interval_s,
        stable_polls=args.idle_stable_polls,
        min_stable_s=args.post_p1_stable_s,
        growth_wait_s=min(args.idle_wait_s, 30.0),
        require_growth=bool(last_p1_has_used_metric and last_p1_cold_ok),
        insecure=args.insecure,
    )
    print(
        f"  [P1 DRAIN] idle={post_p1_drain['idle_reached']} "
        f"used_bytes={post_p1_drain['final_used_bytes']} "
        f"saw_growth={post_p1_drain['saw_growth']} "
        f"inflight_metric={post_p1_drain['has_inflight_metric']} "
        f"stable_ms={post_p1_drain['stable_elapsed_ms']:.1f} "
        f"wait_ms={post_p1_drain['wait_ms']:.1f}",
        flush=True,
    )
    metrics_after_p1 = fetch_ssd_metrics(args.url, api_key, insecure=args.insecure)

    print("[FLUSH] Flushing L1/L2 VRAM state before Phase 2 restore...", flush=True)
    flush_info = perform_flush_or_restart(
        base_url=args.url,
        api_key=api_key,
        restart_cmd=args.restart_cmd,
        evict_only=args.evict_only,
        evict_endpoint=args.evict_endpoint,
        flush_cmd=args.flush_cmd,
        health_timeout_s=args.health_timeout,
        insecure=args.insecure,
    )
    print(f"  [FLUSH] mode={flush_info['mode']} ok={flush_info['ok']} {flush_info['detail']}", flush=True)

    metrics_before_p2 = fetch_ssd_metrics(args.url, api_key, insecure=args.insecure)
    hit_before_p2 = metrics_before_p2.get("sm75_ssd_kv_hit_tokens_total", 0.0)
    d2_before_p2 = metrics_before_p2.get("sm75_ssd_kv_d2_defer_timeouts_total", 0.0)
    restore_mib_max = metrics_before_p2.get("sm75_ssd_kv_restore_mib_per_s", 0.0)

    print("[PHASE 2] Cold-VRAM V5 SSD restore + exact needle verification...", flush=True)
    tiers: list[dict[str, Any]] = []
    for item in prepared:
        ln = item["target_len"]
        p2 = run_chat_stream(
            base_url=args.url,
            api_key=api_key,
            model=model_id,
            prompt=item["prompt"],
            max_tokens=args.max_tokens,
            timeout=args.timeout,
            model_arch=args.model_arch,
            seed=args.seed,
            insecure=args.insecure,
        )
        if 500 <= int(p2.get("http_status", 0)) < 600:
            five_xx_count += 1
        p2_recall = check_needle_recall(p2.get("content", ""), item["needles"])
        m_now = fetch_ssd_metrics(args.url, api_key, insecure=args.insecure)
        restore_mib_max = max(restore_mib_max, m_now.get("sm75_ssd_kv_restore_mib_per_s", 0.0))
        eff_prompt = p2["prompt_tokens"] or item["phase1"]["prompt_tokens"] or ln
        eff_tps = (eff_prompt / p2["ttft_s"]) if (p2["ok"] and p2["ttft_s"] > 0.0) else 0.0
        print(
            f"  [P2 L={ln:>7d}] ok={p2['ok']} status={p2['http_status']} "
            f"ptok={eff_prompt} restore_TTFT={p2['ttft_s']:.3f}s ({eff_tps:.1f} tok/s) "
            f"cached={p2['cached_tokens']} needles={p2_recall['core_hits']}/{p2_recall['core_total']} "
            f"swa={p2_recall['swa_hits']}/{p2_recall['swa_total']}",
            flush=True,
        )
        tiers.append({
            "target_len": ln,
            "phase1": item["phase1"],
            "write_idle": item["write_idle"],
            "phase2": {
                "ok": p2["ok"],
                "http_status": p2["http_status"],
                "error": p2["error"],
                "prompt_tokens": eff_prompt,
                "cached_tokens": p2["cached_tokens"],
                "completion_tokens": p2["completion_tokens"],
                "ttft_s": round(p2["ttft_s"], 4),
                "ttft_ms": p2["ttft_ms"],
                "effective_restore_tok_s": round(eff_tps, 1),
                "restore_mib_per_s_sample": m_now.get("sm75_ssd_kv_restore_mib_per_s"),
                "recall": p2_recall,
            },
        })

    metrics_after_p2 = fetch_ssd_metrics(args.url, api_key, insecure=args.insecure)
    hit_after_p2 = metrics_after_p2.get("sm75_ssd_kv_hit_tokens_total", 0.0)
    d2_after_p2 = metrics_after_p2.get("sm75_ssd_kv_d2_defer_timeouts_total", 0.0)
    d2_start = metrics_start.get("sm75_ssd_kv_d2_defer_timeouts_total", 0.0)
    d2_total = max(d2_after_p2, d2_before_p2, metrics_after_p1.get("sm75_ssd_kv_d2_defer_timeouts_total", 0.0))
    d2_delta = max(0.0, d2_after_p2 - min(d2_start, d2_before_p2))
    hit_delta = max(0.0, hit_after_p2 - hit_before_p2)

    phase1_baseline_ttft_ms: dict[int, float] | None = None
    eff_max_p1_overhead = args.max_phase1_ttft_overhead_pct
    if args.phase1_baseline_json is not None:
        base_raw = json.loads(args.phase1_baseline_json.read_text(encoding="utf-8"))
        phase1_baseline_ttft_ms = extract_phase1_baseline_ttft_ms(base_raw)
        if eff_max_p1_overhead is None:
            eff_max_p1_overhead = 2.0

    gate = evaluate_ssd_gates(
        tiers,
        model_arch=args.model_arch,
        five_xx_count=five_xx_count,
        d2_defer_timeouts_total=d2_total,
        d2_defer_timeouts_delta=d2_delta,
        max_1m_restore_s=args.max_1m_restore_s,
        min_1m_restore_tok_s=args.min_1m_restore_tok_s,
        min_cached_ratio=args.min_cached_ratio,
        require_1m_tier=args.require_1m_tier,
        max_phase1_ttft_overhead_pct=eff_max_p1_overhead,
        phase1_baseline_ttft_ms=phase1_baseline_ttft_ms,
        post_phase1_drain=post_p1_drain,
    )
    if not flush_info["ok"]:
        gate["passed"] = False
        gate["failed_count"] += 1
        gate["checks"].append({
            "name": "L1/L2 Flush / Restart",
            "measured": flush_info["mode"],
            "threshold": "ok == True",
            "status": "FAIL",
            "detail": flush_info["detail"],
        })

    return {
        "schema": "sm75-rt-v5-ssd-prefix-cache-v1",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "run_id": run_id,
        "url": args.url,
        "model": model_id,
        "server_max_model_len": server_max_len,
        "model_arch": args.model_arch,
        "ssd_cache_dir": args.ssd_cache_dir,
        "ssd_cache_dir_exists_local": ssd_dir_exists,
        "lengths": lengths,
        "flush": flush_info,
        "post_phase1_drain": post_p1_drain,
        "five_xx_count": five_xx_count,
        "metrics_summary": {
            "start": metrics_start,
            "after_phase1": metrics_after_p1,
            "before_phase2": metrics_before_p2,
            "after_phase2": metrics_after_p2,
            "post_phase1_drain": post_p1_drain,
            "used_bytes_after_p1": metrics_after_p1.get("sm75_ssd_kv_used_bytes"),
            "hit_tokens_delta": round(hit_delta, 1),
            "restore_mib_per_s_max": round(restore_mib_max, 2),
            "d2_defer_timeouts_total": round(d2_total, 1),
            "d2_defer_timeouts_delta": round(d2_delta, 1),
        },
        "tiers": tiers,
        "gate": gate,
        "passed": bool(gate["passed"]),
    }


# ---------------------------------------------------------------------------
# Pure-Python Offline Self-Test (mock HTTP server implementing SSE + /metrics)
# ---------------------------------------------------------------------------

class _MockSsdState:
    def __init__(
        self,
        *,
        d2_timeouts: float = 0.0,
        drop_swa: bool = False,
        async_write_delay_s: float = 0.0,
        expose_inflight: bool = True,
    ) -> None:
        self.lock = threading.Lock()
        self.store: dict[str, dict[str, Any]] = {}
        self.used_bytes: float = 0.0
        self.hit_tokens: float = 0.0
        self.restore_mib_s: float = 0.0
        self.d2_timeouts: float = d2_timeouts
        self.inflight: int = 0
        self.drop_swa: bool = drop_swa
        self.async_write_delay_s: float = async_write_delay_s
        self.expose_inflight: bool = expose_inflight
        self.used_bytes_at_evict: float | None = None
        self.evicted_count: int = 0
        self.last_requests: list[dict[str, Any]] = []

    @staticmethod
    def _extract_keys(prompt: str) -> list[tuple[str, str]]:
        return re.findall(r"\[ARCHIVE_KEY\s+([A-Z0-9_]+)\]\s+The exact 8-digit passkey for [A-Z0-9_]+ is (\d{8})\.", prompt)


def _make_mock_handler(state: _MockSsdState):
    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, obj: dict[str, Any]) -> None:
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(200, {"status": "ok"})
                return
            if self.path == "/v1/models":
                self._send_json(200, {"data": [{"id": "mock-sm75-v5", "max_model_len": 1048576}]})
                return
            if self.path == "/metrics":
                with state.lock:
                    lines = [
                        "# TYPE sm75_ssd_kv_used_bytes gauge",
                        f'sm75_ssd_kv_used_bytes{{tier="l3"}} {state.used_bytes:.0f}',
                        "# TYPE sm75_ssd_kv_restore_mib_per_s gauge",
                        f'sm75_ssd_kv_restore_mib_per_s{{tier="l3"}} {state.restore_mib_s:.2f}',
                        "# TYPE sm75_ssd_kv_hit_tokens_total counter",
                        f'sm75_ssd_kv_hit_tokens_total{{tier="l3"}} {state.hit_tokens:.0f}',
                        "# TYPE sm75_ssd_kv_d2_defer_timeouts_total counter",
                        f'sm75_ssd_kv_d2_defer_timeouts_total{{tier="l3"}} {state.d2_timeouts:.0f}',
                    ]
                    if state.expose_inflight:
                        lines.extend([
                            "# TYPE sm75_ssd_kv_inflight_writes gauge",
                            f'sm75_ssd_kv_inflight_writes{{tier="l3"}} {state.inflight}',
                        ])
                body = ("\n".join(lines) + "\n").encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(body)
                return
            self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            clen = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(clen) if clen > 0 else b""
            if self.path == "/admin/kv_cache/evict":
                with state.lock:
                    state.evicted_count += 1
                    state.used_bytes_at_evict = state.used_bytes
                self._send_json(200, {"evicted": True})
                return
            if self.path != "/v1/chat/completions":
                self._send_json(404, {"error": "not found"})
                return
            req = json.loads(raw.decode("utf-8"))
            prompt = str((req.get("messages") or [{}])[0].get("content") or "")
            digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
            pairs = state._extract_keys(prompt)
            est_toks = max(128, int(round(len(prompt.split()) * 1.56)))

            with state.lock:
                state.last_requests.append({
                    "max_tokens": req.get("max_tokens"),
                    "chat_template_kwargs": req.get("chat_template_kwargs"),
                    "reasoning_effort": req.get("reasoning_effort"),
                })
                is_hit = digest in state.store
                if is_hit:
                    cached = est_toks
                    state.hit_tokens += est_toks
                    state.restore_mib_s = 12800.0
                else:
                    cached = 0
                    if state.async_write_delay_s > 0.0:
                        state.inflight += 1

                        def _finish_async_write(d: str = digest, ntok: int = est_toks) -> None:
                            time.sleep(state.async_write_delay_s)
                            with state.lock:
                                state.store[d] = {"tokens": ntok}
                                state.used_bytes += float(ntok * 4096)
                                state.inflight = max(0, state.inflight - 1)

                        threading.Thread(target=_finish_async_write, daemon=True).start()
                    else:
                        state.store[digest] = {"tokens": est_toks}
                        state.used_bytes += float(est_toks * 4096)

            if state.drop_swa:
                pairs = [(k, v) for k, v in pairs if k != MUSE_SWA_LABEL]
            answer = " ".join(f"{k}={v}" for k, v in pairs)

            sse_events = [
                {"choices": [{"index": 0, "delta": {"role": "assistant", "content": answer[: len(answer) // 2 + 1]}}]},
                {"choices": [{"index": 0, "delta": {"content": answer[len(answer) // 2 + 1 :]}}]},
                {
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    "usage": {
                        "prompt_tokens": est_toks,
                        "completion_tokens": 24,
                        "prompt_tokens_details": {"cached_tokens": cached},
                    },
                },
            ]
            payload = "".join(f"data: {json.dumps(ev)}\n\n" for ev in sse_events) + "data: [DONE]\n\n"
            body = payload.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)

    return Handler


def run_self_test() -> int:
    failures: list[str] = []

    def check(cond: bool, msg: str) -> None:
        if not cond:
            failures.append(msg)

    # 1. Prometheus metric parser
    sample_prom = (
        'sm75_ssd_kv_used_bytes{rank="0"} 1048576\n'
        'sm75_ssd_kv_used_bytes{rank="1"} 1048576\n'
        'sm75_ssd_kv_restore_mib_per_s{rank="0"} 9200.5\n'
        'sm75_ssd_kv_restore_mib_per_s{rank="1"} 10450.25\n'
        'sm75_ssd_kv_hit_tokens_total{rank="0"} 32768\n'
        'sm75_ssd_kv_d2_defer_timeouts_total{rank="0"} 0\n'
    )
    pm = parse_ssd_metrics(sample_prom)
    check(pm["sm75_ssd_kv_used_bytes"] == 2097152.0, f"used_bytes sum failed: {pm}")
    check(pm["sm75_ssd_kv_restore_mib_per_s"] == 10450.25, f"restore_mib_per_s max failed: {pm}")
    check(pm["sm75_ssd_kv_hit_tokens_total"] == 32768.0, f"hit_tokens parse failed: {pm}")
    check(pm["sm75_ssd_kv_d2_defer_timeouts_total"] == 0.0, f"d2_defer_timeouts parse failed: {pm}")

    # 2. Needle ordering for qwen4 and muse
    pq, nq = build_multi_needle_prompt(32768, model_arch="qwen4", salt="[t] ", seed=7)
    check(len(nq) == 4, f"expected 4 qwen4 needles, got {len(nq)}")
    positions = [pq.find(n["passkey"]) for n in nq]
    check(all(p > 0 for p in positions) and positions == sorted(positions), "qwen4 needle ordering invalid")

    pm_txt, nm = build_multi_needle_prompt(32768, model_arch="muse", salt="[m] ", seed=7)
    check(len(nm) == 5 and nm[-1]["is_swa_tail"] is True, f"expected 4+1 muse needles, got {nm}")
    check(pm_txt.find(nm[-1]["passkey"]) > pm_txt.find(nm[3]["passkey"]), "muse SWA tail must follow 90% needle")

    # 3. Live mock server: qwen4 evict-only PASS
    st_ok = _MockSsdState()
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _make_mock_handler(st_ok))
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        ns = parse_args([
            "--url", f"http://127.0.0.1:{port}",
            "--lengths", "2048,4096",
            "--model-arch", "qwen4",
            "--evict-only",
            "--evict-endpoint", "/admin/kv_cache/evict",
            "--idle-wait-s", "2.0",
            "--idle-poll-interval-s", "0.05",
            "--idle-stable-polls", "2",
        ])
        rep = run_benchmark(ns)
        check(rep["passed"] is True, f"mock qwen4 run failed: {rep['gate']}")
        check(rep["metrics_summary"]["hit_tokens_delta"] > 0, "expected positive hit_tokens_delta")
        check(st_ok.evicted_count == 1, "expected evict endpoint to be called once")
        check(
            all(
                r["max_tokens"] == 384 and r["chat_template_kwargs"] == {"enable_thinking": False}
                for r in st_ok.last_requests
            ),
            f"qwen4 request payload mismatch: {st_ok.last_requests}",
        )
        md = render_markdown_report(rep)
        check("V5 `O_DIRECT` SSD Prefix Cache Verification" in md and "**[PASS]**" in md, "markdown header missing")

        # 4. Live mock server: muse with SWA tail recall PASS
        st_ok.last_requests.clear()
        ns_muse = parse_args([
            "--url", f"http://127.0.0.1:{port}",
            "--lengths", "4096",
            "--model-arch", "muse",
            "--evict-only",
            "--idle-wait-s", "2.0",
            "--idle-poll-interval-s", "0.05",
            "--idle-stable-polls", "2",
        ])
        rep_muse = run_benchmark(ns_muse)
        check(rep_muse["passed"] is True, f"mock muse run failed: {rep_muse['gate']}")
        check(rep_muse["tiers"][0]["phase2"]["recall"]["swa_hits"] == 1, "muse SWA tail recall should be 1/1")
        check(
            all(
                r["max_tokens"] == 384 and r["reasoning_effort"] == "low"
                for r in st_ok.last_requests
            ),
            f"muse request payload mismatch: {st_ok.last_requests}",
        )
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=2.0)

    # 5. Live mock server: muse dropping SWA tail must FAIL
    st_swa_bad = _MockSsdState(drop_swa=True)
    srv2 = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _make_mock_handler(st_swa_bad))
    port2 = srv2.server_address[1]
    t2 = threading.Thread(target=srv2.serve_forever, daemon=True)
    t2.start()
    try:
        ns_bad = parse_args([
            "--url", f"http://127.0.0.1:{port2}",
            "--lengths", "4096",
            "--model-arch", "muse",
            "--evict-only",
            "--idle-wait-s", "1.0",
            "--idle-poll-interval-s", "0.05",
            "--idle-stable-polls", "2",
        ])
        rep_bad = run_benchmark(ns_bad)
        check(rep_bad["passed"] is False, "dropping SWA tail must fail muse gate")
    finally:
        srv2.shutdown()
        srv2.server_close()
        t2.join(timeout=2.0)

    # 6. Gate threshold checks for 1M restore <= 6.0s (>= 170,000 tok/s), cached_tokens >= 85%, and d2_defer_timeouts == 0
    fake_1m_ok = [{
        "target_len": 1032192,
        "phase1": {"ok": True},
        "phase2": {
            "ok": True,
            "prompt_tokens": 1032192,
            "cached_tokens": int(0.95 * 1032192),
            "ttft_s": 5.4,
            "effective_restore_tok_s": 191146.7,
            "recall": {"core_hits": 4, "core_total": 4, "swa_hits": 0, "swa_total": 0, "all_core_recalled": True, "all_swa_recalled": True},
        },
    }]
    g_1m_ok = evaluate_ssd_gates(
        fake_1m_ok, model_arch="qwen4", five_xx_count=0, d2_defer_timeouts_total=0.0, d2_defer_timeouts_delta=0.0, require_1m_tier=True
    )
    check(g_1m_ok["passed"] is True, f"1M pass gate failed: {g_1m_ok}")

    # Negative check: silent fallback to cold prefill (cached_tokens == 0) MUST fail the gate!
    fake_1m_miss = json.loads(json.dumps(fake_1m_ok))
    fake_1m_miss[0]["phase2"]["cached_tokens"] = 0
    g_1m_miss = evaluate_ssd_gates(
        fake_1m_miss, model_arch="qwen4", five_xx_count=0, d2_defer_timeouts_total=0.0, d2_defer_timeouts_delta=0.0, require_1m_tier=True
    )
    check(
        g_1m_miss["passed"] is False and g_1m_miss["failed_count"] == 1
        and any("SSD Prefix Hit" in c["name"] and c["status"] == "FAIL" for c in g_1m_miss["checks"]),
        f"cached_tokens==0 must fail SSD prefix hit gate, got {g_1m_miss}",
    )

    fake_1m_slow = json.loads(json.dumps(fake_1m_ok))
    fake_1m_slow[0]["phase2"]["ttft_s"] = 6.5
    fake_1m_slow[0]["phase2"]["effective_restore_tok_s"] = 158798.8
    g_1m_slow = evaluate_ssd_gates(
        fake_1m_slow, model_arch="qwen4", five_xx_count=1, d2_defer_timeouts_total=2.0, d2_defer_timeouts_delta=2.0, require_1m_tier=True
    )
    check(g_1m_slow["passed"] is False and g_1m_slow["failed_count"] == 4, f"expected 4 failures, got {g_1m_slow}")

    # 7. C-405: extract_phase1_baseline_ttft_ms + async post-TTFT drain before restart + Phase 1 TTFT overhead gate
    base_v5 = {
        "tiers": [
            {"target_len": 4096, "phase1": {"ok": True, "ttft_ms": 500.0}},
            {"target_len": 32768, "phase1": {"ok": True, "ttft_ms": 4000.0}},
            {"target_len": 131072, "phase1": {"ok": True, "ttft_ms": 16000.0}},
        ]
    }
    base_q4 = {
        "tiers": [
            {"concurrency": 1, "target_len": 4096, "ok": 1, "ttft_ms": 510.0},
            {"concurrency": 4, "target_len": 4096, "ok": 4, "ttft_ms": 999.0},
            {"concurrency": 1, "target_len": 32768, "ok": 1, "ttft_ms": 4050.0},
            {"concurrency": 1, "target_len": 131072, "ok": 1, "ttft_ms": 16100.0},
        ]
    }
    ex_v5 = extract_phase1_baseline_ttft_ms(base_v5)
    ex_q4 = extract_phase1_baseline_ttft_ms(base_q4)
    check(ex_v5 == {4096: 500.0, 32768: 4000.0, 131072: 16000.0}, f"unexpected v5 baseline extract: {ex_v5}")
    check(ex_q4 == {4096: 510.0, 32768: 4050.0, 131072: 16100.0}, f"unexpected q4 baseline extract: {ex_q4}")

    # Delayed async post-TTFT export: Phase 2 flush must wait until used_bytes > 0 & inflight == 0
    st_async = _MockSsdState(async_write_delay_s=0.15)
    srv3 = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _make_mock_handler(st_async))
    port3 = srv3.server_address[1]
    t3 = threading.Thread(target=srv3.serve_forever, daemon=True)
    t3.start()
    try:
        ns_async = parse_args([
            "--url", f"http://127.0.0.1:{port3}",
            "--lengths", "4096",
            "--model-arch", "qwen4",
            "--evict-only",
            "--evict-endpoint", "/admin/kv_cache/evict",
            "--max-phase1-ttft-overhead-pct", "2.0",
            "--idle-wait-s", "3.0",
            "--idle-poll-interval-s", "0.05",
            "--idle-stable-polls", "2",
        ])
        rep_async = run_benchmark(ns_async)
        check(rep_async["passed"] is True, f"async post-TTFT export test failed: {rep_async['gate']}")
        check(
            st_async.used_bytes_at_evict is not None and st_async.used_bytes_at_evict > 0.0,
            f"flush ran before async SSD export drained: used_bytes_at_evict={st_async.used_bytes_at_evict}",
        )
        check(rep_async["tiers"][0]["write_idle"]["saw_growth"] is True, "expected saw_growth=True for async cold write")
        check(rep_async["post_phase1_drain"]["idle_reached"] is True, "expected post_phase1_drain idle_reached=True")
        md_async = render_markdown_report(rep_async)
        check("Post-P1 SSD Drain (pre-restart)" in md_async, "markdown missing post-P1 SSD drain summary")
    finally:
        srv3.shutdown()
        srv3.server_close()
        t3.join(timeout=2.0)

    # Phase 1 TTFT overhead PASS (+0.8%) vs FAIL (+12.5% at 4K & undrained pre-restart state)
    def mk_p1_tier(ln: int, p1_ms: float, idle_ok: bool = True) -> dict[str, Any]:
        return {
            "target_len": ln,
            "phase1": {"ok": True, "ttft_ms": p1_ms},
            "write_idle": {"idle_reached": idle_ok, "saw_growth": True, "final_used_bytes": 1024.0, "last_metrics": {"sm75_ssd_kv_used_bytes": 1024.0}},
            "phase2": {
                "ok": True,
                "prompt_tokens": ln,
                "cached_tokens": ln,
                "ttft_s": 0.1,
                "effective_restore_tok_s": ln / 0.1,
                "recall": {"core_hits": 4, "core_total": 4, "swa_hits": 0, "swa_total": 0, "all_core_recalled": True, "all_swa_recalled": True},
            },
        }

    p1_pass_tiers = [mk_p1_tier(4096, 504.0), mk_p1_tier(32768, 4032.0), mk_p1_tier(131072, 16128.0)]
    g_p1_ok = evaluate_ssd_gates(
        p1_pass_tiers,
        model_arch="qwen4",
        five_xx_count=0,
        d2_defer_timeouts_total=0.0,
        d2_defer_timeouts_delta=0.0,
        max_phase1_ttft_overhead_pct=2.0,
        phase1_baseline_ttft_ms=ex_v5,
        post_phase1_drain={"idle_reached": True, "final_used_bytes": 4096.0, "wait_ms": 100.0, "last_metrics": {"sm75_ssd_kv_used_bytes": 4096.0}},
    )
    check(g_p1_ok["passed"] is True, f"Phase 1 +0.8% overhead gate should pass: {g_p1_ok}")

    p1_fail_tiers = [mk_p1_tier(4096, 562.5), mk_p1_tier(32768, 4020.0), mk_p1_tier(131072, 16100.0)]
    g_p1_bad = evaluate_ssd_gates(
        p1_fail_tiers,
        model_arch="qwen4",
        five_xx_count=0,
        d2_defer_timeouts_total=0.0,
        d2_defer_timeouts_delta=0.0,
        max_phase1_ttft_overhead_pct=2.0,
        phase1_baseline_ttft_ms=ex_v5,
        post_phase1_drain={"idle_reached": False, "final_used_bytes": 2048.0, "wait_ms": 3000.0, "last_metrics": {"sm75_ssd_kv_used_bytes": 2048.0}},
    )
    check(
        g_p1_bad["passed"] is False and g_p1_bad["failed_count"] == 2
        and any("L=4096 Phase 1 TTFT Overhead" in c["name"] and c["status"] == "FAIL" for c in g_p1_bad["checks"])
        and any("Post-TTFT SSD Drain" in c["name"] and c["status"] == "FAIL" for c in g_p1_bad["checks"]),
        f"Phase 1 +12.5% overhead + undrained state should fail 2 checks: {g_p1_bad}",
    )

    g_p1_no_overlap = evaluate_ssd_gates(
        [mk_p1_tier(4096, 504.0)],
        model_arch="qwen4",
        five_xx_count=0,
        d2_defer_timeouts_total=0.0,
        d2_defer_timeouts_delta=0.0,
        max_phase1_ttft_overhead_pct=2.0,
        phase1_baseline_ttft_ms={65536: 8000.0},
    )
    check(
        g_p1_no_overlap["passed"] is False
        and any("Baseline Overlap" in c["name"] and c["status"] == "FAIL" for c in g_p1_no_overlap["checks"]),
        f"expected baseline overlap failure: {g_p1_no_overlap}",
    )

    # 8. G3-B regression: multi-tier cold fill WITHOUT inflight gauge + delayed Rayon SHA-256 on final tier
    st_no_inflight = _MockSsdState(async_write_delay_s=0.25, expose_inflight=False)
    srv4 = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _make_mock_handler(st_no_inflight))
    port4 = srv4.server_address[1]
    t4 = threading.Thread(target=srv4.serve_forever, daemon=True)
    t4.start()
    try:
        ns_no_inf = parse_args([
            "--url", f"http://127.0.0.1:{port4}",
            "--lengths", "2048,4096",
            "--model-arch", "qwen4",
            "--evict-only",
            "--evict-endpoint", "/admin/kv_cache/evict",
            "--idle-wait-s", "5.0",
            "--idle-poll-interval-s", "0.05",
            "--idle-stable-polls", "2",
            "--post-p1-stable-s", "0.4",
        ])
        rep_no_inf = run_benchmark(ns_no_inf)
        tier1_used = float(rep_no_inf["tiers"][0]["write_idle"]["final_used_bytes"] or 0.0)
        drain_no_inf = rep_no_inf["post_phase1_drain"]
        check(rep_no_inf["passed"] is True, f"no-inflight delayed multi-tier test failed: {rep_no_inf['gate']}")
        check(drain_no_inf["has_inflight_metric"] is False, f"expected has_inflight_metric=False: {drain_no_inf}")
        check(drain_no_inf["idle_reached"] is True and drain_no_inf["saw_growth"] is True, f"drain did not observe final tier growth: {drain_no_inf}")
        check(
            drain_no_inf["stable_elapsed_ms"] >= 400.0 and drain_no_inf["wait_ms"] >= 400.0,
            f"drain exited before post-p1-stable-s=0.4s elapsed: {drain_no_inf}",
        )
        check(
            st_no_inflight.used_bytes_at_evict is not None and st_no_inflight.used_bytes_at_evict > tier1_used > 0.0,
            f"flush ran before final tier committed: evict={st_no_inflight.used_bytes_at_evict}, tier1={tier1_used}",
        )
        check(parse_args([]).post_p1_stable_s == 8.0, "default --post-p1-stable-s must be 8.0")
    finally:
        srv4.shutdown()
        srv4.server_close()
        t4.join(timeout=2.0)

    if failures:
        for f in failures:
            print(f"[SELF-TEST FAIL] {f}", file=sys.stderr)
        return 1
    print("[SELF-TEST PASS] bench_v5_ssd_prefix_cache.py: metrics, needles, qwen4/muse mock HTTP, async post-TTFT drain, no-inflight G3-B drain, phase1 TTFT overhead, 1M gates OK.")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="End-to-end live verifier for native Rust L3 V5 O_DIRECT SSD Prefix Cache."
    )
    p.add_argument("--url", default="http://127.0.0.1:8000", help="OpenAI-compatible sm75-rt base URL.")
    p.add_argument("--api-key", default=None, help="Bearer token (falls back to $VLLM_API_KEY).")
    p.add_argument("--model", default=None, help="Model ID (auto-discovered from /v1/models if omitted).")
    p.add_argument(
        "--lengths",
        default=",".join(str(x) for x in DEFAULT_LENGTHS),
        help="Comma-separated tier lengths (default: 32768,131072,262144,524288,1032192; supports K/M).",
    )
    p.add_argument(
        "--model-arch",
        choices=("qwen4", "muse"),
        default="qwen4",
        help="Model architecture (muse also verifies trailing SWA-2048 window recall post-restore).",
    )
    p.add_argument(
        "--ssd-cache-dir",
        default=DEFAULT_SSD_CACHE_DIR,
        help=f"V5 SSD cache directory (default: {DEFAULT_SSD_CACHE_DIR}).",
    )
    p.add_argument(
        "--restart-cmd",
        default=None,
        help="Shell command to cold-restart server between Phase 1 and Phase 2 (supports {url}).",
    )
    p.add_argument(
        "--evict-only",
        action="store_true",
        help="Flush L1/L2 without cold restart (optionally invokes --evict-endpoint and/or --flush-cmd).",
    )
    p.add_argument(
        "--evict-endpoint",
        default=None,
        help="Optional POST endpoint (e.g. /admin/kv_cache/evict) called under --evict-only.",
    )
    p.add_argument(
        "--flush-cmd",
        default=None,
        help="Optional shell command executed under --evict-only to flush L1/L2 cache.",
    )
    p.add_argument("--health-timeout", type=float, default=300.0, help="Readiness wait timeout after restart (s).")
    p.add_argument("--idle-wait-s", type=float, default=60.0, help="Max wait for write coordinator idle (s).")
    p.add_argument("--idle-poll-interval-s", type=float, default=0.5, help="Poll interval for /metrics idle wait (s).")
    p.add_argument("--idle-stable-polls", type=int, default=3, help="Consecutive stable polls required for idle.")
    p.add_argument(
        "--post-p1-stable-s",
        type=float,
        default=8.0,
        help="Min seconds sm75_ssd_kv_used_bytes must stay stable post-Phase-1 before restart when /metrics lacks an inflight gauge (default: 8.0).",
    )
    p.add_argument("--max-1m-restore-s", type=float, default=6.0, help="1M SSD restore TTFT ceiling (s).")
    p.add_argument("--min-1m-restore-tok-s", type=float, default=170000.0, help="1M SSD restore throughput floor (tok/s).")
    p.add_argument("--min-cached-ratio", type=float, default=0.85, help="Min Phase 2 cached_tokens / prompt_tokens ratio (default: 0.85).")
    p.add_argument(
        "--max-phase1-ttft-overhead-pct",
        type=float,
        default=None,
        help="Optional max Phase 1 cold-fill TTFT overhead %% (at 4K/32K/131K vs --phase1-baseline-json, or verifies clean post-TTFT export & SSD drain).",
    )
    p.add_argument(
        "--phase1-baseline-json",
        type=Path,
        default=None,
        help="Optional baseline JSON (v5-ssd or qwen4-10k report) for --max-phase1-ttft-overhead-pct comparison.",
    )
    p.add_argument("--require-1m-tier", action="store_true", help="Fail if no >= 1,000,000 token tier is present.")
    p.add_argument("--tokens-per-word", type=float, default=1.56, help="Prompt sizing ratio (default: 1.56).")
    p.add_argument("--max-tokens", type=int, default=384, help="Max generated tokens per recall query (default: 384).")
    p.add_argument("--timeout", type=float, default=600.0, help="Per-request HTTP/SSE timeout in seconds.")
    p.add_argument("--seed", type=int, default=42, help="Deterministic needle/haystack seed.")
    p.add_argument("--run-id", default=None, help="Unique salt tag for cold Phase 1 fill.")
    p.add_argument("--insecure", action="store_true", help="Skip TLS verification for https:// URLs.")
    p.add_argument("--json-out", type=Path, default=None, help="Output structured JSON report path.")
    p.add_argument("--md-out", type=Path, default=None, help="Output Markdown summary report path.")
    p.add_argument("--self-test", action="store_true", help="Run offline mock-HTTP self-test and exit.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        return run_self_test()

    if args.restart_cmd and args.evict_only:
        print("ERROR: --restart-cmd and --evict-only are mutually exclusive", file=sys.stderr)
        return 2

    if args.phase1_baseline_json is not None and not args.phase1_baseline_json.exists():
        print(f"ERROR: --phase1-baseline-json not found: {args.phase1_baseline_json}", file=sys.stderr)
        return 2

    report = run_benchmark(args)
    md = render_markdown_report(report)
    print()
    print(md)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
        )
        print(f"\n[INFO] Wrote JSON report: {args.json_out}")
    if args.md_out is not None:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(md + "\n", encoding="utf-8", newline="\n")
        print(f"[INFO] Wrote Markdown summary: {args.md_out}")

    return 0 if report.get("passed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
