#!/usr/bin/env python3
"""VLLM-SM75-RT Track II: Muse-Glimmer-1.5-30B-NVFP4 End-to-End Verification Suite.

Pure Python 3 stdlib (zero third-party pip dependencies; safe under `python3 -B`).

Modules selectable via `--suite all|parity|swa|long|atem|vision|dflash|perf` (CSV supported):
  - parity : Deterministic greedy (`temperature=0`) repeatability + non-garbled structure check.
  - swa    : Cross-2048 sliding-window boundary recall (e.g. 3072 / 8192 tokens) proving 13 global
             NoPE layers recall pre-window facts while 39 SWA-2048 ring layers do not corrupt/alias.
  - long   : 32K / 131K / 262K (optional 512K) Needle-in-a-Haystack 100% passkey hit verification.
  - atem   : `reasoning_effort` (`low`/`medium`/`high`/`xhigh`) separation of `reasoning_content`
             vs `content`, single & parallel OpenAI `tools` (`<atem:function_calls>` with
             `<`, `>`, `&`, multiline strings), streaming tool_calls reassembly, and Anthropic
             `/v1/messages` compatibility (non-streaming + SSE + tool_use).
  - vision : Programmatic pure-stdlib PNG generation (no external image files), multimodal color
             quadrant verification, `/metrics` / `nvidia-smi` polling confirming
             `SM75_VISION=ephemeral` returns idle VRAM to baseline, and an ephemeral vision
             cache-hit timing check (second identical image verifies zero VRAM leak and faster ViT latency).
  - dflash : DFlash-2 (`-NVFP4-assistant`) acceptance-rate telemetry delta + client cancel and
             mixed concurrent traffic zero-5xx resilience check.
  - perf   : C=1 / C=4 cold Prefill & Decode sweep verifying Prefill >= 3,200 tok/s and:
             * `--gate-profile v0210` (default): Plain C=1 >= 55 tok/s, DFlash-2 C=1 >= 180 tok/s
             * `--gate-profile v0220` (56-SM Gate 3): Plain C=1 >= 60.0, Plain C=4 Agg >= 180.0,
               DFlash-2 C=1 >= 165.0, DFlash-2 C=4 Agg >= 260.0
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
import os
import random
import re
import socket
import ssl
import statistics
import struct
import subprocess
import sys
import threading
import time
import urllib.parse
import zlib
from pathlib import Path
from typing import Any

ALL_SUITES: tuple[str, ...] = ("parity", "swa", "long", "atem", "vision", "dflash", "perf")
DEFAULT_SWA_LENGTHS: tuple[int, ...] = (3072, 8192)
DEFAULT_LONG_LENGTHS: tuple[int, ...] = (32768, 131072, 262144)
DEFAULT_LONG_DEPTHS: tuple[float, ...] = (0.10, 0.50, 0.90)
DEFAULT_PERF_LENGTHS: tuple[int, ...] = (512, 4096, 8192, 32768)
REASONING_EFFORTS: tuple[str, ...] = ("low", "medium", "high", "xhigh")

PERF_GATE_PROFILES: dict[str, dict[str, float | None]] = {
    "v0210": {
        "min_prefill_tok_s": 3200.0,
        "min_plain_c1_tok_s": 55.0,
        "min_plain_c4_agg_tok_s": None,
        "min_dflash_c1_tok_s": 180.0,
        "min_dflash_c4_agg_tok_s": None,
    },
    "v0220": {
        "min_prefill_tok_s": 3200.0,
        "min_plain_c1_tok_s": 60.0,
        "min_plain_c4_agg_tok_s": 180.0,
        "min_dflash_c1_tok_s": 165.0,
        "min_dflash_c4_agg_tok_s": 260.0,
    },
}

# Leak markers that must never appear in clean parsed assistant `content`.
LEAKED_TEMPLATE_MARKERS: tuple[str, ...] = (
    "<|start|>",
    "<|eot|>",
    "<|eom|>",
    "<|message|>",
    "<atem:function_calls>",
    "<atem:invoke",
    "<atem:parameter",
)

HAYSTACK_SENTENCES: tuple[str, ...] = (
    "Hydrographic survey teams mapped the abyssal plain south of the fracture zone using dual-frequency echo sounders calibrated against conductivity-temperature-depth casts.",
    "Municipal water districts replaced cast-iron trunk mains installed in the 1920s with cement-lined ductile iron pipes fitted with acoustic leak-detection sensors.",
    "High-altitude botanical stations logged earlier alpine snowmelt across granite scree slopes, shifting peak pollination windows by nearly eleven days over two decades.",
    "Structural metallurgists measured fatigue crack propagation in friction-stir-welded aluminum-lithium fuselage panels subjected to humid salt-fog cycling.",
    "Archival conservators digitized brittle nitrate cinema reels in climate-controlled vaults while cross-indexing production ledgers and handwritten cue sheets.",
    "Geothermal reservoir engineers monitored microseismic swarms along fractured basaltic formations during closed-loop tracer injection experiments.",
    "Transcontinental freight dispatchers balanced locomotive tractive effort across steep mountain grades by synchronizing distributed power units at mid-train.",
    "Acoustical architects modeled flutter echoes inside vaulted limestone galleries using ray-tracing simulations and porous mineral-wool bass traps.",
    "Coastal ornithologists tracked juvenile pelagic shearwaters using solar-powered satellite tags that transmitted barometric altitude and foraging trajectories.",
    "Semiconductor metrology labs inspected extreme-ultraviolet photomask pellicles for sub-50-nanometer particulate defects prior to wafer exposure lots.",
    "Subterranean transit authorities upgraded tunnel ventilation dampers and linear heat-detection fiber cables throughout twenty-two kilometers of bored rock.",
    "Agricultural soil chemists compared biochar amendment rates across clay-loam test plots to quantify nitrate leaching and microbial respiration stability.",
    "Maritime historians reconstructed seventeenth-century Baltic timber trade routes from customs toll registers preserved in coastal port archives.",
    "Precision horologists evaluated silicon escapement wheels under varying magnetic flux densities to verify isochronism across six spatial orientations.",
    "Atmospheric physicists launched balloon-borne optical hygrometers into the lower stratosphere to validate satellite limb-sounding water vapor retrievals.",
    "Power-grid operators tuned synchronous condenser inertia constants to dampen inter-area frequency oscillations following sudden HVDC interconnector trips.",
)

PARITY_PROMPTS: tuple[dict[str, str], ...] = (
    {"id": "math_exact", "prompt": "Compute 17 * 23 + 19 exactly. Reply with only the integer.", "expect_substr": "410"},
    {"id": "code_py", "prompt": "Write a concise Python function `add_unique(seq: list[int]) -> list[int]` preserving first-seen order. Output code only."},
    {"id": "cn_reason", "prompt": "甲说乙在说谎，乙说丙在说谎，丙说甲和乙都在说谎。三人只有一人说真话，请一步一步简洁说明谁说了真话，并在末尾写结论。"},
    {"id": "json_struct", "prompt": "Return a single minified JSON object with keys `model` ('muse'), `layers` (52), `swa` (2048). Output JSON only."},
)

_SPEC_COUNTER_RE = re.compile(
    r'^sm75_spec_accounting_tokens_total\{[^}]*stage="(?P<stage>[^"]+)"[^}]*\}\s+(?P<val>[0-9.eE+-]+)\s*$'
)
_VISION_METRIC_RE = re.compile(
    r'^(?P<name>sm75_vision[a-zA-Z0-9_]*)(?:\{[^}]*\})?\s+(?P<val>[0-9.eE+-]+)\s*$'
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


def parse_depths_csv(raw: str) -> list[float]:
    vals: list[float] = []
    for tok in raw.split(","):
        s = tok.strip()
        if not s:
            continue
        v = float(s[:-1]) / 100.0 if s.endswith("%") else float(s)
        if v > 1.0:
            v /= 100.0
        if not (0.0 <= v <= 1.0):
            raise ValueError(f"depth out of [0,1]: {tok!r}")
        vals.append(v)
    if not vals:
        raise ValueError(f"empty depths CSV: {raw!r}")
    return vals


def parse_suites_csv(raw: str) -> list[str]:
    tokens = [t.strip().lower() for t in raw.split(",") if t.strip()]
    if not tokens or "all" in tokens:
        return list(ALL_SUITES)
    out: list[str] = []
    for t in tokens:
        if t not in ALL_SUITES:
            raise ValueError(f"unknown suite {t!r}; valid: all,{','.join(ALL_SUITES)}")
        if t not in out:
            out.append(t)
    return out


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
        raise ValueError(f"unsupported scheme: {parsed.scheme!r}")
    conn.connect()
    if conn.sock is not None:
        try:
            conn.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass
    return conn


def http_request_json(
    base_url: str,
    suffix: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    api_key: str | None = None,
    extra_headers: dict[str, str] | None = None,
    timeout: float = 180.0,
    insecure: bool = False,
) -> tuple[int, Any, str]:
    parsed = urllib.parse.urlparse(base_url)
    path = _join_path(parsed.path, suffix)
    headers: dict[str, str] = {"Accept": "application/json", "Connection": "close"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    if extra_headers:
        headers.update(extra_headers)
    body_bytes: bytes | None = None
    if payload is not None:
        body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
    conn = _open_conn(parsed, timeout=timeout, insecure=insecure)
    try:
        conn.request(method, path, body=body_bytes, headers=headers)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", errors="replace")
        try:
            obj = json.loads(raw) if raw.strip() else None
        except json.JSONDecodeError:
            obj = None
        return resp.status, obj, raw
    finally:
        conn.close()


def http_stream_sse(
    base_url: str,
    suffix: str,
    *,
    payload: dict[str, Any],
    api_key: str | None = None,
    extra_headers: dict[str, str] | None = None,
    timeout: float = 240.0,
    insecure: bool = False,
    cancel_after_chunks: int | None = None,
) -> dict[str, Any]:
    parsed = urllib.parse.urlparse(base_url)
    path = _join_path(parsed.path, suffix)
    body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers: dict[str, str] = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
        "Connection": "close",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    if extra_headers:
        headers.update(extra_headers)

    conn: http.client.HTTPConnection | None = None
    start_t = time.perf_counter()
    first_t: float | None = None
    last_t: float | None = None
    chunks = 0
    prompt_tokens = 0
    completion_tokens = 0
    events: list[tuple[str | None, str]] = []
    text_parts: list[str] = []
    reasoning_parts: list[str] = []
    tool_deltas: dict[int, dict[str, Any]] = {}
    cancelled = False

    try:
        conn = _open_conn(parsed, timeout=timeout, insecure=insecure)
        start_t = time.perf_counter()
        conn.request("POST", path, body=body_bytes, headers=headers)
        resp = conn.getresponse()
        if resp.status != 200:
            err = resp.read().decode("utf-8", errors="replace")
            return {
                "ok": False,
                "http_status": resp.status,
                "error": f"HTTP {resp.status}: {err[:240]}",
                "events": events,
            }
        cur_event: str | None = None
        while True:
            raw_line = resp.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line:
                cur_event = None
                continue
            if line.startswith(":"):
                continue
            if line.startswith("event:"):
                cur_event = line[6:].strip()
                continue
            if not line.startswith("data:"):
                continue
            data_str = line[5:].lstrip()
            if data_str == "[DONE]":
                break
            events.append((cur_event, data_str))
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

            has_tok = False
            choices = obj.get("choices")
            if isinstance(choices, list) and choices and isinstance(choices[0], dict):
                delta = choices[0].get("delta") or {}
                if isinstance(delta, dict):
                    c_txt = delta.get("content")
                    if isinstance(c_txt, str) and c_txt:
                        text_parts.append(c_txt)
                        has_tok = True
                    r_txt = delta.get("reasoning_content")
                    if isinstance(r_txt, str) and r_txt:
                        reasoning_parts.append(r_txt)
                        has_tok = True
                    tcs = delta.get("tool_calls")
                    if isinstance(tcs, list) and tcs:
                        has_tok = True
                        for tc in tcs:
                            if not isinstance(tc, dict):
                                continue
                            idx = int(tc.get("index", 0))
                            slot = tool_deltas.setdefault(
                                idx, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}}
                            )
                            if tc.get("id"):
                                slot["id"] = str(tc["id"])
                            fn = tc.get("function") or {}
                            if isinstance(fn, dict):
                                if fn.get("name"):
                                    slot["function"]["name"] += str(fn["name"])
                                if fn.get("arguments"):
                                    slot["function"]["arguments"] += str(fn["arguments"])
            elif cur_event == "content_block_delta":
                has_tok = True

            if has_tok:
                now = time.perf_counter()
                chunks += 1
                if first_t is None:
                    first_t = now
                last_t = now
                if cancel_after_chunks is not None and chunks >= cancel_after_chunks:
                    cancelled = True
                    break

        end_t = time.perf_counter()
    except Exception as exc:
        return {
            "ok": False,
            "http_status": 0,
            "error": f"{type(exc).__name__}: {exc}",
            "events": events,
        }
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass

    if cancelled:
        return {
            "ok": True,
            "cancelled": True,
            "http_status": 200,
            "chunks": chunks,
            "events": events,
        }
    if first_t is None or last_t is None:
        return {
            "ok": False,
            "http_status": 200,
            "error": "stream completed with zero generated chunks",
            "events": events,
        }
    gen_tok = completion_tokens if completion_tokens > 0 else chunks
    ttft_s = max(1e-9, first_t - start_t)
    dec_s = max(0.0, last_t - first_t)
    return {
        "ok": True,
        "http_status": 200,
        "prompt_tokens": prompt_tokens,
        "gen_tokens": gen_tok,
        "chunks": chunks,
        "ttft_ms": ttft_s * 1000.0,
        "prefill_tok_s": (prompt_tokens / ttft_s) if prompt_tokens > 0 else 0.0,
        "decode_tok_s": ((gen_tok - 1) / dec_s) if (gen_tok > 1 and dec_s > 0) else 0.0,
        "content": "".join(text_parts),
        "reasoning_content": "".join(reasoning_parts),
        "tool_calls": [tool_deltas[k] for k in sorted(tool_deltas)],
        "events": events,
    }


def discover_model_id(base_url: str, api_key: str | None, insecure: bool = False) -> tuple[str, int | None]:
    st, data, raw = http_request_json(base_url, "/v1/models", api_key=api_key, timeout=20.0, insecure=insecure)
    if st != 200 or not isinstance(data, dict):
        raise RuntimeError(f"GET /v1/models failed (HTTP {st}): {raw[:200]}")
    items = data.get("data") or []
    if not items or not isinstance(items[0], dict) or not items[0].get("id"):
        raise RuntimeError(f"GET /v1/models returned empty list: {raw[:200]}")
    ml = items[0].get("max_model_len")
    return str(items[0]["id"]), (int(ml) if isinstance(ml, int) and ml > 0 else None)


def fetch_metrics_text(base_url: str, api_key: str | None, insecure: bool = False) -> str | None:
    parsed = urllib.parse.urlparse(base_url)
    path = _join_path(parsed.path, "/metrics")
    headers = {"Accept": "text/plain", "Connection": "close"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    conn: http.client.HTTPConnection | None = None
    try:
        conn = _open_conn(parsed, timeout=5.0, insecure=insecure)
        conn.request("GET", path, headers=headers)
        resp = conn.getresponse()
        if resp.status != 200:
            return None
        return resp.read().decode("utf-8", errors="replace")
    except Exception:
        return None
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass


def parse_spec_counters(prom_text: str | None) -> dict[str, float]:
    out: dict[str, float] = {}
    if not prom_text:
        return out
    for line in prom_text.splitlines():
        m = _SPEC_COUNTER_RE.match(line.strip())
        if m:
            st = m.group("stage")
            out[st] = out.get(st, 0.0) + float(m.group("val"))
    return out


def parse_vision_metrics(prom_text: str | None) -> dict[str, float]:
    out: dict[str, float] = {}
    if not prom_text:
        return out
    for line in prom_text.splitlines():
        m = _VISION_METRIC_RE.match(line.strip())
        if m:
            out[m.group("name")] = float(m.group("val"))
    return out


def fetch_spec_decode_snapshot(base_url: str, api_key: str | None, insecure: bool = False) -> dict[str, Any] | None:
    headers = {"x-api-key-hash": hashlib.sha256(api_key.encode("utf-8")).hexdigest()} if api_key else None
    try:
        st, data, _ = http_request_json(
            base_url, "/monitor/spec_decode", api_key=api_key, extra_headers=headers, timeout=5.0, insecure=insecure
        )
        return data if (st == 200 and isinstance(data, dict)) else None
    except Exception:
        return None


def query_nvidia_smi_used_mib() -> list[float] | None:
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        if proc.returncode != 0:
            return None
        vals = [float(ln.strip()) for ln in proc.stdout.splitlines() if ln.strip()]
        return vals if vals else None
    except Exception:
        return None


# Pure stdlib PNG encoder (`struct` + `zlib`, zero Pillow/numpy dependencies).
def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def encode_rgb_png(width: int, height: int, rgb_bytes: bytes) -> bytes:
    expected = width * height * 3
    if len(rgb_bytes) != expected:
        raise ValueError(f"rgb_bytes length {len(rgb_bytes)} != {expected}")
    raw_rows = bytearray()
    stride = width * 3
    for y in range(height):
        raw_rows.append(0)  # PNG filter type 0 (None)
        raw_rows.extend(rgb_bytes[y * stride : (y + 1) * stride])
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(bytes(raw_rows), level=6)
    return b"\x89PNG\r\n\x1a\n" + _png_chunk(b"IHDR", ihdr) + _png_chunk(b"IDAT", idat) + _png_chunk(b"IEND", b"")


def make_quadrant_test_png(size: int = 224) -> bytes:
    """Create a crisp 4-quadrant RGB PNG: TL=RED, TR=GREEN, BL=BLUE, BR=YELLOW."""
    half = size // 2
    buf = bytearray(size * size * 3)
    for y in range(size):
        row_off = y * size * 3
        top = y < half
        for x in range(size):
            left = x < half
            if top and left:
                rgb = (240, 24, 24)      # red
            elif top and not left:
                rgb = (24, 210, 48)      # green
            elif not top and left:
                rgb = (24, 72, 240)      # blue
            else:
                rgb = (248, 224, 24)     # yellow
            # Thin crisp white cross divider for visual clarity
            if abs(x - half) < 3 or abs(y - half) < 3:
                rgb = (255, 255, 255)
            off = row_off + x * 3
            buf[off : off + 3] = rgb
    return encode_rgb_png(size, size, bytes(buf))


def check_text_sanity(text: str) -> list[str]:
    """Return list of structural/garble issues found in model output text."""
    issues: list[str] = []
    if not text or not text.strip():
        issues.append("empty output")
        return issues
    if "\ufffd" in text:
        issues.append("contains U+FFFD replacement char")
    for marker in LEAKED_TEMPLATE_MARKERS:
        if marker in text:
            issues.append(f"leaked raw marker {marker!r}")
    # Degenerate single-character run (>= 24 identical non-whitespace chars)
    if re.search(r"(\S)\1{23,}", text):
        issues.append("degenerate repeated character run")
    # Degenerate short phrase loop
    if len(text) >= 120:
        sample = text.strip()
        if len(set(sample)) <= 4:
            issues.append("extremely low character diversity")
    return issues


def build_haystack_prompt(
    target_tokens: int,
    *,
    needles: list[tuple[float, str]],
    question: str,
    salt: str,
    tokens_per_word: float = 1.32,
    seed: int = 42,
) -> str:
    """Assemble deterministic haystack placing each (depth_frac, sentence) at requested depth."""
    sorted_needles = sorted(needles, key=lambda pair: pair[0])
    needle_words = sum(len(s.split()) for _, s in sorted_needles)
    header = f"{salt}Long-Context Archive Verification (target={target_tokens} tokens).\n\n"
    footer = f"\n\nQuestion: {question}"
    overhead_words = len(header.split()) + len(footer.split()) + needle_words
    body_words = max(40, int((target_tokens - 48) / max(0.3, tokens_per_word)) - overhead_words)

    rng = random.Random(seed + target_tokens)
    paras: list[str] = []
    words = 0
    idx = rng.randrange(len(HAYSTACK_SENTENCES))
    while words < body_words:
        line = f"Log {len(paras) + 1:05d}: {HAYSTACK_SENTENCES[idx % len(HAYSTACK_SENTENCES)]}\n"
        paras.append(line)
        words += len(line.split())
        idx += 3 + (len(paras) % 5)

    # Insert needles from back to front so earlier indices stay valid.
    for depth, needle_text in reversed(sorted_needles):
        pos = max(0, min(len(paras), int(round(depth * len(paras)))))
        paras.insert(pos, f"\n[RECORD] {needle_text}\n\n")

    return header + "".join(paras) + footer


# ---------------------------------------------------------------------------
# Verification Suites
# ---------------------------------------------------------------------------

def suite_parity(args: argparse.Namespace, model_id: str, api_key: str | None) -> dict[str, Any]:
    cases: list[dict[str, Any]] = []
    passed = True
    for item in PARITY_PROMPTS:
        outputs: list[str] = []
        reasonings: list[str] = []
        issues: list[str] = []
        for rep in range(args.parity_repeats):
            st, data, raw = http_request_json(
                args.url,
                "/v1/chat/completions",
                method="POST",
                payload={
                    "model": model_id,
                    "messages": [{"role": "user", "content": item["prompt"]}],
                    "reasoning_effort": "low",
                    "temperature": 0.0,
                    "top_p": 1.0,
                    "seed": args.seed,
                    "max_tokens": 256,
                },
                api_key=api_key,
                timeout=args.timeout,
                insecure=args.insecure,
            )
            if st != 200 or not isinstance(data, dict):
                issues.append(f"rep{rep} HTTP {st}: {raw[:120]}")
                continue
            msg = ((data.get("choices") or [{}])[0].get("message")) or {}
            content = str(msg.get("content") or "")
            reasoning = str(msg.get("reasoning_content") or "")
            outputs.append(content)
            reasonings.append(reasoning)
            for iss in check_text_sanity(content):
                issues.append(f"rep{rep}: {iss}")

        deterministic = (
            len(outputs) == args.parity_repeats
            and len(set(outputs)) == 1
            and len(set(reasonings)) == 1
        )
        if not deterministic:
            issues.append("greedy outputs differ across repeats")
        expect = item.get("expect_substr")
        if expect and outputs and expect not in outputs[0]:
            issues.append(f"expected substring {expect!r} missing from {outputs[0][:80]!r}")

        ok = len(issues) == 0
        if not ok:
            passed = False
        cases.append({
            "id": item["id"],
            "passed": ok,
            "deterministic": deterministic,
            "sample_output": (outputs[0][:160] if outputs else ""),
            "issues": issues,
        })
    return {"suite": "parity", "passed": passed, "cases": cases}


def suite_swa(args: argparse.Namespace, model_id: str, api_key: str | None) -> dict[str, Any]:
    """Cross-2048 sliding window boundary recall & ring wraparound isolation test."""
    swa_lengths = parse_lengths_csv(args.swa_lengths)
    rng = random.Random(args.seed + 2048)
    cases: list[dict[str, Any]] = []
    passed = True

    for length in swa_lengths:
        front_key = f"{rng.randint(10000000, 99999999)}"
        mid_key = f"{rng.randint(10000000, 99999999)}"
        recent_key = f"{rng.randint(10000000, 99999999)}"
        while len({front_key, mid_key, recent_key}) < 3:
            recent_key = f"{rng.randint(10000000, 99999999)}"

        needles = [
            (0.03, f"ALPHA_EARLY passkey is {front_key}."),
            (0.45, f"BETA_MID passkey is {mid_key}."),
            (0.95, f"GAMMA_RECENT passkey is {recent_key}."),
        ]
        prompt = build_haystack_prompt(
            length,
            needles=needles,
            question=(
                "List the exact 8-digit passkeys for ALPHA_EARLY, BETA_MID, and GAMMA_RECENT "
                "in the format: ALPHA=<key> BETA=<key> GAMMA=<key>. Output only that line."
            ),
            salt=f"[muse-swa-L{length}-{front_key}] ",
            seed=args.seed + length,
        )
        st, data, raw = http_request_json(
            args.url,
            "/v1/chat/completions",
            method="POST",
            payload={
                "model": model_id,
                "messages": [{"role": "user", "content": prompt}],
                "reasoning_effort": "low",
                "temperature": 0.0,
                "max_tokens": 192,
            },
            api_key=api_key,
            timeout=args.timeout,
            insecure=args.insecure,
        )
        txt = ""
        ptok = 0
        if st == 200 and isinstance(data, dict):
            msg = ((data.get("choices") or [{}])[0].get("message")) or {}
            txt = str(msg.get("content") or "")
            ptok = int((data.get("usage") or {}).get("prompt_tokens") or 0)
        hit_front = front_key in txt
        hit_mid = mid_key in txt
        hit_recent = recent_key in txt
        ok = (st == 200) and hit_front and hit_mid and hit_recent
        if not ok:
            passed = False
        cases.append({
            "length": length,
            "prompt_tokens": ptok,
            "passed": ok,
            "hit_front_pre_window": hit_front,
            "hit_mid": hit_mid,
            "hit_recent_in_window": hit_recent,
            "reply": txt[:160] if st == 200 else f"HTTP {st}: {raw[:120]}",
        })

    return {"suite": "swa", "passed": passed, "cases": cases}


def suite_long(
    args: argparse.Namespace,
    model_id: str,
    api_key: str | None,
    server_max_len: int | None,
) -> dict[str, Any]:
    lengths = parse_lengths_csv(args.long_lengths)
    if args.include_512k and 524288 not in lengths:
        lengths.append(524288)
    depths = parse_depths_csv(args.long_depths)
    rng = random.Random(args.seed + 131072)
    probes: list[dict[str, Any]] = []
    hits = 0
    total = 0
    skipped = 0

    for length in lengths:
        if server_max_len is not None and length + 128 > server_max_len:
            if args.allow_skip_over_max_len:
                skipped += len(depths)
                probes.append({
                    "length": length,
                    "status": "SKIP",
                    "reason": f"exceeds server max_model_len={server_max_len}",
                })
                continue
        for depth in depths:
            total += 1
            passkey = f"{rng.randint(10000000, 99999999)}"
            prompt = build_haystack_prompt(
                length,
                needles=[(depth, f"The secret archive passkey is {passkey}. Remember this exact 8-digit code.")],
                question="What is the secret archive passkey? Reply with ONLY the 8-digit number.",
                salt=f"[muse-needle-L{length}-D{int(depth*100)}-{passkey}] ",
                seed=args.seed + length + int(depth * 1000),
            )
            st, data, raw = http_request_json(
                args.url,
                "/v1/chat/completions",
                method="POST",
                payload={
                    "model": model_id,
                    "messages": [{"role": "user", "content": prompt}],
                    "reasoning_effort": "low",
                    "temperature": 0.0,
                    "max_tokens": 256,
                },
                api_key=api_key,
                timeout=max(args.timeout, 600.0 if length >= 262144 else args.timeout),
                insecure=args.insecure,
            )
            txt = ""
            reasoning_chars = 0
            ptok = 0
            if st == 200 and isinstance(data, dict):
                msg = ((data.get("choices") or [{}])[0].get("message")) or {}
                txt = str(msg.get("content") or "")
                reasoning_chars = len(str(msg.get("reasoning_content") or ""))
                ptok = int((data.get("usage") or {}).get("prompt_tokens") or 0)
            ok = (st == 200) and (passkey in txt)
            if ok:
                hits += 1
            probes.append({
                "length": length,
                "depth": depth,
                "prompt_tokens": ptok,
                "passkey": passkey,
                "passed": ok,
                "reasoning_chars": reasoning_chars,
                "reply": txt[:100] if st == 200 else f"HTTP {st}: {raw[:120]}",
            })

    hit_rate = (hits / total) if total > 0 else 0.0
    passed = (total > 0 and hits == total)
    return {
        "suite": "long",
        "passed": passed,
        "hits": hits,
        "total": total,
        "skipped": skipped,
        "hit_rate": round(hit_rate, 4),
        "probes": probes,
    }


def _check_tool_call_special_payload(tool_calls: Any, expected_name: str) -> tuple[bool, str]:
    if not isinstance(tool_calls, list) or not tool_calls:
        return False, "missing tool_calls"
    for tc in tool_calls:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") or {}
        if fn.get("name") != expected_name:
            continue
        raw_args = fn.get("arguments")
        try:
            args_obj = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
        except json.JSONDecodeError as exc:
            return False, f"invalid JSON arguments: {exc}"
        if not isinstance(args_obj, dict):
            return False, "arguments is not a JSON object"
        expr = str(args_obj.get("expression") or args_obj.get("code") or "")
        for needle in ("<", ">", "&", "\n"):
            if needle not in expr:
                return False, f"argument lost {needle!r} in {expr!r}"
        return True, "ok"
    return False, f"tool {expected_name!r} not found in tool_calls"


def suite_atem(args: argparse.Namespace, model_id: str, api_key: str | None) -> dict[str, Any]:
    """ATEM reasoning_effort separation, single/parallel tools, streaming tools, and Anthropic API."""
    checks: dict[str, Any] = {}
    all_ok = True

    # 1. reasoning_effort separation (low / medium / high / xhigh)
    efforts_res: list[dict[str, Any]] = []
    efforts_ok = True
    for eff in REASONING_EFFORTS:
        eff_max_tokens = 1024 if eff in ("high", "xhigh") else 384
        st, data, raw = http_request_json(
            args.url,
            "/v1/chat/completions",
            method="POST",
            payload={
                "model": model_id,
                "messages": [{"role": "user", "content": "If a train travels 90 km in 1.5 hours and then 150 km in 2.5 hours, what is its average speed in km/h?"}],
                "reasoning_effort": eff,
                "temperature": 0.0,
                "max_tokens": eff_max_tokens,
            },
            api_key=api_key,
            timeout=args.timeout,
            insecure=args.insecure,
        )
        ok = False
        r_len = 0
        c_txt = ""
        issues: list[str] = []
        if st == 200 and isinstance(data, dict):
            msg = ((data.get("choices") or [{}])[0].get("message")) or {}
            c_txt = str(msg.get("content") or "")
            r_txt = str(msg.get("reasoning_content") or "")
            r_len = len(r_txt)
            issues.extend(check_text_sanity(c_txt))
            if "60" not in c_txt:
                issues.append("expected answer '60' missing")
            if eff in ("high", "xhigh") and r_len == 0:
                issues.append(f"reasoning_content empty for reasoning_effort={eff}")
            for marker in LEAKED_TEMPLATE_MARKERS:
                if marker in r_txt:
                    issues.append(f"leaked marker {marker!r} inside reasoning_content")
            ok = len(issues) == 0
        else:
            issues.append(f"HTTP {st}: {raw[:120]}")
        if not ok:
            efforts_ok = False
        efforts_res.append({
            "effort": eff,
            "passed": ok,
            "reasoning_chars": r_len,
            "content_sample": c_txt[:100],
            "issues": issues,
        })
    checks["reasoning_effort"] = {"passed": efforts_ok, "cases": efforts_res}
    all_ok = all_ok and efforts_ok

    # 2. Single-step tool call with <, >, &, and multiline string (non-streaming + streaming)
    special_code = 'if (a < b && c > d) {\n  return "ok";\n}'
    record_tool = {
        "type": "function",
        "function": {
            "name": "record_payload",
            "description": "Store a verbatim multi-line source snippet without escaping.",
            "parameters": {
                "type": "object",
                "properties": {
                    "label": {"type": "string"},
                    "code": {"type": "string"},
                },
                "required": ["label", "code"],
            },
        },
    }
    tool_prompt = (
        "Call the tool `record_payload` with label=\"xml_test\" and code set to the exact "
        f"two-to-three-line snippet below verbatim (preserve `<`, `>`, `&`, and newlines):\n{special_code}"
    )
    st, data, raw = http_request_json(
        args.url,
        "/v1/chat/completions",
        method="POST",
        payload={
            "model": model_id,
            "messages": [{"role": "user", "content": tool_prompt}],
            "tools": [record_tool],
            "tool_choice": "auto",
            "reasoning_effort": "low",
            "temperature": 0.0,
            "max_tokens": 768,
        },
        api_key=api_key,
        timeout=args.timeout,
        insecure=args.insecure,
    )
    single_ok = False
    single_msg = f"HTTP {st}"
    if st == 200 and isinstance(data, dict):
        msg = ((data.get("choices") or [{}])[0].get("message")) or {}
        single_ok, single_msg = _check_tool_call_special_payload(msg.get("tool_calls"), "record_payload")
        if check_text_sanity(str(msg.get("content") or "ok")):
            if any(m in str(msg.get("content") or "") for m in LEAKED_TEMPLATE_MARKERS):
                single_ok = False
                single_msg = "leaked ATEM tag in message.content"
    checks["single_tool_special_chars"] = {"passed": single_ok, "detail": single_msg}
    all_ok = all_ok and single_ok

    stream_tool_res = http_stream_sse(
        args.url,
        "/v1/chat/completions",
        payload={
            "model": model_id,
            "messages": [{"role": "user", "content": tool_prompt}],
            "tools": [record_tool],
            "tool_choice": "auto",
            "reasoning_effort": "low",
            "temperature": 0.0,
            "max_tokens": 768,
            "stream": True,
        },
        api_key=api_key,
        timeout=args.timeout,
        insecure=args.insecure,
    )
    st_ok = False
    st_msg = str(stream_tool_res.get("error") or "failed")
    if stream_tool_res.get("ok"):
        st_ok, st_msg = _check_tool_call_special_payload(stream_tool_res.get("tool_calls"), "record_payload")
    checks["stream_tool_special_chars"] = {"passed": st_ok, "detail": st_msg}
    all_ok = all_ok and st_ok

    # 3. Parallel OpenAI tool calls
    parallel_tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather for a city.",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_time",
                "description": "Get local time for a timezone.",
                "parameters": {"type": "object", "properties": {"tz": {"type": "string"}}, "required": ["tz"]},
            },
        },
    ]
    st, data, raw = http_request_json(
        args.url,
        "/v1/chat/completions",
        method="POST",
        payload={
            "model": model_id,
            "messages": [{"role": "user", "content": "Call BOTH get_weather(city='Tokyo') and get_time(tz='Asia/Tokyo') in parallel right now."}],
            "tools": parallel_tools,
            "tool_choice": "auto",
            "reasoning_effort": "low",
            "temperature": 0.0,
            "max_tokens": 768,
        },
        api_key=api_key,
        timeout=args.timeout,
        insecure=args.insecure,
    )
    par_ok = False
    par_names: list[str] = []
    if st == 200 and isinstance(data, dict):
        tcs = (((data.get("choices") or [{}])[0].get("message")) or {}).get("tool_calls") or []
        for tc in tcs:
            if isinstance(tc, dict) and isinstance(tc.get("function"), dict):
                par_names.append(str(tc["function"].get("name") or ""))
        par_ok = ("get_weather" in par_names and "get_time" in par_names)
    checks["parallel_tools"] = {"passed": par_ok, "called": par_names}
    all_ok = all_ok and par_ok

    # 4. Anthropic `/v1/messages` compatibility (non-stream + stream)
    anth_headers = {"anthropic-version": "2023-06-01"}
    if api_key:
        anth_headers["x-api-key"] = api_key
    st, adata, araw = http_request_json(
        args.url,
        "/v1/messages",
        method="POST",
        payload={
            "model": model_id,
            "max_tokens": 768,
            "temperature": 0.0,
            "messages": [{"role": "user", "content": "Compute 12 * 12 and reply with only the integer."}],
        },
        api_key=api_key,
        extra_headers=anth_headers,
        timeout=args.timeout,
        insecure=args.insecure,
    )
    anth_ok = False
    anth_detail = f"HTTP {st}"
    if st == 200 and isinstance(adata, dict):
        blocks = adata.get("content") or []
        texts = [str(b.get("text") or "") for b in blocks if isinstance(b, dict) and b.get("type") == "text"]
        joined = "".join(texts)
        anth_ok = bool(adata.get("stop_reason")) and ("144" in joined)
        anth_detail = f"stop_reason={adata.get('stop_reason')} text={joined[:60]!r}"
    else:
        anth_detail = f"HTTP {st}: {araw[:120]}"

    anth_sse = http_stream_sse(
        args.url,
        "/v1/messages",
        payload={
            "model": model_id,
            "max_tokens": 768,
            "temperature": 0.0,
            "stream": True,
            "messages": [{"role": "user", "content": "Say hello in one short sentence."}],
        },
        api_key=api_key,
        extra_headers=anth_headers,
        timeout=args.timeout,
        insecure=args.insecure,
    )
    sse_events = [ev for ev, _ in anth_sse.get("events", []) if ev]
    anth_sse_ok = bool(
        anth_sse.get("ok") and "message_start" in sse_events and "message_stop" in sse_events
    )
    checks["anthropic_messages"] = {
        "passed": anth_ok and anth_sse_ok,
        "non_stream_ok": anth_ok,
        "non_stream_detail": anth_detail,
        "stream_ok": anth_sse_ok,
        "stream_events_seen": sorted(set(sse_events)),
    }
    all_ok = all_ok and anth_ok and anth_sse_ok

    return {"suite": "atem", "passed": all_ok, "checks": checks}


def _poll_ephemeral_vram_release(
    args: argparse.Namespace,
    vram_before: list[float] | None,
) -> tuple[bool, str, list[float] | None, float | None]:
    vram_after: list[float] | None = None
    vram_delta_max_mib: float | None = None
    vram_ok = True
    vram_status = "unavailable"
    deadline = time.monotonic() + args.vision_release_wait_s
    if vram_before is not None:
        while True:
            cur = query_nvidia_smi_used_mib()
            if cur is not None and len(cur) == len(vram_before):
                vram_after = cur
                vram_delta_max_mib = max(a - b for a, b in zip(cur, vram_before))
                if vram_delta_max_mib <= args.vision_vram_tol_mib:
                    vram_status = "released"
                    vram_ok = True
                    break
            if time.monotonic() >= deadline:
                vram_status = "leaked_or_resident"
                vram_ok = not args.require_ephemeral_vram
                break
            time.sleep(0.5)
    elif args.require_ephemeral_vram:
        vram_ok = False
        vram_status = "nvidia_smi_missing"
    return vram_ok, vram_status, vram_after, vram_delta_max_mib


def suite_vision(args: argparse.Namespace, model_id: str, api_key: str | None) -> dict[str, Any]:
    """Synthetic pure-stdlib PNG multimodal understanding + SM75_VISION=ephemeral VRAM release & cache-hit check."""
    png_bytes = make_quadrant_test_png(size=args.vision_image_size)
    data_url = "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")
    payload = {
        "model": model_id,
        "messages": [{
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": (
                        "This image is divided into 4 equal colored quadrants separated by a white cross. "
                        "State the exact color of each quadrant: top-left, top-right, bottom-left, bottom-right."
                    ),
                },
                {"type": "image_url", "image_url": {"url": data_url}},
            ],
        }],
        "reasoning_effort": "low",
        "temperature": 0.0,
        "max_tokens": 192,
    }
    expected_colors = ("red", "green", "blue", "yellow")

    vram_before = query_nvidia_smi_used_mib()
    vis_metrics_before = parse_vision_metrics(fetch_metrics_text(args.url, api_key, insecure=args.insecure))

    t1_start = time.perf_counter()
    st, data, raw = http_request_json(
        args.url,
        "/v1/chat/completions",
        method="POST",
        payload=payload,
        api_key=api_key,
        timeout=args.timeout,
        insecure=args.insecure,
    )
    first_latency_ms = (time.perf_counter() - t1_start) * 1000.0
    txt = ""
    if st == 200 and isinstance(data, dict):
        txt = str((((data.get("choices") or [{}])[0].get("message")) or {}).get("content") or "")
    low = txt.lower()
    color_hits = {c: (c in low) for c in expected_colors}
    img_ok = (st == 200) and all(color_hits.values()) and not check_text_sanity(txt)

    # Poll `/metrics` and `nvidia-smi` to verify SM75_VISION=ephemeral frees VRAM when idle.
    vram_ok, vram_status, vram_after, vram_delta_max_mib = _poll_ephemeral_vram_release(args, vram_before)
    vis_metrics_mid = parse_vision_metrics(fetch_metrics_text(args.url, api_key, insecure=args.insecure))

    # Ephemeral vision cache-hit timing check: second identical image must show zero VRAM leak
    # and faster ViT/request latency than cold first request.
    t2_start = time.perf_counter()
    st2, data2, raw2 = http_request_json(
        args.url,
        "/v1/chat/completions",
        method="POST",
        payload=payload,
        api_key=api_key,
        timeout=args.timeout,
        insecure=args.insecure,
    )
    second_latency_ms = (time.perf_counter() - t2_start) * 1000.0
    txt2 = ""
    if st2 == 200 and isinstance(data2, dict):
        txt2 = str((((data2.get("choices") or [{}])[0].get("message")) or {}).get("content") or "")
    low2 = txt2.lower()
    second_color_hits = {c: (c in low2) for c in expected_colors}
    second_img_ok = (st2 == 200) and all(second_color_hits.values()) and not check_text_sanity(txt2)

    second_vram_ok, second_vram_status, second_vram_after, second_vram_delta_max_mib = (
        _poll_ephemeral_vram_release(args, vram_before)
    )
    vis_metrics_after = parse_vision_metrics(fetch_metrics_text(args.url, api_key, insecure=args.insecure))
    faster_on_hit = second_latency_ms < first_latency_ms
    speedup_ratio = (first_latency_ms / second_latency_ms) if second_latency_ms > 0.0 else 0.0
    require_speedup = args.require_vision_cache_speedup or (args.gate_profile == "v0220")
    cache_hit_passed = second_img_ok and second_vram_ok and (faster_on_hit if require_speedup else True)

    return {
        "suite": "vision",
        "passed": img_ok and vram_ok and cache_hit_passed,
        "image_bytes": len(png_bytes),
        "color_hits": color_hits,
        "first_latency_ms": round(first_latency_ms, 2),
        "reply": txt[:200] if st == 200 else f"HTTP {st}: {raw[:120]}",
        "vram_check": {
            "status": vram_status,
            "before_mib": vram_before,
            "after_mib": vram_after,
            "max_delta_mib": round(vram_delta_max_mib, 1) if vram_delta_max_mib is not None else None,
            "tolerance_mib": args.vision_vram_tol_mib,
            "metrics_before": vis_metrics_before,
            "metrics_after_first": vis_metrics_mid,
            "metrics_after": vis_metrics_after,
        },
        "cache_hit_check": {
            "passed": cache_hit_passed,
            "first_latency_ms": round(first_latency_ms, 2),
            "second_latency_ms": round(second_latency_ms, 2),
            "speedup_ratio": round(speedup_ratio, 3),
            "faster_on_hit": faster_on_hit,
            "speedup_enforced": require_speedup,
            "second_color_hits": second_color_hits,
            "second_vram_status": second_vram_status,
            "second_vram_after_mib": second_vram_after,
            "second_vram_delta_max_mib": (
                round(second_vram_delta_max_mib, 1) if second_vram_delta_max_mib is not None else None
            ),
            "second_reply": txt2[:120] if st2 == 200 else f"HTTP {st2}: {raw2[:120]}",
        },
    }


def _detect_spec_active(base_url: str, api_key: str | None, insecure: bool, mode_arg: str) -> tuple[bool, dict[str, Any] | None]:
    snap = fetch_spec_decode_snapshot(base_url, api_key, insecure=insecure)
    if mode_arg == "dflash2":
        return True, snap
    if mode_arg == "plain":
        return False, snap
    if isinstance(snap, dict):
        method = str(snap.get("method") or "").lower()
        return method not in ("", "off", "none"), snap
    return False, None


def suite_dflash(args: argparse.Namespace, model_id: str, api_key: str | None) -> dict[str, Any]:
    """DFlash-2 acceptance telemetry delta + cancel & mixed concurrent zero-5xx check."""
    before_counters = parse_spec_counters(fetch_metrics_text(args.url, api_key, insecure=args.insecure))
    before_snap = fetch_spec_decode_snapshot(args.url, api_key, insecure=args.insecure)
    dflash_active, _ = _detect_spec_active(args.url, api_key, args.insecure, args.mode)

    # 1. Diverse decode requests to exercise draft acceptance.
    decode_prompts = [
        "Explain briefly why sliding-window attention saves KV cache memory on long documents.",
        "Write a Python quicksort function with clear variable names and type hints.",
        "Summarize the trade-offs between tensor parallelism and data parallelism across 4 GPUs.",
    ]
    decode_errors: list[str] = []
    for idx, p in enumerate(decode_prompts):
        r = http_stream_sse(
            args.url,
            "/v1/chat/completions",
            payload={
                "model": model_id,
                "messages": [{"role": "user", "content": f"[df-probe-{idx}] {p}"}],
                "temperature": 0.0,
                "max_tokens": 128,
                "stream": True,
                "stream_options": {"include_usage": True},
            },
            api_key=api_key,
            timeout=args.timeout,
            insecure=args.insecure,
        )
        if not r.get("ok"):
            decode_errors.append(str(r.get("error") or "failed"))

    after_counters = parse_spec_counters(fetch_metrics_text(args.url, api_key, insecure=args.insecure))
    after_snap = fetch_spec_decode_snapshot(args.url, api_key, insecure=args.insecure)

    proposed_d = max(0.0, after_counters.get("proposed", 0.0) - before_counters.get("proposed", 0.0))
    accepted_d = max(0.0, after_counters.get("accepted", 0.0) - before_counters.get("accepted", 0.0))
    delivered_d = max(0.0, after_counters.get("delivered", 0.0) - before_counters.get("delivered", 0.0))
    verified_d = max(0.0, after_counters.get("verified", 0.0) - before_counters.get("verified", 0.0))

    accept_rate: float | None = None
    mean_accept_len: float | None = None
    if proposed_d > 0:
        accept_rate = accepted_d / proposed_d
    elif isinstance(after_snap, dict) and float(after_snap.get("num_draft_tokens", 0) or 0) > 0:
        accept_rate = float(after_snap.get("draft_acceptance_rate", 0.0))
        mean_accept_len = float(after_snap.get("mean_acceptance_length", 1.0))

    if mean_accept_len is None and isinstance(after_snap, dict) and float(after_snap.get("num_drafts", 0) or 0) > 0:
        mean_accept_len = float(after_snap.get("mean_acceptance_length", 1.0))

    spec_ok = True
    spec_detail = "plain mode (no DFlash-2 required)"
    if dflash_active:
        if accept_rate is None:
            spec_ok = False
            spec_detail = "DFlash-2 active but zero proposed/draft tokens observed"
        elif accept_rate < args.min_accept_rate:
            spec_ok = False
            spec_detail = f"acceptance_rate {accept_rate:.3f} < {args.min_accept_rate:.3f}"
        else:
            spec_detail = f"acceptance_rate={accept_rate * 100.0:.1f}%"

    # 2. Mixed concurrent wave + mid-stream cancellation -> zero 5xx & healthy afterwards.
    mixed_results: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futs = [
            pool.submit(
                http_stream_sse,
                args.url,
                "/v1/chat/completions",
                payload={
                    "model": model_id,
                    "messages": [{"role": "user", "content": build_haystack_prompt(4096, needles=[], question="Summarize briefly.", salt=f"[mix-cancel-{args.seed}] ", seed=args.seed)}],
                    "temperature": 0.0,
                    "max_tokens": 256,
                    "stream": True,
                },
                api_key=api_key,
                timeout=args.timeout,
                insecure=args.insecure,
                cancel_after_chunks=3,
            ),
            pool.submit(
                http_stream_sse,
                args.url,
                "/v1/chat/completions",
                payload={
                    "model": model_id,
                    "messages": [{"role": "user", "content": f"[mix-prefill-{args.seed}] " + build_haystack_prompt(4096, needles=[], question="State two themes.", salt="", seed=args.seed + 1)}],
                    "temperature": 0.0,
                    "max_tokens": 64,
                    "stream": True,
                    "stream_options": {"include_usage": True},
                },
                api_key=api_key,
                timeout=args.timeout,
                insecure=args.insecure,
            ),
        ]
        for i in range(2):
            futs.append(
                pool.submit(
                    http_stream_sse,
                    args.url,
                    "/v1/chat/completions",
                    payload={
                        "model": model_id,
                        "messages": [{"role": "user", "content": f"[mix-short-{i}] List 5 prime numbers and briefly explain why each is prime."}],
                        "temperature": 0.0,
                        "max_tokens": 96,
                        "stream": True,
                        "stream_options": {"include_usage": True},
                    },
                    api_key=api_key,
                    timeout=args.timeout,
                    insecure=args.insecure,
                )
            )
        for fut in futs:
            mixed_results.append(fut.result())

    five_xx = sum(1 for r in mixed_results if int(r.get("http_status", 0)) >= 500)
    mixed_ok = (five_xx == 0) and all(r.get("ok") for r in mixed_results)

    # Post-cancel health check
    hs, _, _ = http_request_json(args.url, "/health", api_key=api_key, timeout=10.0, insecure=args.insecure)
    health_ok = (hs == 200)

    passed = (len(decode_errors) == 0) and spec_ok and mixed_ok and health_ok
    return {
        "suite": "dflash",
        "passed": passed,
        "dflash_active": dflash_active,
        "spec_ok": spec_ok,
        "spec_detail": spec_detail,
        "delta_counters": {
            "proposed": proposed_d,
            "accepted": accepted_d,
            "delivered": delivered_d,
            "verified": verified_d,
        },
        "acceptance_rate": round(accept_rate, 4) if accept_rate is not None else None,
        "mean_acceptance_length": round(mean_accept_len, 3) if mean_accept_len is not None else None,
        "snap_before": before_snap,
        "snap_after": after_snap,
        "decode_errors": decode_errors,
        "mixed_cancel_zero_5xx": five_xx == 0,
        "mixed_cancel_all_ok": mixed_ok,
        "five_xx_count": five_xx,
        "post_cancel_health_http": hs,
    }


def resolve_perf_thresholds(args: argparse.Namespace, dflash_active: bool) -> tuple[str, float, float, float | None]:
    prof_name = "v0210" if args.gate_profile == "default" else args.gate_profile
    prof = PERF_GATE_PROFILES[prof_name]
    pf_thr = float(prof["min_prefill_tok_s"]) if args.min_prefill_tok_s is None else float(args.min_prefill_tok_s)
    if dflash_active:
        c1_thr = float(prof["min_dflash_c1_tok_s"]) if args.min_dflash_c1_tok_s is None else float(args.min_dflash_c1_tok_s)
        c4_def = prof["min_dflash_c4_agg_tok_s"]
        c4_thr = (float(c4_def) if c4_def is not None else None) if args.min_dflash_c4_agg_tok_s is None else float(args.min_dflash_c4_agg_tok_s)
    else:
        c1_thr = float(prof["min_plain_c1_tok_s"]) if args.min_plain_c1_tok_s is None else float(args.min_plain_c1_tok_s)
        c4_def = prof["min_plain_c4_agg_tok_s"]
        c4_thr = (float(c4_def) if c4_def is not None else None) if args.min_plain_c4_agg_tok_s is None else float(args.min_plain_c4_agg_tok_s)
    return prof_name, pf_thr, c1_thr, c4_thr


def evaluate_perf_tiers(
    tiers: list[dict[str, Any]],
    *,
    args: argparse.Namespace,
    dflash_active: bool,
    errors: list[str] | None = None,
) -> dict[str, Any]:
    prof_name, pf_thr, dec_thr, c4_agg_thr = resolve_perf_thresholds(args, dflash_active)
    c1_tiers = [t for t in tiers if t["concurrency"] == 1 and t["ok"] > 0]
    c4_tiers = [t for t in tiers if t["concurrency"] == 4 and t["ok"] > 0]
    pf_long = [t["prefill_tok_s"] for t in c1_tiers if t["target_len"] >= 4096]
    max_prefill = max(pf_long) if pf_long else (max((t["prefill_tok_s"] for t in c1_tiers), default=0.0))
    med_c1_dec = statistics.median(t["decode_tok_s"] for t in c1_tiers) if c1_tiers else 0.0
    med_c4_agg = statistics.median(t["agg_decode_tok_s"] for t in c4_tiers) if c4_tiers else 0.0

    prefill_ok = max_prefill >= pf_thr
    decode_ok = med_c1_dec >= dec_thr
    c4_agg_ok = True if c4_agg_thr is None else (bool(c4_tiers) and med_c4_agg >= c4_agg_thr)
    err_list = errors or []
    passed = prefill_ok and decode_ok and c4_agg_ok and (len(err_list) == 0)

    return {
        "suite": "perf",
        "gate_profile": prof_name,
        "passed": passed,
        "mode": "dflash2" if dflash_active else "plain",
        "max_prefill_tok_s": round(max_prefill, 1),
        "prefill_threshold": pf_thr,
        "prefill_ok": prefill_ok,
        "median_c1_decode_tok_s": round(med_c1_dec, 2),
        "decode_threshold": dec_thr,
        "decode_ok": decode_ok,
        "median_c4_agg_decode_tok_s": round(med_c4_agg, 2),
        "c4_agg_threshold": c4_agg_thr,
        "c4_agg_ok": c4_agg_ok,
        "tiers": tiers,
        "errors": err_list[:12],
    }


def suite_perf(args: argparse.Namespace, model_id: str, api_key: str | None) -> dict[str, Any]:
    """C=1 / C=4 Prefill & Decode sweep verifying Track II throughput targets."""
    dflash_active, _ = _detect_spec_active(args.url, api_key, args.insecure, args.mode)
    lengths = parse_lengths_csv(args.perf_lengths)
    tiers: list[dict[str, Any]] = []
    errors: list[str] = []

    for conc in (1, 4):
        for ln in lengths:
            barrier = threading.Barrier(conc) if conc > 1 else None

            def _run(i: int) -> dict[str, Any]:
                if barrier is not None:
                    try:
                        barrier.wait(timeout=30.0)
                    except threading.BrokenBarrierError:
                        pass
                p = build_haystack_prompt(
                    ln,
                    needles=[],
                    question="Write a detailed technical analysis of the topics above without stopping early.",
                    salt=f"[muse-perf-C{conc}-L{ln}-I{i}-{args.seed}] ",
                    seed=args.seed + conc * 100 + ln + i * 13,
                )
                return http_stream_sse(
                    args.url,
                    "/v1/chat/completions",
                    payload={
                        "model": model_id,
                        "messages": [{"role": "user", "content": p}],
                        "temperature": 0.0,
                        "max_tokens": args.max_tokens,
                        "stream": True,
                        "stream_options": {"include_usage": True},
                    },
                    api_key=api_key,
                    timeout=args.timeout,
                    insecure=args.insecure,
                )

            if conc == 1:
                runs = [_run(0)]
            else:
                with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as pool:
                    runs = list(pool.map(_run, range(conc)))

            ok_runs = [r for r in runs if r.get("ok")]
            for r in runs:
                if not r.get("ok"):
                    errors.append(f"C={conc} L={ln}: {r.get('error')}")
            tiers.append({
                "concurrency": conc,
                "target_len": ln,
                "ok": len(ok_runs),
                "total": conc,
                "prompt_tokens_mean": round(statistics.fmean(r["prompt_tokens"] for r in ok_runs), 1) if ok_runs else 0.0,
                "prefill_tok_s": round(statistics.fmean(r["prefill_tok_s"] for r in ok_runs), 1) if ok_runs else 0.0,
                "decode_tok_s": round(statistics.fmean(r["decode_tok_s"] for r in ok_runs), 2) if ok_runs else 0.0,
                "agg_decode_tok_s": round(sum(r["decode_tok_s"] for r in ok_runs), 2) if ok_runs else 0.0,
            })

    return evaluate_perf_tiers(tiers, args=args, dflash_active=dflash_active, errors=errors)


def render_markdown(report: dict[str, Any]) -> str:
    verdict = "PASS" if report.get("passed") else "FAIL"
    lines = [
        f"# Muse-Glimmer-1.5-30B-NVFP4 Verification Report — **[{verdict}]**",
        "",
        f"- **Timestamp (UTC)**: `{report.get('timestamp_utc')}`",
        f"- **Model**: `{report.get('model')}` | **Mode**: `{report.get('mode')}`",
        f"- **Suites**: `{','.join(report.get('suites_run', []))}`",
        "",
        "| Suite | Verdict | Key Result |",
        "| :--- | :---: | :--- |",
    ]
    for s in report.get("results", []):
        name = s["suite"]
        st = "PASS" if s.get("passed") else "FAIL"
        if name == "parity":
            detail = f"{sum(1 for c in s['cases'] if c['passed'])}/{len(s['cases'])} deterministic & clean"
        elif name == "swa":
            detail = f"{sum(1 for c in s['cases'] if c['passed'])}/{len(s['cases'])} cross-2048 recall OK"
        elif name == "long":
            detail = f"{s['hits']}/{s['total']} needle hits (skipped={s['skipped']})"
        elif name == "atem":
            sub = [k for k, v in s["checks"].items() if v.get("passed")]
            detail = f"{len(sub)}/{len(s['checks'])} checks OK ({','.join(sub)})"
        elif name == "vision":
            ch = s.get("cache_hit_check") or {}
            ch_s = f" cache_hit={ch.get('first_latency_ms')}->{ch.get('second_latency_ms')}ms(ok={ch.get('passed')})" if ch else ""
            detail = f"colors={s['color_hits']} vram={s['vram_check']['status']}{ch_s}"
        elif name == "dflash":
            ar = s["acceptance_rate"]
            ar_s = f"{ar * 100.0:.1f}%" if ar is not None else "n/a"
            detail = f"accept={ar_s} zero_5xx={s['mixed_cancel_zero_5xx']} health={s['post_cancel_health_http']}"
        elif name == "perf":
            c4_s = ""
            if s.get("c4_agg_threshold") is not None:
                c4_s = f", c4_agg={s.get('median_c4_agg_decode_tok_s')} tok/s (>={s['c4_agg_threshold']})"
            detail = f"prefill={s['max_prefill_tok_s']} tok/s (>={s['prefill_threshold']}), c1_dec={s['median_c1_decode_tok_s']} tok/s (>={s['decode_threshold']}){c4_s}"
        else:
            detail = ""
        lines.append(f"| `{name}` | **{st}** | {detail} |")
    return "\n".join(lines)


def run_self_test() -> int:
    failures: list[str] = []

    def check(cond: bool, msg: str) -> None:
        if not cond:
            failures.append(msg)

    # 1. Pure-stdlib PNG generator validity (magic, IHDR, CRC, size)
    png = make_quadrant_test_png(224)
    check(png.startswith(b"\x89PNG\r\n\x1a\n") and b"IHDR" in png and b"IEND" in png, "invalid PNG structure")
    ihdr_len = struct.unpack(">I", png[8:12])[0]
    w, h = struct.unpack(">II", png[16:24])
    check(ihdr_len == 13 and w == 224 and h == 224, f"unexpected PNG dims {w}x{h}")

    # 2. Text sanity checker
    check(check_text_sanity("The answer is 410.") == [], "clean text falsely flagged")
    check(len(check_text_sanity("hi <|eot|>")) > 0, "leaked <|eot|> missed")
    check(len(check_text_sanity("a" * 30)) > 0, "repeated char run missed")

    # 3. ATEM special-char tool call checker
    good_tc = [{"function": {"name": "record_payload", "arguments": json.dumps({"label": "x", "code": 'if (a < b && c > d) {\n return "ok";\n}'})}}]
    bad_tc = [{"function": {"name": "record_payload", "arguments": json.dumps({"label": "x", "code": "if (a  b) ok"})}}]
    check(_check_tool_call_special_payload(good_tc, "record_payload")[0] is True, "good tool_call rejected")
    check(_check_tool_call_special_payload(bad_tc, "record_payload")[0] is False, "corrupted tool_call accepted")

    # 4. Haystack needle placement & SWA length parsing
    p = build_haystack_prompt(3072, needles=[(0.03, "EARLY 12345678"), (0.95, "LATE 87654321")], question="Find both.", salt="[t] ")
    check(p.find("EARLY 12345678") < p.find("LATE 87654321") and p.find("EARLY 12345678") > 0, "needle ordering broken")

    # 5. Prometheus spec counter parser & vision metric parser
    prom = (
        'sm75_spec_accounting_tokens_total{engine="0",model_name="Muse",stage="proposed"} 100\n'
        'sm75_spec_accounting_tokens_total{engine="0",model_name="Muse",stage="accepted"} 65\n'
        'sm75_vision_resident_bytes 0\n'
    )
    sc = parse_spec_counters(prom)
    vm = parse_vision_metrics(prom)
    check(sc.get("proposed") == 100.0 and sc.get("accepted") == 65.0, f"spec counter parse failed: {sc}")
    check(vm.get("sm75_vision_resident_bytes") == 0.0, f"vision metric parse failed: {vm}")

    # 6. Suite parser
    check(parse_suites_csv("parity,swa,atem") == ["parity", "swa", "atem"], "suite CSV parse failed")
    check(parse_suites_csv("all") == list(ALL_SUITES), "suite 'all' expansion failed")

    # 7. Markdown renderer
    md = render_markdown({
        "passed": True,
        "timestamp_utc": "2026-12-25T00:00:00Z",
        "model": "Muse-Glimmer-1.5-30B-NVFP4",
        "mode": "dflash2",
        "suites_run": ["parity"],
        "results": [{"suite": "parity", "passed": True, "cases": [{"passed": True}]}],
    })
    check("**[PASS]**" in md and "| `parity` |" in md, "markdown render failed")

    # 8. Failure diagnostics formatter
    diag = format_failure_diagnostics({
        "suite": "atem",
        "passed": False,
        "checks": {
            "reasoning_effort": {"passed": False, "cases": [{"effort": "xhigh", "passed": False, "reasoning_chars": 500, "content_sample": "", "issues": ["empty output"]}]},
            "single_tool_special_chars": {"passed": False, "detail": "missing tool_calls"},
            "stream_tool_special_chars": {"passed": True, "detail": "ok"},
            "parallel_tools": {"passed": True, "called": ["get_weather", "get_time"]},
            "anthropic_messages": {"passed": True},
        },
    })
    check(any("reasoning_effort[xhigh]" in d for d in diag) and any("single_tool_special_chars" in d for d in diag), f"bad diag: {diag}")

    # 9. `--gate-profile v0220` 56-SM Muse perf thresholds (Plain + DFlash-2, C=1 & C=4 Agg)
    ns_v0220 = parse_args(["--gate-profile", "v0220"])
    plain_tiers = [
        {"concurrency": 1, "target_len": 4096, "ok": 1, "total": 1, "prefill_tok_s": 3500.0, "decode_tok_s": 61.5, "agg_decode_tok_s": 61.5},
        {"concurrency": 4, "target_len": 4096, "ok": 4, "total": 4, "prefill_tok_s": 3400.0, "decode_tok_s": 46.0, "agg_decode_tok_s": 184.0},
    ]
    p_ok = evaluate_perf_tiers(plain_tiers, args=ns_v0220, dflash_active=False)
    check(p_ok["passed"] is True and p_ok["c4_agg_threshold"] == 180.0, f"v0220 plain ok failed: {p_ok}")
    plain_tiers_bad = json.loads(json.dumps(plain_tiers))
    plain_tiers_bad[0]["decode_tok_s"] = 58.0
    plain_tiers_bad[1]["agg_decode_tok_s"] = 175.0
    p_bad = evaluate_perf_tiers(plain_tiers_bad, args=ns_v0220, dflash_active=False)
    check(p_bad["passed"] is False and not p_bad["decode_ok"] and not p_bad["c4_agg_ok"], f"v0220 plain bad failed: {p_bad}")

    df_tiers = [
        {"concurrency": 1, "target_len": 4096, "ok": 1, "total": 1, "prefill_tok_s": 3600.0, "decode_tok_s": 168.0, "agg_decode_tok_s": 168.0},
        {"concurrency": 4, "target_len": 4096, "ok": 4, "total": 4, "prefill_tok_s": 3500.0, "decode_tok_s": 66.0, "agg_decode_tok_s": 264.0},
    ]
    d_ok = evaluate_perf_tiers(df_tiers, args=ns_v0220, dflash_active=True)
    check(d_ok["passed"] is True and d_ok["decode_threshold"] == 165.0 and d_ok["c4_agg_threshold"] == 260.0, f"v0220 dflash ok failed: {d_ok}")
    df_tiers_bad = json.loads(json.dumps(df_tiers))
    df_tiers_bad[1]["agg_decode_tok_s"] = 250.0
    d_bad = evaluate_perf_tiers(df_tiers_bad, args=ns_v0220, dflash_active=True)
    check(d_bad["passed"] is False and not d_bad["c4_agg_ok"], f"v0220 dflash bad failed: {d_bad}")

    # 10. Ephemeral vision cache-hit timing check via mock HTTP server
    call_counter = {"n": 0}
    class _MockVisionHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        def log_message(self, format: str, *args: Any) -> None:
            return
        def do_GET(self) -> None:
            if self.path == "/metrics":
                body = b"sm75_vision_resident_bytes 0\n"
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()
        def do_POST(self) -> None:
            clen = int(self.headers.get("Content-Length", "0"))
            if clen > 0:
                self.rfile.read(clen)
            call_counter["n"] += 1
            if call_counter["n"] == 1:
                time.sleep(0.05)  # simulate cold ViT encode
            body = json.dumps({
                "choices": [{"message": {"content": "top-left red, top-right green, bottom-left blue, bottom-right yellow."}}]
            }).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)

    vsrv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockVisionHandler)
    vport = vsrv.server_address[1]
    vt = threading.Thread(target=vsrv.serve_forever, daemon=True)
    vt.start()
    try:
        ns_vis = parse_args(["--url", f"http://127.0.0.1:{vport}", "--gate-profile", "v0220", "--vision-image-size", "56"])
        vres = suite_vision(ns_vis, "mock-muse", None)
        ch = vres.get("cache_hit_check") or {}
        check(vres["passed"] is True and ch.get("faster_on_hit") is True, f"vision cache-hit check failed: {vres}")
    finally:
        vsrv.shutdown()
        vsrv.server_close()
        vt.join(timeout=2.0)

    if failures:
        for f in failures:
            print(f"[SELF-TEST FAIL] {f}", file=sys.stderr)
        return 1
    print("[SELF-TEST PASS] verify_muse_glimmer_sm75.py: PNG, sanity, ATEM tools, haystack, metrics, v0220 perf, vision cache-hit, suites OK.")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Track II Muse-Glimmer-1.5-30B-NVFP4 end-to-end real-GPU verification suite."
    )
    p.add_argument("--url", default="http://127.0.0.1:8000", help="OpenAI/Anthropic compatible server base URL.")
    p.add_argument("--api-key", default=None, help="Bearer / x-api-key token (falls back to $VLLM_API_KEY).")
    p.add_argument("--model", default=None, help="Model ID (auto-discovered from /v1/models if omitted).")
    p.add_argument(
        "--suite",
        default="all",
        help="Comma-separated suites: all|parity|swa|long|atem|vision|dflash|perf (default: all).",
    )
    p.add_argument(
        "--mode",
        choices=("auto", "plain", "dflash2"),
        default="auto",
        help="Expected decode mode for perf/dflash thresholds (default: auto).",
    )
    p.add_argument("--parity-repeats", type=int, default=2, help="Greedy repeatability runs per prompt (default: 2).")
    p.add_argument("--swa-lengths", default="3072,8192", help="Cross-2048 SWA boundary prompt lengths CSV.")
    p.add_argument("--long-lengths", default="32768,131072,262144", help="Long-context needle lengths CSV.")
    p.add_argument("--include-512k", action="store_true", help="Append 524288 to --long-lengths.")
    p.add_argument("--long-depths", default="0.10,0.50,0.90", help="Needle insertion depth fractions CSV.")
    p.add_argument("--allow-skip-over-max-len", action="store_true", help="Skip long probes exceeding server max_model_len.")
    p.add_argument("--vision-image-size", type=int, default=224, help="Synthetic PNG edge length (multiple of 28, default: 224).")
    p.add_argument("--vision-release-wait-s", type=float, default=10.0, help="Seconds to poll ephemeral VRAM release.")
    p.add_argument("--vision-vram-tol-mib", type=float, default=128.0, help="Allowed post-vision idle VRAM delta (MiB).")
    p.add_argument("--require-ephemeral-vram", action="store_true", help="Fail vision suite if nvidia-smi is missing or VRAM does not drop.")
    p.add_argument("--require-vision-cache-speedup", action="store_true", help="Fail vision suite if second identical image is not faster than first.")
    p.add_argument(
        "--gate-profile",
        choices=("default", "v0210", "v0220"),
        default="v0210",
        help="Performance & vision gate profile: v0210/default (legacy) or v0220 (56-SM Gate 3 targets).",
    )
    p.add_argument("--perf-lengths", default="512,4096,8192,32768", help="Prompt lengths CSV for perf sweep.")
    p.add_argument("--max-tokens", type=int, default=128, help="Generated tokens per perf request (default: 128).")
    p.add_argument("--min-prefill-tok-s", type=float, default=None, help="Prefill throughput floor (default: 3200 tok/s).")
    p.add_argument("--min-plain-c1-tok-s", type=float, default=None, help="Plain C=1 decode floor (v0210=55, v0220=60 tok/s).")
    p.add_argument("--min-plain-c4-agg-tok-s", type=float, default=None, help="Plain C=4 agg decode floor (v0220=180 tok/s).")
    p.add_argument("--min-dflash-c1-tok-s", type=float, default=None, help="DFlash-2 C=1 decode floor (v0210=180, v0220=165 tok/s).")
    p.add_argument("--min-dflash-c4-agg-tok-s", type=float, default=None, help="DFlash-2 C=4 agg decode floor (v0220=260 tok/s).")
    p.add_argument("--min-accept-rate", type=float, default=0.10, help="Minimum DFlash-2 acceptance rate fraction (default: 0.10).")
    p.add_argument("--seed", type=int, default=42, help="Deterministic test seed.")
    p.add_argument("--timeout", type=float, default=240.0, help="Per-request HTTP timeout in seconds.")
    p.add_argument("--insecure", action="store_true", help="Skip TLS cert verification for https:// URLs.")
    p.add_argument("--json-out", type=Path, default=None, help="Output structured JSON verification report.")
    p.add_argument("--md-out", type=Path, default=None, help="Output Markdown verification summary.")
    p.add_argument("--self-test", action="store_true", help="Run offline self-test and exit.")
    return p.parse_args(argv)


def format_failure_diagnostics(res: dict[str, Any]) -> list[str]:
    """Build concise per-subcheck failure diagnostics for Gate 3 stdout logs."""
    name = str(res.get("suite") or "unknown")
    lines: list[str] = []
    if name == "parity":
        for c in res.get("cases") or []:
            if not c.get("passed"):
                lines.append(
                    f"  - parity/{c.get('id')}: issues={c.get('issues')} sample={str(c.get('sample_output') or '')[:80]!r}"
                )
    elif name == "swa":
        for c in res.get("cases") or []:
            if not c.get("passed"):
                lines.append(
                    f"  - swa/L={c.get('length')}: front={c.get('hit_front_pre_window')} "
                    f"mid={c.get('hit_mid')} recent={c.get('hit_recent_in_window')} "
                    f"reply={str(c.get('reply') or '')[:80]!r}"
                )
    elif name == "long":
        for p in res.get("probes") or []:
            if p.get("status") == "SKIP":
                continue
            if not p.get("passed"):
                lines.append(
                    f"  - long/L={p.get('length')}@D={p.get('depth')}: passkey={p.get('passkey')} "
                    f"reply={str(p.get('reply') or '')[:80]!r}"
                )
    elif name == "atem":
        checks = res.get("checks") or {}
        re_blk = checks.get("reasoning_effort") or {}
        for c in re_blk.get("cases") or []:
            if not c.get("passed"):
                lines.append(
                    f"  - atem/reasoning_effort[{c.get('effort')}]: reasoning_chars={c.get('reasoning_chars')} "
                    f"issues={c.get('issues')} content={str(c.get('content_sample') or '')[:60]!r}"
                )
        for key in ("single_tool_special_chars", "stream_tool_special_chars"):
            blk = checks.get(key) or {}
            if not blk.get("passed"):
                lines.append(f"  - atem/{key}: detail={blk.get('detail')}")
        par = checks.get("parallel_tools") or {}
        if not par.get("passed"):
            lines.append(f"  - atem/parallel_tools: called={par.get('called')}")
        anth = checks.get("anthropic_messages") or {}
        if not anth.get("passed"):
            lines.append(
                f"  - atem/anthropic_messages: non_stream_ok={anth.get('non_stream_ok')} "
                f"detail={anth.get('non_stream_detail')} stream_ok={anth.get('stream_ok')} "
                f"events={anth.get('stream_events_seen')}"
            )
    elif name == "vision":
        vc = res.get("vram_check") or {}
        ch = res.get("cache_hit_check") or {}
        lines.append(
            f"  - vision: colors={res.get('color_hits')} vram_status={vc.get('status')} "
            f"max_delta_mib={vc.get('max_delta_mib')} "
            f"cache_hit={ch.get('first_latency_ms')}->{ch.get('second_latency_ms')}ms(ok={ch.get('passed')}) "
            f"reply={str(res.get('reply') or '')[:80]!r}"
        )
    elif name == "dflash":
        lines.append(
            f"  - dflash: spec_ok={res.get('spec_ok')} detail={res.get('spec_detail')} "
            f"decode_errors={res.get('decode_errors')} five_xx={res.get('five_xx_count')} "
            f"health={res.get('post_cancel_health_http')}"
        )
    elif name == "perf":
        lines.append(
            f"  - perf[{res.get('gate_profile', 'v0210')}]: prefill={res.get('max_prefill_tok_s')}/{res.get('prefill_threshold')} "
            f"c1_dec={res.get('median_c1_decode_tok_s')}/{res.get('decode_threshold')} "
            f"c4_agg={res.get('median_c4_agg_decode_tok_s')}/{res.get('c4_agg_threshold')} "
            f"errors={res.get('errors')[:3]}"
        )
    return lines


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        return run_self_test()

    suites = parse_suites_csv(args.suite)
    api_key = args.api_key or os.environ.get("VLLM_API_KEY") or None
    model_id = args.model
    server_max_len: int | None = None
    if not model_id:
        model_id, server_max_len = discover_model_id(args.url, api_key, insecure=args.insecure)
        print(f"[INFO] Auto-discovered model: {model_id} (max_model_len={server_max_len})", flush=True)

    results: list[dict[str, Any]] = []
    for name in suites:
        print(f"[RUN] Suite: {name}...", flush=True)
        if name == "parity":
            res = suite_parity(args, model_id, api_key)
        elif name == "swa":
            res = suite_swa(args, model_id, api_key)
        elif name == "long":
            res = suite_long(args, model_id, api_key, server_max_len)
        elif name == "atem":
            res = suite_atem(args, model_id, api_key)
        elif name == "vision":
            res = suite_vision(args, model_id, api_key)
        elif name == "dflash":
            res = suite_dflash(args, model_id, api_key)
        elif name == "perf":
            res = suite_perf(args, model_id, api_key)
        else:
            continue
        results.append(res)
        tag = "PASS" if res.get("passed") else "FAIL"
        print(f"[{tag}] Suite: {name}", flush=True)
        if not res.get("passed"):
            for dline in format_failure_diagnostics(res):
                print(dline, flush=True)

    passed = all(r.get("passed") for r in results)
    report: dict[str, Any] = {
        "schema": "sm75-rt-muse-glimmer-verify-v1",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "url": args.url,
        "model": model_id,
        "server_max_model_len": server_max_len,
        "mode": args.mode,
        "gate_profile": ("v0210" if args.gate_profile == "default" else args.gate_profile),
        "suites_run": suites,
        "passed": passed,
        "results": results,
    }
    md = render_markdown(report)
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

    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
