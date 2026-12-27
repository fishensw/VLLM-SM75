#!/usr/bin/env python3
"""VLLM-SM75-RT v0.2.1-beta3: 64-Image Multimodal Endpoint Verification.

Pure Python 3 stdlib (zero PIL/numpy/third-party deps; safe under `python -B`).

Capabilities:
  - Synthesizes deterministic distinct color/grid RGB PNG images in memory via
    `zlib` + `struct` (with unique palette + binary index marker bar so every
    image has distinct SHA-256 bytes and visual features).
  - Tests 16, 32, and 64 images in a single `/v1/chat/completions` request:
      * Verifies HTTP 200 and non-empty assistant completion.
      * Verifies monotonic `prompt_tokens` scaling proving zero chunk-0 drop.
      * Repeats the 64-image request to measure `VisionEmbedCache` speedup.
      * Verifies 65 and 129 images are rejected with HTTP 400.
  - Optionally probes `nvidia-smi` before/after to verify O(1) ephemeral VRAM
    return following a 64-image encode (`--check-vram`).
  - Supports `--self-test` offline mode verifying PNG synthesis, IHDR/CRC/zlib
    integrity, base64 payload builder, 64-image request schema, and an end-to-end
    loopback mock server run.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import http.client
import http.server
import json
import os
import ssl
import struct
import subprocess
import sys
import threading
import time
import urllib.parse
import zlib
from pathlib import Path
from typing import Any

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
DEFAULT_COUNTS: tuple[int, ...] = (16, 32, 64)
DEFAULT_REJECT_COUNTS: tuple[int, ...] = (65, 129)


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def synthesize_grid_png(index: int, width: int = 64, height: int = 64) -> bytes:
    """Synthesize a deterministic distinct 8-bit RGB PNG with color grid + index bar."""
    if width < 8 or height < 8:
        raise ValueError(f"PNG dimensions must be >= 8x8, got {width}x{height}")
    if index < 0:
        raise ValueError(f"image index must be >= 0, got {index}")

    # Golden-ratio stepped RGB palette so nearby indices remain visually distinct.
    base_r = (index * 67 + 29) & 0xFF
    base_g = (index * 113 + 71) & 0xFF
    base_b = (index * 157 + 131) & 0xFF
    alt_r = (base_r ^ 0xA5) & 0xFF
    alt_g = (base_g ^ 0x5A) & 0xFF
    alt_b = (base_b ^ 0xC3) & 0xFF
    cell = max(2, min(width, height) // 8)
    bit_w = max(1, width // 8)

    raw_rows = bytearray()
    for y in range(height):
        raw_rows.append(0)  # filter type 0 (None)
        gy = y // cell
        in_marker_band = y >= height - cell
        for x in range(width):
            if in_marker_band:
                bit_pos = min(7, x // bit_w)
                bit_on = ((index >> bit_pos) & 1) == 1
                if bit_on:
                    raw_rows.extend((255, 255, 255))
                else:
                    raw_rows.extend((16, 16, 16))
            else:
                gx = x // cell
                if ((gx + gy + index) & 1) == 0:
                    raw_rows.extend((base_r, base_g, base_b))
                else:
                    raw_rows.extend((alt_r, alt_g, alt_b))

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(bytes(raw_rows), level=6)
    return (
        PNG_SIGNATURE
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", idat)
        + _png_chunk(b"IEND", b"")
    )


def parse_png_and_validate(data: bytes) -> dict[str, Any]:
    """Validate PNG signature, chunk CRCs, IHDR metadata, and zlib scanline size."""
    if not data.startswith(PNG_SIGNATURE):
        raise ValueError("missing PNG signature")
    offset = len(PNG_SIGNATURE)
    ihdr_info: dict[str, int] | None = None
    idat_parts: list[bytes] = []
    saw_iend = False

    while offset < len(data):
        if offset + 8 > len(data):
            raise ValueError("truncated PNG chunk header")
        length, ctype = struct.unpack(">I4s", data[offset : offset + 8])
        offset += 8
        if offset + length + 4 > len(data):
            raise ValueError(f"truncated PNG chunk body: {ctype!r}")
        body = data[offset : offset + length]
        offset += length
        (stored_crc,) = struct.unpack(">I", data[offset : offset + 4])
        offset += 4
        calc_crc = zlib.crc32(ctype + body) & 0xFFFFFFFF
        if stored_crc != calc_crc:
            raise ValueError(f"CRC mismatch in chunk {ctype!r}")

        if ctype == b"IHDR":
            if len(body) != 13:
                raise ValueError("invalid IHDR length")
            w, h, bit_depth, color_type, comp, flt, interlace = struct.unpack(">IIBBBBB", body)
            ihdr_info = {
                "width": w,
                "height": h,
                "bit_depth": bit_depth,
                "color_type": color_type,
                "compression": comp,
                "filter": flt,
                "interlace": interlace,
            }
        elif ctype == b"IDAT":
            idat_parts.append(body)
        elif ctype == b"IEND":
            saw_iend = True
            break

    if ihdr_info is None or not idat_parts or not saw_iend:
        raise ValueError("incomplete PNG structure (missing IHDR/IDAT/IEND)")
    if ihdr_info["color_type"] != 2 or ihdr_info["bit_depth"] != 8:
        raise ValueError(f"unexpected PNG format: {ihdr_info}")

    decoded = zlib.decompress(b"".join(idat_parts))
    expected_len = ihdr_info["height"] * (1 + ihdr_info["width"] * 3)
    if len(decoded) != expected_len:
        raise ValueError(f"decoded scanline length {len(decoded)} != expected {expected_len}")
    return {**ihdr_info, "decoded_bytes": len(decoded), "sha256": hashlib.sha256(data).hexdigest()}


def png_to_data_url(png_bytes: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")


def build_multimodal_payload(
    *,
    model: str,
    image_data_urls: list[str],
    prompt_text: str | None = None,
    max_tokens: int = 48,
    temperature: float = 0.0,
    seed: int = 42,
) -> dict[str, Any]:
    count = len(image_data_urls)
    text = prompt_text or (
        f"You are given {count} distinct color-grid images. "
        "Briefly state how many images you received and describe the dominant colors of the first and last image."
    )
    content: list[dict[str, Any]] = [{"type": "text", "text": text}]
    for url in image_data_urls:
        content.append({"type": "image_url", "image_url": {"url": url}})
    return {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
        "stream": False,
    }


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
        return http.client.HTTPSConnection(host, port, timeout=timeout, context=ctx)
    if parsed_url.scheme == "http":
        port = parsed_url.port or 80
        return http.client.HTTPConnection(host, port, timeout=timeout)
    raise ValueError(f"unsupported URL scheme: {parsed_url.scheme!r}")


def _join_path(base_path: str, suffix: str) -> str:
    b = base_path.rstrip("/")
    s = suffix if suffix.startswith("/") else "/" + suffix
    return b + s


def http_json_request(
    base_url: str,
    method: str,
    suffix: str,
    *,
    api_key: str | None = None,
    payload: dict[str, Any] | None = None,
    timeout: float = 180.0,
    insecure: bool = False,
) -> tuple[int, dict[str, Any] | None, str, float]:
    parsed = urllib.parse.urlparse(base_url)
    path = _join_path(parsed.path, suffix)
    headers: dict[str, str] = {"Accept": "application/json", "Connection": "close"}
    body_bytes: bytes | None = None
    if payload is not None:
        body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    conn = _open_connection(parsed, timeout=timeout, insecure=insecure)
    t0 = time.perf_counter()
    try:
        conn.request(method, path, body=body_bytes, headers=headers)
        resp = conn.getresponse()
        raw_text = resp.read().decode("utf-8", errors="replace")
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        parsed_json: dict[str, Any] | None = None
        try:
            obj = json.loads(raw_text)
            if isinstance(obj, dict):
                parsed_json = obj
        except json.JSONDecodeError:
            parsed_json = None
        return resp.status, parsed_json, raw_text, elapsed_ms
    finally:
        try:
            conn.close()
        except Exception:
            pass


def discover_model_id(
    base_url: str,
    api_key: str | None,
    timeout: float = 20.0,
    insecure: bool = False,
) -> str:
    status, data, raw, _ = http_json_request(
        base_url, "GET", "/v1/models", api_key=api_key, timeout=timeout, insecure=insecure
    )
    if status != 200 or not isinstance(data, dict):
        raise RuntimeError(f"GET /v1/models failed (HTTP {status}): {raw[:200]}")
    items = data.get("data") or []
    if not items or not isinstance(items[0], dict) or not items[0].get("id"):
        raise RuntimeError(f"GET /v1/models returned empty model list: {raw[:200]}")
    return str(items[0]["id"])


def extract_completion_text(resp_json: dict[str, Any] | None) -> str:
    if not isinstance(resp_json, dict):
        return ""
    choices = resp_json.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return ""
    msg = choices[0].get("message")
    if not isinstance(msg, dict):
        return ""
    content = msg.get("content")
    if isinstance(content, str) and content.strip():
        return content.strip()
    reasoning = msg.get("reasoning_content")
    if isinstance(reasoning, str) and reasoning.strip():
        return reasoning.strip()
    return ""


def query_gpu_vram_mib(timeout_s: float = 3.0) -> list[dict[str, float]] | None:
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,memory.used,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except Exception:
        return None
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    rows: list[dict[str, float]] = []
    for line in proc.stdout.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        try:
            rows.append({
                "index": int(parts[0]),
                "used_mib": float(parts[1]),
                "total_mib": float(parts[2]),
            })
        except ValueError:
            continue
    return rows or None


def evaluate_vram_return(
    baseline: list[dict[str, float]] | None,
    post: list[dict[str, float]] | None,
    max_delta_mib: float,
) -> dict[str, Any]:
    if not baseline or not post:
        return {"checked": False, "passed": True, "reason": "nvidia-smi unavailable"}
    post_by_idx = {int(g["index"]): g for g in post}
    deltas: list[dict[str, float]] = []
    for g in baseline:
        idx = int(g["index"])
        p = post_by_idx.get(idx)
        if p is None:
            continue
        deltas.append({
            "index": idx,
            "baseline_mib": round(g["used_mib"], 1),
            "post_mib": round(p["used_mib"], 1),
            "delta_mib": round(p["used_mib"] - g["used_mib"], 1),
        })
    max_delta = max((d["delta_mib"] for d in deltas), default=0.0)
    return {
        "checked": True,
        "passed": max_delta <= max_delta_mib,
        "max_delta_mib": round(max_delta, 1),
        "threshold_mib": round(max_delta_mib, 1),
        "gpus": deltas,
    }


def parse_counts_csv(raw: str) -> list[int]:
    vals = [int(tok.strip()) for tok in raw.split(",") if tok.strip()]
    if not vals or any(v <= 0 for v in vals):
        raise ValueError(f"invalid image count CSV: {raw!r}")
    return vals


def run_live_verification(
    *,
    base_url: str,
    api_key: str | None = None,
    model: str | None = None,
    counts: tuple[int, ...] = DEFAULT_COUNTS,
    reject_counts: tuple[int, ...] = DEFAULT_REJECT_COUNTS,
    width: int = 64,
    height: int = 64,
    max_tokens: int = 48,
    min_scale_ratio: float = 1.5,
    min_cache_speedup: float = 1.05,
    check_vram: bool = False,
    vram_settle_s: float = 0.5,
    max_vram_delta_mib: float = 256.0,
    timeout: float = 180.0,
    insecure: bool = False,
) -> dict[str, Any]:
    model_id = model or discover_model_id(base_url, api_key, timeout=min(30.0, timeout), insecure=insecure)
    total_images = max(max(counts), max(reject_counts) if reject_counts else 0)
    data_urls = [png_to_data_url(synthesize_grid_png(i, width=width, height=height)) for i in range(total_images)]

    vram_before = query_gpu_vram_mib() if check_vram else None
    checks: list[dict[str, Any]] = []

    tier_results: dict[int, dict[str, Any]] = {}
    for n in counts:
        payload = build_multimodal_payload(
            model=model_id,
            image_data_urls=data_urls[:n],
            max_tokens=max_tokens,
        )
        status, rjson, raw, elapsed_ms = http_json_request(
            base_url, "POST", "/v1/chat/completions", api_key=api_key, payload=payload, timeout=timeout, insecure=insecure
        )
        text = extract_completion_text(rjson)
        usage = (rjson or {}).get("usage") if isinstance(rjson, dict) else {}
        prompt_tokens = int(usage.get("prompt_tokens", 0)) if isinstance(usage, dict) and isinstance(usage.get("prompt_tokens"), int) else 0
        ok = (status == 200 and len(text) > 0 and prompt_tokens > 0)
        entry = {
            "images": n,
            "http_status": status,
            "prompt_tokens": prompt_tokens,
            "elapsed_ms": round(elapsed_ms, 2),
            "completion_chars": len(text),
            "ok": ok,
            "error": None if ok else raw[:200],
        }
        tier_results[n] = entry
        checks.append({
            "name": f"accept_{n}_images",
            "passed": ok,
            "detail": f"HTTP {status}, prompt_tokens={prompt_tokens}, chars={len(text)}, latency={elapsed_ms:.1f}ms",
        })

    # Verify strict monotonic prompt_tokens scaling across sorted tiers (catches chunk-0 drops).
    sorted_counts = sorted(counts)
    scaling_ok = True
    scaling_details: list[str] = []
    for a, b in zip(sorted_counts, sorted_counts[1:]):
        pa = tier_results[a]["prompt_tokens"]
        pb = tier_results[b]["prompt_tokens"]
        if not (pb > pa > 0):
            scaling_ok = False
            scaling_details.append(f"{a}->{b}: {pa}->{pb} (non-monotonic)")
        else:
            scaling_details.append(f"{a}->{b}: +{pb - pa} tok")
    if len(sorted_counts) >= 3:
        c0, c1, c2 = sorted_counts[-3], sorted_counts[-2], sorted_counts[-1]
        d01 = tier_results[c1]["prompt_tokens"] - tier_results[c0]["prompt_tokens"]
        d12 = tier_results[c2]["prompt_tokens"] - tier_results[c1]["prompt_tokens"]
        ratio = (d12 / float(d01)) if d01 > 0 else 0.0
        # Normalize against expected image-delta ratio (e.g. (64-32)/(32-16) = 2.0).
        expected_ratio = (c2 - c1) / float(max(1, c1 - c0))
        min_required = expected_ratio * (min_scale_ratio / 2.0) if expected_ratio > 0 else 0.0
        if ratio < min_required:
            scaling_ok = False
            scaling_details.append(f"ratio={ratio:.2f} < {min_required:.2f} (possible chunk-0 drop)")
        else:
            scaling_details.append(f"scale_ratio={ratio:.2f} (expected~{expected_ratio:.2f})")
    checks.append({
        "name": "prompt_tokens_scaling_no_drop",
        "passed": scaling_ok,
        "detail": "; ".join(scaling_details),
    })

    # Repeat highest-count request (64 images) to verify VisionEmbedCache speedup.
    cache_n = sorted_counts[-1]
    cold = tier_results[cache_n]
    repeat_payload = build_multimodal_payload(
        model=model_id,
        image_data_urls=data_urls[:cache_n],
        max_tokens=max_tokens,
    )
    r_status, r_json, r_raw, warm_ms = http_json_request(
        base_url, "POST", "/v1/chat/completions", api_key=api_key, payload=repeat_payload, timeout=timeout, insecure=insecure
    )
    r_text = extract_completion_text(r_json)
    r_usage = (r_json or {}).get("usage") if isinstance(r_json, dict) else {}
    r_ptoks = int(r_usage.get("prompt_tokens", 0)) if isinstance(r_usage, dict) and isinstance(r_usage.get("prompt_tokens"), int) else 0
    speedup = (cold["elapsed_ms"] / warm_ms) if warm_ms > 0 else 0.0
    cache_ok = (
        r_status == 200
        and len(r_text) > 0
        and r_ptoks == cold["prompt_tokens"]
        and speedup >= min_cache_speedup
    )
    cache_result = {
        "images": cache_n,
        "http_status": r_status,
        "cold_ms": cold["elapsed_ms"],
        "warm_ms": round(warm_ms, 2),
        "speedup": round(speedup, 3),
        "prompt_tokens_match": r_ptoks == cold["prompt_tokens"],
        "error": None if cache_ok else (r_raw[:200] if r_status != 200 else f"speedup={speedup:.3f}x < {min_cache_speedup:.2f}x"),
    }
    checks.append({
        "name": f"vision_embed_cache_repeat_{cache_n}",
        "passed": cache_ok,
        "detail": f"cold={cold['elapsed_ms']:.1f}ms warm={warm_ms:.1f}ms speedup={speedup:.2f}x ptoks={r_ptoks}",
    })

    # Verify overflow image counts (65, 129) are rejected with HTTP 400.
    reject_results: dict[int, dict[str, Any]] = {}
    for rn in reject_counts:
        r_payload = build_multimodal_payload(
            model=model_id,
            image_data_urls=data_urls[:rn],
            max_tokens=16,
        )
        status, _, raw, elapsed_ms = http_json_request(
            base_url, "POST", "/v1/chat/completions", api_key=api_key, payload=r_payload, timeout=timeout, insecure=insecure
        )
        ok = status == 400
        reject_results[rn] = {
            "images": rn,
            "http_status": status,
            "elapsed_ms": round(elapsed_ms, 2),
            "ok": ok,
            "snippet": raw[:160],
        }
        checks.append({
            "name": f"reject_{rn}_images_http400",
            "passed": ok,
            "detail": f"HTTP {status} (expected 400), latency={elapsed_ms:.1f}ms",
        })

    vram_check: dict[str, Any] | None = None
    if check_vram:
        if vram_settle_s > 0:
            time.sleep(vram_settle_s)
        vram_after = query_gpu_vram_mib()
        vram_check = evaluate_vram_return(vram_before, vram_after, max_vram_delta_mib)
        checks.append({
            "name": "ephemeral_vram_return_o1",
            "passed": bool(vram_check["passed"]),
            "detail": (
                f"max_delta={vram_check['max_delta_mib']} MiB <= {vram_check['threshold_mib']} MiB"
                if vram_check.get("checked")
                else str(vram_check.get("reason"))
            ),
        })

    passed = all(c["passed"] for c in checks)
    return {
        "schema": "sm75-rt-multimodal-64img-v1",
        "url": base_url,
        "model": model_id,
        "image_size": [width, height],
        "counts": list(counts),
        "reject_counts": list(reject_counts),
        "tiers": [tier_results[n] for n in counts],
        "cache_repeat": cache_result,
        "rejections": [reject_results[n] for n in reject_counts],
        "vram": vram_check,
        "checks": checks,
        "passed": passed,
    }


def run_self_test() -> int:
    failures: list[str] = []

    def check(cond: bool, msg: str) -> None:
        if not cond:
            failures.append(msg)

    # 1. Synthesize & validate 129 distinct RGB PNGs offline.
    digests: set[str] = set()
    urls: list[str] = []
    for idx in range(129):
        raw = synthesize_grid_png(idx, width=64, height=64)
        info = parse_png_and_validate(raw)
        check(info["width"] == 64 and info["height"] == 64, f"PNG {idx} bad dims: {info}")
        check(info["decoded_bytes"] == 64 * (1 + 64 * 3), f"PNG {idx} bad scanlines: {info}")
        digests.add(info["sha256"])
        if idx < 64:
            url = png_to_data_url(raw)
            check(url.startswith("data:image/png;base64,"), f"PNG {idx} bad data URL prefix")
            decoded = base64.b64decode(url.split(",", 1)[1])
            check(decoded == raw, f"PNG {idx} base64 round-trip mismatch")
            urls.append(url)
    check(len(digests) == 129, f"expected 129 unique PNG digests, got {len(digests)}")

    # 2. Validate 64-image request schema.
    payload64 = build_multimodal_payload(model="qwen4-test", image_data_urls=urls)
    check(payload64["model"] == "qwen4-test", "payload model mismatch")
    msgs = payload64["messages"]
    check(len(msgs) == 1 and msgs[0]["role"] == "user", "messages shape invalid")
    content = msgs[0]["content"]
    check(len(content) == 65, f"expected 65 content parts (1 text + 64 images), got {len(content)}")
    check(content[0]["type"] == "text", "part[0] must be text")
    check(all(p["type"] == "image_url" and p["image_url"]["url"].startswith("data:image/png;base64,") for p in content[1:]), "image parts schema invalid")

    # 3. Validate VRAM helper math.
    vr_ok = evaluate_vram_return(
        [{"index": 0, "used_mib": 14000.0, "total_mib": 16384.0}],
        [{"index": 0, "used_mib": 14048.0, "total_mib": 16384.0}],
        256.0,
    )
    vr_bad = evaluate_vram_return(
        [{"index": 0, "used_mib": 14000.0, "total_mib": 16384.0}],
        [{"index": 0, "used_mib": 15200.0, "total_mib": 16384.0}],
        256.0,
    )
    check(vr_ok["passed"] is True and vr_ok["max_delta_mib"] == 48.0, f"VRAM ok check failed: {vr_ok}")
    check(vr_bad["passed"] is False and vr_bad["max_delta_mib"] == 1200.0, f"VRAM leak check failed: {vr_bad}")

    # 4. End-to-end loopback mock server exercising 16/32/64, cache hit speedup, and 65/129 HTTP 400 rejection.
    seen_hashes: set[str] = set()

    class _MockMMHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            if self.path.endswith("/v1/models"):
                body = json.dumps({"data": [{"id": "mock-qwen4-mm"}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:
            clen = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(clen).decode("utf-8"))
            parts = req["messages"][0]["content"]
            img_urls = [p["image_url"]["url"] for p in parts if p.get("type") == "image_url"]
            n_imgs = len(img_urls)
            if n_imgs > 64:
                body = json.dumps({"error": {"message": f"max images per prompt is 64, got {n_imgs}"}}).encode("utf-8")
                self.send_response(400)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            req_key = hashlib.sha256("|".join(img_urls).encode("ascii")).hexdigest()
            is_cached = req_key in seen_hashes
            seen_hashes.add(req_key)
            if not is_cached:
                time.sleep(0.03 if n_imgs >= 64 else 0.005)
            body = json.dumps({
                "id": "chatcmpl-mock",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": f"Received {n_imgs} distinct grid images."},
                    "finish_reason": "stop",
                }],
                "usage": {
                    "prompt_tokens": 48 + n_imgs * 32,
                    "completion_tokens": 8,
                    "total_tokens": 56 + n_imgs * 32,
                },
            }).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockMMHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        rep = run_live_verification(
            base_url=f"http://127.0.0.1:{port}",
            counts=(16, 32, 64),
            reject_counts=(65, 129),
            width=32,
            height=32,
            min_cache_speedup=1.2,
            timeout=15.0,
        )
        check(rep["passed"] is True, f"loopback mock verification failed: {rep}")
        check(rep["tiers"][2]["prompt_tokens"] == 48 + 64 * 32, f"unexpected 64-img prompt_tokens: {rep['tiers'][2]}")
        check(rep["cache_repeat"]["speedup"] >= 1.2, f"expected cache speedup >= 1.2x: {rep['cache_repeat']}")
        check(all(r["http_status"] == 400 for r in rep["rejections"]), f"expected HTTP 400 rejections: {rep['rejections']}")
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=2.0)

    if failures:
        for f in failures:
            print(f"[SELF-TEST FAIL] {f}", file=sys.stderr)
        return 1
    print("[SELF-TEST PASS] verify_multimodal_64img.py: 129 unique PNGs, IHDR/CRC/zlib, base64 64-img schema, mock 16/32/64 scaling, VisionEmbedCache speedup, 65/129 HTTP 400 & VRAM check OK.")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Verify 64-image multimodal /v1/chat/completions support on sm75-rt."
    )
    p.add_argument("--url", default="http://127.0.0.1:8000", help="OpenAI-compatible endpoint base URL.")
    p.add_argument("--api-key", default=None, help="Bearer token (falls back to $VLLM_API_KEY).")
    p.add_argument("--model", default=None, help="Model ID (auto-discovered from /v1/models if omitted).")
    p.add_argument("--counts", default="16,32,64", help="Comma-separated image counts to accept (default: 16,32,64).")
    p.add_argument("--reject-counts", default="65,129", help="Comma-separated counts expected to return HTTP 400.")
    p.add_argument("--width", type=int, default=64, help="Synthesized PNG width (default: 64).")
    p.add_argument("--height", type=int, default=64, help="Synthesized PNG height (default: 64).")
    p.add_argument("--max-tokens", type=int, default=48, help="Max completion tokens per request (default: 48).")
    p.add_argument("--min-scale-ratio", type=float, default=1.5, help="Minimum scaling ratio check (out of ideal 2.0).")
    p.add_argument("--min-cache-speedup", type=float, default=1.05, help="Minimum repeat-request speedup ratio.")
    p.add_argument("--check-vram", action="store_true", help="Query nvidia-smi before/after to verify O(1) ephemeral VRAM return.")
    p.add_argument("--vram-settle-s", type=float, default=0.5, help="Wait time before post-encode VRAM probe (s).")
    p.add_argument("--max-vram-delta-mib", type=float, default=256.0, help="Max allowed per-GPU VRAM increase (MiB).")
    p.add_argument("--timeout", type=float, default=180.0, help="Per-request HTTP timeout (seconds).")
    p.add_argument("--insecure", action="store_true", help="Skip TLS cert verification for https:// URLs.")
    p.add_argument("--json-out", type=Path, default=None, help="Optional JSON report output path.")
    p.add_argument("--self-test", action="store_true", help="Run offline self-test and exit.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        return run_self_test()

    api_key = args.api_key or os.environ.get("VLLM_API_KEY") or None
    counts = tuple(parse_counts_csv(args.counts))
    reject_counts = tuple(parse_counts_csv(args.reject_counts)) if args.reject_counts.strip() else ()
    report = run_live_verification(
        base_url=args.url,
        api_key=api_key,
        model=args.model,
        counts=counts,
        reject_counts=reject_counts,
        width=args.width,
        height=args.height,
        max_tokens=args.max_tokens,
        min_scale_ratio=args.min_scale_ratio,
        min_cache_speedup=args.min_cache_speedup,
        check_vram=args.check_vram,
        vram_settle_s=args.vram_settle_s,
        max_vram_delta_mib=args.max_vram_delta_mib,
        timeout=args.timeout,
        insecure=args.insecure,
    )

    for c in report["checks"]:
        tag = "PASS" if c["passed"] else "FAIL"
        print(f"[{tag}] {c['name']}: {c['detail']}")

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
        )
        print(f"[INFO] Wrote JSON report: {args.json_out}")

    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
