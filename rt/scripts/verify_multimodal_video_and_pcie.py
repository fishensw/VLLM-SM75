#!/usr/bin/env python3
"""VLLM-SM75-RT v0.2.1: Multimodal Video & PCIe RX/TX End-to-End Verification.

Pure Python 3 stdlib (zero PIL/numpy/third-party deps; safe under `python -B`).

Live mode checks (Wave 3: G3-A & G3-B):
  1. `/v1/models` exposes `modalities` (["text","image","video"]),
     `max_images_per_prompt`, `max_videos_per_prompt`, `video_fps`, and
     `video_max_frames`.
  2. Generates deterministic synthetic temporal video (first half red square,
     second half blue circle, moving white bar + binary frame index marker),
     both as PNG frame list AND as real MP4 via `ffmpeg`, and verifies HTTP 200,
     non-empty coherent responses, monotonic `prompt_tokens` scaling, and O(1)
     VRAM delta (<= 32 MiB) across 16-frame and 32-frame videos.
  3. Tests repeat video cache hit speedup (`VisionEmbedCache` frame-pair cache).
  4. Tests honest audio rejection: sends `input_audio` to vision-only models
     and asserts HTTP 400 with a clear audio-capability message (never 500 or
     silent ignore).
  5. Tests multi-turn decode continuity after video prefill (validates fluent,
     non-repetitive multi-sentence output from `mrope_position_delta`).
  6. Tests PCIe RX/TX telemetry via `sm75-rt pcie-throughput --json` and
     `/console-api/hardware`, asserting finite numeric `rxKBps`/`txKBps` (not
     null) for all GPUs without waking P8 idle GPUs.

Offline mode (`--self-test`):
  Validates synthetic frame/PNG/MP4 generation, WAV builder, repetition detector,
  PCIe JSON & P8 safety validators, and runs an end-to-end loopback mock server.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import http.client
import http.server
import json
import math
import os
import re
import shutil
import ssl
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import zlib
from pathlib import Path
from typing import Any

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
DEFAULT_VIDEO_FRAMES: tuple[int, ...] = (16, 32)
AUDIO_REJECT_RE = re.compile(r"audio|音频|sound|speech|voice|omni", re.IGNORECASE)


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def synthesize_temporal_frames(
    n_frames: int,
    width: int = 64,
    height: int = 64,
) -> list[bytes]:
    """Generate deterministic RGB24 temporal frames: red square -> blue circle + moving bar."""
    if n_frames < 2:
        raise ValueError(f"n_frames must be >= 2, got {n_frames}")
    if width < 16 or height < 16:
        raise ValueError(f"dimensions must be >= 16x16, got {width}x{height}")

    frames: list[bytes] = []
    half = n_frames // 2
    cx = width // 2
    cy = int(height * 0.45)
    radius = max(4, min(width, height) // 4)
    radius_sq = radius * radius
    sq_x0 = cx - radius
    sq_x1 = cx + radius
    sq_y0 = cy - radius
    sq_y1 = cy + radius
    bar_w = max(2, width // 16)
    marker_h = max(3, height // 12)
    bit_w = max(1, width // 8)

    for idx in range(n_frames):
        first_half = idx < half
        bar_x0 = int((width - bar_w) * idx / max(1, n_frames - 1))
        bar_x1 = bar_x0 + bar_w
        buf = bytearray(width * height * 3)
        pos = 0
        for y in range(height):
            in_marker = y >= height - marker_h
            for x in range(width):
                if in_marker:
                    bit_pos = min(7, x // bit_w)
                    if ((idx >> bit_pos) & 1) == 1:
                        r, g, b = 240, 240, 240
                    else:
                        r, g, b = 20, 20, 20
                elif bar_x0 <= x < bar_x1 and y < height - marker_h:
                    r, g, b = 250, 250, 250
                elif first_half and sq_x0 <= x < sq_x1 and sq_y0 <= y < sq_y1:
                    r, g, b = 225, 32, 32
                elif (not first_half) and ((x - cx) * (x - cx) + (y - cy) * (y - cy) <= radius_sq):
                    r, g, b = 32, 88, 232
                else:
                    r, g, b = 24, 28, 36
                buf[pos] = r
                buf[pos + 1] = g
                buf[pos + 2] = b
                pos += 3
        frames.append(bytes(buf))
    return frames


def encode_rgb_to_png(rgb: bytes, width: int, height: int) -> bytes:
    """Encode raw 8-bit RGB24 bytes into a valid PNG."""
    expected = width * height * 3
    if len(rgb) != expected:
        raise ValueError(f"RGB buffer size {len(rgb)} != expected {expected}")
    stride = width * 3
    raw_rows = bytearray(height * (1 + stride))
    for y in range(height):
        row_out = y * (1 + stride)
        row_in = y * stride
        raw_rows[row_out] = 0
        raw_rows[row_out + 1 : row_out + 1 + stride] = rgb[row_in : row_in + stride]
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(bytes(raw_rows), level=6)
    return (
        PNG_SIGNATURE
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", idat)
        + _png_chunk(b"IEND", b"")
    )


def parse_png_and_validate(data: bytes) -> dict[str, Any]:
    """Validate PNG signature, chunk CRCs, IHDR metadata, and zlib scanlines."""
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
        if (zlib.crc32(ctype + body) & 0xFFFFFFFF) != stored_crc:
            raise ValueError(f"CRC mismatch in PNG chunk {ctype!r}")
        if ctype == b"IHDR":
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
        raise ValueError("incomplete PNG structure")
    decoded = zlib.decompress(b"".join(idat_parts))
    expected_len = ihdr_info["height"] * (1 + ihdr_info["width"] * 3)
    if len(decoded) != expected_len:
        raise ValueError(f"PNG scanlines {len(decoded)} != expected {expected_len}")
    return {**ihdr_info, "decoded_bytes": len(decoded), "sha256": hashlib.sha256(data).hexdigest()}


def build_ffmpeg_mp4_cmd(
    *,
    ffmpeg_bin: str,
    width: int,
    height: int,
    fps: float,
    out_path: str,
    codec: str = "libx264",
) -> list[str]:
    cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        f"{fps:g}",
        "-i",
        "pipe:0",
        "-c:v",
        codec,
        "-pix_fmt",
        "yuv420p",
    ]
    if codec == "libx264":
        cmd.extend(["-preset", "ultrafast", "-crf", "20"])
    else:
        cmd.extend(["-q:v", "2"])
    cmd.extend(["-movflags", "+faststart", "-f", "mp4", out_path])
    return cmd


def encode_frames_to_mp4(
    frames_rgb: list[bytes],
    *,
    width: int,
    height: int,
    fps: float = 2.0,
    ffmpeg_bin: str = "ffmpeg",
    timeout: float = 30.0,
) -> tuple[bytes, str]:
    """Encode raw RGB24 frames into a real MP4 via ffmpeg; returns (mp4_bytes, codec_used)."""
    if not frames_rgb:
        raise ValueError("frames_rgb must not be empty")
    raw_stream = b"".join(frames_rgb)
    last_err = ""
    with tempfile.TemporaryDirectory(prefix="sm75-vid-") as tmpdir:
        out_path = str(Path(tmpdir) / "temporal.mp4")
        for codec in ("libx264", "mpeg4"):
            cmd = build_ffmpeg_mp4_cmd(
                ffmpeg_bin=ffmpeg_bin,
                width=width,
                height=height,
                fps=fps,
                out_path=out_path,
                codec=codec,
            )
            proc = subprocess.run(
                cmd,
                input=raw_stream,
                capture_output=True,
                timeout=timeout,
                check=False,
            )
            if proc.returncode == 0 and os.path.exists(out_path):
                data = Path(out_path).read_bytes()
                if len(data) >= 16 and data[4:8] == b"ftyp":
                    return data, codec
                last_err = f"{codec}: output missing ftyp header ({len(data)} bytes)"
            else:
                last_err = f"{codec}: rc={proc.returncode} {proc.stderr.decode('utf-8', errors='replace')[:240]}"
    raise RuntimeError(f"ffmpeg MP4 encoding failed: {last_err}")


def synthesize_silent_wav(duration_s: float = 0.25, sample_rate: int = 16000) -> bytes:
    """Synthesize a minimal valid 16-bit mono PCM WAV clip (pure stdlib)."""
    n_samples = max(16, int(duration_s * sample_rate))
    pcm = struct.pack(f"<{n_samples}h", *([0] * n_samples))
    data_size = len(pcm)
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        36 + data_size,
        b"WAVE",
        b"fmt ",
        16,
        1,  # PCM
        1,  # mono
        sample_rate,
        sample_rate * 2,
        2,
        16,
        b"data",
        data_size,
    )
    return header + pcm


def png_to_data_url(png_bytes: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")


def mp4_to_data_url(mp4_bytes: bytes) -> str:
    return "data:video/mp4;base64," + base64.b64encode(mp4_bytes).decode("ascii")


def build_frame_list_payload(
    *,
    model: str,
    frame_data_urls: list[str],
    fps: float = 2.0,
    prompt_text: str | None = None,
    max_tokens: int = 96,
    temperature: float = 0.0,
    seed: int = 42,
) -> dict[str, Any]:
    text = prompt_text or (
        f"This video has {len(frame_data_urls)} chronological frames at {fps:g} fps. "
        "Describe what shape and color appear in the first half, what replaces it in the second half, "
        "and how the white vertical bar moves."
    )
    return {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": text},
                    {"type": "video", "video": frame_data_urls, "fps": fps},
                ],
            }
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
        "stream": False,
    }


def build_mp4_payload(
    *,
    model: str,
    mp4_data_url: str,
    fps: float = 2.0,
    prompt_text: str | None = None,
    max_tokens: int = 96,
    temperature: float = 0.0,
    seed: int = 42,
) -> dict[str, Any]:
    text = prompt_text or (
        "Watch this short synthetic clip carefully. Describe the color and shape in the first half, "
        "the color and shape in the second half, and the motion of the vertical white bar."
    )
    return {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": text},
                    {"type": "video_url", "video_url": {"url": mp4_data_url}},
                ],
            }
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "seed": seed,
        "stream": False,
        "mm_processor_kwargs": {"fps": fps},
    }


def build_audio_payload(*, model: str, wav_bytes: bytes) -> dict[str, Any]:
    audio_b64 = base64.b64encode(wav_bytes).decode("ascii")
    return {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Transcribe the attached audio clip."},
                    {"type": "input_audio", "input_audio": {"data": audio_b64, "format": "wav"}},
                ],
            }
        ],
        "max_tokens": 32,
        "temperature": 0.0,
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
    return base_path.rstrip("/") + (suffix if suffix.startswith("/") else "/" + suffix)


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


def is_coherent_no_repetition(text: str, min_chars: int = 32) -> tuple[bool, str]:
    """Detect empty, replacement-garbled, or looping repetition output."""
    cleaned = (text or "").strip()
    if len(cleaned) < min_chars:
        return False, f"too short ({len(cleaned)} < {min_chars} chars)"
    if "\ufffd" in cleaned:
        return False, "contains Unicode replacement char (U+FFFD)"
    # Word-level n-gram repetition check (effective for English/mixed output).
    words = re.findall(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]", cleaned.lower())
    if len(words) >= 12:
        unique_ratio = len(set(words)) / float(len(words))
        if unique_ratio < 0.25:
            return False, f"low unique token ratio ({unique_ratio:.2f})"
        trigrams = [tuple(words[i : i + 3]) for i in range(len(words) - 2)]
        counts: dict[tuple[str, ...], int] = {}
        for tg in trigrams:
            counts[tg] = counts.get(tg, 0) + 1
        max_rep = max(counts.values()) if counts else 0
        if len(trigrams) >= 10 and max_rep >= max(5, int(len(trigrams) * 0.35)):
            return False, f"severe 3-gram repetition (max_rep={max_rep}/{len(trigrams)})"
    # Character-window loop check (catches CJK/no-space loops like 'AAAA...' or '红红红红...').
    if len(cleaned) >= 40:
        for span in (2, 4, 8):
            chunk = cleaned[:span]
            if chunk.strip() and chunk * (len(cleaned) // span) == cleaned[: span * (len(cleaned) // span)]:
                return False, f"exact repeating span of length {span}"
    return True, f"len={len(cleaned)}, words={len(words)}"


def validate_models_metadata(
    models_json: dict[str, Any] | None,
    requested_model: str | None = None,
) -> tuple[bool, str | None, dict[str, Any], str]:
    if not isinstance(models_json, dict):
        return False, None, {}, "invalid /v1/models JSON object"
    items = models_json.get("data")
    if not isinstance(items, list) or not items:
        return False, None, {}, "/v1/models returned empty data[]"
    entry = None
    if requested_model:
        entry = next((m for m in items if isinstance(m, dict) and m.get("id") == requested_model), None)
    if entry is None:
        entry = items[0] if isinstance(items[0], dict) else None
    if entry is None or not entry.get("id"):
        return False, None, {}, "no valid model entry in /v1/models"

    model_id = str(entry["id"])
    problems: list[str] = []
    modalities = entry.get("modalities")
    if not isinstance(modalities, list):
        problems.append("missing modalities list")
    else:
        for req_mod in ("text", "image", "video"):
            if req_mod not in modalities:
                problems.append(f"modalities missing {req_mod!r}")
    for int_field, min_val in (
        ("max_images_per_prompt", 1),
        ("max_videos_per_prompt", 1),
        ("video_max_frames", 4),
    ):
        v = entry.get(int_field)
        if not isinstance(v, int) or isinstance(v, bool) or v < min_val:
            problems.append(f"{int_field}={v!r} (expected int >= {min_val})")
    fps_val = entry.get("video_fps")
    if not isinstance(fps_val, (int, float)) or isinstance(fps_val, bool) or not math.isfinite(fps_val) or fps_val <= 0:
        problems.append(f"video_fps={fps_val!r} (expected finite number > 0)")

    meta = {
        "modalities": modalities,
        "max_images_per_prompt": entry.get("max_images_per_prompt"),
        "max_videos_per_prompt": entry.get("max_videos_per_prompt"),
        "video_fps": fps_val,
        "video_max_frames": entry.get("video_max_frames"),
    }
    if problems:
        return False, model_id, meta, "; ".join(problems)
    return True, model_id, meta, f"model={model_id}, {meta}"


def _is_finite_nonneg_num(val: Any) -> bool:
    return (
        isinstance(val, (int, float))
        and not isinstance(val, bool)
        and math.isfinite(float(val))
        and float(val) >= 0.0
    )


def validate_pcie_json(payload: Any, expected_gpus: int | None = None) -> tuple[bool, str]:
    """Validate `sm75-rt pcie-throughput --json` output array."""
    if not isinstance(payload, list) or not payload:
        return False, "pcie-throughput payload must be a non-empty JSON array"
    if expected_gpus is not None and len(payload) != expected_gpus:
        return False, f"expected {expected_gpus} GPU entries, got {len(payload)}"
    seen_indices: set[int] = set()
    summary: list[str] = []
    for row in payload:
        if not isinstance(row, dict):
            return False, f"invalid row: {row!r}"
        idx = row.get("index")
        if not isinstance(idx, int) or isinstance(idx, bool) or idx < 0:
            return False, f"invalid GPU index: {idx!r}"
        if idx in seen_indices:
            return False, f"duplicate GPU index: {idx}"
        seen_indices.add(idx)
        rx = row.get("rxKBps")
        tx = row.get("txKBps")
        if not _is_finite_nonneg_num(rx) or not _is_finite_nonneg_num(tx):
            return False, f"GPU {idx} has non-numeric/null rxKBps={rx!r} txKBps={tx!r}"
        summary.append(f"GPU{idx}: rx={rx} tx={tx} KB/s")
    return True, "; ".join(summary)


def validate_hardware_response(payload: Any, expected_gpus: int | None = None) -> tuple[bool, str]:
    """Validate `/console-api/hardware` response payload."""
    if not isinstance(payload, dict):
        return False, "hardware response must be a JSON object"
    if payload.get("available") is False:
        return False, f"hardware unavailable: {payload.get('unavailableReason')}"
    gpus = payload.get("gpus")
    if not isinstance(gpus, list) or not gpus:
        return False, "hardware response missing non-empty gpus[]"
    return validate_pcie_json(gpus, expected_gpus=expected_gpus)


def check_p8_not_woken(
    before: list[dict[str, str]] | None,
    after: list[dict[str, str]] | None,
) -> tuple[bool, str]:
    """Verify GPUs that started in P8 remained in P8 after PCIe sampling."""
    if not before or not after:
        return True, "nvidia-smi pstate unavailable (skipped)"
    after_map = {r["index"]: r["pstate"] for r in after}
    woken: list[str] = []
    checked = 0
    for row in before:
        if row["pstate"].upper() != "P8":
            continue
        checked += 1
        post_state = after_map.get(row["index"], "MISSING")
        if post_state.upper() != "P8":
            woken.append(f"GPU{row['index']}: P8->{post_state}")
    if woken:
        return False, "idle GPUs woke up: " + ", ".join(woken)
    return True, f"{checked} idle P8 GPU(s) stayed in P8"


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
            rows.append({"index": int(parts[0]), "used_mib": float(parts[1]), "total_mib": float(parts[2])})
        except ValueError:
            continue
    return rows or None


def query_gpu_pstates(timeout_s: float = 3.0) -> list[dict[str, str]] | None:
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,pstate", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except Exception:
        return None
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    rows: list[dict[str, str]] = []
    for line in proc.stdout.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 2:
            rows.append({"index": parts[0], "pstate": parts[1]})
    return rows or None


def evaluate_vram_delta(
    base: list[dict[str, float]] | None,
    post: list[dict[str, float]] | None,
    max_delta_mib: float,
) -> dict[str, Any]:
    if not base or not post:
        return {"checked": False, "passed": True, "reason": "nvidia-smi unavailable"}
    post_map = {int(g["index"]): g for g in post}
    deltas: list[dict[str, float]] = []
    for g in base:
        idx = int(g["index"])
        p = post_map.get(idx)
        if p is None:
            continue
        deltas.append({
            "index": idx,
            "base_mib": round(g["used_mib"], 1),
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


def parse_counts_csv(raw: str) -> tuple[int, ...]:
    vals = tuple(int(tok.strip()) for tok in raw.split(",") if tok.strip())
    if not vals or any(v < 2 for v in vals):
        raise ValueError(f"invalid video frame counts CSV: {raw!r}")
    return vals


def run_live_verification(
    *,
    base_url: str,
    api_key: str | None = None,
    console_url: str | None = None,
    console_token: str | None = None,
    ffmpeg_bin: str = "ffmpeg",
    sm75_rt_bin: str = "sm75-rt",
    model: str | None = None,
    frame_counts: tuple[int, ...] = DEFAULT_VIDEO_FRAMES,
    mp4_frames: int = 16,
    fps: float = 2.0,
    width: int = 64,
    height: int = 64,
    max_vram_delta_mib: float = 32.0,
    min_cache_speedup: float = 1.05,
    expected_gpus: int | None = None,
    skip_mp4: bool = False,
    skip_pcie_cli: bool = False,
    skip_console: bool = False,
    vram_settle_s: float = 0.5,
    timeout: float = 180.0,
    insecure: bool = False,
) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []

    # 1. /v1/models multimodal metadata check.
    m_status, m_json, m_raw, _ = http_json_request(
        base_url, "GET", "/v1/models", api_key=api_key, timeout=min(30.0, timeout), insecure=insecure
    )
    if m_status != 200:
        raise RuntimeError(f"GET /v1/models failed (HTTP {m_status}): {m_raw[:200]}")
    meta_ok, model_id, model_meta, meta_detail = validate_models_metadata(m_json, requested_model=model)
    checks.append({"name": "models_multimodal_metadata", "passed": meta_ok, "detail": meta_detail})
    if not model_id:
        raise RuntimeError(f"unable to determine model ID: {meta_detail}")

    # 2. Frame-list video inference (16 & 32 frames) + O(1) VRAM delta.
    max_n = max(frame_counts)
    all_rgb = synthesize_temporal_frames(max_n, width=width, height=height)
    all_png_urls = [png_to_data_url(encode_rgb_to_png(rgb, width, height)) for rgb in all_rgb]

    vram_by_frames: dict[int, list[dict[str, float]] | None] = {}
    tier_results: dict[int, dict[str, Any]] = {}
    vram_baseline = query_gpu_vram_mib()
    for n in sorted(frame_counts):
        payload = build_frame_list_payload(model=model_id, frame_data_urls=all_png_urls[:n], fps=fps)
        status, rjson, raw, elapsed_ms = http_json_request(
            base_url, "POST", "/v1/chat/completions", api_key=api_key, payload=payload, timeout=timeout, insecure=insecure
        )
        text = extract_completion_text(rjson)
        usage = (rjson or {}).get("usage") if isinstance(rjson, dict) else {}
        ptoks = int(usage.get("prompt_tokens", 0)) if isinstance(usage, dict) and isinstance(usage.get("prompt_tokens"), int) else 0
        ok = status == 200 and len(text) > 0 and ptoks > 0
        tier_results[n] = {
            "frames": n,
            "http_status": status,
            "prompt_tokens": ptoks,
            "elapsed_ms": round(elapsed_ms, 2),
            "completion_chars": len(text),
            "ok": ok,
            "snippet": text[:120] if ok else raw[:200],
        }
        checks.append({
            "name": f"video_frame_list_{n}",
            "passed": ok,
            "detail": f"HTTP {status}, prompt_tokens={ptoks}, chars={len(text)}, latency={elapsed_ms:.1f}ms",
        })
        if vram_settle_s > 0:
            time.sleep(vram_settle_s)
        vram_by_frames[n] = query_gpu_vram_mib()

    sorted_f = sorted(frame_counts)
    scaling_ok = True
    scaling_parts: list[str] = []
    for a, b in zip(sorted_f, sorted_f[1:]):
        pa = tier_results[a]["prompt_tokens"]
        pb = tier_results[b]["prompt_tokens"]
        if not (pb > pa > 0):
            scaling_ok = False
            scaling_parts.append(f"{a}->{b}: {pa}->{pb} (non-monotonic)")
        else:
            scaling_parts.append(f"{a}->{b}: +{pb - pa} tok")
    checks.append({
        "name": "video_prompt_tokens_scaling",
        "passed": scaling_ok,
        "detail": "; ".join(scaling_parts) or "single tier",
    })

    # O(1) VRAM delta across lowest & highest frame count videos (<= 32 MiB).
    vram_check = evaluate_vram_delta(
        vram_by_frames.get(sorted_f[0]) or vram_baseline,
        vram_by_frames.get(sorted_f[-1]),
        max_vram_delta_mib,
    )
    checks.append({
        "name": "video_vram_delta_o1",
        "passed": bool(vram_check["passed"]),
        "detail": (
            f"delta({sorted_f[0]}->{sorted_f[-1]}f)={vram_check['max_delta_mib']} MiB <= {vram_check['threshold_mib']} MiB"
            if vram_check.get("checked")
            else str(vram_check.get("reason"))
        ),
    })

    # 3. Repeat highest-frame video to verify VisionEmbedCache frame-pair cache speedup.
    cache_n = sorted_f[-1]
    cold = tier_results[cache_n]
    rep_payload = build_frame_list_payload(model=model_id, frame_data_urls=all_png_urls[:cache_n], fps=fps)
    r_status, r_json, r_raw, warm_ms = http_json_request(
        base_url, "POST", "/v1/chat/completions", api_key=api_key, payload=rep_payload, timeout=timeout, insecure=insecure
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
    checks.append({
        "name": f"video_cache_repeat_{cache_n}",
        "passed": cache_ok,
        "detail": f"cold={cold['elapsed_ms']:.1f}ms warm={warm_ms:.1f}ms speedup={speedup:.2f}x ptoks={r_ptoks}",
    })

    # 4. Real MP4 encoding via ffmpeg & video_url inference.
    mp4_info: dict[str, Any] = {"skipped": skip_mp4}
    if not skip_mp4:
        mp4_rgb = all_rgb[:mp4_frames] if mp4_frames <= len(all_rgb) else synthesize_temporal_frames(mp4_frames, width=width, height=height)
        try:
            mp4_bytes, codec_used = encode_frames_to_mp4(
                mp4_rgb, width=width, height=height, fps=fps, ffmpeg_bin=ffmpeg_bin
            )
            mp4_payload = build_mp4_payload(
                model=model_id,
                mp4_data_url=mp4_to_data_url(mp4_bytes),
                fps=fps,
            )
            ms_code, ms_json, ms_raw, mp4_ms = http_json_request(
                base_url, "POST", "/v1/chat/completions", api_key=api_key, payload=mp4_payload, timeout=timeout, insecure=insecure
            )
            ms_text = extract_completion_text(ms_json)
            ms_usage = (ms_json or {}).get("usage") if isinstance(ms_json, dict) else {}
            ms_ptoks = int(ms_usage.get("prompt_tokens", 0)) if isinstance(ms_usage, dict) and isinstance(ms_usage.get("prompt_tokens"), int) else 0
            mp4_ok = ms_code == 200 and len(ms_text) > 0 and ms_ptoks > 0
            mp4_info = {
                "skipped": False,
                "codec": codec_used,
                "mp4_bytes": len(mp4_bytes),
                "http_status": ms_code,
                "prompt_tokens": ms_ptoks,
                "elapsed_ms": round(mp4_ms, 2),
                "ok": mp4_ok,
                "snippet": ms_text[:120] if mp4_ok else ms_raw[:200],
            }
            checks.append({
                "name": "video_mp4_real",
                "passed": mp4_ok,
                "detail": f"codec={codec_used}, bytes={len(mp4_bytes)}, HTTP {ms_code}, prompt_tokens={ms_ptoks}, latency={mp4_ms:.1f}ms",
            })
        except Exception as exc:
            mp4_info = {"skipped": False, "ok": False, "error": str(exc)}
            checks.append({"name": "video_mp4_real", "passed": False, "detail": str(exc)})

    # 5. Honest audio rejection (vision-only model must return HTTP 400 with clear audio message).
    has_audio = isinstance(model_meta.get("modalities"), list) and "audio" in model_meta["modalities"]
    if not has_audio:
        a_payload = build_audio_payload(model=model_id, wav_bytes=synthesize_silent_wav())
        a_status, a_json, a_raw, a_ms = http_json_request(
            base_url, "POST", "/v1/chat/completions", api_key=api_key, payload=a_payload, timeout=timeout, insecure=insecure
        )
        err_msg = ""
        if isinstance(a_json, dict) and isinstance(a_json.get("error"), dict):
            err_msg = str(a_json["error"].get("message", ""))
        elif isinstance(a_json, dict):
            err_msg = str(a_json.get("error", ""))
        if not err_msg:
            err_msg = a_raw
        audio_ok = a_status == 400 and bool(AUDIO_REJECT_RE.search(err_msg))
        checks.append({
            "name": "honest_audio_rejection",
            "passed": audio_ok,
            "detail": f"HTTP {a_status} (expected 400), latency={a_ms:.1f}ms, msg={err_msg[:120]!r}",
        })
    else:
        checks.append({"name": "honest_audio_rejection", "passed": True, "detail": "model advertises audio modality (skipped)"})

    # 6. Multi-turn decode continuity after video prefill (mrope_position_delta check).
    mt_payload = {
        "model": model_id,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Briefly summarize the color and shape transition in this video."},
                    {"type": "video", "video": all_png_urls[: sorted_f[0]], "fps": fps},
                ],
            },
            {
                "role": "assistant",
                "content": tier_results[sorted_f[0]]["snippet"] or "The clip shows a transition from a red square to a blue circle.",
            },
            {
                "role": "user",
                "content": "In three clear sentences, explain what changed between the first half and the second half and describe the moving bar.",
            },
        ],
        "max_tokens": 160,
        "temperature": 0.0,
        "seed": 42,
        "stream": False,
    }
    mt_status, mt_json, mt_raw, mt_ms = http_json_request(
        base_url, "POST", "/v1/chat/completions", api_key=api_key, payload=mt_payload, timeout=timeout, insecure=insecure
    )
    mt_text = extract_completion_text(mt_json)
    coherent, coh_detail = is_coherent_no_repetition(mt_text, min_chars=40)
    mt_ok = mt_status == 200 and coherent
    checks.append({
        "name": "video_multiturn_decode_continuity",
        "passed": mt_ok,
        "detail": f"HTTP {mt_status}, latency={mt_ms:.1f}ms, {coh_detail}" if mt_status == 200 else f"HTTP {mt_status}: {mt_raw[:160]}",
    })

    # 7. PCIe RX/TX telemetry (CLI + /console-api/hardware) & P8 idle non-wakeup.
    if not skip_pcie_cli:
        pstates_before = query_gpu_pstates()
        try:
            proc = subprocess.run(
                [sm75_rt_bin, "pcie-throughput", "--json"],
                capture_output=True,
                text=True,
                timeout=5.0,
                check=False,
            )
            pstates_after = query_gpu_pstates()
            if proc.returncode != 0:
                checks.append({
                    "name": "pcie_cli_throughput",
                    "passed": False,
                    "detail": f"rc={proc.returncode} {proc.stderr[:160]}",
                })
            else:
                parsed_pcie = json.loads(proc.stdout)
                pcie_ok, pcie_detail = validate_pcie_json(parsed_pcie, expected_gpus=expected_gpus)
                p8_ok, p8_detail = check_p8_not_woken(pstates_before, pstates_after)
                checks.append({
                    "name": "pcie_cli_throughput",
                    "passed": pcie_ok and p8_ok,
                    "detail": f"{pcie_detail} | {p8_detail}",
                })
        except Exception as exc:
            checks.append({"name": "pcie_cli_throughput", "passed": False, "detail": str(exc)})

    if console_url and not skip_console:
        pstates_before = query_gpu_pstates()
        c_status, c_json, c_raw, c_ms = http_json_request(
            console_url, "GET", "/console-api/hardware", api_key=console_token, timeout=10.0, insecure=insecure
        )
        pstates_after = query_gpu_pstates()
        if c_status != 200:
            checks.append({
                "name": "pcie_console_hardware",
                "passed": False,
                "detail": f"GET /console-api/hardware HTTP {c_status}: {c_raw[:160]}",
            })
        else:
            hw_ok, hw_detail = validate_hardware_response(c_json, expected_gpus=expected_gpus)
            p8_ok, p8_detail = check_p8_not_woken(pstates_before, pstates_after)
            checks.append({
                "name": "pcie_console_hardware",
                "passed": hw_ok and p8_ok,
                "detail": f"latency={c_ms:.1f}ms | {hw_detail} | {p8_detail}",
            })

    passed = all(c["passed"] for c in checks)
    return {
        "schema": "sm75-rt-multimodal-video-pcie-v1",
        "base_url": base_url,
        "console_url": console_url,
        "model": model_id,
        "model_meta": model_meta,
        "frame_counts": list(sorted_f),
        "tiers": [tier_results[n] for n in sorted_f],
        "cache_repeat": {
            "frames": cache_n,
            "cold_ms": cold["elapsed_ms"],
            "warm_ms": round(warm_ms, 2),
            "speedup": round(speedup, 3),
            "passed": cache_ok,
        },
        "mp4": mp4_info,
        "vram": vram_check,
        "checks": checks,
        "passed": passed,
    }


def run_self_test() -> int:
    failures: list[str] = []

    def check(cond: bool, msg: str) -> None:
        if not cond:
            failures.append(msg)

    # 1. Temporal RGB frame generator: distinct digests, red square -> blue circle, moving bar.
    frames = synthesize_temporal_frames(16, width=64, height=64)
    check(len(frames) == 16, f"expected 16 frames, got {len(frames)}")
    digests = {hashlib.sha256(f).hexdigest() for f in frames}
    check(len(digests) == 16, f"expected 16 unique frame digests, got {len(digests)}")

    def center_rgb(rgb: bytes, w: int = 64, h: int = 64) -> tuple[int, int, int]:
        x, y = w // 2, int(h * 0.45)
        off = (y * w + x) * 3
        return rgb[off], rgb[off + 1], rgb[off + 2]

    f0_r, f0_g, f0_b = center_rgb(frames[0])
    f15_r, f15_g, f15_b = center_rgb(frames[15])
    check(f0_r > 200 and f0_b < 80, f"frame 0 center should be red, got {(f0_r, f0_g, f0_b)}")
    check(f15_b > 200 and f15_r < 80, f"frame 15 center should be blue, got {(f15_r, f15_g, f15_b)}")

    # 2. PNG encoding & CRC/zlib validation.
    for idx in (0, 7, 15):
        png_bytes = encode_rgb_to_png(frames[idx], 64, 64)
        info = parse_png_and_validate(png_bytes)
        check(info["width"] == 64 and info["height"] == 64, f"PNG {idx} dims mismatch: {info}")

    # 3. MP4 ffmpeg command builder & optional real encode if ffmpeg is installed locally.
    cmd = build_ffmpeg_mp4_cmd(ffmpeg_bin="ffmpeg", width=64, height=64, fps=2.0, out_path="/tmp/test.mp4")
    check("-pix_fmt" in cmd and "rgb24" in cmd and "yuv420p" in cmd, f"bad ffmpeg cmd: {cmd}")
    ffmpeg_local = shutil.which("ffmpeg")
    if ffmpeg_local:
        mp4_data, used_codec = encode_frames_to_mp4(frames, width=64, height=64, fps=2.0, ffmpeg_bin=ffmpeg_local)
        check(len(mp4_data) > 64 and mp4_data[4:8] == b"ftyp", f"invalid local MP4 output ({used_codec}, {len(mp4_data)} bytes)")

    # 4. WAV generator.
    wav = synthesize_silent_wav(0.1, 16000)
    check(wav.startswith(b"RIFF") and wav[8:12] == b"WAVE", "invalid WAV header")

    # 5. PCIe JSON, hardware response, and P8 non-wakeup validators.
    ok_pcie, _ = validate_pcie_json([
        {"index": 0, "rxKBps": 488, "txKBps": 2734},
        {"index": 1, "rxKBps": 0, "txKBps": 12},
        {"index": 2, "rxKBps": 341, "txKBps": 512},
        {"index": 3, "rxKBps": 1024, "txKBps": 2048},
    ], expected_gpus=4)
    check(ok_pcie, "valid 4-GPU PCIe payload rejected")
    bad_null, _ = validate_pcie_json([{"index": 0, "rxKBps": None, "txKBps": 100}])
    check(not bad_null, "null rxKBps must fail validation")
    bad_neg, _ = validate_pcie_json([{"index": 0, "rxKBps": -1, "txKBps": 100}])
    check(not bad_neg, "negative rxKBps must fail validation")
    ok_p8, _ = check_p8_not_woken(
        [{"index": "0", "pstate": "P8"}, {"index": "1", "pstate": "P0"}],
        [{"index": "0", "pstate": "P8"}, {"index": "1", "pstate": "P0"}],
    )
    check(ok_p8, "unchanged P8 GPU should pass")
    bad_p8, _ = check_p8_not_woken(
        [{"index": "0", "pstate": "P8"}],
        [{"index": "0", "pstate": "P0"}],
    )
    check(not bad_p8, "P8->P0 wakeup must fail")

    # 6. VRAM delta & repetition coherence helpers.
    vd_ok = evaluate_vram_delta([{"index": 0, "used_mib": 14000.0}], [{"index": 0, "used_mib": 14012.0}], 32.0)
    vd_bad = evaluate_vram_delta([{"index": 0, "used_mib": 14000.0}], [{"index": 0, "used_mib": 14096.0}], 32.0)
    check(vd_ok["passed"] is True and vd_ok["max_delta_mib"] == 12.0, f"bad vd_ok: {vd_ok}")
    check(vd_bad["passed"] is False and vd_bad["max_delta_mib"] == 96.0, f"bad vd_bad: {vd_bad}")

    c_good, _ = is_coherent_no_repetition(
        "In the first half of the clip, a red square appears near the center. "
        "In the second half, it transitions into a blue circle with smooth contrast. "
        "Throughout the sequence, a bright white vertical bar moves steadily from left to right."
    )
    c_loop, _ = is_coherent_no_repetition("red square blue circle " * 12)
    c_garble, _ = is_coherent_no_repetition("broken output \ufffd\ufffd\ufffd transition text across frames")
    check(c_good is True, "fluent multi-sentence output rejected")
    check(c_loop is False, "repetitive loop output must be rejected")
    check(c_garble is False, "U+FFFD garbled output must be rejected")

    # 7. Models metadata validation.
    meta_ok, _, _, _ = validate_models_metadata({
        "data": [{
            "id": "Qwen4-35B-A3B-NVFP4",
            "modalities": ["text", "image", "video"],
            "max_images_per_prompt": 64,
            "max_videos_per_prompt": 2,
            "video_fps": 2.0,
            "video_max_frames": 32,
        }]
    })
    check(meta_ok, "valid /v1/models metadata rejected")
    meta_bad, _, _, _ = validate_models_metadata({"data": [{"id": "old", "modalities": ["text", "image"]}]})
    check(not meta_bad, "metadata missing video modality must fail")

    # 8. End-to-end loopback mock server exercising all live checks (frame lists, cache hit, audio 400, multi-turn continuity, /console-api/hardware).
    seen_reqs: set[str] = set()

    class _MockHandler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, obj: dict[str, Any]) -> None:
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path.endswith("/v1/models"):
                return self._send_json(200, {
                    "data": [{
                        "id": "mock-qwen4-video",
                        "modalities": ["text", "image", "video"],
                        "max_images_per_prompt": 64,
                        "max_videos_per_prompt": 2,
                        "video_fps": 2.0,
                        "video_max_frames": 32,
                    }]
                })
            if self.path.endswith("/console-api/hardware"):
                return self._send_json(200, {
                    "available": True,
                    "pcieSampling": "NVML 20ms passive sample (P8-safe)",
                    "gpus": [
                        {"index": 0, "pstate": "P8", "rxKBps": 488, "txKBps": 2734},
                        {"index": 1, "pstate": "P8", "rxKBps": 256, "txKBps": 1024},
                        {"index": 2, "pstate": "P8", "rxKBps": 512, "txKBps": 2048},
                        {"index": 3, "pstate": "P8", "rxKBps": 128, "txKBps": 768},
                    ],
                })
            self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            clen = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(clen).decode("utf-8"))
            messages = req.get("messages") or []
            for m in messages:
                content = m.get("content")
                if not isinstance(content, list):
                    continue
                for part in content:
                    if part.get("type") == "input_audio":
                        return self._send_json(400, {"error": {"message": "Audio input is not supported by this vision-only model (no audio tower weights)."}})

            # Count video frames or multi-turn request.
            n_frames = 0
            for m in messages:
                content = m.get("content")
                if not isinstance(content, list):
                    continue
                for part in content:
                    if part.get("type") == "video" and isinstance(part.get("video"), list):
                        n_frames += len(part["video"])
                    elif part.get("type") == "video_url":
                        n_frames += 16

            digest = hashlib.sha256(json.dumps(messages, sort_keys=True).encode("utf-8")).hexdigest()
            is_cached = digest in seen_reqs
            seen_reqs.add(digest)
            if not is_cached and len(messages) == 1 and n_frames >= 32:
                time.sleep(0.035)
            elif not is_cached:
                time.sleep(0.005)

            if len(messages) > 1:
                reply = (
                    "First, the opening half presents a solid red square centered on a dark background. "
                    "Next, the second half switches cleanly to a blue circle at the same focal location. "
                    "Throughout both halves, the bright white vertical bar glides smoothly from left to right."
                )
            else:
                reply = f"The {n_frames}-frame clip starts with a red square, switches to a blue circle, and shows a moving white bar."
            self._send_json(200, {
                "id": "chatcmpl-mock-vid",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": reply},
                    "finish_reason": "stop",
                }],
                "usage": {
                    "prompt_tokens": 32 + n_frames * 16 + len(messages) * 10,
                    "completion_tokens": 32,
                    "total_tokens": 64 + n_frames * 16 + len(messages) * 10,
                },
            })

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockHandler)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        mock_url = f"http://127.0.0.1:{port}"
        rep = run_live_verification(
            base_url=mock_url,
            console_url=mock_url,
            frame_counts=(16, 32),
            mp4_frames=16,
            fps=2.0,
            width=32,
            height=32,
            min_cache_speedup=1.2,
            expected_gpus=4,
            skip_mp4=not bool(ffmpeg_local),
            skip_pcie_cli=True,
            vram_settle_s=0.0,
            timeout=15.0,
        )
        check(rep["passed"] is True, f"loopback mock failed: {rep['checks']}")
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=2.0)

    if failures:
        for f in failures:
            print(f"[SELF-TEST FAIL] {f}", file=sys.stderr)
        return 1
    mp4_note = "real-ffmpeg" if ffmpeg_local else "cmd-only (no local ffmpeg)"
    print(f"[SELF-TEST PASS] verify_multimodal_video_and_pcie.py: temporal frames, PNG CRC/zlib, MP4 ({mp4_note}), WAV, PCIe/P8 validators, coherence check & loopback mock OK.")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Verify Qwen4/Qwen3.8 video multimodal inference and PCIe RX/TX telemetry on sm75-rt."
    )
    p.add_argument("--base-url", default="http://127.0.0.1:8000", help="OpenAI-compatible engine base URL.")
    p.add_argument("--api-key", default=None, help="Engine Bearer token (falls back to $VLLM_API_KEY).")
    p.add_argument("--console-url", default=None, help="Ultra console base URL (e.g. http://127.0.0.1:1615).")
    p.add_argument("--console-token", default=None, help="Console Bearer token (falls back to $SM75_CONSOLE_TOKEN).")
    p.add_argument("--ffmpeg-bin", default="ffmpeg", help="Path to ffmpeg binary (default: ffmpeg).")
    p.add_argument("--sm75-rt-bin", default="sm75-rt", help="Path to sm75-rt binary (default: sm75-rt).")
    p.add_argument("--model", default=None, help="Model ID (auto-discovered from /v1/models if omitted).")
    p.add_argument("--frames", default="16,32", help="Comma-separated frame counts for frame-list test (default: 16,32).")
    p.add_argument("--mp4-frames", type=int, default=16, help="Frame count for real MP4 test (default: 16).")
    p.add_argument("--fps", type=float, default=2.0, help="Video sampling/encoding FPS (default: 2.0).")
    p.add_argument("--width", type=int, default=64, help="Synthesized frame width (default: 64).")
    p.add_argument("--height", type=int, default=64, help="Synthesized frame height (default: 64).")
    p.add_argument("--max-vram-delta-mib", type=float, default=32.0, help="Max allowed VRAM delta MiB (default: 32.0).")
    p.add_argument("--min-cache-speedup", type=float, default=1.05, help="Min repeat cache speedup ratio (default: 1.05).")
    p.add_argument("--expected-gpus", type=int, default=None, help="Expected GPU count in PCIe checks (optional).")
    p.add_argument("--skip-mp4", action="store_true", help="Skip real MP4 encoding/inference check.")
    p.add_argument("--skip-pcie-cli", action="store_true", help="Skip sm75-rt pcie-throughput CLI check.")
    p.add_argument("--skip-console", action="store_true", help="Skip /console-api/hardware check.")
    p.add_argument("--vram-settle-s", type=float, default=0.5, help="Wait before sampling VRAM after inference (s).")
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
    console_token = args.console_token or os.environ.get("SM75_CONSOLE_TOKEN") or None
    frame_counts = parse_counts_csv(args.frames)
    report = run_live_verification(
        base_url=args.base_url,
        api_key=api_key,
        console_url=args.console_url,
        console_token=console_token,
        ffmpeg_bin=args.ffmpeg_bin,
        sm75_rt_bin=args.sm75_rt_bin,
        model=args.model,
        frame_counts=frame_counts,
        mp4_frames=args.mp4_frames,
        fps=args.fps,
        width=args.width,
        height=args.height,
        max_vram_delta_mib=args.max_vram_delta_mib,
        min_cache_speedup=args.min_cache_speedup,
        expected_gpus=args.expected_gpus,
        skip_mp4=args.skip_mp4,
        skip_pcie_cli=args.skip_pcie_cli,
        skip_console=args.skip_console,
        vram_settle_s=args.vram_settle_s,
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
