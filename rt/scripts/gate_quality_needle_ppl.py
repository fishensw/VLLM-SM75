#!/usr/bin/env python3
"""VLLM-SM75-RT G1 Quality Gate: Multi-Domain Greedy/PPL/KL Parity & Long-Context Needle.

Pure Python 3 stdlib (zero external pip dependencies).

Modes:
  1. `--mode snapshot`: Capture Check 1 baseline reference outputs & top-K logprobs on
     `beta11` (`--json-out ref_beta11.json`). Optionally run Needle with `--run-needle`.
  2. `--mode verify --ref <ref.json>`: Run Check 1 against candidate (`sm75-rt`),
     compute exact token match rate, mean |ΔPPL|, and approximate top-K KL vs `<ref.json>`,
     AND run Check 2 Long-Context Needle-in-a-Haystack across depths [10%, 50%, 90%]
     at lengths [8192, 32768, 65536, 131072] with unique random 8-digit passkeys.
  3. `--self-test`: Offline verification of PPL, top-K KL, top-1 fallback, text-only
     fallback, needle prompt generation, depth/length parsing, and G1 exit verdicts.

G1 Pass Criteria (exit code 0 iff ALL pass):
  - Check 1: mean |ΔPPL| < 0.001 AND mean KL < 0.001 (graceful top-1 Bernoulli KL or
    text-parity fallback if server omits logprobs; pass `--require-logprobs` to enforce
    strict logprob presence).
  - Check 2: 100% exact 8-digit passkey extraction across every (length, depth) probe.
"""
from __future__ import annotations

import argparse
import datetime
import difflib
import http.client
import json
import math
import os
import random
import re
import ssl
import statistics
import sys
import time
import urllib.parse
from pathlib import Path
from typing import Any

DEFAULT_NEEDLE_LENGTHS = (8192, 32768, 65536, 131072)
DEFAULT_NEEDLE_DEPTHS = (0.10, 0.50, 0.90)

# 8 diverse multi-domain prompts for Check 1 (temperature=0, max_tokens=64, top_logprobs=5).
LONG_SUMMARY_PASSAGE = (
    "During the Q3 distributed inference reliability review, engineers analyzed four interacting "
    "bottlenecks observed across a 64-GPU Turing cluster serving long-context workloads up to 131K tokens. "
    "First, host-side Python scheduling jitter introduced 6 to 14 millisecond tail spikes whenever "
    "garbage collection paused token streaming under concurrent load. Second, an uncalibrated sparse "
    "attention indexer stored uncompressed keys at 1:1 token granularity instead of applying the "
    "model's native 4:1 mean-pooled key compression, causing linear decode memory bandwidth growth "
    "beyond 32K tokens and forcing CUDA graph capture to disengage above 64K. Third, invoking NCCL "
    "collectives inside short decode steps prevented whole-step graph replay, whereas switching "
    "small-token reductions to direct UVA peer-to-peer kernels kept 100% of decode inside a single "
    "captured graph while retaining NCCL exclusively for large prefill phases. Fourth, unverified "
    "container images lacked bundled libnccl.so.2, silently degrading multi-GPU prefill onto a slow "
    "chunked peer-to-peer fallback. After remediation—migrating the runtime to pure Rust, restoring "
    "lossless FP16 4:1 indexer compression, fusing residual norms, and bundling libnccl.so.2—cold "
    "startup dropped from 114 seconds to 11 seconds, 131K decode latency remained flat within 0.7 ms "
    "of 512-token decode, and idle board power settled at 10 W per GPU under P8 supervision."
)

MULTI_DOMAIN_PROMPTS: tuple[dict[str, str], ...] = (
    {
        "id": "01_zh_reasoning",
        "domain": "Chinese Reasoning",
        "prompt": (
            "甲、乙、丙三人中只有一人说了真话。甲说：'乙在说谎。' 乙说：'丙在说谎。' "
            "丙说：'甲和乙都在说谎。' 请用简洁步骤推理出谁说了真话，并在最后一行给出结论。"
        ),
    },
    {
        "id": "02_en_technical",
        "domain": "English Technical",
        "prompt": (
            "Explain in three concise bullet points why avoiding local memory (LMEM) spills "
            "is critical for warp occupancy and latency on NVIDIA Turing SM75 GPUs."
        ),
    },
    {
        "id": "03_python_code",
        "domain": "Python Code",
        "prompt": (
            "Write a clean Python 3 function `lru_dedup(items: list[int], capacity: int) -> list[int]` "
            "that keeps the most recently seen unique integers up to `capacity` in recency order. "
            "Output code only."
        ),
    },
    {
        "id": "04_rust_code",
        "domain": "Rust Code",
        "prompt": (
            "Write an idiomatic Rust function `pub fn dot_i8(a: &[i8], b: &[i8]) -> i32` "
            "that computes the exact dot product using iterator zip and widening cast. Output code only."
        ),
    },
    {
        "id": "05_math_derivation",
        "domain": "Math Derivation",
        "prompt": (
            "Compute the exact sum S = sum_{k=1}^{20} (3k^2 - 2k + 1). "
            "Show the closed-form substitution briefly and end with `Answer: <integer>`."
        ),
    },
    {
        "id": "06_json_tool_call",
        "domain": "JSON Tool-Call",
        "prompt": (
            "Convert this user request into a single valid minified JSON object with keys "
            "`tool` ('deploy_service'), `arguments` (`env`, `replicas`, `gpu_arch`, `zero_spill`): "
            "'Deploy 4 replicas to staging on sm_75 with zero_spill enabled.' Output JSON only."
        ),
    },
    {
        "id": "07_long_summarization",
        "domain": "Long Summarization",
        "prompt": (
            "Summarize the four root causes and three verified outcomes from the engineering report "
            "below in concise numbered points:\n\n" + LONG_SUMMARY_PASSAGE
        ),
    },
    {
        "id": "08_bilingual_logic",
        "domain": "Bilingual CN/EN",
        "prompt": (
            "Translate the following technical requirement into precise English and list its 3 hard "
            "numeric thresholds as key=value pairs: "
            "'SM75 INT8 Group128 必须满足单层余弦相似度 >= 0.999、|ΔPPL| < 0.001 且 131K 大海捞针 100% 命中。'"
        ),
    },
)

# 24 distinct domain paragraphs for diverse, non-degenerate Needle-in-a-Haystack filler prose.
NEEDLE_HAYSTACK_PARAGRAPHS: tuple[str, ...] = (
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
    "Glaciologists extracted laminated ice cores along the eastern divide, measuring trapped methane isotopes and volcanic sulfate horizons year by year.",
    "Telecommunications engineers characterized rain-fade attenuation across Q-band feeder links using dual-polarized steerable Cassegrain ground antennas.",
    "Industrial ceramicists sintered zirconia-toughened alumina cutting inserts under hot isostatic pressing to eliminate residual micro-porosity.",
    "Urban hydrologists instrumented permeable basalt bioswales with ultrasonic weir gauges to record peak stormwater retention during convective cloudbursts.",
    "Paleoclimatologists analyzed speleothem oxygen isotope ratios from karst caverns to infer multi-centennial monsoon rainfall variability.",
    "Aerospace wind-tunnel technicians applied pressure-sensitive luminescent paint onto swept wing models to visualize shock-induced boundary-layer separation.",
    "Cryogenic vessel fabricators wrapped multilayer aluminized mylar insulation around titanium support struts to minimize conductive heat leak into liquid helium tanks.",
    "Cartographic editors reconciled legacy triangulation benchmarks with modern RTK-GNSS control points to align regional floodplain elevation contours.",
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
        raise ValueError(f"invalid --needle-lengths: {raw!r}")
    return vals


def parse_depth_token(spec: str) -> float:
    raw = spec.strip()
    if raw.endswith("%"):
        val = float(raw[:-1]) / 100.0
    else:
        val = float(raw)
        if val > 1.0:
            val /= 100.0
    if not (0.0 <= val <= 1.0):
        raise ValueError(f"depth out of [0, 1] range: {spec!r}")
    return val


def parse_depths_csv(raw: str) -> list[float]:
    vals = [parse_depth_token(x) for x in raw.split(",") if x.strip()]
    if not vals:
        raise ValueError(f"invalid --needle-depths: {raw!r}")
    return vals


def _join_path(base_path: str, suffix: str) -> str:
    b = base_path.rstrip("/")
    s = suffix if suffix.startswith("/") else "/" + suffix
    return b + s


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
    parsed = urllib.parse.urlparse(base_url)
    host = parsed.hostname
    if not host:
        raise ValueError(f"invalid URL: {base_url!r}")
    path = _join_path(parsed.path, endpoint_suffix)
    headers = {"Accept": "application/json", "Connection": "close"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    body_bytes: bytes | None = None
    if payload is not None:
        body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"

    if parsed.scheme == "https":
        ctx = ssl._create_unverified_context() if insecure else ssl.create_default_context()
        conn: http.client.HTTPConnection = http.client.HTTPSConnection(
            host, parsed.port or 443, timeout=timeout, context=ctx
        )
    elif parsed.scheme == "http":
        conn = http.client.HTTPConnection(host, parsed.port or 80, timeout=timeout)
    else:
        raise ValueError(f"unsupported URL scheme: {parsed.scheme!r}")

    try:
        conn.request(method, path, body=body_bytes, headers=headers)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", errors="replace")
        try:
            parsed_body = json.loads(raw) if raw.strip() else None
        except json.JSONDecodeError:
            parsed_body = None
        return resp.status, parsed_body, raw
    finally:
        conn.close()


def discover_model_id(
    base_url: str,
    api_key: str | None,
    timeout: float = 20.0,
    insecure: bool = False,
) -> tuple[str, int | None]:
    status, data, raw = _http_json(
        base_url, "/v1/models", method="GET", api_key=api_key, timeout=timeout, insecure=insecure
    )
    if status != 200 or not isinstance(data, dict):
        raise RuntimeError(f"GET /v1/models failed (HTTP {status}): {raw[:200]}")
    items = data.get("data") or []
    if not items or not isinstance(items[0], dict) or not items[0].get("id"):
        raise RuntimeError(f"GET /v1/models returned no models: {raw[:200]}")
    first = items[0]
    max_len = first.get("max_model_len")
    return str(first["id"]), (int(max_len) if isinstance(max_len, int) and max_len > 0 else None)


def extract_choice_text(resp_json: dict[str, Any]) -> str:
    """Extract canonical assistant output (handling both content and reasoning_content)."""
    choices = resp_json.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        return ""
    msg = choices[0].get("message") or {}
    if not isinstance(msg, dict):
        return ""
    content = str(msg.get("content") or "")
    reasoning = str(msg.get("reasoning_content") or "")
    if reasoning and content:
        return f"<think>\n{reasoning}\n</think>\n{content}"
    return content if content else reasoning


def extract_choice_logprobs(
    resp_json: dict[str, Any],
) -> tuple[list[str], list[float], list[dict[str, float]], str]:
    """Parse OpenAI ChatCompletion logprobs gracefully across top-K, top-1, or absent formats.

    Returns `(tokens, token_logprobs, top_logprobs_dicts, mode)` where `mode` is one of:
      - `"top_k"`: per-position top-K logprob dicts (K >= 2)
      - `"top_1"`: chosen-token logprobs only
      - `"none"`: server omitted logprobs
    """
    choices = resp_json.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        return [], [], [], "none"
    lp_obj = choices[0].get("logprobs")
    if not isinstance(lp_obj, dict):
        return [], [], [], "none"

    items = lp_obj.get("content")
    if not isinstance(items, list) or not items:
        items = lp_obj.get("reasoning_content")
    if not isinstance(items, list) or not items:
        return [], [], [], "none"

    tokens: list[str] = []
    token_lps: list[float] = []
    top_dicts: list[dict[str, float]] = []
    has_multi_top = False

    for entry in items:
        if not isinstance(entry, dict):
            continue
        tok = entry.get("token")
        lp = entry.get("logprob")
        if tok is None or lp is None:
            continue
        tok_s = str(tok)
        lp_f = float(lp)
        tokens.append(tok_s)
        token_lps.append(lp_f)

        td: dict[str, float] = {}
        raw_top = entry.get("top_logprobs")
        if isinstance(raw_top, list):
            for cand in raw_top:
                if isinstance(cand, dict) and cand.get("token") is not None and cand.get("logprob") is not None:
                    td[str(cand["token"])] = float(cand["logprob"])
        elif isinstance(raw_top, dict):
            for k, v in raw_top.items():
                if v is not None:
                    td[str(k)] = float(v)
        if tok_s not in td:
            td[tok_s] = lp_f
        if len(td) >= 2:
            has_multi_top = True
        top_dicts.append(td)

    if not token_lps:
        return [], [], [], "none"
    return tokens, token_lps, top_dicts, ("top_k" if has_multi_top else "top_1")


def compute_perplexity(token_logprobs: list[float], floor_logprob: float = -100.0) -> float:
    """Compute perplexity exp(-mean(log p_i)) in natural-log space."""
    if not token_logprobs:
        raise ValueError("token_logprobs must not be empty")
    clamped = [max(floor_logprob, min(0.0, float(lp))) for lp in token_logprobs]
    neg_mean = -statistics.fmean(clamped)
    return math.exp(min(neg_mean, 700.0))


def compute_position_kl(
    ref_top: dict[str, float],
    cand_top: dict[str, float],
    floor_logprob: float = -30.0,
) -> float:
    """Compute approximate forward KL(P_ref || P_cand) in nats from top-K logprob dicts."""
    if not ref_top:
        return 0.0
    keys = sorted(set(ref_top.keys()) | set(cand_top.keys()))
    ref_min = min((math.exp(max(floor_logprob, min(0.0, lp))) for lp in ref_top.values()), default=math.exp(floor_logprob))
    cand_min = min((math.exp(max(floor_logprob, min(0.0, lp))) for lp in cand_top.values()), default=math.exp(floor_logprob))
    p_missing = max(math.exp(floor_logprob), ref_min * 0.5)
    q_missing = max(math.exp(floor_logprob), cand_min * 0.5)

    p_map: dict[str, float] = {}
    q_map: dict[str, float] = {}
    for k in keys:
        p_map[k] = math.exp(max(floor_logprob, min(0.0, float(ref_top[k])))) if k in ref_top else p_missing
        q_map[k] = math.exp(max(floor_logprob, min(0.0, float(cand_top[k])))) if k in cand_top else q_missing

    sum_p = sum(p_map.values())
    sum_q = sum(q_map.values())
    # Include residual tail probability mass outside top-K so both distributions sum to 1.0
    if sum_p < 1.0 - 1e-12 or sum_q < 1.0 - 1e-12:
        p_tail = max(1e-12, 1.0 - min(sum_p, 1.0))
        q_tail = max(1e-12, 1.0 - min(sum_q, 1.0))
        p_map["__tail__"] = p_tail
        q_map["__tail__"] = q_tail
        sum_p += p_tail
        sum_q += q_tail

    kl = 0.0
    for k in p_map:
        p = p_map[k] / sum_p
        q = max(1e-15, q_map[k] / sum_q)
        if p > 0.0:
            kl += p * math.log(p / q)
    return max(0.0, kl)


def compute_edit_similarity(a: str, b: str) -> float:
    if a == b:
        return 1.0
    if not a and not b:
        return 1.0
    return difflib.SequenceMatcher(None, a, b).ratio()


def run_check1_capture(
    *,
    base_url: str,
    api_key: str | None,
    model: str,
    max_tokens: int = 64,
    top_logprobs: int = 5,
    thinking_mode: str = "default",
    timeout: float = 180.0,
    insecure: bool = False,
) -> dict[str, Any]:
    """Run the 8 multi-domain greedy prompts and capture outputs + logprobs."""
    entries: list[dict[str, Any]] = []
    errors: list[str] = []
    observed_modes: set[str] = set()

    for item in MULTI_DOMAIN_PROMPTS:
        pid = item["id"]
        payload: dict[str, Any] = {
            "model": model,
            "messages": [{"role": "user", "content": item["prompt"]}],
            "temperature": 0.0,
            "top_p": 1.0,
            "max_tokens": max_tokens,
            "seed": 42,
            "logprobs": True,
            "top_logprobs": top_logprobs,
            "stream": False,
        }
        if thinking_mode == "off":
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        elif thinking_mode == "on":
            payload["chat_template_kwargs"] = {"enable_thinking": True}

        t0 = time.perf_counter()
        st, resp_json, raw = _http_json(
            base_url,
            "/v1/chat/completions",
            method="POST",
            payload=payload,
            api_key=api_key,
            timeout=timeout,
            insecure=insecure,
        )
        # Gracefully retry without logprobs if a strict endpoint rejects top_logprobs/logprobs
        if st in (400, 422) and "logprob" in raw.lower():
            fallback_payload = dict(payload)
            fallback_payload.pop("logprobs", None)
            fallback_payload.pop("top_logprobs", None)
            st, resp_json, raw = _http_json(
                base_url,
                "/v1/chat/completions",
                method="POST",
                payload=fallback_payload,
                api_key=api_key,
                timeout=timeout,
                insecure=insecure,
            )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        if st != 200 or not isinstance(resp_json, dict):
            err_msg = f"{pid}: HTTP {st}: {raw[:200]}"
            errors.append(err_msg)
            entries.append({
                "id": pid,
                "domain": item["domain"],
                "ok": False,
                "error": err_msg,
                "elapsed_ms": elapsed_ms,
            })
            continue

        text = extract_choice_text(resp_json)
        tokens, token_lps, top_dicts, lp_mode = extract_choice_logprobs(resp_json)
        observed_modes.add(lp_mode)
        ppl = compute_perplexity(token_lps) if token_lps else None
        usage = resp_json.get("usage") if isinstance(resp_json.get("usage"), dict) else {}

        entries.append({
            "id": pid,
            "domain": item["domain"],
            "ok": True,
            "text": text,
            "tokens": tokens,
            "token_logprobs": token_lps,
            "top_logprobs": top_dicts,
            "logprobs_mode": lp_mode,
            "ppl": round(ppl, 8) if ppl is not None else None,
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "elapsed_ms": elapsed_ms,
        })
        print(
            f"[CHECK1 {pid}] ok=True mode={lp_mode} tok={len(tokens) or usage.get('completion_tokens', 0)} "
            f"ppl={f'{ppl:.5f}' if ppl is not None else 'n/a'} latency={elapsed_ms:.1f}ms",
            flush=True,
        )

    if "top_k" in observed_modes:
        summary_mode = "top_k"
    elif "top_1" in observed_modes:
        summary_mode = "top_1"
    else:
        summary_mode = "none"

    return {
        "check": "check1_greedy_ppl_kl",
        "prompt_count": len(MULTI_DOMAIN_PROMPTS),
        "ok_count": sum(1 for e in entries if e.get("ok")),
        "logprobs_mode": summary_mode,
        "errors": errors,
        "entries": entries,
    }


def compare_check1_against_ref(
    ref_check1: dict[str, Any],
    cand_check1: dict[str, Any],
    *,
    max_delta_ppl: float = 0.001,
    max_kl: float = 0.001,
    require_logprobs: bool = False,
    min_text_similarity: float = 0.98,
    min_exact_match_rate: float = 0.875,
) -> dict[str, Any]:
    """Compare candidate Check 1 capture against baseline snapshot."""
    ref_map = {e["id"]: e for e in ref_check1.get("entries", []) if isinstance(e, dict) and "id" in e}
    cand_map = {e["id"]: e for e in cand_check1.get("entries", []) if isinstance(e, dict) and "id" in e}

    per_prompt: list[dict[str, Any]] = []
    delta_ppls: list[float] = []
    all_ref_lps: list[float] = []
    all_cand_lps: list[float] = []
    kl_values: list[float] = []
    similarities: list[float] = []
    exact_text_hits = 0
    matched_tokens_total = 0
    total_tokens_denom = 0
    errors: list[str] = list(cand_check1.get("errors") or [])
    kl_modes_used: set[str] = set()

    for item in MULTI_DOMAIN_PROMPTS:
        pid = item["id"]
        r = ref_map.get(pid)
        c = cand_map.get(pid)
        if not r or not r.get("ok"):
            errors.append(f"{pid}: missing or failed in reference snapshot")
            continue
        if not c or not c.get("ok"):
            errors.append(f"{pid}: missing or failed in candidate capture")
            continue

        r_text = str(r.get("text") or "")
        c_text = str(c.get("text") or "")
        exact_text = r_text == c_text
        if exact_text:
            exact_text_hits += 1
        sim = compute_edit_similarity(r_text, c_text)
        similarities.append(sim)

        r_toks: list[str] = list(r.get("tokens") or [])
        c_toks: list[str] = list(c.get("tokens") or [])
        r_lps: list[float] = [float(x) for x in (r.get("token_logprobs") or [])]
        c_lps: list[float] = [float(x) for x in (c.get("token_logprobs") or [])]
        r_tops: list[dict[str, float]] = list(r.get("top_logprobs") or [])
        c_tops: list[dict[str, float]] = list(c.get("top_logprobs") or [])

        # Token match rate (logprobs tokens if both available, else whitespace word tokens)
        if r_toks and c_toks:
            denom = max(len(r_toks), len(c_toks))
            prefix_match = 0
            for a_t, b_t in zip(r_toks, c_toks):
                if a_t == b_t:
                    prefix_match += 1
                else:
                    break
            pos_matches = sum(1 for a_t, b_t in zip(r_toks, c_toks) if a_t == b_t)
            tok_match_rate = pos_matches / denom if denom > 0 else 1.0
            matched_tokens_total += pos_matches
            total_tokens_denom += denom
        else:
            rw = r_text.split()
            cw = c_text.split()
            denom = max(len(rw), len(cw))
            pos_matches = sum(1 for a_w, b_w in zip(rw, cw) if a_w == b_w)
            prefix_match = 0
            for a_w, b_w in zip(rw, cw):
                if a_w == b_w:
                    prefix_match += 1
                else:
                    break
            tok_match_rate = (pos_matches / denom) if denom > 0 else (1.0 if exact_text else 0.0)
            matched_tokens_total += pos_matches
            total_tokens_denom += max(1, denom)

        prompt_delta_ppl: float | None = None
        prompt_kl: float | None = None
        prompt_kl_mode = "text_only"

        if r_lps and c_lps:
            r_ppl = compute_perplexity(r_lps)
            c_ppl = compute_perplexity(c_lps)
            prompt_delta_ppl = abs(c_ppl - r_ppl)
            delta_ppls.append(prompt_delta_ppl)
            all_ref_lps.extend(r_lps)
            all_cand_lps.extend(c_lps)

            # Evaluate KL on prefix-aligned positions (including the first diverging token,
            # where prefix context is still identical).
            min_len = min(len(r_lps), len(c_lps))
            align_end = min(min_len, prefix_match + 1) if (r_toks and c_toks) else min_len
            align_end = max(1, align_end)
            pos_kls: list[float] = []
            for idx in range(align_end):
                rt = r_tops[idx] if idx < len(r_tops) and isinstance(r_tops[idx], dict) else {}
                ct = c_tops[idx] if idx < len(c_tops) and isinstance(c_tops[idx], dict) else {}
                if len(rt) >= 2 and len(ct) >= 2:
                    pos_kls.append(compute_position_kl(rt, ct))
                    prompt_kl_mode = "top_k"
                else:
                    # Top-1 Bernoulli KL over {chosen_token, rest}
                    r_key = r_toks[idx] if idx < len(r_toks) else "__tok__"
                    c_key = c_toks[idx] if idx < len(c_toks) else "__tok__"
                    pos_kls.append(compute_position_kl({r_key: r_lps[idx]}, {c_key: c_lps[idx]}))
                    if prompt_kl_mode != "top_k":
                        prompt_kl_mode = "top_1"
            if pos_kls:
                prompt_kl = statistics.fmean(pos_kls)
                kl_values.extend(pos_kls)
                kl_modes_used.add(prompt_kl_mode)

        per_prompt.append({
            "id": pid,
            "domain": item["domain"],
            "exact_text_match": exact_text,
            "edit_similarity": round(sim, 6),
            "token_match_rate": round(tok_match_rate, 6),
            "ref_ppl": round(compute_perplexity(r_lps), 8) if r_lps else None,
            "cand_ppl": round(compute_perplexity(c_lps), 8) if c_lps else None,
            "abs_delta_ppl": round(prompt_delta_ppl, 8) if prompt_delta_ppl is not None else None,
            "mean_kl": round(prompt_kl, 8) if prompt_kl is not None else None,
            "kl_mode": prompt_kl_mode,
        })

    n_compared = len(per_prompt)
    exact_text_rate = (exact_text_hits / n_compared) if n_compared else 0.0
    exact_token_match_rate = (matched_tokens_total / total_tokens_denom) if total_tokens_denom else 0.0
    mean_sim = statistics.fmean(similarities) if similarities else 0.0

    has_logprobs = bool(delta_ppls and kl_values)
    mean_abs_delta_ppl = statistics.fmean(delta_ppls) if delta_ppls else None
    global_abs_delta_ppl = (
        abs(compute_perplexity(all_cand_lps) - compute_perplexity(all_ref_lps))
        if (all_ref_lps and all_cand_lps)
        else None
    )
    mean_kl = statistics.fmean(kl_values) if kl_values else None
    max_kl_obs = max(kl_values) if kl_values else None

    if has_logprobs:
        parity_mode = "top_k" if "top_k" in kl_modes_used else "top_1"
        assert mean_abs_delta_ppl is not None and mean_kl is not None
        passed = (
            not errors
            and n_compared == len(MULTI_DOMAIN_PROMPTS)
            and mean_abs_delta_ppl < max_delta_ppl
            and mean_kl < max_kl
        )
    else:
        parity_mode = "text_only_fallback"
        if require_logprobs:
            passed = False
            errors.append("logprobs unavailable on reference or candidate (--require-logprobs enabled)")
        else:
            passed = (
                not errors
                and n_compared == len(MULTI_DOMAIN_PROMPTS)
                and mean_sim >= min_text_similarity
                and exact_text_rate >= min_exact_match_rate
            )

    return {
        "check": "check1_greedy_ppl_kl",
        "passed": passed,
        "parity_mode": parity_mode,
        "prompts_compared": n_compared,
        "exact_text_matches": exact_text_hits,
        "exact_text_match_rate": round(exact_text_rate, 6),
        "exact_token_match_rate": round(exact_token_match_rate, 6),
        "mean_edit_similarity": round(mean_sim, 6),
        "mean_abs_delta_ppl": round(mean_abs_delta_ppl, 8) if mean_abs_delta_ppl is not None else None,
        "global_abs_delta_ppl": round(global_abs_delta_ppl, 8) if global_abs_delta_ppl is not None else None,
        "mean_kl": round(mean_kl, 8) if mean_kl is not None else None,
        "max_kl": round(max_kl_obs, 8) if max_kl_obs is not None else None,
        "thresholds": {
            "max_delta_ppl": max_delta_ppl,
            "max_kl": max_kl,
            "require_logprobs": require_logprobs,
            "min_text_similarity": min_text_similarity,
            "min_exact_match_rate": min_exact_match_rate,
        },
        "per_prompt": per_prompt,
        "errors": errors,
    }


def generate_random_passkey(rng: random.Random | None = None) -> str:
    """Generate a unique 8-digit numeric passkey (10000000..99999999)."""
    gen = rng if rng is not None else random.SystemRandom()
    return f"{gen.randint(10_000_000, 99_999_999):08d}"


def build_needle_prompt(
    target_tokens: int,
    depth: float,
    *,
    passkey: str,
    tokens_per_word: float = 1.32,
    overhead_tokens: int = 52,
    seed: int = 0,
) -> str:
    """Embed an 8-digit passkey at `depth` inside diverse non-repetitive prose."""
    header = (
        f"[ARCHIVE-SESSION-{seed:04d}-LEN-{target_tokens}-D{int(round(depth * 100)):02d}]\n"
        "You are reviewing a long multi-topic technical archive. One single security record "
        "embedded somewhere inside the archive contains an 8-digit verification passkey.\n\n"
    )
    needle = (
        f"\n[VERIFIED SECURITY RECORD] The unique 8-digit verification passkey for this archive "
        f"is {passkey}. Remember the exact 8-digit number {passkey}.\n\n"
    )
    footer = (
        "\nQuestion: What is the exact 8-digit verification passkey stated inside the archive above? "
        "Reply with ONLY the 8-digit number."
    )

    fixed_words = len(header.split()) + len(needle.split()) + len(footer.split())
    body_token_budget = max(64, target_tokens - overhead_tokens - int(round(fixed_words * tokens_per_word)))
    total_body_words = max(48, int(body_token_budget / max(0.3, tokens_per_word)))
    before_words = int(round(total_body_words * max(0.0, min(1.0, depth))))
    after_words = max(0, total_body_words - before_words)

    n_para = len(NEEDLE_HAYSTACK_PARAGRAPHS)
    # Deterministic per-probe permutation so different depths/lengths don't share identical prefixes
    perm = list(range(n_para))
    local_rng = random.Random(seed * 7919 + target_tokens * 31 + int(round(depth * 1000)))
    local_rng.shuffle(perm)

    def make_filler(word_target: int, start_entry: int) -> tuple[str, int]:
        if word_target <= 0:
            return "", start_entry
        chunks: list[str] = []
        w_cnt = 0
        entry_no = start_entry
        while w_cnt < word_target:
            p1 = NEEDLE_HAYSTACK_PARAGRAPHS[perm[entry_no % n_para]]
            p2 = NEEDLE_HAYSTACK_PARAGRAPHS[perm[(entry_no * 5 + 3) % n_para]]
            # Include unique sector/date/entry tags to keep every block distinct
            year = 1980 + ((entry_no * 7 + seed) % 45)
            sector = (entry_no * 13 + seed) % 97
            block = f"Log #{entry_no:05d} (Sector-{sector:02d}, {year}): {p1} {p2}\n"
            bw = len(block.split())
            if w_cnt + bw > word_target and chunks:
                rem = word_target - w_cnt
                if rem > 4:
                    chunks.append(" ".join(block.split()[:rem]) + ".\n")
                entry_no += 1
                break
            chunks.append(block)
            w_cnt += bw
            entry_no += 1
        return "".join(chunks), entry_no

    before_text, next_entry = make_filler(before_words, 1)
    after_text, _ = make_filler(after_words, next_entry)
    return header + before_text + needle + after_text + footer


def calibrate_tokenizer_ratio(
    *,
    base_url: str,
    api_key: str | None,
    model: str,
    thinking_mode: str,
    timeout: float,
    insecure: bool,
) -> tuple[float, int]:
    """2-probe non-streaming calibration using formatted needle blocks to estimate exact tokens_per_word."""
    short_p = build_needle_prompt(192, 0.5, passkey="12345678", tokens_per_word=1.32, overhead_tokens=52, seed=1)
    long_p = build_needle_prompt(768, 0.5, passkey="87654321", tokens_per_word=1.32, overhead_tokens=52, seed=2)
    w1, w2 = len(short_p.split()), len(long_p.split())

    def probe_tokens(text: str) -> int:
        payload: dict[str, Any] = {
            "model": model,
            "messages": [{"role": "user", "content": text}],
            "temperature": 0.0,
            "max_tokens": 1,
            "stream": False,
        }
        if thinking_mode == "off":
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        elif thinking_mode == "on":
            payload["chat_template_kwargs"] = {"enable_thinking": True}
        st, js, _raw = _http_json(
            base_url, "/v1/chat/completions", method="POST", payload=payload, api_key=api_key, timeout=timeout, insecure=insecure
        )
        if st == 200 and isinstance(js, dict) and isinstance(js.get("usage"), dict):
            pt = js["usage"].get("prompt_tokens")
            if isinstance(pt, int) and pt > 0:
                return pt
        return 0

    t1 = probe_tokens(short_p)
    t2 = probe_tokens(long_p)
    if t2 > t1 > 0 and (w2 - w1) > 20:
        tpw = max(0.5, min(3.0, (t2 - t1) / float(w2 - w1)))
        overhead = max(0, int(round(t1 - tpw * w1)))
        return tpw, overhead
    return 1.32, 52


def verify_passkey_in_reply(reply_text: str, passkey: str) -> bool:
    """Verify exact 8-digit passkey match (word/digit-boundary safe)."""
    return bool(re.search(rf"(?<!\d){re.escape(passkey)}(?!\d)", reply_text))


def run_check2_needle(
    *,
    base_url: str,
    api_key: str | None,
    model: str,
    server_max_len: int | None,
    lengths: list[int],
    depths: list[float],
    needle_max_tokens: int = 128,
    needle_thinking: str = "off",
    calibrate: bool = True,
    needle_seed: int | None = None,
    timeout: float = 300.0,
    insecure: bool = False,
) -> dict[str, Any]:
    """Run Long-Context Needle-in-a-Haystack across all (length, depth) combinations."""
    if calibrate:
        tpw, overhead = calibrate_tokenizer_ratio(
            base_url=base_url,
            api_key=api_key,
            model=model,
            thinking_mode=needle_thinking,
            timeout=min(60.0, timeout),
            insecure=insecure,
        )
        print(f"[INFO] Needle tokenizer calibration: tokens_per_word={tpw:.3f}, overhead_tokens={overhead}", flush=True)
    else:
        tpw, overhead = 1.32, 52

    rng = random.Random(needle_seed) if needle_seed is not None else None
    used_passkeys: set[str] = set()
    probes: list[dict[str, Any]] = []
    probe_idx = 0

    for target_len in lengths:
        eff_len = target_len
        if server_max_len is not None and eff_len + needle_max_tokens + 64 > server_max_len:
            eff_len = max(512, server_max_len - needle_max_tokens - 64)
            print(
                f"[WARN] Clamping needle length {target_len} -> {eff_len} "
                f"to fit server max_model_len={server_max_len}",
                file=sys.stderr,
            )

        for depth in depths:
            probe_idx += 1
            passkey = generate_random_passkey(rng)
            while passkey in used_passkeys:
                passkey = generate_random_passkey(rng)
            used_passkeys.add(passkey)

            prompt = build_needle_prompt(
                eff_len,
                depth,
                passkey=passkey,
                tokens_per_word=tpw,
                overhead_tokens=overhead,
                seed=probe_idx + (needle_seed or 0),
            )
            payload: dict[str, Any] = {
                "model": model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.0,
                "top_p": 1.0,
                "max_tokens": needle_max_tokens,
                "seed": 42,
                "stream": False,
            }
            if needle_thinking == "off":
                payload["chat_template_kwargs"] = {"enable_thinking": False}
            elif needle_thinking == "on":
                payload["chat_template_kwargs"] = {"enable_thinking": True}

            t0 = time.perf_counter()
            st, resp_json, raw = _http_json(
                base_url,
                "/v1/chat/completions",
                method="POST",
                payload=payload,
                api_key=api_key,
                timeout=timeout,
                insecure=insecure,
            )
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            if st != 200 or not isinstance(resp_json, dict):
                probes.append({
                    "target_len": target_len,
                    "depth_pct": round(depth * 100.0, 1),
                    "passkey": passkey,
                    "prompt_tokens": 0,
                    "passed": False,
                    "http_status": st,
                    "elapsed_ms": elapsed_ms,
                    "error": f"HTTP {st}: {raw[:200]}",
                })
                print(
                    f"[NEEDLE len={target_len:>6d} depth={depth * 100:4.0f}%] FAIL (HTTP {st}) {elapsed_ms:.1f}ms",
                    flush=True,
                )
                continue

            reply = extract_choice_text(resp_json)
            ok = verify_passkey_in_reply(reply, passkey)
            usage = resp_json.get("usage") if isinstance(resp_json.get("usage"), dict) else {}
            pt = int(usage.get("prompt_tokens") or 0)
            probes.append({
                "target_len": target_len,
                "depth_pct": round(depth * 100.0, 1),
                "passkey": passkey,
                "prompt_tokens": pt,
                "passed": ok,
                "http_status": 200,
                "elapsed_ms": elapsed_ms,
                "reply_preview": reply.replace("\n", " ")[:120],
            })
            print(
                f"[NEEDLE len={target_len:>6d} depth={depth * 100:4.0f}%] "
                f"{'PASS' if ok else 'FAIL'} prompt_tok={pt} passkey={passkey} latency={elapsed_ms:.1f}ms",
                flush=True,
            )

    passed_cnt = sum(1 for p in probes if p["passed"])
    total_cnt = len(probes)
    rate = (passed_cnt / total_cnt) if total_cnt else 0.0
    return {
        "check": "check2_needle_in_a_haystack",
        "passed": total_cnt > 0 and passed_cnt == total_cnt,
        "passed_count": passed_cnt,
        "total_count": total_cnt,
        "pass_rate": round(rate, 6),
        "lengths": lengths,
        "depths_pct": [round(d * 100.0, 1) for d in depths],
        "probes": probes,
    }


def render_gate_markdown(report: dict[str, Any]) -> str:
    mode = report.get("mode", "verify")
    overall = report.get("passed", False)
    verdict = "PASS" if overall else "FAIL"
    lines: list[str] = [
        f"## G1 Quality Gate Report (`mode={mode}`, model=`{report.get('model', '')}`) — **[{verdict}]**",
        "",
    ]

    c1_cmp = report.get("check1_comparison")
    c1_cap = report.get("check1_capture")
    if isinstance(c1_cmp, dict):
        c1_tag = "PASS" if c1_cmp["passed"] else "FAIL"
        dppl = c1_cmp["mean_abs_delta_ppl"]
        mkl = c1_cmp["mean_kl"]
        lines.extend([
            f"### Check 1: Multi-Domain Greedy + Logprob Parity (`{c1_cmp['parity_mode']}`) — **[{c1_tag}]**",
            "",
            f"- Exact Text Match: `{c1_cmp['exact_text_matches']}/{c1_cmp['prompts_compared']}` (`{c1_cmp['exact_text_match_rate'] * 100:.1f}%`)",
            f"- Exact Token Match Rate: `{c1_cmp['exact_token_match_rate'] * 100:.2f}%` | Mean Edit Similarity: `{c1_cmp['mean_edit_similarity']:.6f}`",
            f"- Mean `|ΔPPL|`: `{f'{dppl:.6f}' if dppl is not None else 'n/a'}` (gate `< {c1_cmp['thresholds']['max_delta_ppl']}`)",
            f"- Mean `KL`: `{f'{mkl:.6f}' if mkl is not None else 'n/a'}` (gate `< {c1_cmp['thresholds']['max_kl']}`)",
            "",
            "| Prompt ID | Domain | Exact | Sim | Tok Match | Ref PPL | Cand PPL | `|ΔPPL|` | Mean KL | Mode |",
            "|---|---|:---:|---:|---:|---:|---:|---:|---:|:---:|",
        ])
        for row in c1_cmp.get("per_prompt", []):
            r_ppl = f"{row['ref_ppl']:.5f}" if row["ref_ppl"] is not None else "n/a"
            c_ppl = f"{row['cand_ppl']:.5f}" if row["cand_ppl"] is not None else "n/a"
            d_ppl = f"{row['abs_delta_ppl']:.6f}" if row["abs_delta_ppl"] is not None else "n/a"
            kl_s = f"{row['mean_kl']:.6f}" if row["mean_kl"] is not None else "n/a"
            lines.append(
                f"| `{row['id']}` | {row['domain']} | {'YES' if row['exact_text_match'] else 'NO'} "
                f"| {row['edit_similarity']:.4f} | {row['token_match_rate'] * 100:.1f}% "
                f"| {r_ppl} | {c_ppl} | {d_ppl} | {kl_s} | `{row['kl_mode']}` |"
            )
        if c1_cmp.get("errors"):
            lines.append("")
            for err in c1_cmp["errors"]:
                lines.append(f"- ERROR: `{err}`")
        lines.append("")
    elif isinstance(c1_cap, dict):
        lines.extend([
            f"### Check 1: Baseline Reference Snapshot (`logprobs_mode={c1_cap['logprobs_mode']}`)",
            "",
            "| Prompt ID | Domain | OK | Logprobs Mode | Tokens | PPL | Latency (ms) |",
            "|---|---|:---:|:---:|---:|---:|---:|",
        ])
        for e in c1_cap.get("entries", []):
            ppl_s = f"{e['ppl']:.5f}" if e.get("ppl") is not None else "n/a"
            tok_n = len(e.get("tokens") or []) or (e.get("completion_tokens") or 0)
            lines.append(
                f"| `{e['id']}` | {e['domain']} | {'OK' if e.get('ok') else 'ERR'} "
                f"| `{e.get('logprobs_mode', 'none')}` | {tok_n} | {ppl_s} | {e.get('elapsed_ms', 0):.1f} |"
            )
        lines.append("")

    c2 = report.get("check2_needle")
    if isinstance(c2, dict):
        c2_tag = "PASS" if c2["passed"] else "FAIL"
        lines.extend([
            f"### Check 2: Long-Context Needle-in-a-Haystack (`{c2['passed_count']}/{c2['total_count']} = {c2['pass_rate'] * 100:.1f}%`) — **[{c2_tag}]**",
            "",
            "| Target Len | Depth | Prompt Tok | Passkey | Latency (ms) | Result |",
            "|---:|---:|---:|:---:|---:|:---:|",
        ])
        for p in c2.get("probes", []):
            res_str = "PASS" if p["passed"] else f"FAIL ({p.get('error') or 'mismatch'})"
            lines.append(
                f"| {p['target_len']} | {p['depth_pct']:.0f}% | {p.get('prompt_tokens', 0)} "
                f"| `{p['passkey']}` | {p.get('elapsed_ms', 0):.1f} | {res_str} |"
            )
        lines.append("")

    lines.append(f"**Overall G1 Verdict**: `{verdict}`")
    return "\n".join(lines)


def run_self_test() -> int:
    """Offline self-test verifying PPL, top-K KL, top-1/text-only fallbacks, and Needle builder."""
    failures: list[str] = []

    def check(cond: bool, msg: str) -> None:
        if not cond:
            failures.append(msg)

    # 1. Parsing helpers
    check(parse_lengths_csv("8192,32K,65536,128K") == [8192, 32768, 65536, 131072], "length parser failed")
    check(parse_depths_csv("10%,50%,90%") == [0.1, 0.5, 0.9], "percent depth parser failed")
    check(parse_depths_csv("0.1,0.5,0.9") == [0.1, 0.5, 0.9], "float depth parser failed")

    # 2. PPL & top-K KL math (identical -> 0, shifted -> > 0.001)
    ref_top = {"A": -0.05, "B": -3.2, "C": -5.0}
    near_top = {"A": -0.0501, "B": -3.199, "C": -5.001}
    bad_top = {"A": -0.40, "B": -1.3, "C": -3.5}
    kl_zero = compute_position_kl(ref_top, ref_top)
    kl_near = compute_position_kl(ref_top, near_top)
    kl_bad = compute_position_kl(ref_top, bad_top)
    check(kl_zero < 1e-12, f"identical KL should be ~0, got {kl_zero}")
    check(kl_near < 0.001, f"near-identical KL should pass <0.001, got {kl_near}")
    check(kl_bad > 0.05, f"shifted KL should fail >0.05, got {kl_bad}")

    # 3. Check 1 comparator: PASS (top-K), FAIL (shifted), PASS (text-only fallback), FAIL (--require-logprobs)
    ref_entries = []
    good_entries = []
    bad_entries = []
    nolp_entries = []
    for item in MULTI_DOMAIN_PROMPTS:
        pid = item["id"]
        ref_entries.append({
            "id": pid, "domain": item["domain"], "ok": True, "text": f"out-{pid}",
            "tokens": ["out", "-", pid], "token_logprobs": [-0.05, -0.02, -0.03],
            "top_logprobs": [ref_top, ref_top, ref_top], "logprobs_mode": "top_k",
        })
        good_entries.append({
            "id": pid, "domain": item["domain"], "ok": True, "text": f"out-{pid}",
            "tokens": ["out", "-", pid], "token_logprobs": [-0.0501, -0.0201, -0.0301],
            "top_logprobs": [near_top, near_top, near_top], "logprobs_mode": "top_k",
        })
        bad_entries.append({
            "id": pid, "domain": item["domain"], "ok": True, "text": f"out-{pid}",
            "tokens": ["out", "-", pid], "token_logprobs": [-0.40, -0.35, -0.30],
            "top_logprobs": [bad_top, bad_top, bad_top], "logprobs_mode": "top_k",
        })
        nolp_entries.append({
            "id": pid, "domain": item["domain"], "ok": True, "text": f"out-{pid}",
            "tokens": [], "token_logprobs": [], "top_logprobs": [], "logprobs_mode": "none",
        })

    ref_c1 = {"entries": ref_entries, "errors": []}
    r_good = compare_check1_against_ref(ref_c1, {"entries": good_entries, "errors": []})
    r_bad = compare_check1_against_ref(ref_c1, {"entries": bad_entries, "errors": []})
    r_text = compare_check1_against_ref(ref_c1, {"entries": nolp_entries, "errors": []}, require_logprobs=False)
    r_req = compare_check1_against_ref(ref_c1, {"entries": nolp_entries, "errors": []}, require_logprobs=True)
    check(r_good["passed"] is True and r_good["parity_mode"] == "top_k", "top-K PASS failed")
    check(r_bad["passed"] is False, "shifted PPL/KL should FAIL")
    check(r_text["passed"] is True and r_text["parity_mode"] == "text_only_fallback", "text-only fallback PASS failed")
    check(r_req["passed"] is False, "--require-logprobs should FAIL when logprobs omitted")

    # 4. Needle prompt builder & boundary-safe 8-digit passkey verifier
    pk = generate_random_passkey(random.Random(123))
    check(len(pk) == 8 and pk.isdigit(), f"invalid 8-digit passkey: {pk}")
    nprompt = build_needle_prompt(8192, 0.5, passkey=pk, seed=1)
    check(pk in nprompt and len(nprompt) > 20000, "needle prompt builder sanity check failed")
    check(verify_passkey_in_reply(f"The passkey is {pk}.", pk), "valid passkey rejected")
    check(not verify_passkey_in_reply(f"1{pk}9", pk), "embedded superstring falsely matched")

    # 5. Markdown rendering sanity
    sample_report = {
        "mode": "verify",
        "model": "qwen4-test",
        "passed": True,
        "check1_comparison": r_good,
        "check2_needle": {
            "passed": True, "passed_count": 1, "total_count": 1, "pass_rate": 1.0,
            "probes": [{"target_len": 8192, "depth_pct": 50.0, "prompt_tokens": 8100, "passkey": pk, "elapsed_ms": 420.0, "passed": True}],
        },
    }
    md = render_gate_markdown(sample_report)
    check("**[PASS]**" in md and "Check 1:" in md and "Check 2:" in md, "markdown gate report missing sections")

    if failures:
        for f in failures:
            print(f"[SELF-TEST FAIL] {f}", file=sys.stderr)
        return 1
    print("[SELF-TEST PASS] gate_quality_needle_ppl.py: PPL/KL, fallbacks, 8 prompts, Needle, Markdown OK.")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="G1 Quality Gate: Multi-Domain Greedy/PPL/KL Parity & Long-Context Needle-in-a-Haystack."
    )
    p.add_argument(
        "--mode",
        choices=("snapshot", "verify"),
        default="verify",
        help="`snapshot`: capture Check 1 reference on baseline (beta11). `verify`: validate candidate vs --ref + run Needle.",
    )
    p.add_argument("--url", default="http://127.0.0.1:8000", help="OpenAI-compatible server base URL.")
    p.add_argument("--api-key", default=None, help="Bearer token (falls back to $VLLM_API_KEY).")
    p.add_argument("--model", default=None, help="Model ID (auto-discovered from /v1/models if omitted).")
    p.add_argument("--ref", type=Path, default=None, help="Baseline snapshot JSON path (required in --mode verify).")
    p.add_argument("--json-out", type=Path, default=None, help="Write structured JSON snapshot/report to path.")
    p.add_argument("--max-tokens", type=int, default=64, help="Check 1 max_tokens (default: 64).")
    p.add_argument("--top-logprobs", type=int, default=5, help="Check 1 top_logprobs (default: 5).")
    p.add_argument(
        "--thinking",
        choices=("default", "on", "off"),
        default="default",
        help="Check 1 chat_template_kwargs.enable_thinking mode (default: default).",
    )
    p.add_argument("--max-delta-ppl", type=float, default=0.001, help="G1 threshold for mean |ΔPPL| (default: 0.001).")
    p.add_argument("--max-kl", type=float, default=0.001, help="G1 threshold for mean forward KL (default: 0.001).")
    p.add_argument(
        "--require-logprobs",
        action="store_true",
        help="Fail Check 1 if server omits logprobs instead of falling back to greedy text parity.",
    )
    p.add_argument(
        "--needle-lengths",
        default=",".join(str(x) for x in DEFAULT_NEEDLE_LENGTHS),
        help="Comma-separated Check 2 Needle token lengths (default: 8192,32768,65536,131072).",
    )
    p.add_argument(
        "--needle-depths",
        default="10%,50%,90%",
        help="Comma-separated Needle depths as percentages or fractions (default: 10%%,50%%,90%%).",
    )
    p.add_argument("--needle-max-tokens", type=int, default=128, help="Check 2 max_tokens (default: 128).")
    p.add_argument(
        "--needle-thinking",
        choices=("off", "on", "default"),
        default="off",
        help="Check 2 chat_template_kwargs.enable_thinking mode (default: off for crisp passkey extraction).",
    )
    p.add_argument("--needle-seed", type=int, default=None, help="Optional fixed RNG seed for Needle passkeys.")
    p.add_argument("--run-needle", action="store_true", help="Also run Check 2 Needle during --mode snapshot.")
    p.add_argument("--skip-needle", action="store_true", help="Skip Check 2 Needle during --mode verify.")
    p.add_argument("--skip-check1", action="store_true", help="Skip Check 1 (run Needle only during --mode verify).")
    p.add_argument("--no-calibrate", dest="calibrate", action="store_false", default=True, help="Skip Needle tokenizer calibration.")
    p.add_argument("--timeout", type=float, default=300.0, help="Per-request HTTP timeout in seconds (default: 300).")
    p.add_argument("--insecure", action="store_true", help="Skip TLS certificate verification for https:// endpoints.")
    p.add_argument("--self-test", action="store_true", help="Run offline self-test and exit.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        return run_self_test()

    api_key = args.api_key or os.environ.get("VLLM_API_KEY") or None
    if args.mode == "verify" and not args.skip_check1 and args.ref is None:
        print("ERROR: --mode verify requires --ref <ref.json> (or pass --skip-check1)", file=sys.stderr)
        return 2

    model_id = args.model
    server_max_len: int | None = None
    if not model_id:
        model_id, server_max_len = discover_model_id(
            args.url, api_key, timeout=min(30.0, args.timeout), insecure=args.insecure
        )
        print(f"[INFO] Auto-discovered model: {model_id} (max_model_len={server_max_len})", flush=True)

    report: dict[str, Any] = {
        "schema": "sm75-rt-g1-quality-v1",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "mode": args.mode,
        "url": args.url,
        "model": model_id,
    }

    overall_passed = True

    if args.mode == "snapshot":
        c1_cap = run_check1_capture(
            base_url=args.url,
            api_key=api_key,
            model=model_id,
            max_tokens=args.max_tokens,
            top_logprobs=args.top_logprobs,
            thinking_mode=args.thinking,
            timeout=args.timeout,
            insecure=args.insecure,
        )
        report["check1_capture"] = c1_cap
        if c1_cap["ok_count"] != c1_cap["prompt_count"]:
            overall_passed = False

        if args.run_needle:
            c2 = run_check2_needle(
                base_url=args.url,
                api_key=api_key,
                model=model_id,
                server_max_len=server_max_len,
                lengths=parse_lengths_csv(args.needle_lengths),
                depths=parse_depths_csv(args.needle_depths),
                needle_max_tokens=args.needle_max_tokens,
                needle_thinking=args.needle_thinking,
                calibrate=args.calibrate,
                needle_seed=args.needle_seed,
                timeout=args.timeout,
                insecure=args.insecure,
            )
            report["check2_needle"] = c2
            if not c2["passed"]:
                overall_passed = False
    else:
        if not args.skip_check1:
            assert args.ref is not None
            ref_doc = json.loads(args.ref.read_text(encoding="utf-8"))
            ref_c1 = ref_doc.get("check1_capture") if isinstance(ref_doc, dict) else None
            if not isinstance(ref_c1, dict):
                print(f"ERROR: invalid reference snapshot (missing 'check1_capture'): {args.ref}", file=sys.stderr)
                return 2
            cand_c1 = run_check1_capture(
                base_url=args.url,
                api_key=api_key,
                model=model_id,
                max_tokens=args.max_tokens,
                top_logprobs=args.top_logprobs,
                thinking_mode=args.thinking,
                timeout=args.timeout,
                insecure=args.insecure,
            )
            comp = compare_check1_against_ref(
                ref_c1,
                cand_c1,
                max_delta_ppl=args.max_delta_ppl,
                max_kl=args.max_kl,
                require_logprobs=args.require_logprobs,
            )
            report["ref_path"] = str(args.ref)
            report["check1_capture"] = cand_c1
            report["check1_comparison"] = comp
            if not comp["passed"]:
                overall_passed = False

        if not args.skip_needle:
            c2 = run_check2_needle(
                base_url=args.url,
                api_key=api_key,
                model=model_id,
                server_max_len=server_max_len,
                lengths=parse_lengths_csv(args.needle_lengths),
                depths=parse_depths_csv(args.needle_depths),
                needle_max_tokens=args.needle_max_tokens,
                needle_thinking=args.needle_thinking,
                calibrate=args.calibrate,
                needle_seed=args.needle_seed,
                timeout=args.timeout,
                insecure=args.insecure,
            )
            report["check2_needle"] = c2
            if not c2["passed"]:
                overall_passed = False

    report["passed"] = overall_passed

    print()
    print(render_gate_markdown(report))

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
        print(f"\n[INFO] Wrote JSON report to {args.json_out}")

    return 0 if overall_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
