#!/usr/bin/env python3
"""VLLM-SM75-RT Automated Tier 2 Lossless Quality & Dual-Engine A/B Gate Harness.

Pure Python 3 stdlib CLI harness (zero third-party dependencies: no numpy, no PIL,
no requests) comparing a baseline OpenAI-compatible engine (e.g. vLLM) against a
candidate engine (e.g. sm75-rt) across seven Tier 2 lossless release gates:

  1. `greedy-50`        - 50 deterministic prompts (temperature=0, max_tokens=64):
                          exact match rate & normalized edit similarity.
  2. `ppl-kl`           - Perplexity & forward KL divergence from logprobs
                          (gate: |delta_PPL| < 0.001, KL < 0.001).
  3. `needle`           - Long-context Needle-in-a-Haystack passkey probe
                          (1K / 32K / 128K / 512K / 1M, gate: 100%).
  4. `vision-8img`      - 8-image synthetic multimodal payload (valid RGB PNGs
                          generated purely via stdlib zlib+struct) to
                          /v1/chat/completions verifying HTTP 200 + zero crash.
  5. `benchlocal-ab`    - Compares two BenchLocal JSON reports with matching
                          fixtureId: deterministic suites delta == 0,
                          HermesAgent-20 >= baseline.
  6. `metrics-contract` - Scrapes /metrics and /monitor/spec_decode (sending
                          `x-api-key-hash: sha256(api_key)`), verifying all
                          required Ultra `vllm:*` series and spec JSON schema.
  7. `p8-idle`          - Queries `nvidia-smi` after idle window verifying all
                          GPUs drop to P8 (<= 15 W).

Supports `--self-test` for completely offline verification of all calculators,
parsers, PNG generation, BenchLocal A/B comparison, and header/schema validators.
"""
from __future__ import annotations

import argparse
import base64
import difflib
import hashlib
import json
import math
import os
import re
import statistics
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zlib
from pathlib import Path
from typing import Any

ALL_GATES = (
    "greedy-50",
    "ppl-kl",
    "needle",
    "vision-8img",
    "benchlocal-ab",
    "metrics-contract",
    "p8-idle",
)

# Exact Prometheus series required by Ultra Console (`telemetry.mjs` / `dashboard.html`
# / `pstate-supervisor.sh`) and rendered by `sm75-core/src/metrics.rs`.
REQUIRED_ULTRA_METRICS = (
    "vllm:num_requests_running",
    "vllm:num_requests_waiting",
    "vllm:kv_cache_usage_perc",
    "vllm:prompt_tokens_total",
    "vllm:generation_tokens_total",
    "vllm:prefix_cache_queries_total",
    "vllm:prefix_cache_hits_total",
    "vllm:num_preemptions_total",
    "vllm:request_success_total",
    "vllm:spec_decode_num_drafts_total",
    "vllm:spec_decode_num_draft_tokens_total",
    "vllm:spec_decode_num_accepted_tokens_total",
    "vllm:time_to_first_token_seconds_sum",
    "vllm:time_to_first_token_seconds_count",
    "vllm:inter_token_latency_seconds_sum",
    "vllm:inter_token_latency_seconds_count",
    "vllm:e2e_request_latency_seconds_sum",
    "vllm:e2e_request_latency_seconds_count",
    "vllm:request_queue_time_seconds_sum",
    "vllm:request_queue_time_seconds_count",
    "vllm:request_prefill_time_seconds_sum",
    "vllm:request_prefill_time_seconds_count",
    "vllm:request_decode_time_seconds_sum",
    "vllm:request_decode_time_seconds_count",
    "vllm:cpu_kv_offload_saved_bytes_total",
    "vllm:cpu_kv_offload_restored_bytes_total",
)

# 50 deterministic prompts spanning math, logic, code, JSON, SQL, regex, and CN/EN.
GREEDY_50_PROMPTS: tuple[str, ...] = (
    "Compute 137 * 29 and reply with only the integer.",
    "Compute (2^10 - 24) / 25 and reply with only the integer.",
    "What is the 12th Fibonacci number (with F(1)=1, F(2)=1)? Reply with only the integer.",
    "Solve 3x + 7 = 52 for x. Reply with only the number.",
    "What is the greatest common divisor of 462 and 1071? Reply with only the integer.",
    "Convert decimal 255 to uppercase hexadecimal without 0x prefix.",
    "Convert binary 11010110 to decimal. Reply with only the integer.",
    "List the prime numbers between 20 and 40 separated by single commas.",
    "What is the derivative of f(x) = 3x^4 - 2x^2 + 5x - 7?",
    "Simplify the fraction 84/126 to lowest terms.",
    "Write a single-line Python function `is_palindrome(s)` that returns True if s is a palindrome.",
    "Write a Rust expression that sums all even integers from 1 to 100 inclusive.",
    "What is the time complexity of binary search on a sorted array of n elements?",
    "Fix the bug in this Python snippet: `def avg(xs): return sum(xs) / len(xs) if xs else 0` — is there a bug? Answer Yes or No and explain in one sentence.",
    "Write a SQL query selecting `user_id` and count of orders from table `orders` grouped by `user_id` having count > 5.",
    "Write a POSIX regular expression matching an IPv4 dotted-quad format loosely (four 1-to-3 digit groups).",
    "Return valid minified JSON with keys `name` ('sm75-rt'), `arch` ('sm_75'), and `zero_spill` (true).",
    "Extract all email addresses from: 'Contact ops@example.org or dev.team@sub.domain.net today.' as a JSON array.",
    "Sort these words alphabetically, comma-separated: zebra, apple, mango, apricot, banana.",
    "Reverse the string 'TuringSM75' exactly.",
    "In IEEE 754 float16 (binary16), how many exponent bits and significand (mantissa) bits are there?",
    "Explain the difference between TCP and UDP in two concise sentences.",
    "What HTTP status code indicates 'Too Many Requests'?",
    "What Linux command displays shared library dependencies of an ELF binary?",
    "In Git, what command creates and switches to a new branch named `feat/rt`?",
    "Translate into English: '量化模型在保持零精度损失的同时显著降低了显存占用。'",
    "将下面句子翻译成简洁的中文：'Zero local memory spill guarantees deterministic register-file execution on Turing GPUs.'",
    "用一句话解释什么是注意力机制中的 KV Cache。",
    "计算 1 到 50 所有正整数的和，只输出整数结果。",
    "列出中国四大发明，用顿号分隔。",
    "If all bloops are razzies and all razzies are lazzies, are all bloops definitely lazzies? Answer Yes or No.",
    "A train leaves at 09:15 and arrives at 11:40 on the same day. How many minutes was the trip? Reply with only the integer.",
    "What is the capital city of Japan?",
    "What chemical element has atomic number 26 and symbol Fe?",
    "Which planet in our solar system has the largest diameter?",
    "In what year did the Apollo 11 Moon landing take place? Reply with only the year.",
    "Name the three primary colors in additive RGB light mixing.",
    "How many bytes are in 4 KiB? Reply with only the integer.",
    "What is the SHA-256 digest length in hexadecimal characters? Reply with only the integer.",
    "In Prometheus exposition format, what are the two main metric types for instantaneous vs monotonic values?",
    "Write a minimal Dockerfile `HEALTHCHECK` instruction probing `http://127.0.0.1:8000/health`.",
    "Given a JSON object `{\"a\": 1, \"b\": [2, 3]}`, what is the value of `b[1]`?",
    "What does `O(1)` amortized lookup time mean for a hash table? Answer in one sentence.",
    "Given an array `[4, 1, 7, 1, 9]`, what are its median and arithmetic mean?",
    "Write a C function prototype `int32_t add_i32(int32_t a, int32_t b);`.",
    "State De Morgan's first law for boolean variables A and B.",
    "What is the value of `sum(range(1, 11))` in Python? Reply with only the integer.",
    "How many bits are in a single NVFP4 (E2M1) element excluding shared block scales?",
    "In Mixture-of-Experts routing, if top_k changes from 8 to 4, what happens to the raw sum of selected routing weights before renormalization?",
    "Respond with the exact token `OK_TIER2_GREEDY_50` and nothing else.",
)

# Calibration passages for `ppl-kl` logprob parity gate.
PPL_CALIBRATION_PASSAGES: tuple[str, ...] = (
    "NVIDIA Turing SM75 GPUs feature 64 KiB of configurable shared memory per streaming multiprocessor and tensor cores supporting FP16 matrix multiply-accumulate operations.",
    "In a pure-Rust inference runtime, eliminating Python interpreter overhead and dynamic allocator fragmentation reduces tail inter-token latency while preserving exact numerical parity.",
    "def merge_sorted(a: list[int], b: list[int]) -> list[int]:\n    out = []\n    i = j = 0\n    while i < len(a) and j < len(b):\n        if a[i] <= b[j]:\n            out.append(a[i]); i += 1\n        else:\n            out.append(b[j]); j += 1\n    return out + a[i:] + b[j:]\n",
    "Speculative decoding verifies K draft tokens in parallel during a single target forward pass, guaranteeing lossless output distributions under rejection sampling.",
    "混合专家模型在推理时仅激活每个 token 对应的前 K 个专家，当改变活跃专家数时必须通过 token 级范数校准保持输出激活方差稳定。",
    "SELECT model_name, AVG(ttft_ms) AS avg_ttft, PERCENTILE_CONT(0.99) WITHIN GROUP (ORDER BY tpot_ms) AS p99_tpot FROM inference_logs GROUP BY model_name;",
    "Let X be a discrete random variable with probability mass function P(x). The Kullback-Leibler divergence from Q to P measures the expected excess surprisal in nats.",
    "Container images built from minimal CUDA runtime bases without PyTorch or Python runtimes shrink deployment artifacts from over 20 GB down to roughly 1 GB.",
)

PROM_METRIC_LINE_RE = re.compile(
    r"^(?P<name>[a-zA-Z_:][a-zA-Z0-9_:]*)"
    r"(?:\{(?P<labels>[^}]*)\})?"
    r"\s+(?P<value>[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?|NaN|[+-]?Inf)"
    r"(?:\s+(?P<ts>\d+))?$"
)


# ---------------------------------------------------------------------------
# Auth & HTTP Helpers (Pure Stdlib)
# ---------------------------------------------------------------------------
def compute_api_key_hash(api_key: str) -> str:
    """Compute lowercase hex SHA-256(api_key) matching Ultra & sm75-server."""
    return hashlib.sha256(api_key.encode("utf-8")).hexdigest()


def build_bearer_headers(api_key: str | None) -> dict[str, str]:
    if not api_key:
        return {}
    return {"Authorization": f"Bearer {api_key}"}


def build_spec_monitor_headers(api_key: str | None) -> dict[str, str]:
    if not api_key:
        return {}
    return {"x-api-key-hash": compute_api_key_hash(api_key)}


def _http_request(
    url: str,
    *,
    method: str = "GET",
    json_payload: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 120.0,
) -> tuple[int, str]:
    req_headers = {"Accept": "*/*"}
    if headers:
        req_headers.update(headers)
    data: bytes | None = None
    if json_payload is not None:
        data = json.dumps(json_payload, ensure_ascii=False).encode("utf-8")
        req_headers.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", errors="replace")
            return resp.status, body
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace") if exc.fp else ""
        return exc.code, body


def _http_json(
    url: str,
    *,
    method: str = "GET",
    json_payload: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 120.0,
) -> tuple[int, Any, str]:
    status, body = _http_request(
        url, method=method, json_payload=json_payload, headers=headers, timeout=timeout
    )
    try:
        parsed = json.loads(body) if body.strip() else None
    except json.JSONDecodeError:
        parsed = None
    return status, parsed, body


def discover_model_id(base_url: str, api_key: str | None, timeout: float = 15.0) -> str:
    url = base_url.rstrip("/") + "/v1/models"
    status, data, raw = _http_json(url, headers=build_bearer_headers(api_key), timeout=timeout)
    if status != 200 or not isinstance(data, dict):
        raise RuntimeError(f"GET {url} failed (HTTP {status}): {raw[:200]}")
    items = data.get("data") or []
    if not items or not isinstance(items[0], dict) or not items[0].get("id"):
        raise RuntimeError(f"GET {url} returned no models: {raw[:200]}")
    return str(items[0]["id"])


# ---------------------------------------------------------------------------
# Gate 1: Greedy-50 Exact Match & Edit Similarity
# ---------------------------------------------------------------------------
def levenshtein_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def normalized_edit_similarity(a: str, b: str) -> float:
    if a == b:
        return 1.0
    max_len = max(len(a), len(b))
    if max_len == 0:
        return 1.0
    if max_len <= 512:
        dist = levenshtein_distance(a, b)
        return max(0.0, 1.0 - dist / max_len)
    return difflib.SequenceMatcher(None, a, b).ratio()


def _extract_chat_text(resp_json: dict[str, Any]) -> str:
    choices = resp_json.get("choices") or []
    if not choices:
        return ""
    msg = choices[0].get("message") or {}
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content") or ""
    if content:
        return str(content)
    return str(reasoning)


def run_greedy_50(
    baseline_url: str,
    candidate_url: str,
    baseline_model: str,
    candidate_model: str,
    baseline_key: str | None,
    candidate_key: str | None,
    *,
    max_tokens: int = 64,
    min_exact_match: float = 0.90,
    min_similarity: float = 0.98,
    timeout: float = 120.0,
) -> dict[str, Any]:
    assert len(GREEDY_50_PROMPTS) == 50
    exact_matches = 0
    similarities: list[float] = []
    diffs: list[dict[str, Any]] = []
    errors: list[str] = []

    b_endpoint = baseline_url.rstrip("/") + "/v1/chat/completions"
    c_endpoint = candidate_url.rstrip("/") + "/v1/chat/completions"
    b_hdrs = build_bearer_headers(baseline_key)
    c_hdrs = build_bearer_headers(candidate_key)

    for idx, prompt in enumerate(GREEDY_50_PROMPTS):
        base_body = {
            "model": baseline_model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "top_p": 1.0,
            "max_tokens": max_tokens,
            "seed": 42,
            "stream": False,
        }
        cand_body = dict(base_body, model=candidate_model)

        b_st, b_json, b_raw = _http_json(
            b_endpoint, method="POST", json_payload=base_body, headers=b_hdrs, timeout=timeout
        )
        c_st, c_json, c_raw = _http_json(
            c_endpoint, method="POST", json_payload=cand_body, headers=c_hdrs, timeout=timeout
        )
        if b_st != 200 or not isinstance(b_json, dict):
            errors.append(f"prompt[{idx}] baseline HTTP {b_st}: {b_raw[:160]}")
            similarities.append(0.0)
            continue
        if c_st != 200 or not isinstance(c_json, dict):
            errors.append(f"prompt[{idx}] candidate HTTP {c_st}: {c_raw[:160]}")
            similarities.append(0.0)
            continue

        b_text = _extract_chat_text(b_json)
        c_text = _extract_chat_text(c_json)
        sim = normalized_edit_similarity(b_text, c_text)
        similarities.append(sim)
        if b_text == c_text:
            exact_matches += 1
        else:
            diffs.append({
                "index": idx,
                "prompt": prompt[:80],
                "similarity": round(sim, 6),
                "baseline": b_text[:160],
                "candidate": c_text[:160],
            })

    exact_rate = exact_matches / len(GREEDY_50_PROMPTS)
    mean_sim = statistics.fmean(similarities) if similarities else 0.0
    min_sim = min(similarities) if similarities else 0.0
    passed = (not errors) and (exact_rate >= min_exact_match) and (mean_sim >= min_similarity)
    return {
        "gate": "greedy-50",
        "passed": passed,
        "prompts": len(GREEDY_50_PROMPTS),
        "exact_matches": exact_matches,
        "exact_match_rate": round(exact_rate, 6),
        "mean_edit_similarity": round(mean_sim, 6),
        "min_edit_similarity": round(min_sim, 6),
        "thresholds": {
            "min_exact_match": min_exact_match,
            "min_similarity": min_similarity,
        },
        "mismatches": diffs[:15],
        "errors": errors[:15],
    }


# ---------------------------------------------------------------------------
# Gate 2: Perplexity & Forward KL Divergence (|delta_PPL| < 0.001, KL < 0.001)
# ---------------------------------------------------------------------------
def compute_perplexity(token_logprobs: list[float], floor_logprob: float = -100.0) -> float:
    """Compute perplexity exp(-mean(log p_i)) from natural-log token probabilities."""
    if not token_logprobs:
        raise ValueError("token_logprobs must not be empty")
    clamped = [max(floor_logprob, min(0.0, float(lp))) for lp in token_logprobs]
    neg_mean_lp = -statistics.fmean(clamped)
    return math.exp(min(neg_mean_lp, 700.0))


def compute_position_forward_kl(
    base_top: dict[str, float],
    cand_top: dict[str, float],
    floor_logprob: float = -30.0,
) -> float:
    """Compute non-negative forward KL(P_base || P_cand) in nats from top-k logprobs."""
    if not base_top:
        return 0.0
    tokens = sorted(set(base_top.keys()) | set(cand_top.keys()))

    b_probs: dict[str, float] = {}
    c_probs: dict[str, float] = {}
    cand_min_p = min((math.exp(max(floor_logprob, lp)) for lp in cand_top.values()), default=math.exp(floor_logprob))
    missing_q_fallback = max(math.exp(floor_logprob), cand_min_p * 0.5)
    base_min_p = min((math.exp(max(floor_logprob, lp)) for lp in base_top.values()), default=math.exp(floor_logprob))
    missing_p_fallback = max(math.exp(floor_logprob), base_min_p * 0.5)

    for tok in tokens:
        b_probs[tok] = (
            math.exp(max(floor_logprob, min(0.0, float(base_top[tok]))))
            if tok in base_top
            else missing_p_fallback
        )
        c_probs[tok] = (
            math.exp(max(floor_logprob, min(0.0, float(cand_top[tok]))))
            if tok in cand_top
            else missing_q_fallback
        )

    sum_b = sum(b_probs.values())
    sum_c = sum(c_probs.values())
    # Account for residual tail probability outside top-k so distributions sum to 1.0
    if sum_b < 1.0 - 1e-12 or sum_c < 1.0 - 1e-12:
        b_tail = max(1e-12, 1.0 - min(sum_b, 1.0))
        c_tail = max(1e-12, 1.0 - min(sum_c, 1.0))
        b_probs["__tail__"] = b_tail
        c_probs["__tail__"] = c_tail
        sum_b += b_tail
        sum_c += c_tail

    kl = 0.0
    for key in b_probs:
        p = b_probs[key] / sum_b
        q = max(1e-15, c_probs[key] / sum_c)
        if p > 0.0:
            kl += p * math.log(p / q)
    return max(0.0, kl)


def evaluate_ppl_kl_metrics(
    base_token_logprobs: list[float],
    cand_token_logprobs: list[float],
    base_top_logprobs: list[dict[str, float]] | None = None,
    cand_top_logprobs: list[dict[str, float]] | None = None,
    *,
    max_delta_ppl: float = 0.001,
    max_kl: float = 0.001,
) -> dict[str, Any]:
    if len(base_token_logprobs) != len(cand_token_logprobs) or not base_token_logprobs:
        raise ValueError(
            f"aligned non-empty logprobs required (got {len(base_token_logprobs)} vs {len(cand_token_logprobs)})"
        )
    base_ppl = compute_perplexity(base_token_logprobs)
    cand_ppl = compute_perplexity(cand_token_logprobs)
    abs_delta_ppl = abs(cand_ppl - base_ppl)

    kl_values: list[float] = []
    if base_top_logprobs is not None and cand_top_logprobs is not None:
        n_pos = min(len(base_top_logprobs), len(cand_top_logprobs))
        for i in range(n_pos):
            if base_top_logprobs[i] and cand_top_logprobs[i]:
                kl_values.append(
                    compute_position_forward_kl(base_top_logprobs[i], cand_top_logprobs[i])
                )
    if not kl_values:
        # Fallback: single-token Bernoulli KL from chosen token probabilities
        for bp, cp in zip(base_token_logprobs, cand_token_logprobs):
            kl_values.append(
                compute_position_forward_kl({"__tok__": bp}, {"__tok__": cp})
            )

    mean_kl = statistics.fmean(kl_values)
    sorted_kl = sorted(kl_values)
    p95_idx = min(len(sorted_kl) - 1, int(0.95 * len(sorted_kl)))
    p95_kl = sorted_kl[p95_idx]
    peak_kl = sorted_kl[-1]
    passed = (abs_delta_ppl < max_delta_ppl) and (mean_kl < max_kl)

    return {
        "gate": "ppl-kl",
        "passed": passed,
        "token_count": len(base_token_logprobs),
        "baseline_ppl": round(base_ppl, 8),
        "candidate_ppl": round(cand_ppl, 8),
        "abs_delta_ppl": round(abs_delta_ppl, 8),
        "mean_kl": round(mean_kl, 8),
        "p95_kl": round(p95_kl, 8),
        "max_kl": round(peak_kl, 8),
        "thresholds": {
            "max_delta_ppl": max_delta_ppl,
            "max_kl": max_kl,
        },
    }


def run_ppl_kl(
    baseline_url: str,
    candidate_url: str,
    baseline_model: str,
    candidate_model: str,
    baseline_key: str | None,
    candidate_key: str | None,
    *,
    top_logprobs: int = 5,
    max_delta_ppl: float = 0.001,
    max_kl: float = 0.001,
    timeout: float = 120.0,
) -> dict[str, Any]:
    b_endpoint = baseline_url.rstrip("/") + "/v1/completions"
    c_endpoint = candidate_url.rstrip("/") + "/v1/completions"
    b_hdrs = build_bearer_headers(baseline_key)
    c_hdrs = build_bearer_headers(candidate_key)

    base_lps: list[float] = []
    cand_lps: list[float] = []
    base_tops: list[dict[str, float]] = []
    cand_tops: list[dict[str, float]] = []
    errors: list[str] = []

    for idx, passage in enumerate(PPL_CALIBRATION_PASSAGES):
        base_payload = {
            "model": baseline_model,
            "prompt": passage,
            "max_tokens": 1,
            "temperature": 0.0,
            "echo": True,
            "logprobs": top_logprobs,
            "stream": False,
        }
        cand_payload = dict(base_payload, model=candidate_model)

        b_st, b_json, b_raw = _http_json(
            b_endpoint, method="POST", json_payload=base_payload, headers=b_hdrs, timeout=timeout
        )
        c_st, c_json, c_raw = _http_json(
            c_endpoint, method="POST", json_payload=cand_payload, headers=c_hdrs, timeout=timeout
        )
        if b_st != 200 or not isinstance(b_json, dict):
            errors.append(f"passage[{idx}] baseline HTTP {b_st}: {b_raw[:160]}")
            continue
        if c_st != 200 or not isinstance(c_json, dict):
            errors.append(f"passage[{idx}] candidate HTTP {c_st}: {c_raw[:160]}")
            continue

        b_lp_obj = (b_json.get("choices") or [{}])[0].get("logprobs") or {}
        c_lp_obj = (c_json.get("choices") or [{}])[0].get("logprobs") or {}
        b_tok_lps = b_lp_obj.get("token_logprobs") or []
        c_tok_lps = c_lp_obj.get("token_logprobs") or []
        b_top_list = b_lp_obj.get("top_logprobs") or []
        c_top_list = c_lp_obj.get("top_logprobs") or []

        n_aligned = min(len(b_tok_lps), len(c_tok_lps))
        if n_aligned == 0:
            errors.append(f"passage[{idx}] endpoint returned empty token_logprobs")
            continue
        for i in range(n_aligned):
            blp = b_tok_lps[i]
            clp = c_tok_lps[i]
            if blp is None or clp is None:
                continue
            base_lps.append(float(blp))
            cand_lps.append(float(clp))
            bt = b_top_list[i] if i < len(b_top_list) and isinstance(b_top_list[i], dict) else {}
            ct = c_top_list[i] if i < len(c_top_list) and isinstance(c_top_list[i], dict) else {}
            base_tops.append({str(k): float(v) for k, v in bt.items()})
            cand_tops.append({str(k): float(v) for k, v in ct.items()})

    if errors or not base_lps:
        return {
            "gate": "ppl-kl",
            "passed": False,
            "token_count": len(base_lps),
            "errors": errors or ["no aligned token logprobs collected"],
        }

    res = evaluate_ppl_kl_metrics(
        base_lps,
        cand_lps,
        base_tops,
        cand_tops,
        max_delta_ppl=max_delta_ppl,
        max_kl=max_kl,
    )
    res["passages"] = len(PPL_CALIBRATION_PASSAGES)
    res["errors"] = errors
    return res


# ---------------------------------------------------------------------------
# Gate 3: Long-Context Needle-in-a-Haystack (1K / 32K / 128K / 512K / 1M)
# ---------------------------------------------------------------------------
NEEDLE_FILLER_SENTENCES: tuple[str, ...] = (
    "The telemetry archive records steady thermal equilibrium across all rack sensors during routine overnight diagnostics.",
    "Network switches forward control frames along redundant optical links while monitoring packet jitter and buffer occupancy.",
    "Periodic filesystem snapshots validate metadata checksums without interrupting background storage compaction tasks.",
    "Engineering teams review release checklists carefully before promoting container images across staging environments.",
)


def parse_context_length(spec: str) -> int:
    raw = spec.strip().upper()
    if raw.endswith("M"):
        return int(round(float(raw[:-1]) * 1024 * 1024))
    if raw.endswith("K"):
        return int(round(float(raw[:-1]) * 1024))
    return int(raw)


def build_needle_prompt(
    target_tokens: int,
    *,
    depth: float = 0.5,
    seed: int = 0,
    chars_per_token: float = 4.0,
) -> tuple[str, str]:
    """Generate a deterministic Needle-in-a-Haystack prompt and its exact passkey."""
    digest = hashlib.sha256(f"sm75-needle:{target_tokens}:{depth:.4f}:{seed}".encode("utf-8")).hexdigest()
    passkey = f"SM75-PASSKEY-{digest[:10].upper()}"
    needle = (
        f"\n[IMPORTANT RECORD] The secret verification passkey is {passkey}. "
        f"Remember this exact passkey.\n"
    )
    question = (
        "\nQuestion: What is the exact secret verification passkey mentioned in the text above? "
        "Reply with ONLY the passkey string."
    )

    # Reserve ~64 tokens for framing & needle
    filler_tokens = max(64, target_tokens - 64)
    target_chars = int(filler_tokens * chars_per_token)
    before_chars = int(target_chars * max(0.0, min(1.0, depth)))
    after_chars = max(0, target_chars - before_chars)

    block = " ".join(NEEDLE_FILLER_SENTENCES) + "\n"
    block_len = len(block)

    def make_filler(n_chars: int) -> str:
        if n_chars <= 0:
            return ""
        reps = (n_chars // block_len) + 1
        return (block * reps)[:n_chars]

    prompt = (
        "Read the following document carefully and locate the hidden verification passkey.\n\n"
        + make_filler(before_chars)
        + needle
        + make_filler(after_chars)
        + question
    )
    return prompt, passkey


def verify_needle_response(response_text: str, expected_passkey: str) -> bool:
    return expected_passkey in response_text


def run_needle(
    candidate_url: str,
    candidate_model: str,
    candidate_key: str | None,
    *,
    lengths: list[str],
    depth: float = 0.5,
    timeout: float = 600.0,
) -> dict[str, Any]:
    endpoint = candidate_url.rstrip("/") + "/v1/chat/completions"
    hdrs = build_bearer_headers(candidate_key)
    probes: list[dict[str, Any]] = []

    for idx, label in enumerate(lengths):
        target_tokens = parse_context_length(label)
        prompt, passkey = build_needle_prompt(target_tokens, depth=depth, seed=idx)
        payload = {
            "model": candidate_model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "max_tokens": 48,
            "seed": 42,
            "stream": False,
        }
        t0 = time.monotonic()
        st, resp_json, raw = _http_json(
            endpoint, method="POST", json_payload=payload, headers=hdrs, timeout=timeout
        )
        elapsed_ms = round((time.monotonic() - t0) * 1000.0, 2)
        if st != 200 or not isinstance(resp_json, dict):
            probes.append({
                "length_label": label,
                "target_tokens": target_tokens,
                "depth": depth,
                "passed": False,
                "http_status": st,
                "elapsed_ms": elapsed_ms,
                "error": raw[:200],
            })
            continue
        reply = _extract_chat_text(resp_json)
        ok = verify_needle_response(reply, passkey)
        probes.append({
            "length_label": label,
            "target_tokens": target_tokens,
            "depth": depth,
            "expected_passkey": passkey,
            "passed": ok,
            "elapsed_ms": elapsed_ms,
            "reply_preview": reply[:120],
        })

    passed_n = sum(1 for p in probes if p["passed"])
    total_n = len(probes)
    pass_rate = (passed_n / total_n) if total_n else 0.0
    return {
        "gate": "needle",
        "passed": total_n > 0 and passed_n == total_n,
        "passed_count": passed_n,
        "total": total_n,
        "pass_rate": round(pass_rate, 6),
        "probes": probes,
    }


# ---------------------------------------------------------------------------
# Gate 4: 8-Image Synthetic Multimodal Payload (Pure Stdlib PNG via zlib+struct)
# ---------------------------------------------------------------------------
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    assert len(chunk_type) == 4
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def generate_synthetic_png(width: int = 64, height: int = 64, image_index: int = 0) -> bytes:
    """Generate a valid 8-bit RGB PNG using strictly stdlib `zlib` + `struct` (zero PIL)."""
    if width <= 0 or height <= 0:
        raise ValueError("PNG width and height must be positive")
    # IHDR: width, height, bit_depth=8, color_type=2 (RGB), compression=0, filter=0, interlace=0
    ihdr_data = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)

    # Deterministic per-image color pattern (distinct visual bands + checkerboard)
    base_r = (image_index * 37 + 40) & 0xFF
    base_g = (image_index * 73 + 90) & 0xFF
    base_b = (image_index * 113 + 140) & 0xFF
    raw_rows = bytearray()
    for y in range(height):
        raw_rows.append(0)  # PNG filter type 0 (None)
        for x in range(width):
            checker = 32 if ((x // 8 + y // 8 + image_index) & 1) == 0 else 0
            r = (base_r + (x * 255 // max(1, width - 1)) + checker) & 0xFF
            g = (base_g + (y * 255 // max(1, height - 1))) & 0xFF
            b = (base_b + ((x ^ y) & 0x7F)) & 0xFF
            raw_rows.extend((r, g, b))

    compressed = zlib.compress(bytes(raw_rows), level=6)
    return (
        PNG_SIGNATURE
        + _png_chunk(b"IHDR", ihdr_data)
        + _png_chunk(b"IDAT", compressed)
        + _png_chunk(b"IEND", b"")
    )


def validate_png_bytes(data: bytes) -> dict[str, Any]:
    """Parse and verify PNG signature, chunk CRC32 checksums, IHDR, and IDAT decompression."""
    if not data.startswith(PNG_SIGNATURE):
        raise ValueError("invalid PNG signature")
    pos = len(PNG_SIGNATURE)
    width = height = bit_depth = color_type = 0
    idat_parts: list[bytes] = []
    chunk_types: list[str] = []

    while pos < len(data):
        if pos + 12 > len(data):
            raise ValueError("truncated PNG chunk header")
        length = struct.unpack(">I", data[pos : pos + 4])[0]
        ctype = data[pos + 4 : pos + 8]
        cdata = data[pos + 8 : pos + 8 + length]
        crc_offset = pos + 8 + length
        if crc_offset + 4 > len(data):
            raise ValueError(f"truncated PNG chunk body for {ctype!r}")
        expected_crc = struct.unpack(">I", data[crc_offset : crc_offset + 4])[0]
        actual_crc = zlib.crc32(ctype + cdata) & 0xFFFFFFFF
        if actual_crc != expected_crc:
            raise ValueError(f"PNG CRC mismatch in chunk {ctype!r}")
        chunk_types.append(ctype.decode("ascii", errors="replace"))
        if ctype == b"IHDR":
            width, height, bit_depth, color_type, _comp, _flt, _intl = struct.unpack(
                ">IIBBBBB", cdata
            )
        elif ctype == b"IDAT":
            idat_parts.append(cdata)
        elif ctype == b"IEND":
            break
        pos = crc_offset + 4

    if chunk_types[:1] != ["IHDR"] or chunk_types[-1:] != ["IEND"] or not idat_parts:
        raise ValueError(f"incomplete PNG chunk structure: {chunk_types}")
    decompressed = zlib.decompress(b"".join(idat_parts))
    channels = 3 if color_type == 2 else 4 if color_type == 6 else 1
    expected_len = height * (1 + width * channels)
    if len(decompressed) != expected_len:
        raise ValueError(
            f"decompressed IDAT length {len(decompressed)} != expected {expected_len}"
        )
    return {
        "width": width,
        "height": height,
        "bit_depth": bit_depth,
        "color_type": color_type,
        "chunks": chunk_types,
        "byte_size": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def build_vision_8img_payload(
    model_id: str,
    *,
    num_images: int = 8,
    width: int = 64,
    height: int = 64,
) -> dict[str, Any]:
    parts: list[dict[str, Any]] = []
    for i in range(num_images):
        png_bytes = generate_synthetic_png(width=width, height=height, image_index=i)
        b64 = base64.b64encode(png_bytes).decode("ascii")
        parts.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/png;base64,{b64}"},
        })
    parts.append({
        "type": "text",
        "text": (
            f"You have been provided {num_images} synthetic test images. "
            "Confirm the count and briefly summarize their color patterns."
        ),
    })
    return {
        "model": model_id,
        "messages": [{"role": "user", "content": parts}],
        "temperature": 0.0,
        "max_tokens": 64,
        "stream": False,
    }


def run_vision_8img(
    candidate_url: str,
    candidate_model: str,
    candidate_key: str | None,
    *,
    width: int = 64,
    height: int = 64,
    timeout: float = 180.0,
) -> dict[str, Any]:
    endpoint = candidate_url.rstrip("/") + "/v1/chat/completions"
    health_url = candidate_url.rstrip("/") + "/health"
    hdrs = build_bearer_headers(candidate_key)
    payload = build_vision_8img_payload(candidate_model, num_images=8, width=width, height=height)

    t0 = time.monotonic()
    st, resp_json, raw = _http_json(
        endpoint, method="POST", json_payload=payload, headers=hdrs, timeout=timeout
    )
    elapsed_ms = round((time.monotonic() - t0) * 1000.0, 2)

    health_st, _health_body = _http_request(health_url, headers=hdrs, timeout=15.0)
    reply = _extract_chat_text(resp_json) if isinstance(resp_json, dict) else ""
    valid_reply = bool(reply.strip())
    passed = (st == 200) and isinstance(resp_json, dict) and valid_reply and (health_st == 200)

    return {
        "gate": "vision-8img",
        "passed": passed,
        "image_count": 8,
        "image_dimensions": f"{width}x{height}",
        "http_status": st,
        "post_health_status": health_st,
        "elapsed_ms": elapsed_ms,
        "reply_preview": reply[:160],
        "error": None if passed else f"HTTP={st}, health={health_st}, raw={raw[:200]}",
    }


# ---------------------------------------------------------------------------
# Gate 5: BenchLocal A/B Comparator (matching fixtureId, det delta==0, Hermes>=base)
# ---------------------------------------------------------------------------
def _extract_suite_score(suite: dict[str, Any]) -> float | None:
    if isinstance(suite.get("score"), (int, float)) and math.isfinite(suite["score"]):
        return float(suite["score"])
    summary = suite.get("summary")
    if isinstance(summary, dict) and isinstance(summary.get("totalScore"), (int, float)):
        if math.isfinite(summary["totalScore"]):
            return float(summary["totalScore"])
    results = suite.get("results")
    if isinstance(results, list) and results:
        scores = [
            float(r["score"])
            for r in results
            if isinstance(r, dict)
            and r.get("status") != "cancelled"
            and isinstance(r.get("score"), (int, float))
            and math.isfinite(r["score"])
        ]
        if scores:
            return statistics.fmean(scores)
    return None


def _is_hermes_suite(suite_id: str) -> bool:
    norm = re.sub(r"[^a-z0-9]", "", suite_id.lower())
    return norm.startswith("hermesagent")


def compare_benchlocal_reports(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    *,
    allow_mismatched_fixture: bool = False,
    eps: float = 1e-9,
) -> dict[str, Any]:
    """Enforce BenchLocal A/B gate: matching fixtureId, deterministic delta==0, HermesAgent-20 >= base."""
    errors: list[str] = []
    b_fix = baseline.get("fixtureId")
    c_fix = candidate.get("fixtureId")
    if not allow_mismatched_fixture:
        if not b_fix or not c_fix:
            errors.append(f"missing fixtureId (baseline={b_fix!r}, candidate={c_fix!r})")
        elif str(b_fix) != str(c_fix):
            errors.append(f"fixtureId mismatch: baseline={b_fix!r} != candidate={c_fix!r}")

    b_suites = {
        str(s["id"]): s
        for s in (baseline.get("suites") or [])
        if isinstance(s, dict) and s.get("id")
    }
    c_suites = {
        str(s["id"]): s
        for s in (candidate.get("suites") or [])
        if isinstance(s, dict) and s.get("id")
    }
    if not b_suites:
        errors.append("baseline report contains no suites")

    comparisons: list[dict[str, Any]] = []
    for sid, b_suite in sorted(b_suites.items()):
        c_suite = c_suites.get(sid)
        is_hermes = _is_hermes_suite(sid)
        if c_suite is None:
            errors.append(f"suite '{sid}' missing from candidate report")
            comparisons.append({"suite": sid, "passed": False, "error": "missing in candidate"})
            continue

        b_score = _extract_suite_score(b_suite)
        c_score = _extract_suite_score(c_suite)
        if b_score is None or c_score is None:
            errors.append(f"suite '{sid}' missing numeric score (base={b_score}, cand={c_score})")
            comparisons.append({
                "suite": sid,
                "passed": False,
                "baseline_score": b_score,
                "candidate_score": c_score,
                "error": "missing numeric score",
            })
            continue

        delta = c_score - b_score
        scenario_mismatches: list[dict[str, Any]] = []
        if is_hermes:
            suite_ok = c_score >= (b_score - eps)
            rule = "candidate >= baseline"
        else:
            suite_ok = abs(delta) <= eps
            rule = "delta == 0"
            # Also enforce per-scenario parity on deterministic suites when results are present
            b_res = {
                str(r["scenarioId"]): r
                for r in (b_suite.get("results") or [])
                if isinstance(r, dict) and r.get("scenarioId")
            }
            c_res = {
                str(r["scenarioId"]): r
                for r in (c_suite.get("results") or [])
                if isinstance(r, dict) and r.get("scenarioId")
            }
            for sc_id, br in sorted(b_res.items()):
                cr = c_res.get(sc_id)
                if cr is None:
                    scenario_mismatches.append({"scenarioId": sc_id, "reason": "missing in candidate"})
                    continue
                if br.get("status") != cr.get("status"):
                    scenario_mismatches.append({
                        "scenarioId": sc_id,
                        "baseline_status": br.get("status"),
                        "candidate_status": cr.get("status"),
                    })
                elif (
                    isinstance(br.get("score"), (int, float))
                    and isinstance(cr.get("score"), (int, float))
                    and abs(float(cr["score"]) - float(br["score"])) > eps
                ):
                    scenario_mismatches.append({
                        "scenarioId": sc_id,
                        "baseline_score": br.get("score"),
                        "candidate_score": cr.get("score"),
                    })
            if scenario_mismatches:
                suite_ok = False

        if not suite_ok:
            errors.append(
                f"suite '{sid}' failed ({rule}): baseline={b_score}, candidate={c_score}, delta={delta:+.6f}"
            )
        comparisons.append({
            "suite": sid,
            "kind": "agentic" if is_hermes else "deterministic",
            "rule": rule,
            "baseline_score": round(b_score, 6),
            "candidate_score": round(c_score, 6),
            "delta": round(delta, 6),
            "passed": suite_ok,
            "scenario_mismatches": scenario_mismatches[:10],
        })

    return {
        "gate": "benchlocal-ab",
        "passed": len(errors) == 0 and len(comparisons) > 0,
        "fixture_id": b_fix,
        "candidate_fixture_id": c_fix,
        "suites": comparisons,
        "errors": errors,
    }


def run_benchlocal_ab(
    baseline_path: Path,
    candidate_path: Path,
    *,
    allow_mismatched_fixture: bool = False,
) -> dict[str, Any]:
    if not baseline_path.is_file():
        return {"gate": "benchlocal-ab", "passed": False, "errors": [f"file not found: {baseline_path}"]}
    if not candidate_path.is_file():
        return {"gate": "benchlocal-ab", "passed": False, "errors": [f"file not found: {candidate_path}"]}
    base_obj = json.loads(baseline_path.read_text(encoding="utf-8"))
    cand_obj = json.loads(candidate_path.read_text(encoding="utf-8"))
    return compare_benchlocal_reports(
        base_obj, cand_obj, allow_mismatched_fixture=allow_mismatched_fixture
    )


# ---------------------------------------------------------------------------
# Gate 6: Prometheus `/metrics` & `/monitor/spec_decode` Contract
# ---------------------------------------------------------------------------
def parse_prometheus_text(text: str) -> dict[str, list[dict[str, Any]]]:
    """Parse Prometheus text exposition format into `{metric_name: [{labels, value}]}`."""
    series: dict[str, list[dict[str, Any]]] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        m = PROM_METRIC_LINE_RE.match(line)
        if not m:
            continue
        name = m.group("name")
        labels_raw = m.group("labels") or ""
        labels: dict[str, str] = {}
        if labels_raw:
            for lm in re.finditer(r'([a-zA-Z_][a-zA-Z0-9_]*)="((?:\\.|[^"\\])*)"', labels_raw):
                labels[lm.group(1)] = lm.group(2).replace('\\"', '"').replace("\\\\", "\\")
        val_str = m.group("value")
        val = float("nan") if val_str == "NaN" else float(val_str)
        series.setdefault(name, []).append({"labels": labels, "value": val})
    return series


def validate_metrics_exposition(
    prom_text: str,
    *,
    expect_sm75_rt_info: bool = True,
) -> dict[str, Any]:
    parsed = parse_prometheus_text(prom_text)
    required = list(REQUIRED_ULTRA_METRICS)
    if expect_sm75_rt_info:
        required.append("sm75_rt_info")
    missing = [name for name in required if name not in parsed or not parsed[name]]
    non_finite = [
        name
        for name in required
        if name in parsed and any(not math.isfinite(s["value"]) for s in parsed[name])
    ]
    passed = (not missing) and (not non_finite)
    return {
        "passed": passed,
        "parsed_metric_families": len(parsed),
        "required_checked": len(required),
        "missing": missing,
        "non_finite": non_finite,
        "has_per_pos_spec_series": "vllm:spec_decode_num_accepted_tokens_per_pos_total" in parsed,
    }


def validate_spec_decode_payload(payload: Any) -> dict[str, Any]:
    errors: list[str] = []
    if not isinstance(payload, dict):
        return {"passed": False, "errors": ["spec_decode payload is not a JSON object"]}

    required_types: dict[str, tuple[type, ...]] = {
        "method": (str,),
        "num_drafts": (int,),
        "num_draft_tokens": (int,),
        "num_accepted_tokens": (int,),
        "draft_acceptance_rate": (int, float),
        "mean_acceptance_length": (int, float),
        "accepted_per_position": (list,),
        "enabled": (bool,),
        "desired_enabled": (bool,),
        "pending": (bool,),
        "auth_required": (bool,),
    }
    for field, types in required_types.items():
        if field not in payload:
            errors.append(f"missing field '{field}'")
            continue
        val = payload[field]
        # Note: in Python isinstance(True, int) is True; guard int fields against bools
        if types == (int,) and isinstance(val, bool):
            errors.append(f"field '{field}' must be int, got bool")
        elif not isinstance(val, types):
            errors.append(f"field '{field}' expected {types}, got {type(val).__name__}")

    if "draft_acceptance_rate" in payload and isinstance(payload["draft_acceptance_rate"], (int, float)):
        r = float(payload["draft_acceptance_rate"])
        if not (0.0 <= r <= 1.0):
            errors.append(f"draft_acceptance_rate={r} outside [0.0, 1.0]")
    if "mean_acceptance_length" in payload and isinstance(payload["mean_acceptance_length"], (int, float)):
        mal = float(payload["mean_acceptance_length"])
        if mal < 1.0:
            errors.append(f"mean_acceptance_length={mal} < 1.0")
    if isinstance(payload.get("accepted_per_position"), list):
        if any(isinstance(x, bool) or not isinstance(x, int) or x < 0 for x in payload["accepted_per_position"]):
            errors.append("accepted_per_position must contain non-negative integers")

    return {"passed": len(errors) == 0, "errors": errors, "snapshot": payload}


def run_metrics_contract(
    candidate_url: str,
    candidate_key: str | None,
    *,
    expect_sm75_rt_info: bool = True,
    timeout: float = 20.0,
) -> dict[str, Any]:
    base = candidate_url.rstrip("/")
    bearer = build_bearer_headers(candidate_key)
    spec_hdrs = build_spec_monitor_headers(candidate_key)

    errors: list[str] = []

    # 1. /health
    h_st, h_json, h_raw = _http_json(base + "/health", headers=bearer, timeout=timeout)
    health_ok = h_st == 200 and (isinstance(h_json, dict) and h_json.get("ready", True) is True)
    if not health_ok:
        errors.append(f"/health failed: HTTP {h_st} {h_raw[:120]}")

    # 2. /v1/models
    m_st, m_json, m_raw = _http_json(base + "/v1/models", headers=bearer, timeout=timeout)
    models_ok = False
    max_model_len = None
    if m_st == 200 and isinstance(m_json, dict) and isinstance(m_json.get("data"), list) and m_json["data"]:
        first = m_json["data"][0]
        max_model_len = first.get("max_model_len")
        models_ok = isinstance(max_model_len, int) and max_model_len > 0
    if not models_ok:
        errors.append(f"/v1/models invalid or non-positive max_model_len: HTTP {m_st} {m_raw[:160]}")

    # 3. /metrics
    p_st, p_body = _http_request(base + "/metrics", headers=bearer, timeout=timeout)
    if p_st == 200:
        prom_check = validate_metrics_exposition(p_body, expect_sm75_rt_info=expect_sm75_rt_info)
        if not prom_check["passed"]:
            errors.append(f"/metrics missing/invalid series: {prom_check['missing']} {prom_check['non_finite']}")
    else:
        prom_check = {"passed": False, "http_status": p_st}
        errors.append(f"/metrics HTTP {p_st}")

    # 4. /monitor/spec_decode via x-api-key-hash = sha256(api_key)
    s_st, s_json, s_raw = _http_json(base + "/monitor/spec_decode", headers=spec_hdrs, timeout=timeout)
    if s_st == 200:
        spec_check = validate_spec_decode_payload(s_json)
        if not spec_check["passed"]:
            errors.append(f"/monitor/spec_decode schema errors: {spec_check['errors']}")
    else:
        spec_check = {"passed": False, "http_status": s_st, "raw": s_raw[:160]}
        errors.append(f"/monitor/spec_decode HTTP {s_st} (auth via x-api-key-hash)")

    return {
        "gate": "metrics-contract",
        "passed": len(errors) == 0,
        "health_ok": health_ok,
        "models_ok": models_ok,
        "max_model_len": max_model_len,
        "prometheus": prom_check,
        "spec_decode": {k: v for k, v in spec_check.items() if k != "snapshot"},
        "spec_auth_header_sent": "x-api-key-hash" if spec_hdrs else "none",
        "errors": errors,
    }


# ---------------------------------------------------------------------------
# Gate 7: P8 Idle Power Gate (`nvidia-smi` -> all GPUs P8 & <= 15 W)
# ---------------------------------------------------------------------------
def parse_nvidia_smi_pstate(stdout: str, *, max_watts: float = 15.0) -> dict[str, Any]:
    gpus: list[dict[str, Any]] = []
    violations: list[str] = []
    for raw in stdout.splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            continue
        gpu_idx = parts[0]
        name = parts[1]
        pstate = parts[2].upper()
        try:
            watts = float(parts[3])
        except ValueError:
            watts = float("nan")
        util = float(parts[4]) if len(parts) >= 5 and re.match(r"^\d+(\.\d+)?$", parts[4]) else None
        ok = (pstate == "P8") and math.isfinite(watts) and (watts <= max_watts)
        if not ok:
            violations.append(
                f"GPU {gpu_idx} ({name}): pstate={pstate}, power={watts}W (required P8 and <= {max_watts}W)"
            )
        gpus.append({
            "index": gpu_idx,
            "name": name,
            "pstate": pstate,
            "power_watts": watts,
            "utilization_pct": util,
            "passed": ok,
        })

    if not gpus:
        violations.append("no GPU rows parsed from nvidia-smi output")

    return {
        "gate": "p8-idle",
        "passed": bool(gpus) and not violations,
        "max_allowed_watts": max_watts,
        "gpu_count": len(gpus),
        "gpus": gpus,
        "violations": violations,
    }


def run_p8_idle(
    *,
    idle_wait_sec: float = 0.0,
    max_watts: float = 15.0,
    gpu_ids: str | None = None,
) -> dict[str, Any]:
    if idle_wait_sec > 0:
        time.sleep(idle_wait_sec)
    cmd = [
        "nvidia-smi",
        "--query-gpu=index,name,pstate,power.draw,utilization.gpu",
        "--format=csv,noheader,nounits",
    ]
    if gpu_ids:
        cmd.extend(["-i", gpu_ids])
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=30)
    except FileNotFoundError:
        return {
            "gate": "p8-idle",
            "passed": False,
            "error": "nvidia-smi binary not found on PATH",
        }
    if proc.returncode != 0:
        return {
            "gate": "p8-idle",
            "passed": False,
            "error": f"nvidia-smi failed (rc={proc.returncode}): {proc.stderr.strip()}",
        }
    return parse_nvidia_smi_pstate(proc.stdout, max_watts=max_watts)


# ---------------------------------------------------------------------------
# Offline Self-Test Mode (`--self-test`)
# ---------------------------------------------------------------------------
def run_self_test() -> int:
    """Run offline unit checks on all Tier 2 calculators, generators, and parsers."""
    failures: list[str] = []

    def check(cond: bool, msg: str) -> None:
        if not cond:
            failures.append(msg)

    # 1. Greedy-50 catalog & edit similarity
    check(len(GREEDY_50_PROMPTS) == 50, f"expected 50 greedy prompts, got {len(GREEDY_50_PROMPTS)}")
    check(len(set(GREEDY_50_PROMPTS)) == 50, "duplicate prompts in GREEDY_50_PROMPTS")
    check(normalized_edit_similarity("abc", "abc") == 1.0, "identical similarity != 1.0")
    check(abs(normalized_edit_similarity("abcd", "abce") - 0.75) < 1e-9, "edit similarity mismatch")

    # 2. PPL & Forward KL divergence calculator
    base_lps = [-0.5, -1.0, -0.2, -0.8]
    top_same = [
        {"a": -0.5, "b": -1.2, "c": -2.5},
        {"x": -1.0, "y": -1.1, "z": -2.0},
        {"m": -0.2, "n": -2.1},
        {"p": -0.8, "q": -1.0, "r": -3.0},
    ]
    res_ident = evaluate_ppl_kl_metrics(base_lps, base_lps, top_same, top_same)
    check(res_ident["passed"] is True, f"identical PPL/KL failed: {res_ident}")
    check(res_ident["abs_delta_ppl"] == 0.0 and res_ident["mean_kl"] == 0.0, "identical delta/KL != 0")

    # Tiny lossless perturbation (within < 0.001)
    cand_tiny = [lp - 0.0001 for lp in base_lps]
    top_tiny = [{k: v - 0.0001 for k, v in d.items()} for d in top_same]
    res_tiny = evaluate_ppl_kl_metrics(base_lps, cand_tiny, top_same, top_tiny)
    check(res_tiny["passed"] is True, f"tiny perturbation should pass: {res_tiny}")
    check(res_tiny["mean_kl"] >= 0.0, "KL must be non-negative")

    # Large drift (must fail)
    cand_drift = [lp - 0.15 for lp in base_lps]
    top_drift = [{k: v - 0.5 for k, v in d.items()} for d in top_same]
    res_drift = evaluate_ppl_kl_metrics(base_lps, cand_drift, top_same, top_drift)
    check(res_drift["passed"] is False, f"large drift should fail: {res_drift}")

    # 3. Pure-stdlib PNG generator & 8-image payload builder
    payload_8 = build_vision_8img_payload("Qwen4-35B-A3B-NVFP4", num_images=8, width=32, height=24)
    parts = payload_8["messages"][0]["content"]
    img_parts = [p for p in parts if p.get("type") == "image_url"]
    check(len(img_parts) == 8, f"expected 8 image parts, got {len(img_parts)}")
    hashes: set[str] = set()
    for idx, part in enumerate(img_parts):
        url = part["image_url"]["url"]
        check(url.startswith("data:image/png;base64,"), f"image[{idx}] missing png data URI")
        raw_png = base64.b64decode(url.split(",", 1)[1])
        info = validate_png_bytes(raw_png)
        check(info["width"] == 32 and info["height"] == 24, f"image[{idx}] wrong dims: {info}")
        hashes.add(info["sha256"])
    check(len(hashes) == 8, "8 synthetic PNGs must have 8 distinct hashes")

    # 4. Needle-in-a-Haystack builder & passkey verifier
    check(parse_context_length("1K") == 1024, "1K parse failed")
    check(parse_context_length("32K") == 32768, "32K parse failed")
    check(parse_context_length("1M") == 1048576, "1M parse failed")
    n_prompt, n_key = build_needle_prompt(1024, depth=0.5, seed=7)
    check(verify_needle_response(f"The passkey is {n_key}.", n_key), "needle verify failed")
    check(not verify_needle_response("SM75-PASSKEY-WRONG", n_key), "needle false positive")
    check(n_key in n_prompt, "needle missing from generated haystack")

    # 5. BenchLocal A/B comparator
    fix_id = "11111111-2222-3333-4444-555555555555"
    base_bl = {
        "kind": "sm75.benchlocal.report",
        "schemaVersion": 2,
        "fixtureId": fix_id,
        "suites": [
            {
                "id": "reasonmath-15",
                "score": 93.3,
                "results": [{"scenarioId": "m1", "status": "pass", "score": 100}],
            },
            {
                "id": "toolcall-15",
                "summary": {"totalScore": 100.0},
                "results": [{"scenarioId": "t1", "status": "pass", "score": 100}],
            },
            {
                "id": "hermesagent-20",
                "score": 80.0,
                "results": [{"scenarioId": "h1", "status": "pass", "score": 80}],
            },
        ],
    }
    cand_bl_ok = json.loads(json.dumps(base_bl))
    cand_bl_ok["suites"][2]["score"] = 85.0  # HermesAgent-20 improved >= baseline
    bl_pass = compare_benchlocal_reports(base_bl, cand_bl_ok)
    check(bl_pass["passed"] is True, f"valid BenchLocal A/B failed: {bl_pass}")

    # Deterministic suite delta != 0 must fail
    cand_bl_det_fail = json.loads(json.dumps(cand_bl_ok))
    cand_bl_det_fail["suites"][0]["score"] = 92.0
    check(not compare_benchlocal_reports(base_bl, cand_bl_det_fail)["passed"], "det delta!=0 should fail")

    # HermesAgent-20 regression must fail
    cand_bl_hermes_fail = json.loads(json.dumps(cand_bl_ok))
    cand_bl_hermes_fail["suites"][2]["score"] = 79.5
    check(not compare_benchlocal_reports(base_bl, cand_bl_hermes_fail)["passed"], "Hermes regression should fail")

    # Mismatched fixtureId must fail
    cand_bl_fix_fail = json.loads(json.dumps(cand_bl_ok))
    cand_bl_fix_fail["fixtureId"] = "99999999-2222-3333-4444-555555555555"
    check(not compare_benchlocal_reports(base_bl, cand_bl_fix_fail)["passed"], "fixtureId mismatch should fail")

    # 6. x-api-key-hash header & Prometheus / spec_decode contract validators
    expected_sha = hashlib.sha256(b"sm75-test-secret").hexdigest()
    hdrs = build_spec_monitor_headers("sm75-test-secret")
    check(hdrs == {"x-api-key-hash": expected_sha}, f"x-api-key-hash mismatch: {hdrs}")
    check(build_spec_monitor_headers("") == {}, "empty api_key should produce empty headers")

    sample_prom = "\n".join(
        [f'# TYPE {m} gauge\n{m}{{engine="0",model_name="Qwen4-35B-A3B-NVFP4"}} 1' for m in REQUIRED_ULTRA_METRICS]
        + ['sm75_rt_info{engine="0",model_name="Qwen4-35B-A3B-NVFP4",runtime="sm75-rt",version="0.2.0"} 1']
    )
    prom_ok = validate_metrics_exposition(sample_prom, expect_sm75_rt_info=True)
    check(prom_ok["passed"] is True, f"valid Prometheus exposition failed: {prom_ok}")
    prom_bad = validate_metrics_exposition("vllm:num_requests_running 0\n", expect_sm75_rt_info=True)
    check(prom_bad["passed"] is False and len(prom_bad["missing"]) > 0, "incomplete Prometheus should fail")

    spec_valid = {
        "engine_runtime": "sm75-rt",
        "method": "dflash2",
        "num_drafts": 120,
        "num_draft_tokens": 840,
        "num_accepted_tokens": 420,
        "draft_acceptance_rate": 0.5,
        "mean_acceptance_length": 4.5,
        "accepted_per_position": [110, 95, 80, 60, 40, 25, 10],
        "enabled": True,
        "desired_enabled": True,
        "pending": False,
        "auth_required": True,
    }
    check(validate_spec_decode_payload(spec_valid)["passed"] is True, "valid spec_decode payload failed")
    spec_bad = dict(spec_valid)
    spec_bad.pop("mean_acceptance_length")
    check(validate_spec_decode_payload(spec_bad)["passed"] is False, "missing spec field should fail")

    # 7. P8 idle parser
    smi_ok = (
        "0, NVIDIA Tesla T10, P8, 12.40, 0\n"
        "1, NVIDIA Tesla T10, P8, 13.10, 0\n"
        "2, NVIDIA Tesla T10, P8, 11.85, 0\n"
        "3, NVIDIA Tesla T10, P8, 14.20, 0\n"
    )
    check(parse_nvidia_smi_pstate(smi_ok, max_watts=15.0)["passed"] is True, "valid P8 smi failed")
    smi_bad = "0, NVIDIA Tesla T10, P8, 12.40, 0\n1, NVIDIA Tesla T10, P0, 41.50, 2\n"
    check(parse_nvidia_smi_pstate(smi_bad, max_watts=15.0)["passed"] is False, "P0 41.5W should fail")

    if failures:
        print("[FAIL] tier2_ab_harness.py --self-test failed:")
        for f in failures:
            print(f"  - {f}")
        return 1
    print(
        "[PASS] tier2_ab_harness.py --self-test: all 7 offline gate self-tests passed "
        "(greedy-50, ppl-kl, vision-8img PNG, needle, benchlocal-ab, metrics+spec_decode, p8-idle)."
    )
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="VLLM-SM75-RT Tier 2 Lossless Quality & Dual-Engine A/B Gate Harness"
    )
    p.add_argument(
        "--gates",
        default="greedy-50,ppl-kl,needle,vision-8img,metrics-contract",
        help=(
            "Comma-separated gates to execute (or 'all'): "
            + ",".join(ALL_GATES)
        ),
    )
    p.add_argument("--baseline-url", help="Baseline OpenAI endpoint URL (e.g. http://127.0.0.1:8000)")
    p.add_argument("--candidate-url", help="Candidate OpenAI endpoint URL (e.g. http://127.0.0.1:8001)")
    p.add_argument("--api-key", default=os.environ.get("VLLM_API_KEY", ""), help="API key for both endpoints")
    p.add_argument("--baseline-api-key", help="Optional override API key for baseline endpoint")
    p.add_argument("--candidate-api-key", help="Optional override API key for candidate endpoint")
    p.add_argument("--model", help="Explicit model ID (auto-discovered via /v1/models if omitted)")
    p.add_argument("--baseline-model", help="Optional explicit baseline model ID")
    p.add_argument("--candidate-model", help="Optional explicit candidate model ID")
    p.add_argument("--lengths", default="1K,32K,128K,512K,1M", help="Comma-separated needle context lengths")
    p.add_argument("--needle-depth", type=float, default=0.5, help="Needle insertion depth in [0.0, 1.0]")
    p.add_argument("--greedy-min-exact", type=float, default=0.90, help="Minimum exact match rate for greedy-50")
    p.add_argument("--greedy-min-similarity", type=float, default=0.98, help="Minimum mean edit similarity")
    p.add_argument("--max-delta-ppl", type=float, default=0.001, help="Max allowed |delta_PPL| (default: 0.001)")
    p.add_argument("--max-kl", type=float, default=0.001, help="Max allowed forward KL (default: 0.001)")
    p.add_argument("--baseline-bench", type=Path, help="Baseline BenchLocal JSON report for benchlocal-ab")
    p.add_argument("--candidate-bench", type=Path, help="Candidate BenchLocal JSON report for benchlocal-ab")
    p.add_argument("--allow-mismatched-fixture", action="store_true", help="Skip strict fixtureId match check")
    p.add_argument("--idle-wait-sec", type=float, default=0.0, help="Seconds to wait before p8-idle check")
    p.add_argument("--p8-max-watts", type=float, default=15.0, help="Max allowed idle GPU power in watts")
    p.add_argument("--gpu-ids", help="Optional comma-separated GPU indices for p8-idle")
    p.add_argument("--no-sm75-rt-info", action="store_true", help="Do not require sm75_rt_info gauge in /metrics")
    p.add_argument("--timeout", type=float, default=120.0, help="HTTP request timeout in seconds")
    p.add_argument("--json-report", type=Path, help="Write structured JSON report to this path")
    p.add_argument("--self-test", action="store_true", help="Run offline self-tests on all gate logic and exit")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        return run_self_test()

    raw_gates = [g.strip().lower() for g in args.gates.split(",") if g.strip()]
    selected = list(ALL_GATES) if "all" in raw_gates else raw_gates
    unknown = [g for g in selected if g not in ALL_GATES]
    if unknown:
        print(f"[TIER2][FAIL] Unknown gate(s): {unknown}. Valid: {list(ALL_GATES)}", file=sys.stderr)
        return 2

    base_key = args.baseline_api_key if args.baseline_api_key is not None else args.api_key
    cand_key = args.candidate_api_key if args.candidate_api_key is not None else args.api_key

    base_model = args.baseline_model or args.model
    cand_model = args.candidate_model or args.model

    def need_baseline() -> tuple[str, str]:
        if not args.baseline_url:
            raise ValueError("--baseline-url is required for this gate")
        nonlocal base_model
        if not base_model:
            base_model = discover_model_id(args.baseline_url, base_key, timeout=min(args.timeout, 30.0))
        return args.baseline_url, base_model

    def need_candidate() -> tuple[str, str]:
        if not args.candidate_url:
            raise ValueError("--candidate-url is required for this gate")
        nonlocal cand_model
        if not cand_model:
            cand_model = discover_model_id(args.candidate_url, cand_key, timeout=min(args.timeout, 30.0))
        return args.candidate_url, cand_model

    report: dict[str, Any] = {
        "gate": "tier2",
        "passed": True,
        "results": {},
    }

    for gate in selected:
        try:
            if gate == "greedy-50":
                b_url, b_mod = need_baseline()
                c_url, c_mod = need_candidate()
                res = run_greedy_50(
                    b_url, c_url, b_mod, c_mod, base_key, cand_key,
                    min_exact_match=args.greedy_min_exact,
                    min_similarity=args.greedy_min_similarity,
                    timeout=args.timeout,
                )
            elif gate == "ppl-kl":
                b_url, b_mod = need_baseline()
                c_url, c_mod = need_candidate()
                res = run_ppl_kl(
                    b_url, c_url, b_mod, c_mod, base_key, cand_key,
                    max_delta_ppl=args.max_delta_ppl,
                    max_kl=args.max_kl,
                    timeout=args.timeout,
                )
            elif gate == "needle":
                c_url, c_mod = need_candidate()
                lengths = [s.strip() for s in args.lengths.split(",") if s.strip()]
                res = run_needle(
                    c_url, c_mod, cand_key,
                    lengths=lengths,
                    depth=args.needle_depth,
                    timeout=max(args.timeout, 600.0),
                )
            elif gate == "vision-8img":
                c_url, c_mod = need_candidate()
                res = run_vision_8img(c_url, c_mod, cand_key, timeout=max(args.timeout, 180.0))
            elif gate == "benchlocal-ab":
                if not args.baseline_bench or not args.candidate_bench:
                    raise ValueError("--baseline-bench and --candidate-bench are required for benchlocal-ab")
                res = run_benchlocal_ab(
                    args.baseline_bench,
                    args.candidate_bench,
                    allow_mismatched_fixture=args.allow_mismatched_fixture,
                )
            elif gate == "metrics-contract":
                if not args.candidate_url:
                    raise ValueError("--candidate-url is required for metrics-contract")
                res = run_metrics_contract(
                    args.candidate_url,
                    cand_key,
                    expect_sm75_rt_info=not args.no_sm75_rt_info,
                    timeout=min(args.timeout, 30.0),
                )
            elif gate == "p8-idle":
                res = run_p8_idle(
                    idle_wait_sec=args.idle_wait_sec,
                    max_watts=args.p8_max_watts,
                    gpu_ids=args.gpu_ids,
                )
            else:
                res = {"gate": gate, "passed": False, "error": "unhandled gate"}
        except Exception as exc:
            res = {"gate": gate, "passed": False, "error": str(exc)}

        report["results"][gate] = res
        status = "PASS" if res.get("passed") else "FAIL"
        print(f"[TIER2][{status}] {gate}", flush=True)
        if not res.get("passed"):
            report["passed"] = False

    if args.json_report:
        args.json_report.parent.mkdir(parents=True, exist_ok=True)
        args.json_report.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )

    passed_n = sum(1 for r in report["results"].values() if r.get("passed"))
    total_n = len(report["results"])
    overall = "PASS" if report["passed"] else "FAIL"
    print(f"[TIER2] Overall={overall} ({passed_n}/{total_n} gates passed)", flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
