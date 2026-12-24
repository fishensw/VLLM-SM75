#!/usr/bin/env python3
"""VLLM-SM75-RT v0.3.0 Full-Matrix Gate 3 Benchmark Suite (pure Python 3 stdlib).

Runs all 8 Gate 3 live-GPU acceptance suites against an OpenAI-compatible sm75-rt
server (zero external pip dependencies; safe under `python3 -B` in bare containers):

  1. qwen4_df7      : 512 -> 131K (C=1 & C=4), DF7 single-round ms vs v0.2.0 (19.97 -> 23.40 ms)
                      + /metrics `sm75_spec_accounting_tokens_total` acceptance rates.
  2. qwen4_off      : 512 -> 131K (C=1 & C=4), decode tok/s vs v0.2.0
                      (C=1: 101.55 -> 98.70 tok/s, C=4: 307.88 -> 296.22 tok/s).
  3. qwen38_prefill : 4K & 16K cold prefill tok/s vs v0.2.0 (1036 @4K / 740 @16K; target +40-95%)
                      + MTP4 / DSpark-7 decode speed and spec_accounting acceptance rate.
  4. mixed_cc       : C=4 & C=8 active decode overlapped with concurrent 32K-65K long prefill,
                      measuring decode p50/p95/p99 ITL and verifying spec_k > 0 zero degradation.
  5. premix_l2      : 4-8 concurrent shared 32K prefix + divergent suffix stress probing
                      `sm75_l2_state_*` and `sm75_cpu_kv_cpu_to_gpu_bytes_total` recovery throughput.
  6. pack_boot      : Startup pack-cache hit, load latency, and byte size via `sm75_pack_cache_*`
                      plus `/health` readiness check.
  7. certify_ppl    : 8-prompt greedy `logprobs: true` |delta PPL| < 0.001 (W8A16 vs INT4-QPN4
                      + FP16 Certify) and long-context Needle recall == 100% (up to 131K).
  8. p8_idle        : 10s idle wait + `nvidia-smi` verification that 4x Tesla T10 enter P8
                      (~9-14 W).

Pass `--self-test` for offline mock verification (no GPU or server required).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import datetime
import hashlib
import http.client
import json
import math
import os
import random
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

ALL_SUITES: tuple[str, ...] = (
    "qwen4_df7",
    "qwen4_off",
    "qwen38_prefill",
    "mixed_cc",
    "premix_l2",
    "pack_boot",
    "certify_ppl",
    "p8_idle",
)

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
DEFAULT_NEEDLE_LENGTHS: tuple[int, ...] = (8192, 32768, 65536, 131072)
DEFAULT_NEEDLE_DEPTHS: tuple[float, ...] = (0.10, 0.50, 0.90)

# Recorded v0.2.0 4x Tesla T10 baselines referenced by Gate 3.
V020_BASELINE_QWEN4_DF7_ROUND_MS: dict[int, float] = {
    512: 19.97,
    131072: 23.40,
}
V020_BASELINE_QWEN4_OFF_C1_TOK_S: dict[int, float] = {
    512: 101.55,
    131072: 98.70,
}
V020_BASELINE_QWEN4_OFF_C4_TOK_S: dict[int, float] = {
    512: 307.88,
    131072: 296.22,
}
V020_BASELINE_QWEN38_PREFILL_TOK_S: dict[int, float] = {
    4096: 1036.0,
    16384: 740.0,
}

QWEN38_PREFILL_TARGET_MIN_PCT = 40.0
QWEN38_PREFILL_TARGET_MAX_PCT = 95.0
CERTIFY_MAX_ABS_DELTA_PPL = 0.001
NEEDLE_REQUIRED_RECALL = 1.0
P8_NOMINAL_LOW_W = 9.0
P8_NOMINAL_HIGH_W = 14.0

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

CERTIFY_PROMPTS: tuple[dict[str, str], ...] = (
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
            "Summarize in three concise numbered points how pure-Rust serving, 4:1 sparse indexer "
            "compression, UVA P2P collectives in decode graphs, and P8 idle power management improve "
            "long-context inference across four Tesla T10 SM75 GPUs."
        ),
    },
    {
        "id": "08_bilingual_logic",
        "domain": "Bilingual CN/EN",
        "prompt": (
            "Translate the following technical requirement into precise English and list its 3 hard "
            "numeric thresholds as key=value pairs: "
            "'SM75 INT4-QPN4+FP16 Certify 必须满足单层余弦相似度 >= 0.999、|ΔPPL| < 0.001 且 131K 大海捞针 100% 命中。'"
        ),
    },
)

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
)

# Prometheus line regex: metric_name[{labels}] value [timestamp]
_PROM_LINE_RE = re.compile(
    r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{((?:[^\"\\}]|\"(?:\\.|[^\"\\])*\")*)\})?\s+([^\s]+)(?:\s+[^\s]+)?$"
)
_PROM_LABEL_RE = re.compile(r"([a-zA-Z_][a-zA-Z0-9_]*)=\"((?:\\.|[^\"\\])*)\"")


def parse_length_token(spec: str) -> int:
    raw = spec.strip().upper()
    if raw.endswith("K"):
        return int(round(float(raw[:-1]) * 1024))
    if raw.endswith("M"):
        return int(round(float(raw[:-1]) * 1024 * 1024))
    return int(raw)


def parse_int_csv(raw: str, *, flag: str) -> list[int]:
    vals = [parse_length_token(tok) for tok in raw.split(",") if tok.strip()]
    if not vals or any(v <= 0 for v in vals):
        raise ValueError(f"invalid {flag}: {raw!r}")
    return vals


def parse_depth_csv(raw: str) -> list[float]:
    vals: list[float] = []
    for tok in raw.split(","):
        s = tok.strip()
        if not s:
            continue
        if s.endswith("%"):
            v = float(s[:-1]) / 100.0
        else:
            v = float(s)
            if v > 1.0:
                v /= 100.0
        if not (0.0 <= v <= 1.0):
            raise ValueError(f"needle depth out of [0,1]: {s!r}")
        vals.append(v)
    if not vals:
        raise ValueError(f"invalid --needle-depths: {raw!r}")
    return vals


def percentile(values: list[float], q: float) -> float:
    """Linear-interpolated percentile for q in [0, 100]."""
    if not values:
        return 0.0
    xs = sorted(values)
    if len(xs) == 1:
        return float(xs[0])
    q_clamped = max(0.0, min(100.0, q))
    pos = (q_clamped / 100.0) * (len(xs) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(xs[lo])
    frac = pos - lo
    return float(xs[lo]) * (1.0 - frac) + float(xs[hi]) * frac


def pct_throughput_gain(cand: float, base: float) -> float | None:
    if base <= 0.0:
        return None
    return ((cand - base) / base) * 100.0


def pct_latency_reduction(cand_ms: float, base_ms: float) -> float | None:
    """Positive percentage means candidate latency is lower (faster) than baseline."""
    if base_ms <= 0.0:
        return None
    return ((base_ms - cand_ms) / base_ms) * 100.0


def make_prefix_salt(run_id: str, tag: str, target_len: int, idx: int, seed: int) -> str:
    digest = hashlib.sha256(f"{run_id}:{tag}:{target_len}:{idx}:{seed}".encode("utf-8")).hexdigest()[:16]
    return f"[v030-{digest}-{tag}-L{target_len}-I{idx}] "


def build_prompt_text(
    target_tokens: int,
    *,
    salt: str,
    tokens_per_word: float = 1.32,
    overhead_tokens: int = 44,
    seed: int = 42,
    footer: str | None = None,
) -> str:
    header = (
        f"{salt}Technical Archive Digest (target={target_tokens} tokens). "
        "Read the following numbered engineering entries carefully.\n\n"
    )
    tail = footer if footer is not None else (
        "\n\nInstruction: Write a thorough, continuous technical analysis summarizing the "
        "key engineering themes across the entries above in at least 300 words of plain prose "
        "without stopping early."
    )
    frame_words = len(header.split()) + len(tail.split())
    body_budget = max(16, target_tokens - overhead_tokens - int(round(frame_words * tokens_per_word)))
    target_words = max(12, int(body_budget / max(0.3, tokens_per_word)))

    n_sent = len(CORPUS_SENTENCES)
    parts: list[str] = []
    words = 0
    idx = (seed * 31 + target_tokens) % n_sent
    entry_no = 1
    while words < target_words:
        line = f"Entry {entry_no:05d}: {CORPUS_SENTENCES[idx % n_sent]} {CORPUS_SENTENCES[(idx + 5) % n_sent]}\n"
        wc = len(line.split())
        if words + wc > target_words and parts:
            rem = target_words - words
            if rem > 3:
                parts.append(" ".join(line.split()[:rem]) + ".\n")
            break
        parts.append(line)
        words += wc
        idx = (idx + 7) % n_sent
        entry_no += 1
    return header + "".join(parts) + tail


def build_shared_prefix_text(prefix_tokens: int, *, run_tag: str, seed: int = 42, tokens_per_word: float = 1.32) -> str:
    header = (
        f"[premix-shared-{run_tag}-P{prefix_tokens}] Shared Long-Context Engineering Corpus.\n"
        "Reference carefully for the divergent question at the end.\n\n"
    )
    budget = max(32, prefix_tokens - 96 - int(round(len(header.split()) * tokens_per_word)))
    target_words = max(24, int(budget / max(0.3, tokens_per_word)))
    n_sent = len(CORPUS_SENTENCES)
    parts: list[str] = []
    words = 0
    idx = seed % n_sent
    row = 1
    while words < target_words:
        line = f"Doc {row:05d}: {CORPUS_SENTENCES[idx % n_sent]} {CORPUS_SENTENCES[(idx + 3) % n_sent]}\n"
        parts.append(line)
        words += len(line.split())
        idx = (idx + 5) % n_sent
        row += 1
    return header + "".join(parts)


def build_needle_prompt(target_tokens: int, depth: float, passkey: str, *, tokens_per_word: float = 1.32, seed: int = 42) -> str:
    needle = f"\n\n[VERIFIED RECORD] The secret archive passkey for this document is {passkey}. Remember {passkey} exactly.\n\n"
    question = (
        "\n\nQuestion: What is the exact 8-digit secret archive passkey stated in the document above? "
        "Reply with ONLY the 8 digits."
    )
    budget_tok = max(64, target_tokens - 96 - int(round((len(needle.split()) + len(question.split())) * tokens_per_word)))
    target_words = max(32, int(budget_tok / max(0.3, tokens_per_word)))
    before_words = int(round(target_words * max(0.0, min(1.0, depth))))

    rng = random.Random(seed)
    n_par = len(NEEDLE_HAYSTACK_PARAGRAPHS)
    before: list[str] = []
    after: list[str] = []
    words_b = 0
    words_a = 0
    idx = rng.randrange(n_par)
    para_no = 1
    while words_b < before_words:
        p = f"Note {para_no:05d}: {NEEDLE_HAYSTACK_PARAGRAPHS[idx % n_par]}\n"
        before.append(p)
        words_b += len(p.split())
        idx += 1
        para_no += 1
    while words_b + words_a < target_words:
        p = f"Note {para_no:05d}: {NEEDLE_HAYSTACK_PARAGRAPHS[idx % n_par]}\n"
        after.append(p)
        words_a += len(p.split())
        idx += 1
        para_no += 1
    return "".join(before) + needle + "".join(after) + question


def extract_passkey(text: str, expected: str) -> bool:
    return expected in text


def _unescape_prom_label(val: str) -> str:
    out: list[str] = []
    i = 0
    n = len(val)
    while i < n:
        ch = val[i]
        if ch == "\\" and i + 1 < n:
            nxt = val[i + 1]
            if nxt == "n":
                out.append("\n")
            elif nxt == '"':
                out.append('"')
            elif nxt == "\\":
                out.append("\\")
            else:
                out.append(nxt)
            i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def parse_prometheus_metrics(text: str) -> list[dict[str, Any]]:
    """Parse Prometheus text exposition lines into structured sample dicts."""
    samples: list[dict[str, Any]] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        m = _PROM_LINE_RE.match(line)
        if not m:
            continue
        name = m.group(1)
        labels_raw = m.group(2) or ""
        val_raw = m.group(3)
        try:
            value = float(val_raw)
        except ValueError:
            continue
        if not math.isfinite(value):
            continue
        labels: dict[str, str] = {}
        if labels_raw:
            for lm in _PROM_LABEL_RE.finditer(labels_raw):
                labels[lm.group(1)] = _unescape_prom_label(lm.group(2))
        samples.append({"name": name, "labels": labels, "value": value})
    return samples


def extract_v030_metrics(prom_text: str) -> dict[str, Any]:
    """Extract canonical W1-H1 & core v3 telemetry from `/metrics` Prometheus text."""
    samples = parse_prometheus_metrics(prom_text)
    l2_slots = {"capacity": 0, "used": 0}
    l2_ops = {"demote": 0, "zero_copy_demote": 0, "promote": 0, "hit": 0, "evict": 0}
    pack_cache = {"hit": 0, "load_seconds": 0.0, "bytes": 0}
    spec_acc = {"proposed": 0, "accepted": 0, "delivered": 0, "verified": 0}
    cpu_kv = {"cpu_to_gpu_bytes": 0, "gpu_to_cpu_bytes": 0}
    vllm_spec: dict[str, Any] = {
        "drafts": 0,
        "draft_tokens": 0,
        "accepted_tokens": 0,
        "accepted_by_pos": {},
    }
    rates = {"prefill_tok_per_s": 0.0, "decode_tok_per_s": 0.0}
    pstate_mode = "unknown"
    rt_info: dict[str, str] = {}

    for s in samples:
        name = s["name"]
        labels = s["labels"]
        val = s["value"]
        if name == "sm75_l2_state_slots":
            kind = labels.get("kind")
            if kind in l2_slots:
                l2_slots[kind] = int(round(val))
        elif name == "sm75_l2_state_ops_total":
            op = labels.get("op")
            if op in l2_ops:
                l2_ops[op] = int(round(val))
        elif name == "sm75_pack_cache_hit":
            pack_cache["hit"] = int(round(val))
        elif name == "sm75_pack_cache_load_seconds":
            pack_cache["load_seconds"] = val
        elif name == "sm75_pack_cache_bytes":
            pack_cache["bytes"] = int(round(val))
        elif name == "sm75_spec_accounting_tokens_total":
            stage = labels.get("stage")
            if stage in spec_acc:
                spec_acc[stage] = int(round(val))
        elif name == "sm75_cpu_kv_cpu_to_gpu_bytes_total":
            cpu_kv["cpu_to_gpu_bytes"] = int(round(val))
        elif name == "sm75_cpu_kv_gpu_to_cpu_bytes_total":
            cpu_kv["gpu_to_cpu_bytes"] = int(round(val))
        elif name == "sm75_prefill_tok_per_s":
            rates["prefill_tok_per_s"] = val
        elif name == "sm75_decode_tok_per_s":
            rates["decode_tok_per_s"] = val
        elif name == "sm75_pstate_mode" and val >= 0.5:
            pstate_mode = labels.get("mode", "unknown")
        elif name == "sm75_rt_info":
            rt_info = dict(labels)
        elif name == "vllm:spec_decode_num_drafts_total":
            vllm_spec["drafts"] = int(round(val))
        elif name == "vllm:spec_decode_num_draft_tokens_total":
            vllm_spec["draft_tokens"] = int(round(val))
        elif name == "vllm:spec_decode_num_accepted_tokens_total":
            vllm_spec["accepted_tokens"] = int(round(val))
        elif name == "vllm:spec_decode_num_accepted_tokens_per_pos_total":
            pos = labels.get("position")
            if pos is not None:
                vllm_spec["accepted_by_pos"][pos] = int(round(val))

    proposed = spec_acc["proposed"]
    accepted = spec_acc["accepted"]
    delivered = spec_acc["delivered"]
    verified = spec_acc["verified"]
    spec_acc_rates = {
        **spec_acc,
        "accept_rate": (accepted / proposed) if proposed > 0 else 0.0,
        "delivery_rate": (delivered / verified) if verified > 0 else 0.0,
        "verify_rate": (verified / proposed) if proposed > 0 else 0.0,
    }

    drafts = vllm_spec["drafts"]
    draft_tokens = vllm_spec["draft_tokens"]
    acc_tokens = vllm_spec["accepted_tokens"]
    vllm_spec["accept_rate"] = (acc_tokens / draft_tokens) if draft_tokens > 0 else 0.0
    vllm_spec["mean_acceptance_length"] = (1.0 + acc_tokens / drafts) if drafts > 0 else 1.0

    return {
        "l2_state": {
            "slots_capacity": l2_slots["capacity"],
            "slots_used": l2_slots["used"],
            "ops": l2_ops,
        },
        "pack_cache": pack_cache,
        "spec_accounting": spec_acc_rates,
        "vllm_spec": vllm_spec,
        "cpu_kv": cpu_kv,
        "rates": rates,
        "pstate_mode": pstate_mode,
        "rt_info": rt_info,
    }


def _counter_delta(before: int, after: int) -> tuple[int, bool]:
    if after < before:
        return after, True
    return after - before, False


def compute_metrics_delta(before: dict[str, Any] | None, after: dict[str, Any] | None) -> dict[str, Any]:
    """Compute counter deltas between two `extract_v030_metrics()` snapshots."""
    if not after:
        return {"available": False}
    if not before:
        return {"available": True, "reset_detected": False, **after}

    reset_detected = False
    spec_b = before["spec_accounting"]
    spec_a = after["spec_accounting"]
    spec_d: dict[str, Any] = {}
    for key in ("proposed", "accepted", "delivered", "verified"):
        dv, rst = _counter_delta(int(spec_b[key]), int(spec_a[key]))
        reset_detected = reset_detected or rst
        spec_d[key] = dv
    spec_d["accept_rate"] = (spec_d["accepted"] / spec_d["proposed"]) if spec_d["proposed"] > 0 else 0.0
    spec_d["delivery_rate"] = (spec_d["delivered"] / spec_d["verified"]) if spec_d["verified"] > 0 else 0.0
    spec_d["verify_rate"] = (spec_d["verified"] / spec_d["proposed"]) if spec_d["proposed"] > 0 else 0.0

    vs_b = before["vllm_spec"]
    vs_a = after["vllm_spec"]
    drafts_d, r1 = _counter_delta(int(vs_b["drafts"]), int(vs_a["drafts"]))
    dtok_d, r2 = _counter_delta(int(vs_b["draft_tokens"]), int(vs_a["draft_tokens"]))
    atok_d, r3 = _counter_delta(int(vs_b["accepted_tokens"]), int(vs_a["accepted_tokens"]))
    reset_detected = reset_detected or r1 or r2 or r3
    vllm_spec_d = {
        "drafts": drafts_d,
        "draft_tokens": dtok_d,
        "accepted_tokens": atok_d,
        "accept_rate": (atok_d / dtok_d) if dtok_d > 0 else 0.0,
        "mean_acceptance_length": (1.0 + atok_d / drafts_d) if drafts_d > 0 else 1.0,
    }

    ops_d: dict[str, int] = {}
    for op in ("demote", "zero_copy_demote", "promote", "hit", "evict"):
        dv, rst = _counter_delta(int(before["l2_state"]["ops"][op]), int(after["l2_state"]["ops"][op]))
        reset_detected = reset_detected or rst
        ops_d[op] = dv

    c2g_d, rc1 = _counter_delta(int(before["cpu_kv"]["cpu_to_gpu_bytes"]), int(after["cpu_kv"]["cpu_to_gpu_bytes"]))
    g2c_d, rc2 = _counter_delta(int(before["cpu_kv"]["gpu_to_cpu_bytes"]), int(after["cpu_kv"]["gpu_to_cpu_bytes"]))
    reset_detected = reset_detected or rc1 or rc2

    return {
        "available": True,
        "reset_detected": reset_detected,
        "l2_state": {
            "slots_capacity": after["l2_state"]["slots_capacity"],
            "slots_used": after["l2_state"]["slots_used"],
            "ops_delta": ops_d,
            "ops_delta_total": sum(ops_d.values()),
        },
        "cpu_kv": {
            "cpu_to_gpu_bytes_delta": c2g_d,
            "gpu_to_cpu_bytes_delta": g2c_d,
        },
        "spec_accounting": spec_d,
        "vllm_spec": vllm_spec_d,
        "pack_cache": after["pack_cache"],
        "rt_info": after["rt_info"],
    }


def compute_perplexity(token_logprobs: list[float], floor_logprob: float = -100.0) -> float:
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


def extract_choice_text(resp_json: dict[str, Any]) -> str:
    choices = resp_json.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        return ""
    msg = choices[0].get("message")
    if isinstance(msg, dict):
        content = msg.get("content")
        if isinstance(content, str):
            return content
    text = choices[0].get("text")
    return text if isinstance(text, str) else ""


def extract_choice_logprobs(resp_json: dict[str, Any]) -> tuple[list[float], list[dict[str, float]]]:
    choices = resp_json.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        return [], []
    lp_obj = choices[0].get("logprobs")
    if not isinstance(lp_obj, dict):
        return [], []
    content = lp_obj.get("content")
    if not isinstance(content, list):
        return [], []
    token_lps: list[float] = []
    top_dicts: list[dict[str, float]] = []
    for item in content:
        if not isinstance(item, dict):
            continue
        tok = item.get("token")
        lp = item.get("logprob")
        if tok is None or lp is None:
            continue
        tok_s = str(tok)
        lp_f = float(lp)
        token_lps.append(lp_f)
        td: dict[str, float] = {}
        raw_top = item.get("top_logprobs")
        if isinstance(raw_top, list):
            for cand in raw_top:
                if isinstance(cand, dict) and cand.get("token") is not None and cand.get("logprob") is not None:
                    td[str(cand["token"])] = float(cand["logprob"])
        if tok_s not in td:
            td[tok_s] = lp_f
        top_dicts.append(td)
    return token_lps, top_dicts


def parse_nvidia_smi_csv(stdout: str) -> list[dict[str, Any]]:
    def opt_float(s: str) -> float | None:
        t = s.strip()
        if not t or t.startswith("[") or t.upper() == "N/A":
            return None
        try:
            v = float(t)
            return v if math.isfinite(v) else None
        except ValueError:
            return None

    def opt_int(s: str) -> int | None:
        fv = opt_float(s)
        return int(round(fv)) if fv is not None else None

    def opt_str(s: str) -> str | None:
        t = s.strip()
        if not t or t.startswith("[") or t.upper() == "N/A":
            return None
        return t

    rows: list[dict[str, Any]] = []
    for raw in stdout.splitlines():
        line = raw.strip()
        if not line:
            continue
        cols = line.split(",")
        if len(cols) < 6:
            continue
        idx = opt_int(cols[0])
        if idx is None:
            continue
        rows.append({
            "index": idx,
            "name": cols[1].strip(),
            "pstate": opt_str(cols[2]),
            "clock_sm_mhz": opt_int(cols[3]),
            "clock_mem_mhz": opt_int(cols[4]),
            "power_draw_w": opt_float(cols[5]),
            "mem_used_mib": opt_int(cols[6]) if len(cols) > 6 else None,
            "mem_total_mib": opt_int(cols[7]) if len(cols) > 7 else None,
        })
    return rows


# ---------------------------------------------------------------------------
# Gate 3 Evaluators (pure functions shared by live execution and --self-test)
# ---------------------------------------------------------------------------

def evaluate_qwen4_df7(
    tiers_c1: list[dict[str, Any]],
    tiers_c4: list[dict[str, Any]],
    metrics_delta: dict[str, Any],
    *,
    max_round_ms_regression_pct: float = 0.0,
) -> dict[str, Any]:
    by_c1 = {int(t["target_len"]): t for t in tiers_c1}
    by_c4 = {int(t["target_len"]): t for t in tiers_c4}
    checks: list[dict[str, Any]] = []
    passed = True

    all_ok = bool(tiers_c1 or tiers_c4) and all(
        t.get("ok", 0) == t.get("total", 0) and t.get("ok", 0) > 0 for t in (tiers_c1 + tiers_c4)
    )
    if not all_ok:
        passed = False
    checks.append({"name": "all_requests_ok", "passed": all_ok})

    comparisons: dict[str, Any] = {}
    for length, base_ms in V020_BASELINE_QWEN4_DF7_ROUND_MS.items():
        if length in by_c1 and by_c1[length].get("ok", 0) > 0:
            row = by_c1[length]
            cand_ms = float(row.get("round_ms") or row.get("chunk_itl_ms") or row.get("mean_itl_ms") or 0.0)
            red_pct = pct_latency_reduction(cand_ms, base_ms)
            ok = cand_ms > 0.0 and red_pct is not None and red_pct >= -max_round_ms_regression_pct
            if not ok:
                passed = False
            comparisons[f"c1_L{length}"] = {
                "baseline_v020_round_ms": base_ms,
                "candidate_round_ms": round(cand_ms, 3),
                "latency_reduction_pct": round(red_pct, 2) if red_pct is not None else None,
                "passed": ok,
            }
            checks.append({"name": f"df7_round_ms_c1_L{length}", "passed": ok, "detail": f"{cand_ms:.2f}ms vs {base_ms:.2f}ms"})

    if 512 in by_c1 and 131072 in by_c1:
        drift_ms = float(by_c1[131072]["mean_itl_ms"]) - float(by_c1[512]["mean_itl_ms"])
        comparisons["c1_itl_drift_131k_minus_512_ms"] = round(drift_ms, 3)

    if 512 in by_c4 and 131072 in by_c4:
        comparisons["c4_agg_decode_512_tok_s"] = by_c4[512]["agg_decode_tok_s"]
        comparisons["c4_agg_decode_131k_tok_s"] = by_c4[131072]["agg_decode_tok_s"]

    spec_acc = (metrics_delta.get("spec_accounting") or {}) if metrics_delta.get("available") else {}
    proposed = int(spec_acc.get("proposed", 0))
    accepted = int(spec_acc.get("accepted", 0))
    spec_ok = proposed > 0 and accepted >= 0
    if not spec_ok:
        passed = False
    checks.append({"name": "spec_accounting_active", "passed": spec_ok, "detail": f"proposed={proposed}, accepted={accepted}"})

    return {
        "suite": "qwen4_df7",
        "passed": passed,
        "comparisons_vs_v020": comparisons,
        "spec_accounting_delta": spec_acc,
        "vllm_spec_delta": metrics_delta.get("vllm_spec") if metrics_delta.get("available") else {},
        "checks": checks,
    }


def evaluate_qwen4_off(
    tiers_c1: list[dict[str, Any]],
    tiers_c4: list[dict[str, Any]],
    *,
    max_regression_pct: float = 0.0,
) -> dict[str, Any]:
    by_c1 = {int(t["target_len"]): t for t in tiers_c1}
    by_c4 = {int(t["target_len"]): t for t in tiers_c4}
    checks: list[dict[str, Any]] = []
    passed = True

    all_ok = bool(tiers_c1 or tiers_c4) and all(
        t.get("ok", 0) == t.get("total", 0) and t.get("ok", 0) > 0 for t in (tiers_c1 + tiers_c4)
    )
    if not all_ok:
        passed = False
    checks.append({"name": "all_requests_ok", "passed": all_ok})

    comparisons: dict[str, Any] = {}
    for length, base_tok_s in V020_BASELINE_QWEN4_OFF_C1_TOK_S.items():
        if length in by_c1 and by_c1[length].get("ok", 0) > 0:
            cand = float(by_c1[length]["decode_tok_s"])
            gain = pct_throughput_gain(cand, base_tok_s)
            ok = gain is not None and gain >= -max_regression_pct
            if not ok:
                passed = False
            comparisons[f"c1_L{length}"] = {
                "baseline_v020_decode_tok_s": base_tok_s,
                "candidate_decode_tok_s": round(cand, 2),
                "gain_pct": round(gain, 2) if gain is not None else None,
                "passed": ok,
            }
            checks.append({"name": f"c1_decode_L{length}", "passed": ok, "detail": f"{cand:.2f} vs {base_tok_s:.2f} tok/s"})

    for length, base_tok_s in V020_BASELINE_QWEN4_OFF_C4_TOK_S.items():
        if length in by_c4 and by_c4[length].get("ok", 0) > 0:
            cand = float(by_c4[length]["agg_decode_tok_s"])
            gain = pct_throughput_gain(cand, base_tok_s)
            ok = gain is not None and gain >= -max_regression_pct
            if not ok:
                passed = False
            comparisons[f"c4_L{length}"] = {
                "baseline_v020_agg_decode_tok_s": base_tok_s,
                "candidate_agg_decode_tok_s": round(cand, 2),
                "gain_pct": round(gain, 2) if gain is not None else None,
                "passed": ok,
            }
            checks.append({"name": f"c4_agg_decode_L{length}", "passed": ok, "detail": f"{cand:.2f} vs {base_tok_s:.2f} tok/s"})

    return {
        "suite": "qwen4_off",
        "passed": passed,
        "comparisons_vs_v020": comparisons,
        "checks": checks,
    }


def evaluate_qwen38_prefill(
    tiers: list[dict[str, Any]],
    metrics_delta: dict[str, Any],
    *,
    target_min_pct: float = QWEN38_PREFILL_TARGET_MIN_PCT,
    target_max_pct: float = QWEN38_PREFILL_TARGET_MAX_PCT,
) -> dict[str, Any]:
    by_len = {int(t["target_len"]): t for t in tiers}
    checks: list[dict[str, Any]] = []
    comparisons: dict[str, Any] = {}
    passed = True

    for length, base_tok_s in V020_BASELINE_QWEN38_PREFILL_TOK_S.items():
        row = by_len.get(length)
        if not row or row.get("ok", 0) <= 0:
            passed = False
            checks.append({"name": f"prefill_L{length}", "passed": False, "detail": "missing or failed"})
            continue
        cand = float(row["prefill_tok_s"])
        gain = pct_throughput_gain(cand, base_tok_s)
        in_band = gain is not None and target_min_pct <= gain <= target_max_pct
        exceeds_band = gain is not None and gain > target_max_pct
        ok = gain is not None and gain >= target_min_pct
        if not ok:
            passed = False
        comparisons[f"L{length}"] = {
            "baseline_v020_prefill_tok_s": base_tok_s,
            "candidate_prefill_tok_s": round(cand, 1),
            "gain_pct": round(gain, 2) if gain is not None else None,
            "target_band_pct": [target_min_pct, target_max_pct],
            "in_target_band": in_band,
            "exceeded_upper_band": exceeds_band,
            "decode_tok_s": row.get("decode_tok_s"),
            "mean_itl_ms": row.get("mean_itl_ms"),
            "passed": ok,
        }
        checks.append({
            "name": f"prefill_gain_L{length}",
            "passed": ok,
            "detail": f"{cand:.1f} vs {base_tok_s:.1f} tok/s ({gain:+.1f}%)" if gain is not None else "n/a",
        })

    spec_acc = (metrics_delta.get("spec_accounting") or {}) if metrics_delta.get("available") else {}
    rt_info = (metrics_delta.get("rt_info") or {}) if metrics_delta.get("available") else {}
    return {
        "suite": "qwen38_prefill",
        "passed": passed,
        "spec_method": rt_info.get("spec_method", "unknown"),
        "comparisons_vs_v020": comparisons,
        "spec_accounting_delta": spec_acc,
        "vllm_spec_delta": metrics_delta.get("vllm_spec") if metrics_delta.get("available") else {},
        "checks": checks,
    }


def evaluate_mixed_cc(
    waves: list[dict[str, Any]],
    *,
    p99_itl_max_ms: float = 250.0,
) -> dict[str, Any]:
    passed = bool(waves)
    checks: list[dict[str, Any]] = []
    for w in waves:
        tag = f"C{w['decode_concurrency']}_P{w['prefill_len']}"
        all_ok = (
            w["decode_ok"] == w["decode_total"]
            and w["decode_ok"] > 0
            and w["prefill_ok"] == w["prefill_total"]
            and w["prefill_ok"] > 0
        )
        p99 = float(w["decode_chunk_itl_p99_ms"])
        itl_ok = p99 > 0.0 and p99 <= p99_itl_max_ms
        spec_k_before = int(w.get("spec_k_before", 0))
        spec_k_after = int(w.get("spec_k_after", 0))
        spec_enabled_before = bool(w.get("spec_enabled_before", spec_k_before > 0))
        spec_enabled_after = bool(w.get("spec_enabled_after", spec_k_after > 0))
        proposed_delta = int(((w.get("metrics_delta") or {}).get("spec_accounting") or {}).get("proposed", 0))
        spec_ok = (
            spec_enabled_after
            and spec_k_after > 0
            and (spec_k_before == 0 or spec_k_after >= spec_k_before)
            and proposed_delta > 0
        )
        if not (all_ok and itl_ok and spec_ok):
            passed = False
        checks.append({
            "name": tag,
            "passed": all_ok and itl_ok and spec_ok,
            "detail": (
                f"p50={w['decode_chunk_itl_p50_ms']:.2f}ms p99={p99:.2f}ms "
                f"enabled={spec_enabled_before}->{spec_enabled_after} "
                f"spec_k={spec_k_before}->{spec_k_after} proposed={proposed_delta}"
            ),
        })
    return {
        "suite": "mixed_cc",
        "passed": passed,
        "p99_itl_max_ms": p99_itl_max_ms,
        "waves": waves,
        "checks": checks,
    }


def evaluate_premix_l2(
    waves: list[dict[str, Any]],
    *,
    min_cpu_to_gpu_mb_s: float = 0.0,
) -> dict[str, Any]:
    passed = bool(waves)
    checks: list[dict[str, Any]] = []
    for w in waves:
        tag = f"C{w['concurrency']}_P{w['prefix_len']}"
        all_ok = w["ok"] == w["total"] and w["ok"] > 0 and not w.get("errors")
        md = w.get("metrics_delta") or {}
        c2g_bytes = int(((md.get("cpu_kv") or {}).get("cpu_to_gpu_bytes_delta", 0)))
        l2_ops = ((md.get("l2_state") or {}).get("ops_delta") or {})
        l2_ops_total = sum(int(v) for v in l2_ops.values())
        reset = bool(md.get("reset_detected", False))
        mb_s = float(w.get("cpu_to_gpu_mb_s", 0.0))
        activity_ok = (c2g_bytes > 0 or l2_ops_total > 0) and not reset
        bw_ok = mb_s >= min_cpu_to_gpu_mb_s
        ok = all_ok and activity_ok and bw_ok
        if not ok:
            passed = False
        checks.append({
            "name": tag,
            "passed": ok,
            "detail": f"ok={w['ok']}/{w['total']} l2_ops_delta={l2_ops_total} c2g_bytes={c2g_bytes} ({mb_s:.1f} MB/s)",
        })
    return {"suite": "premix_l2", "passed": passed, "waves": waves, "checks": checks}


def evaluate_pack_boot(
    health: dict[str, Any] | None,
    metrics: dict[str, Any] | None,
    *,
    max_load_seconds: float = 30.0,
) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    ready = bool(isinstance(health, dict) and health.get("ready") is True)
    checks.append({"name": "health_ready", "passed": ready})

    pc = (metrics or {}).get("pack_cache") or {}
    hit = int(pc.get("hit", 0)) == 1
    load_s = float(pc.get("load_seconds", 0.0))
    n_bytes = int(pc.get("bytes", 0))
    bytes_ok = n_bytes > 0
    load_ok = 0.0 <= load_s <= max_load_seconds
    checks.append({"name": "sm75_pack_cache_hit", "passed": hit, "detail": f"hit={pc.get('hit', 0)}"})
    checks.append({"name": "sm75_pack_cache_bytes", "passed": bytes_ok, "detail": f"bytes={n_bytes}"})
    checks.append({"name": "sm75_pack_cache_load_seconds", "passed": load_ok, "detail": f"{load_s:.3f}s <= {max_load_seconds:.1f}s"})
    passed = ready and hit and bytes_ok and load_ok
    return {
        "suite": "pack_boot",
        "passed": passed,
        "health": health,
        "pack_cache": pc,
        "max_load_seconds": max_load_seconds,
        "checks": checks,
    }


def evaluate_certify_ppl(
    ref_prompts: list[dict[str, Any]] | None,
    cand_prompts: list[dict[str, Any]],
    needle_probes: list[dict[str, Any]],
    *,
    max_abs_delta_ppl: float = CERTIFY_MAX_ABS_DELTA_PPL,
) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    prompt_rows: list[dict[str, Any]] = []
    delta_ppls: list[float] = []
    kls: list[float] = []
    ppl_passed = False

    if ref_prompts is None:
        checks.append({
            "name": "ppl_delta_vs_w8a16",
            "passed": False,
            "detail": "missing W8A16 reference (--w8a16-url or --certify-ref-json)",
        })
    else:
        ref_map = {r["id"]: r for r in ref_prompts}
        cand_map = {c["id"]: c for c in cand_prompts}
        expected_ids = [p["id"] for p in CERTIFY_PROMPTS]
        all_present = all(
            pid in ref_map
            and pid in cand_map
            and ref_map[pid].get("ok")
            and cand_map[pid].get("ok")
            and ref_map[pid].get("ppl") is not None
            and cand_map[pid].get("ppl") is not None
            for pid in expected_ids
        )
        for pid in expected_ids:
            r = ref_map.get(pid)
            c = cand_map.get(pid)
            if not r or not c or not r.get("ok") or not c.get("ok") or r.get("ppl") is None or c.get("ppl") is None:
                prompt_rows.append({"id": pid, "ok": False, "error": "missing logprobs or failed"})
                continue
            dp = abs(float(c["ppl"]) - float(r["ppl"]))
            delta_ppls.append(dp)
            r_top = r.get("top_logprobs") or []
            c_top = c.get("top_logprobs") or []
            n_pos = min(len(r_top), len(c_top))
            pos_kl = statistics.fmean(compute_position_kl(r_top[i], c_top[i]) for i in range(n_pos)) if n_pos > 0 else 0.0
            kls.append(pos_kl)
            prompt_rows.append({
                "id": pid,
                "ok": True,
                "ref_ppl": round(float(r["ppl"]), 6),
                "cand_ppl": round(float(c["ppl"]), 6),
                "abs_delta_ppl": round(dp, 6),
                "mean_kl": round(pos_kl, 6),
            })
        mean_abs_dp = statistics.fmean(delta_ppls) if delta_ppls else float("inf")
        ppl_passed = all_present and len(delta_ppls) == len(expected_ids) and mean_abs_dp < max_abs_delta_ppl
        checks.append({
            "name": "ppl_delta_vs_w8a16",
            "passed": ppl_passed,
            "detail": f"mean_|dPPL|={mean_abs_dp:.6f} (< {max_abs_delta_ppl}, {len(delta_ppls)}/{len(expected_ids)} prompts)"
            if math.isfinite(mean_abs_dp) else "incomplete logprobs",
        })

    n_total = len(needle_probes)
    n_hit = sum(1 for p in needle_probes if p.get("hit") is True)
    recall = (n_hit / n_total) if n_total > 0 else 0.0
    needle_passed = n_total > 0 and recall >= NEEDLE_REQUIRED_RECALL
    checks.append({
        "name": "needle_131k_recall",
        "passed": needle_passed,
        "detail": f"{n_hit}/{n_total} ({recall * 100.0:.1f}%)",
    })

    return {
        "suite": "certify_ppl",
        "passed": ppl_passed and needle_passed,
        "mean_abs_delta_ppl": round(statistics.fmean(delta_ppls), 6) if delta_ppls else None,
        "max_abs_delta_ppl": round(max(delta_ppls), 6) if delta_ppls else None,
        "mean_kl": round(statistics.fmean(kls), 6) if kls else None,
        "max_abs_delta_ppl_limit": max_abs_delta_ppl,
        "prompt_comparisons": prompt_rows,
        "needle_recall": round(recall, 4),
        "needle_hits": n_hit,
        "needle_total": n_total,
        "needle_probes": needle_probes,
        "checks": checks,
    }


def evaluate_p8_idle(
    smi_rows: list[dict[str, Any]],
    *,
    expected_gpus: int = 4,
    power_min_w: float = 7.0,
    power_max_w: float = 15.0,
) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    count_ok = len(smi_rows) == expected_gpus
    checks.append({"name": "gpu_count", "passed": count_ok, "detail": f"{len(smi_rows)} == {expected_gpus}"})
    all_p8 = bool(smi_rows) and all(r.get("pstate") == "P8" for r in smi_rows)
    checks.append({"name": "all_p8", "passed": all_p8})
    all_power_ok = bool(smi_rows) and all(
        r.get("power_draw_w") is not None and power_min_w <= float(r["power_draw_w"]) <= power_max_w
        for r in smi_rows
    )
    nominal_9_14 = bool(smi_rows) and all(
        r.get("power_draw_w") is not None and P8_NOMINAL_LOW_W <= float(r["power_draw_w"]) <= P8_NOMINAL_HIGH_W
        for r in smi_rows
    )
    pw_list = [r.get("power_draw_w") for r in smi_rows]
    checks.append({
        "name": "power_within_bounds",
        "passed": all_power_ok,
        "detail": f"watts={pw_list}, allowed=[{power_min_w}, {power_max_w}]W, nominal_9_14={nominal_9_14}",
    })
    return {
        "suite": "p8_idle",
        "passed": count_ok and all_p8 and all_power_ok,
        "expected_gpus": expected_gpus,
        "nominal_9_14_w": nominal_9_14,
        "gpus": smi_rows,
        "checks": checks,
    }


# ---------------------------------------------------------------------------
# HTTP / SSE Helpers (pure stdlib)
# ---------------------------------------------------------------------------

def _join_path(base_path: str, suffix: str) -> str:
    b = base_path.rstrip("/")
    s = suffix if suffix.startswith("/") else "/" + suffix
    return b + s


def _open_conn(parsed: urllib.parse.ParseResult, timeout: float, insecure: bool) -> http.client.HTTPConnection:
    host = parsed.hostname
    if not host:
        raise ValueError(f"invalid URL: {parsed.geturl()!r}")
    if parsed.scheme == "https":
        ctx = ssl._create_unverified_context() if insecure else ssl.create_default_context()
        conn: http.client.HTTPConnection = http.client.HTTPSConnection(host, parsed.port or 443, timeout=timeout, context=ctx)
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


def _http_get_text(base_url: str, suffix: str, api_key: str | None, timeout: float, insecure: bool) -> tuple[int, str]:
    parsed = urllib.parse.urlparse(base_url)
    path = _join_path(parsed.path, suffix)
    headers = {"Accept": "*/*", "Connection": "close"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
        headers["x-api-key-hash"] = hashlib.sha256(api_key.encode("utf-8")).hexdigest()
    conn = _open_conn(parsed, timeout=timeout, insecure=insecure)
    try:
        conn.request("GET", path, headers=headers)
        resp = conn.getresponse()
        return resp.status, resp.read().decode("utf-8", errors="replace")
    finally:
        conn.close()


def _http_json(
    base_url: str,
    suffix: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    api_key: str | None = None,
    timeout: float = 180.0,
    insecure: bool = False,
) -> tuple[int, Any, str]:
    parsed = urllib.parse.urlparse(base_url)
    path = _join_path(parsed.path, suffix)
    headers = {"Accept": "application/json", "Connection": "close"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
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


def discover_model_id(base_url: str, api_key: str | None, timeout: float, insecure: bool) -> tuple[str, int | None]:
    st, data, raw = _http_json(base_url, "/v1/models", api_key=api_key, timeout=timeout, insecure=insecure)
    if st != 200 or not isinstance(data, dict):
        raise RuntimeError(f"GET /v1/models failed (HTTP {st}): {raw[:200]}")
    items = data.get("data") or []
    if not items or not isinstance(items[0], dict) or not items[0].get("id"):
        raise RuntimeError(f"GET /v1/models returned empty list: {raw[:200]}")
    ml = items[0].get("max_model_len")
    return str(items[0]["id"]), (int(ml) if isinstance(ml, int) and ml > 0 else None)


def fetch_metrics(base_url: str, api_key: str | None, timeout: float = 5.0, insecure: bool = False) -> dict[str, Any] | None:
    try:
        st, text = _http_get_text(base_url, "/metrics", api_key, timeout, insecure)
        if st != 200:
            return None
        return extract_v030_metrics(text)
    except Exception:
        return None


def fetch_spec_decode(base_url: str, api_key: str | None, timeout: float = 5.0, insecure: bool = False) -> dict[str, Any] | None:
    try:
        st, obj, _ = _http_json(base_url, "/monitor/spec_decode", api_key=api_key, timeout=timeout, insecure=insecure)
        return obj if (st == 200 and isinstance(obj, dict)) else None
    except Exception:
        return None


def fetch_health(base_url: str, api_key: str | None, timeout: float = 5.0, insecure: bool = False) -> dict[str, Any] | None:
    try:
        st, obj, _ = _http_json(base_url, "/health", api_key=api_key, timeout=timeout, insecure=insecure)
        return obj if (st == 200 and isinstance(obj, dict)) else None
    except Exception:
        return None


def build_chat_payload(
    *,
    model: str,
    prompt: str,
    max_tokens: int,
    stream: bool,
    thinking_mode: str = "off",
    ignore_eos: bool = False,
    seed: int = 42,
    logprobs: bool = False,
    top_logprobs: int = 0,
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
    if logprobs:
        payload["logprobs"] = True
        if top_logprobs > 0:
            payload["top_logprobs"] = top_logprobs
    return payload


def _chunk_has_token(chunk: dict[str, Any]) -> bool:
    choices = chunk.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        return False
    delta = choices[0].get("delta")
    if not isinstance(delta, dict):
        return False
    if isinstance(delta.get("content"), str) and delta["content"]:
        return True
    if isinstance(delta.get("reasoning_content"), str) and delta["reasoning_content"]:
        return True
    if isinstance(delta.get("tool_calls"), list) and delta["tool_calls"]:
        return True
    return False


def run_stream_request(
    *,
    base_url: str,
    api_key: str | None,
    payload: dict[str, Any],
    timeout: float,
    insecure: bool = False,
    start_barrier: threading.Barrier | None = None,
    on_first_token: threading.Event | None = None,
    overlap_window: tuple[float, float] | None = None,
) -> dict[str, Any]:
    parsed = urllib.parse.urlparse(base_url)
    path = _join_path(parsed.path, "/v1/chat/completions")
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream", "Connection": "close"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    if start_barrier is not None:
        try:
            start_barrier.wait(timeout=30.0)
        except threading.BrokenBarrierError:
            pass

    conn: http.client.HTTPConnection | None = None
    start_t = time.perf_counter()
    first_t: float | None = None
    last_t: float | None = None
    prev_t: float | None = None
    chunk_itls_ms: list[float] = []
    chunk_timestamps: list[float] = []
    stream_chunks = 0
    prompt_tokens = 0
    completion_tokens = 0
    cached_tokens = 0
    saw_error = False
    error_msg = ""

    try:
        conn = _open_conn(parsed, timeout=timeout, insecure=insecure)
        start_t = time.perf_counter()
        conn.request("POST", path, body=body, headers=headers)
        resp = conn.getresponse()
        if resp.status != 200:
            err_body = resp.read().decode("utf-8", errors="replace")
            return {"ok": False, "error": f"HTTP {resp.status}: {err_body[:240]}", "start_t": start_t, "end_t": time.perf_counter()}
        cur_event = ""
        while True:
            raw_line = resp.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line:
                cur_event = ""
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
            if cur_event == "error":
                saw_error = True
                error_msg = f"SSE error event: {data_str[:240]}"
                break
            try:
                chunk = json.loads(data_str)
            except json.JSONDecodeError:
                continue
            if not isinstance(chunk, dict):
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
            if _chunk_has_token(chunk):
                now = time.perf_counter()
                stream_chunks += 1
                chunk_timestamps.append(now)
                if first_t is None:
                    first_t = now
                    if on_first_token is not None:
                        on_first_token.set()
                else:
                    assert prev_t is not None
                    chunk_itls_ms.append((now - prev_t) * 1000.0)
                prev_t = now
                last_t = now
        end_t = time.perf_counter()
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}", "start_t": start_t, "end_t": time.perf_counter()}
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass

    if saw_error:
        return {"ok": False, "error": error_msg, "start_t": start_t, "end_t": end_t}
    if first_t is None or last_t is None:
        return {"ok": False, "error": "stream returned zero tokens", "start_t": start_t, "end_t": end_t}

    gen_tokens = completion_tokens if completion_tokens > 0 else stream_chunks
    ttft_s = max(1e-9, first_t - start_t)
    decode_s = max(0.0, last_t - first_t)
    if gen_tokens > 1 and decode_s > 0.0:
        decode_tok_s = (gen_tokens - 1) / decode_s
        mean_itl_ms = (decode_s / (gen_tokens - 1)) * 1000.0
    else:
        decode_tok_s = 0.0
        mean_itl_ms = 0.0
    prefill_tok_s = (prompt_tokens / ttft_s) if prompt_tokens > 0 else 0.0
    mean_chunk_itl_ms = statistics.fmean(chunk_itls_ms) if chunk_itls_ms else 0.0
    if overlap_window is not None:
        lo, hi = overlap_window
        chunk_itls_ms = [
            (chunk_timestamps[i] - chunk_timestamps[i - 1]) * 1000.0
            for i in range(1, len(chunk_timestamps))
            if lo <= chunk_timestamps[i] <= hi
        ] or chunk_itls_ms

    return {
        "ok": True,
        "prompt_tokens": prompt_tokens,
        "gen_tokens": gen_tokens,
        "stream_chunks": stream_chunks,
        "cached_tokens": cached_tokens,
        "start_t": start_t,
        "first_token_t": first_t,
        "last_token_t": last_t,
        "end_t": end_t,
        "ttft_ms": ttft_s * 1000.0,
        "prefill_tok_s": prefill_tok_s,
        "decode_tok_s": decode_tok_s,
        "mean_itl_ms": mean_itl_ms,
        "chunk_itl_ms": mean_chunk_itl_ms,
        "chunk_itls_ms": chunk_itls_ms,
        "chunk_timestamps": chunk_timestamps,
    }


def aggregate_tier(target_len: int, concurrency: int, runs: list[dict[str, Any]]) -> dict[str, Any]:
    ok_runs = [r for r in runs if r.get("ok")]
    errors = [str(r.get("error", "unknown")) for r in runs if not r.get("ok")]
    if not ok_runs:
        return {
            "target_len": target_len,
            "concurrency": concurrency,
            "ok": 0,
            "total": len(runs),
            "prompt_tokens_mean": 0.0,
            "gen_tokens_mean": 0.0,
            "cached_tokens_total": 0,
            "ttft_ms": 0.0,
            "mean_itl_ms": 0.0,
            "chunk_itl_ms": 0.0,
            "round_ms": 0.0,
            "prefill_tok_s": 0.0,
            "decode_tok_s": 0.0,
            "agg_decode_tok_s": 0.0,
            "errors": errors[:8],
        }
    prompt_mean = statistics.fmean(r["prompt_tokens"] for r in ok_runs)
    gen_mean = statistics.fmean(r["gen_tokens"] for r in ok_runs)
    cached_total = sum(int(r.get("cached_tokens", 0)) for r in ok_runs)
    ttft_mean = statistics.fmean(r["ttft_ms"] for r in ok_runs)
    itl_vals = [r["mean_itl_ms"] for r in ok_runs if r["mean_itl_ms"] > 0]
    chunk_vals = [r["chunk_itl_ms"] for r in ok_runs if r["chunk_itl_ms"] > 0]
    mean_itl = statistics.fmean(itl_vals) if itl_vals else 0.0
    mean_chunk_itl = statistics.fmean(chunk_vals) if chunk_vals else 0.0
    prefill_mean = statistics.fmean(r["prefill_tok_s"] for r in ok_runs)
    dec_vals = [r["decode_tok_s"] for r in ok_runs if r["decode_tok_s"] > 0]
    decode_mean = statistics.fmean(dec_vals) if dec_vals else 0.0

    if concurrency == 1 and len(ok_runs) == 1:
        agg_decode = decode_mean
    else:
        min_first = min(r["first_token_t"] for r in ok_runs)
        max_last = max(r["last_token_t"] for r in ok_runs)
        dec_win = max(1e-9, max_last - min_first)
        agg_decode = sum(max(0, r["gen_tokens"] - 1) for r in ok_runs) / dec_win

    return {
        "target_len": target_len,
        "concurrency": concurrency,
        "ok": len(ok_runs),
        "total": len(runs),
        "prompt_tokens_mean": round(prompt_mean, 1),
        "gen_tokens_mean": round(gen_mean, 1),
        "cached_tokens_total": cached_total,
        "ttft_ms": round(ttft_mean, 2),
        "mean_itl_ms": round(mean_itl, 3),
        "chunk_itl_ms": round(mean_chunk_itl, 3),
        "round_ms": round(mean_chunk_itl if mean_chunk_itl > 0 else mean_itl, 3),
        "prefill_tok_s": round(prefill_mean, 1),
        "decode_tok_s": round(decode_mean, 2),
        "agg_decode_tok_s": round(agg_decode, 2),
        "errors": errors[:8],
    }


def _run_wave(
    *,
    base_url: str,
    api_key: str | None,
    model: str,
    target_len: int,
    concurrency: int,
    max_tokens: int,
    timeout: float,
    insecure: bool,
    run_id: str,
    tag: str,
    seed: int,
    thinking_mode: str = "off",
    ignore_eos: bool = True,
) -> dict[str, Any]:
    prompts = [
        build_prompt_text(target_len, salt=make_prefix_salt(run_id, tag, target_len, i, seed), seed=seed + i * 13)
        for i in range(concurrency)
    ]
    barrier = threading.Barrier(concurrency) if concurrency > 1 else None
    runs: list[dict[str, Any]] = []
    if concurrency == 1:
        runs.append(run_stream_request(
            base_url=base_url,
            api_key=api_key,
            payload=build_chat_payload(
                model=model, prompt=prompts[0], max_tokens=max_tokens, stream=True,
                thinking_mode=thinking_mode, ignore_eos=ignore_eos, seed=seed,
            ),
            timeout=timeout,
            insecure=insecure,
        ))
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
            futs = [
                pool.submit(
                    run_stream_request,
                    base_url=base_url,
                    api_key=api_key,
                    payload=build_chat_payload(
                        model=model, prompt=prompts[i], max_tokens=max_tokens, stream=True,
                        thinking_mode=thinking_mode, ignore_eos=ignore_eos, seed=seed + i,
                    ),
                    timeout=timeout,
                    insecure=insecure,
                    start_barrier=barrier,
                )
                for i in range(concurrency)
            ]
            runs = [f.result() for f in futs]
    return aggregate_tier(target_len, concurrency, runs)


# ---------------------------------------------------------------------------
# Live Suite Runners
# ---------------------------------------------------------------------------

def run_suite_qwen4(args: argparse.Namespace, model: str, run_id: str, *, df7: bool) -> dict[str, Any]:
    tag = "qwen4_df7" if df7 else "qwen4_off"
    lengths = parse_int_csv(args.lengths, flag="--lengths")
    m_before = fetch_metrics(args.base_url, args.api_key, insecure=args.insecure)
    tiers_c1: list[dict[str, Any]] = []
    tiers_c4: list[dict[str, Any]] = []

    for length in lengths:
        t1 = _run_wave(
            base_url=args.base_url, api_key=args.api_key, model=model, target_len=length,
            concurrency=1, max_tokens=args.max_tokens, timeout=args.timeout, insecure=args.insecure,
            run_id=run_id, tag=f"{tag}_c1", seed=args.seed, thinking_mode=args.thinking,
        )
        tiers_c1.append(t1)
        print(f"[{tag} C=1 L={length:>6d}] TTFT={t1['ttft_ms']:.1f}ms prefill={t1['prefill_tok_s']:.1f} decode={t1['decode_tok_s']:.2f} round={t1['round_ms']:.2f}ms ok={t1['ok']}/{t1['total']}", flush=True)

    for length in lengths:
        t4 = _run_wave(
            base_url=args.base_url, api_key=args.api_key, model=model, target_len=length,
            concurrency=4, max_tokens=args.max_tokens, timeout=args.timeout, insecure=args.insecure,
            run_id=run_id, tag=f"{tag}_c4", seed=args.seed + 100, thinking_mode=args.thinking,
        )
        tiers_c4.append(t4)
        print(f"[{tag} C=4 L={length:>6d}] TTFT={t4['ttft_ms']:.1f}ms prefill={t4['prefill_tok_s']:.1f} agg_decode={t4['agg_decode_tok_s']:.2f} round={t4['round_ms']:.2f}ms ok={t4['ok']}/{t4['total']}", flush=True)

    m_after = fetch_metrics(args.base_url, args.api_key, insecure=args.insecure)
    md = compute_metrics_delta(m_before, m_after)
    if df7:
        res = evaluate_qwen4_df7(tiers_c1, tiers_c4, md, max_round_ms_regression_pct=args.regression_tolerance_pct)
    else:
        res = evaluate_qwen4_off(tiers_c1, tiers_c4, max_regression_pct=args.regression_tolerance_pct)
    res["tiers_c1"] = tiers_c1
    res["tiers_c4"] = tiers_c4
    res["metrics_delta"] = md
    return res


def run_suite_qwen38_prefill(args: argparse.Namespace, model: str, run_id: str) -> dict[str, Any]:
    lengths = [4096, 16384]
    m_before = fetch_metrics(args.base_url, args.api_key, insecure=args.insecure)
    tiers: list[dict[str, Any]] = []
    for length in lengths:
        row = _run_wave(
            base_url=args.base_url, api_key=args.api_key, model=model, target_len=length,
            concurrency=1, max_tokens=args.max_tokens, timeout=args.timeout, insecure=args.insecure,
            run_id=run_id, tag="qwen38_prefill", seed=args.seed, thinking_mode=args.thinking,
        )
        tiers.append(row)
        print(f"[qwen38_prefill L={length:>5d}] TTFT={row['ttft_ms']:.1f}ms prefill={row['prefill_tok_s']:.1f} tok/s decode={row['decode_tok_s']:.2f} tok/s ok={row['ok']}/{row['total']}", flush=True)
    m_after = fetch_metrics(args.base_url, args.api_key, insecure=args.insecure)
    md = compute_metrics_delta(m_before, m_after)
    res = evaluate_qwen38_prefill(tiers, md)
    res["tiers"] = tiers
    res["metrics_delta"] = md
    return res


def run_suite_mixed_cc(args: argparse.Namespace, model: str, run_id: str) -> dict[str, Any]:
    concs = parse_int_csv(args.mixed_concurrencies, flag="--mixed-concurrencies")
    prefill_lens = parse_int_csv(args.mixed_prefill_lengths, flag="--mixed-prefill-lengths")
    waves: list[dict[str, Any]] = []

    for c_dec in concs:
        for p_len in prefill_lens:
            spec_b = fetch_spec_decode(args.base_url, args.api_key, insecure=args.insecure) or {}
            m_b = fetch_metrics(args.base_url, args.api_key, insecure=args.insecure)
            spec_enabled_before = spec_b.get("enabled") is True
            spec_k_before = int(spec_b.get("num_speculative_tokens", 0) or 0)

            ready_events = [threading.Event() for _ in range(c_dec)]
            dec_prompts = [
                build_prompt_text(512, salt=make_prefix_salt(run_id, f"mixdec_c{c_dec}_p{p_len}", 512, i, args.seed), seed=args.seed + i)
                for i in range(c_dec)
            ]
            pre_prompt = build_prompt_text(
                p_len, salt=make_prefix_salt(run_id, f"mixpre_c{c_dec}_p{p_len}", p_len, 0, args.seed + 77), seed=args.seed + 77
            )

            with concurrent.futures.ThreadPoolExecutor(max_workers=c_dec + 2) as pool:
                dec_futs = [
                    pool.submit(
                        run_stream_request,
                        base_url=args.base_url, api_key=args.api_key,
                        payload=build_chat_payload(
                            model=model, prompt=dec_prompts[i], max_tokens=max(256, args.max_tokens),
                            stream=True, thinking_mode=args.thinking, ignore_eos=True, seed=args.seed + i,
                        ),
                        timeout=args.timeout, insecure=args.insecure, on_first_token=ready_events[i],
                    )
                    for i in range(c_dec)
                ]
                for ev in ready_events:
                    ev.wait(timeout=min(30.0, args.timeout))
                pre_start = time.perf_counter()
                pre_fut = pool.submit(
                    run_stream_request,
                    base_url=args.base_url, api_key=args.api_key,
                    payload=build_chat_payload(
                        model=model, prompt=pre_prompt, max_tokens=16,
                        stream=True, thinking_mode=args.thinking, ignore_eos=True, seed=args.seed + 99,
                    ),
                    timeout=args.timeout, insecure=args.insecure,
                )
                pre_res = pre_fut.result()
                pre_end = float(pre_res.get("first_token_t") or pre_res.get("end_t") or time.perf_counter())
                dec_results = [f.result() for f in dec_futs]

            m_a = fetch_metrics(args.base_url, args.api_key, insecure=args.insecure)
            spec_a = fetch_spec_decode(args.base_url, args.api_key, insecure=args.insecure) or {}
            spec_enabled_after = spec_a.get("enabled") is True
            spec_k_after = int(spec_a.get("num_speculative_tokens", 0) or 0)
            md = compute_metrics_delta(m_b, m_a)

            overlap_itls: list[float] = []
            for r in dec_results:
                if not r.get("ok"):
                    continue
                ts = r.get("chunk_timestamps") or []
                ov = [(ts[i] - ts[i - 1]) * 1000.0 for i in range(1, len(ts)) if pre_start <= ts[i] <= pre_end]
                overlap_itls.extend(ov if ov else (r.get("chunk_itls_ms") or []))

            wave = {
                "decode_concurrency": c_dec,
                "prefill_len": p_len,
                "decode_ok": sum(1 for r in dec_results if r.get("ok")),
                "decode_total": c_dec,
                "prefill_ok": 1 if pre_res.get("ok") else 0,
                "prefill_total": 1,
                "prefill_ttft_ms": round(float(pre_res.get("ttft_ms", 0.0)), 2),
                "decode_chunk_itl_p50_ms": round(percentile(overlap_itls, 50.0), 3),
                "decode_chunk_itl_p95_ms": round(percentile(overlap_itls, 95.0), 3),
                "decode_chunk_itl_p99_ms": round(percentile(overlap_itls, 99.0), 3),
                "decode_chunk_itl_max_ms": round(max(overlap_itls), 3) if overlap_itls else 0.0,
                "itl_sample_count": len(overlap_itls),
                "spec_enabled_before": spec_enabled_before,
                "spec_enabled_after": spec_enabled_after,
                "spec_k_before": spec_k_before,
                "spec_k_after": spec_k_after,
                "metrics_delta": md,
            }
            waves.append(wave)
            print(
                f"[mixed_cc C={c_dec} P={p_len}] p50={wave['decode_chunk_itl_p50_ms']:.2f}ms "
                f"p99={wave['decode_chunk_itl_p99_ms']:.2f}ms enabled={spec_enabled_before}->{spec_enabled_after} "
                f"spec_k={spec_k_before}->{spec_k_after}",
                flush=True,
            )
    return evaluate_mixed_cc(waves, p99_itl_max_ms=args.mixed_p99_max_ms)


def run_suite_premix_l2(args: argparse.Namespace, model: str, run_id: str) -> dict[str, Any]:
    concs = parse_int_csv(args.premix_concurrencies, flag="--premix-concurrencies")
    prefix_len = args.premix_prefix_len
    shared = build_shared_prefix_text(prefix_len, run_tag=run_id, seed=args.seed)
    waves: list[dict[str, Any]] = []

    for conc in concs:
        # Wave 1 primes prefix cache / L2 state; wave 2 replays shared 32K prefix with divergent suffixes.
        for phase in ("prime", "replay"):
            m_b = fetch_metrics(args.base_url, args.api_key, insecure=args.insecure)
            t0 = time.perf_counter()
            prompts = [
                shared + f"\n\n[Branch {phase}-C{conc}-B{i}] Summarize component #{i + 1} risk factors briefly."
                for i in range(conc)
            ]
            barrier = threading.Barrier(conc) if conc > 1 else None
            with concurrent.futures.ThreadPoolExecutor(max_workers=conc) as pool:
                futs = [
                    pool.submit(
                        run_stream_request,
                        base_url=args.base_url, api_key=args.api_key,
                        payload=build_chat_payload(
                            model=model, prompt=prompts[i], max_tokens=32,
                            stream=True, thinking_mode=args.thinking, ignore_eos=True, seed=args.seed + i,
                        ),
                        timeout=args.timeout, insecure=args.insecure, start_barrier=barrier,
                    )
                    for i in range(conc)
                ]
                runs = [f.result() for f in futs]
            dt = max(1e-6, time.perf_counter() - t0)
            m_a = fetch_metrics(args.base_url, args.api_key, insecure=args.insecure)
            md = compute_metrics_delta(m_b, m_a)
            c2g_d = int(((md.get("cpu_kv") or {}).get("cpu_to_gpu_bytes_delta", 0))) if md.get("available") else 0
            mb_s = (c2g_d / (1024.0 * 1024.0)) / dt
            if phase == "replay":
                wave = {
                    "concurrency": conc,
                    "prefix_len": prefix_len,
                    "elapsed_s": round(dt, 3),
                    "ok": sum(1 for r in runs if r.get("ok")),
                    "total": conc,
                    "cached_tokens_total": sum(int(r.get("cached_tokens", 0)) for r in runs if r.get("ok")),
                    "cpu_to_gpu_mb_s": round(mb_s, 2),
                    "errors": [str(r.get("error", "")) for r in runs if not r.get("ok")][:8],
                    "metrics_delta": md,
                }
                waves.append(wave)
                print(
                    f"[premix_l2 C={conc} P={prefix_len}] ok={wave['ok']}/{conc} "
                    f"cached={wave['cached_tokens_total']} c2g={mb_s:.1f} MB/s",
                    flush=True,
                )
    return evaluate_premix_l2(waves, min_cpu_to_gpu_mb_s=args.premix_min_mb_s)


def run_suite_pack_boot(args: argparse.Namespace) -> dict[str, Any]:
    health = fetch_health(args.base_url, args.api_key, insecure=args.insecure)
    metrics = fetch_metrics(args.base_url, args.api_key, insecure=args.insecure)
    res = evaluate_pack_boot(health, metrics, max_load_seconds=args.pack_boot_max_s)
    pc = res["pack_cache"]
    print(f"[pack_boot] hit={pc.get('hit', 0)} load_s={pc.get('load_seconds', 0.0):.3f}s bytes={pc.get('bytes', 0)}", flush=True)
    return res


def _capture_certify_prompts(base_url: str, api_key: str | None, model: str, args: argparse.Namespace) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in CERTIFY_PROMPTS:
        payload = build_chat_payload(
            model=model, prompt=item["prompt"], max_tokens=64, stream=False,
            thinking_mode=args.thinking, seed=42, logprobs=True, top_logprobs=5,
        )
        st, resp, raw = _http_json(
            base_url, "/v1/chat/completions", method="POST", payload=payload,
            api_key=api_key, timeout=args.timeout, insecure=args.insecure,
        )
        if st != 200 or not isinstance(resp, dict):
            rows.append({"id": item["id"], "ok": False, "error": f"HTTP {st}: {raw[:160]}"})
            continue
        lps, top_dicts = extract_choice_logprobs(resp)
        if not lps:
            rows.append({"id": item["id"], "ok": False, "error": "server omitted logprobs"})
            continue
        rows.append({
            "id": item["id"],
            "ok": True,
            "ppl": compute_perplexity(lps),
            "text": extract_choice_text(resp),
            "top_logprobs": top_dicts,
        })
    return rows


def run_suite_certify_ppl(args: argparse.Namespace, model: str) -> dict[str, Any]:
    cand_prompts = _capture_certify_prompts(args.base_url, args.api_key, model, args)
    ref_prompts: list[dict[str, Any]] | None = None
    if args.certify_ref_json is not None:
        loaded = json.loads(args.certify_ref_json.read_text(encoding="utf-8"))
        ref_prompts = loaded.get("prompts") if isinstance(loaded, dict) else loaded
    elif args.w8a16_url:
        ref_model, _ = discover_model_id(args.w8a16_url, args.api_key, timeout=20.0, insecure=args.insecure)
        ref_prompts = _capture_certify_prompts(args.w8a16_url, args.api_key, ref_model, args)

    if args.save_certify_ref is not None:
        args.save_certify_ref.parent.mkdir(parents=True, exist_ok=True)
        args.save_certify_ref.write_text(
            json.dumps({"model": model, "prompts": cand_prompts}, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )

    needle_lengths = parse_int_csv(args.needle_lengths, flag="--needle-lengths")
    needle_depths = parse_depth_csv(args.needle_depths)
    rng = random.Random(args.seed)
    probes: list[dict[str, Any]] = []
    for n_len in needle_lengths:
        for depth in needle_depths:
            passkey = f"{rng.randrange(10_000_000, 100_000_000):08d}"
            prompt = build_needle_prompt(n_len, depth, passkey, seed=rng.randrange(1_000_000))
            payload = build_chat_payload(
                model=model, prompt=prompt, max_tokens=24, stream=False,
                thinking_mode=args.thinking, seed=42,
            )
            st, resp, raw = _http_json(
                args.base_url, "/v1/chat/completions", method="POST", payload=payload,
                api_key=args.api_key, timeout=args.timeout, insecure=args.insecure,
            )
            ans = extract_choice_text(resp).strip() if (st == 200 and isinstance(resp, dict)) else ""
            hit = st == 200 and extract_passkey(ans, passkey)
            probes.append({
                "length": n_len,
                "depth": depth,
                "expected": passkey,
                "observed": ans[:64],
                "hit": hit,
                "http_status": st,
                "error": None if st == 200 else raw[:160],
            })
            print(f"[certify_needle L={n_len:>6d} d={depth:.2f}] hit={hit}", flush=True)
    return evaluate_certify_ppl(ref_prompts, cand_prompts, probes)


def run_suite_p8_idle(args: argparse.Namespace) -> dict[str, Any]:
    if args.idle_wait_s > 0.0:
        time.sleep(args.idle_wait_s)
    proc = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,name,pstate,clocks.sm,clocks.mem,power.draw,memory.used,memory.total",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return {
            "suite": "p8_idle",
            "passed": False,
            "error": f"nvidia-smi rc={proc.returncode}: {proc.stderr.strip()}",
            "checks": [{"name": "nvidia_smi_exec", "passed": False}],
        }
    rows = parse_nvidia_smi_csv(proc.stdout)
    res = evaluate_p8_idle(rows, expected_gpus=args.expected_gpus, power_min_w=args.p8_min_w, power_max_w=args.p8_max_w)
    print(f"[p8_idle] passed={res['passed']} gpus={len(rows)}", flush=True)
    return res


def render_summary_markdown(report: dict[str, Any]) -> str:
    verdict = "PASS" if report.get("passed") else "FAIL"
    lines = [
        f"## VLLM-SM75-RT v0.3.0 Gate 3 Report — **[{verdict}]**",
        "",
        f"- Model: `{report.get('model', 'n/a')}` | URL: `{report.get('base_url', 'n/a')}`",
        "",
        "| Suite | Verdict | Key Checks |",
        "|:---|:---:|:---|",
    ]
    for s_name, s_res in (report.get("suites") or {}).items():
        v = "PASS" if s_res.get("passed") else "FAIL"
        details = "; ".join(
            f"{c['name']}={'OK' if c['passed'] else 'FAIL'}"
            + (f" ({c['detail']})" if c.get("detail") else "")
            for c in (s_res.get("checks") or [])[:4]
        )
        lines.append(f"| `{s_name}` | `{v}` | {details} |")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Offline Self-Test
# ---------------------------------------------------------------------------

def run_self_test() -> int:
    failures: list[str] = []

    def check(cond: bool, msg: str) -> None:
        if not cond:
            failures.append(msg)

    # 1. Prometheus W1-H1 parsing + escaped labels + delta math
    prom_before = """# HELP sm75_l2_state_slots L2 slots
# TYPE sm75_l2_state_slots gauge
sm75_rt_info{arch="qwen4",dcp="2",dp="1",engine="0",ep="4",kv_dtype="nvfp4",model_name="Qwen4-35B",quant="nvfp4",spec_method="dflash2",tp="4"} 1
sm75_l2_state_slots{engine="0",kind="capacity",model_name="Qwen4-35B"} 16
sm75_l2_state_slots{engine="0",kind="used",model_name="Qwen4-35B"} 2
sm75_l2_state_ops_total{engine="0",model_name="Qwen4-35B",op="demote"} 10
sm75_l2_state_ops_total{engine="0",model_name="Qwen4-35B",op="zero_copy_demote"} 4
sm75_l2_state_ops_total{engine="0",model_name="Qwen4-35B",op="promote"} 6
sm75_l2_state_ops_total{engine="0",model_name="Qwen4-35B",op="hit"} 5
sm75_l2_state_ops_total{engine="0",model_name="Qwen4-35B",op="evict"} 1
sm75_pack_cache_hit{engine="0",model_name="Qwen4-35B"} 1
sm75_pack_cache_load_seconds{engine="0",model_name="Qwen4-35B"} 4.250000
sm75_pack_cache_bytes{engine="0",model_name="Qwen4-35B"} 21474836480
sm75_cpu_kv_cpu_to_gpu_bytes_total{engine="0",model_name="Qwen4-35B"} 1048576
sm75_cpu_kv_gpu_to_cpu_bytes_total{engine="0",model_name="Qwen4-35B"} 2097152
sm75_spec_accounting_tokens_total{engine="0",model_name="Qwen4-35B",stage="proposed"} 100
sm75_spec_accounting_tokens_total{engine="0",model_name="Qwen4-35B",stage="accepted"} 60
sm75_spec_accounting_tokens_total{engine="0",model_name="Qwen4-35B",stage="delivered"} 60
sm75_spec_accounting_tokens_total{engine="0",model_name="Qwen4-35B",stage="verified"} 100
vllm:spec_decode_num_drafts_total{engine="0",model_name="Qwen4-35B"} 15
vllm:spec_decode_num_draft_tokens_total{engine="0",model_name="Qwen4-35B"} 105
vllm:spec_decode_num_accepted_tokens_total{engine="0",model_name="Qwen4-35B"} 60
"""
    prom_after = prom_before.replace("} 100", "} 800").replace("} 60", "} 480").replace(
        "op=\"hit\"} 5", "op=\"hit\"} 19"
    ).replace(
        "cpu_to_gpu_bytes_total{engine=\"0\",model_name=\"Qwen4-35B\"} 1048576",
        "cpu_to_gpu_bytes_total{engine=\"0\",model_name=\"Qwen4-35B\"} 135266304",
    ).replace(
        "num_drafts_total{engine=\"0\",model_name=\"Qwen4-35B\"} 15",
        "num_drafts_total{engine=\"0\",model_name=\"Qwen4-35B\"} 115",
    ).replace(
        "num_draft_tokens_total{engine=\"0\",model_name=\"Qwen4-35B\"} 105",
        "num_draft_tokens_total{engine=\"0\",model_name=\"Qwen4-35B\"} 805",
    ).replace(
        "num_accepted_tokens_total{engine=\"0\",model_name=\"Qwen4-35B\"} 60",
        "num_accepted_tokens_total{engine=\"0\",model_name=\"Qwen4-35B\"} 480",
    )
    mb = extract_v030_metrics(prom_before)
    ma = extract_v030_metrics(prom_after)
    md = compute_metrics_delta(mb, ma)
    check(md["available"] and not md["reset_detected"], "metrics delta reset flag unexpected")
    check(abs(md["spec_accounting"]["accept_rate"] - 0.60) < 1e-9, f"bad accept_rate: {md['spec_accounting']}")
    check(abs(md["spec_accounting"]["delivery_rate"] - 0.60) < 1e-9, f"bad delivery_rate: {md['spec_accounting']}")
    bonus_prom = (
        'sm75_spec_accounting_tokens_total{engine="0",model_name="Qwen4-35B",stage="proposed"} 70\n'
        'sm75_spec_accounting_tokens_total{engine="0",model_name="Qwen4-35B",stage="accepted"} 40\n'
        'sm75_spec_accounting_tokens_total{engine="0",model_name="Qwen4-35B",stage="delivered"} 50\n'
        'sm75_spec_accounting_tokens_total{engine="0",model_name="Qwen4-35B",stage="verified"} 80\n'
    )
    bonus_sa = extract_v030_metrics(bonus_prom)["spec_accounting"]
    check(abs(bonus_sa["accept_rate"] - (40.0 / 70.0)) < 1e-9 and abs(bonus_sa["delivery_rate"] - (50.0 / 80.0)) < 1e-9 and bonus_sa["delivery_rate"] <= 1.0, f"bad bonus delivery_rate: {bonus_sa}")
    check(md["l2_state"]["ops_delta"]["hit"] == 14, f"bad l2 hit delta: {md['l2_state']}")
    check(md["cpu_kv"]["cpu_to_gpu_bytes_delta"] == 134217728, "bad cpu_to_gpu_bytes delta")
    check(md["pack_cache"]["hit"] == 1 and md["pack_cache"]["load_seconds"] == 4.25, "bad pack_cache parse")

    # 2. qwen4_df7 & qwen4_off evaluators
    df7_c1_ok = [
        {"target_len": 512, "ok": 1, "total": 1, "round_ms": 17.80, "mean_itl_ms": 3.5, "decode_tok_s": 280.0},
        {"target_len": 131072, "ok": 1, "total": 1, "round_ms": 20.10, "mean_itl_ms": 3.9, "decode_tok_s": 250.0},
    ]
    df7_c4_ok = [
        {"target_len": 512, "ok": 4, "total": 4, "agg_decode_tok_s": 780.0},
        {"target_len": 131072, "ok": 4, "total": 4, "agg_decode_tok_s": 710.0},
    ]
    r_df7_ok = evaluate_qwen4_df7(df7_c1_ok, df7_c4_ok, md)
    r_df7_bad = evaluate_qwen4_df7([{"target_len": 131072, "ok": 1, "total": 1, "round_ms": 28.0, "mean_itl_ms": 5.0}], [], md)
    check(r_df7_ok["passed"] is True, f"df7 should pass: {r_df7_ok}")
    check(r_df7_bad["passed"] is False, "df7 regression should fail")

    off_c1 = [
        {"target_len": 512, "ok": 1, "total": 1, "decode_tok_s": 115.0},
        {"target_len": 131072, "ok": 1, "total": 1, "decode_tok_s": 108.0},
    ]
    off_c4 = [
        {"target_len": 512, "ok": 4, "total": 4, "agg_decode_tok_s": 345.0},
        {"target_len": 131072, "ok": 4, "total": 4, "agg_decode_tok_s": 330.0},
    ]
    check(evaluate_qwen4_off(off_c1, off_c4)["passed"] is True, "qwen4_off should pass")
    check(evaluate_qwen4_off([{"target_len": 512, "ok": 1, "total": 1, "decode_tok_s": 88.0}], off_c4)["passed"] is False, "qwen4_off regression should fail")

    # 3. qwen38_prefill +40-95%
    q38_ok = evaluate_qwen38_prefill([
        {"target_len": 4096, "ok": 1, "total": 1, "prefill_tok_s": 1650.0, "decode_tok_s": 90.0},
        {"target_len": 16384, "ok": 1, "total": 1, "prefill_tok_s": 1180.0, "decode_tok_s": 86.0},
    ], md)
    q38_bad = evaluate_qwen38_prefill([
        {"target_len": 4096, "ok": 1, "total": 1, "prefill_tok_s": 1200.0},
        {"target_len": 16384, "ok": 1, "total": 1, "prefill_tok_s": 800.0},
    ], md)
    check(q38_ok["passed"] is True and q38_ok["comparisons_vs_v020"]["L4096"]["in_target_band"], "qwen38_prefill +59% should pass in band")
    check(q38_bad["passed"] is False, "qwen38_prefill +15% should fail")

    # 4. mixed_cc percentiles & spec_k preservation
    check(abs(percentile([10.0, 20.0, 30.0, 40.0, 50.0], 50.0) - 30.0) < 1e-9, "percentile p50 failed")
    check(abs(percentile([10.0, 20.0, 30.0, 40.0, 50.0], 99.0) - 49.6) < 1e-9, "percentile p99 failed")
    r_mix_ok = evaluate_mixed_cc([{
        "decode_concurrency": 4, "prefill_len": 65536, "decode_ok": 4, "decode_total": 4,
        "prefill_ok": 1, "prefill_total": 1, "decode_chunk_itl_p50_ms": 22.0,
        "decode_chunk_itl_p99_ms": 68.0, "spec_enabled_before": True, "spec_enabled_after": True,
        "spec_k_before": 7, "spec_k_after": 7, "metrics_delta": md,
    }])
    r_mix_bad = evaluate_mixed_cc([{
        "decode_concurrency": 4, "prefill_len": 65536, "decode_ok": 4, "decode_total": 4,
        "prefill_ok": 1, "prefill_total": 1, "decode_chunk_itl_p50_ms": 22.0,
        "decode_chunk_itl_p99_ms": 68.0, "spec_enabled_before": True, "spec_enabled_after": True,
        "spec_k_before": 7, "spec_k_after": 0, "metrics_delta": md,
    }])
    r_mix_disabled = evaluate_mixed_cc([{
        "decode_concurrency": 4, "prefill_len": 65536, "decode_ok": 4, "decode_total": 4,
        "prefill_ok": 1, "prefill_total": 1, "decode_chunk_itl_p50_ms": 22.0,
        "decode_chunk_itl_p99_ms": 68.0, "spec_enabled_before": True, "spec_enabled_after": False,
        "spec_k_before": 7, "spec_k_after": 7, "metrics_delta": md,
    }])
    check(r_mix_ok["passed"] is True, "mixed_cc should pass")
    check(r_mix_bad["passed"] is False, "mixed_cc spec_k drop should fail")
    check(r_mix_disabled["passed"] is False, "mixed_cc enabled=False with static spec_k=7 should fail")

    # 5. premix_l2 & pack_boot
    r_pmx_ok = evaluate_premix_l2([{"concurrency": 8, "prefix_len": 32768, "ok": 8, "total": 8, "cpu_to_gpu_mb_s": 9400.0, "errors": [], "metrics_delta": md}])
    check(r_pmx_ok["passed"] is True, "premix_l2 should pass")
    r_pb_ok = evaluate_pack_boot({"ready": True}, ma)
    r_pb_bad = evaluate_pack_boot({"ready": True}, extract_v030_metrics(prom_after.replace("pack_cache_hit{engine=\"0\",model_name=\"Qwen4-35B\"} 1", "pack_cache_hit{engine=\"0\",model_name=\"Qwen4-35B\"} 0")))
    check(r_pb_ok["passed"] is True and r_pb_bad["passed"] is False, "pack_boot evaluator failed")

    # 6. certify_ppl & Needle
    p_lps = [-0.02, -0.05, -0.01, -0.03]
    ref_ps = [{"id": p["id"], "ok": True, "ppl": compute_perplexity(p_lps), "top_logprobs": [{"a": -0.02, "b": -4.0}]} for p in CERTIFY_PROMPTS]
    cand_ps = [{"id": p["id"], "ok": True, "ppl": compute_perplexity([x - 0.0001 for x in p_lps]), "top_logprobs": [{"a": -0.0201, "b": -3.99}]} for p in CERTIFY_PROMPTS]
    bad_ps = [{"id": p["id"], "ok": True, "ppl": compute_perplexity([x - 0.05 for x in p_lps]), "top_logprobs": [{"a": -0.07, "b": -3.0}]} for p in CERTIFY_PROMPTS]
    np_text = build_needle_prompt(4096, 0.5, "84729163", seed=7)
    check("84729163" in np_text and extract_passkey("The passkey is 84729163.", "84729163"), "needle builder/extractor failed")
    r_cert_ok = evaluate_certify_ppl(ref_ps, cand_ps, [{"length": 131072, "depth": 0.5, "hit": True}])
    r_cert_bad = evaluate_certify_ppl(ref_ps, bad_ps, [{"length": 131072, "depth": 0.5, "hit": True}])
    r_cert_miss = evaluate_certify_ppl(ref_ps, cand_ps, [{"length": 131072, "depth": 0.5, "hit": False}])
    check(r_cert_ok["passed"] is True, f"certify_ppl should pass: {r_cert_ok}")
    check(r_cert_bad["passed"] is False and r_cert_miss["passed"] is False, "certify_ppl violations should fail")

    # 7. p8_idle nvidia-smi CSV
    smi_ok = "\n".join(f"{i}, Tesla T10, P8, 300, 405, {10.2 + i * 0.5:.2f}, 0, 16384" for i in range(4))
    smi_bad = smi_ok.replace("3, Tesla T10, P8, 300, 405, 11.70", "3, Tesla T10, P0, 1590, 5000, 48.00")
    r_p8_ok = evaluate_p8_idle(parse_nvidia_smi_csv(smi_ok))
    r_p8_bad = evaluate_p8_idle(parse_nvidia_smi_csv(smi_bad))
    check(r_p8_ok["passed"] is True and r_p8_ok["nominal_9_14_w"] is True, "p8_idle should pass")
    check(r_p8_bad["passed"] is False, "p8_idle P0/48W should fail")

    # 8. JSON report round-trip & Markdown rendering
    report = {
        "schema": "sm75-rt-v030-bench-v1",
        "model": "mock-qwen4",
        "base_url": "http://127.0.0.1:8000",
        "passed": True,
        "suites": {
            "qwen4_df7": r_df7_ok,
            "qwen4_off": evaluate_qwen4_off(off_c1, off_c4),
            "qwen38_prefill": q38_ok,
            "mixed_cc": r_mix_ok,
            "premix_l2": r_pmx_ok,
            "pack_boot": r_pb_ok,
            "certify_ppl": r_cert_ok,
            "p8_idle": r_p8_ok,
        },
    }
    encoded = json.dumps(report, ensure_ascii=False)
    decoded = json.loads(encoded)
    md_out = render_summary_markdown(decoded)
    check(len(decoded["suites"]) == 8 and "**[PASS]**" in md_out, "report round-trip/markdown failed")

    if failures:
        for f in failures:
            print(f"[SELF-TEST FAIL] {f}", file=sys.stderr)
        return 1
    print("[SELF-TEST PASS] bench_v030_full.py: Prometheus W1-H1, all 8 Gate 3 evaluators, PPL/Needle, P8 CSV, JSON report OK.")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="VLLM-SM75-RT v0.3.0 Gate 3 full-matrix benchmark suite (stdlib only).")
    p.add_argument("--base-url", default="http://127.0.0.1:8000", help="Target sm75-rt HTTP base URL.")
    p.add_argument("--api-key", default=None, help="Bearer / API key (falls back to $VLLM_API_KEY).")
    p.add_argument("--model", default=None, help="Model ID (auto-discovered from /v1/models when omitted).")
    p.add_argument("--suite", choices=("all",) + ALL_SUITES, default="all", help="Suite to run (default: all).")
    p.add_argument("--json-out", type=Path, default=None, help="Write structured JSON report to path.")
    p.add_argument("--lengths", default=",".join(str(x) for x in DEFAULT_LENGTHS), help="Context lengths for qwen4 suites.")
    p.add_argument("--max-tokens", type=int, default=128, help="Generated tokens per benchmark stream.")
    p.add_argument("--timeout", type=float, default=240.0, help="Per-request HTTP/SSE timeout in seconds.")
    p.add_argument("--thinking", choices=("default", "on", "off"), default="off", help="enable_thinking override.")
    p.add_argument("--seed", type=int, default=42, help="Deterministic seed.")
    p.add_argument("--insecure", action="store_true", help="Skip TLS cert verification.")
    p.add_argument("--regression-tolerance-pct", type=float, default=0.0, help="Allowed regression %% vs v0.2.0.")
    p.add_argument("--mixed-concurrencies", default="4,8", help="Decode concurrencies for mixed_cc.")
    p.add_argument("--mixed-prefill-lengths", default="32768,65536", help="Long prefill lengths for mixed_cc.")
    p.add_argument("--mixed-p99-max-ms", type=float, default=250.0, help="p99 chunk ITL ceiling for mixed_cc.")
    p.add_argument("--premix-prefix-len", type=int, default=32768, help="Shared prefix length for premix_l2.")
    p.add_argument("--premix-concurrencies", default="4,8", help="Concurrency waves for premix_l2.")
    p.add_argument("--premix-min-mb-s", type=float, default=0.0, help="Min CPU->GPU recovery MB/s for premix_l2.")
    p.add_argument("--pack-boot-max-s", type=float, default=30.0, help="Max sm75_pack_cache_load_seconds.")
    p.add_argument("--w8a16-url", default=None, help="Optional W8A16 server URL for live certify_ppl A/B.")
    p.add_argument("--certify-ref-json", type=Path, default=None, help="Saved W8A16 prompt logprobs JSON.")
    p.add_argument("--save-certify-ref", type=Path, default=None, help="Save captured prompt logprobs JSON.")
    p.add_argument("--needle-lengths", default=",".join(str(x) for x in DEFAULT_NEEDLE_LENGTHS), help="Needle lengths.")
    p.add_argument("--needle-depths", default="0.10,0.50,0.90", help="Needle insertion depths.")
    p.add_argument("--idle-wait-s", type=float, default=10.0, help="Idle sleep seconds before p8_idle sampling.")
    p.add_argument("--expected-gpus", type=int, default=4, help="Expected GPU count for p8_idle.")
    p.add_argument("--p8-min-w", type=float, default=7.0, help="Minimum idle P8 power (W).")
    p.add_argument("--p8-max-w", type=float, default=15.0, help="Maximum idle P8 power (W).")
    p.add_argument("--self-test", action="store_true", help="Run offline mock self-test and exit.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        return run_self_test()

    args.api_key = args.api_key or os.environ.get("VLLM_API_KEY") or None
    selected = ALL_SUITES if args.suite == "all" else (args.suite,)
    need_model = any(s not in ("pack_boot", "p8_idle") for s in selected)
    model_id = args.model
    if need_model and not model_id:
        model_id, _ = discover_model_id(args.base_url, args.api_key, timeout=20.0, insecure=args.insecure)

    run_id = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    suites_out: dict[str, Any] = {}
    for name in selected:
        if name == "qwen4_df7":
            suites_out[name] = run_suite_qwen4(args, str(model_id), run_id, df7=True)
        elif name == "qwen4_off":
            suites_out[name] = run_suite_qwen4(args, str(model_id), run_id, df7=False)
        elif name == "qwen38_prefill":
            suites_out[name] = run_suite_qwen38_prefill(args, str(model_id), run_id)
        elif name == "mixed_cc":
            suites_out[name] = run_suite_mixed_cc(args, str(model_id), run_id)
        elif name == "premix_l2":
            suites_out[name] = run_suite_premix_l2(args, str(model_id), run_id)
        elif name == "pack_boot":
            suites_out[name] = run_suite_pack_boot(args)
        elif name == "certify_ppl":
            suites_out[name] = run_suite_certify_ppl(args, str(model_id))
        elif name == "p8_idle":
            suites_out[name] = run_suite_p8_idle(args)

    all_passed = bool(suites_out) and all(bool(v.get("passed")) for v in suites_out.values())
    report = {
        "schema": "sm75-rt-v030-bench-v1",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "run_id": run_id,
        "base_url": args.base_url,
        "model": model_id,
        "passed": all_passed,
        "suites": suites_out,
    }
    print()
    print(render_summary_markdown(report))
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
        print(f"\n[INFO] Wrote JSON report to {args.json_out}")
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
