#!/usr/bin/env python3
"""OpenAI-compatible HTTP evaluation runner reusing scripts/bench/http_client.py."""

from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

BENCH_DIR = Path(__file__).resolve().parents[1]
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import http_client  # noqa: E402

from . import fixtures  # noqa: E402


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _extract_cached_tokens(usage: Optional[Mapping[str, Any]]) -> Optional[int]:
    if not isinstance(usage, Mapping):
        return None
    details = usage.get("prompt_tokens_details")
    if isinstance(details, Mapping) and "cached_tokens" in details:
        return int(details["cached_tokens"])
    if "cached_tokens" in usage:
        return int(usage["cached_tokens"])
    return None


def _build_payload(
    *,
    model: str,
    messages: Sequence[Mapping[str, Any]],
    sampling: Mapping[str, Any],
    tools: Optional[Sequence[Mapping[str, Any]]] = None,
    max_tokens_override: Optional[int] = None,
    seed_override: Optional[int] = None,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "model": model,
        "messages": list(messages),
        "temperature": 0,
        "top_p": 1,
        "presence_penalty": 0,
        "frequency_penalty": 0,
        "max_tokens": int(max_tokens_override if max_tokens_override is not None else sampling.get("max_tokens", 256)),
        "stream": False,
    }
    seed = seed_override if seed_override is not None else sampling.get("seed")
    if seed is not None:
        payload["seed"] = int(seed)
    if sampling.get("logprobs"):
        payload["logprobs"] = True
        payload["top_logprobs"] = int(sampling.get("top_logprobs", 5))
    if tools:
        payload["tools"] = list(tools)
    return payload


def _chat_completion(
    endpoint_url: str,
    payload: Mapping[str, Any],
    timeout: float,
) -> Tuple[Optional[Dict[str, Any]], Optional[str], float]:
    start = time.monotonic()
    try:
        response = http_client.post(endpoint_url, json=dict(payload), timeout=timeout, stream=False)
        raw_text = response.text
    except http_client.RequestException as exc:
        return None, f"request_error: {exc}", time.monotonic() - start
    latency = time.monotonic() - start

    if response.status_code != 200:
        return None, f"http_{response.status_code}: {raw_text[:300]}", latency
    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        return None, f"invalid_json_response: {exc.msg}", latency
    if not isinstance(data, dict) or not data.get("choices"):
        return None, "missing_choices_in_response", latency
    return data, None, latency


def run_case(
    case: Mapping[str, Any],
    *,
    base_url: str,
    model: str,
    timeout: float = 120.0,
    max_tokens_override: Optional[int] = None,
    seed_override: Optional[int] = None,
) -> Dict[str, Any]:
    """Execute one fixture case against an OpenAI-compatible /v1/chat/completions endpoint."""
    endpoint = base_url.rstrip("/") + "/v1/chat/completions"
    suite = str(case.get("suite", "unknown"))
    sampling = case.get("sampling") or {}
    messages = list(case.get("messages") or [])
    tools = case.get("tools")

    payload = _build_payload(
        model=model,
        messages=messages,
        sampling=sampling,
        tools=tools,
        max_tokens_override=max_tokens_override,
        seed_override=seed_override,
    )
    data, error, latency_s = _chat_completion(endpoint, payload, timeout)
    record: Dict[str, Any] = {
        "case_id": case["case_id"],
        "suite": suite,
        "category": case.get("category") or case.get("task") or suite,
        "request": payload,
        "response": data,
        "error": error,
        "latency_s": round(latency_s, 6),
        "usage": data.get("usage") if isinstance(data, dict) else None,
        "cached_tokens": _extract_cached_tokens(data.get("usage")) if isinstance(data, dict) else None,
        "grade": None,
    }

    if error is not None or data is None:
        record["grade"] = {"passed": False, "errors": [error or "unknown_error"]}
        return record

    choice = data["choices"][0]
    message = choice.get("message") or {}
    content = message.get("content") or ""
    reasoning_content = message.get("reasoning_content")
    tool_calls = message.get("tool_calls") or []
    finish_reason = choice.get("finish_reason")

    if suite == "bfcl":
        state = copy.deepcopy(case.get("initial_state") or fixtures.default_mock_state())
        round_trip_completed = False
        turn2_data: Optional[Dict[str, Any]] = None

        if case.get("category") == "two_turn" and tool_calls:
            parsed_calls, json_err, _ = fixtures.parse_tool_calls(tool_calls)
            if not json_err and parsed_calls:
                messages_t2 = list(messages)
                messages_t2.append(
                    {
                        "role": "assistant",
                        "content": content,
                        "tool_calls": tool_calls,
                    }
                )
                for call in parsed_calls:
                    tool_result = fixtures.execute_mock_tool(call["name"], call["arguments"], state)
                    messages_t2.append(
                        {
                            "role": "tool",
                            "tool_call_id": call["id"],
                            "name": call["name"],
                            "content": json.dumps(tool_result, sort_keys=True),
                        }
                    )
                payload_t2 = _build_payload(
                    model=model,
                    messages=messages_t2,
                    sampling=sampling,
                    tools=tools,
                    max_tokens_override=max_tokens_override,
                    seed_override=seed_override,
                )
                turn2_data, err_t2, latency_t2 = _chat_completion(endpoint, payload_t2, timeout)
                record["latency_s"] = round(latency_s + latency_t2, 6)
                record["turn2_response"] = turn2_data
                if err_t2 is not None or turn2_data is None:
                    record["error"] = err_t2
                    record["grade"] = {
                        "passed": False,
                        "category": case.get("category"),
                        "round_trip_ok": False,
                        "errors": [err_t2 or "turn2_error"],
                    }
                    return record
                msg_t2 = turn2_data["choices"][0].get("message") or {}
                content = msg_t2.get("content") or ""
                reasoning_content = msg_t2.get("reasoning_content") or reasoning_content
                finish_reason = turn2_data["choices"][0].get("finish_reason")
                round_trip_completed = True

        grade = fixtures.grade_bfcl_case(
            case,
            {
                "tool_calls": tool_calls,
                "content": content,
                "reasoning_content": reasoning_content,
                "final_state": state if case.get("category") == "two_turn" else None,
                "round_trip_completed": round_trip_completed,
            },
        )
        grade["finish_reason"] = finish_reason
        record["grade"] = grade

    elif suite == "ruler":
        grade = fixtures.grade_ruler_case(case, content)
        grade["finish_reason"] = finish_reason
        record["grade"] = grade

    elif suite == "parity":
        record["grade"] = {
            "passed": finish_reason is not None,
            "finish_reason": finish_reason,
            "has_logprobs": bool(choice.get("logprobs")),
            "errors": [] if finish_reason is not None else ["missing_finish_reason"],
        }

    else:
        record["grade"] = {"passed": True, "finish_reason": finish_reason, "errors": []}

    return record


def run_fixture(
    fixture_path: Path,
    *,
    base_url: str,
    model: str,
    out_dir: Path,
    timeout: float = 120.0,
    max_tokens_override: Optional[int] = None,
    seed_override: Optional[int] = None,
) -> Dict[str, Any]:
    """Run all cases in a JSONL fixture and write raw results JSONL + manifest JSON."""
    cases = fixtures.read_fixture_jsonl(fixture_path)
    fixture_sha = fixtures.sha256_file(fixture_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    results: List[Dict[str, Any]] = []
    by_category: Dict[str, Dict[str, int]] = {}
    error_count = 0
    passed_count = 0

    for case in cases:
        rec = run_case(
            case,
            base_url=base_url,
            model=model,
            timeout=timeout,
            max_tokens_override=max_tokens_override,
            seed_override=seed_override,
        )
        results.append(rec)
        cat = str(rec.get("category", "unknown"))
        bucket = by_category.setdefault(cat, {"total": 0, "passed": 0, "errors": 0})
        bucket["total"] += 1
        if rec.get("error"):
            error_count += 1
            bucket["errors"] += 1
        if (rec.get("grade") or {}).get("passed"):
            passed_count += 1
            bucket["passed"] += 1

    results_path = out_dir / "results.jsonl"
    raw_lines = [json.dumps(row, sort_keys=True, ensure_ascii=False) for row in results]
    results_path.write_text("\n".join(raw_lines) + ("\n" if raw_lines else ""), encoding="utf-8")

    total = len(results)
    manifest = {
        "schema_version": fixtures.SCHEMA_VERSION,
        "timestamp_utc": _utc_now_iso(),
        "base_url": base_url,
        "model": model,
        "fixture_path": str(fixture_path),
        "fixture_sha256": fixture_sha,
        "sampling": {
            "temperature": 0,
            "top_p": 1,
            "presence_penalty": 0,
            "frequency_penalty": 0,
            "seed": seed_override,
            "max_tokens_override": max_tokens_override,
        },
        "total_cases": total,
        "passed_cases": passed_count,
        "pass_rate": (passed_count / total) if total else 0.0,
        "errors": error_count,
        "summary_by_category": by_category,
        "results_path": str(results_path),
        "results_sha256": fixtures.sha256_file(results_path),
    }
    manifest_path = out_dir / "run_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run frozen JSONL evaluation fixture against OpenAI-compatible HTTP endpoint.")
    parser.add_argument("--base-url", required=True, help="Server base URL (e.g. http://127.0.0.1:8000).")
    parser.add_argument("--model", required=True, help="Model name passed to /v1/chat/completions.")
    parser.add_argument("--fixture", type=Path, required=True, help="Path to frozen JSONL fixture.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for results.jsonl and run_manifest.json.")
    parser.add_argument("--timeout", type=float, default=120.0, help="HTTP request timeout in seconds.")
    parser.add_argument("--seed", type=int, default=fixtures.DEFAULT_SEED, help="Explicit sampling seed.")
    parser.add_argument("--max-tokens", type=int, default=None, help="Optional max_tokens override.")
    args = parser.parse_args(argv)

    manifest = run_fixture(
        args.fixture,
        base_url=args.base_url,
        model=args.model,
        out_dir=args.out_dir,
        timeout=args.timeout,
        max_tokens_override=args.max_tokens,
        seed_override=args.seed,
    )
    print(json.dumps({
        "total_cases": manifest["total_cases"],
        "passed_cases": manifest["passed_cases"],
        "pass_rate": manifest["pass_rate"],
        "errors": manifest["errors"],
        "results_path": manifest["results_path"],
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
