#!/usr/bin/env python3
"""VLLM-SM75-RT v0.3.0 End-to-End Gateway, Structured Output, Security & CLI Contract Suite.

Pure Python 3 stdlib (zero external dependencies; safe under `python3 -B`).

Covers:
  1. Anthropic `/v1/messages` (non-streaming + streaming SSE lifecycle:
     `message_start` -> `content_block_*` -> `message_delta` -> `message_stop`,
     with `thinking` & `tool_use`), exact `/v1/messages/count_tokens` parity,
     and `x-api-key` authentication (200 vs 401).
  2. `llguidance` structured output (`response_format: {type: "json_schema"}`),
     `tool_choice: "required"` + `parallel_tool_calls: false` (`SingleToolStopMask`).
  3. Honest SSE abnormal EOF enforcement (`event: error`, never fabricating
     `finish_reason: "stop"`, `[DONE]`, `end_turn`, or `message_stop`),
     illegal JSON Schema -> HTTP 400, SSRF `http://169.254.169.254/a.png` -> HTTP 400,
     and `--vision-disabled` image requests -> HTTP 400.
  4. Diagnostic CLI JSON contracts: `sm75-rt doctor --json`,
     `sm75-rt plan --json` (verifies `vision_comparison.savings_gib_per_rank == 0.96`),
     and `sm75-rt audit-ptx --strict --json` (verifies `"passed": true`).

Pass `--self-test` for full offline loopback HTTP + CLI mock verification.
"""
from __future__ import annotations

import argparse
import http.client
import http.server
import json
import os
import re
import socket
import ssl
import subprocess
import sys
import tempfile
import threading
import urllib.parse
from pathlib import Path
from typing import Any

# Valid 1x1 transparent PNG payload for vision-disabled 400 tests.
ONE_BY_ONE_PNG_B64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
)
SSRF_URL = "http://169.254.169.254/a.png"
ANTHROPIC_VERSION = "2023-06-01"
VALID_ANTHROPIC_STOP_REASONS = frozenset({"end_turn", "max_tokens", "stop_sequence", "tool_use"})

STRUCTURED_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "service": {"type": "string", "minLength": 1},
        "replicas": {"type": "integer", "minimum": 1, "maximum": 16},
        "gpu_arch": {"type": "string", "enum": ["sm_75"]},
        "zero_spill": {"type": "boolean"},
    },
    "required": ["service", "replicas", "gpu_arch", "zero_spill"],
    "additionalProperties": False,
}

READ_FILE_TOOL_OPENAI: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "read_file",
        "description": "Read a workspace file by relative path.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "minLength": 1},
            },
            "required": ["path"],
            "additionalProperties": False,
        },
    },
}

READ_FILE_TOOL_ANTHROPIC: dict[str, Any] = {
    "name": "read_file",
    "description": "Read a workspace file by relative path.",
    "input_schema": {
        "type": "object",
        "properties": {
            "path": {"type": "string", "minLength": 1},
        },
        "required": ["path"],
        "additionalProperties": False,
    },
}


# ---------------------------------------------------------------------------
# Pure-stdlib JSON Schema Validator
# ---------------------------------------------------------------------------

def _is_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _matches_type(value: Any, expected: str) -> bool:
    if expected == "object":
        return isinstance(value, dict)
    if expected == "array":
        return isinstance(value, list)
    if expected == "string":
        return isinstance(value, str)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "null":
        return value is None
    if expected == "integer":
        return _is_int(value)
    if expected == "number":
        return _is_num(value)
    return False


def validate_json_schema(instance: Any, schema: Any, path: str = "$") -> list[str]:
    """Validate `instance` against a JSON Schema subset; returns list of error strings."""
    if isinstance(schema, bool):
        return [] if schema else [f"{path}: rejected by false schema"]
    if not isinstance(schema, dict):
        return [f"{path}: schema itself must be object or bool"]

    errs: list[str] = []
    if "const" in schema and (instance != schema["const"] or type(instance) is not type(schema["const"])):
        errs.append(f"{path}: expected const {schema['const']!r}, got {instance!r}")
    if "enum" in schema:
        if not any(instance == c and (type(instance) is type(c) or (_is_num(instance) and _is_num(c))) for c in schema["enum"]):
            errs.append(f"{path}: {instance!r} not in enum {schema['enum']!r}")

    expected_type = schema.get("type")
    if isinstance(expected_type, str):
        if not _matches_type(instance, expected_type):
            return errs + [f"{path}: expected type {expected_type}, got {type(instance).__name__}"]
    elif isinstance(expected_type, list):
        if not any(_matches_type(instance, t) for t in expected_type):
            return errs + [f"{path}: expected one of {expected_type}, got {type(instance).__name__}"]

    if isinstance(instance, dict):
        for req in schema.get("required") or []:
            if req not in instance:
                errs.append(f"{path}: missing required key {req!r}")
        props = schema.get("properties") or {}
        addl = schema.get("additionalProperties", True)
        for k, v in instance.items():
            if k in props:
                errs.extend(validate_json_schema(v, props[k], f"{path}.{k}"))
            elif addl is False:
                errs.append(f"{path}: unexpected additional property {k!r}")
            elif isinstance(addl, dict):
                errs.extend(validate_json_schema(v, addl, f"{path}.{k}"))

    if isinstance(instance, list):
        if "minItems" in schema and len(instance) < int(schema["minItems"]):
            errs.append(f"{path}: len {len(instance)} < minItems {schema['minItems']}")
        if "maxItems" in schema and len(instance) > int(schema["maxItems"]):
            errs.append(f"{path}: len {len(instance)} > maxItems {schema['maxItems']}")
        item_schema = schema.get("items")
        if item_schema is not None:
            for idx, item in enumerate(instance):
                errs.extend(validate_json_schema(item, item_schema, f"{path}[{idx}]"))

    if isinstance(instance, str):
        if "minLength" in schema and len(instance) < int(schema["minLength"]):
            errs.append(f"{path}: len {len(instance)} < minLength {schema['minLength']}")
        if "maxLength" in schema and len(instance) > int(schema["maxLength"]):
            errs.append(f"{path}: len {len(instance)} > maxLength {schema['maxLength']}")
        if "pattern" in schema and re.search(str(schema["pattern"]), instance) is None:
            errs.append(f"{path}: {instance!r} does not match pattern {schema['pattern']!r}")

    if _is_num(instance):
        if "minimum" in schema and instance < schema["minimum"]:
            errs.append(f"{path}: {instance} < minimum {schema['minimum']}")
        if "maximum" in schema and instance > schema["maximum"]:
            errs.append(f"{path}: {instance} > maximum {schema['maximum']}")

    if "allOf" in schema:
        for sub in schema["allOf"]:
            errs.extend(validate_json_schema(instance, sub, path))
    if "anyOf" in schema:
        if not any(not validate_json_schema(instance, sub, path) for sub in schema["anyOf"]):
            errs.append(f"{path}: did not match anyOf")
    if "oneOf" in schema:
        hits = sum(1 for sub in schema["oneOf"] if not validate_json_schema(instance, sub, path))
        if hits != 1:
            errs.append(f"{path}: matched {hits} schemas in oneOf (expected 1)")
    return errs


# ---------------------------------------------------------------------------
# SSE Parsers & Lifecycle / Honesty Validators
# ---------------------------------------------------------------------------

def parse_sse_events(raw_text: str) -> list[dict[str, str]]:
    """Parse SSE frames into ordered `[{"event": name, "data": payload}, ...]`."""
    events: list[dict[str, str]] = []
    cur_event = ""
    cur_data: list[str] = []

    def flush() -> None:
        nonlocal cur_event, cur_data
        if cur_data:
            events.append({"event": cur_event or "message", "data": "\n".join(cur_data)})
        cur_event = ""
        cur_data = []

    for raw_line in raw_text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        if not raw_line:
            flush()
            continue
        if raw_line.startswith(":"):
            continue
        if raw_line.startswith("event:"):
            cur_event = raw_line[6:].strip()
        elif raw_line.startswith("data:"):
            cur_data.append(raw_line[5:].lstrip())
    flush()
    return events


def validate_anthropic_sse_lifecycle(raw_sse: str, *, expected_tool_schema: dict[str, Any] | None = None) -> tuple[bool, list[str], dict[str, Any]]:
    """Validate Anthropic `/v1/messages` streaming SSE lifecycle strictly."""
    events = parse_sse_events(raw_sse)
    errors: list[str] = []
    info: dict[str, Any] = {
        "event_count": len(events),
        "input_tokens": None,
        "output_tokens": None,
        "stop_reason": None,
        "block_types": [],
        "thinking_text": "",
        "text": "",
        "tool_uses": [],
    }
    if not events:
        return False, ["empty SSE stream"], info

    saw_start = False
    saw_msg_delta = False
    saw_msg_stop = False
    open_block: tuple[int, str] | None = None
    expected_next_index = 0
    partial_tool_json: dict[int, list[str]] = {}
    tool_meta: dict[int, dict[str, Any]] = {}

    for i, ev in enumerate(events):
        ev_name = ev["event"]
        if ev_name == "ping":
            continue
        if ev_name == "error":
            errors.append(f"unexpected SSE error event at #{i}: {ev['data'][:160]}")
            continue
        try:
            payload = json.loads(ev["data"])
        except json.JSONDecodeError as exc:
            errors.append(f"event #{i} ({ev_name}) invalid JSON: {exc}")
            continue
        if not isinstance(payload, dict):
            errors.append(f"event #{i} ({ev_name}) payload must be JSON object")
            continue
        if payload.get("type") != ev_name:
            errors.append(f"event #{i} name {ev_name!r} != payload.type {payload.get('type')!r}")

        if ev_name == "message_start":
            if saw_start or i != 0:
                errors.append(f"message_start must appear exactly once at start (index={i})")
            saw_start = True
            msg = payload.get("message") or {}
            if msg.get("role") != "assistant":
                errors.append("message_start.message.role != 'assistant'")
            usage = msg.get("usage") or {}
            if _is_int(usage.get("input_tokens")):
                info["input_tokens"] = usage["input_tokens"]
            else:
                errors.append("message_start missing integer usage.input_tokens")
        elif not saw_start:
            errors.append(f"received {ev_name!r} before message_start")
        elif saw_msg_stop:
            errors.append(f"received {ev_name!r} after message_stop")
        elif ev_name == "content_block_start":
            if open_block is not None:
                errors.append(f"nested content_block_start before closing block {open_block[0]}")
            idx = payload.get("index")
            cb = payload.get("content_block") or {}
            cb_type = cb.get("type")
            if idx != expected_next_index:
                errors.append(f"content_block_start index {idx} != expected {expected_next_index}")
            expected_next_index += 1
            if cb_type not in ("thinking", "text", "tool_use"):
                errors.append(f"unsupported content_block type {cb_type!r}")
            else:
                open_block = (int(idx) if _is_int(idx) else -1, cb_type)
                info["block_types"].append(cb_type)
                if cb_type == "tool_use":
                    tool_meta[open_block[0]] = {"id": cb.get("id"), "name": cb.get("name"), "initial_input": cb.get("input")}
                    partial_tool_json[open_block[0]] = []
        elif ev_name == "content_block_delta":
            idx = payload.get("index")
            delta = payload.get("delta") or {}
            d_type = delta.get("type")
            if open_block is None or idx != open_block[0]:
                errors.append(f"content_block_delta for unopened/mismatched index {idx}")
                continue
            b_type = open_block[1]
            if b_type == "thinking":
                if d_type != "thinking_delta" or not isinstance(delta.get("thinking"), str):
                    errors.append(f"invalid thinking block delta: {delta!r}")
                else:
                    info["thinking_text"] += delta["thinking"]
            elif b_type == "text":
                if d_type != "text_delta" or not isinstance(delta.get("text"), str):
                    errors.append(f"invalid text block delta: {delta!r}")
                else:
                    info["text"] += delta["text"]
            elif b_type == "tool_use":
                if d_type != "input_json_delta" or not isinstance(delta.get("partial_json"), str):
                    errors.append(f"invalid tool_use block delta: {delta!r}")
                else:
                    partial_tool_json[open_block[0]].append(delta["partial_json"])
        elif ev_name == "content_block_stop":
            idx = payload.get("index")
            if open_block is None or idx != open_block[0]:
                errors.append(f"content_block_stop mismatch: idx={idx}, open={open_block}")
            else:
                if open_block[1] == "tool_use":
                    raw_args = "".join(partial_tool_json.get(open_block[0], []))
                    meta = tool_meta[open_block[0]]
                    if raw_args:
                        try:
                            parsed_args = json.loads(raw_args)
                        except json.JSONDecodeError as exc:
                            errors.append(f"tool_use partial_json invalid JSON: {exc}")
                            parsed_args = None
                    else:
                        parsed_args = meta.get("initial_input")
                    if expected_tool_schema is not None and parsed_args is not None:
                        s_errs = validate_json_schema(parsed_args, expected_tool_schema, "$.tool_use.input")
                        errors.extend(s_errs)
                    info["tool_uses"].append({"id": meta.get("id"), "name": meta.get("name"), "input": parsed_args})
                open_block = None
        elif ev_name == "message_delta":
            if open_block is not None:
                errors.append(f"message_delta emitted while block {open_block[0]} still open")
            saw_msg_delta = True
            delta = payload.get("delta") or {}
            sr = delta.get("stop_reason")
            info["stop_reason"] = sr
            if sr not in VALID_ANTHROPIC_STOP_REASONS:
                errors.append(f"invalid stop_reason {sr!r}")
            usage = payload.get("usage") or {}
            if _is_int(usage.get("output_tokens")):
                info["output_tokens"] = usage["output_tokens"]
            else:
                errors.append("message_delta missing integer usage.output_tokens")
        elif ev_name == "message_stop":
            if not saw_msg_delta:
                errors.append("message_stop emitted before message_delta")
            saw_msg_stop = True
        else:
            errors.append(f"unexpected SSE event type {ev_name!r}")

    if not saw_start:
        errors.append("missing message_start")
    if open_block is not None:
        errors.append(f"unclosed content block {open_block}")
    if not saw_msg_delta:
        errors.append("missing message_delta")
    if not saw_msg_stop:
        errors.append("missing message_stop")

    return len(errors) == 0, errors, info


def validate_sse_honest_abnormal_eof(raw_sse: str, protocol: str) -> tuple[bool, list[str]]:
    """Verify abnormal SSE termination emits `event: error` and NEVER fabricates completion."""
    events = parse_sse_events(raw_sse)
    errors: list[str] = []
    err_events = [e for e in events if e["event"] == "error"]
    if not err_events:
        errors.append("missing explicit `event: error` on abnormal EOF")
    else:
        raw_err = err_events[0]["data"]
        if not any(code in raw_err for code in ("stream_premature_eof", "engine_error", "request_cancelled")):
            errors.append(f"error event missing recognized code: {raw_err[:160]}")

    if protocol == "openai":
        if '"finish_reason":"stop"' in raw_sse or '"finish_reason": "stop"' in raw_sse:
            errors.append("fabricated OpenAI finish_reason='stop' on abnormal EOF")
        if any(e["data"].strip() == "[DONE]" for e in events):
            errors.append("fabricated OpenAI [DONE] marker on abnormal EOF")
    elif protocol == "anthropic":
        if "end_turn" in raw_sse:
            errors.append("fabricated Anthropic end_turn on abnormal EOF")
        if any(e["event"] == "message_stop" for e in events):
            errors.append("fabricated Anthropic message_stop on abnormal EOF")
    return len(errors) == 0, errors


# ---------------------------------------------------------------------------
# HTTP Client Helpers (pure stdlib)
# ---------------------------------------------------------------------------

def _join_path(base_path: str, suffix: str) -> str:
    return base_path.rstrip("/") + (suffix if suffix.startswith("/") else "/" + suffix)


def http_request(
    base_url: str,
    suffix: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 120.0,
    insecure: bool = False,
) -> tuple[int, dict[str, str], str]:
    parsed = urllib.parse.urlparse(base_url)
    host = parsed.hostname
    if not host:
        raise ValueError(f"invalid URL: {base_url!r}")
    path = _join_path(parsed.path, suffix)
    req_headers = {"Connection": "close"}
    if headers:
        req_headers.update(headers)
    body_bytes: bytes | None = None
    if payload is not None:
        body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req_headers.setdefault("Content-Type", "application/json")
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
    try:
        conn.request(method, path, body=body_bytes, headers=req_headers)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", errors="replace")
        hdrs = {k.lower(): v for k, v in resp.getheaders()}
        return resp.status, hdrs, raw
    finally:
        conn.close()


def discover_model_id(base_url: str, api_key: str | None, timeout: float, insecure: bool) -> str:
    hdrs = {"Accept": "application/json"}
    if api_key:
        hdrs["Authorization"] = f"Bearer {api_key}"
    st, _, raw = http_request(base_url, "/v1/models", headers=hdrs, timeout=timeout, insecure=insecure)
    if st != 200:
        raise RuntimeError(f"GET /v1/models failed (HTTP {st}): {raw[:200]}")
    data = json.loads(raw)
    items = data.get("data") or []
    if not items or not items[0].get("id"):
        raise RuntimeError(f"GET /v1/models returned empty list: {raw[:200]}")
    return str(items[0]["id"])


def _check(checks: list[dict[str, Any]], name: str, ok: bool, detail: str = "") -> bool:
    checks.append({"name": name, "passed": bool(ok), "detail": detail})
    tag = "PASS" if ok else "FAIL"
    print(f"  [{tag}] {name}" + (f": {detail}" if detail else ""), flush=True)
    return bool(ok)


# ---------------------------------------------------------------------------
# Live HTTP Contract Suites
# ---------------------------------------------------------------------------

def run_http_contracts(args: argparse.Namespace, model: str) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    api_key = args.api_key
    openai_hdrs = {"Accept": "application/json"}
    anth_hdrs = {"Accept": "application/json", "anthropic-version": ANTHROPIC_VERSION}
    if api_key:
        openai_hdrs["Authorization"] = f"Bearer {api_key}"
        anth_hdrs["x-api-key"] = api_key

    # 1. x-api-key authentication (200 vs 401)
    simple_anth_body: dict[str, Any] = {
        "model": model,
        "max_tokens": 64,
        "system": "Be concise.",
        "messages": [{"role": "user", "content": "Say OK."}],
    }
    if api_key:
        st_no, _, _ = http_request(
            args.base_url, "/v1/messages/count_tokens", method="POST", payload=simple_anth_body,
            headers={"anthropic-version": ANTHROPIC_VERSION}, timeout=args.timeout, insecure=args.insecure,
        )
        st_bad, _, _ = http_request(
            args.base_url, "/v1/messages/count_tokens", method="POST", payload=simple_anth_body,
            headers={"anthropic-version": ANTHROPIC_VERSION, "x-api-key": "invalid-wrong-key"},
            timeout=args.timeout, insecure=args.insecure,
        )
        st_ok, _, _ = http_request(
            args.base_url, "/v1/messages/count_tokens", method="POST", payload=simple_anth_body,
            headers=anth_hdrs, timeout=args.timeout, insecure=args.insecure,
        )
        _check(checks, "anthropic_x_api_key_auth", st_no == 401 and st_bad == 401 and st_ok == 200,
               f"no_key={st_no} wrong_key={st_bad} valid_key={st_ok}")
    else:
        print("  [SKIP] anthropic_x_api_key_auth (no --api-key / $VLLM_API_KEY configured)", flush=True)

    # 2. Anthropic /v1/messages/count_tokens + non-streaming /v1/messages parity (with thinking & tool_use)
    rich_anth_body: dict[str, Any] = {
        "model": model,
        "max_tokens": 256,
        "temperature": 0.0,
        "system": [{"type": "text", "text": "Use tools carefully when asked to inspect files."}],
        "thinking": {"type": "enabled", "budget_tokens": 128},
        "tools": [READ_FILE_TOOL_ANTHROPIC],
        "tool_choice": {"type": "tool", "name": "read_file", "disable_parallel_tool_use": True},
        "messages": [{"role": "user", "content": "Read Cargo.toml using the read_file tool."}],
    }
    st_cnt, _, raw_cnt = http_request(
        args.base_url, "/v1/messages/count_tokens", method="POST", payload=rich_anth_body,
        headers=anth_hdrs, timeout=args.timeout, insecure=args.insecure,
    )
    counted_in: int | None = None
    if st_cnt == 200:
        try:
            counted_in = json.loads(raw_cnt).get("input_tokens")
        except json.JSONDecodeError:
            counted_in = None
    _check(checks, "anthropic_count_tokens_200", st_cnt == 200 and _is_int(counted_in) and counted_in > 0,
           f"http={st_cnt} input_tokens={counted_in}")

    st_msg, _, raw_msg = http_request(
        args.base_url, "/v1/messages", method="POST", payload=rich_anth_body,
        headers=anth_hdrs, timeout=args.timeout, insecure=args.insecure,
    )
    msg_ok = False
    parity_ok = False
    detail_msg = f"http={st_msg}"
    if st_msg == 200:
        try:
            obj = json.loads(raw_msg)
            content = obj.get("content") or []
            blocks_valid = bool(content) and all(isinstance(b, dict) and b.get("type") in ("thinking", "text", "tool_use") for b in content)
            has_tool = any(b.get("type") == "tool_use" and isinstance(b.get("input"), dict) and b.get("name") == "read_file" for b in content)
            tool_schema_ok = all(
                not validate_json_schema(b.get("input"), READ_FILE_TOOL_ANTHROPIC["input_schema"])
                for b in content if b.get("type") == "tool_use"
            )
            usage = obj.get("usage") or {}
            msg_in = usage.get("input_tokens")
            parity_ok = counted_in is not None and msg_in == counted_in
            msg_ok = (
                str(obj.get("id", "")).startswith("msg_")
                and obj.get("type") == "message"
                and obj.get("role") == "assistant"
                and obj.get("stop_reason") in VALID_ANTHROPIC_STOP_REASONS
                and blocks_valid
                and has_tool
                and tool_schema_ok
            )
            detail_msg = f"id={obj.get('id')} stop={obj.get('stop_reason')} types={[b.get('type') for b in content]} count_parity={msg_in}=={counted_in}"
        except json.JSONDecodeError as exc:
            detail_msg = f"invalid JSON: {exc}"
    _check(checks, "anthropic_messages_nonstream_tool_thinking", msg_ok, detail_msg)
    _check(checks, "anthropic_count_tokens_exact_parity", parity_ok, detail_msg)

    # 3. Anthropic streaming SSE lifecycle
    stream_body = dict(rich_anth_body, stream=True)
    stream_hdrs = dict(anth_hdrs, Accept="text/event-stream")
    st_sse, hdrs_sse, raw_sse = http_request(
        args.base_url, "/v1/messages", method="POST", payload=stream_body,
        headers=stream_hdrs, timeout=args.timeout, insecure=args.insecure,
    )
    if st_sse == 200 and "text/event-stream" in hdrs_sse.get("content-type", "").lower():
        ok_sse, sse_errs, sse_info = validate_anthropic_sse_lifecycle(raw_sse, expected_tool_schema=READ_FILE_TOOL_ANTHROPIC["input_schema"])
        stream_parity = counted_in is not None and sse_info["input_tokens"] == counted_in
        _check(
            checks,
            "anthropic_messages_sse_lifecycle",
            ok_sse and stream_parity,
            f"blocks={sse_info['block_types']} stop={sse_info['stop_reason']} in={sse_info['input_tokens']}=={counted_in} errs={sse_errs[:2]}",
        )
    else:
        _check(checks, "anthropic_messages_sse_lifecycle", False, f"http={st_sse} ct={hdrs_sse.get('content-type')}")

    # 4. llguidance OpenAI response_format: json_schema
    schema_payload = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": 128,
        "chat_template_kwargs": {"enable_thinking": False},
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "deployment_spec",
                "strict": True,
                "schema": STRUCTURED_SCHEMA,
            },
        },
        "messages": [{"role": "user", "content": "Output JSON for service 'sm75-gw', 4 replicas, gpu_arch 'sm_75', zero_spill true."}],
    }
    schema_ok = True
    schema_details: list[str] = []
    for t in range(args.constraint_trials):
        st_j, _, raw_j = http_request(
            args.base_url, "/v1/chat/completions", method="POST", payload=schema_payload,
            headers=openai_hdrs, timeout=args.timeout, insecure=args.insecure,
        )
        if st_j != 200:
            schema_ok = False
            schema_details.append(f"trial{t}:http={st_j}")
            continue
        try:
            content_str = json.loads(raw_j)["choices"][0]["message"]["content"]
            parsed_out = json.loads(content_str)
            v_errs = validate_json_schema(parsed_out, STRUCTURED_SCHEMA)
            if v_errs:
                schema_ok = False
                schema_details.append(f"trial{t}:{v_errs[0]}")
            else:
                schema_details.append(f"trial{t}:ok")
        except Exception as exc:
            schema_ok = False
            schema_details.append(f"trial{t}:{exc}")
    _check(checks, "llguidance_json_schema", schema_ok, ",".join(schema_details))

    # 5. tool_choice="required" + parallel_tool_calls=false (SingleToolStopMask)
    single_tool_payload = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": 160,
        "chat_template_kwargs": {"enable_thinking": False},
        "tools": [READ_FILE_TOOL_OPENAI],
        "tool_choice": "required",
        "parallel_tool_calls": False,
        "messages": [{"role": "user", "content": "Inspect both Cargo.toml and README.md using read_file."}],
    }
    st_ok_all = True
    st_details: list[str] = []
    for t in range(args.constraint_trials):
        st_t, _, raw_t = http_request(
            args.base_url, "/v1/chat/completions", method="POST", payload=single_tool_payload,
            headers=openai_hdrs, timeout=args.timeout, insecure=args.insecure,
        )
        if st_t != 200:
            st_ok_all = False
            st_details.append(f"trial{t}:http={st_t}")
            continue
        try:
            choice = json.loads(raw_t)["choices"][0]
            tcs = choice["message"].get("tool_calls") or []
            if len(tcs) != 1:
                st_ok_all = False
                st_details.append(f"trial{t}:count={len(tcs)}!=1")
                continue
            fn = tcs[0].get("function") or {}
            args_obj = json.loads(fn.get("arguments", ""))
            v_errs = validate_json_schema(args_obj, READ_FILE_TOOL_OPENAI["function"]["parameters"])
            if fn.get("name") != "read_file" or v_errs or choice.get("finish_reason") != "tool_calls":
                st_ok_all = False
                st_details.append(f"trial{t}:invalid(fr={choice.get('finish_reason')},errs={v_errs[:1]})")
            else:
                st_details.append(f"trial{t}:ok")
        except Exception as exc:
            st_ok_all = False
            st_details.append(f"trial{t}:{exc}")
    _check(checks, "single_tool_stop_mask", st_ok_all, ",".join(st_details))

    # 6. Illegal JSON Schema -> HTTP 400
    bad_schema_payload = {
        "model": model,
        "max_tokens": 16,
        "response_format": {"type": "json_schema", "json_schema": {"name": "bad", "schema": "not_an_object"}},
        "messages": [{"role": "user", "content": "hi"}],
    }
    st_bs, _, raw_bs = http_request(
        args.base_url, "/v1/chat/completions", method="POST", payload=bad_schema_payload,
        headers=openai_hdrs, timeout=args.timeout, insecure=args.insecure,
    )
    _check(checks, "illegal_json_schema_returns_400", st_bs == 400, f"http={st_bs} body={raw_bs[:120]}")

    # 7. SSRF protection (OpenAI + Anthropic) -> HTTP 400
    ssrf_openai = {
        "model": model,
        "max_tokens": 16,
        "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": SSRF_URL}}]}],
    }
    ssrf_anth = {
        "model": model,
        "max_tokens": 16,
        "messages": [{"role": "user", "content": [{"type": "image", "source": {"type": "url", "url": SSRF_URL}}]}],
    }
    st_so, _, raw_so = http_request(
        args.base_url, "/v1/chat/completions", method="POST", payload=ssrf_openai,
        headers=openai_hdrs, timeout=args.timeout, insecure=args.insecure,
    )
    st_sa, _, raw_sa = http_request(
        args.base_url, "/v1/messages", method="POST", payload=ssrf_anth,
        headers=anth_hdrs, timeout=args.timeout, insecure=args.insecure,
    )
    _check(
        checks, "ssrf_blocked_openai_400",
        st_so == 400 and ("ssrf" in raw_so.lower() or "blocked" in raw_so.lower()),
        f"http={st_so} body={raw_so[:120]}",
    )
    _check(
        checks, "ssrf_blocked_anthropic_400",
        st_sa == 400 and ("ssrf" in raw_sa.lower() or "blocked" in raw_sa.lower()),
        f"http={st_sa} body={raw_sa[:120]}",
    )

    # 8. --vision-disabled image rejection -> HTTP 400
    if args.vision_disabled:
        img_openai = {
            "model": model,
            "max_tokens": 16,
            "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": f"data:image/png;base64,{ONE_BY_ONE_PNG_B64}"}}]}],
        }
        img_anth = {
            "model": model,
            "max_tokens": 16,
            "messages": [{"role": "user", "content": [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": ONE_BY_ONE_PNG_B64}}]}],
        }
        st_vo, _, raw_vo = http_request(
            args.base_url, "/v1/chat/completions", method="POST", payload=img_openai,
            headers=openai_hdrs, timeout=args.timeout, insecure=args.insecure,
        )
        st_va, _, raw_va = http_request(
            args.base_url, "/v1/messages", method="POST", payload=img_anth,
            headers=anth_hdrs, timeout=args.timeout, insecure=args.insecure,
        )
        _check(checks, "vision_disabled_openai_400", st_vo == 400, f"http={st_vo} body={raw_vo[:120]}")
        _check(checks, "vision_disabled_anthropic_400", st_va == 400, f"http={st_va} body={raw_va[:120]}")

    return checks


# ---------------------------------------------------------------------------
# Diagnostics CLI Contract Checks (sm75-rt doctor / plan / audit-ptx)
# ---------------------------------------------------------------------------

def _run_json_cmd(cmd: list[str], timeout: float = 60.0) -> tuple[int, dict[str, Any] | None, str]:
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
    obj: dict[str, Any] | None = None
    try:
        parsed = json.loads(proc.stdout)
        if isinstance(parsed, dict):
            obj = parsed
    except json.JSONDecodeError:
        pass
    err = proc.stderr.strip() or proc.stdout.strip()[:240]
    return proc.returncode, obj, err


def run_cli_contracts(args: argparse.Namespace) -> list[dict[str, Any]]:
    checks: list[dict[str, Any]] = []
    bin_path = args.sm75_rt_bin

    # 1. sm75-rt doctor --json
    doc_cmd = [bin_path, "doctor", "--json"]
    if args.skip_p2p:
        doc_cmd.append("--skip-p2p")
    rc_d, obj_d, err_d = _run_json_cmd(doc_cmd)
    doc_ok = (
        rc_d == 0
        and isinstance(obj_d, dict)
        and obj_d.get("command") == "doctor"
        and "cuda_available" in obj_d
        and isinstance(obj_d.get("gpus"), list)
        and isinstance(obj_d.get("aot_library"), dict)
        and isinstance(obj_d.get("env"), dict)
        and isinstance(obj_d.get("warnings"), list)
    )
    _check(checks, "cli_doctor_json", doc_ok, f"rc={rc_d}" if doc_ok else f"rc={rc_d} err={err_d[:160]}")

    # 2. sm75-rt plan --json (verifies vision_comparison +0.96 GiB)
    plan_cmd = [bin_path, "plan", "--json"]
    if args.model_dir:
        plan_cmd.extend(["--model", args.model_dir])
    if args.pack:
        plan_cmd.extend(["--pack", args.pack])
    if args.plan_vram_gib is not None:
        plan_cmd.extend(["--vram-gib", str(args.plan_vram_gib)])
    for flag, val in (
        ("--arch", args.plan_arch),
        ("--quant", args.plan_quant),
        ("--kv-cache-dtype", args.plan_kv_cache_dtype),
        ("--tp", args.plan_tp),
        ("--ep", args.plan_ep),
        ("--dcp", args.plan_dcp),
        ("--dp", args.plan_dp),
    ):
        if val is not None:
            plan_cmd.extend([flag, str(val)])
    rc_p, obj_p, err_p = _run_json_cmd(plan_cmd)
    vis_gib: float | None = None
    plan_ok = False
    if rc_p == 0 and isinstance(obj_p, dict) and obj_p.get("command") == "plan" and obj_p.get("zero_gpu_alloc") is True:
        vc = obj_p.get("vision_comparison") or {}
        raw_vg = vc.get("savings_gib_per_rank")
        if _is_num(raw_vg):
            vis_gib = float(raw_vg)
            plan_ok = abs(vis_gib - 0.96) <= 0.02 and isinstance(obj_p.get("per_rank_budget"), dict) and isinstance(obj_p.get("kv_capacity"), dict)
    _check(checks, "cli_plan_vision_0_96_gib", plan_ok, f"rc={rc_p} savings_gib={vis_gib}" if plan_ok else f"rc={rc_p} savings_gib={vis_gib} err={err_p[:160]}")

    # 3. sm75-rt audit-ptx --strict --json
    aud_cmd = [bin_path, "audit-ptx", "--strict", "--json"]
    if args.aot_so:
        aud_cmd.extend(["--aot-so", args.aot_so])
    if args.humming_so:
        aud_cmd.extend(["--humming-so", args.humming_so])
    rc_a, obj_a, err_a = _run_json_cmd(aud_cmd)
    aud_ok = False
    if rc_a == 0 and isinstance(obj_a, dict) and obj_a.get("command") == "audit-ptx" and obj_a.get("strict") is True and obj_a.get("passed") is True:
        arts = obj_a.get("artifacts") or []
        aud_ok = bool(arts) and all(
            a.get("passed") is True
            and (a.get("elf_arch") or {}).get("archs") == ["sm_75"]
            and (a.get("elf_arch") or {}).get("has_sm_70") is False
            and (a.get("resource_usage") or {}).get("local_violation_count", 1) == 0
            and (a.get("resource_usage") or {}).get("violation_count", 1) == 0
            and (a.get("resource_usage") or {}).get("smem_violation_count", 1) == 0
            for a in arts
        )
    _check(checks, "cli_audit_ptx_strict_json", aud_ok, f"rc={rc_a} passed={obj_a.get('passed') if obj_a else None}" if aud_ok else f"rc={rc_a} err={err_a[:160]}")

    return checks


# ---------------------------------------------------------------------------
# Offline Self-Test (loopback mock HTTP server + fake CLI script)
# ---------------------------------------------------------------------------

def _make_mock_handler(expected_key: str, counted_tokens: int) -> type[http.server.BaseHTTPRequestHandler]:
    class MockHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, obj: dict[str, Any]) -> None:
            data = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _check_auth(self) -> bool:
            auth = self.headers.get("Authorization", "")
            xkey = self.headers.get("x-api-key", "")
            if auth == f"Bearer {expected_key}" or xkey == expected_key:
                return True
            self._send_json(401, {"error": {"type": "authentication_error", "message": "unauthorized"}})
            return False

        def do_GET(self) -> None:
            if self.path == "/v1/models":
                self._send_json(200, {"object": "list", "data": [{"id": "mock-qwen4"}]})
                return
            self._send_json(404, {"error": {"message": "not found"}})

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            if not self._check_auth():
                return

            if self.path == "/v1/messages/count_tokens":
                self._send_json(200, {"input_tokens": counted_tokens})
                return

            if self.path == "/v1/messages":
                msgs = body.get("messages") or []
                raw_s = json.dumps(msgs)
                if "169.254.169.254" in raw_s:
                    self._send_json(400, {"type": "error", "error": {"type": "invalid_request_error", "message": "blocked by SSRF policy"}})
                    return
                if "data:image/" in raw_s or '"type": "image"' in raw_s:
                    self._send_json(400, {"type": "error", "error": {"type": "invalid_request_error", "message": "vision disabled (SM75_VISION=0)"}})
                    return
                if body.get("stream"):
                    frames = [
                        ("message_start", {"type": "message_start", "message": {"id": "msg_mock1", "type": "message", "role": "assistant", "content": [], "model": "mock-qwen4", "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": counted_tokens, "output_tokens": 0}}}),
                        ("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": ""}}),
                        ("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "Inspect Cargo.toml."}}),
                        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
                        ("content_block_start", {"type": "content_block_start", "index": 1, "content_block": {"type": "tool_use", "id": "toolu_mock1", "name": "read_file", "input": {}}}),
                        ("content_block_delta", {"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta", "partial_json": '{"path":"Cargo.toml"}'}}),
                        ("content_block_stop", {"type": "content_block_stop", "index": 1}),
                        ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "tool_use", "stop_sequence": None}, "usage": {"output_tokens": 18}}),
                        ("message_stop", {"type": "message_stop"}),
                    ]
                    payload = "".join(f"event: {ev}\ndata: {json.dumps(obj)}\n\n" for ev, obj in frames).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                    return
                self._send_json(200, {
                    "id": "msg_mock1",
                    "type": "message",
                    "role": "assistant",
                    "model": "mock-qwen4",
                    "content": [
                        {"type": "thinking", "thinking": "Need to read Cargo.toml."},
                        {"type": "tool_use", "id": "toolu_mock1", "name": "read_file", "input": {"path": "Cargo.toml"}},
                    ],
                    "stop_reason": "tool_use",
                    "stop_sequence": None,
                    "usage": {"input_tokens": counted_tokens, "output_tokens": 18},
                })
                return

            if self.path == "/v1/chat/completions":
                raw_s = json.dumps(body)
                if "169.254.169.254" in raw_s:
                    self._send_json(400, {"error": {"type": "invalid_request_error", "message": "blocked remote image URL (SSRF policy)"}})
                    return
                if "data:image/" in raw_s:
                    self._send_json(400, {"error": {"type": "invalid_request_error", "message": "vision disabled (SM75_VISION=0)"}})
                    return
                rf = body.get("response_format") or {}
                if rf.get("type") == "json_schema":
                    sc = (rf.get("json_schema") or {}).get("schema")
                    if not isinstance(sc, (dict, bool)):
                        self._send_json(400, {"error": {"type": "invalid_request_error", "message": "JSON Schema must be an object or boolean"}})
                        return
                    self._send_json(200, {
                        "id": "chatcmpl-mock1",
                        "choices": [{
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {"role": "assistant", "content": json.dumps({"service": "sm75-gw", "replicas": 4, "gpu_arch": "sm_75", "zero_spill": True})},
                        }],
                    })
                    return
                if body.get("tool_choice") == "required":
                    self._send_json(200, {
                        "id": "chatcmpl-mock2",
                        "choices": [{
                            "index": 0,
                            "finish_reason": "tool_calls",
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [{
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {"name": "read_file", "arguments": '{"path":"Cargo.toml"}'},
                                }],
                            },
                        }],
                    })
                    return
            self._send_json(400, {"error": {"message": "unhandled mock request"}})

    return MockHandler


def run_self_test() -> int:
    failures: list[str] = []

    def assert_ok(cond: bool, msg: str) -> None:
        if not cond:
            failures.append(msg)

    # 1. JSON Schema validator unit checks
    assert_ok(not validate_json_schema({"service": "a", "replicas": 4, "gpu_arch": "sm_75", "zero_spill": True}, STRUCTURED_SCHEMA), "valid schema rejected")
    assert_ok(bool(validate_json_schema({"service": "a", "replicas": True, "gpu_arch": "sm_75", "zero_spill": True}, STRUCTURED_SCHEMA)), "bool passed as integer")
    assert_ok(bool(validate_json_schema({"service": "a", "replicas": 4, "gpu_arch": "sm_70", "zero_spill": True}, STRUCTURED_SCHEMA)), "invalid enum accepted")
    assert_ok(bool(validate_json_schema({"service": "a", "replicas": 4, "gpu_arch": "sm_75", "zero_spill": True, "extra": 1}, STRUCTURED_SCHEMA)), "additionalProperties accepted")

    # 2. SSE honest abnormal EOF checks (OpenAI & Anthropic)
    bad_openai_good = 'data: {"choices":[{"delta":{"content":"partial"}}]}\n\nevent: error\ndata: {"error":{"code":"stream_premature_eof","message":"eof"}}\n\n'
    bad_openai_lie = 'data: {"choices":[{"delta":{"content":"partial"},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n'
    bad_anth_good = 'event: error\ndata: {"type":"error","error":{"type":"api_error","code":"stream_premature_eof","message":"eof"}}\n\n'
    bad_anth_lie = 'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn"}}\n\nevent: message_stop\ndata: {"type":"message_stop"}\n\n'
    assert_ok(validate_sse_honest_abnormal_eof(bad_openai_good, "openai")[0], "honest OpenAI EOF failed")
    assert_ok(not validate_sse_honest_abnormal_eof(bad_openai_lie, "openai")[0], "dishonest OpenAI EOF passed")
    assert_ok(validate_sse_honest_abnormal_eof(bad_anth_good, "anthropic")[0], "honest Anthropic EOF failed")
    assert_ok(not validate_sse_honest_abnormal_eof(bad_anth_lie, "anthropic")[0], "dishonest Anthropic EOF passed")

    # 3. Full loopback HTTP + mock CLI end-to-end test
    secret = "test-v030-secret"
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _make_mock_handler(secret, 42))
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with tempfile.TemporaryDirectory() as td:
            mock_py = Path(td) / "mock_sm75_rt.py"
            mock_py.write_text(
                "import json, sys\n"
                "cmd = sys.argv[1]\n"
                "if cmd == 'doctor':\n"
                "  print(json.dumps({'command':'doctor','cuda_available':True,'gpus':[],'aot_library':{'loaded':True},'env':{'vision_enabled':False},'warnings':[]}))\n"
                "elif cmd == 'plan':\n"
                "  print(json.dumps({'command':'plan','zero_gpu_alloc':True,'per_rank_budget':{},'kv_capacity':{},'vision_comparison':{'savings_gib_per_rank':0.96,'extra_kv_tokens_if_off':4096}}))\n"
                "elif cmd == 'audit-ptx':\n"
                "  print(json.dumps({'command':'audit-ptx','strict':True,'passed':True,'artifacts':[{'passed':True,'role':'aot','elf_arch':{'archs':['sm_75'],'has_sm_70':False},'resource_usage':{'local_violation_count':0,'violation_count':0,'smem_violation_count':0}}]}))\n"
                "else:\n"
                "  sys.exit(2)\n",
                encoding="utf-8",
                newline="\n",
            )
            mock_args = parse_args([
                "--base-url", f"http://127.0.0.1:{port}",
                "--api-key", secret,
                "--model", "mock-qwen4",
                "--vision-disabled",
                "--constraint-trials", "2",
            ])
            http_checks = run_http_contracts(mock_args, "mock-qwen4")
            for c in http_checks:
                assert_ok(c["passed"], f"mock HTTP check failed: {c}")

            # Run CLI contract logic directly via python mock wrapper
            orig_run = subprocess.run

            def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
                return orig_run([sys.executable, "-B", str(mock_py)] + cmd[1:], **kwargs)

            globals()["subprocess"].run = fake_run  # type: ignore[assignment]
            try:
                cli_checks = run_cli_contracts(mock_args)
            finally:
                globals()["subprocess"].run = orig_run  # type: ignore[assignment]
            for c in cli_checks:
                assert_ok(c["passed"], f"mock CLI check failed: {c}")
    finally:
        server.shutdown()
        server.server_close()

    if failures:
        for f in failures:
            print(f"[SELF-TEST FAIL] {f}", file=sys.stderr)
        return 1
    print("[SELF-TEST PASS] test_v030_gateway_and_pack.py: Anthropic SSE/count_tokens/auth, llguidance, SingleToolStopMask, EOF honesty, SSRF, vision-off, doctor/plan/audit-ptx OK.")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="VLLM-SM75-RT v0.3.0 gateway & CLI contract acceptance suite (stdlib only).")
    p.add_argument("--base-url", default="http://127.0.0.1:8000", help="Target sm75-rt HTTP base URL.")
    p.add_argument("--api-key", default=None, help="API key for Bearer & x-api-key tests (falls back to $VLLM_API_KEY).")
    p.add_argument("--model", default=None, help="Model ID (auto-discovered from /v1/models when omitted).")
    p.add_argument("--sm75-rt-bin", default="sm75-rt", help="Path to `sm75-rt` binary for diagnostic CLI checks.")
    p.add_argument("--aot-so", default=None, help="Path to `libvllm_sm75_aot.so` for `audit-ptx --strict`.")
    p.add_argument("--humming-so", default=None, help="Path to `libhumming_sm75_aot.so` for `audit-ptx --strict`.")
    p.add_argument("--model-dir", default=None, help="Model dir passed to `sm75-rt plan --model`.")
    p.add_argument("--pack", default=None, help="Optional `.sm75pack` path passed to `sm75-rt plan --pack`.")
    p.add_argument("--plan-vram-gib", type=float, default=None, help="Optional `--vram-gib` for `sm75-rt plan`.")
    p.add_argument("--plan-arch", default=None)
    p.add_argument("--plan-quant", default=None)
    p.add_argument("--plan-kv-cache-dtype", default=None)
    p.add_argument("--plan-tp", type=int, default=None)
    p.add_argument("--plan-ep", type=int, default=None)
    p.add_argument("--plan-dcp", type=int, default=None)
    p.add_argument("--plan-dp", type=int, default=None)
    p.add_argument("--skip-p2p", action="store_true", help="Pass `--skip-p2p` to `sm75-rt doctor`.")
    p.add_argument("--vision-disabled", action="store_true", help="Assert image requests return HTTP 400.")
    p.add_argument("--constraint-trials", type=int, default=2, help="Repeated trials for schema/SingleToolStopMask checks.")
    p.add_argument("--skip-http", action="store_true", help="Skip HTTP gateway checks.")
    p.add_argument("--skip-cli", action="store_true", help="Skip diagnostic CLI checks.")
    p.add_argument("--timeout", type=float, default=120.0, help="Per-request HTTP timeout in seconds.")
    p.add_argument("--insecure", action="store_true", help="Skip TLS cert verification.")
    p.add_argument("--json-out", type=Path, default=None, help="Write structured JSON test report to path.")
    p.add_argument("--self-test", action="store_true", help="Run offline loopback mock self-test and exit.")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        return run_self_test()

    args.api_key = args.api_key or os.environ.get("VLLM_API_KEY") or None
    all_checks: list[dict[str, Any]] = []

    if not args.skip_http:
        model = args.model or discover_model_id(args.base_url, args.api_key, timeout=20.0, insecure=args.insecure)
        print(f"[INFO] Running HTTP gateway contracts against {args.base_url} (model={model})", flush=True)
        all_checks.extend(run_http_contracts(args, model))

    if not args.skip_cli:
        print(f"[INFO] Running diagnostic CLI contracts using {args.sm75_rt_bin}", flush=True)
        all_checks.extend(run_cli_contracts(args))

    passed = bool(all_checks) and all(c["passed"] for c in all_checks)
    report = {
        "schema": "sm75-rt-v030-gateway-pack-v1",
        "base_url": args.base_url,
        "sm75_rt_bin": args.sm75_rt_bin,
        "vision_disabled": bool(args.vision_disabled),
        "passed": passed,
        "total_checks": len(all_checks),
        "passed_checks": sum(1 for c in all_checks if c["passed"]),
        "checks": all_checks,
    }
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
        print(f"[INFO] Wrote JSON report to {args.json_out}", flush=True)
    print(f"\n[{'PASS' if passed else 'FAIL'}] {report['passed_checks']}/{report['total_checks']} checks passed.")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
