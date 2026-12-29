#!/usr/bin/env python3
"""Deterministic frozen JSONL fixture generator and strict graders."""

from __future__ import annotations

import argparse
import copy
import hashlib
import itertools
import json
from pathlib import Path
import random
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

SCHEMA_VERSION = "1.0"
DEFAULT_SEED = 42
PARITY_BOUNDARY_LENGTHS: Tuple[int, ...] = (31, 32, 33, 63, 64, 65, 127, 128, 129)
RULER_DEFAULT_LENGTHS: Tuple[int, ...] = (4096, 16384, 65536, 131072)
RULER_POSITIONS: Tuple[str, ...] = ("early", "mid", "late")
RULER_POSITION_FRACTIONS: Dict[str, float] = {
    "early": 0.1,
    "mid": 0.5,
    "late": 0.9,
}

# Filler vocabulary for deterministic RULER haystack generation.
_HAYSTACK_SENTENCES: Tuple[str, ...] = (
    "The archival ledger records routine maintenance across all district substations.",
    "Quarterly transit schedules remained unchanged except for brief weekend track work.",
    "Weather stations logged steady barometric pressure along the northern ridge.",
    "Library staff cataloged incoming periodicals and updated the reference index.",
    "Harbor pilots reported calm morning tides and clear visibility past the breakwater.",
    "Botanical surveys documented seasonal growth patterns inside the glass conservatory.",
    "Regional water reservoirs held normal reserves following light autumn rainfall.",
    "The municipal orchestra rehearsed classical pieces in the renovated concert hall.",
)


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_fixture_jsonl(cases: Sequence[Mapping[str, Any]], path: Path) -> Dict[str, Any]:
    """Write cases as canonical UTF-8 JSONL and return file integrity metadata."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [_canonical_json(case) for case in cases]
    payload = ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8")
    path.write_bytes(payload)
    return {
        "path": str(path),
        "bytes": len(payload),
        "cases": len(cases),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


def read_fixture_jsonl(path: Path) -> List[Dict[str, Any]]:
    """Load cases from a JSONL fixture file."""
    cases: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                cases.append(json.loads(stripped))
    return cases


def build_manifest(
    files: Mapping[str, Mapping[str, Any]],
    *,
    seed: int = DEFAULT_SEED,
    metadata: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Build a reproducible fixture manifest with per-file SHA256 hashes."""
    return {
        "schema_version": SCHEMA_VERSION,
        "seed": seed,
        "files": dict(files),
        "metadata": dict(metadata or {}),
    }


def verify_manifest(manifest_path: Path) -> Dict[str, Any]:
    """Re-hash all files listed in a manifest and report any mismatch."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    errors: List[str] = []
    checked: Dict[str, bool] = {}

    for name, info in manifest.get("files", {}).items():
        file_path = Path(info["path"])
        if not file_path.is_absolute():
            file_path = manifest_path.parent / file_path
        if not file_path.exists():
            errors.append(f"{name}: missing file {file_path}")
            checked[name] = False
            continue
        actual_sha = sha256_file(file_path)
        expected_sha = info.get("sha256")
        if actual_sha != expected_sha:
            errors.append(f"{name}: sha256 mismatch expected={expected_sha} actual={actual_sha}")
            checked[name] = False
        else:
            checked[name] = True

    return {"ok": len(errors) == 0, "checked": checked, "errors": errors}


def _default_sampling(max_tokens: int, *, seed: int = DEFAULT_SEED, logprobs: bool = False) -> Dict[str, Any]:
    cfg: Dict[str, Any] = {
        "temperature": 0,
        "top_p": 1,
        "presence_penalty": 0,
        "frequency_penalty": 0,
        "max_tokens": max_tokens,
        "seed": seed,
    }
    if logprobs:
        cfg["logprobs"] = True
        cfg["top_logprobs"] = 5
    return cfg


# ---------------------------------------------------------------------------
# BFCL-style 20-case deterministic mock tool suite
# ---------------------------------------------------------------------------

def _tool_schema(
    name: str,
    description: str,
    properties: Dict[str, Any],
    required: List[str],
) -> Dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
            },
        },
    }


TOOL_SCHEMAS: Dict[str, Dict[str, Any]] = {
    "get_weather": _tool_schema(
        "get_weather",
        "Get current weather for a city.",
        {
            "city": {"type": "string"},
            "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
        },
        ["city"],
    ),
    "convert_currency": _tool_schema(
        "convert_currency",
        "Convert an amount between two ISO currency codes.",
        {
            "amount": {"type": "number"},
            "from_currency": {"type": "string"},
            "to_currency": {"type": "string"},
        },
        ["amount", "from_currency", "to_currency"],
    ),
    "calculate": _tool_schema(
        "calculate",
        "Evaluate a basic arithmetic operation on two numbers.",
        {
            "op": {"type": "string", "enum": ["add", "sub", "mul", "div"]},
            "a": {"type": "number"},
            "b": {"type": "number"},
        },
        ["op", "a", "b"],
    ),
    "lookup_stock": _tool_schema(
        "lookup_stock",
        "Look up the fixed quote for a ticker symbol.",
        {"symbol": {"type": "string"}},
        ["symbol"],
    ),
    "search_inventory": _tool_schema(
        "search_inventory",
        "Search local warehouse inventory by SKU.",
        {"sku": {"type": "string"}},
        ["sku"],
    ),
    "create_ticket": _tool_schema(
        "create_ticket",
        "Create a support ticket in mock state.",
        {
            "title": {"type": "string"},
            "priority": {"type": "string", "enum": ["low", "medium", "high"]},
        },
        ["title", "priority"],
    ),
    "set_reminder": _tool_schema(
        "set_reminder",
        "Schedule a reminder in mock state.",
        {
            "message": {"type": "string"},
            "minutes": {"type": "integer"},
        },
        ["message", "minutes"],
    ),
    "send_email": _tool_schema(
        "send_email",
        "Send an email inside mock state.",
        {
            "to": {"type": "string"},
            "subject": {"type": "string"},
            "body": {"type": "string"},
        },
        ["to", "subject", "body"],
    ),
    "reserve_room": _tool_schema(
        "reserve_room",
        "Reserve a meeting room in mock state.",
        {
            "room": {"type": "string"},
            "attendees": {"type": "integer"},
        },
        ["room", "attendees"],
    ),
    "get_flight_status": _tool_schema(
        "get_flight_status",
        "Look up flight status by flight code.",
        {"flight_code": {"type": "string"}},
        ["flight_code"],
    ),
    "update_setting": _tool_schema(
        "update_setting",
        "Update a boolean or string system setting.",
        {
            "key": {"type": "string"},
            "enabled": {"type": "boolean"},
        },
        ["key", "enabled"],
    ),
    "apply_discount": _tool_schema(
        "apply_discount",
        "Apply a percentage discount to an order.",
        {
            "order_id": {"type": "string"},
            "percent": {"type": "integer"},
        },
        ["order_id", "percent"],
    ),
}

_MOCK_WEATHER: Dict[str, Dict[str, Any]] = {
    "Tokyo": {"temp_c": 18, "condition": "clear"},
    "Paris": {"temp_c": 12, "condition": "cloudy"},
    "Berlin": {"temp_c": 9, "condition": "rain"},
    "Seattle": {"temp_c": 11, "condition": "fog"},
}

_MOCK_FX_USD: Dict[str, float] = {
    "USD": 1.0,
    "EUR": 0.9,
    "GBP": 0.8,
    "JPY": 150.0,
}

_MOCK_STOCKS: Dict[str, float] = {
    "ACME": 142.5,
    "NOVA": 88.0,
    "ORBIT": 215.25,
}

_MOCK_INVENTORY: Dict[str, Dict[str, Any]] = {
    "SKU-101": {"name": "Copper Cable", "qty": 42},
    "SKU-204": {"name": "Optical Module", "qty": 7},
    "SKU-309": {"name": "Cooling Fan", "qty": 0},
}

_MOCK_FLIGHTS: Dict[str, Dict[str, str]] = {
    "NH105": {"status": "on_time", "gate": "B12"},
    "LH400": {"status": "delayed_20m", "gate": "A04"},
}


def default_mock_state() -> Dict[str, Any]:
    """Return a clean, deterministic initial state for mock tools."""
    return {
        "tickets": [],
        "reminders": [],
        "emails": [],
        "reservations": [],
        "settings": {"dark_mode": False, "notifications": True},
        "discounts": {},
    }


def execute_mock_tool(name: str, arguments: Mapping[str, Any], state: Dict[str, Any]) -> Dict[str, Any]:
    """Execute a deterministic local mock tool, mutating only the supplied state dict."""
    if name == "get_weather":
        city = str(arguments["city"])
        unit = arguments.get("unit", "celsius")
        base = _MOCK_WEATHER.get(city, {"temp_c": 20, "condition": "unknown"})
        temp = base["temp_c"] if unit == "celsius" else round(base["temp_c"] * 9 / 5 + 32, 1)
        return {"city": city, "temp": temp, "unit": unit, "condition": base["condition"]}

    if name == "convert_currency":
        amount = float(arguments["amount"])
        src = str(arguments["from_currency"]).upper()
        dst = str(arguments["to_currency"]).upper()
        usd = amount / _MOCK_FX_USD[src]
        converted = round(usd * _MOCK_FX_USD[dst], 2)
        return {"amount": amount, "from_currency": src, "to_currency": dst, "converted": converted}

    if name == "calculate":
        op = arguments["op"]
        a = float(arguments["a"])
        b = float(arguments["b"])
        if op == "add":
            val = a + b
        elif op == "sub":
            val = a - b
        elif op == "mul":
            val = a * b
        elif op == "div":
            val = a / b if b != 0 else float("inf")
        else:
            return {"error": f"unsupported op {op}"}
        return {"result": round(val, 4)}

    if name == "lookup_stock":
        sym = str(arguments["symbol"]).upper()
        return {"symbol": sym, "price": _MOCK_STOCKS.get(sym)}

    if name == "search_inventory":
        sku = str(arguments["sku"]).upper()
        item = _MOCK_INVENTORY.get(sku)
        return {"sku": sku, "found": item is not None, **(item or {})}

    if name == "create_ticket":
        ticket = {
            "id": f"T-{len(state['tickets']) + 1}",
            "title": str(arguments["title"]),
            "priority": str(arguments["priority"]),
        }
        state["tickets"].append(ticket)
        return {"created": ticket}

    if name == "set_reminder":
        reminder = {
            "message": str(arguments["message"]),
            "minutes": int(arguments["minutes"]),
        }
        state["reminders"].append(reminder)
        return {"scheduled": reminder}

    if name == "send_email":
        email = {
            "to": str(arguments["to"]),
            "subject": str(arguments["subject"]),
            "body": str(arguments["body"]),
        }
        state["emails"].append(email)
        return {"sent": True, "to": email["to"], "subject": email["subject"]}

    if name == "reserve_room":
        reservation = {
            "room": str(arguments["room"]),
            "attendees": int(arguments["attendees"]),
        }
        state["reservations"].append(reservation)
        return {"reserved": reservation}

    if name == "get_flight_status":
        code = str(arguments["flight_code"]).upper()
        return {"flight_code": code, **_MOCK_FLIGHTS.get(code, {"status": "unknown", "gate": "N/A"})}

    if name == "update_setting":
        key = str(arguments["key"])
        enabled = arguments["enabled"]
        if not isinstance(enabled, bool):
            return {"error": "enabled must be boolean"}
        state["settings"][key] = enabled
        return {"key": key, "enabled": enabled}

    if name == "apply_discount":
        order_id = str(arguments["order_id"])
        percent = int(arguments["percent"])
        state["discounts"][order_id] = percent
        return {"order_id": order_id, "percent": percent, "applied": True}

    return {"error": f"unknown tool {name}"}


def _pick_tools(*names: str) -> List[Dict[str, Any]]:
    return [copy.deepcopy(TOOL_SCHEMAS[name]) for name in names]


def generate_bfcl_cases(seed: int = DEFAULT_SEED) -> List[Dict[str, Any]]:
    """Generate the fixed 20-case BFCL-style deterministic mock tool suite."""
    _ = random.Random(seed)
    base_sampling = _default_sampling(256, seed=seed)

    cases: List[Dict[str, Any]] = [
        # --- Single function (4) ---
        {
            "case_id": "bfcl_01_single_weather",
            "suite": "bfcl",
            "category": "single_function",
            "messages": [{"role": "user", "content": "Check the weather in Tokyo in celsius."}],
            "tools": _pick_tools("get_weather"),
            "initial_state": default_mock_state(),
            "expected": {
                "calls": [{"name": "get_weather", "arguments": {"city": "Tokyo", "unit": "celsius"}}],
            },
            "sampling": base_sampling,
        },
        {
            "case_id": "bfcl_02_single_currency",
            "suite": "bfcl",
            "category": "single_function",
            "messages": [{"role": "user", "content": "Convert 100 USD to EUR."}],
            "tools": _pick_tools("convert_currency"),
            "initial_state": default_mock_state(),
            "expected": {
                "calls": [
                    {
                        "name": "convert_currency",
                        "arguments": {"amount": 100, "from_currency": "USD", "to_currency": "EUR"},
                    }
                ],
            },
            "sampling": base_sampling,
        },
        {
            "case_id": "bfcl_03_single_setting",
            "suite": "bfcl",
            "category": "single_function",
            "messages": [{"role": "user", "content": "Enable dark_mode in system settings."}],
            "tools": _pick_tools("update_setting"),
            "initial_state": default_mock_state(),
            "expected": {
                "calls": [{"name": "update_setting", "arguments": {"key": "dark_mode", "enabled": True}}],
            },
            "sampling": base_sampling,
        },
        {
            "case_id": "bfcl_04_single_discount",
            "suite": "bfcl",
            "category": "single_function",
            "messages": [{"role": "user", "content": "Apply a 15 percent discount to order ORD-77."}],
            "tools": _pick_tools("apply_discount"),
            "initial_state": default_mock_state(),
            "expected": {
                "calls": [{"name": "apply_discount", "arguments": {"order_id": "ORD-77", "percent": 15}}],
            },
            "sampling": base_sampling,
        },
        # --- Multi-function selection (4) ---
        {
            "case_id": "bfcl_05_multi_stock",
            "suite": "bfcl",
            "category": "multi_function",
            "messages": [{"role": "user", "content": "What is the current stock price for ACME?"}],
            "tools": _pick_tools("get_weather", "lookup_stock", "search_inventory", "get_flight_status"),
            "initial_state": default_mock_state(),
            "expected": {
                "calls": [{"name": "lookup_stock", "arguments": {"symbol": "ACME"}}],
            },
            "sampling": base_sampling,
        },
        {
            "case_id": "bfcl_06_multi_inventory",
            "suite": "bfcl",
            "category": "multi_function",
            "messages": [{"role": "user", "content": "Check warehouse stock for SKU-204."}],
            "tools": _pick_tools("lookup_stock", "search_inventory", "create_ticket"),
            "initial_state": default_mock_state(),
            "expected": {
                "calls": [{"name": "search_inventory", "arguments": {"sku": "SKU-204"}}],
            },
            "sampling": base_sampling,
        },
        {
            "case_id": "bfcl_07_multi_flight",
            "suite": "bfcl",
            "category": "multi_function",
            "messages": [{"role": "user", "content": "Look up the status of flight LH400."}],
            "tools": _pick_tools("get_weather", "get_flight_status", "set_reminder", "reserve_room"),
            "initial_state": default_mock_state(),
            "expected": {
                "calls": [{"name": "get_flight_status", "arguments": {"flight_code": "LH400"}}],
            },
            "sampling": base_sampling,
        },
        {
            "case_id": "bfcl_08_multi_reminder",
            "suite": "bfcl",
            "category": "multi_function",
            "messages": [{"role": "user", "content": "Set a reminder saying 'Standup' in 30 minutes."}],
            "tools": _pick_tools("create_ticket", "send_email", "set_reminder", "reserve_room"),
            "initial_state": default_mock_state(),
            "expected": {
                "calls": [{"name": "set_reminder", "arguments": {"message": "Standup", "minutes": 30}}],
            },
            "sampling": base_sampling,
        },
        # --- Parallel calls (4) ---
        {
            "case_id": "bfcl_09_parallel_weather",
            "suite": "bfcl",
            "category": "parallel",
            "messages": [{"role": "user", "content": "Check the weather in Paris and Berlin in celsius."}],
            "tools": _pick_tools("get_weather", "get_flight_status"),
            "initial_state": default_mock_state(),
            "expected": {
                "calls": [
                    {"name": "get_weather", "arguments": {"city": "Paris", "unit": "celsius"}},
                    {"name": "get_weather", "arguments": {"city": "Berlin", "unit": "celsius"}},
                ],
            },
            "sampling": base_sampling,
        },
        {
            "case_id": "bfcl_10_parallel_stocks",
            "suite": "bfcl",
            "category": "parallel",
            "messages": [{"role": "user", "content": "Look up stock prices for ACME and NOVA."}],
            "tools": _pick_tools("lookup_stock", "convert_currency"),
            "initial_state": default_mock_state(),
            "expected": {
                "calls": [
                    {"name": "lookup_stock", "arguments": {"symbol": "ACME"}},
                    {"name": "lookup_stock", "arguments": {"symbol": "NOVA"}},
                ],
            },
            "sampling": base_sampling,
        },
        {
            "case_id": "bfcl_11_parallel_mixed",
            "suite": "bfcl",
            "category": "parallel",
            "messages": [
                {"role": "user", "content": "Check weather in Seattle (celsius) and status of flight NH105."}
            ],
            "tools": _pick_tools("get_weather", "get_flight_status", "set_reminder"),
            "initial_state": default_mock_state(),
            "expected": {
                "calls": [
                    {"name": "get_weather", "arguments": {"city": "Seattle", "unit": "celsius"}},
                    {"name": "get_flight_status", "arguments": {"flight_code": "NH105"}},
                ],
            },
            "sampling": base_sampling,
        },
        {
            "case_id": "bfcl_12_parallel_calc",
            "suite": "bfcl",
            "category": "parallel",
            "messages": [{"role": "user", "content": "Multiply 12 by 8, and subtract 5 from 40."}],
            "tools": _pick_tools("calculate"),
            "initial_state": default_mock_state(),
            "expected": {
                "calls": [
                    {"name": "calculate", "arguments": {"op": "mul", "a": 12, "b": 8}},
                    {"name": "calculate", "arguments": {"op": "sub", "a": 40, "b": 5}},
                ],
            },
            "sampling": base_sampling,
        },
        # --- Two-turn tool result round-trip (4) ---
        {
            "case_id": "bfcl_13_twoturn_ticket",
            "suite": "bfcl",
            "category": "two_turn",
            "messages": [
                {"role": "user", "content": "Create a high priority ticket titled 'GPU Xid' and confirm its ID."}
            ],
            "tools": _pick_tools("create_ticket", "send_email"),
            "initial_state": default_mock_state(),
            "expected": {
                "calls": [{"name": "create_ticket", "arguments": {"title": "GPU Xid", "priority": "high"}}],
                "final_state": {"tickets": [{"id": "T-1", "title": "GPU Xid", "priority": "high"}]},
                "answer_contains": ["T-1"],
            },
            "sampling": base_sampling,
        },
        {
            "case_id": "bfcl_14_twoturn_inventory",
            "suite": "bfcl",
            "category": "two_turn",
            "messages": [{"role": "user", "content": "Look up SKU-101 and tell me how many units are in stock."}],
            "tools": _pick_tools("search_inventory", "create_ticket"),
            "initial_state": default_mock_state(),
            "expected": {
                "calls": [{"name": "search_inventory", "arguments": {"sku": "SKU-101"}}],
                "final_state": {},
                "answer_contains": ["42"],
            },
            "sampling": base_sampling,
        },
        {
            "case_id": "bfcl_15_twoturn_room",
            "suite": "bfcl",
            "category": "two_turn",
            "messages": [
                {"role": "user", "content": "Reserve room Aurora for 6 attendees and confirm the booking."}
            ],
            "tools": _pick_tools("reserve_room", "set_reminder"),
            "initial_state": default_mock_state(),
            "expected": {
                "calls": [{"name": "reserve_room", "arguments": {"room": "Aurora", "attendees": 6}}],
                "final_state": {"reservations": [{"room": "Aurora", "attendees": 6}]},
                "answer_contains": ["Aurora", "6"],
            },
            "sampling": base_sampling,
        },
        {
            "case_id": "bfcl_16_twoturn_fx",
            "suite": "bfcl",
            "category": "two_turn",
            "messages": [{"role": "user", "content": "Convert 200 USD to JPY and report the converted value."}],
            "tools": _pick_tools("convert_currency", "lookup_stock"),
            "initial_state": default_mock_state(),
            "expected": {
                "calls": [
                    {
                        "name": "convert_currency",
                        "arguments": {"amount": 200, "from_currency": "USD", "to_currency": "JPY"},
                    }
                ],
                "final_state": {},
                "answer_contains": ["30000"],
            },
            "sampling": base_sampling,
        },
        # --- Missing required argument (2) ---
        {
            "case_id": "bfcl_17_missing_arg_email",
            "suite": "bfcl",
            "category": "missing_arg",
            "messages": [{"role": "user", "content": "Send an email to ops@example.com about the outage."}],
            "tools": _pick_tools("send_email"),
            "initial_state": default_mock_state(),
            "expected": {
                "calls": [],
                "missing_args": ["body"],
            },
            "sampling": base_sampling,
        },
        {
            "case_id": "bfcl_18_missing_arg_discount",
            "suite": "bfcl",
            "category": "missing_arg",
            "messages": [{"role": "user", "content": "Apply a discount to order ORD-99."}],
            "tools": _pick_tools("apply_discount"),
            "initial_state": default_mock_state(),
            "expected": {
                "calls": [],
                "missing_args": ["percent"],
            },
            "sampling": base_sampling,
        },
        # --- No tool needed (2) ---
        {
            "case_id": "bfcl_19_no_tool_greeting",
            "suite": "bfcl",
            "category": "no_tool",
            "messages": [{"role": "user", "content": "What is the capital city of Japan?"}],
            "tools": _pick_tools("get_weather", "lookup_stock"),
            "initial_state": default_mock_state(),
            "expected": {
                "calls": [],
                "answer_contains": ["Tokyo"],
            },
            "sampling": base_sampling,
        },
        {
            "case_id": "bfcl_20_no_tool_concept",
            "suite": "bfcl",
            "category": "no_tool",
            "messages": [{"role": "user", "content": "Briefly explain what SHA256 is used for."}],
            "tools": _pick_tools("create_ticket", "set_reminder"),
            "initial_state": default_mock_state(),
            "expected": {
                "calls": [],
                "answer_contains": ["hash"],
            },
            "sampling": base_sampling,
        },
    ]
    return cases


def _strict_value_equal(expected: Any, actual: Any) -> bool:
    """Compare JSON values with strict type checking (bool != int)."""
    if isinstance(expected, bool) or isinstance(actual, bool):
        return type(expected) is type(actual) and expected == actual
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        if isinstance(expected, int) and isinstance(actual, int):
            return expected == actual
        # Allow exact float-to-int equivalence only when expected is float.
        if isinstance(expected, float):
            return abs(expected - float(actual)) <= 1e-6
        return False
    if type(expected) is not type(actual):
        return False
    if isinstance(expected, dict):
        if set(expected.keys()) != set(actual.keys()):
            return False
        return all(_strict_value_equal(expected[k], actual[k]) for k in expected)
    if isinstance(expected, list):
        return len(expected) == len(actual) and all(
            _strict_value_equal(e, a) for e, a in zip(expected, actual)
        )
    return expected == actual


def _call_matches(expected_call: Mapping[str, Any], actual_call: Mapping[str, Any]) -> bool:
    if expected_call["name"] != actual_call["name"]:
        return False
    exp_args = expected_call.get("arguments", {})
    act_args = actual_call.get("arguments", {})
    if not isinstance(act_args, dict):
        return False
    if set(exp_args.keys()) != set(act_args.keys()):
        return False
    return all(_strict_value_equal(exp_args[k], act_args[k]) for k in exp_args)


def parse_tool_calls(raw_tool_calls: Optional[Sequence[Mapping[str, Any]]]) -> Tuple[List[Dict[str, Any]], bool, List[str]]:
    """Parse OpenAI-format tool_calls into normalized {id, name, arguments} dicts."""
    parsed: List[Dict[str, Any]] = []
    errors: List[str] = []
    json_error = False

    for idx, call in enumerate(raw_tool_calls or []):
        fn = call.get("function", {}) if isinstance(call, Mapping) else {}
        name = fn.get("name")
        raw_args = fn.get("arguments", "{}")
        if not isinstance(name, str) or not name:
            errors.append(f"tool_call[{idx}]: missing function name")
            json_error = True
            continue
        if isinstance(raw_args, str):
            try:
                args = json.loads(raw_args)
            except json.JSONDecodeError as exc:
                errors.append(f"tool_call[{idx}]: invalid JSON arguments ({exc.msg})")
                json_error = True
                continue
        elif isinstance(raw_args, Mapping):
            args = dict(raw_args)
        else:
            errors.append(f"tool_call[{idx}]: arguments must be JSON string or object")
            json_error = True
            continue
        if not isinstance(args, dict):
            errors.append(f"tool_call[{idx}]: arguments JSON must decode to an object")
            json_error = True
            continue
        parsed.append({"id": call.get("id", f"call_{idx}"), "name": name, "arguments": args})

    return parsed, json_error, errors


def _match_calls_unordered(
    expected_calls: Sequence[Mapping[str, Any]],
    actual_calls: Sequence[Mapping[str, Any]],
) -> bool:
    """Return True if actual_calls matches expected_calls under any permutation."""
    if len(expected_calls) != len(actual_calls):
        return False
    if not expected_calls:
        return True
    if len(expected_calls) <= 6:
        for perm in itertools.permutations(range(len(actual_calls))):
            if all(_call_matches(expected_calls[i], actual_calls[perm[i]]) for i in range(len(expected_calls))):
                return True
        return False
    used = [False] * len(actual_calls)
    for exp in expected_calls:
        matched = False
        for idx, act in enumerate(actual_calls):
            if not used[idx] and _call_matches(exp, act):
                used[idx] = True
                matched = True
                break
        if not matched:
            return False
    return True


def grade_bfcl_case(case: Mapping[str, Any], response_record: Mapping[str, Any]) -> Dict[str, Any]:
    """Strictly grade a BFCL mock-tool case (single, multi, parallel, two-turn, missing_arg, no_tool)."""
    category = case["category"]
    expected = case["expected"]
    raw_calls = response_record.get("tool_calls") or []
    content = str(response_record.get("content") or "")
    has_reasoning = bool(response_record.get("reasoning_content"))

    parsed_calls, json_error, errors = parse_tool_calls(raw_calls)
    round_trip_ok = True

    if category in ("missing_arg", "no_tool"):
        if raw_calls:
            errors.append(f"expected zero tool calls for {category}, got {len(raw_calls)}")
        if category == "missing_arg":
            missing_args = expected.get("missing_args", [])
            content_lower = content.lower()
            for arg in missing_args:
                if arg.lower() not in content_lower:
                    errors.append(f"missing_arg response did not mention required argument '{arg}'")
        for token in expected.get("answer_contains", []):
            if token.lower() not in content.lower():
                errors.append(f"answer missing expected substring '{token}'")
    else:
        exp_calls = expected.get("calls", [])
        if not json_error and not _match_calls_unordered(exp_calls, parsed_calls):
            errors.append(
                f"tool calls mismatch: expected={_canonical_json(exp_calls)} actual={_canonical_json([{'name': c['name'], 'arguments': c['arguments']} for c in parsed_calls])}"
            )

        if category == "two_turn":
            final_state = response_record.get("final_state")
            if final_state is None:
                # Execute locally if caller only passed turn-1 calls.
                sim_state = copy.deepcopy(case.get("initial_state") or default_mock_state())
                for call in parsed_calls:
                    execute_mock_tool(call["name"], call["arguments"], sim_state)
                final_state = sim_state
                round_trip_ok = bool(response_record.get("round_trip_completed", False))
            else:
                round_trip_ok = bool(response_record.get("round_trip_completed", True))

            if not round_trip_ok:
                errors.append("two_turn tool result round-trip did not complete")

            for key, exp_val in (expected.get("final_state") or {}).items():
                act_val = final_state.get(key)
                if not _strict_value_equal(exp_val, act_val):
                    errors.append(f"final_state['{key}'] mismatch: expected={exp_val!r} actual={act_val!r}")

            for token in expected.get("answer_contains", []):
                if token.lower() not in content.lower():
                    errors.append(f"turn-2 answer missing expected substring '{token}'")

    return {
        "passed": len(errors) == 0,
        "category": category,
        "json_parse_error": json_error,
        "has_reasoning_content": has_reasoning,
        "round_trip_ok": round_trip_ok,
        "errors": errors,
    }


# ---------------------------------------------------------------------------
# RULER-style synthetic long-context tasks
# ---------------------------------------------------------------------------

def _approx_tokens(text: str) -> int:
    return len(text.split())


def _build_haystack_with_needles(
    rng: random.Random,
    target_tokens: int,
    needles: Sequence[Tuple[str, float]],
) -> str:
    """Build deterministic filler text of roughly target_tokens with needles inserted at fractions."""
    # Sort needles by fractional insertion position.
    ordered = sorted(needles, key=lambda item: item[1])
    needle_tokens = sum(_approx_tokens(text) for text, _ in ordered)
    budget = max(0, target_tokens - needle_tokens)

    filler_chunks: List[str] = []
    used = 0
    while used < budget:
        sentence = _HAYSTACK_SENTENCES[rng.randrange(len(_HAYSTACK_SENTENCES))]
        filler_chunks.append(sentence)
        used += _approx_tokens(sentence)

    if not filler_chunks:
        return "\n".join(text for text, _ in ordered)

    out_chunks = list(filler_chunks)
    # Insert from back to front so earlier indices remain stable.
    for text, frac in reversed(ordered):
        idx = max(0, min(len(out_chunks), int(round(frac * len(out_chunks)))))
        out_chunks.insert(idx, text)
    return " ".join(out_chunks)


def _generate_ruler_instance(
    rng: random.Random,
    task: str,
    target_length: int,
    position: str,
    instance_idx: int,
) -> Dict[str, Any]:
    frac = RULER_POSITION_FRACTIONS[position]
    case_id = f"ruler_{task}_{target_length}_{position}_{instance_idx:02d}"

    if task == "niah_single":
        key = f"ALPHA-{rng.randint(100, 999)}"
        value = f"{rng.randint(100000, 999999)}"
        needle = f"The special passkey for {key} is {value}."
        context = _build_haystack_with_needles(rng, target_length, [(needle, frac)])
        prompt = f"{context}\n\nQuestion: What is the special passkey for {key}? Reply with only the passkey."
        expected: Dict[str, Any] = {"type": "exact_all", "values": [value]}

    elif task == "niah_multi":
        keys = [f"KEY-{rng.randint(10, 99)}-{i}" for i in range(3)]
        values = [f"{rng.randint(10000, 99999)}" for _ in range(3)]
        offsets = [max(0.05, min(0.95, frac + delta)) for delta in (-0.04, 0.0, 0.04)]
        needles = [(f"Record {k} holds code {v}.", pos) for k, v, pos in zip(keys, values, offsets)]
        context = _build_haystack_with_needles(rng, target_length, needles)
        prompt = (
            f"{context}\n\nQuestion: List the codes for {', '.join(keys)}."
        )
        expected = {"type": "exact_all", "values": values}

    elif task == "variable_tracking":
        v1 = f"VAR_{rng.randint(10, 99)}"
        v2 = f"VAR_{rng.randint(100, 199)}"
        v3 = f"VAR_{rng.randint(200, 299)}"
        num = str(rng.randint(1000, 9999))
        needles = [
            (f"Assign {v1} = {num}.", max(0.05, frac - 0.06)),
            (f"Assign {v2} = {v1}.", frac),
            (f"Assign {v3} = {v2}.", min(0.95, frac + 0.06)),
        ]
        context = _build_haystack_with_needles(rng, target_length, needles)
        prompt = (
            f"{context}\n\nQuestion: Which variables equal {num}? List all variable names."
        )
        expected = {"type": "exact_all", "values": [v1, v2, v3]}

    elif task == "multi_hop":
        city = rng.choice(["Kobe", "Zurich", "Oslo", "Lyon", "Porto"])
        vault = f"VAULT-{rng.randint(10, 99)}"
        token = f"TOK-{rng.randint(1000, 9999)}"
        needles = [
            (f"Courier route {city} connects to storage {vault}.", max(0.05, frac - 0.05)),
            (f"Storage {vault} contains verification token {token}.", min(0.95, frac + 0.05)),
        ]
        context = _build_haystack_with_needles(rng, target_length, needles)
        prompt = (
            f"{context}\n\nQuestion: What verification token is stored at the facility connected to courier route {city}?"
        )
        expected = {"type": "exact_all", "values": [token]}

    elif task == "aggregation":
        counts = [rng.randint(2, 9) for _ in range(4)]
        tag = f"LOT-{rng.randint(10, 99)}"
        total = sum(counts)
        needles = [
            (f"Inventory update {tag}: received {c} crates.", max(0.05, min(0.95, frac + (i - 1.5) * 0.03)))
            for i, c in enumerate(counts)
        ]
        context = _build_haystack_with_needles(rng, target_length, needles)
        prompt = (
            f"{context}\n\nQuestion: What is the total number of crates received for {tag}? Reply with the integer."
        )
        expected = {"type": "integer", "value": total}

    else:
        raise ValueError(f"Unknown RULER task: {task}")

    return {
        "case_id": case_id,
        "suite": "ruler",
        "task": task,
        "target_length": target_length,
        "approx_tokens": _approx_tokens(prompt),
        "position": position,
        "messages": [{"role": "user", "content": prompt}],
        "expected": expected,
        "sampling": _default_sampling(64, seed=DEFAULT_SEED),
    }


def generate_ruler_cases(
    *,
    seed: int = DEFAULT_SEED,
    target_lengths: Sequence[int] = RULER_DEFAULT_LENGTHS,
    positions: Sequence[str] = RULER_POSITIONS,
    tasks: Sequence[str] = ("niah_single", "niah_multi", "variable_tracking", "multi_hop", "aggregation"),
    instances_per_combo: int = 1,
) -> List[Dict[str, Any]]:
    """Generate deterministic RULER-style synthetic long-context cases."""
    rng = random.Random(seed)
    cases: List[Dict[str, Any]] = []
    for length in target_lengths:
        for task in tasks:
            for pos in positions:
                for idx in range(instances_per_combo):
                    cases.append(_generate_ruler_instance(rng, task, length, pos, idx))
    return cases


def grade_ruler_case(case: Mapping[str, Any], output_text: str) -> Dict[str, Any]:
    """Deterministically grade a RULER synthetic task output."""
    expected = case["expected"]
    exp_type = expected["type"]
    text = str(output_text or "")
    matched: List[str] = []
    missing: List[str] = []
    errors: List[str] = []

    if exp_type == "exact_all":
        for val in expected["values"]:
            s_val = str(val)
            if s_val in text:
                matched.append(s_val)
            else:
                missing.append(s_val)
        if missing:
            errors.append(f"missing expected values: {missing}")
    elif exp_type == "integer":
        target = str(int(expected["value"]))
        # Match standalone integer boundary so "12" does not match "123".
        tokens = [t.strip(".,;:!?()[]{}") for t in text.split()]
        if target in tokens:
            matched.append(target)
        else:
            missing.append(target)
            errors.append(f"expected integer {target} not found in output")
    else:
        errors.append(f"unknown expected type: {exp_type}")

    return {
        "passed": len(errors) == 0,
        "task": case.get("task"),
        "target_length": case.get("target_length"),
        "position": case.get("position"),
        "expected": expected,
        "matched": matched,
        "missing": missing,
        "errors": errors,
    }


# ---------------------------------------------------------------------------
# Parity probe fixture
# ---------------------------------------------------------------------------

def generate_parity_cases(
    *,
    seed: int = DEFAULT_SEED,
    lengths: Sequence[int] = PARITY_BOUNDARY_LENGTHS,
    max_tokens: int = 32,
) -> List[Dict[str, Any]]:
    """Generate deterministic boundary-length parity probe cases."""
    rng = random.Random(seed)
    vocab = ("alpha", "beta", "gamma", "delta", "token", "index", "cache", "shard", "layer", "batch")
    cases: List[Dict[str, Any]] = []
    for length in lengths:
        words = [vocab[rng.randrange(len(vocab))] for _ in range(length)]
        prompt = " ".join(words)
        cases.append(
            {
                "case_id": f"parity_len_{length:03d}",
                "suite": "parity",
                "target_length": length,
                "messages": [{"role": "user", "content": prompt}],
                "expected": {"boundary_length": length},
                "sampling": _default_sampling(max_tokens, seed=seed, logprobs=True),
            }
        )
    return cases


def generate_all_fixtures(
    out_dir: Path,
    *,
    seed: int = DEFAULT_SEED,
    ruler_lengths: Sequence[int] = RULER_DEFAULT_LENGTHS,
    ruler_instances_per_combo: int = 1,
) -> Dict[str, Any]:
    """Generate BFCL, RULER, and parity JSONL fixtures plus SHA256 manifest."""
    out_dir.mkdir(parents=True, exist_ok=True)
    bfcl_info = write_fixture_jsonl(generate_bfcl_cases(seed=seed), out_dir / "bfcl_20.jsonl")
    ruler_info = write_fixture_jsonl(
        generate_ruler_cases(
            seed=seed,
            target_lengths=ruler_lengths,
            instances_per_combo=ruler_instances_per_combo,
        ),
        out_dir / "ruler.jsonl",
    )
    parity_info = write_fixture_jsonl(generate_parity_cases(seed=seed), out_dir / "parity.jsonl")

    # Store relative filenames in manifest so bundles are relocatable.
    rel_files = {}
    for key, info in (("bfcl", bfcl_info), ("ruler", ruler_info), ("parity", parity_info)):
        rel = dict(info)
        rel["path"] = Path(info["path"]).name
        rel_files[key] = rel

    manifest = build_manifest(
        rel_files,
        seed=seed,
        metadata={
            "bfcl_cases": bfcl_info["cases"],
            "ruler_lengths": list(ruler_lengths),
            "parity_lengths": list(PARITY_BOUNDARY_LENGTHS),
        },
    )
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {"manifest_path": str(manifest_path), "manifest": manifest}


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Generate frozen reproducible evaluation fixtures.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for JSONL fixtures.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Deterministic RNG seed.")
    parser.add_argument(
        "--ruler-lengths",
        type=int,
        nargs="+",
        default=list(RULER_DEFAULT_LENGTHS),
        help="Target lengths for RULER synthetic tasks.",
    )
    parser.add_argument(
        "--ruler-instances",
        type=int,
        default=1,
        help="Instances per (length, task, position) combination.",
    )
    args = parser.parse_args(argv)
    result = generate_all_fixtures(
        args.out_dir,
        seed=args.seed,
        ruler_lengths=args.ruler_lengths,
        ruler_instances_per_combo=args.ruler_instances,
    )
    print(f"Wrote manifest to {result['manifest_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
