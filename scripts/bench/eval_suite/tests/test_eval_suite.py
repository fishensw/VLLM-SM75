"""Pure-CPU unit tests for eval_suite fixtures, graders, stats, and HTTP runner."""

from __future__ import annotations

from collections import Counter
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest

BENCH_DIR = Path(__file__).resolve().parents[2]
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from eval_suite import fixtures, runner, stats  # noqa: E402


class FixtureDeterminismTest(unittest.TestCase):
    def test_generate_all_deterministic_and_manifest_verify(self):
        with tempfile.TemporaryDirectory() as tmp1, tempfile.TemporaryDirectory() as tmp2:
            d1, d2 = Path(tmp1), Path(tmp2)
            r1 = fixtures.generate_all_fixtures(d1, seed=42, ruler_lengths=(256,), ruler_instances_per_combo=1)
            r2 = fixtures.generate_all_fixtures(d2, seed=42, ruler_lengths=(256,), ruler_instances_per_combo=1)

            for key in ("bfcl", "ruler", "parity"):
                self.assertEqual(
                    r1["manifest"]["files"][key]["sha256"],
                    r2["manifest"]["files"][key]["sha256"],
                )
                name = r1["manifest"]["files"][key]["path"]
                self.assertEqual((d1 / name).read_bytes(), (d2 / name).read_bytes())

            check = fixtures.verify_manifest(Path(r1["manifest_path"]))
            self.assertTrue(check["ok"])
            self.assertEqual(check["errors"], [])

            # Tamper with one file and verify detection.
            (d1 / "parity.jsonl").write_text("tampered\n", encoding="utf-8")
            bad = fixtures.verify_manifest(Path(r1["manifest_path"]))
            self.assertFalse(bad["ok"])
            self.assertTrue(any("parity" in err for err in bad["errors"]))

    def test_different_seed_changes_ruler_and_parity(self):
        r42 = fixtures.generate_ruler_cases(seed=42, target_lengths=(256,), tasks=("niah_single",), positions=("mid",))
        r99 = fixtures.generate_ruler_cases(seed=99, target_lengths=(256,), tasks=("niah_single",), positions=("mid",))
        self.assertNotEqual(r42[0]["expected"], r99[0]["expected"])

        p42 = fixtures.generate_parity_cases(seed=42)
        p99 = fixtures.generate_parity_cases(seed=99)
        self.assertNotEqual(p42[0]["messages"], p99[0]["messages"])

    def test_parity_boundary_lengths(self):
        cases = fixtures.generate_parity_cases(seed=42)
        lengths = [c["target_length"] for c in cases]
        self.assertEqual(lengths, [31, 32, 33, 63, 64, 65, 127, 128, 129])
        for case in cases:
            self.assertEqual(len(case["messages"][0]["content"].split()), case["target_length"])
            self.assertEqual(case["sampling"]["temperature"], 0)
            self.assertEqual(case["sampling"]["top_p"], 1)
            self.assertTrue(case["sampling"]["logprobs"])


class BfclSuiteAndGraderTest(unittest.TestCase):
    def setUp(self):
        self.cases = fixtures.generate_bfcl_cases(seed=42)
        self.by_id = {c["case_id"]: c for c in self.cases}

    def test_twenty_cases_and_categories(self):
        self.assertEqual(len(self.cases), 20)
        counts = Counter(c["category"] for c in self.cases)
        self.assertEqual(
            dict(counts),
            {
                "single_function": 4,
                "multi_function": 4,
                "parallel": 4,
                "two_turn": 4,
                "missing_arg": 2,
                "no_tool": 2,
            },
        )

    def test_strict_type_rejects_bool_for_int(self):
        case = self.by_id["bfcl_04_single_discount"]
        resp = {
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "apply_discount", "arguments": json.dumps({"order_id": "ORD-77", "percent": True})},
                }
            ]
        }
        grade = fixtures.grade_bfcl_case(case, resp)
        self.assertFalse(grade["passed"])

    def test_single_function_exact_pass_and_wrong_name(self):
        case = self.by_id["bfcl_01_single_weather"]
        ok = fixtures.grade_bfcl_case(
            case,
            {
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": '{"city": "Tokyo", "unit": "celsius"}'},
                    }
                ]
            },
        )
        self.assertTrue(ok["passed"])
        self.assertFalse(ok["json_parse_error"])

        bad = fixtures.grade_bfcl_case(
            case,
            {
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "lookup_stock", "arguments": '{"city": "Tokyo", "unit": "celsius"}'},
                    }
                ]
            },
        )
        self.assertFalse(bad["passed"])

    def test_malformed_json_flagged(self):
        case = self.by_id["bfcl_01_single_weather"]
        grade = fixtures.grade_bfcl_case(
            case,
            {
                "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": "{bad json"}}
                ],
                "reasoning_content": "thinking...",
            },
        )
        self.assertFalse(grade["passed"])
        self.assertTrue(grade["json_parse_error"])
        self.assertTrue(grade["has_reasoning_content"])

    def test_parallel_order_insensitive(self):
        case = self.by_id["bfcl_09_parallel_weather"]
        reversed_calls = [
            {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Berlin", "unit": "celsius"}'}},
            {"id": "c2", "type": "function", "function": {"name": "get_weather", "arguments": '{"city": "Paris", "unit": "celsius"}'}},
        ]
        grade = fixtures.grade_bfcl_case(case, {"tool_calls": reversed_calls})
        self.assertTrue(grade["passed"])

    def test_two_turn_state_and_answer(self):
        case = self.by_id["bfcl_13_twoturn_ticket"]
        state = fixtures.default_mock_state()
        fixtures.execute_mock_tool("create_ticket", {"title": "GPU Xid", "priority": "high"}, state)
        grade = fixtures.grade_bfcl_case(
            case,
            {
                "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "create_ticket", "arguments": '{"title": "GPU Xid", "priority": "high"}'}}
                ],
                "content": "Created ticket T-1.",
                "final_state": state,
                "round_trip_completed": True,
            },
        )
        self.assertTrue(grade["passed"])
        self.assertTrue(grade["round_trip_ok"])

        missing_answer = fixtures.grade_bfcl_case(
            case,
            {
                "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "create_ticket", "arguments": '{"title": "GPU Xid", "priority": "high"}'}}
                ],
                "content": "Done.",
                "final_state": state,
                "round_trip_completed": True,
            },
        )
        self.assertFalse(missing_answer["passed"])

    def test_missing_arg_and_no_tool(self):
        missing_case = self.by_id["bfcl_17_missing_arg_email"]
        ok_missing = fixtures.grade_bfcl_case(
            missing_case,
            {"tool_calls": [], "content": "Please provide the email body before I send it."},
        )
        self.assertTrue(ok_missing["passed"])

        bad_missing = fixtures.grade_bfcl_case(
            missing_case,
            {
                "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "send_email", "arguments": '{"to": "ops@example.com", "subject": "outage", "body": ""}'}}
                ],
                "content": "Sent.",
            },
        )
        self.assertFalse(bad_missing["passed"])

        no_tool_case = self.by_id["bfcl_19_no_tool_greeting"]
        ok_no_tool = fixtures.grade_bfcl_case(no_tool_case, {"tool_calls": [], "content": "The capital of Japan is Tokyo."})
        self.assertTrue(ok_no_tool["passed"])


class RulerSuiteAndGraderTest(unittest.TestCase):
    def test_all_tasks_and_positions_grade_correctly(self):
        cases = fixtures.generate_ruler_cases(seed=42, target_lengths=(256,), instances_per_combo=1)
        # 5 tasks * 3 positions = 15 cases
        self.assertEqual(len(cases), 15)
        for case in cases:
            exp = case["expected"]
            if exp["type"] == "exact_all":
                good_output = "Answer: " + ", ".join(exp["values"])
                bad_output = "Answer: NONE"
            else:
                good_output = f"Total is {exp['value']}."
                bad_output = f"Total is {exp['value']}0."
            self.assertTrue(fixtures.grade_ruler_case(case, good_output)["passed"], case["case_id"])
            self.assertFalse(fixtures.grade_ruler_case(case, bad_output)["passed"], case["case_id"])


class StatsModuleTest(unittest.TestCase):
    def test_divergence_and_agreement(self):
        self.assertIsNone(stats.first_divergence_token([1, 2, 3], [1, 2, 3]))
        self.assertEqual(stats.first_divergence_token([1, 2, 3], [1, 9, 3]), 1)
        self.assertEqual(stats.first_divergence_token([1, 2], [1, 2, 3]), 2)
        self.assertEqual(stats.first_divergence_token([9], [1]), 0)
        self.assertAlmostEqual(stats.top1_agreement_rate([1, 2, 3, 4], [1, 2, 9, 4]), 0.75)
        self.assertAlmostEqual(stats.top1_agreement_rate([1, 2], [1, 2, 3, 4]), 0.5)

    def test_shared_topk_logprob_diffs_ignore_missing_keys(self):
        lp_a = [{"a": -0.1, "b": -2.0}, {"c": -0.5, "d": -1.5}]
        lp_b = [{"a": -0.2, "x": -3.0}, {"c": -0.8, "y": -1.0}]
        diffs = stats.shared_topk_logprob_diffs(lp_a, lp_b)
        self.assertEqual(len(diffs), 2)
        self.assertAlmostEqual(diffs[0], 0.1)
        self.assertAlmostEqual(diffs[1], 0.3)

        q = stats.diff_quantiles(diffs)
        self.assertEqual(q["count"], 2)
        self.assertAlmostEqual(q["max"], 0.3)
        self.assertAlmostEqual(q["p50"], 0.2)

    def test_compare_token_runs(self):
        res = stats.compare_token_runs(
            [10, 20, 30],
            [10, 25, 30],
            [{"10": -0.1, "11": -2.0}, {"20": -0.6, "25": -0.7}, {"30": -0.2}],
            [{"10": -0.1, "11": -2.1}, {"25": -0.5, "20": -0.8}, {"30": -0.2}],
        )
        self.assertFalse(res["exact_match"])
        self.assertEqual(res["first_divergence_token"], 1)
        self.assertAlmostEqual(res["margin_at_divergence_a"], 0.1)
        self.assertAlmostEqual(res["margin_at_divergence_b"], 0.3)
        self.assertEqual(res["shared_topk_logprob_diff"]["count"], 5)

    def test_paired_bootstrap_ci(self):
        a = [0.0, 0.0, 1.0, 0.0, 1.0] * 4
        b = [1.0, 1.0, 1.0, 1.0, 1.0] * 4
        r1 = stats.paired_bootstrap_ci(a, b, n_resamples=2000, seed=42, non_inferiority_margin=0.02)
        r2 = stats.paired_bootstrap_ci(a, b, n_resamples=2000, seed=42, non_inferiority_margin=0.02)
        self.assertEqual(r1["ci_low"], r2["ci_low"])
        self.assertEqual(r1["ci_high"], r2["ci_high"])
        self.assertGreater(r1["ci_low"], 0.0)
        self.assertEqual(r1["non_inferiority"], "pass")

        same = stats.paired_bootstrap_ci(a, a, n_resamples=500, seed=42)
        self.assertEqual(same["mean_diff"], 0.0)
        self.assertEqual(same["ci_low"], 0.0)
        self.assertEqual(same["ci_high"], 0.0)

    def test_mcnemar_exact_p_value(self):
        # n10=0, n01=6 -> exact two-sided p = 2 / 2^6 = 0.03125
        a = [True] * 10 + [False] * 6
        b = [True] * 10 + [True] * 6
        ids = [f"c{i}" for i in range(16)]
        res = stats.mcnemar_test(a, b, case_ids=ids)
        self.assertEqual(res["n10_regressions"], 0)
        self.assertEqual(res["n01_improvements"], 6)
        self.assertAlmostEqual(res["p_value_exact"], 2.0 / 64.0, places=9)
        self.assertEqual(res["regressions"], [])
        self.assertEqual(res["improvements"], [f"c{i}" for i in range(10, 16)])

        # Balanced discordant pairs -> p = 1.0
        bal = stats.mcnemar_test([True, False] * 5, [False, True] * 5)
        self.assertAlmostEqual(bal["p_value_exact"], 1.0, places=9)


class MockOpenAIHandler(BaseHTTPRequestHandler):
    seen_payloads: list = []
    fail_case_marker: str = "__FORCE_500__"

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        self.__class__.seen_payloads.append(body)
        messages = body.get("messages") or []
        last_msg = messages[-1] if messages else {}
        content = str(last_msg.get("content") or "")

        if self.fail_case_marker in content:
            self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"error": "simulated failure"}).encode("utf-8"))
            return

        # Two-turn BFCL turn 2: answer includes the created ticket ID from tool message.
        if last_msg.get("role") == "tool":
            tool_payload = json.loads(last_msg.get("content") or "{}")
            ticket_id = (tool_payload.get("created") or {}).get("id", "unknown")
            resp = {
                "id": "chatcmpl-t2",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": f"Ticket {ticket_id} has been created."},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 50, "completion_tokens": 8, "prompt_tokens_details": {"cached_tokens": 32}},
            }
        elif "GPU Xid" in content:
            resp = {
                "id": "chatcmpl-t1",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_ticket_1",
                                    "type": "function",
                                    "function": {
                                        "name": "create_ticket",
                                        "arguments": json.dumps({"title": "GPU Xid", "priority": "high"}),
                                    },
                                }
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ],
                "usage": {"prompt_tokens": 32, "completion_tokens": 12, "prompt_tokens_details": {"cached_tokens": 0}},
            }
        elif "Tokyo in celsius" in content:
            resp = {
                "id": "chatcmpl-bfcl",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_w1",
                                    "type": "function",
                                    "function": {
                                        "name": "get_weather",
                                        "arguments": json.dumps({"city": "Tokyo", "unit": "celsius"}),
                                    },
                                }
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ],
                "usage": {"prompt_tokens": 24, "completion_tokens": 10},
            }
        else:
            resp = {
                "id": "chatcmpl-default",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "OK"},
                        "finish_reason": "stop",
                        "logprobs": {"content": [{"token": "OK", "logprob": -0.05}]},
                    }
                ],
                "usage": {"prompt_tokens": 16, "completion_tokens": 1, "prompt_tokens_details": {"cached_tokens": 0}},
            }

        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(resp).encode("utf-8"))

    def log_message(self, *_):
        pass


class RunnerEndToEndTest(unittest.TestCase):
    def test_mock_server_single_twoturn_parity_and_http_error(self):
        MockOpenAIHandler.seen_payloads = []
        bfcl = fixtures.generate_bfcl_cases(seed=42)
        by_id = {c["case_id"]: c for c in bfcl}
        parity_case = fixtures.generate_parity_cases(seed=42, lengths=(31,))[0]
        error_case = {
            "case_id": "parity_forced_500",
            "suite": "parity",
            "target_length": 31,
            "messages": [{"role": "user", "content": "__FORCE_500__"}],
            "expected": {"boundary_length": 31},
            "sampling": {"temperature": 0, "top_p": 1, "max_tokens": 16},
        }
        selected = [
            by_id["bfcl_01_single_weather"],
            by_id["bfcl_13_twoturn_ticket"],
            parity_case,
            error_case,
        ]

        with HTTPServer(("127.0.0.1", 0), MockOpenAIHandler) as server:
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            try:
                base_url = f"http://127.0.0.1:{server.server_port}"
                with tempfile.TemporaryDirectory() as tmp:
                    out_dir = Path(tmp) / "out"
                    fixture_path = Path(tmp) / "subset.jsonl"
                    fixtures.write_fixture_jsonl(selected, fixture_path)
                    manifest = runner.run_fixture(
                        fixture_path,
                        base_url=base_url,
                        model="mock-qwen",
                        out_dir=out_dir,
                        timeout=5.0,
                        seed_override=42,
                    )

                    self.assertEqual(manifest["total_cases"], 4)
                    self.assertEqual(manifest["passed_cases"], 3)
                    self.assertEqual(manifest["errors"], 1)
                    self.assertEqual(manifest["sampling"]["temperature"], 0)
                    self.assertEqual(manifest["sampling"]["top_p"], 1)
                    self.assertTrue((out_dir / "run_manifest.json").exists())

                    rows = [
                        json.loads(line)
                        for line in (out_dir / "results.jsonl").read_text(encoding="utf-8").splitlines()
                    ]
                    rows_by_id = {r["case_id"]: r for r in rows}
                    self.assertTrue(rows_by_id["bfcl_01_single_weather"]["grade"]["passed"])
                    self.assertTrue(rows_by_id["bfcl_13_twoturn_ticket"]["grade"]["passed"])
                    self.assertTrue(rows_by_id["bfcl_13_twoturn_ticket"]["grade"]["round_trip_ok"])
                    self.assertTrue(rows_by_id["parity_len_031"]["grade"]["passed"])
                    self.assertFalse(rows_by_id["parity_forced_500"]["grade"]["passed"])
                    self.assertIn("http_500", rows_by_id["parity_forced_500"]["error"])

                    # Confirm every outbound HTTP request enforced deterministic sampling.
                    self.assertGreaterEqual(len(MockOpenAIHandler.seen_payloads), 5)
                    for req in MockOpenAIHandler.seen_payloads:
                        self.assertEqual(req["temperature"], 0)
                        self.assertEqual(req["top_p"], 1)
            finally:
                server.shutdown()
                thread.join(timeout=5.0)


if __name__ == "__main__":
    unittest.main()
