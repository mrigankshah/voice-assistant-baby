"""Guard the scoring contract and benchmark's side effect boundaries."""

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from action_bench.__main__ import ROOT, load_cases, main
from action_bench.adapters import baseline, candidate
from action_bench.contract import action, decision, grade, parse_json


class ActionBenchmarkTests(unittest.TestCase):
    def test_scorer_preserves_arguments_duplicates_and_order(self):
        volume = action("music.set_volume", percent=50)
        lower = action("music.adjust_volume", delta_points=-10)
        self.assertEqual(grade(decision(lower, volume), decision(volume, lower)), "pass")
        self.assertEqual(grade(decision(lower, volume), decision(volume, lower), ordered=True), "wrong_action")
        self.assertEqual(grade(decision(volume, volume), decision(volume)), "extra_action")
        self.assertEqual(grade(decision(volume), decision(action("music.set_volume", percent=40))), "wrong_arguments")
        self.assertEqual(grade(decision(volume), {"status": "no_action"}), "unexpected_action")
        self.assertEqual(grade(decision(action("music.set_volume", percent=True)), decision(volume)), "invalid_schema")
        with self.assertRaises(ValueError):
            parse_json('{"status":"no_action","status":"execute"}')

    def test_baseline_walks_live_paths_and_only_chats_on_fallback(self):
        cases = load_cases(ROOT / "pilot.jsonl")
        with patch("assistant.chat", return_value="I set an alarm.") as chat:
            outputs = {case["id"]: baseline("http://127.0.0.1:11434", "test", case["input"], timeout=1)
                       for case in cases}
        for case_id in ("pilot-001", "pilot-007", "pilot-011", "pilot-015", "pilot-021", "pilot-025",
                        "pilot-029", "pilot-031", "pilot-035", "pilot-039", "pilot-043", "pilot-049", "pilot-051"):
            case = next(case for case in cases if case["id"] == case_id)
            result = outputs[case_id]
            self.assertIsNone(result.error, result.detail)
            self.assertEqual(grade(result.output, case["expected"]), "pass", case_id)
            self.assertLessEqual(result.decision_ms, result.response_ms)
        self.assertTrue(chat.called)
        missed = outputs["pilot-002"]
        self.assertEqual(missed.route["intent"], "chat")
        self.assertEqual(missed.output, {"status": "no_action"})
        self.assertEqual(missed.reply, "I set an alarm.")

    def test_candidate_rejects_bad_json_and_records_latency(self):
        def reply(_path, payload):
            self.assertIn("format", payload)
            self.assertFalse(payload["stream"])
            return json.dumps({"done": True, "message": {"content": "Here is my answer: {}"}})

        result = candidate(reply, "test", "Pause.")
        self.assertEqual(result.error, "invalid_json")
        self.assertIsNone(result.decision_ms)
        self.assertGreaterEqual(result.response_ms, 0)

    def test_runner_pairs_the_baseline_and_candidate(self):
        def request(path, payload=None):
            if path == "api/tags":
                return '{"models":[{"name":"test","digest":"fixture"}]}'
            if path == "api/chat":
                value = decision(action("timer.create", duration_seconds=600, label="timer"))
                return json.dumps({"done": True, "message": {"content": json.dumps(value)}})
            return "{}"

        with TemporaryDirectory() as tmp:
            output = Path(tmp) / "run"
            with (patch("action_bench.__main__.local_client", return_value=request),
                  patch("assistant.chat", return_value="Hello"), redirect_stdout(StringIO())):
                self.assertEqual(main(["run", "--model", "test", "--repeat", "1", "--case", "pilot-001",
                                       "--output", str(output)]), 0)
            summary = json.loads((output / "summary.json").read_text())
            self.assertEqual(summary["vs_baseline"]["schema"]["counts"], {"both_pass": 1})
            self.assertTrue((output / "results.csv").exists())

    def test_d1_records_tool_selection_before_argument_parsing(self):
        from action_bench.decision_model import observe

        def request(path, payload):
            self.assertEqual(path, "v1/systemone")
            self.assertEqual(payload["state"], "I need a countdown.")
            return json.dumps({"answers": {"operation": {"choice": "timer.create"}}})

        result = observe(request, "test", "I need a countdown.")
        self.assertIsNone(result.error)
        self.assertEqual(result.raw["tools"], ["timer.create"])
        self.assertEqual(result.output, {"status": "clarify", "field": "duration_seconds"})
        self.assertLessEqual(result.raw["selection_ms"], result.decision_ms)

    def test_d1_preserves_duration_conjunction_and_scopes_compound_arguments(self):
        from action_bench.decision_model import observe

        choices = iter(("timer.create", "music.set_volume"))

        def request(path, payload):
            return json.dumps({"answers": {"operation": {"choice": next(choices)}}})

        result = observe(request, "test", "Set a timer for one minute and five seconds, then set volume to forty.")
        self.assertEqual(result.output, decision(
            action("timer.create", duration_seconds=65, label="timer"),
            action("music.set_volume", percent=40),
        ))
