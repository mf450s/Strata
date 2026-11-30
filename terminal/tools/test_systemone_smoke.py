"""The hardware handoff tool must catch bad counters and retain failed observations."""
import copy
import importlib.util
import io
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch


_SPEC = importlib.util.spec_from_file_location("systemone_smoke", Path(__file__).with_name("systemone_smoke.py"))
smoke = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(smoke)


def decision_response(payload):
    return {"model": "inkling-2-mini", "usage": {"input_tokens": 60, "output_tokens": 0}, "answers": {
        "department": {"type": "choice", "choice": "billing", "probabilities": {
            "billing": .7, "shipping": .2, "technical": .1}, "confidence": .55},
        "refund_requested": {"type": "noul", "noul": .8},
        "urgency": {"type": "score", "score": 1.7, "legend": payload["questions"]["urgency"]["criteria"],
                    "probabilities": {"0": .1, "1": .2, "2": .6, "3": .1}, "confidence": .5},
    }}


class DoubleClient:
    base_url = "http://test.invalid"

    def __init__(self):
        self.calls = []

    def request(self, path, payload=None, stream=False):
        self.calls.append((path, payload, stream))
        if path == "/health":
            return {"status": "ok"}, 1
        if path.startswith("/v1/systemone"):
            return decision_response(payload), 2
        if stream:
            return {"chunks": 2, "done": True}, 3
        return {"choices": [{"message": {"content": "OK"}}]}, 3


class SmokeTests(unittest.TestCase):
    def test_all_scenarios_and_unavailable_evidence(self):
        client = DoubleClient()
        args = SimpleNamespace(model="inkling-2-mini", repeats=2, long_repeat=3, tolerance=.001, engine_pid=None)
        result = smoke.run_target(client, args)
        self.assertIn("short_repeat", result["summary"])
        self.assertEqual(result["summary"]["short_repeat"]["samples"], 2)
        self.assertIn("concurrent_decision", result["summary"])
        self.assertTrue(any(path == "/v1/systemone/" for path, _, _ in client.calls))
        self.assertTrue(any(stream for _, _, stream in client.calls))
        self.assertIn("per-request sampler/drafter/accepted-token counters", result["unavailable_measurements"])
        self.assertIsNone(result["process_before"])

    def test_failed_response_is_retained(self):
        client = DoubleClient()
        original = client.request

        def broken(path, payload=None, stream=False):
            response, elapsed = original(path, payload, stream)
            if path.startswith("/v1/systemone"):
                response["usage"]["output_tokens"] = 1
            return response, elapsed

        client.request = broken
        target = {}
        args = SimpleNamespace(model="inkling-2-mini", repeats=2, long_repeat=3, tolerance=.001, engine_pid=None)
        with self.assertRaisesRegex(ValueError, "output_tokens"):
            smoke.run_target(client, args, target)
        self.assertEqual(target["observations"][-1]["response"]["usage"]["output_tokens"], 1)

    def test_role_of_http_counter_is_not_sampler_proof(self):
        payload = smoke.payload_for("inkling-2-mini")
        response = decision_response(payload)
        smoke.check_decision(response, payload)
        for field in (float("nan"), True, -0.1, 1.1):
            broken = copy.deepcopy(response)
            broken["answers"]["refund_requested"]["noul"] = field
            with self.assertRaises(ValueError):
                smoke.check_decision(broken, payload)

    def test_post_redirect_is_never_followed(self):
        redirect = smoke.NoRedirect()
        self.assertIsNone(redirect.redirect_request(None, None, 307, "redirect", {}, "http://test.invalid/next"))

    def test_router_plain_health_is_accepted_but_invalid_decision_json_is_not(self):
        class Reply(io.BytesIO):
            status = 200

        client = smoke.Client("http://test.invalid", "", 1)
        with patch.object(smoke.urllib.request, "build_opener") as builder:
            builder.return_value.open.return_value = Reply(b"OK")
            health, _ = client.request("/health")
            self.assertEqual(health, {"http_status": 200, "body": "OK"})
            builder.return_value.open.return_value = Reply(b"not JSON")
            with self.assertRaises(ValueError):
                client.request("/v1/systemone", {})

    def test_router_suite_records_trailing_slash_as_skipped(self):
        client = DoubleClient()
        args = SimpleNamespace(model="inkling-2-mini", repeats=2, long_repeat=3, tolerance=.001, engine_pid=None)
        result = smoke.run_target(client, args, check_slash=False)
        self.assertFalse(result["trailing_slash_checked"])
        self.assertFalse(any(path == "/v1/systemone/" for path, _, _ in client.calls))
        self.assertTrue(result["skipped_checks"])

    def test_nonfinite_evidence_can_be_written_as_strict_json(self):
        recorded = smoke.report_value({"response": {"bad": float("nan"), "values": [float("inf")]}})
        text = json.dumps(recorded, allow_nan=False)
        self.assertIn("invalid_number", text)
        self.assertEqual(json.loads(text)["response"]["bad"], {"invalid_number": "nan"})

    def test_diagnostics_are_aggregated_without_inventing_missing_measurements(self):
        response = {"usage": {"input_tokens": 30}, "diagnostics": {"total_ms": 25, "questions": {
            "one": {"computed_input_tokens": 9, "reused_input_tokens": 1, "queue_ms": 2, "prefill_ms": 7, "readout_ms": .1},
            "two": {"computed_input_tokens": 18, "reused_input_tokens": 2, "queue_ms": 3, "prefill_ms": 8, "readout_ms": .2}}}}
        measured = smoke.metrics(response)
        self.assertEqual(measured["computed_input_tokens"], 27)
        self.assertEqual(measured["queue_ms"], 5)
        self.assertEqual(measured["prefill_ms"], 15)
        self.assertAlmostEqual(measured["readout_ms"], .3)
        response["diagnostics"]["questions"]["two"]["queue_ms"] = None
        self.assertIsNone(smoke.metrics(response)["queue_ms"])

    def test_io_failure_writes_failure_report(self):
        import tempfile
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "result.json"
            with patch.object(smoke.Client, "request", side_effect=OSError("connection failed")):
                code = smoke.main(["--output", str(output), "--repeats", "2"])
            report = json.loads(output.read_text())
            self.assertEqual(code, 1)
            self.assertFalse(report["passed"])
            self.assertIn("connection failed", report["error"])


if __name__ == "__main__":
    unittest.main()
