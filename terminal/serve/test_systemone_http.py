"""SystemOne through the real HTTP handler, auth, admission and Service lifecycle.

No weights are loaded: this backend supplies known numerical logits, and records
chat generation separately. Native prefill/no-sampling is tested in the engine.
"""
from __future__ import annotations

import http.client
import json
import math
from pathlib import Path
import sys
import threading
import time
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import server
from serve.server import ChatTemplate, ClientGone, KeyLimits, Service, api_key_limits_of, serve
from serve.test_systemone import Tokenizer, request

ROOT = Path(__file__).resolve().parents[1]


class HttpTokenizer(Tokenizer):
    def decode(self, ids, errors="replace"):
        parts, plain = [], bytearray()
        for token in ids:
            if token < 256:
                plain.append(token)
            else:
                parts.append(plain.decode("utf-8", errors=errors))
                plain.clear()
                parts.append(self.control_tokens[token - 256])
        parts.append(plain.decode("utf-8", errors=errors))
        return "".join(parts)


class ReadoutBackend:
    inkling_engine = True
    batch = 0
    max_context = 8192
    can_hold = False
    can_hold_batch = False

    def __init__(self, tok):
        self.tok = tok
        self.info = {"readout": 1}
        self.last = {}
        self.readouts, self.generations = [], []
        self.loaded = True
        self.loads = 1
        self.unloads = 0
        self.unloaded = False
        self.entered, self.release, self.cancelled = threading.Event(), threading.Event(), threading.Event()
        self.block = False
        self.bad_logits = False

    def alive(self):
        return self.loaded

    def unload(self):
        self.loaded = False
        self.unloaded = True
        self.unloads += 1

    def restart(self):
        self.loads += 1
        self.loaded = True
        self.unloaded = False

    def readout(self, ids, label_ids, cancel):
        self.readouts.append((list(ids), list(label_ids)))
        admitted = getattr(cancel, "_strata_queue_started", None)
        if admitted:
            admitted()
        self.entered.set()
        while self.block and not self.release.wait(.01):
            if cancel.is_set():
                self.cancelled.set()
                raise ClientGone("cancelled readout")
        if self.bad_logits:
            return [math.nan] * len(label_ids)
        self.last = {"computed_input_tokens": len(ids) - 2, "reused_input_tokens": 2,
                     "queue_ms": 1.5, "prompt_ms": 3.5, "readout_ms": .01, "generated": 0}
        return [math.log(p) for p in ({2: [.2, .8], 3: [.7, .2, .1], 4: [.1, .2, .6, .1]}[len(label_ids)])]

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.generations.append((list(ids), dict(sampling)))
        tokens = self.tok.encode("chat works<|end_message|><|content_model_end_sampling|>", parse_special=True)
        for token in tokens[:max_new]:
            if cancel.is_set():
                break
            yield token
        self.last = {"generated": len(tokens), "finish": "stop", "prompt_read": len(ids)}


class SystemOneHttp(unittest.TestCase):
    def setUp(self):
        tok = HttpTokenizer()
        self.engine = ReadoutBackend(tok)
        self.svc = Service(self.engine, tok, ChatTemplate(ROOT / "tests/data/inkling/chat_template.jinja"),
                           model_name="inkling-2-mini-ud-iq3_xxs")
        self.svc.aliases = ["custom"]
        self.httpd = serve(self.svc, port=0)
        self.port = self.httpd.server_address[1]

    def tearDown(self):
        self.engine.release.set()
        self.httpd.shutdown()
        self.httpd.server_close()

    def call(self, body=None, path="/v1/systemone", key=None, *, method="POST", raw=None, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        fields = {"Content-Type": "application/json", **(headers or {})}
        if key:
            fields["Authorization"] = "Bearer " + key
        data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
        try:
            conn.request(method, path, body=data, headers=fields)
            response = conn.getresponse()
            content = response.read()
            return response.status, json.loads(content), dict(response.getheaders())
        finally:
            conn.close()

    def assert_idle(self):
        self.assertEqual(self.svc.admission_reserved, 0)
        self.assertEqual(self.svc.status["queued"], 0)
        self.assertFalse(self.svc.status["busy"])
        self.assertEqual(self.svc.live_reqs, {})
        self.assertEqual(self.svc.terminal_requests, {})
        self.assertEqual(self.svc.active_cancels, set())

    def three_types(self):
        req = request(criteria={"billing": None, "shipping": "Parcel", "technical": "Failures"})
        req["questions"].update({"refund_requested": {"type": "noul", "instructions": "Refund?"},
                                 "urgency": {"type": "score", "instructions": "How urgent?",
                                             "criteria": ["can wait", "this week", "today", "right now"]}})
        return req

    def test_both_slash_routes_all_three_types_exact_numerics(self):
        for path in ("/v1/systemone", "/v1/systemone/"):
            code, out, headers = self.call(self.three_types(), path)
            with self.subTest(path=path):
                self.assertEqual(code, 200, out)
                self.assertNotIn("Location", headers)
                self.assertEqual(headers["Content-Type"], "application/json")
                self.assertEqual(out["answers"]["question"]["choice"], "billing")
                self.assertAlmostEqual(out["answers"]["question"]["confidence"], .55)
                self.assertAlmostEqual(out["answers"]["refund_requested"]["noul"], .8)
                self.assertAlmostEqual(out["answers"]["urgency"]["score"], 1.7)
                self.assertAlmostEqual(out["answers"]["urgency"]["confidence"], .5)
                self.assertEqual(out["usage"]["output_tokens"], 0)
                self.assertGreater(out["usage"]["input_tokens"], 0)
                self.assertEqual(out["model"], self.svc.model)
        self.assertEqual(self.engine.generations, [])
        self.assertEqual(len(self.engine.readouts), 6)
        self.assert_idle()

    def test_chat_decision_chat_decision_same_engine_without_reload(self):
        chat = {"model": "inkling-2-mini", "messages": [{"role": "user", "content": "Hi"}],
                "max_tokens": 32, "reasoning_effort": "none"}
        engine = self.svc.engine
        for _ in range(2):
            code, out, _ = self.call(chat, "/v1/chat/completions")
            self.assertEqual(code, 200, out)
            self.assertIn("chat works", out["choices"][0]["message"]["content"])
            self.assertEqual(self.call(request())[0], 200)
        self.assertIs(self.svc.engine, engine)
        self.assertEqual(self.engine.loads, 1)
        self.assertEqual(len(self.engine.generations), 2)
        self.assertEqual(len(self.engine.readouts), 2)
        self.assert_idle()

    def test_http_aliases_unknown_model_and_capability(self):
        for model in (None, self.svc.model, "custom", "inkling-2-mini", "inkling-2-mini-decision"):
            self.assertEqual(self.call(request(model=model))[0], 200)
        code, out, _ = self.call(request(model="not-this-model"))
        self.assertEqual(code, 404, out)
        self.assertEqual(out["error"]["code"], "model_not_found")
        before = len(self.engine.readouts)
        self.engine.info = {}
        code, out, _ = self.call(request())
        self.assertEqual(code, 503, out)
        self.assertEqual(out["error"]["code"], "systemone_not_supported")
        self.assertEqual(len(self.engine.readouts), before)
        self.assert_idle()

    def test_auth_and_foreign_origin_use_existing_checks(self):
        self.svc.api_key = "correct-key"
        for key in (None, "wrong"):
            self.assertEqual(self.call(request(), key=key)[0], 401)
        self.assertEqual(self.engine.readouts, [])
        self.assertEqual(self.call(request(), key="correct-key")[0], 200)
        self.svc.api_key = ""
        code, _, _ = self.call(request(), headers={"Origin": "https://untrusted.invalid"})
        self.assertEqual(code, 403)
        self.assert_idle()

    def test_body_limit_and_malformed_json_do_no_inference(self):
        with patch.object(server, "body_limit", return_value=64):
            code, out, _ = self.call(request())
            self.assertEqual(code, 413, out)
        for raw in (b"{broken json", b"[]", b"null"):
            self.assertEqual(self.call(raw=raw)[0], 400)
        self.assertEqual(self.engine.readouts, [])
        self.assert_idle()

    def test_invalid_inputs_and_context_are_400_no_sampling(self):
        for req in (request(stream=True), request(temperature=1), {"state": "x", "questions": {}},
                    {**request(), "state": {"nested": float("inf")}}):
            self.assertEqual(self.call(req)[0], 400)
        self.engine.max_context = 10
        self.assertEqual(self.call(request())[0], 400)
        self.assertEqual(self.engine.readouts, [])
        self.assertEqual(self.engine.generations, [])
        self.assert_idle()

    def test_bad_readout_is_502_and_following_decision_survives(self):
        self.engine.bad_logits = True
        code, out, _ = self.call(request())
        self.assertEqual(code, 502, out)
        self.assertEqual(out["error"]["code"], "systemone_readout_failed")
        self.engine.bad_logits = False
        self.assertEqual(self.call(request())[0], 200)
        self.assert_idle()

    def start_blocked(self, key=None):
        self.engine.block = True
        out = {}
        thread = threading.Thread(target=lambda: out.update(result=self.call(request(), key=key)), daemon=True)
        thread.start()
        self.assertTrue(self.engine.entered.wait(5))
        return thread, out

    def test_admission_bound_and_drain_apply_to_systemone(self):
        self.svc.max_queue = 0
        thread, first = self.start_blocked()
        try:
            code, out, _ = self.call(request())
            self.assertEqual(code, 429, out)
            self.assertEqual(out["error"]["code"], "admission_full")
            self.assertEqual(self.svc.begin_drain(), 1)
            code, out, _ = self.call(request())
            self.assertEqual(code, 503, out)
            self.assertEqual(out["error"]["code"], "server_draining")
            self.assertEqual(self.svc.unload(), "busy")
        finally:
            self.engine.release.set()
            thread.join(5)
        self.assertEqual(first["result"][0], 200)
        self.assert_idle()

    def test_per_key_wait_timeout_releases_gate_and_lifecycle(self):
        self.svc.api_key = "key"
        self.svc.key_limits = KeyLimits(api_key_limits_of({"key": {"name": "client", "max_concurrent": 1}}, 1), lambda: 1)
        self.svc.queue_timeout_s = .1
        thread, first = self.start_blocked("key")
        try:
            code, out, _ = self.call(request(), key="key")
            self.assertEqual(code, 429, out)
            self.assertEqual(out["error"]["code"], "queue_wait_timeout")
            self.assertEqual(len(self.engine.readouts), 1)
        finally:
            self.engine.release.set()
            thread.join(5)
        self.assertEqual(first["result"][0], 200)
        self.assertEqual(sum(self.svc.key_limits.held.values()), 0)
        self.assertEqual(self.svc.queue_timeouts, 1)
        self.assert_idle()

    def test_disconnect_cancels_readout_and_next_request_works(self):
        self.engine.block = True
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        conn.request("POST", "/v1/systemone", body=json.dumps(request()), headers={"Content-Type": "application/json"})
        self.assertTrue(self.engine.entered.wait(5))
        conn.close()
        self.assertTrue(self.engine.cancelled.wait(5), "HTTP disconnect did not cancel the readout")
        end = time.monotonic() + 5
        while self.svc.admission_reserved and time.monotonic() < end:
            time.sleep(.01)
        self.assert_idle()
        self.engine.block = False
        self.assertEqual(self.call(request())[0], 200)
        self.assertEqual(self.engine.loads, 1)
        self.assert_idle()

    def test_unloaded_engine_reloads_only_after_valid_request(self):
        self.engine.unload()
        self.assertEqual(self.call(request(model="unknown"))[0], 404)
        self.assertEqual(self.engine.loads, 1)
        self.assertEqual(self.call(request())[0], 200)
        self.assertEqual(self.engine.loads, 2)
        self.assertEqual(self.engine.unloads, 1)
        self.assert_idle()

    def test_successful_terminal_event_has_stop_outcome(self):
        self.assertEqual(self.call(request())[0], 200)
        rows = [r for r in self.svc.terminal_events if r["event"] == "finished"]
        self.assertEqual(rows[-1]["outcome"], "stop")

    def test_diagnostics_opt_in_preserves_logical_and_computed_token_counts(self):
        self.assertNotIn("diagnostics", self.call(request())[1])
        code, result, _ = self.call(request(diagnostics=True))
        self.assertEqual(code, 200, result)
        data = result["diagnostics"]["questions"]["question"]
        self.assertEqual(data["computed_input_tokens"] + data["reused_input_tokens"], result["usage"]["input_tokens"])
        self.assertEqual((data["queue_ms"], data["prefill_ms"], data["readout_ms"]), (1.5, 3.5, .01))
        self.assertGreaterEqual(result["diagnostics"]["total_ms"], 0)
        for value in (None, 1, "true", [], {}):
            self.assertEqual(self.call(request(diagnostics=value))[0], 400)


if __name__ == "__main__":
    unittest.main()
