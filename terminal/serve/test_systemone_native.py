"""Optional vertical HTTP -> Python pipes -> real C++ scheduler, with a fake backbone.

Build ink_readout_mock, then set STRATA_READOUT_TEST_EXE to its absolute path.
This verifies the complete control flow; it does not validate Inkling inference.
"""
import concurrent.futures
import json
import math
import os
import sys
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path

TERMINAL = Path(__file__).resolve().parents[1]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from serve.server import ByteTokenizer, ChatTemplate, Service, StrataEngine, serve

EXE = os.environ.get("STRATA_READOUT_TEST_EXE")


@unittest.skipUnless(EXE, "set STRATA_READOUT_TEST_EXE to the native ink_readout_mock binary")
class NativeHttp(unittest.TestCase):
    def setup_engine(self, *, traps, single=False):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        log = Path(tmp.name) / "native.log"
        env = os.environ.copy()
        env["INK_READOUT_DRAFTER"] = "1"
        env["INK_READOUT_SLOW"] = "1"
        if single:
            env["INK_READOUT_SINGLE_SLOT"] = "1"
        if traps:
            env["INK_READOUT_TRAP_SAMPLE"] = "1"
            env["INK_READOUT_TRAP_DRAFT"] = "1"
        engine = StrataEngine(str(Path(EXE).resolve()), [], log=str(log), env=env)
        engine.inkling_engine = True  # fixture filename differs from the shipped executable
        self.addCleanup(engine.close)
        svc = Service(engine, ByteTokenizer(), ChatTemplate(TERMINAL / "tests/data/inkling/chat_template.jinja"),
                      model_name="inkling-2-mini")
        httpd = serve(svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        self.base = "http://127.0.0.1:" + str(httpd.server_port)
        return engine, svc, log

    def post(self, path, body):
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=20) as response:
            return json.load(response)

    @staticmethod
    def decision():
        return {"state": "A", "diagnostics": True, "questions": {
            "choice": {"type": "choice", "instructions": "Pick one", "criteria": {"first": None, "second": None}},
            "noul": {"type": "noul", "instructions": "Is A present?"},
            "score": {"type": "score", "instructions": "Rate", "criteria": ["low", "middle", "high"]}}}

    def test_http_all_types_cache_repeats_and_concurrency_with_sampler_traps(self):
        engine, svc, log = self.setup_engine(traps=True)
        pid = engine.proc.pid
        first = self.post("/v1/systemone", self.decision())
        again = self.post("/v1/systemone/", self.decision())
        self.assertEqual(first["answers"], again["answers"])
        self.assertEqual(first["answers"]["choice"]["choice"], "first")
        self.assertAlmostEqual(first["answers"]["noul"]["noul"], 1 / (1 + math.e))
        self.assertEqual(first["usage"]["output_tokens"], 0)
        for figures in first["diagnostics"]["questions"].values():
            self.assertEqual(figures["computed_input_tokens"] + figures["reused_input_tokens"], figures["input_tokens"])
            self.assertGreaterEqual(figures["prefill_ms"], 0)
            self.assertGreaterEqual(figures["readout_ms"], 0)
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            rows = list(pool.map(lambda _: self.post("/v1/systemone", self.decision()), range(3)))
        self.assertTrue(all(row["answers"] == first["answers"] for row in rows))
        self.assertIs(svc.engine, engine)
        self.assertEqual((engine.proc.pid, engine.gen), (pid, 1))
        trace = log.read_text()
        self.assertNotIn("TEST_SAMPLE", trace)
        self.assertNotIn("TEST_DRAFT\n", trace)

    def test_one_slot_queues_chat_and_decisions_on_one_process(self):
        engine, svc, log = self.setup_engine(traps=False, single=True)
        pid = engine.proc.pid
        chat = {"messages": [{"role": "user", "content": "Hi"}], "reasoning_effort": "none", "max_tokens": 3}
        for _ in range(2):
            self.assertEqual(self.post("/v1/chat/completions", chat)["usage"]["completion_tokens"], 3)
            self.assertEqual(self.post("/v1/systemone", self.decision())["usage"]["output_tokens"], 0)
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            a = pool.submit(self.post, "/v1/chat/completions", chat)
            b = pool.submit(self.post, "/v1/systemone", self.decision())
            self.assertEqual(a.result(timeout=20)["usage"]["completion_tokens"], 3)
            self.assertEqual(b.result(timeout=20)["usage"]["output_tokens"], 0)
        self.assertEqual((engine.proc.pid, engine.gen), (pid, 1))
        self.assertIs(svc.engine, engine)
        self.assertEqual(log.read_text().count("TEST_SAMPLE\n"), 9)  # three chats only


if __name__ == "__main__":
    unittest.main()
