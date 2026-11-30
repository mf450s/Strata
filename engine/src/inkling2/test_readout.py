"""Exercise real C++ scheduling/readout with sampler/drafter traps and recurrent backend state."""
import math
import os
import subprocess
import sys
import threading
import unittest

ENGINE = sys.argv.pop(1)
LABELS = [499, 400, 500]  # deliberately outside top-128, in a non-sorted order
PROMPT = list(range(1, 25))


class Engine:
    def __init__(self, **switches):
        env = dict(os.environ, **{f"INK_READOUT_{key}": "1" for key, on in switches.items() if on})
        self.p = subprocess.Popen([ENGINE], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.PIPE, text=True, env=env)
        self.trace = []
        self.reader = threading.Thread(target=lambda: self.trace.extend(self.p.stderr), daemon=True)
        self.reader.start()
        self.info = {}
        while True:
            line = self.line()
            if line.startswith("INFO "):
                self.info = dict(part.split("=", 1) for part in line.split()[1:] if "=" in part)
            if line.startswith("READY "):
                break

    def line(self):
        line = self.p.stdout.readline().strip()
        if not line:
            raise AssertionError(f"engine exited {self.p.poll()}: {''.join(self.trace)[-500:]}")
        return line

    def send(self, command):
        self.p.stdin.write(command + "\n")
        self.p.stdin.flush()

    def decide(self, prompt=PROMPT, rid="request", slot=0, labels=LABELS):
        self.send(f"BDECIDE {slot} {rid} " + ",".join(map(str, labels)) + " " + ",".join(map(str, prompt)))
        lines, values = [], None
        while True:
            line = self.line()
            lines.append(line)
            if line.startswith("BREAD "):
                _, got_slot, got_id, csv = line.split()
                assert int(got_slot) == slot and got_id == rid, line
                values = list(map(float, csv.split(",")))
            if line.startswith("ERR ") or line.startswith(f"BDONE {slot} "):
                return values, lines

    def chat(self, prompt=PROMPT, count=3, slot=0):
        self.send(f"BGEN {slot} {count} slot_read=1 " + ",".join(map(str, prompt)))
        tokens = []
        while True:
            line = self.line()
            if line.startswith(f"BT {slot} "):
                tokens.append(int(line.split()[2]))
            if line.startswith(f"BDONE {slot} "):
                return tokens

    def close(self):
        if self.p.poll() is None:
            self.send("QUIT")
            self.p.stdin.close()
        self.p.wait(timeout=10)
        self.reader.join(timeout=5)
        self.p.stdout.close()
        self.p.stderr.close()
        assert self.p.returncode == 0, (self.p.returncode, "".join(self.trace)[-500:])


def expected(prompt, labels=LABELS):
    state = 0
    for token in prompt:
        state = (state * 131 + token) % 2**64
    return [state % 1000 * 0.001 + token * 0.0001 for token in labels]


class Readout(unittest.TestCase):
    def engine(self, **flags):
        e = Engine(**flags)
        self.addCleanup(e.close)
        return e

    def assert_values(self, actual, prompt, labels=LABELS):
        self.assertEqual(len(actual), len(labels))
        for a, b in zip(actual, expected(prompt, labels)):
            self.assertTrue(math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-7), (actual, prompt))

    def test_prefill_only_reaches_exact_logits_with_sampler_and_drafter_traps(self):
        for single in (True, False):
            e = self.engine(TRAP_SAMPLE=True, TRAP_DRAFT=True, DRAFTER=True, SINGLE_SLOT=single)
            self.assertEqual(e.info["readout"], "1")
            self.assertEqual(e.info["vocab"], "512")
            values, lines = e.decide()
            self.assert_values(values, PROMPT)
            self.assertFalse(any(line.startswith(("T ", "BT ")) for line in lines))
            self.assertTrue(lines[-1].startswith("BDONE 0 0 readout "), lines)
            self.assertIn("computed=24", lines[-1])
            e.close()
            self.assertNotIn("TEST_SAMPLE\n", e.trace)
            self.assertNotIn("TEST_DRAFT\n", e.trace)
            self.assertNotIn("TEST_CANDIDATES\n", e.trace)

    def test_repeated_full_prompt_cache_hit_and_other_slot_never_reuse_old_logits(self):
        e = self.engine(TRAP_SAMPLE=True, DRAFTER=True)
        first, _ = e.decide(rid="one")
        other = [31] + PROMPT[1:]
        self.assert_values(e.decide(other, rid="other", slot=1)[0], other)
        again, lines = e.decide(rid="two")
        self.assertEqual(first, again)
        self.assertIn("reused=23", lines[-1])
        self.assertIn("computed=1", lines[-1])
        longer = PROMPT + [41]
        self.assert_values(e.decide(longer)[0], longer)

    def test_no_checkpoint_exact_repeat_prefills_again(self):
        e = self.engine(TRAP_SAMPLE=True, NO_CHECKPOINT=True)
        self.assert_values(e.decide()[0], PROMPT)
        values, lines = e.decide()
        self.assert_values(values, PROMPT)
        self.assertIn("reused=0", lines[-1])
        self.assertIn("computed=24", lines[-1])

    def test_chat_decision_chat_same_slot_keeps_chat_sampler_and_candidates(self):
        e = self.engine(DRAFTER=True)
        baseline = e.chat()
        values, _ = e.decide()
        self.assert_values(values, PROMPT)
        self.assertEqual(e.chat(), baseline)
        self.assert_values(e.decide()[0], PROMPT)
        e.close()
        self.assertEqual(e.trace.count("TEST_SAMPLE\n"), len(baseline) * 2)
        self.assertIn("TEST_DRAFT\n", e.trace)  # chat retains drafting, decisions did not need it
        self.assertIn("TEST_CANDIDATES\n", e.trace)

    def test_mixed_chat_readout_rows_and_decision_drafter_isolation(self):
        for drafting in (False, True):
            e = self.engine(SLOW=True, DRAFTER=drafting)
            e.send("BGEN 0 50 slot_read=1 " + ",".join(map(str, PROMPT)))
            while not e.line().startswith("BT 0 "):
                pass
            prompt = [7]
            self.assert_values(e.decide(prompt, slot=1)[0], prompt)
            while not e.line().startswith("BDONE 0 "):
                pass
            e.close()
            self.assertEqual(e.trace.count("TEST_SAMPLE\n"), 50) # only chat sampled, even in a mixed row batch
            if not drafting:
                self.assertTrue(any("rows=0,1," in x for x in e.trace), e.trace)
            else:
                self.assertTrue(any("readout=1 taps=0 rows=1," in x for x in e.trace), e.trace)

    def test_nan_inf_missing_or_short_rows_error_then_recover(self):
        e = self.engine(TRAP_SAMPLE=True)
        for marker in (410, 411, 412, 413):
            values, lines = e.decide([marker])
            self.assertIsNone(values)
            self.assertTrue(any(x.startswith("BREADERR 0 request nonfinite") for x in lines), lines)
            self.assert_values(e.decide()[0], PROMPT)

    def test_protocol_validation_never_disturbs_next_request(self):
        e = self.engine(TRAP_SAMPLE=True)
        for command in ("BDECIDE 0 r 1 1,2", "BDECIDE 0 r 1,1 1,2", "BDECIDE 0 r 1,512 1,2",
                        "BDECIDE 0 r -1,2 1,2", "BDECIDE 0 r 1,2 512", "BDECIDE 0 r 1,2, 1,2",
                        "BDECIDE 0 r 1,2 1,,2", "BDECIDE 0 r 1,2 999999999999999999999",
                        "BDECIDE 2 r 1,2 1,2", "BDECIDE 0 bad! 1,2 1,2",
                        "BDECIDE 0 r 1,2 temperature=1 1,2",
                        "BDECIDE 0 r " + ",".join(map(str, range(17))) + " 1,2"):
            e.send(command)
            self.assertTrue(e.line().startswith("ERR "), command)
        self.assert_values(e.decide()[0], PROMPT)

    def test_partial_kv_oom_clears_slot_and_next_request_recovers(self):
        e = self.engine(TRAP_SAMPLE=True)
        values, lines = e.decide([414] + PROMPT)
        self.assertIsNone(values)
        self.assertTrue(any(x.startswith("BREADERR 0 request length") for x in lines), lines)
        self.assert_values(e.decide()[0], PROMPT)

    def test_context_limit_is_rejected_without_truncation(self):
        e = self.engine(TRAP_SAMPLE=True)
        values, lines = e.decide([1] * 1025)
        self.assertIsNone(values)
        self.assertTrue(lines[-1].startswith("ERR prompt length out of range"), lines)
        self.assert_values(e.decide([1] * 1024)[0], [1] * 1024)

    def test_cancel_drain_and_slot_reuse_do_not_emit_late_readout(self):
        e = self.engine(TRAP_SAMPLE=True, SLOW=True)
        e.send("BDECIDE 0 old 400,499 " + ",".join(["5"] * 900))
        while not e.line().startswith("BADM 0 1"):
            pass
        e.send("BDECIDE 0 intruder 400,499 1,2")
        self.assertTrue(e.line().startswith("ERR BGEN: slot 0 is busy"))
        e.send("BSTOP 0")
        lines = []
        while True:
            lines.append(e.line())
            if lines[-1].startswith("BDONE 0 "):
                break
        self.assertIn(" cancel ", lines[-1])
        self.assertFalse(any(x.startswith("BREAD ") for x in lines))
        self.assert_values(e.decide(rid="new")[0], PROMPT)


if __name__ == "__main__":
    unittest.main()
