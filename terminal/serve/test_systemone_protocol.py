"""Exercise the real Python pipe pump/admission/slot ownership without model weights.

The subprocess is a protocol test double, not evidence of GPU inference. Native
backend control flow is exercised separately by ink_readout_test.cpp.
"""
import concurrent.futures
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

TERMINAL = Path(__file__).resolve().parents[1]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from serve import server
from serve.systemone import SystemOneReadoutError, SystemOneUnsupported


FAKE = r'''import sys, threading, time
mode = sys.argv[sys.argv.index('--mode') + 1]
slots = sys.argv[sys.argv.index('--parallel') + 1]
write_lock = threading.Lock()
pending = {}
n = 0
def emit(*lines):
    with write_lock:
        for line in lines:
            print(line, flush=True)
emit('INFO arch=inkling2_loop vocab=256 slot_read=1 batch_slots=' + slots + (' readout=1' if mode != 'old' else ''),
     'READY 4096 stop hold holdb')
def finish(slot, rid, labels, prompt, number, cancelled):
    time.sleep(.15 if mode in ('delayed', 'late_admit') else .01)
    if mode == 'late_admit' and number == 1:
        emit(f'DONE 0 {len(prompt)} 0 0 admit 0 0 0', f'BADM {slot} 1')
    if cancelled.is_set():
        emit(f'BDONE {slot} 0 cancel 0 read=0')
        return
    csv = ','.join(str(i / 10 + prompt[-1] / 10000) for i in labels)
    if number == 1:
        if mode == 'reject':
            return
        if mode == 'wrong_id':
            rid = 'some_other_request'
        elif mode == 'nan':
            csv = 'nan,1'
        elif mode == 'missing':
            csv = '1'
        elif mode == 'token':
            emit(f'BT {slot} 7')
        elif mode == 'error':
            emit(f'BREADERR {slot} {rid} failed forward', f'BDONE {slot} 0 error 0')
            return
        elif mode == 'duplicate':
            emit(f'BREAD {slot} {rid} {csv}')
    emit(f'BREAD {slot} {rid} {csv}', f'BDONE {slot} 0 readout 0 read=1 readout=.01 reused=0 computed={len(prompt)}')
for line in sys.stdin:
    f = line.split()
    if not f:
        continue
    if f[0] == 'QUIT':
        break
    if f[0] == 'BSTOP':
        if f[1] in pending:
            pending[f[1]].set()
    elif f[0] == 'BDECIDE':
        n += 1
        slot, rid = f[1:3]
        labels = list(map(int, f[3].split(',')))
        prompt = list(map(int, f[4].split(',')))
        if mode == 'reject' and n == 1:
            emit('ERR readout refused')
            continue
        stopped = pending[slot] = threading.Event()
        if not (mode == 'late_admit' and n == 1):
            if not (mode == 'no_done' and n == 1):
                emit(f'DONE 0 {len(prompt)} 0 0 admit 0 0 0')
            emit(f'BADM {slot} 1')
        threading.Thread(target=finish, args=(slot, rid, labels, prompt, n, stopped), daemon=True).start()
    elif f[0] == 'GEN':
        emit('T 9', 'DONE 1 1 0 1 stop 0 0 0')
    elif f[0] == 'BGEN':
        emit('T 9', 'DONE 1 1 0 1 stop 0 0 0', f'BADM {f[1]} 0')
'''


class Protocol(unittest.TestCase):
    def engine(self, mode="normal", slots=2):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        script = Path(tmp.name) / "engine.py"
        script.write_text(FAKE, encoding="utf-8")
        popen = server.subprocess.Popen
        with mock.patch.object(server.subprocess, "Popen", lambda cmd, **kw:
                               popen([sys.executable, str(script), *cmd[1:]], **kw)):
            engine = server.StrataEngine("strata-inkling", ["--mode", mode, "--parallel", str(slots)])
        self.addCleanup(engine.close)
        engine.QUARANTINE_S = 2
        engine.test_script = script
        return engine

    def test_exact_ordered_labels_outside_top128_and_chat_before_after(self):
        engine = self.engine()
        for _ in range(2):
            self.assertEqual(list(engine.generate([1], 2, {}, threading.Event())), [9])
            self.assertEqual(engine.readout([1, 2, 3], [190, 5], threading.Event()), [19.0003, .5003])
        self.assertEqual(engine.last["generated"], 0)
        self.assertFalse(any(engine.slot_busy))
        self.assertEqual(engine.slot_claims, set())
        self.assertIn([1, 2, 3], engine.slot_held)

    def test_old_engine_is_refused_without_generation_fallback(self):
        engine = self.engine("old")
        with mock.patch.object(engine, "_send", side_effect=AssertionError("must not send any command")):
            with self.assertRaises(SystemOneUnsupported):
                engine.readout([1], [2, 3], threading.Event())

    def test_invalid_ids_are_not_sent(self):
        engine = self.engine()
        for labels in ([0, 256], [1, 1], [True, 4], [1]):
            with self.subTest(labels=labels):
                with self.assertRaises(ValueError):
                    engine.readout([1], labels, threading.Event())

    def test_errors_drain_slot_and_next_request_gets_its_own_logits(self):
        for mode in ("wrong_id", "nan", "missing", "token", "error", "duplicate", "reject", "no_done"):
            with self.subTest(mode=mode):
                engine = self.engine(mode)
                with self.assertRaises(SystemOneReadoutError):
                    engine.readout([1], [4, 5], threading.Event())
                self.assertEqual(engine.readout([7], [6, 8], threading.Event()), [.6 + .0007, .8 + .0007])
                self.assertEqual(engine.gen, 1)

    def test_idle_slot_with_stale_frames_recovers_via_existing_restart(self):
        engine = self.engine(slots=1)
        engine.slot_q[0].put("BDONE 0 0 readout 0")
        with self.assertRaises(server.EngineDied):
            engine.readout([1], [4, 5], threading.Event())
        self.assertFalse(engine.alive())
        popen = server.subprocess.Popen
        with mock.patch.object(server.subprocess, "Popen", lambda cmd, **kw:
                               popen([sys.executable, str(engine.test_script), *cmd[1:]], **kw)):
            engine.restart()
        self.assertEqual(engine.readout([7], [6, 8], threading.Event()), [.6 + .0007, .8 + .0007])

    def test_concurrent_requests_have_independent_rows(self):
        engine = self.engine("delayed", slots=2)
        def one(i):
            return engine.readout([i], [190, 5], threading.Event())
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
            rows = list(pool.map(one, range(1, 7)))
        for i, row in enumerate(rows, 1):
            self.assertEqual(row, [19 + i / 10000, .5 + i / 10000])
        self.assertFalse(any(engine.slot_busy))
        self.assertEqual(engine.slot_claims, set())

    def test_cancelled_slot_is_not_reused_before_bdone(self):
        engine = self.engine("delayed", slots=1)
        cancel = threading.Event()
        timer = threading.Timer(.05, cancel.set)
        timer.start()
        self.addCleanup(timer.cancel)
        with self.assertRaises(server.ClientGone):
            engine.readout([1], [4, 5], cancel)
        self.assertEqual(engine.readout([7], [6, 8], threading.Event()), [.6 + .0007, .8 + .0007])
        self.assertFalse(any(engine.slot_busy))

    def test_cancelled_admission_quarantines_late_control_frames(self):
        engine = self.engine("late_admit", slots=1)
        cancel = threading.Event()
        timer = threading.Timer(.03, cancel.set)
        timer.start()
        self.addCleanup(timer.cancel)
        with self.assertRaises(server.ClientGone):
            engine.readout([1], [4, 5], cancel)
        self.assertEqual(engine.readout([7], [6, 8], threading.Event()), [.6 + .0007, .8 + .0007])
        self.assertFalse(any(engine.slot_busy))

    def test_queue_deadline_expires_without_taking_a_busy_slot(self):
        engine = self.engine("delayed", slots=1)
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            first = pool.submit(engine.readout, [1], [4, 5], threading.Event())
            end = time.monotonic() + 2
            while not any(engine.slot_busy) and time.monotonic() < end:
                time.sleep(.005)
            cancel = threading.Event()
            cancel._strata_queue_deadline = time.monotonic() + .03
            with self.assertRaises(server.QueueWaitExpired):
                engine.readout([2], [4, 5], cancel)
            self.assertEqual(first.result(timeout=3), [.4001, .5001])


if __name__ == "__main__":
    unittest.main()
