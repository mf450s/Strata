"""Inkling's BDECIDE exchange, on the same admission lock and slots as chat.

No generation API is called here. The native engine owns all GPU buffers; this
reader receives only the requested floats, tagged with a fresh request identity.
"""
from __future__ import annotations

import math
import queue
import time
import uuid

from serve.server_parts.engines import ClientGone, EngineDied
from serve.systemone import SystemOneReadoutError, SystemOneUnsupported


def _finish(iterator):
    """Consume an existing heartbeat iterator and retain its return value."""
    while True:
        try:
            next(iterator)
        except StopIteration as end:
            return end.value


def readout(engine, ids, label_ids, cancel):
    if not getattr(engine, "inkling_engine", False) or str(engine.info.get("readout")) != "1":
        raise SystemOneUnsupported("SystemOne needs a patched strata-inkling engine advertising readout=1; rebuild the engine")
    if not engine.alive():
        raise EngineDied("the engine is unavailable; this decision was not sent")
    if not engine.batch:
        raise SystemOneUnsupported("this engine has no readout slots")
    if not ids or len(ids) > engine.max_context:
        raise ValueError("SystemOne prompt is empty or exceeds the engine context")
    vocab = engine.info.get("vocab_unpadded", engine.info.get("vocab"))
    if not 2 <= len(label_ids) <= 16 or len(set(label_ids)) != len(label_ids):
        raise ValueError("SystemOne needs 2..16 distinct label token IDs")
    if any(isinstance(i, bool) or not isinstance(i, int) or i < 0 or
           (isinstance(vocab, int) and i >= vocab) for i in [*ids, *label_ids]):
        raise ValueError("SystemOne token ID is outside the model vocabulary")

    began = time.monotonic()
    holding = sent = admitted = completed = rejected = False
    slot = born = lines = sq = None
    values = error = None
    request_id = uuid.uuid4().hex
    # A decision is not offered to _coalesce: that optimization sends BCO, which
    # has chat semantics. It still shares _take_control's fairness and deadlines.
    try:
        while slot is None:
            if cancel.is_set():
                raise ClientGone("the client left before the decision was admitted")
            if not _finish(engine._take_control(cancel, len(ids))):
                raise ClientGone("the client left before the decision was admitted")
            holding, born, lines = True, engine.gen, engine.lines
            with engine.slot_cv:
                slot = engine.pick_slot(ids)
                if slot is not None:
                    engine.slot_busy[slot] = True
                    engine.slot_claims.add(slot)
                    sq = engine.slot_q[slot]
                    engine.slot_live[slot] = {"slot": slot, "request_id": request_id,
                        "state": "reading", "prompt_tokens": len(ids), "prompt_read": 0,
                        "generated": 0, "started": time.time(), "first_token": None}
            if slot is None:
                # Never wait for a slot while owning control: a yielded chat may
                # need that lock to finish and give its slot back.
                engine.ctl.release()
                holding = False
                with engine.slot_cv:
                    engine.slot_cv.wait(timeout=0.1)
        if not sq.empty():
            # Ownership is inconsistent: merely handing this same queue back
            # would poison every later request. End only this process, so the
            # Service's normal reload path can recover on the next request.
            engine._end_out_of_step(born, "stale frames found in an idle readout slot")
            raise EngineDied("stale frames found in an idle readout slot; the engine was ended")
        engine._send_for(born, f"BDECIDE {slot} {request_id} " +
                         ",".join(map(str, label_ids)) + " " + ",".join(map(str, ids)))
        sent = True
        engine.slot_held[slot] = []
        engine.slot_prompt[slot] = list(ids)
        heard = time.monotonic()
        # Admission should be immediate; honor the existing silence policy, and
        # keep the control lock quarantined if its terminator never arrives.
        admission_limit = float(getattr(engine, "silence_s", 0) or engine.DRAIN_TIMEOUT_S)
        saw_done = False
        while not admitted:
            if engine.gen != born:
                raise EngineDied("the engine restarted during decision admission")
            if cancel.is_set():
                raise ClientGone("the client left during decision admission")
            try:
                line = lines.get(timeout=0.1)
            except queue.Empty:
                if time.monotonic() - heard >= admission_limit:
                    raise SystemOneReadoutError("the engine did not acknowledge decision admission")
                continue
            if line is None:
                raise engine._engine_died()
            heard = time.monotonic()
            if line.startswith("ERR "):
                rejected = True       # ERR is terminal: no BADM or slot exchange follows
                engine._raise_if_fatal_gpu(line)
                raise SystemOneReadoutError(line[4:].strip())
            if line.startswith("DONE "):
                f = line.split()
                if saw_done or len(f) < 6 or f[1] != "0" or f[2] != str(len(ids)) or f[5] != "admit":
                    raise SystemOneReadoutError("unexpected decision admission DONE")
                try:
                    engine._parse_done(line)
                except (ValueError, IndexError) as exc:
                    raise SystemOneReadoutError("invalid decision admission DONE") from exc
                saw_done = True
            elif line.startswith("BADM "):
                if line.split() != ["BADM", str(slot), "1"]:
                    raise SystemOneReadoutError("decision admission slot mismatch")
                admitted = True
                if not saw_done:
                    raise SystemOneReadoutError("decision admission is missing DONE")
            elif not line.startswith(("INFO ", "PP ", "RESUME ")):
                raise SystemOneReadoutError("unexpected frame during decision admission")
        engine.ctl.release()
        holding = False
        cancel._strata_queue_deadline = None
        started = getattr(cancel, "_strata_queue_started", None)
        if started is not None:
            started()
        queue_ms = (time.monotonic() - began) * 1000
        stopped = False
        heard = time.monotonic()
        silence = float(getattr(engine, "silence_s", 0) or 0)
        while not completed:
            if engine.gen != born:
                raise EngineDied("the engine restarted during decision readout")
            if cancel.is_set() and not stopped:
                engine._send_for(born, f"BSTOP {slot}")
                stopped = True
            try:
                line = sq.get(timeout=0.1)
            except queue.Empty:
                if stopped:
                    raise ClientGone("the client left during decision readout")
                if silence > 0 and time.monotonic() - heard >= silence:
                    raise SystemOneReadoutError("the engine timed out during decision readout")
                continue
            if line is None:
                raise engine._engine_died()
            heard = time.monotonic()
            f = line.split()
            if not f or len(f) < 2 or f[1] != str(slot):
                raise SystemOneReadoutError("decision readout slot mismatch")
            if f[0] in ("BREAD", "BREADERR"):
                if len(f) < 4 or f[2] != request_id or values is not None or error is not None:
                    raise SystemOneReadoutError("decision readout identity or length mismatch")
                if f[0] == "BREADERR":
                    error = " ".join(f[3:])
                else:
                    try:
                        values = [float(v) for v in f[3].split(",")]
                    except ValueError as exc:
                        raise SystemOneReadoutError("invalid decision label logits") from exc
                    if len(f) != 4 or len(values) != len(label_ids) or not all(map(math.isfinite, values)):
                        raise SystemOneReadoutError("missing or nonfinite decision label logits")
            elif f[0] == "BDONE":
                completed = True
                if len(f) < 5 or f[2] != "0":
                    raise SystemOneReadoutError("decision engine reported generated tokens")
                try:
                    engine._apply_bdone(f)
                    tags = dict(v.split("=", 1) for v in f[5:] if "=" in v)
                    for field, key in (("readout_ms", "readout"), ("computed_input_tokens", "computed"),
                                       ("reused_input_tokens", "reused")):
                        if key in tags:
                            value = float(tags[key]) if key == "readout" else int(tags[key])
                            if not math.isfinite(value) or value < 0:
                                raise ValueError("invalid readout counters")
                            engine.last[field] = value
                    if not math.isfinite(engine.last.get("prompt_ms", 0)):
                        raise ValueError("invalid prefill timing")
                except (ValueError, IndexError) as exc:
                    raise SystemOneReadoutError("invalid decision completion counters") from exc
                engine._raise_if_closed_under(f[3], cancel)
                if cancel.is_set():
                    raise ClientGone("the decision was cancelled")
                if f[3] != "readout" or error is not None or values is None:
                    raise SystemOneReadoutError(error or "decision ended without label logits")
            else:
                # In particular BT is never accepted, emitted or added to history.
                raise SystemOneReadoutError("unexpected token or frame on the decision path")
        engine.last = {**(engine.last or {}), "generated": 0, "queue_ms": queue_ms}
        return values
    finally:
        if sent and not admitted and not rejected and engine.gen == born:
            try:
                engine._send_for(born, f"BSTOP {slot}")
            except EngineDied:
                pass
            # Transfer both owners to the existing drain/quarantine routine. A
            # late BADM cannot become the next request's admission response.
            engine._quarantine_control("BADM", born, lines, slot, holding)
            holding, slot = False, None
        if holding:
            engine.ctl.release()
        if slot is not None and engine.gen == born:
            if sent and admitted and not completed:
                engine.slot_live[slot] = None
                engine._release_slot_when_done(slot, None, born)
            else:
                with engine.slot_cv:
                    engine.slot_live[slot] = None
                    engine.slot_held[slot] = list(ids) if completed and values is not None and error is None else []
                    engine.slot_busy[slot] = False
                    engine.slot_claims.discard(slot)
                    engine.slot_used[slot] = time.time()
                    engine.slot_cv.notify_all()
