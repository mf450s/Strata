"""SystemOne participates in the server's admission, cancellation and unload lifecycle."""
from __future__ import annotations

import collections
import time
import uuid

from serve import systemone
from serve.server_parts.engines import ClientGone, QueueCancelled, QueueWaitExpired


def run(svc, req, cancel):
    began = time.perf_counter()
    systemone.validate_request(svc, req)
    if not svc.inkling:
        raise systemone.SystemOneUnsupported("SystemOne requires the Inkling engine with readout=1")
    deadline = None if svc.queue_timeout_s is None else time.monotonic() + svc.queue_timeout_s
    cancel._strata_queue_deadline = deadline
    request_id = uuid.uuid4().hex[:12]
    cancel._strata_request_id = request_id
    st = {"busy": True, "phase": "reading the prompt", "generated": 0,
          "started": time.time(), "first_token": None, "max_tokens": 0}
    counted = queued = live = False
    gate, awake = svc.key_limits, svc.keep_awake
    outcome = "error"
    if awake is not None:
        awake.acquire()
    try:
        if gate is not None:
            gate.acquire(getattr(cancel, "_strata_key", None), cancel=cancel, deadline=deadline)
            counted = True
        with svc.status_lock:
            svc.status["queued"] += 1
            queued = True
            svc.terminal_requests[request_id] = {"id": request_id, "state": "queued", "queued_at": time.time(),
                "admitted_at": None, "prompt_tokens": 0}
            svc._terminal_event_locked(request_id, "queued")
        # A request reloads only this Service's engine after an explicit unload or
        # crash, exactly as chat does. It never constructs another inference engine.
        if not svc.loaded():
            with svc._inference_fifo(deadline, cancel):
                svc.ensure_loaded()
        model, tasks = systemone.prepare(svc, req)
        if cancel.is_set():
            raise ClientGone("the client left before decision evaluation")
        def admitted():
            nonlocal queued
            with svc.status_lock:
                if queued:
                    svc.status["queued"] -= 1
                    queued = False
                    svc.terminal_requests[request_id].update(state="reading", admitted_at=time.time())
                    svc._terminal_event_locked(request_id, "reading")
        cancel._strata_queue_started = admitted
        with svc.status_lock:
            st["prompt_tokens"] = sum(len(task.ids) for task in tasks)
            svc.terminal_requests[request_id]["prompt_tokens"] = st["prompt_tokens"]
            svc.live_reqs[id(st)] = (st, collections.deque(maxlen=32))
            svc.status.update(st)
            live = True
            svc.last_request_at = time.time()
        answers, diagnostics = {}, {}
        for task in tasks:
            if cancel.is_set():
                raise ClientGone("the client left during decision evaluation")
            logits = svc.engine.readout(task.ids, task.label_ids, cancel)
            answers[task.question_id] = systemone.score_answer(task, logits)
            if req.get("diagnostics"):
                figures = getattr(svc.engine, "last", None) or {}
                diagnostics[task.question_id] = {"input_tokens": len(task.ids),
                    "computed_input_tokens": figures.get("computed_input_tokens"),
                    "reused_input_tokens": figures.get("reused_input_tokens"),
                    "queue_ms": figures.get("queue_ms"), "prefill_ms": figures.get("prompt_ms"),
                    "readout_ms": figures.get("readout_ms")}
        result = {"model": model, "answers": answers,
                  "usage": {"input_tokens": st["prompt_tokens"], "output_tokens": 0}}
        if req.get("diagnostics"):
            result["diagnostics"] = {"questions": diagnostics, "total_ms": (time.perf_counter() - began) * 1000}
        with svc.status_lock:
            svc.totals["requests"] += 1
            svc.totals["prompt_tokens"] += st["prompt_tokens"]
        outcome = "finished"
        return result
    except QueueWaitExpired:
        outcome = "timeout"
        with svc.status_lock:
            svc.queue_timeouts += 1
        raise
    except (QueueCancelled, ClientGone) as exc:
        outcome = "cancelled"
        raise ClientGone(str(exc)) from exc
    finally:
        with svc.status_lock:
            if queued:
                svc.status["queued"] -= 1
            if live:
                svc.live_reqs.pop(id(st), None)
                if svc.live_reqs:
                    svc.status.update(list(svc.live_reqs.values())[-1][0])
                else:
                    svc.status.update(busy=False)
            svc.terminal_requests.pop(request_id, None)
            svc._terminal_event_locked(request_id, outcome, "stop" if outcome == "finished" else
                                       "cancel" if outcome == "cancelled" else outcome)
            svc.last_request_at = time.time()
        if counted:
            gate.release(getattr(cancel, "_strata_key", None))
        if awake is not None:
            awake.release()
