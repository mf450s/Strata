#!/usr/bin/env python3
"""Exercise a running, patched Inkling server; save observations, never inferred GPU evidence.

No model download or third-party Python packages. See docs/SYSTEMONE.md.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import urllib.error
import urllib.request


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        # Both POST spellings must work themselves, including through a router.
        return None


def finite_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def check_distribution(probabilities, keys):
    if not isinstance(probabilities, dict) or set(probabilities) != set(keys):
        raise ValueError("missing, extra or renamed probability keys")
    values = [probabilities[key] for key in keys]
    if not all(finite_number(p) and 0 <= p <= 1 for p in values):
        raise ValueError("non-finite or out-of-range probability")
    if not math.isclose(sum(values), 1.0, abs_tol=1e-6):
        raise ValueError("probabilities do not sum to one")
    return values


def check_decision(response, payload):
    if not isinstance(response, dict) or not isinstance(response.get("model"), str):
        raise ValueError("missing response model")
    usage = response.get("usage", {})
    if usage.get("output_tokens") != 0 or isinstance(usage.get("output_tokens"), bool):
        raise ValueError("SystemOne output_tokens must be zero")
    if not isinstance(usage.get("input_tokens"), int) or isinstance(usage["input_tokens"], bool) or usage["input_tokens"] <= 0:
        raise ValueError("missing positive logical input token count")
    answers = response.get("answers")
    if not isinstance(answers, dict) or set(answers) != set(payload["questions"]):
        raise ValueError("missing, extra or renamed question IDs")
    for qid, question in payload["questions"].items():
        answer = answers[qid]
        kind = question["type"]
        if not isinstance(answer, dict) or answer.get("type") != kind:
            raise ValueError(f"{qid}: wrong answer type")
        if kind == "noul":
            if not finite_number(answer.get("noul")) or not 0 <= answer["noul"] <= 1:
                raise ValueError(f"{qid}: noul must be a probability, not a Boolean")
            continue
        keys = list(question["criteria"]) if kind == "choice" else [str(i) for i in range(len(question["criteria"]))]
        ps = check_distribution(answer.get("probabilities"), keys)
        first_max = max(range(len(ps)), key=ps.__getitem__)
        if kind == "choice":
            if answer.get("choice") != keys[first_max]:
                raise ValueError(f"{qid}: choice is not the first maximal option")
            expected_confidence = (max(ps) - 1 / len(ps)) / (1 - 1 / len(ps))
        else:
            score = sum(i * p for i, p in enumerate(ps))
            if not finite_number(answer.get("score")) or not math.isclose(answer["score"], score, abs_tol=1e-6):
                raise ValueError(f"{qid}: score is not the expected stage index")
            # A legend may be an ordered list or a map indexed by the stage keys.
            legend = answer.get("legend")
            if legend != question["criteria"] and legend != dict(zip(keys, question["criteria"])):
                raise ValueError(f"{qid}: score legend lost stage order or descriptions")
            uniform_spread = sum(abs(i - (len(ps) - 1) / 2) for i in range(len(ps))) / len(ps)
            expected_confidence = 1 - sum(p * abs(i - first_max) for i, p in enumerate(ps)) / uniform_spread
        expected_confidence = min(1.0, max(0.0, expected_confidence))
        if not finite_number(answer.get("confidence")) or not math.isclose(answer["confidence"], expected_confidence, abs_tol=1e-6):
            raise ValueError(f"{qid}: wrong confidence formula")


def payload_for(model, repeat=1):
    return {
        "model": model,
        "diagnostics": True,
        "state": "My subscription was charged twice. Please refund the duplicate charge. " * repeat,
        "questions": {
            "department": {"type": "choice", "instructions": "Which team should handle this request?", "criteria": {
                "billing": "Charges, invoices and refunds", "shipping": "Parcel delivery and tracking",
                "technical": "Software failures and login problems"}},
            "refund_requested": {"type": "noul", "instructions": "Does the customer explicitly request a refund?"},
            "urgency": {"type": "score", "instructions": "How urgent is the request?", "criteria": [
                "can wait", "this week", "today", "right now"]},
        },
    }


class Client:
    def __init__(self, base_url, key, timeout):
        self.base_url = base_url.rstrip("/")
        self.key = key
        self.timeout = timeout

    def request(self, path, payload=None, stream=False):
        headers = {"Content-Type": "application/json"}
        if self.key:
            headers["Authorization"] = "Bearer " + self.key
        body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode() if payload is not None else None
        req = urllib.request.Request(self.base_url + path, data=body, headers=headers)
        started = time.perf_counter()
        # A fresh opener/connection per call also exercises independent HTTP handlers.
        with urllib.request.build_opener(NoRedirect()).open(req, timeout=self.timeout) as reply:
            if stream:
                chunks, done = [], False
                for raw in reply:
                    if not raw.startswith(b"data: "):
                        continue
                    text = raw[6:].strip()
                    if text == b"[DONE]":
                        done = True
                        break
                    chunks.append(json.loads(text))
                if not done or not chunks or any("error" in chunk for chunk in chunks):
                    raise ValueError("chat stream did not finish normally")
                result = {"chunks": len(chunks), "done": done}
            else:
                raw = reply.read()
                try:
                    result = json.loads(raw)
                except (ValueError, UnicodeDecodeError):
                    if path != "/health":
                        raise
                    # llama-swap's own health response is plain "OK"; Strata's is JSON.
                    result = {"http_status": reply.status, "body": raw.decode("utf-8", errors="replace")}
        return result, (time.perf_counter() - started) * 1000


def process_observation(pid):
    if pid is None:
        return None
    # lstart detects a reused PID; RSS is an observation, not a weight-allocation proof.
    try:
        result = subprocess.run(["ps", "-p", str(pid), "-o", "lstart=", "-o", "rss="],
                                check=True, capture_output=True, text=True, timeout=5)
        fields = result.stdout.split()
        if len(fields) < 6:
            raise ValueError("process not found")
        return {"pid": pid, "started": " ".join(fields[:-1]), "rss_kib": int(fields[-1])}
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        return {"pid": pid, "error": str(exc)}


def file_identity(path):
    if not path:
        return None
    item = Path(path)
    digest = hashlib.sha256()
    with item.open("rb") as source:
        for block in iter(lambda: source.read(8 << 20), b""):
            digest.update(block)
    return {"filename": item.name, "bytes": item.stat().st_size, "sha256": digest.hexdigest()}


def report_value(value):
    # Keep an invalid model/server number as evidence without writing invalid JSON.
    if isinstance(value, float) and not math.isfinite(value):
        return {"invalid_number": str(value)}
    if isinstance(value, dict):
        return {key: report_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [report_value(item) for item in value]
    return value


def percentile(values, proportion):
    xs = sorted(values)
    position = (len(xs) - 1) * proportion
    left = int(position)
    return xs[left] + (xs[min(left + 1, len(xs) - 1)] - xs[left]) * (position - left)


def drift(a, b):
    deltas = []
    for qid, answer in a["answers"].items():
        other = b["answers"][qid]
        if answer["type"] == "noul":
            deltas.append(abs(answer["noul"] - other["noul"]))
        else:
            deltas.extend(abs(value - other["probabilities"][key]) for key, value in answer["probabilities"].items())
    return max(deltas, default=0.0)


def metrics(response):
    result = {}
    usage = response.get("usage", {})
    if isinstance(usage, dict):
        result["input_tokens"] = usage.get("input_tokens")
    diagnostics = response.get("diagnostics", {})
    if not isinstance(diagnostics, dict):
        return result
    result["service_total_ms"] = diagnostics.get("total_ms")
    questions = diagnostics.get("questions", {})
    if not isinstance(questions, dict) or not questions:
        return result
    for field in ("computed_input_tokens", "reused_input_tokens", "queue_ms", "prefill_ms", "readout_ms"):
        values = [item.get(field) if isinstance(item, dict) else None for item in questions.values()]
        result[field] = sum(values) if all(finite_number(value) and value >= 0 for value in values) else None
    return result


def summarize(observations):
    summaries = {}
    for scenario in sorted({item["scenario"] for item in observations}):
        values = [item["elapsed_ms"] for item in observations if item["scenario"] == scenario and "elapsed_ms" in item]
        if values:
            summaries[scenario] = {"samples": len(values), "total_ms_p50": percentile(values, .5), "total_ms_p95": percentile(values, .95)}
        for field in ("input_tokens", "computed_input_tokens", "reused_input_tokens", "queue_ms", "prefill_ms", "readout_ms", "service_total_ms"):
            samples = [item.get("metrics", {}).get(field) for item in observations if item["scenario"] == scenario]
            samples = [value for value in samples if finite_number(value)]
            if samples:
                summaries.setdefault(scenario, {})[field] = {"samples": len(samples), "p50": percentile(samples, .5), "p95": percentile(samples, .95)}
    return summaries


def run_target(client, args, target=None, check_slash=True):
    target = target if target is not None else {}
    target.update(target=client.base_url, observations=[])
    target["trailing_slash_checked"] = check_slash
    if not check_slash:
        target["skipped_checks"] = ["router trailing slash: llama-swap documents/registers the canonical /v1/systemone route"]
    observations = target["observations"]

    def record(scenario, path, payload, stream=False):
        try:
            response, elapsed = client.request(path, payload, stream)
        except (OSError, ValueError, urllib.error.URLError) as exc:
            observations.append({"scenario": scenario, "error": f"{type(exc).__name__}: {exc}"})
            raise
        observation = {"scenario": scenario, "elapsed_ms": elapsed, "response": response}
        if path.startswith("/v1/systemone"):
            observation["metrics"] = metrics(response)
        observations.append(observation)
        if path.startswith("/v1/systemone"):
            check_decision(response, payload)
        elif not stream:
            choices = response.get("choices", [])
            if not choices or not isinstance(choices[0].get("message"), dict):
                raise ValueError("chat has no message")
        return response

    short = payload_for(args.model)
    chat = {"model": args.model, "messages": [{"role": "user", "content": "Reply with OK only."}],
            "reasoning_effort": "none", "max_tokens": 128, "stream": False}
    before_health, _ = client.request("/health")
    target["health_before"] = before_health
    before_pid = process_observation(args.engine_pid)
    target["process_before"] = before_pid
    record("chat_before", "/v1/chat/completions", chat)
    baseline = record("short_first", "/v1/systemone", short)
    record("chat_between", "/v1/chat/completions", chat)
    if check_slash:
        slash = record("short_slash", "/v1/systemone/", short)
        if drift(baseline, slash) > args.tolerance:
            raise ValueError("slash spelling changed probabilities beyond tolerance")
    max_drift = 0.0
    for _ in range(args.repeats):
        result = record("short_repeat", "/v1/systemone", short)
        max_drift = max(max_drift, drift(baseline, result))
    if max_drift > args.tolerance:
        raise ValueError(f"repeated short prompt drift {max_drift:g} exceeds tolerance {args.tolerance:g}")
    long = payload_for(args.model, args.long_repeat)
    long_baseline = record("long_first", "/v1/systemone", long)
    long_drift = 0.0
    for _ in range(args.repeats):
        result = record("long_repeat", "/v1/systemone", long)
        long_drift = max(long_drift, drift(long_baseline, result))
    if long_drift > args.tolerance:
        raise ValueError(f"repeated long prompt drift {long_drift:g} exceeds tolerance {args.tolerance:g}")
    permutation = copy.deepcopy(short)
    permutation["questions"]["department"]["criteria"] = dict(reversed(list(short["questions"]["department"]["criteria"].items())))
    reordered = record("choice_reordered", "/v1/systemone", permutation)
    # Different label assignments can change the distribution: report, do not assert equality.
    option_order_drift = drift(baseline, reordered)
    for _ in range(args.repeats):
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            chat_future = pool.submit(client.request, "/v1/chat/completions", chat)
            decision_future = pool.submit(client.request, "/v1/systemone", short)
            chat_result, chat_ms = chat_future.result()
            result, elapsed = decision_future.result()
        if not chat_result.get("choices"):
            raise ValueError("concurrent chat has no choices")
        check_decision(result, short)
        observations.extend([
            {"scenario": "concurrent_chat", "elapsed_ms": chat_ms, "response": chat_result},
            {"scenario": "concurrent_decision", "elapsed_ms": elapsed, "response": result, "metrics": metrics(result)},
        ])
        if drift(baseline, result) > args.tolerance:
            raise ValueError("concurrent decision drift exceeds tolerance")
    record("chat_stream_after", "/v1/chat/completions", {**chat, "stream": True}, stream=True)
    after_health, _ = client.request("/health")
    after_pid = process_observation(args.engine_pid)
    if before_pid and (before_pid.get("error") or after_pid.get("error") or before_pid["started"] != after_pid["started"]):
        raise ValueError("supplied engine PID disappeared or was reused")
    target.update({
        "target": client.base_url, "health_before": before_health, "health_after": after_health,
        "process_before": before_pid, "process_after": after_pid,
        "max_repeat_probability_drift": max_drift, "max_long_repeat_probability_drift": long_drift,
        "option_order_probability_drift": option_order_drift,
        "option_order_choices": [baseline["answers"]["department"]["choice"], reordered["answers"]["department"]["choice"]],
        "summary": summarize(observations), "observations": observations,
        "unavailable_measurements": ["GPU VRAM/temporary-cache allocation", "loader count and backbone object identity",
                                     "per-request sampler/drafter/accepted-token counters"] +
            [field for field in ("computed_input_tokens", "reused_input_tokens", "queue_ms", "prefill_ms", "readout_ms")
             if not any(finite_number(item.get("metrics", {}).get(field)) for item in observations)],
    })
    return target


def self_test():
    payload = payload_for("inkling-2-mini")
    response = {"model": "inkling-2-mini", "usage": {"input_tokens": 10, "output_tokens": 0}, "answers": {
        "department": {"type": "choice", "choice": "billing", "probabilities": {"billing": .7, "shipping": .2, "technical": .1}, "confidence": .55},
        "refund_requested": {"type": "noul", "noul": .8},
        "urgency": {"type": "score", "score": 1.7, "legend": payload["questions"]["urgency"]["criteria"],
                    "probabilities": {"0": .1, "1": .2, "2": .6, "3": .1}, "confidence": .5},
    }}
    check_decision(response, payload)
    assert percentile([10, 20, 30], .5) == 20
    assert percentile([10, 20, 30], .95) == 29
    assert drift(response, response) == 0
    for mutate in (
        lambda r: r["usage"].update(output_tokens=1),
        lambda r: r["answers"]["refund_requested"].update(noul=True),
        lambda r: r["answers"]["department"]["probabilities"].update(billing=float("nan")),
        lambda r: r["answers"]["urgency"].update(score=2),
        lambda r: r["answers"]["department"].update(confidence=.9),
    ):
        broken = copy.deepcopy(response)
        mutate(broken)
        try:
            check_decision(broken, payload)
        except ValueError:
            continue
        raise AssertionError("validator accepted an invalid response")
    print("SystemOne smoke validator: passed (no model or HTTP inference performed)")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-url", default="http://127.0.0.1:8080", help="server root, without /v1")
    ap.add_argument("--router-url", help="optional llama-swap root; repeat canonical-route tests through it")
    ap.add_argument("--model", default="inkling-2-mini")
    ap.add_argument("--api-key-env", default="STRATA_API_KEY", help="read key from this environment variable; never save it")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--long-repeat", type=int, default=64, help="repeat the evidence string this many times; context errors are failures")
    ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument("--tolerance", type=float, default=1e-3)
    ap.add_argument("--engine-pid", type=int, help="optional existing strata-inkling PID on this machine (POSIX ps)")
    ap.add_argument("--model-file", help="optional existing GGUF; stream its SHA-256 once, without loading model weights")
    ap.add_argument("--output", type=Path, default=Path("systemone-results.json"))
    ap.add_argument("--self-test", action="store_true", help="test the response validator without network or a model")
    args = ap.parse_args(argv)
    if args.self_test:
        self_test()
        return 0
    if args.repeats < 2 or args.long_repeat < 2 or not math.isfinite(args.timeout) or args.timeout <= 0:
        ap.error("repeats/long-repeat must be >=2 and timeout must be positive and finite")
    if not math.isfinite(args.tolerance) or args.tolerance < 0:
        ap.error("tolerance must be finite and nonnegative")
    report = {"schema_version": 1, "platform": platform.platform(), "python": platform.python_version(),
              "model": args.model, "tolerance": args.tolerance, "targets": [], "passed": False,
              "evidence_limit": "HTTP counters and a stable PID do not prove zero sampling or one weight allocation. Pair this report with engine tests/instrumentation."}
    try:
        report["model_file"] = file_identity(args.model_file)
        for index, url in enumerate([args.base_url, *([args.router_url] if args.router_url else [])]):
            target = {}
            report["targets"].append(target)
            run_target(Client(url, os.environ.get(args.api_key_env, ""), args.timeout), args, target, check_slash=index == 0)
        report["passed"] = True
    except (OSError, ValueError, KeyError, TypeError, urllib.error.URLError) as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        for target in report["targets"]:
            target["summary"] = summarize(target.get("observations", []))
    args.output.write_text(json.dumps(report_value(report), ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    print(f"{'PASS' if report['passed'] else 'FAIL'}: {args.output}")
    if not report["passed"]:
        print(report["error"], file=sys.stderr)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
