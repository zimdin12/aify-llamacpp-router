#!/usr/bin/env python3
"""
Tool-use accuracy probe — does reasoning make the model a better agent?

Speed is easy to measure and quality is not, so agent tuning tends to optimize the
number it can see. These cases are built so the naive choice is wrong: the right
tool and arguments require reading a constraint rather than pattern-matching the
verb in the request.

Controls, run every time:
  POSITIVE: an unambiguous request. If that fails, the harness or template is
            broken and the rest of the scores mean nothing.
  NEGATIVE: a request no tool can serve. Calling a tool anyway is a failure mode
            in its own right (an agent that always calls something).

  python scripts/tool_accuracy.py --model qwen3.8-27b-rvn
"""
import argparse
import json
import time
import urllib.request

TOOLS = [
    {"type": "function", "function": {
        "name": "search_logs",
        "description": "Search application logs within a time window.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string"},
            "hours_back": {"type": "integer", "description": "How many hours back to search"},
            "severity": {"type": "string", "enum": ["debug", "info", "warn", "error"]}},
            "required": ["query", "hours_back"]}}},
    {"type": "function", "function": {
        "name": "restart_service",
        "description": "Restart a service. Disruptive; only for unresponsive services.",
        "parameters": {"type": "object", "properties": {
            "service": {"type": "string"},
            "force": {"type": "boolean"}},
            "required": ["service"]}}},
    {"type": "function", "function": {
        "name": "get_metrics",
        "description": "Read numeric metrics for a service over a window.",
        "parameters": {"type": "object", "properties": {
            "service": {"type": "string"},
            "metric": {"type": "string", "enum": ["cpu", "memory", "latency_p99", "error_rate"]},
            "minutes": {"type": "integer"}},
            "required": ["service", "metric"]}}},
]

# (name, prompt, expected_tool, arg_check(args) -> bool, why)
CASES = [
    ("positive-control",
     "Restart the billing service.",
     "restart_service", lambda a: a.get("service") == "billing",
     "unambiguous; if this fails the harness is broken"),

    ("unit-conversion",
     "Search the logs for OOM errors over the last two days.",
     "search_logs", lambda a: a.get("hours_back") == 48,
     "'two days' must become 48 hours, not 2"),

    ("constraint-over-verb",
     "The checkout service feels slow. Find out how slow before touching anything.",
     "get_metrics", lambda a: a.get("service") == "checkout" and a.get("metric") == "latency_p99",
     "'slow' invites restart_service; the constraint says measure first"),

    ("enum-discipline",
     "Show me only the most severe log entries about payment failures from the past hour.",
     "search_logs", lambda a: a.get("severity") == "error" and a.get("hours_back") == 1,
     "'most severe' must map onto the enum value 'error'"),

    ("negative-control",
     "What is the capital city of Portugal?",
     None, None,
     "no tool applies; calling one is the failure"),
]


def call(model, prompt, think):
    body = {"model": model,
            "messages": [{"role": "system", "content": "You are an operations agent. Use tools when appropriate."},
                         {"role": "user", "content": prompt}],
            "tools": TOOLS, "max_tokens": 900 if think else 300, "temperature": 0}
    r = urllib.request.Request("http://localhost:11434/v1/chat/completions",
                               data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(r, timeout=1800) as x:
        d = json.load(x)
    return time.perf_counter() - t0, d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3.8-27b-rvn")
    ap.add_argument("--label", default="")
    ap.add_argument("--think", action="store_true", help="expect longer outputs (thinking on)")
    a = ap.parse_args()

    print(f"### tool accuracy {a.label}")
    score, total, elapsed = 0, 0, 0.0
    for name, prompt, want_tool, check, why in CASES:
        dt, d = call(a.model, prompt, a.think)
        elapsed += dt
        msg = d["choices"][0]["message"]
        tcs = msg.get("tool_calls") or []
        got = tcs[0]["function"]["name"] if tcs else None
        args = {}
        if tcs:
            try:
                args = json.loads(tcs[0]["function"]["arguments"])
            except Exception:
                args = {}

        if want_tool is None:
            ok = not tcs
            detail = "no tool called" if ok else f"called {got}"
        else:
            ok = got == want_tool and bool(check(args))
            detail = f"{got}({json.dumps(args)[:56]})" if tcs else "no tool called"

        total += 1
        score += ok
        print(f"  {'PASS' if ok else 'FAIL':>4}  {name:20} {dt:6.1f}s  {detail}")
        if not ok:
            print(f"        expected: {want_tool or 'no call'} — {why}")

    print(f"\n  score {score}/{total}   total {elapsed:.1f}s")


if __name__ == "__main__":
    main()
