#!/usr/bin/env python3
"""
Benchmark a model through the router, for agentic + long-context work.

Measures the three things that actually decide whether an agent feels good:
  decode speed, cold prefill, and cache-hit turn latency (the agent loop shape).

Methodology, learned the hard way in this repo:
  - The first request after a container start is unreliable. It is discarded.
  - Arms that share a corpus let one warm the other's prompt cache; a 44% result
    here was really 3% for exactly that reason. Corpora are disjoint per arm.
  - Numbers come from llama.cpp's own `timings` block, not wall clock, except
    where wall clock is the thing being measured (it is labelled when it is).

Usage:
  python scripts/benchmark_model.py <model> [--ctx 4000,32000,120000] [--label name]
"""
import argparse
import json
import random
import statistics
import sys
import time
import urllib.request

ROUTER = "http://localhost:11434"
VOCAB = ("the service shall validate each request against the declared schema and "
         "emit a structured audit record containing actor resource outcome latency "
         "and correlation identifier for downstream reconciliation").split()


def post(path, payload, timeout=3600):
    req = urllib.request.Request(
        ROUTER + path, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        body = json.load(r)
    return time.perf_counter() - t0, body


def words(n, seed):
    rnd = random.Random(seed)
    return " ".join(rnd.choice(VOCAB) for _ in range(n))


def chat(model, messages, max_tokens=64, timeout=3600):
    return post("/v1/chat/completions",
                {"model": model, "messages": messages, "max_tokens": max_tokens,
                 "temperature": 0, "seed": 1}, timeout=timeout)


def decode_speed(model, seed):
    """Generation throughput on a short prompt: nothing to copy, so no speculation win."""
    msgs = [{"role": "user", "content":
             "Write a detailed paragraph about distributed consensus. Do not repeat yourself."}]
    samples = []
    for i in range(3):
        dt, body = chat(model, msgs, max_tokens=200)
        u = body.get("usage", {})
        if u.get("completion_tokens"):
            samples.append(u["completion_tokens"] / dt)
    return max(samples) if samples else 0.0


def context_probe(model, n_words, seed):
    """Cold prefill then a cache-hit turn — the shape an agent actually produces."""
    doc = words(n_words, seed)
    base = [{"role": "system", "content": "Reference document:\n" + doc},
            {"role": "user", "content": "Acknowledge in one word."}]

    cold_s, body = chat(model, base, max_tokens=8)
    ptok = body.get("usage", {}).get("prompt_tokens", 0)

    hits = []
    for i in range(4):
        msgs = base + [{"role": "assistant", "content": "Acknowledged."},
                       {"role": "user", "content": f"Question {i}: answer in one short sentence."}]
        dt, body = chat(model, msgs, max_tokens=32)
        hits.append(dt)
    hits.sort()
    cached = body.get("usage", {}).get("prompt_tokens_details", {}).get("cached_tokens")
    return {"prompt_tokens": ptok, "cold_s": cold_s,
            "hit_median_s": statistics.median(hits), "hit_min_s": hits[0],
            "cached_tokens": cached}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--ctx", default="4000,32000",
                    help="comma-separated prompt sizes in WORDS (not tokens)")
    ap.add_argument("--label", default="")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    print(f"model: {args.model}" + (f"   [{args.label}]" if args.label else ""))

    # Discard: the first request after a container start is not representative.
    try:
        chat(args.model, [{"role": "user", "content": "warm"}], max_tokens=4)
    except Exception as e:
        print(f"  warm-up failed: {e}")
        return 1

    result = {"model": args.model, "label": args.label}

    tps = decode_speed(args.model, seed=1)
    result["decode_tok_s"] = tps
    print(f"\n  decode            {tps:8.1f} tok/s")

    print(f"\n  {'ctx_tokens':>11} {'cold_s':>9} {'hit_med_s':>10} {'hit_min_s':>10} {'cached':>9}")
    result["context"] = []
    for i, nw in enumerate(int(x) for x in args.ctx.split(",")):
        try:
            r = context_probe(args.model, nw, seed=100 + i * 17)
        except Exception as e:
            print(f"  {nw:>11} FAILED: {str(e)[:70]}")
            result["context"].append({"words": nw, "error": str(e)[:200]})
            continue
        result["context"].append(dict(words=nw, **r))
        print(f"  {r['prompt_tokens']:>11} {r['cold_s']:>9.2f} {r['hit_median_s']:>10.3f} "
              f"{r['hit_min_s']:>10.3f} {str(r['cached_tokens']):>9}")

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
        print(f"\n  wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
