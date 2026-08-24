#!/usr/bin/env python3
"""
Benchmark the three things an agent workload actually pays for.

Decode tok/s is the number everyone quotes and the least relevant one here: an
agent spends most of its wall clock ingesting a long, mostly-unchanged prompt.
So this measures:

  1. COLD PREFILL  -- a prompt the server has never seen. Governs how long the
     first turn of a session takes. This is what --batch-size affects.
  2. CACHED TURN   -- the same prefix again with a new tail. The common case.
  3. EDITED-MIDDLE -- same prefix, a changed chunk in the MIDDLE, same tail.
     This is what an agent does when a tool result lands, and it is the case
     plain prefix caching cannot help with. --cache-reuse targets exactly this.

Every arm uses its own unique filler so no arm can inherit another's cache; the
one exception is the cached/edited arms, which are supposed to hit.

  python scripts/bench_server.py --label "baseline" [--ctx-tokens 40000]
"""
import argparse, json, random, string, time, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="qwen3.8-27b-rvn")
ap.add_argument("--url", default="http://localhost:11434/v1/chat/completions")
ap.add_argument("--label", required=True)
ap.add_argument("--ctx-tokens", type=int, default=40000)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()

rnd = random.Random(a.seed if a.seed else int(time.time()))

def filler(approx_tokens, tag):
    """Unique, incompressible-ish prose. ~4 chars/token."""
    words = []
    for i in range(approx_tokens):
        w = "".join(rnd.choice(string.ascii_lowercase) for _ in range(rnd.randint(3, 8)))
        words.append(w)
        if i % 12 == 11:
            words.append(f"[{tag}-{i}]")
    return " ".join(words)

def ask(content, max_tokens=32):
    body = {"model": a.model, "messages": [{"role": "user", "content": content}],
            "max_tokens": max_tokens, "temperature": 0.1, "reasoning_effort": "low"}
    req = urllib.request.Request(a.url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=1800) as r:
        d = json.load(r)
    dt = time.perf_counter() - t0
    u = d.get("usage", {})
    cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    return dt, u.get("prompt_tokens", 0), cached

TAIL = "\n\nReply with the single word OK."
n = a.ctx_tokens

head = filler(int(n * 0.45), "head")
midA = filler(int(n * 0.10), "midA")
midB = filler(int(n * 0.10), "midB")
tail = filler(int(n * 0.45), "tail")

print(f"### {a.label}")
cold_dt, cold_tok, cold_cached = ask(head + " " + midA + " " + tail + TAIL)
print(f"  cold prefill : {cold_dt:7.2f}s  {cold_tok:>7} tok  cached={cold_cached:>7}"
      f"  -> {cold_tok/cold_dt:8.0f} tok/s ingest")

warm_dt, warm_tok, warm_cached = ask(head + " " + midA + " " + tail + TAIL + " Again.")
print(f"  cached turn  : {warm_dt:7.2f}s  {warm_tok:>7} tok  cached={warm_cached:>7}")

edit_dt, edit_tok, edit_cached = ask(head + " " + midB + " " + tail + TAIL)
print(f"  edited middle: {edit_dt:7.2f}s  {edit_tok:>7} tok  cached={edit_cached:>7}")
print(f"  RESULT {a.label}: cold {cold_dt:.2f}s | cached {warm_dt:.2f}s | edited {edit_dt:.2f}s")
