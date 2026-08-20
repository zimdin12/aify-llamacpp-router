#!/usr/bin/env python3
"""
A/B the gigatoken pre-tokenization path on cache-hit turn latency.

Run each arm with a DIFFERENT --seed. Both arms sharing a corpus lets the second
one hit the first's prompt cache, which flatters whichever runs second.

  PRETOKENIZE=on  in .env, restart router:  python scripts/ab_pretokenize.py --label on  --seed 500
  PRETOKENIZE=off in .env, restart router:  python scripts/ab_pretokenize.py --label off --seed 900
"""
import argparse
import json
import random
import statistics
import time
import urllib.request

MODEL_DEFAULT = "qwen3.8-27b-rvn"
VOCAB = ("the service shall validate each request against the declared schema and emit "
         "a structured audit record containing actor resource outcome and latency").split()


def chat(model, msgs, mt=8):
    p = {"model": model, "messages": msgs, "max_tokens": mt, "temperature": 0}
    r = urllib.request.Request("http://localhost:11434/v1/chat/completions",
                               data=json.dumps(p).encode(),
                               headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(r, timeout=1800) as x:
        return time.perf_counter() - t0, json.load(x)


def words(n, seed):
    rnd = random.Random(seed)
    return " ".join(rnd.choice(VOCAB) for _ in range(n))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL_DEFAULT)
    ap.add_argument("--label", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--sizes", default="20000,60000,120000")
    a = ap.parse_args()

    print(f"### {a.label}  (corpus seed {a.seed})")
    print(f"  {'ctx_tok':>9} {'hit_median_s':>13} {'hit_min_s':>10}")
    for i, nw in enumerate(int(x) for x in a.sizes.split(",")):
        doc = words(nw, a.seed + i)
        base = [{"role": "system", "content": "Reference:\n" + doc},
                {"role": "user", "content": "Acknowledge."}]
        chat(a.model, base)                       # prime this arm's own prefix
        hits = []
        for q in range(4):
            msgs = base + [{"role": "assistant", "content": "Ack."},
                           {"role": "user", "content": f"Q{q}: one short sentence."}]
            dt, d = chat(a.model, msgs, 24)
            hits.append(dt)
        hits.sort()
        print(f"  {d['usage']['prompt_tokens']:>9} {statistics.median(hits):>13.3f} {hits[0]:>10.3f}")


if __name__ == "__main__":
    main()
