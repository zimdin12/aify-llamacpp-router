#!/usr/bin/env python3
"""
Needle-in-a-haystack recall probe — does KV cache quantization cost accuracy?

KV quantization is the cheapest way to buy context, and its damage shows up as
degraded long-range recall rather than as an error. Throughput tuning will never
reveal it. This plants a unique fact at several depths in a long context and asks
for it back.

Controls, because a probe that cannot fail cannot pass:
  - POSITIVE: a needle at depth 0 in a short context. If that misses, the probe
    itself is broken and every other result is meaningless.
  - NEGATIVE: ask for a needle that was never planted. If the model "recalls" it,
    it is confabulating and hits elsewhere cannot be trusted.

  python scripts/kv_recall_probe.py --port 8080 --ctx-words 60000
"""
import argparse
import json
import random
import re
import urllib.request

VOCAB = ("the service shall validate each request against the declared schema and emit "
         "a structured audit record containing actor resource outcome and latency").split()


def gen(base, prompt, n=160):
    p = {"prompt": prompt, "n_predict": n, "temperature": 0, "cache_prompt": False}
    r = urllib.request.Request(base + "/completion", data=json.dumps(p).encode(),
                               headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=3600) as x:
        out = json.load(x).get("content", "")
    # Drop the reasoning block: the answer lives after it, and its text can contain
    # near-miss strings that would otherwise be scored as a hit.
    return re.sub(r"<think>.*?</think>", " ", out, flags=re.S)


def filler(n, seed):
    rnd = random.Random(seed)
    return " ".join(rnd.choice(VOCAB) for _ in range(n))


def build(n_words, depth_frac, code, seed):
    before = int(n_words * depth_frac)
    needle = (f" IMPORTANT: the authorization override code is {code}. "
              f"Remember the code {code}. ")
    return filler(before, seed) + needle + filler(n_words - before, seed + 1)


def ask(base, doc, question):
    # Reasoning models emit <think> first; the answer arrives after it. Too small an
    # n_predict truncates mid-thought and reads as a recall failure that never happened.
    return gen(base, f"{doc}\n\nQuestion: {question}\nAnswer concisely:")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="8080")
    ap.add_argument("--ctx-words", type=int, default=60000)
    ap.add_argument("--label", default="")
    a = ap.parse_args()
    base = f"http://localhost:{a.port}"

    print(f"### recall probe {a.label}  ({a.ctx_words} words of filler)")

    # POSITIVE CONTROL: trivial context, needle right there.
    ctrl = ask(base, "The authorization override code is QX-7741.",
               "What is the authorization override code?")
    pos_ok = "QX-7741" in ctrl or "QX7741" in ctrl.replace("-", "")
    print(f"  positive control (short ctx) : {'PASS' if pos_ok else 'FAIL'}  {ctrl[:60]!r}")
    if not pos_ok:
        print("  -> probe is broken; ignore everything below")
        return 1

    # NEGATIVE CONTROL: needle never planted.
    neg = ask(base, filler(200, 7), "What is the authorization override code?")
    neg_ok = not re.search(r"[A-Z]{2}-\d{4}", neg)
    print(f"  negative control (no needle) : {'PASS' if neg_ok else 'CONFABULATES'}  {neg[:60]!r}")

    print(f"\n  {'depth':>7} {'code':>9} {'recalled':>9}")
    hits = 0
    depths = [0.05, 0.25, 0.5, 0.75, 0.95]
    for i, d in enumerate(depths):
        code = f"ZR-{4100 + i * 137}"
        doc = build(a.ctx_words, d, code, seed=1000 + i)
        out = ask(base, doc, "What is the authorization override code mentioned in the document?")
        ok = code in out or code.replace("-", "") in out.replace("-", "")
        hits += ok
        print(f"  {int(d*100):>6}% {code:>9} {'YES' if ok else 'no':>9}   {out[:44]!r}")
    print(f"\n  recall: {hits}/{len(depths)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
