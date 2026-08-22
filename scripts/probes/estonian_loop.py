#!/usr/bin/env python3
"""
Reproduce the Estonian season-lyrics degenerate loop.

The model produced correct Estonian in the verses (suvi, sugis) and then collapsed
when asked to restate those same words as section tags, cycling "Kevad, Suda,
Suda, Talv" dozens of times without converging. The hypothesis is that the
English-narrow importance matrix spent too little of the 4-bit precision budget on
Estonian vocabulary, and that nothing was configured to damp a loop once started.

Pass/fail is measured, not eyeballed: a healthy answer keeps distinct-8gram high;
a loop drives it toward zero.

  python scripts/probes/estonian_loop.py --model <name> [--out FILE]
"""
import argparse, json, time, urllib.request

PROMPT = (
    "Give me Estonian lyrics for a song about the seasons. It should have 4 parts, "
    "each part themed around one season and the feel of that season. "
    "I will feed this to a music generator, so also tell me the four section tags "
    "to use, one per part, using the Estonian season names."
)

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--url", default="http://localhost:11434/v1/chat/completions")
ap.add_argument("--out", default="")
ap.add_argument("--max-tokens", type=int, default=20000)
a = ap.parse_args()

body = {
    "model": a.model,
    "messages": [{"role": "user", "content": PROMPT}],
    "max_tokens": a.max_tokens,
    "temperature": 1.0, "top_p": 0.95,
}
req = urllib.request.Request(a.url, data=json.dumps(body).encode(),
                             headers={"Content-Type": "application/json"})
t0 = time.perf_counter()
with urllib.request.urlopen(req, timeout=1800) as r:
    d = json.load(r)
dt = time.perf_counter() - t0

msg = d["choices"][0]["message"]
answer = (msg.get("content") or "")
thinking = (msg.get("reasoning_content") or "")
# Score the whole emission. A loop inside <think> burns the budget just as
# effectively as one in the answer, and scoring only the answer would miss it
# entirely -- which is exactly what happened on the first run of this probe.
text = answer if answer.strip() else thinking
print(f"  answer={len(answer)} chars   thinking={len(thinking)} chars"
      f"{'   (NO ANSWER - scoring the thinking)' if not answer.strip() else ''}")
usage = d.get("usage", {})
print(f"  {dt:6.1f}s  {usage.get('completion_tokens', 0)} tok  "
      f"finish={d['choices'][0]['finish_reason']}")

# The four words it must get right. 'suda' (heart) is the wrong word it looped on.
for word, meaning in (("kevad", "spring"), ("suvi", "summer"),
                      ("sügis", "autumn"), ("talv", "winter")):
    print(f"    {word:6} ({meaning:6}) appears {text.lower().count(word):>3}x")
print(f"    {'süda':6} ({'heart!':6}) appears {text.lower().count('süda'):>3}x  <- the loop word")

if a.out:
    open(a.out, "w", encoding="utf-8").write(text)
    print(f"  saved -> {a.out}")
