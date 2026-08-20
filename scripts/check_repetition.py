#!/usr/bin/env python3
"""
Detect degenerate repetition in model output.

Abliterated models are reported to loop in ways KL-divergence checks miss, and a
reasoning model that loops inside <think> burns the whole token budget without
ever answering. Both look like "slow" rather than "broken" from the outside.

  python scripts/check_repetition.py <file>
"""
import collections
import re
import sys


def ngrams(tokens, n):
    return [" ".join(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]


def main():
    text = open(sys.argv[1], encoding="utf-8", errors="replace").read()
    words = text.split()
    print(f"  chars {len(text)}   words {len(words)}")
    if len(words) < 50:
        print("  too short to judge")
        return

    # Distinct-n: how much of the output is novel. Healthy prose sits high;
    # a loop drags it toward zero.
    for n in (1, 4, 8):
        g = ngrams(words, n)
        if not g:
            continue
        ratio = len(set(g)) / len(g)
        verdict = "LOOPING" if ratio < 0.25 else ("repetitive" if ratio < 0.55 else "ok")
        print(f"  distinct-{n}gram: {ratio:6.3f}  {verdict}")

    # The single most repeated long phrase — a loop shows up here unmistakably.
    g8 = ngrams(words, 8)
    if g8:
        phrase, count = collections.Counter(g8).most_common(1)[0]
        print(f"  most repeated 8-gram: {count}x  {phrase[:70]!r}")

    # Repeated whole lines
    lines = [ln.strip() for ln in text.splitlines() if len(ln.strip()) > 20]
    if lines:
        line, lc = collections.Counter(lines).most_common(1)[0]
        print(f"  most repeated line  : {lc}x  {line[:70]!r}")

    # Did it ever emit code at all?
    fences = len(re.findall(r"```", text))
    print(f"  code fences: {fences}  ({'has a code block' if fences >= 2 else 'NO CODE BLOCK'})")


if __name__ == "__main__":
    main()
