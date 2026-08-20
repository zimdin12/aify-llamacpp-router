# Code quality A/B — qwen3.8-27b-rvn vs Claude models

Date: 2026-08-20. Three tasks, one at a time, same prompt and system message for
every model. Scored by `run_tests.py`, a 128-case suite no model saw.

Reproduce: `python scripts/ask_model_code.py --task N --out docs/benchmarks/codequality/<prefix>_taskN.py`
then `python docs/benchmarks/codequality/run_tests.py <prefix>`.

## Scores

| model | task 1 (semver) | task 2 (async limiter) | task 3 (intervals) | total |
|---|---|---|---|---|
| Sonnet 5 | 51/51 | 6/6 | 71/71 | **128/128 (100%)** |
| Opus 5 | 51/51 | 6/6 | 71/71 | **128/128 (100%)** |
| qwen3.8-27b-rvn | 48/51 | 6/6 | 68/71 | **122/128 (95.3%)** |

qwen timings, medium reasoning effort: 307s / 17,254 tok, 433s / 8,732 tok,
138s / 2,009 tok. All `finish=stop`.

## What qwen got wrong

Six failures, three distinct causes. None is a repetition loop — checked with
`scripts/check_repetition.py`; distinct-8gram was 0.96–1.00 on all three answers.

**1. Dead branch (task 1, 2 failures).** Wildcard ranges `1.2.x` and `1.x` both
return False. The detection loop is self-defeating:

```python
if p.lower() in ('x', '') and p != '':   # p == 'x' matches here
    pass                                  # and does nothing
elif p.lower() == 'x':                    # unreachable
    has_wildcard = True
```

The first condition subsumes the second, so `has_wildcard` never becomes True and
the correct-looking expansion block below it is dead code. The condition is
incoherent on its own terms — membership in a tuple containing `''`, then
excluding `''`.

**2. Lenient validation (task 1, 1 failure).** `satisfies('1.2', '1.2')` returns
True. A two-component string is not a version; the spec said MAJOR.MINOR.PATCH.

**3. Missing contiguity check (task 3, 3 failures).** One term short:

```python
if result and result[-1][2] == best_priority:                          # merges across gaps
if result and result[-1][1] == left and result[-1][2] == best_priority:  # correct
```

It `continue`s past uncovered segments, then coalesces against `result[-1]`
anyway, bridging the gap it just skipped. `merge([(3,7,3),(11,12,3)])` returns
`[(3,12,3)]`.

## Reading

The sweep-over-breakpoints algorithm in task 3 is the right algorithm, well
chosen and cleanly written. Task 2 — async token bucket with FIFO fairness,
cancellation safety, and a ValueError on over-burst acquire — was perfect, and it
is the task with the most ways to deadlock.

So the weakness is not architecture or concurrency reasoning. It is edge-case
completeness: gaps, boundaries, malformed input, and branches that look handled
but are not. Every failure is a few characters from correct, and every one would
pass a skim review.

## Caveat

n=1 per model per task, at temperature 1.0. This measures a plausible draw, not a
distribution. Do not read 95.3% vs 100% as a precise gap.
