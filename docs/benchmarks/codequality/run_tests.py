#!/usr/bin/env python3
"""
Hidden test suite for the code-quality A/B. No model saw this.

Usage:  python run_tests.py <prefix>     e.g. opus | sonnet | qwen
Each task is scored independently so a failure in one cannot mask the others.
"""
import asyncio
import importlib.util
import random
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).parent


def load(prefix, task):
    p = HERE / f"{prefix}_task{task}.py"
    if not p.exists():
        return None, f"missing {p.name}"
    try:
        spec = importlib.util.spec_from_file_location(f"{prefix}_t{task}", p)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        return m, None
    except Exception as e:
        return None, f"import failed: {type(e).__name__}: {e}"


# ---------------------------------------------------------------- task 1
T1 = [
    ("1.2.3", "1.2.3", True), ("1.2.4", "1.2.3", False),
    ("1.2.4", ">1.2.3", True), ("1.2.3", ">1.2.3", False),
    ("1.2.3", ">=1.2.3", True), ("1.2.2", "<1.2.3", True), ("1.2.3", "<=1.2.3", True),
    ("1.2.3", "^1.2.3", True), ("1.9.9", "^1.2.3", True), ("2.0.0", "^1.2.3", False),
    ("1.2.2", "^1.2.3", False),
    ("0.2.3", "^0.2.3", True), ("0.2.9", "^0.2.3", True), ("0.3.0", "^0.2.3", False),
    ("0.0.3", "^0.0.3", True), ("0.0.4", "^0.0.3", False),
    ("1.2.3", "~1.2.3", True), ("1.2.9", "~1.2.3", True), ("1.3.0", "~1.2.3", False),
    ("1.2.0", "~1.2", True), ("1.3.0", "~1.2", False),
    ("1.0.0", "~1", True), ("1.9.9", "~1", True), ("2.0.0", "~1", False),
    ("1.2.9", "1.2.x", True), ("1.3.0", "1.2.x", False),
    ("1.9.9", "1.x", True), ("2.0.0", "1.x", False),
    ("5.5.5", "*", True),
    ("1.5.0", "1.2.3 - 2.3.4", True), ("2.3.4", "1.2.3 - 2.3.4", True),
    ("2.3.5", "1.2.3 - 2.3.4", False), ("1.2.2", "1.2.3 - 2.3.4", False),
    ("1.5.0", ">=1.0.0 <2.0.0", True), ("2.0.0", ">=1.0.0 <2.0.0", False),
    ("3.0.0", "^1.0.0 || ^3.0.0", True), ("2.0.0", "^1.0.0 || ^3.0.0", False),
    ("1.2.3-alpha", ">=1.0.0", False),
    ("1.2.3-alpha", ">=1.2.3-alpha", True),
    ("1.2.3-beta", ">=1.2.3-alpha", True),
    ("1.2.3", ">=1.2.3-alpha", True),
    ("1.2.4-alpha", ">=1.2.3-alpha", False),
    ("1.2.3-alpha.1", ">=1.2.3-alpha", True),
    ("1.2.3-alpha", "^1.2.3-alpha", True),
    ("1.2.3-alpha.1", ">1.2.3-alpha.beta", False),
    ("1.2.3-alpha.beta", ">1.2.3-alpha.1", True),
    ("1.2.3", ">1.2.3-alpha", True),
    ("not.a.version", "^1.0.0", False), ("1.2.3", "@@@", False),
    ("", "^1.0.0", False), ("1.2", "1.2", False),
]


def score_t1(m):
    ok = bad = 0
    fails = []
    for v, r, want in T1:
        try:
            got = m.satisfies(v, r)
        except Exception as e:
            got = f"RAISED {type(e).__name__}"
        if got == want:
            ok += 1
        else:
            bad += 1
            if len(fails) < 6:
                fails.append(f"satisfies({v!r},{r!r})={got} want {want}")
    return ok, ok + bad, fails


# ---------------------------------------------------------------- task 2
def score_t2(m):
    state = {"ok": 0, "bad": 0, "fails": []}

    def check(cond, msg):
        if cond:
            state["ok"] += 1
        else:
            state["bad"] += 1
            if len(state["fails"]) < 6:
                state["fails"].append(msg)

    async def scenarios():
        rl = m.RateLimiter(rate=1000, burst=5)
        t0 = time.perf_counter()
        for _ in range(5):
            await rl.acquire(1)
        check(time.perf_counter() - t0 < 0.25, "burst not immediately available")

        rl = m.RateLimiter(rate=20, burst=1)
        await rl.acquire(1)
        t0 = time.perf_counter()
        await rl.acquire(1)
        dt = time.perf_counter() - t0
        check(0.02 <= dt <= 0.40, f"refill timing off: {dt:.3f}s for 1 token at 20/s")

        rl = m.RateLimiter(rate=10, burst=5)
        try:
            await rl.acquire(6)
            check(False, "acquire(>burst) did not raise ValueError")
        except ValueError:
            check(True, "")
        except Exception as e:
            check(False, f"acquire(>burst) raised {type(e).__name__}, want ValueError")

        rl = m.RateLimiter(rate=50, burst=10)
        await rl.acquire(10)
        order = []

        async def w(name, n):
            await rl.acquire(n)
            order.append(name)

        tasks = [asyncio.create_task(w("big", 10))]
        await asyncio.sleep(0.05)
        tasks += [asyncio.create_task(w(f"small{i}", 1)) for i in range(3)]
        await asyncio.wait_for(asyncio.gather(*tasks), timeout=15)
        check(order and order[0] == "big", f"FIFO violated: order was {order}")

        rl = m.RateLimiter(rate=50, burst=5)
        await rl.acquire(5)
        victim = asyncio.create_task(rl.acquire(5))
        await asyncio.sleep(0.05)
        victim.cancel()
        try:
            await victim
        except asyncio.CancelledError:
            pass
        try:
            await asyncio.wait_for(rl.acquire(5), timeout=10)
            check(True, "")
        except asyncio.TimeoutError:
            check(False, "deadlock after a waiter was cancelled")

        rl = m.RateLimiter(rate=500, burst=20)
        try:
            await asyncio.wait_for(
                asyncio.gather(*[rl.acquire(1) for _ in range(60)]), timeout=15)
            check(True, "")
        except asyncio.TimeoutError:
            check(False, "60 concurrent acquires did not all complete")

    async def driver():
        await asyncio.wait_for(scenarios(), timeout=90)

    try:
        asyncio.run(driver())
    except Exception as e:
        state["bad"] += 1
        if len(state["fails"]) < 6:
            state["fails"].append(f"suite aborted: {type(e).__name__}: {e}")
    return state["ok"], state["ok"] + state["bad"], state["fails"]


# ---------------------------------------------------------------- task 3
def ref_merge(intervals):
    """Brute-force reference: highest priority per unit cell, then coalesce."""
    iv = [(s, e, p) for s, e, p in intervals if s < e]
    if not iv:
        return []
    lo = min(s for s, _, _ in iv)
    hi = max(e for _, e, _ in iv)
    cells = {}
    for x in range(lo, hi):
        best = None
        for s, e, p in iv:
            if s <= x < e and (best is None or p > best):
                best = p
        if best is not None:
            cells[x] = best
    out = []
    for x in range(lo, hi):
        if x not in cells:
            continue
        if out and out[-1][1] == x and out[-1][2] == cells[x]:
            out[-1] = (out[-1][0], x + 1, cells[x])
        else:
            out.append((x, x + 1, cells[x]))
    return [tuple(t) for t in out]


def score_t3(m):
    ok = bad = 0
    fails = []
    cases = [
        [], [(0, 0, 1)], [(5, 3, 1)],
        [(0, 10, 1)],
        [(0, 10, 1), (2, 5, 2)],
        [(0, 10, 2), (2, 5, 1)],
        [(0, 5, 1), (5, 10, 1)],
        [(0, 5, 1), (3, 10, 1)],
        [(0, 5, 1), (5, 10, 2)],
        [(0, 10, 1), (0, 10, 3)],
        [(0, 4, 1), (2, 6, 2), (5, 9, 3)],
    ]
    rnd = random.Random(20260820)
    for _ in range(60):
        cases.append([(rnd.randint(0, 14), rnd.randint(0, 14), rnd.randint(1, 3))
                      for _ in range(rnd.randint(1, 5))])
    for c in cases:
        want = ref_merge(c)
        try:
            got = [tuple(t) for t in m.merge([tuple(t) for t in c])]
        except Exception as e:
            got = f"RAISED {type(e).__name__}: {e}"
        if got == want:
            ok += 1
        else:
            bad += 1
            if len(fails) < 6:
                fails.append(f"merge({c}) = {got}  want {want}")
    return ok, ok + bad, fails


# ---------------------------------------------------------------- main
def main():
    prefix = sys.argv[1]
    print(f"=== {prefix} ===")
    total_ok = total_n = 0
    for task, scorer in ((1, score_t1), (2, score_t2), (3, score_t3)):
        m, err = load(prefix, task)
        if err:
            print(f"  task{task}: {err}")
            continue
        try:
            ok, n, fails = scorer(m)
        except Exception:
            print(f"  task{task}: scorer crashed")
            print(traceback.format_exc(limit=2))
            continue
        total_ok += ok
        total_n += n
        pct = 100.0 * ok / n if n else 0.0
        print(f"  task{task}: {ok:>3}/{n:<3} ({pct:5.1f}%)")
        for f in fails:
            print(f"          - {f}")
    if total_n:
        print(f"  TOTAL : {total_ok}/{total_n} ({100.0 * total_ok / total_n:.1f}%)")


if __name__ == "__main__":
    main()
