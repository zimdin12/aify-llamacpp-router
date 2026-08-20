# Code-quality A/B tasks

Same prompt to every model. Scored by a hidden test suite the model never sees,
so this is not my impression of the code.

## Task 1 — semver range matcher

Write `satisfies(version: str, range_spec: str) -> bool` in pure Python (stdlib only).

Support these range syntaxes, combined with spaces meaning AND and `||` meaning OR:
- exact: `1.2.3`
- comparators: `>1.2.3`, `>=1.2.3`, `<1.2.3`, `<=1.2.3`, `=1.2.3`
- caret `^1.2.3` — compatible within the same leftmost non-zero component:
  `^1.2.3` := >=1.2.3 <2.0.0 ; `^0.2.3` := >=0.2.3 <0.3.0 ; `^0.0.3` := >=0.0.3 <0.0.4
- tilde `~1.2.3` := >=1.2.3 <1.3.0 ; `~1.2` := >=1.2.0 <1.3.0 ; `~1` := >=1.0.0 <2.0.0
- wildcards: `1.2.x`, `1.x`, `*` (any)
- hyphen ranges: `1.2.3 - 2.3.4` inclusive

Versions are `MAJOR.MINOR.PATCH` with an optional `-prerelease` (dot-separated
identifiers). Precedence follows semver 2.0.0: numeric identifiers compare
numerically, alphanumeric lexically, numeric < alphanumeric, and a version WITH a
prerelease is LOWER than the same version without one.

Critical rule: a prerelease version only satisfies a range if the range itself
contains a comparator with the same MAJOR.MINOR.PATCH and a prerelease.
So `1.2.3-alpha` does NOT satisfy `>=1.0.0`, but does satisfy `>=1.2.3-alpha`.

Return False for malformed input rather than raising.

## Task 2 — async token-bucket rate limiter

Write `class RateLimiter` in pure Python (asyncio, stdlib only).

    RateLimiter(rate: float, burst: int)   # rate = tokens refilled per second
    async def acquire(self, tokens: int = 1) -> None

Requirements:
- Token bucket: starts full at `burst`, refills continuously at `rate`, caps at `burst`.
- `acquire` waits until enough tokens exist, then consumes them.
- **FIFO fairness**: waiters are served strictly in arrival order. A later small
  request must NOT overtake an earlier large one.
- **Cancellation-safe**: if a waiting `acquire` is cancelled, it consumes nothing and
  does not deadlock the remaining waiters.
- `acquire(tokens)` where `tokens > burst` raises `ValueError` immediately.
- Must be safe under many concurrent callers on one event loop.
- No busy-wait polling loops.

## Task 3 — merge overlapping meeting windows with priorities

Write `merge(intervals: list[tuple[int, int, int]]) -> list[tuple[int, int, int]]`
where each tuple is `(start, end, priority)`, half-open `[start, end)`.

Higher priority wins where intervals overlap. When a lower-priority interval is
partly covered by a higher-priority one it is trimmed; if fully covered it
disappears; if split down the middle it becomes two pieces.

Output: non-overlapping intervals sorted by start, with adjacent pieces of the SAME
priority merged into one. Ties (equal priority overlapping) merge together.
Empty or zero-length intervals (`start >= end`) are dropped.
