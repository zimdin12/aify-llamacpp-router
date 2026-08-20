"""An asyncio token-bucket rate limiter with strict FIFO fairness.

The bucket holds at most ``burst`` tokens and refills continuously at ``rate``
tokens per second.  ``acquire`` hands tokens out in arrival order: a late
one-token request never overtakes an earlier request that is still waiting for
a larger amount.

There is no polling.  The head of the queue determines exactly how long the
bucket needs to accumulate its tokens, and a single ``call_later`` timer is
armed for that moment; it is re-armed only when the head changes.
"""

from __future__ import annotations

import asyncio
import math
from collections import deque
from time import monotonic
from typing import Deque, Optional

__all__ = ["RateLimiter"]

# Guards against a timer waking a few float-ulps early and re-arming itself.
_EPSILON = 1e-9


class _Waiter:
    """One queued ``acquire`` call."""

    __slots__ = ("tokens", "future")

    def __init__(self, tokens: int, future: "asyncio.Future[None]") -> None:
        self.tokens = tokens
        self.future = future


class RateLimiter:
    """Token bucket limiter for a single event loop.

    Args:
        rate: tokens replenished per second; must be positive and finite.
        burst: bucket capacity, and the largest amount a single ``acquire``
            may request.  The bucket starts full.
    """

    def __init__(self, rate: float, burst: int) -> None:
        rate = float(rate)
        if not math.isfinite(rate) or rate <= 0:
            raise ValueError("rate must be a positive, finite number")
        if burst < 0:
            raise ValueError("burst must be non-negative")

        self._rate = rate
        self._burst = float(burst)
        self._tokens = float(burst)
        self._updated = monotonic()
        self._waiters: Deque[_Waiter] = deque()
        self._timer: Optional[asyncio.TimerHandle] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None

    # -- public API --------------------------------------------------------

    @property
    def rate(self) -> float:
        return self._rate

    @property
    def burst(self) -> float:
        return self._burst

    async def acquire(self, tokens: int = 1) -> None:
        """Consume *tokens*, waiting until the bucket can pay for them.

        Raises:
            ValueError: if *tokens* is negative or larger than ``burst``.
        """
        if not isinstance(tokens, int):
            raise TypeError("tokens must be an int")
        if tokens < 0:
            raise ValueError("tokens must not be negative")
        if tokens > self._burst:
            raise ValueError(
                f"cannot acquire {tokens} tokens from a bucket of size "
                f"{self._burst:g}"
            )
        if tokens == 0:
            return

        loop = asyncio.get_running_loop()
        self._bind(loop)

        # Fast path only when nobody is queued, otherwise we would jump the
        # line and break FIFO fairness.
        if not self._waiters:
            self._refill()
            if self._tokens + _EPSILON >= tokens:
                self._tokens -= tokens
                return

        waiter = _Waiter(tokens, loop.create_future())
        self._waiters.append(waiter)
        self._rearm()
        try:
            await waiter.future
        except asyncio.CancelledError:
            self._withdraw(waiter)
            raise

    # -- internals ---------------------------------------------------------

    def _bind(self, loop: asyncio.AbstractEventLoop) -> None:
        """Pin the limiter to the loop it is first used on."""
        if self._loop is loop:
            return
        if self._waiters:
            raise RuntimeError(
                "RateLimiter is already in use on a different event loop"
            )
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        self._loop = loop

    def _refill(self) -> None:
        now = monotonic()
        elapsed = now - self._updated
        if elapsed > 0:
            self._tokens = min(self._burst, self._tokens + elapsed * self._rate)
            self._updated = now

    def _drain_queue(self) -> None:
        """Hand tokens to as many head-of-line waiters as the bucket allows."""
        self._refill()
        while self._waiters:
            waiter = self._waiters[0]
            if waiter.future.done():  # cancelled while queued
                self._waiters.popleft()
                continue
            if self._tokens + _EPSILON < waiter.tokens:
                break
            self._waiters.popleft()
            self._tokens = max(0.0, self._tokens - waiter.tokens)
            waiter.future.set_result(None)
        self._rearm()

    def _rearm(self) -> None:
        """Point the single timer at the moment the head becomes payable."""
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        if not self._waiters or self._loop is None:
            return
        self._refill()
        deficit = self._waiters[0].tokens - self._tokens
        delay = deficit / self._rate if deficit > 0 else 0.0
        self._timer = self._loop.call_later(max(delay, 0.0), self._on_timer)

    def _on_timer(self) -> None:
        self._timer = None
        self._drain_queue()

    def _withdraw(self, waiter: _Waiter) -> None:
        """Undo a cancelled ``acquire``: it must consume nothing, and must not
        strand the waiters behind it."""
        try:
            self._waiters.remove(waiter)
        except ValueError:
            pass

        future = waiter.future
        if not future.done():
            future.cancel()
        elif not future.cancelled() and future.exception() is None:
            # Tokens had already been granted but the awaiting task was
            # cancelled before it resumed; return them to the bucket.
            self._refill()
            self._tokens = min(self._burst, self._tokens + waiter.tokens)

        self._drain_queue()
