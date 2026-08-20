"""Async token-bucket rate limiter with FIFO fairness."""

from __future__ import annotations

import asyncio
import collections
from typing import Optional


class RateLimiter:
    """A token-bucket rate limiter with strict FIFO fairness.

    Parameters
    ----------
    rate : float
        Tokens refilled per second.
    burst : int
        Maximum bucket capacity (also the initial token count).
    """

    def __init__(self, rate: float, burst: int) -> None:
        if rate < 0:
            raise ValueError("rate must be non-negative")
        if burst < 0:
            raise ValueError("burst must be non-negative")
        self._rate: float = rate
        self._burst: int = burst
        self._tokens: float = float(burst)
        self._last_refill: Optional[float] = None
        self._queue: collections.deque[tuple[int, asyncio.Future[None]]] = collections.deque()
        self._dispatching: bool = False

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _refill(self) -> None:
        """Accumulate tokens based on elapsed wall-clock time (capped at burst)."""
        loop = asyncio.get_running_loop()
        now = loop.time()
        if self._last_refill is None:
            self._last_refill = now
        elapsed = now - self._last_refill
        if elapsed > 0:
            self._tokens = min(float(self._burst), self._tokens + elapsed * self._rate)
            self._last_refill = now

    async def _dispatch(self) -> None:
        """Serve queued waiters strictly in FIFO order until the queue is empty."""
        try:
            while self._queue:
                tokens_needed, fut = self._queue[0]

                # Skip waiters that were already cancelled or resolved.
                if fut.done():
                    self._queue.popleft()
                    continue

                # Refresh the bucket before checking.
                self._refill()

                if self._tokens >= tokens_needed:
                    self._tokens -= tokens_needed
                    self._queue.popleft()
                    if not fut.done():
                        fut.set_result(None)
                    continue

                # Not enough tokens yet – sleep exactly long enough for the
                # deficit to accumulate (no polling).
                if self._rate <= 0:
                    # Tokens will never accumulate; block until cancelled.
                    await asyncio.Event().wait()
                    continue

                deficit = tokens_needed - self._tokens
                wait_time: float = deficit / self._rate
                await asyncio.sleep(wait_time)
        finally:
            self._dispatching = False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def acquire(self, tokens: int = 1) -> None:
        """Wait until *tokens* are available, then consume them.

        Raises
        ------
        ValueError
            If *tokens* exceeds the burst capacity.
        """
        if tokens > self._burst:
            raise ValueError(
                f"requested tokens ({tokens}) exceed burst capacity ({self._burst})"
            )
        if tokens <= 0:
            return

        self._refill()

        # Fast path: nobody is waiting and we have enough tokens right now.
        if not self._queue and self._tokens >= tokens:
            self._tokens -= tokens
            return

        # Slow path: join (or stay in) the FIFO queue.
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[None] = loop.create_future()
        self._queue.append((tokens, fut))

        # Ensure a dispatcher task is running.
        if not self._dispatching:
            self._dispatching = True
            asyncio.ensure_future(self._dispatch())

        try:
            await fut
        except asyncio.CancelledError:
            # Cancellation-safe: mark the future so the dispatcher skips it.
            if not fut.done():
                fut.cancel()
            raise
