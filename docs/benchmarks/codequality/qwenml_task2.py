import asyncio
import time
from collections import deque
from typing import Optional


class _Waiter:
    __slots__ = ("tokens", "future", "cancelled", "wake_event")

    def __init__(self, tokens: int, future: asyncio.Future):
        self.tokens = tokens
        self.future = future
        self.cancelled = False
        self.wake_event: Optional[asyncio.Event] = None


class RateLimiter:
    """Async token-bucket rate limiter with FIFO fairness and cancellation safety."""

    def __init__(self, rate: float, burst: int):
        if rate < 0:
            raise ValueError(f"rate must be non-negative, got {rate}")
        if burst < 0:
            raise ValueError(f"burst must be non-negative, got {burst}")
        self._rate = rate
        self._burst = burst
        self._tokens = float(burst)
        self._last_refill = time.monotonic()
        self._queue: deque = deque()
        self._processing = False

    def _refill(self) -> None:
        """Refill tokens based on elapsed time since last refill."""
        now = time.monotonic()
        elapsed = now - self._last_refill
        if elapsed > 0:
            self._tokens = min(float(self._burst), self._tokens + elapsed * self._rate)
            self._last_refill = now

    async def acquire(self, tokens: int = 1) -> None:
        """Wait until *tokens* are available, then consume them.

        Raises ValueError immediately if tokens > burst.
        Cancellation-safe: a cancelled call consumes nothing.
        """
        if tokens > self._burst:
            raise ValueError(
                f"Requested {tokens} tokens but burst is only {self._burst}"
            )
        if tokens <= 0:
            return

        loop = asyncio.get_running_loop()
        fut: asyncio.Future = loop.create_future()
        waiter = _Waiter(tokens, fut)
        self._queue.append(waiter)

        if not self._processing:
            self._processing = True
            asyncio.ensure_future(self._process())

        try:
            await fut
        except asyncio.CancelledError:
            waiter.cancelled = True
            if waiter.wake_event is not None:
                waiter.wake_event.set()
            raise

    async def _process(self) -> None:
        """Background loop that grants tokens to waiters in FIFO order."""
        try:
            while True:
                # Purge cancelled waiters from the front
                while self._queue and self._queue[0].cancelled:
                    self._queue.popleft()

                if not self._queue:
                    break

                waiter = self._queue[0]
                self._refill()

                if self._tokens >= waiter.tokens:
                    # Enough tokens available right now
                    self._tokens -= waiter.tokens
                    self._queue.popleft()
                    if not waiter.future.done():
                        waiter.future.set_result(None)
                else:
                    needed = waiter.tokens - self._tokens
                    if self._rate <= 0:
                        # Bucket will never refill; wait indefinitely
                        # until the waiter is cancelled.
                        wake_event = asyncio.Event()
                        waiter.wake_event = wake_event
                        await wake_event.wait()
                        if waiter.cancelled:
                            continue
                        # Should not reach here under normal operation,
                        # but handle gracefully: loop and re-evaluate.
                        continue
                    else:
                        delay = needed / self._rate
                        wake_event = asyncio.Event()
                        waiter.wake_event = wake_event
                        sleep_task = asyncio.ensure_future(asyncio.sleep(delay))
                        wake_task = asyncio.ensure_future(wake_event.wait())
                        try:
                            done, pending = await asyncio.wait(
                                {sleep_task, wake_task},
                                return_when=asyncio.FIRST_COMPLETED,
                            )
                        finally:
                            for t in pending:
                                t.cancel()
                            # Await cancelled tasks to suppress warnings
                            for t in pending:
                                try:
                                    await t
                                except (asyncio.CancelledError, Exception):
                                    pass
                        # After waking up, refill and check
                        self._refill()
                        if waiter.cancelled:
                            continue
                        if self._tokens >= waiter.tokens:
                            self._tokens -= waiter.tokens
                            self._queue.popleft()
                            if not waiter.future.done():
                                waiter.future.set_result(None)
                        else:
                            # Extremely unlikely (FP edge); loop to re-evaluate
                            continue
        finally:
            self._processing = False
