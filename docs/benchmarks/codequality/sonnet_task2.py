import asyncio
import time


class RateLimiter:
    """Async token-bucket rate limiter with strict FIFO fairness.

    Tokens refill continuously at `rate` tokens/second, capped at `burst`.
    `acquire(tokens)` waits until enough tokens are available and then
    consumes them. Waiters are served strictly in arrival order: a later,
    smaller request never overtakes an earlier, larger one, because each
    caller must wait for the request ahead of it to finish (successfully
    or via cancellation) before it even attempts to consume tokens.
    """

    def __init__(self, rate: float, burst: int):
        if rate <= 0:
            raise ValueError("rate must be positive")
        if burst <= 0:
            raise ValueError("burst must be positive")
        self._rate = float(rate)
        self._burst = burst
        self._tokens = float(burst)
        self._last_update = time.monotonic()
        # `_tail` is the future the *next* caller must wait on before it is
        # allowed to attempt token consumption. It forms a FIFO chain of
        # tickets: each acquire() creates its own ticket, hands the queue
        # off to it, waits for the previous ticket to finish, then does its
        # own work, and finally resolves its own ticket so the next waiter
        # (if any) can proceed. This serializes access without polling or
        # an explicit lock, and cancellation of any one waiter simply
        # resolves its ticket immediately, unblocking whoever is next.
        self._tail = None  # type: asyncio.Future | None

    def _refill(self) -> None:
        now = time.monotonic()
        elapsed = now - self._last_update
        if elapsed > 0:
            self._tokens = min(self._burst, self._tokens + elapsed * self._rate)
        self._last_update = now

    async def _wait_and_consume(self, tokens: int) -> None:
        self._refill()
        if self._tokens < tokens:
            deficit = tokens - self._tokens
            wait_time = deficit / self._rate
            await asyncio.sleep(wait_time)
            self._refill()
            if self._tokens < tokens:
                # Guard against floating point rounding leaving us a hair
                # short after sleeping the computed duration.
                self._tokens = float(tokens)
        self._tokens -= tokens
        if self._tokens < 0:
            self._tokens = 0.0

    async def acquire(self, tokens: int = 1) -> None:
        if tokens > self._burst or tokens < 1:
            raise ValueError(
                f"tokens ({tokens}) must be between 1 and burst ({self._burst})"
            )

        loop = asyncio.get_running_loop()
        my_ticket = loop.create_future()
        prior = self._tail
        self._tail = my_ticket
        try:
            if prior is not None:
                await prior
            await self._wait_and_consume(tokens)
        finally:
            my_ticket.set_result(None)
