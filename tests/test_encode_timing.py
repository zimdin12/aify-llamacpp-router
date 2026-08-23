"""
The tokenization timer exists because a percentage could not answer the question.

The A/B harness only ever timed whole HTTP requests, so the tokenization term was
never isolated and the result was quoted as "7-13% faster" -- a figure that
silently encoded the harness's 24-token generation length rather than any property
of the optimisation. An absolute duration recorded beside the token count cannot be
distorted that way.

What these prove: the timer records something, and it MOVES with input size. The
second is the one that matters. A precise instrument wired to nothing reports
stable, plausible numbers forever, and stability reads as reliability.
"""
import asyncio
import time

import pytest

from service.tokenization import TokenizerRegistry


class StubTokenizer:
    """Costs time in proportion to input length, like a real tokenizer."""

    def __init__(self, us_per_char: float = 2.0):
        self._us_per_char = us_per_char

    def encode(self, text: str):
        time.sleep(len(text) * self._us_per_char / 1_000_000)
        return list(range(max(1, len(text) // 4)))


class FakeEntry:
    name = "stub-model"


def _encode(reg, texts):
    async def go():
        return await reg.encode(FakeEntry(), texts)
    return asyncio.run(go())


@pytest.fixture
def registry(monkeypatch):
    reg = TokenizerRegistry(cache_dir="/tmp/does-not-matter")

    async def fake_get(entry, probe_url=None):
        return StubTokenizer()

    monkeypatch.setattr(reg, "get", fake_get)
    return reg


def test_timer_records_a_duration_and_a_token_count(registry):
    out = _encode(registry, ["hello world" * 50])
    assert out is not None
    assert registry.last_encode_ms is not None and registry.last_encode_ms > 0
    assert registry.last_encode_tokens == len(out[0])


def test_timer_moves_with_input_size(registry):
    """
    The liveness control. If a larger input does not cost more time, the timer is
    not measuring tokenization -- and a disconnected timer is indistinguishable
    from a fast one, because both report small stable numbers.
    """
    _encode(registry, ["x" * 2_000])
    small = registry.last_encode_ms
    _encode(registry, ["x" * 40_000])
    large = registry.last_encode_ms
    assert large > small * 3, (
        f"timer did not respond to a 20x larger input ({small:.2f} -> {large:.2f} ms); "
        "it is not connected to the work it claims to measure"
    )


def test_failed_encode_does_not_leave_a_stale_reading(registry, monkeypatch):
    """
    A number left over from the previous call is worse than no number: it is
    plausible, current-looking, and about different work.
    """
    class Exploding:
        def encode(self, text):
            raise RuntimeError("boom")

    _encode(registry, ["x" * 5_000])
    assert registry.last_encode_ms is not None

    async def fake_get(entry, probe_url=None):
        return Exploding()

    monkeypatch.setattr(registry, "get", fake_get)
    assert _encode(registry, ["y" * 5_000]) is None
    assert registry.last_encode_ms is None, "a failed encode must clear the reading"
