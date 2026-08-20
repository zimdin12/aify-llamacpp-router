"""
The idle reaper decides what to stop from ContainerState.idle_seconds.

What this proves: a container that is still serving a request is never reported
idle, however long ago that request arrived. This is not hypothetical -- the
reaper stopped a model 616s into a generation and the caller got a dropped
connection instead of an answer, three times, because idle_seconds measured
"time since a request last arrived" rather than "time with nothing to do".

Nothing else covers it: the reaper loop itself only reads the property.
"""
from datetime import datetime, timedelta, timezone

from service.containers.manager import RequestGuard
from service.containers.models import ContainerState


def _state_last_seen(seconds_ago: int) -> ContainerState:
    s = ContainerState(name="m")
    s.last_request_at = datetime.now(timezone.utc) - timedelta(seconds=seconds_ago)
    return s


def test_long_generation_is_not_idle():
    """The exact failure: request arrived 616s ago and is still generating."""
    state = _state_last_seen(616)
    assert state.idle_seconds > 600, "precondition: it would have been reaped"

    guard = RequestGuard(state)
    assert state.idle_seconds == 0.0, "a container mid-generation must not read as idle"

    guard.release()
    assert state.idle_seconds < 1.0, "releasing restarts the idle clock from now"


def test_release_is_idempotent():
    """
    The streaming path can tear down twice (client disconnect, then completion).
    A second decrement would mark a container idle while it is still generating,
    which is the original bug wearing a different hat.
    """
    state = _state_last_seen(616)
    a, b = RequestGuard(state), RequestGuard(state)
    assert state.in_flight == 2

    a.release()
    a.release()
    a.release()
    assert state.in_flight == 1, "double release must not cancel another request's guard"
    assert state.idle_seconds == 0.0

    b.release()
    assert state.in_flight == 0


def test_guard_tolerates_unknown_container():
    """begin_request() on a name with no state must not explode the request path."""
    guard = RequestGuard(None)
    guard.release()


def test_idle_still_reported_when_nothing_in_flight():
    """
    Negative control. If the guard made everything look busy the reaper would never
    stop anything and this whole property would be vacuous.
    """
    assert _state_last_seen(616).idle_seconds > 600
