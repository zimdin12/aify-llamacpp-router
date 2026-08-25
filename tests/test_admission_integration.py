"""
Covers the branch the unit tests cannot reach.

tests/test_vram_budget.py proves the accounting: admit() RETURNS an eviction plan.
Nothing there proves ContainerManager acts on it. That glue is the part that has
never executed -- and it is the part holding an `await`, a dict lookup keyed on a
different structure than the one the plan came from, and a decision about what is
safe to stop. A plan that is correct and never carried out looks exactly like a
guard that works, right up until the card is full.
"""
import asyncio

import pytest

from service.containers.manager import ContainerManager
from service.containers.models import ContainerDefinition, ContainerState, ContainerStatus

CARD, RESERVE = 24564, 2048
QWEN, EMBED = 21828, 4954


def _manager(monkeypatch, resident: dict[str, tuple[int, int]]):
    """resident: name -> (vram_mib, in_flight)."""
    monkeypatch.setenv("GPU_TOTAL_MIB", str(CARD))
    monkeypatch.setenv("GPU_RESERVE_MIB", str(RESERVE))

    defs = {"qwen": ContainerDefinition(name="qwen", image="x", vram_mib=QWEN)}
    mgr = ContainerManager.__new__(ContainerManager)
    mgr.definitions = defs
    mgr.states = {}
    for name, (mib, inflight) in resident.items():
        defs[name] = ContainerDefinition(name=name, image="x", vram_mib=mib)
        st = ContainerState(name=name, status=ContainerStatus.RUNNING)
        st.in_flight = inflight
        mgr.states[name] = st

    stopped: list[str] = []

    async def fake_stop(n):
        stopped.append(n)
        mgr.states[n].status = ContainerStatus.STOPPED

    monkeypatch.setattr(mgr, "stop_container", fake_stop)
    return mgr, defs, stopped


def test_manager_actually_stops_the_victim(monkeypatch):
    """The branch that had never run: a returned plan must become a real stop."""
    mgr, defs, stopped = _manager(monkeypatch, {"embed": (EMBED, 0)})
    asyncio.run(mgr._admit_or_evict("qwen", defs["qwen"]))
    assert stopped == ["embed"], "eviction plan was produced but never carried out"


def test_a_busy_model_is_never_evicted(monkeypatch):
    """
    in_flight > 0 means a generation is in progress. Freeing memory by killing it
    swaps a silent slowdown for a dropped connection. The guard must refuse
    instead, and refusing is the whole point -- it must not quietly proceed.
    """
    mgr, defs, stopped = _manager(monkeypatch, {"embed": (EMBED, 1)})
    with pytest.raises(RuntimeError, match="Refusing to start"):
        asyncio.run(mgr._admit_or_evict("qwen", defs["qwen"]))
    assert stopped == [], "a model mid-request must not be stopped"


def test_it_admits_silently_when_there_is_room(monkeypatch):
    """Negative control: with nothing resident nothing is stopped and nothing raises."""
    mgr, defs, stopped = _manager(monkeypatch, {})
    asyncio.run(mgr._admit_or_evict("qwen", defs["qwen"]))
    assert stopped == []


def test_a_stopped_neighbour_does_not_count_against_the_budget(monkeypatch):
    """Only RUNNING containers hold VRAM. Counting stopped ones would refuse valid starts."""
    mgr, defs, stopped = _manager(monkeypatch, {"embed": (EMBED, 0)})
    mgr.states["embed"].status = ContainerStatus.STOPPED
    asyncio.run(mgr._admit_or_evict("qwen", defs["qwen"]))
    assert stopped == [], "nothing to evict; the neighbour was already stopped"


def test_guard_is_inert_when_the_card_size_is_unknown(monkeypatch):
    """GPU_TOTAL_MIB unset must disable the guard, not block every start."""
    mgr, defs, stopped = _manager(monkeypatch, {"embed": (EMBED, 1)})
    monkeypatch.setenv("GPU_TOTAL_MIB", "0")
    asyncio.run(mgr._admit_or_evict("qwen", defs["qwen"]))
    assert stopped == []
