"""
The admission guard exists because over-committing this GPU does not fail loudly.

Measured on the card: an over-committed configuration reports MORE free VRAM than
one that fits (878 MiB vs 700 MiB) while running at a third of the speed. So the
guard cannot be built on a memory reading, and these tests pin the accounting
behaviour instead -- including that it stays out of the way when it does not know
enough to be useful.
"""
import pytest

from service.containers.vram_budget import VramBudget

CARD = 24564
RESERVE = 2048          # the shipped default: see VramBudget.from_env for why it
                        # cannot be larger -- the chat model is 88.9% of the card
QWEN = 21828
EMBED = 4954


def budget():
    return VramBudget(total_mib=CARD, reserve_mib=RESERVE)


def test_a_single_large_model_fits():
    d = budget().admit("qwen", QWEN, resident={})
    assert d.ok and not d.evict


def test_the_two_real_models_cannot_coexist():
    """
    The concrete case this was written for: 21828 + 4954 = 26782 against a 24564
    card. Nothing in the stack stopped this before -- the second one would load,
    both would page, and both would run several times slower with no error.
    """
    d = budget().admit("qwen", QWEN, resident={"embed": EMBED})
    assert not d.ok
    assert "embed" in d.reason and "21828" in d.reason


def test_it_evicts_to_make_room_when_allowed():
    d = budget().admit("qwen", QWEN, resident={"embed": EMBED}, evictable={"embed"})
    assert d.ok and d.evict == ["embed"]


def test_it_will_not_evict_something_mid_request():
    """
    Freeing memory by killing a live generation trades a silent slowdown for a
    dropped connection. The caller marks busy containers un-evictable and the
    guard must then refuse rather than help itself.
    """
    d = budget().admit("qwen", QWEN, resident={"embed": EMBED}, evictable=set())
    assert not d.ok


def test_it_evicts_the_largest_first():
    """Fewest evictions to fit: freeing the big one alone should be enough."""
    d = budget().admit(
        "qwen", QWEN,
        resident={"small": 500, "big": EMBED},
        evictable={"small", "big"},
    )
    assert d.ok and d.evict == ["big"]


def test_restarting_a_resident_model_does_not_count_itself_twice():
    d = budget().admit("qwen", QWEN, resident={"qwen": QWEN})
    assert d.ok, "a model already resident must not be blocked by its own footprint"


@pytest.mark.parametrize("total", [0, -1])
def test_unknown_card_size_does_not_gate(total):
    """Unknown hardware means no opinion. Guessing a limit is worse than none."""
    assert VramBudget(total_mib=total, reserve_mib=RESERVE).admit("x", 99999, {}).ok


def test_undeclared_model_size_does_not_gate():
    """
    A model nobody has measured must still run. Refusing unmeasured models would
    take the router down the first time one is added, which is a worse failure
    than the one being prevented.
    """
    assert budget().admit("new", 0, resident={"qwen": QWEN}).ok


def test_reserve_is_actually_subtracted():
    """Negative control: with no reserve the same pair fits, so RESERVE is live."""
    tight = VramBudget(total_mib=CARD, reserve_mib=0)
    assert tight.admit("qwen", QWEN, resident={"embed": 2000}).ok
    assert not budget().admit("qwen", QWEN, resident={"embed": 2000}).ok


def test_the_reserve_cannot_be_raised_to_cover_a_heavy_desktop():
    """
    Documents the limit rather than pretending it away. The desktop has been seen
    at 3751 MiB; reserving that much refuses the model outright, because 21828 +
    3751 exceeds the card. The guard protects against a second model, not against
    the desktop, and raising the number does not change that.
    """
    honest = VramBudget(total_mib=CARD, reserve_mib=3751)
    assert not honest.admit("qwen", QWEN, resident={}).ok
