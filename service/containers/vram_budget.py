"""
Whether another model will fit on the card.

Deliberately an accounting decision, not a measurement. Two reasons:

The router has no GPU visibility at all -- no nvidia-smi, no pynvml -- so a
measurement is not available to it. But even where it is available, free VRAM is
the wrong instrument for this question. Measured on this card: a context that fits
reports 700 MiB free at full speed, and a context that does NOT fit reports 878 MiB
free while running at a third of the speed. The over-committed card reports MORE
free memory, because Windows pages the excess to host rather than failing the
allocation. A guard reading free memory would wave through exactly the case it
exists to stop.

Declared sizes are measured once, written down, and then reasoned about
arithmetically. That is honest about where the number came from and cannot be
fooled by the paging behaviour.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field


@dataclass
class AdmissionDecision:
    """Whether a model may start, and what would have to stop for it to."""

    ok: bool
    reason: str = ""
    evict: list[str] = field(default_factory=list)


class VramBudget:
    """Tracks declared VRAM against a fixed card size, minus a reserve."""

    def __init__(self, total_mib: int, reserve_mib: int):
        self.total_mib = total_mib
        self.reserve_mib = reserve_mib

    @classmethod
    def from_env(cls) -> "VramBudget":
        """
        GPU_TOTAL_MIB is the card. GPU_RESERVE_MIB is headroom for everything the
        router does not control.

        The default is 2048, and it is a compromise this stack forces rather than
        a good number. The shipped chat model is 21828 MiB on a 24564 MiB card --
        88.9% of it -- so any reserve above ~2700 makes the model itself
        unschedulable. Meanwhile the Windows desktop alone has been measured
        between 1957 and 3751 MiB.

        So be honest about what this guard does and does not do. It reliably stops
        a SECOND model loading onto a card the first one has nearly filled, which
        is a real failure mode with no other defence. It does NOT protect against
        desktop contention: the router cannot see the desktop, and at this model
        size there is not enough headroom to reserve for its high end anyway.
        Raising the reserve past ~2700 does not make that safer, it just refuses
        to run the model at all.
        """
        return cls(
            total_mib=int(os.getenv("GPU_TOTAL_MIB", "0")),
            reserve_mib=int(os.getenv("GPU_RESERVE_MIB", "2048")),
        )

    @property
    def enabled(self) -> bool:
        """Unset total means unknown hardware -- do not guess, do not gate."""
        return self.total_mib > 0

    @property
    def usable_mib(self) -> int:
        return max(0, self.total_mib - self.reserve_mib)

    def admit(
        self,
        candidate: str,
        candidate_mib: int,
        resident: dict[str, int],
        evictable: set[str] | None = None,
    ) -> AdmissionDecision:
        """
        Decide whether `candidate` can start alongside what is already resident.

        `resident` maps container name -> declared MiB. `evictable` is the subset
        that may be stopped to make room -- callers exclude anything mid-request,
        because freeing memory by killing a live generation trades a silent
        slowdown for a dropped connection, which is not an improvement.

        A model with no declared size is admitted rather than blocked: refusing to
        run something because nobody measured it would take the whole router down
        the first time a new model is added.
        """
        if not self.enabled or candidate_mib <= 0:
            return AdmissionDecision(ok=True)

        others = {k: v for k, v in resident.items() if k != candidate}
        if sum(others.values()) + candidate_mib <= self.usable_mib:
            return AdmissionDecision(ok=True)

        # Free the largest evictable models first: fewest evictions to fit.
        can_evict = sorted(
            ((k, v) for k, v in others.items() if k in (evictable or set())),
            key=lambda kv: kv[1],
            reverse=True,
        )
        freed, plan = 0, []
        for name, mib in can_evict:
            plan.append(name)
            freed += mib
            if sum(others.values()) - freed + candidate_mib <= self.usable_mib:
                return AdmissionDecision(ok=True, evict=plan)

        held = ", ".join(f"{k} ({v} MiB)" for k, v in sorted(others.items())) or "nothing"
        return AdmissionDecision(
            ok=False,
            reason=(
                f"{candidate} needs {candidate_mib} MiB; {self.usable_mib} MiB usable "
                f"({self.total_mib} total - {self.reserve_mib} reserved) and {held} "
                f"already resident. Refusing to start rather than over-commit the card: "
                f"an over-committed GPU does not fail, it pages to host and runs several "
                f"times slower with no error anywhere."
            ),
        )
