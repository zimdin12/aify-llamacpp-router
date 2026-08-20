"""Flatten overlapping prioritised windows into a non-overlapping timeline.

``merge`` takes half-open ``[start, end)`` windows carrying a priority and
returns the timeline you would actually see: at every instant only the highest
priority window covering it survives, lower ones are trimmed, swallowed or
split, and neighbouring survivors of equal priority are fused back together.

The sweep visits each distinct boundary once, keeping the currently open
windows in a max-heap keyed by priority.  Windows that have already ended are
discarded lazily when they reach the top of the heap, so the whole thing costs
O(n log n).
"""

from __future__ import annotations

from heapq import heappop, heappush
from typing import List, Tuple

__all__ = ["merge"]

Interval = Tuple[int, int, int]


def merge(intervals: List[Interval]) -> List[Interval]:
    """Resolve overlaps by priority.

    Args:
        intervals: ``(start, end, priority)`` triples, half-open ``[start,
            end)``.  Empty or reversed windows (``start >= end``) are ignored.

    Returns:
        Non-overlapping ``(start, end, priority)`` triples sorted by start,
        with touching pieces of equal priority coalesced.
    """
    windows = sorted(
        ((start, end, priority) for start, end, priority in intervals if start < end),
        key=lambda window: window[0],
    )
    if not windows:
        return []

    boundaries = sorted({window[0] for window in windows}
                        | {window[1] for window in windows})

    result: List[Interval] = []
    open_windows: List[Tuple[int, int]] = []  # (-priority, end)
    next_window = 0

    for index in range(len(boundaries) - 1):
        position, following = boundaries[index], boundaries[index + 1]

        while next_window < len(windows) and windows[next_window][0] <= position:
            start, end, priority = windows[next_window]
            heappush(open_windows, (-priority, end))
            next_window += 1

        while open_windows and open_windows[0][1] <= position:
            heappop(open_windows)

        if not open_windows:
            continue  # a gap in coverage

        winner = -open_windows[0][0]
        if result and result[-1][2] == winner and result[-1][1] == position:
            previous = result[-1]
            result[-1] = (previous[0], following, winner)
        else:
            result.append((position, following, winner))

    return result
