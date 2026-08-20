def merge(intervals: list[tuple[int, int, int]]) -> list[tuple[int, int, int]]:
    """Merge overlapping [start, end) meeting windows by priority.

    Where intervals overlap, the higher-priority interval wins that
    portion of the timeline: lower-priority intervals are trimmed,
    fully-covered ones disappear, and an interval split by a
    higher-priority one down its middle becomes two separate pieces.
    Adjacent output pieces of the same priority are merged into one,
    including ties where equal-priority intervals overlap. Empty or
    zero-length intervals (start >= end) are dropped.
    """
    valid = [(s, e, p) for (s, e, p) in intervals if s < e]
    if not valid:
        return []

    points = sorted({s for s, e, p in valid} | {e for s, e, p in valid})

    result = []
    cur = None  # (start, end, priority) of the run currently being built

    for i in range(len(points) - 1):
        seg_start, seg_end = points[i], points[i + 1]
        best_priority = max(
            (p for s, e, p in valid if s <= seg_start and e >= seg_end),
            default=None,
        )
        if best_priority is None:
            if cur is not None:
                result.append(cur)
                cur = None
            continue
        if cur is not None and cur[2] == best_priority and cur[1] == seg_start:
            cur = (cur[0], seg_end, best_priority)
        else:
            if cur is not None:
                result.append(cur)
            cur = (seg_start, seg_end, best_priority)

    if cur is not None:
        result.append(cur)

    return result
