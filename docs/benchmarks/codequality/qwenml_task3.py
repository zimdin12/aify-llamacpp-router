def merge(intervals: list[tuple[int, int, int]]) -> list[tuple[int, int, int]]:
    """Merge overlapping meeting windows, higher priority wins on overlap."""
    # Filter out invalid (zero-length or negative-length) intervals
    valid = [(s, e, p) for s, e, p in intervals if s < e]
    if not valid:
        return []

    # Collect all unique boundary points
    points = set()
    for s, e, p in valid:
        points.add(s)
        points.add(e)
    points = sorted(points)

    # For each elementary segment between consecutive boundary points,
    # determine which original interval(s) cover it and take the max priority.
    segments: list[tuple[int, int, int]] = []
    for i in range(len(points) - 1):
        a, b = points[i], points[i + 1]
        if a >= b:
            continue
        max_p = None
        for s, e, p in valid:
            if s <= a and b <= e:
                if max_p is None or p > max_p:
                    max_p = p
        if max_p is not None:
            segments.append((a, b, max_p))

    if not segments:
        return []

    # Merge adjacent segments that have the same priority
    merged: list[tuple[int, int, int]] = [segments[0]]
    for seg in segments[1:]:
        last = merged[-1]
        if seg[0] == last[1] and seg[2] == last[2]:
            merged[-1] = (last[0], seg[1], last[2])
        else:
            merged.append(seg)

    return merged
