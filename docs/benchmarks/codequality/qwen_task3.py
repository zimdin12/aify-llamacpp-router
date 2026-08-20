def merge(intervals: list[tuple[int, int, int]]) -> list[tuple[int, int, int]]:
    # Filter out empty or zero-length intervals
    valid = [(s, e, p) for s, e, p in intervals if s < e]
    if not valid:
        return []

    # Collect all unique breakpoints
    points = set()
    for s, e, p in valid:
        points.add(s)
        points.add(e)
    points = sorted(points)

    # For each elementary segment [points[i], points[i+1]),
    # determine the highest priority interval that fully covers it.
    result: list[tuple[int, int, int]] = []

    for i in range(len(points) - 1):
        left = points[i]
        right = points[i + 1]

        best_priority = None
        for s, e, p in valid:
            # Interval [s, e) covers [left, right) iff s <= left and right <= e
            if s <= left and right <= e:
                if best_priority is None or p > best_priority:
                    best_priority = p

        if best_priority is None:
            continue

        # Merge adjacent segments of the same priority
        if result and result[-1][2] == best_priority:
            result[-1] = (result[-1][0], right, best_priority)
        else:
            result.append((left, right, best_priority))

    return result
