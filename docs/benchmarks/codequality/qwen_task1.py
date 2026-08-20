import re


def _parse_version_str(s):
    """Parse a version string like '1.2.3-alpha.1' or '1.2' or '1'.
    Returns (major, minor, patch, prerelease_list_or_None) or None."""
    s = s.strip()
    if not s:
        return None

    prerelease = None
    if '-' in s:
        idx = s.index('-')
        core_str = s[:idx]
        pre_str = s[idx + 1:]
        if not core_str or not pre_str:
            return None
        prerelease = pre_str.split('.')
        for ident in prerelease:
            if not ident:
                return None
        s = core_str

    parts = s.split('.')
    if len(parts) > 3:
        return None

    nums = []
    for p in parts:
        if not p or not p.isdigit():
            return None
        nums.append(int(p))

    while len(nums) < 3:
        nums.append(0)

    return (nums[0], nums[1], nums[2], prerelease)


def _compare_prerelease(p1, p2):
    """Compare two prerelease identifier lists. Returns -1, 0, or 1."""
    if p1 is None and p2 is None:
        return 0
    if p1 is None:
        return 1
    if p2 is None:
        return -1
    for a, b in zip(p1, p2):
        if a == b:
            continue
        a_num = a.isdigit()
        b_num = b.isdigit()
        if a_num and b_num:
            ia, ib = int(a), int(b)
            return -1 if ia < ib else (1 if ia > ib else 0)
        if a_num and not b_num:
            return -1
        if not a_num and b_num:
            return 1
        return -1 if a < b else 1
    if len(p1) < len(p2):
        return -1
    if len(p1) > len(p2):
        return 1
    return 0


def _compare_versions(v1, v2):
    """Compare two parsed version tuples. Returns -1, 0, or 1."""
    for i in range(3):
        if v1[i] != v2[i]:
            return -1 if v1[i] < v2[i] else 1
    return _compare_prerelease(v1[3], v2[3])


def _check_comparator(version, op, bound):
    r = _compare_versions(version, bound)
    if op == '==':
        return r == 0
    if op == '!=':
        return r != 0
    if op == '<':
        return r < 0
    if op == '<=':
        return r <= 0
    if op == '>':
        return r > 0
    if op == '>=':
        return r >= 0
    return False


def _prerelease_allowed(comparators, version):
    """Check if any comparator has a prerelease with the same M.M.P as version."""
    v_mmp = (version[0], version[1], version[2])
    for op, bound in comparators:
        if bound[3] is not None and (bound[0], bound[1], bound[2]) == v_mmp:
            return True
    return False


def _count_core_components(s):
    """Count the number of explicitly specified numeric components in core version."""
    # s is the core part (before any '-')
    parts = s.split('.')
    count = 0
    for p in parts[:3]:
        if p and p.isdigit():
            count += 1
        else:
            break
    return count


def _expand_comparator(token):
    """Expand a single comparator token into a list of (op, version_tuple) pairs.
    Returns None if the token is malformed."""
    token = token.strip()
    if not token:
        return None

    if token == '*':
        return [('>=', (0, 0, 0, None))]

    # Detect operator prefix
    op = None
    rest = token
    for prefix in ('>=', '<=', '>', '<', '=', '^', '~'):
        if token.startswith(prefix):
            op = prefix
            rest = token[len(prefix):]
            break

    # Separate prerelease from core in rest
    prerelease = None
    core = rest
    if '-' in rest:
        idx = rest.index('-')
        core = rest[:idx]
        pre_str = rest[idx + 1:]
        if not pre_str:
            return None
        prerelease = pre_str.split('.')
        for ident in prerelease:
            if not ident:
                return None

    # Check for wildcard components in core
    core_parts = core.split('.')
    has_wildcard = False
    for p in core_parts[:3]:
        if p.lower() in ('x', '') and p != '':
            pass
        elif p.lower() == 'x':
            has_wildcard = True
            break
        elif p == '':
            has_wildcard = True
            break

    if has_wildcard:
        if op is not None and op != '=':
            return None
        # Parse numeric prefix
        major = minor = patch = None
        for i, p in enumerate(core_parts[:3]):
            if p.lower() in ('x', ''):
                break
            if not p.isdigit():
                return None
            if i == 0:
                major = int(p)
            elif i == 1:
                minor = int(p)
            else:
                patch = int(p)

        if major is None:
            return [('>=', (0, 0, 0, None))]
        if minor is None:
            return [('>=', (major, 0, 0, None)), ('<', (major + 1, 0, 0, None))]
        return [('>=', (major, minor, 0, None)), ('<', (major, minor + 1, 0, None))]

    # Parse as full/partial version (no wildcards)
    v = _parse_version_str(rest)
    if v is None:
        return None

    major, minor, patch, v_pre = v
    specified = _count_core_components(core)

    if op is None or op == '=':
        if specified == 1:
            return [('>=', (major, 0, 0, v_pre)), ('<', (major + 1, 0, 0, None))]
        elif specified == 2:
            return [('>=', (major, minor, 0, v_pre)), ('<', (major, minor + 1, 0, None))]
        else:
            return [('==', v)]

    if op == '^':
        if specified >= 3:
            if major > 0:
                upper = (major + 1, 0, 0, None)
            elif minor > 0:
                upper = (0, minor + 1, 0, None)
            else:
                upper = (0, 0, patch + 1, None)
            return [('>=', v), ('<', upper)]
        elif specified == 2:
            if major > 0:
                upper = (major + 1, 0, 0, None)
            else:
                upper = (0, minor + 1, 0, None)
            return [('>=', (major, minor, 0, v_pre)), ('<', upper)]
        else:
            return [('>=', (major, 0, 0, v_pre)), ('<', (major + 1, 0, 0, None))]

    if op == '~':
        if specified >= 3:
            return [('>=', v), ('<', (major, minor + 1, 0, None))]
        elif specified == 2:
            return [('>=', (major, minor, 0, v_pre)), ('<', (major, minor + 1, 0, None))]
        else:
            return [('>=', (major, 0, 0, v_pre)), ('<', (major + 1, 0, 0, None))]

    # >, >=, <, <=
    return [(op, v)]


def _parse_and_group(s):
    """Parse a single AND group (one side of ||). Returns list of (op, version) or None."""
    s = s.strip()
    if not s:
        return None

    comparators = []

    # Detect hyphen ranges: "version - version" (spaces around the dash)
    hyphen_re = re.compile(r'(\S+)\s+-\s+(\S+)')
    remaining = s
    hyphen_ranges = []

    while True:
        m = hyphen_re.search(remaining)
        if not m:
            break
        hyphen_ranges.append((m.group(1), m.group(2)))
        # Replace matched portion with a single space to remove it
        remaining = remaining[:m.start()] + ' ' + remaining[m.end():]

    # Parse hyphen ranges
    for lower_str, upper_str in hyphen_ranges:
        lower = _parse_version_str(lower_str)
        upper = _parse_version_str(upper_str)
        if lower is None or upper is None:
            return None
        comparators.append(('>=', lower))
        comparators.append(('<=', upper))

    # Split remaining by whitespace and parse each token
    tokens = remaining.split()
    for token in tokens:
        if not token:
            continue
        comps = _expand_comparator(token)
        if comps is None:
            return None
        comparators.extend(comps)

    if not comparators:
        return None

    return comparators


def _parse_range(range_spec):
    """Parse a full range spec. Returns list of AND groups (each a list of (op, ver)) or None."""
    if not range_spec or not range_spec.strip():
        return None

    or_parts = range_spec.split('||')
    or_groups = []

    for part in or_parts:
        part = part.strip()
        if not part:
            continue
        comparators = _parse_and_group(part)
        if comparators is None:
            return None
        or_groups.append(comparators)

    if not or_groups:
        return None

    return or_groups


def satisfies(version: str, range_spec: str) -> bool:
    try:
        v = _parse_version_str(version)
        if v is None:
            return False

        or_groups = _parse_range(range_spec)
        if or_groups is None:
            return False

        for comparators in or_groups:
            # Prerelease gating rule: a prerelease version only satisfies a range
            # if the range contains a comparator with the same M.M.P and a prerelease.
            if v[3] is not None:
                if not _prerelease_allowed(comparators, v):
                    continue

            if all(_check_comparator(v, op, bound) for op, bound in comparators):
                return True

        return False
    except Exception:
        return False
