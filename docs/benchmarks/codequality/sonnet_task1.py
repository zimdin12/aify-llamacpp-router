import re

_FULL_VERSION_RE = re.compile(
    r"^(\d+)\.(\d+)\.(\d+)(?:-([0-9A-Za-z.-]+))?$"
)
_PARTIAL_RE = re.compile(
    r"^(\d+|[xX*])(?:\.(\d+|[xX*]))?(?:\.(\d+|[xX*]))?$"
)
_COMPARATOR_RE = re.compile(r"^(>=|<=|>|<|=)(.*)$")
_HYPHEN_SPLIT_RE = re.compile(r"\s+-\s+")


def _parse_version(s):
    """Parse a full MAJOR.MINOR.PATCH[-prerelease] string.

    Returns (major, minor, patch, prerelease) where prerelease is either
    None or a tuple of dot-separated identifier strings, or None if `s`
    does not represent a well-formed full version.
    """
    if not isinstance(s, str):
        return None
    m = _FULL_VERSION_RE.match(s.strip())
    if not m:
        return None
    major, minor, patch = int(m.group(1)), int(m.group(2)), int(m.group(3))
    pre_raw = m.group(4)
    if pre_raw is None:
        return (major, minor, patch, None)
    parts = pre_raw.split(".")
    if any(p == "" for p in parts):
        return None
    return (major, minor, patch, tuple(parts))


def _parse_partial(s):
    """Parse a partial/wildcard version like '1', '1.2', '1.x', '*'.

    Returns (major, minor, patch) where each component is an int or None
    (None meaning "unspecified" / wildcard), or None if malformed.
    """
    m = _PARTIAL_RE.match(s.strip())
    if not m:
        return None
    out = []
    for g in m.groups():
        if g is None or g in ("x", "X", "*"):
            out.append(None)
        else:
            out.append(int(g))
    return tuple(out)


def _compare_prerelease(a, b):
    for x, y in zip(a, b):
        xn, yn = x.isdigit(), y.isdigit()
        if xn and yn:
            xi, yi = int(x), int(y)
            if xi != yi:
                return -1 if xi < yi else 1
        elif xn and not yn:
            return -1
        elif yn and not xn:
            return 1
        else:
            if x != y:
                return -1 if x < y else 1
    if len(a) != len(b):
        return -1 if len(a) < len(b) else 1
    return 0


def _compare_versions(a, b):
    for i in range(3):
        if a[i] != b[i]:
            return -1 if a[i] < b[i] else 1
    pa, pb = a[3], b[3]
    if pa is None and pb is None:
        return 0
    if pa is None:
        return 1
    if pb is None:
        return -1
    return _compare_prerelease(pa, pb)


def _wildcard_range(parts):
    major, minor, patch = parts
    if major is None:
        return []
    if minor is None:
        return [(">=", (major, 0, 0, None)), ("<", (major + 1, 0, 0, None))]
    if patch is None:
        return [(">=", (major, minor, 0, None)), ("<", (major, minor + 1, 0, None))]
    return [("=", (major, minor, patch, None))]


def _caret_range(rest):
    v = _parse_version(rest)
    if v is not None:
        major, minor, patch, pre = v
        lower = (major, minor, patch, pre)
    else:
        partial = _parse_partial(rest)
        if partial is None:
            return None
        maj, minr, pat = partial
        if maj is None:
            return []
        major, minor, patch = maj, minr if minr is not None else 0, pat if pat is not None else 0
        lower = (major, minor, patch, None)
    if major != 0:
        upper = (major + 1, 0, 0, None)
    elif minor != 0:
        upper = (0, minor + 1, 0, None)
    else:
        upper = (0, 0, patch + 1, None)
    return [(">=", lower), ("<", upper)]


def _tilde_range(rest):
    v = _parse_version(rest)
    if v is not None:
        major, minor, patch, pre = v
        lower = (major, minor, patch, pre)
        upper = (major, minor + 1, 0, None)
        return [(">=", lower), ("<", upper)]
    partial = _parse_partial(rest)
    if partial is None:
        return None
    maj, minr, pat = partial
    if maj is None:
        return []
    if minr is None:
        return [(">=", (maj, 0, 0, None)), ("<", (maj + 1, 0, 0, None))]
    return [(">=", (maj, minr, 0, None)), ("<", (maj, minr + 1, 0, None))]


def _parse_token(tok):
    tok = tok.strip()
    if not tok:
        return None
    m = _COMPARATOR_RE.match(tok)
    if m:
        op, rest = m.group(1), m.group(2).strip()
        v = _parse_version(rest)
        if v is None:
            return None
        return [(op, v)]
    if tok.startswith("^"):
        return _caret_range(tok[1:].strip())
    if tok.startswith("~"):
        return _tilde_range(tok[1:].strip())
    v = _parse_version(tok)
    if v is not None:
        return [("=", v)]
    partial = _parse_partial(tok)
    if partial is None:
        return None
    return _wildcard_range(partial)


def _hyphen_bound_lower(s):
    v = _parse_version(s)
    if v is not None:
        return (">=", v)
    p = _parse_partial(s)
    if p is None or p[0] is None:
        return None
    maj, minr, pat = p
    minr = minr if minr is not None else 0
    pat = pat if pat is not None else 0
    return (">=", (maj, minr, pat, None))


def _hyphen_bound_upper(s):
    v = _parse_version(s)
    if v is not None:
        return ("<=", v)
    p = _parse_partial(s)
    if p is None or p[0] is None:
        return None
    maj, minr, pat = p
    if minr is None:
        return ("<", (maj + 1, 0, 0, None))
    if pat is None:
        return ("<", (maj, minr + 1, 0, None))
    return ("<=", (maj, minr, pat, None))


def _try_hyphen(branch):
    parts = _HYPHEN_SPLIT_RE.split(branch.strip())
    if len(parts) != 2:
        return None
    left, right = parts[0].strip(), parts[1].strip()
    lower = _hyphen_bound_lower(left)
    upper = _hyphen_bound_upper(right)
    if lower is None or upper is None:
        return None
    return [lower, upper]


def _parse_branch(branch):
    hyphen = _try_hyphen(branch)
    if hyphen is not None:
        return hyphen
    tokens = branch.split()
    if not tokens:
        return None
    constraints = []
    for tok in tokens:
        c = _parse_token(tok)
        if c is None:
            return None
        constraints.extend(c)
    return constraints


def _op_matches(cmp_result, op):
    if op == ">=":
        return cmp_result >= 0
    if op == "<=":
        return cmp_result <= 0
    if op == ">":
        return cmp_result > 0
    if op == "<":
        return cmp_result < 0
    if op == "=":
        return cmp_result == 0
    return False


def _branch_matches(ver, constraints):
    if ver[3] is not None:
        maj, minr, pat = ver[0], ver[1], ver[2]
        allowed = any(
            c_ver[0] == maj and c_ver[1] == minr and c_ver[2] == pat and c_ver[3] is not None
            for (_, c_ver) in constraints
        )
        if not allowed:
            return False
    for op, c_ver in constraints:
        if not _op_matches(_compare_versions(ver, c_ver), op):
            return False
    return True


def satisfies(version: str, range_spec: str) -> bool:
    try:
        if not isinstance(version, str) or not isinstance(range_spec, str):
            return False
        ver = _parse_version(version)
        if ver is None:
            return False
        spec = range_spec.strip()
        if spec == "":
            return False
        for branch in spec.split("||"):
            branch = branch.strip()
            if not branch:
                continue
            constraints = _parse_branch(branch)
            if constraints is None:
                continue
            if _branch_matches(ver, constraints):
                return True
        return False
    except Exception:
        return False
