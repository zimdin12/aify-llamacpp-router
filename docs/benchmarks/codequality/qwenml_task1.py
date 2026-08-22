def _parse_prerelease_str(s):
    """Parse a prerelease string into a tuple of identifiers, or None if invalid."""
    if s is None:
        return None
    if s == '':
        return None
    parts = s.split('.')
    if not parts:
        return None
    result = []
    for p in parts:
        if not p:
            return None
        if p.isdigit():
            if len(p) > 1 and p[0] == '0':
                return None
            result.append(int(p))
        else:
            if not re.match(r'^[a-zA-Z0-9-]+$', p):
                return None
            result.append(p)
    return tuple(result) if result else None


def _parse_version_str(s):
    """Parse 'MAJOR.MINOR.PATCH(-prerelease)?(+build)?' into (maj, min, pat, pre) or None."""
    s = s.strip()
    if not s:
        return None
    # Strip build metadata
    plus = s.find('+')
    if plus != -1:
        s = s[:plus]
    # Split prerelease
    pre = None
    dash = s.find('-')
    if dash != -1:
        pre_str = s[dash + 1:]
        s = s[:dash]
        pre = _parse_prerelease_str(pre_str)
        if pre is None:
            return None
    # Parse M.m.p
    parts = s.split('.')
    if len(parts) != 3:
        return None
    for p in parts:
        if not p or not p.isdigit():
            return None
    try:
        maj, mi, pa = int(parts[0]), int(parts[1]), int(parts[2])
    except ValueError:
        return None
    return (maj, mi, pa, pre)


def _parse_partial_str(s):
    """Parse a partial version for range use.
    Returns dict or None.
    """
    s = s.strip()
    if not s:
        return None
    # Strip build metadata (unlikely in ranges but be safe)
    plus = s.find('+')
    if plus != -1:
        s = s[:plus]
    
    # Split prerelease
    pre = None
    dash = s.find('-')
    if dash != -1:
        pre_str = s[dash + 1:]
        s = s[:dash]
        pre = _parse_prerelease_str(pre_str)
        if pre is None:
            return None
    
    # Parse the numeric/wildcard part
    parts = s.split('.')
    if len(parts) > 3:
        return None
    
    def parse_component(p, is_patch):
        """Returns (value, is_wild, is_specified)"""
        if p in ('x', 'X', '*'):
            return (0, True, False)
        if p.isdigit():
            return (int(p), False, True)
        return None
    
    maj = parse_component(parts[0], False)
    if maj is None:
        return None
    
    mi = (0, True, False)  # default: not specified, wildcard
    if len(parts) >= 2:
        mi = parse_component(parts[1], False)
        if mi is None:
            return None
    
    pa = (0, True, False)
    if len(parts) >= 3:
        pa = parse_component(parts[2], True)
        if pa is None:
            return None
    
    return {
        'major': maj[0], 'minor': mi[0], 'patch': pa[0],
        'prerelease': pre,
        'major_wild': maj[1],
        'minor_wild': mi[1],
        'patch_wild': pa[1],
        'has_minor': len(parts) >= 2 and not mi[1],
        'has_patch': len(parts) >= 3 and not pa[1],
    }
