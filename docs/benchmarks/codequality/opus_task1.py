"""Semantic-version range matching (semver 2.0.0), standard library only.

Public API::

    satisfies(version, range_spec) -> bool

Range grammar (npm / node-semver flavoured)::

    range-set  ::= range ( '||' range )*
    range      ::= hyphen | comparator ( ' ' comparator )*
    hyphen     ::= partial ' - ' partial
    comparator ::= ( '=' | '>' | '>=' | '<' | '<=' | '^' | '~' )? partial
    partial    ::= xr ( '.' xr ( '.' xr )? )? ( '-' prerelease )?
    xr         ::= 'x' | 'X' | '*' | nr

Every range is normalised into a list of alternatives (the ``||`` branches),
each alternative being a list of ``(operator, version)`` comparators that must
all hold.  Anything that fails to parse makes :func:`satisfies` return ``False``
rather than raising.
"""

from __future__ import annotations

import re
from typing import List, Optional, Sequence, Tuple

__all__ = ["satisfies"]


class _Malformed(Exception):
    """Internal signal that some piece of input could not be parsed."""


# --------------------------------------------------------------------------
# version model
# --------------------------------------------------------------------------

_FULL_RE = re.compile(
    r"^v?(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)"
    r"(?:-([0-9A-Za-z.-]+))?"
    r"(?:\+([0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?$"
)

_PARTIAL_RE = re.compile(
    r"^v?(0|[1-9][0-9]*|[xX*])"
    r"(?:\.(0|[1-9][0-9]*|[xX*])"
    r"(?:\.(0|[1-9][0-9]*|[xX*]))?)?"
    r"(?:-([0-9A-Za-z.-]+))?"
    r"(?:\+([0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*))?$"
)

_IDENT_RE = re.compile(r"^[0-9A-Za-z-]+$")

_WILDCARDS = ("x", "X", "*")


class _Version:
    """A fully specified semver version.

    Build metadata is deliberately not stored: the spec excludes it from
    precedence.
    """

    __slots__ = ("major", "minor", "patch", "pre")

    def __init__(
        self,
        major: int,
        minor: int,
        patch: int,
        pre: Optional[Tuple[str, ...]] = None,
    ) -> None:
        self.major = major
        self.minor = minor
        self.patch = patch
        self.pre = pre

    @property
    def core(self) -> Tuple[int, int, int]:
        return (self.major, self.minor, self.patch)


def _parse_prerelease(text: str) -> Tuple[str, ...]:
    """Split and validate a dot-separated prerelease string."""
    identifiers = text.split(".")
    for ident in identifiers:
        if not _IDENT_RE.match(ident):
            raise _Malformed(text)
        # numeric identifiers must not carry leading zeroes
        if ident.isdigit() and len(ident) > 1 and ident[0] == "0":
            raise _Malformed(text)
    return tuple(identifiers)


def _parse_version(text: str) -> _Version:
    """Parse a complete ``MAJOR.MINOR.PATCH[-pre][+build]`` version."""
    match = _FULL_RE.match(text.strip())
    if match is None:
        raise _Malformed(text)
    pre = match.group(4)
    return _Version(
        int(match.group(1)),
        int(match.group(2)),
        int(match.group(3)),
        _parse_prerelease(pre) if pre is not None else None,
    )


def _parse_partial(text: str) -> Tuple[List[Optional[int]], Optional[Tuple[str, ...]]]:
    """Parse a possibly partial / wildcarded version used inside a range.

    Returns ``([major, minor, patch], prerelease)`` where a missing or
    wildcarded component is ``None``.  A component following a wildcard is
    itself treated as a wildcard, so ``1.x.3`` behaves like ``1.x.x``.
    """
    match = _PARTIAL_RE.match(text)
    if match is None:
        raise _Malformed(text)

    parts: List[Optional[int]] = []
    wild = False
    for raw in (match.group(1), match.group(2), match.group(3)):
        if wild or raw is None or raw in _WILDCARDS:
            wild = True
            parts.append(None)
        else:
            parts.append(int(raw))

    pre_text = match.group(4)
    pre: Optional[Tuple[str, ...]] = None
    if pre_text is not None:
        # a prerelease is only meaningful on a fully specified version
        if any(part is None for part in parts):
            raise _Malformed(text)
        pre = _parse_prerelease(pre_text)
    return parts, pre


# --------------------------------------------------------------------------
# precedence
# --------------------------------------------------------------------------


def _compare_identifiers(left: str, right: str) -> int:
    left_num, right_num = left.isdigit(), right.isdigit()
    if left_num and right_num:
        a, b = int(left), int(right)
        return (a > b) - (a < b)
    if left_num:  # numeric identifiers always sort below alphanumeric ones
        return -1
    if right_num:
        return 1
    return (left > right) - (left < right)


def _compare_prerelease(
    left: Optional[Tuple[str, ...]],
    right: Optional[Tuple[str, ...]],
) -> int:
    if left is None and right is None:
        return 0
    if left is None:  # absence of a prerelease outranks any prerelease
        return 1
    if right is None:
        return -1
    for a, b in zip(left, right):
        result = _compare_identifiers(a, b)
        if result:
            return result
    return (len(left) > len(right)) - (len(left) < len(right))


def _compare(left: _Version, right: _Version) -> int:
    if left.core != right.core:
        return 1 if left.core > right.core else -1
    return _compare_prerelease(left.pre, right.pre)


_Comparator = Tuple[str, _Version]

_OPERATORS = {
    "=": lambda c: c == 0,
    ">": lambda c: c > 0,
    ">=": lambda c: c >= 0,
    "<": lambda c: c < 0,
    "<=": lambda c: c <= 0,
}


def _holds(version: _Version, comparator: _Comparator) -> bool:
    operator, bound = comparator
    return _OPERATORS[operator](_compare(version, bound))


# --------------------------------------------------------------------------
# range desugaring
# --------------------------------------------------------------------------

# ``0.0.0-0`` is the lowest version expressible in semver, so "<0.0.0-0"
# matches nothing at all.
_MATCH_NOTHING: List[_Comparator] = [("<", _Version(0, 0, 0, ("0",)))]
_MATCH_ANY: List[_Comparator] = [(">=", _Version(0, 0, 0))]


def _plain(
    operator: str,
    parts: Sequence[Optional[int]],
    pre: Optional[Tuple[str, ...]],
) -> List[_Comparator]:
    """Desugar a comparator whose version may be partial or wildcarded."""
    major, minor, patch = parts

    if major is None:  # '*', 'x', '>=x' ...
        if operator in (">", "<"):
            return list(_MATCH_NOTHING)
        return list(_MATCH_ANY)

    if minor is None:  # '1', '1.x'
        if operator == ">":
            return [(">=", _Version(major + 1, 0, 0))]
        if operator == "<":
            return [("<", _Version(major, 0, 0))]
        if operator == ">=":
            return [(">=", _Version(major, 0, 0))]
        if operator == "<=":
            return [("<", _Version(major + 1, 0, 0))]
        return [(">=", _Version(major, 0, 0)), ("<", _Version(major + 1, 0, 0))]

    if patch is None:  # '1.2', '1.2.x'
        if operator == ">":
            return [(">=", _Version(major, minor + 1, 0))]
        if operator == "<":
            return [("<", _Version(major, minor, 0))]
        if operator == ">=":
            return [(">=", _Version(major, minor, 0))]
        if operator == "<=":
            return [("<", _Version(major, minor + 1, 0))]
        return [
            (">=", _Version(major, minor, 0)),
            ("<", _Version(major, minor + 1, 0)),
        ]

    return [(operator, _Version(major, minor, patch, pre))]


def _caret(
    parts: Sequence[Optional[int]],
    pre: Optional[Tuple[str, ...]],
) -> List[_Comparator]:
    """``^x.y.z`` -- up to the next change of the leftmost non-zero component."""
    major, minor, patch = parts
    if major is None:
        return list(_MATCH_ANY)

    lower = _Version(major, minor or 0, patch or 0, pre)
    if minor is None:  # ^1, ^1.x
        upper = _Version(major + 1, 0, 0)
    elif patch is None:  # ^1.2, ^0.2.x
        upper = _Version(0, minor + 1, 0) if major == 0 else _Version(major + 1, 0, 0)
    elif major != 0:
        upper = _Version(major + 1, 0, 0)
    elif minor != 0:
        upper = _Version(0, minor + 1, 0)
    else:
        upper = _Version(0, 0, patch + 1)
    return [(">=", lower), ("<", upper)]


def _tilde(
    parts: Sequence[Optional[int]],
    pre: Optional[Tuple[str, ...]],
) -> List[_Comparator]:
    """``~x.y.z`` -- patch-level drift when a minor is given, else minor-level."""
    major, minor, patch = parts
    if major is None:
        return list(_MATCH_ANY)
    if minor is None:
        return [(">=", _Version(major, 0, 0)), ("<", _Version(major + 1, 0, 0))]
    return [
        (">=", _Version(major, minor, patch or 0, pre)),
        ("<", _Version(major, minor + 1, 0)),
    ]


def _hyphen(left: str, right: str) -> List[_Comparator]:
    """``a - b`` -- inclusive at both ends, partial bounds widened outwards."""
    low_parts, low_pre = _parse_partial(left)
    high_parts, high_pre = _parse_partial(right)

    comparators: List[_Comparator] = []

    major, minor, patch = low_parts
    if major is not None:
        comparators.append((">=", _Version(major, minor or 0, patch or 0, low_pre)))

    major, minor, patch = high_parts
    if major is None:
        pass  # open-ended upper bound
    elif minor is None:
        comparators.append(("<", _Version(major + 1, 0, 0)))
    elif patch is None:
        comparators.append(("<", _Version(major, minor + 1, 0)))
    else:
        comparators.append(("<=", _Version(major, minor, patch, high_pre)))

    return comparators or list(_MATCH_ANY)


_OPERATOR_RE = re.compile(r"^([<>]=?|[=~^])?(.+)$", re.DOTALL)


def _comparator(token: str) -> List[_Comparator]:
    match = _OPERATOR_RE.match(token)
    if match is None:
        raise _Malformed(token)
    operator = match.group(1) or "="
    parts, pre = _parse_partial(match.group(2))
    if operator == "^":
        return _caret(parts, pre)
    if operator == "~":
        return _tilde(parts, pre)
    return _plain(operator, parts, pre)


def _parse_comparator_set(text: str) -> List[_Comparator]:
    """Parse one ``||`` alternative into a conjunction of comparators."""
    text = text.strip()
    if not text:
        raise _Malformed(text)

    text = re.sub(r"\s+", " ", text)
    # "1.2.3<2.0.0" -> "1.2.3 <2.0.0"
    text = re.sub(r"(?<=[0-9xX*])(?=[<>=~^])", " ", text)
    # ">= 1.2.3" -> ">=1.2.3"
    text = re.sub(r"([<>]=?|[=~^]) ", r"\1", text)

    tokens = text.split(" ")
    comparators: List[_Comparator] = []
    index = 0
    while index < len(tokens):
        token = tokens[index]
        if token == "-":
            raise _Malformed(text)
        if index + 2 < len(tokens) and tokens[index + 1] == "-":
            comparators.extend(_hyphen(token, tokens[index + 2]))
            index += 3
        else:
            comparators.extend(_comparator(token))
            index += 1
    if not comparators:
        raise _Malformed(text)
    return comparators


def _parse_range_set(text: str) -> List[List[_Comparator]]:
    return [_parse_comparator_set(part) for part in text.split("||")]


# --------------------------------------------------------------------------
# public entry point
# --------------------------------------------------------------------------


def _matches(version: _Version, comparators: Sequence[_Comparator]) -> bool:
    for comparator in comparators:
        if not _holds(version, comparator):
            return False

    if version.pre is not None:
        # A prerelease is in scope only when the range explicitly opts in to
        # prereleases of that exact major.minor.patch.
        for _, bound in comparators:
            if bound.pre is not None and bound.core == version.core:
                break
        else:
            return False
    return True


def satisfies(version: str, range_spec: str) -> bool:
    """Return ``True`` when *version* falls inside *range_spec*.

    Malformed versions or ranges yield ``False`` instead of raising.
    """
    if not isinstance(version, str) or not isinstance(range_spec, str):
        return False
    try:
        parsed = _parse_version(version)
        range_set = _parse_range_set(range_spec)
    except _Malformed:
        return False
    return any(_matches(parsed, comparators) for comparators in range_set)
