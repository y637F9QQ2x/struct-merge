"""How much a member's type says about the data: used to break ties between conflicting members.

When two members cover the same bytes and the merge policy cannot tell them apart
(the same number of real names, the same width and coverage), the member whose
type carries more information is kept: ``Foo*`` beats ``void*``, a named
structure beats ``int64_t``, ``float`` beats ``uint32_t``, and a sized integer
beats an ``undefined``/``_DWORD``/byte-array placeholder.
"""

from __future__ import annotations

import re
from typing import Optional

from .canon import normalize_type_text
from .limits import MAX_EXPR_DEPTH
from .models import Member
from .typeexpr import KIND_ARRAY, KIND_FUNCTION, KIND_LEAF, KIND_NAMED, KIND_POINTER, KIND_STRUCT, KIND_UNION, TypeExpr

__all__ = [
    "RANK_AGGREGATE",
    "RANK_FLOAT",
    "RANK_FUNCTION",
    "RANK_INTEGER",
    "RANK_PLACEHOLDER",
    "RANK_POINTER_TO_NAMED",
    "RANK_TYPEDEF",
    "RANK_UNKNOWN",
    "is_placeholder",
    "type_specificity",
]

RANK_UNKNOWN = 0
"""No usable type (``?``, empty)."""
RANK_PLACEHOLDER = 1
"""``void*``, ``undefined``, IDA's ``_DWORD``, byte arrays: the tool did not know the type."""
RANK_INTEGER = 2
"""Sized integers and ``char``."""
RANK_FLOAT = 3
"""Floating point, ``bool``, pointers to typed scalars (``char*``, ``int32_t*``)."""
RANK_FUNCTION = 4
"""Functions and function pointers."""
RANK_TYPEDEF = 5
"""Named typedefs (``HANDLE``, ``DWORD``) and pointers to them."""
RANK_POINTER_TO_NAMED = 6
"""Pointers to (and arrays of) named structures, unions, classes and enumerations."""
RANK_AGGREGATE = 7
"""Named structures, unions, classes and enumerations embedded by value, and inline aggregates."""

_AGGREGATE_TAGS = frozenset({"struct", "union", "class", "enum"})
_PLACEHOLDER = re.compile(
    r"void|undefined[0-9]*|_(?:BYTE|WORD|DWORD|QWORD|OWORD|TBYTE|UNKNOWN)|__int(?:8|16|32|64|128)"
    r"|(?:u?int8_t|uint8_t|BYTE|byte|undefined1?|unsigned char)(?:\[[^\]]*\])+",
    re.IGNORECASE,
)
_FLOATING = re.compile(r"float|double|long double|bool|_Bool|float[0-9]+|wchar(?:16|32)?_t|wchar(?:16|32)")
_INTEGER = re.compile(r"u?int(?:8|16|32|64|128)_t|char|signed char|unsigned char|wchar")


_TAGGED = re.compile(r"\b(?:struct|union|class|enum)\s+[^\s*\[\]]")


def _tagged_rank(text: str) -> Optional[int]:
    """The rank of a ``struct``/``union``/``class``/``enum`` text (not a function type), else None."""
    if _TAGGED.search(text) and "(" not in text:
        stripped = text.rstrip()
        return RANK_POINTER_TO_NAMED if stripped.endswith("*") or stripped.endswith("]") else RANK_AGGREGATE
    return None


def _leaf_rank(text: str) -> int:
    # Iterative and bounded: a type text can end in thousands of '*' or '[n]'. Peeling one
    # suffix per step gives the rank of the innermost type; a pointer level maps it through
    # one rule that is idempotent and array levels keep it, so one fold at the end equals
    # the nested folds. Up to MAX_EXPR_DEPTH levels the result is exact; deeper texts are
    # ranked as some named type.
    tagged = _tagged_rank(text)
    if tagged is not None:
        return tagged
    pointer = False
    rank = RANK_TYPEDEF
    for _ in range(MAX_EXPR_DEPTH + 1):
        canonical = normalize_type_text(text)
        if not canonical or canonical == "?":
            rank = RANK_UNKNOWN
            break
        if _PLACEHOLDER.fullmatch(canonical):
            rank = RANK_PLACEHOLDER
            break
        if _FLOATING.fullmatch(canonical):
            rank = RANK_FLOAT
            break
        if _INTEGER.fullmatch(canonical):
            rank = RANK_INTEGER
            break
        if "(" in canonical:
            rank = RANK_FUNCTION
            break
        if canonical.endswith("*"):
            pointer = True
            text = canonical[:-1]
        elif canonical.endswith("]") and "[" in canonical:
            text = canonical[: canonical.rindex("[")]
        else:
            rank = RANK_TYPEDEF  # some other named type printed as text
            break
        tagged = _tagged_rank(text)
        if tagged is not None:
            rank = tagged
            break
    if pointer:
        return RANK_PLACEHOLDER if rank <= RANK_PLACEHOLDER else max(RANK_FLOAT, min(rank, RANK_TYPEDEF))
    return rank


def _expr_rank(expr: TypeExpr) -> int:
    # Iterative: pointer/array chains can be long, and only the innermost type matters.
    pointers = 0
    node: Optional[TypeExpr] = expr
    while node is not None and node.kind in (KIND_POINTER, KIND_ARRAY):
        if node.kind == KIND_POINTER:
            pointers += 1
        node = node.target
    assert node is not None
    kind = node.kind
    if kind == KIND_NAMED:
        if node.tag in _AGGREGATE_TAGS:
            return RANK_POINTER_TO_NAMED if pointers else RANK_AGGREGATE
        return RANK_TYPEDEF
    if kind == KIND_FUNCTION:
        return RANK_FUNCTION
    if kind in (KIND_STRUCT, KIND_UNION):
        return RANK_POINTER_TO_NAMED if pointers else RANK_AGGREGATE
    assert kind == KIND_LEAF
    rank = _leaf_rank(node.name)
    if pointers:
        if rank <= RANK_PLACEHOLDER:
            return RANK_PLACEHOLDER
        return max(RANK_FLOAT, min(rank, RANK_TYPEDEF))
    if expr.kind == KIND_ARRAY and rank == RANK_INTEGER and _PLACEHOLDER.fullmatch(normalize_type_text(node.name) + "[1]"):
        return RANK_PLACEHOLDER  # uint8_t[N]: raw bytes
    return rank


def type_specificity(member: Member) -> int:
    """A rank from :data:`RANK_UNKNOWN` (0) to :data:`RANK_AGGREGATE` (7); higher says more."""
    if member.nested is not None:
        return RANK_AGGREGATE
    if member.type_expr is not None:
        return _expr_rank(member.type_expr)
    return _leaf_rank(member.type_str)


def is_placeholder(member: Member) -> bool:
    """True when the member's type is a placeholder (``void*``, ``undefined``, raw bytes)."""
    return type_specificity(member) <= RANK_PLACEHOLDER
