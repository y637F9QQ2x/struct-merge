"""The structure model: members, structures and merge conflicts.

All classes validate their fields on construction and raise :class:`ModelError`
for invalid values, so every model object that exists is consistent: members lie
inside their structure, nesting is bounded and names fit the limits.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Optional

from .checks import check_bool, check_int, check_text
from .errors import ModelError
from .limits import (
    MAX_MEMBERS,
    MAX_MERGE_INPUTS,
    MAX_NAME_LENGTH,
    MAX_NESTING_DEPTH,
    MAX_STRUCT_SIZE,
    MAX_TEXT_LENGTH,
    MAX_TYPE_TEXT_LENGTH,
)
from .typeexpr import Field, TypeExpr

__all__ = [
    "CONFLICT_BASE",
    "CONFLICT_DUPLICATE_NAME",
    "CONFLICT_INLINE",
    "CONFLICT_KINDS",
    "CONFLICT_LAYOUT",
    "CONFLICT_NAME",
    "CONFLICT_TYPE",
    "BaseRef",
    "Member",
    "MergeConflict",
    "StructDef",
    "classify_conflict",
    "member_expr",
    "split_conflicts",
    "structdef_to_expr",
]

CONFLICT_NAME = "name"
"""Same offset, size and type, different names."""
CONFLICT_TYPE = "type"
"""Same offset and size, different types."""
CONFLICT_LAYOUT = "layout"
"""Overlapping members with different offsets or sizes."""
CONFLICT_DUPLICATE_NAME = "duplicate_name"
"""Two kept members had the same name; one was renamed."""
CONFLICT_BASE = "base"
"""A base structure (C++ inheritance) of a merged input that the result does not keep."""
CONFLICT_INLINE = "inline"
"""Inline structures or unions combined with what describes the same bytes: the same members
written out, or another inline definition at the same place merged member by member."""
CONFLICT_KINDS = (
    CONFLICT_NAME, CONFLICT_TYPE, CONFLICT_LAYOUT, CONFLICT_DUPLICATE_NAME, CONFLICT_BASE, CONFLICT_INLINE,
)

_MAX_ORIGIN_PATH = MAX_NESTING_DEPTH + 1


@dataclass(frozen=True)
class Member:
    """One member of a structure.

    ``size`` is the member's width in bytes (0 for flexible array members).
    ``is_padding`` marks filler members; merging treats them as gaps.
    ``nested`` holds the definition of an inline (anonymous) structure or union.
    ``type_expr`` describes the type structurally (used to find type references).
    ``origin`` records ``(input index, member index, ...)`` for members produced by
    a merge (further indices select members of inline structures); it is not part
    of equality.
    """

    offset: int
    name: str
    type_str: str
    size: int
    is_padding: bool = False
    bit_position: int = 0
    bit_width: int = 0
    nested: Optional["StructDef"] = field(default=None, hash=False)
    type_expr: Optional[TypeExpr] = None
    origin: Optional[tuple] = field(default=None, compare=False, hash=False, repr=False)

    def __post_init__(self) -> None:
        check_int(self.offset, "member offset", 0, MAX_STRUCT_SIZE)
        check_text(self.name, "member name", MAX_NAME_LENGTH)
        check_text(self.type_str, "member type", MAX_TYPE_TEXT_LENGTH)
        check_int(self.size, "member size", 0, MAX_STRUCT_SIZE)
        if self.offset + self.size > MAX_STRUCT_SIZE:
            raise ModelError(f"member {self.name!r} ends past {MAX_STRUCT_SIZE:#x}")
        check_bool(self.is_padding, "is_padding")
        check_int(self.bit_position, "bit position", 0, 7)
        check_int(self.bit_width, "bit width", 0, 8 * MAX_STRUCT_SIZE)
        if self.bit_width:
            if self.bit_position + self.bit_width > 8 * self.size:
                raise ModelError(f"bit field {self.name!r} does not fit its {self.size}-byte storage")
        elif self.bit_position:
            raise ModelError(f"member {self.name!r} has a bit position but no bit width")
        if self.nested is not None:
            if not isinstance(self.nested, StructDef):
                raise ModelError(f"nested must be a StructDef, not {type(self.nested).__name__}")
            if self.nested.size != self.size:
                raise ModelError(
                    f"member {self.name!r} is {self.size} bytes but its inline type is {self.nested.size} bytes"
                )
        if self.type_expr is not None and not isinstance(self.type_expr, TypeExpr):
            raise ModelError(f"type_expr must be a TypeExpr, not {type(self.type_expr).__name__}")
        if self.origin is not None:
            origin = self.origin
            if not (isinstance(origin, tuple) and 2 <= len(origin) <= _MAX_ORIGIN_PATH):
                raise ModelError("origin must be a (structure index, member index, ...) tuple")
            check_int(origin[0], "origin structure index", 0, MAX_MERGE_INPUTS)
            for index in origin[1:]:
                check_int(index, "origin member index", 0, MAX_MEMBERS)

    @property
    def end(self) -> int:
        return self.offset + self.size

    @property
    def is_bitfield(self) -> bool:
        return self.bit_width > 0

    @property
    def bit_start(self) -> int:
        """First bit the member occupies (``8 * offset`` plus the bit position of a bit field)."""
        return 8 * self.offset + self.bit_position

    @property
    def bit_end(self) -> int:
        """Bit after the last one the member occupies."""
        if self.bit_width:
            return self.bit_start + self.bit_width
        return 8 * self.end

    def overlaps(self, other: "Member") -> bool:
        """True when both members occupy at least one common bit (zero-size members occupy none).

        Bit fields occupy only their bits, so ``lo : 4`` and ``hi : 4`` in one byte do
        not overlap.
        """
        if self.size == 0 or other.size == 0:
            return False
        return self.bit_start < other.bit_end and other.bit_start < self.bit_end


@dataclass(frozen=True)
class BaseRef:
    """A base structure (C++ inheritance): the named type and where it lies in the derived one."""

    name: str
    offset: int
    width: int

    def __post_init__(self) -> None:
        check_text(self.name, "base structure name", MAX_NAME_LENGTH, allow_empty=False)
        check_int(self.offset, "base structure offset", 0, MAX_STRUCT_SIZE)
        check_int(self.width, "base structure width", 0, MAX_STRUCT_SIZE)
        if self.offset + self.width > MAX_STRUCT_SIZE:
            raise ModelError(f"the base structure {self.name!r} ends past {MAX_STRUCT_SIZE:#x}")

    @property
    def end(self) -> int:
        return self.offset + self.width


@dataclass(frozen=True)
class StructDef:
    """A structure (or union): name, size in bytes and members.

    ``members`` is stored as a new list; treat it as read-only. Members may
    overlap (bit fields, unions); every member must end inside ``size``.
    ``bases`` lists the base structures (C++ inheritance) as :class:`BaseRef`;
    ``members`` holds only the structure's own members.
    """

    name: str
    size: int
    members: list
    is_union: bool = False
    bases: tuple = ()
    depth: int = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        check_text(self.name, "structure name", MAX_NAME_LENGTH)
        check_int(self.size, "structure size", 0, MAX_STRUCT_SIZE)
        check_bool(self.is_union, "is_union")
        raw = self.members
        if isinstance(raw, (str, bytes, bytearray)) or not isinstance(raw, (list, tuple)):
            raise ModelError(f"members must be a list of Member, not {type(raw).__name__}")
        if len(raw) > MAX_MEMBERS:
            raise ModelError(f"structure {self.name!r} has more than {MAX_MEMBERS} members")
        members = list(raw)
        depth = 1
        for member in members:
            if not isinstance(member, Member):
                raise ModelError(f"members must be Member, not {type(member).__name__}")
            if member.end > self.size:
                raise ModelError(
                    f"member {member.name!r} at {member.offset:#x} ends past the size "
                    f"{self.size:#x} of {self.name!r}"
                )
            if member.nested is not None:
                depth = max(depth, member.nested.depth + 1)
        if depth > MAX_NESTING_DEPTH:
            raise ModelError(f"structure {self.name!r} nests deeper than {MAX_NESTING_DEPTH} levels")
        bases = self.bases
        if isinstance(bases, (str, bytes, bytearray)) or not isinstance(bases, (list, tuple)):
            raise ModelError(f"bases must be a list of BaseRef, not {type(bases).__name__}")
        if len(bases) > MAX_MEMBERS:
            raise ModelError(f"structure {self.name!r} has more than {MAX_MEMBERS} base structures")
        for base in bases:
            if not isinstance(base, BaseRef):
                raise ModelError(f"bases must be BaseRef, not {type(base).__name__}")
            if base.end > self.size:
                raise ModelError(
                    f"the base structure {base.name!r} at {base.offset:#x} ends past the size "
                    f"{self.size:#x} of {self.name!r}"
                )
        object.__setattr__(self, "members", members)
        object.__setattr__(self, "bases", tuple(bases))
        object.__setattr__(self, "depth", depth)

    def __hash__(self) -> int:
        return hash((self.name, self.size, tuple(self.members), self.is_union, self.bases))

    @property
    def data_members(self) -> list:
        """Members that are not padding, sorted by offset."""
        return sorted((m for m in self.members if not m.is_padding), key=_member_order)

    def sorted_members(self) -> list:
        return sorted(self.members, key=_member_order)

    def member_named(self, name: str) -> Optional[Member]:
        for member in self.members:
            if member.name == name:
                return member
        return None


def _member_order(member: Member) -> tuple:
    return (member.offset, member.bit_position, member.size, member.name, member.type_str)


@dataclass(frozen=True)
class MergeConflict:
    """Two members that disagree, and how the disagreement was resolved.

    ``reconciled`` is True when the merge kept everything both members say, so
    nothing was lost: a real name replaced a generated one (``field_8``), another
    spelling of the same type was kept (``DWORD`` for ``uint32_t``), an inline
    structure and the same members written out were taken as one, or inline
    definitions were merged member by member. Such entries are listed apart from
    real conflicts (a dropped member, real name, type or base structure, a union
    made of variants, a renamed duplicate).
    """

    offset: int
    member_a: Member
    member_b: Member
    resolution: str
    kind: str = ""
    """One of :data:`CONFLICT_KINDS`; derived from the members when left empty."""
    source_a: int = -1
    """Index of the merged input ``member_a`` comes from (-1: unknown or inherited)."""
    source_b: int = -1
    """Index of the merged input ``member_b`` comes from (-1: unknown)."""
    reconciled: bool = False
    """Nothing was lost (see the class documentation)."""

    def __post_init__(self) -> None:
        check_int(self.offset, "conflict offset", 0, MAX_STRUCT_SIZE)
        check_bool(self.reconciled, "reconciled")
        if not isinstance(self.member_a, Member) or not isinstance(self.member_b, Member):
            raise ModelError("a conflict is between two Member objects")
        check_text(self.resolution, "conflict resolution", MAX_TEXT_LENGTH)
        check_int(self.source_a, "conflict source", -1, MAX_MERGE_INPUTS)
        check_int(self.source_b, "conflict source", -1, MAX_MERGE_INPUTS)
        kind = self.kind or classify_conflict(self.member_a, self.member_b)
        if kind not in CONFLICT_KINDS:
            raise ModelError(f"unknown conflict kind {kind!r}")
        object.__setattr__(self, "kind", kind)


def split_conflicts(conflicts: Iterable[MergeConflict]) -> tuple:
    """``(real conflicts, reconciled entries)`` of ``conflicts``, each in the given order."""
    real: list[MergeConflict] = []
    reconciled: list[MergeConflict] = []
    for conflict in conflicts:
        if not isinstance(conflict, MergeConflict):
            raise ModelError(f"expected a MergeConflict, not {type(conflict).__name__}")
        (reconciled if conflict.reconciled else real).append(conflict)
    return real, reconciled


def classify_conflict(a: Member, b: Member, type_a: Optional[str] = None, type_b: Optional[str] = None) -> str:
    """``layout``, ``type`` or ``name``; ``type_a``/``type_b`` override the compared type texts."""
    if (a.offset, a.size, a.bit_position, a.bit_width) != (b.offset, b.size, b.bit_position, b.bit_width):
        return CONFLICT_LAYOUT
    left = a.type_str if type_a is None else type_a
    right = b.type_str if type_b is None else type_b
    if left != right or a.nested != b.nested:
        return CONFLICT_TYPE
    return CONFLICT_NAME


def structdef_to_expr(struct: StructDef) -> TypeExpr:
    """A type expression for ``struct``'s definition (padding is left out).

    Base structures come first, as by-value fields marked ``base``.
    """
    if not isinstance(struct, StructDef):
        raise ModelError(f"expected a StructDef, not {type(struct).__name__}")
    fields = [
        Field("", base.offset, TypeExpr.named(base.name, "", base.width), base.name, base=True)
        for base in struct.bases
    ]
    fields += [Field(m.name, m.offset, member_expr(m), m.type_str) for m in struct.data_members]
    if struct.is_union:
        return TypeExpr.union(fields, struct.size)
    return TypeExpr.struct(fields, struct.size)


def member_expr(member: Member) -> TypeExpr:
    """The member's type expression: ``type_expr``, else its inline definition, else an opaque leaf."""
    if member.type_expr is not None:
        return member.type_expr
    if member.nested is not None:
        return structdef_to_expr(member.nested)
    return TypeExpr.leaf(member.type_str, member.size)
