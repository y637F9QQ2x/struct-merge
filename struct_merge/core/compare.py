"""Compare two structures member by member, and find duplicate and similar structures.

Duplicate search
----------------
:func:`scan_duplicates` sorts structures into disjoint groups of merge candidates:

* **identical**: the same layout, member names and types, where references to
  other structures count as equal when those structures are themselves identical
  (found by partition refinement over the references, so ``struct_2 { struct_3*
  child; }`` and ``struct_7 { struct_8* child; }`` are identical when ``struct_3``
  and ``struct_8`` are);
* **same layout**: the same size, member offsets, sizes and bit fields;
* **similar**: different sizes or member subsets, where every structure of the
  group can be merged with every other one without a layout conflict and the
  evidence says they describe one object: at least two member places agree
  (at least one with the same type), no shared place has incompatible types,
  no member place holds two different real member names across the group
  (generated names such as ``field_8`` are not real names and agree with
  anything, but never count as agreement between real names: ``id`` and ``size``
  at one place keep the group apart whatever else agrees), every two structures
  of the group score at least the threshold (:func:`similarity_score`), so a
  structure without real member names never lets two that contradict each other
  join through it, and two structures whose names
  are both real (not generated like ``struct_3``) are grouped only when their
  names agree (``Point`` and ``Point_1``, not ``Point`` and ``Range``). Similar
  structures are candidates, not proven duplicates: the report shows each
  group's score (its lowest pairwise score) and the members its structures share.
"""

from __future__ import annotations

import heapq
import re
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Iterable, Optional

from .canon import TypeCanon, alias_member, flat_key, flat_members, identity_key, layout_key, shape_key
from .checks import poll_cancelled
from .errors import MergeError
from .limits import (
    MAX_COMPARE_CONFLICTS,
    MAX_COMPARE_PAIR_CHECKS,
    MAX_MERGE_INPUTS,
    MAX_SCAN_STRUCTS,
    MAX_SIMILAR_PAIR_CHECKS,
    MAX_SIMILAR_WORK,
)
from .models import (
    CONFLICT_LAYOUT,
    CONFLICT_NAME,
    CONFLICT_TYPE,
    Member,
    MergeConflict,
    StructDef,
)
from .merge import choose_struct_name
from .naming import is_auto_member_name, is_auto_struct_name, struct_name_stem
from .typeexpr import referenced_names
from .typerank import is_placeholder

__all__ = [
    "GROUP_IDENTICAL",
    "GROUP_KINDS",
    "GROUP_LAYOUT",
    "GROUP_SIMILAR",
    "MIN_AGREEING_MEMBERS",
    "CompareResult",
    "DuplicateGroup",
    "DuplicateScan",
    "compare_structs",
    "duplicate_classes",
    "find_duplicate_groups",
    "layout_signature",
    "referenced_duplicates",
    "scan_duplicates",
    "similarity_score",
]

UNRESOLVED = "unresolved"

GROUP_IDENTICAL = "identical"
GROUP_LAYOUT = "layout"
GROUP_SIMILAR = "similar"
GROUP_KINDS = (GROUP_IDENTICAL, GROUP_LAYOUT, GROUP_SIMILAR)


@dataclass(frozen=True)
class CompareResult:
    """Outcome of :func:`compare_structs`.

    ``matching``: pairs ``(member of a, member of b)`` with the same offset, size,
    type and name. ``conflicts``: pairs that disagree, either at the same offset and
    size (``name``/``type`` conflicts) or by overlapping differently (``layout``).
    ``a_only``/``b_only``: members that no member of the other structure touches.
    ``equivalent``: places that the two structures write differently but that hold
    the same members once inline structures are expanded (``struct { int32_t x;
    int32_t y; } pos`` against ``x`` and ``y`` written out), as ``(members of a,
    members of b)``; their expanded members are compared like any other members
    (they appear in ``matching`` or as ``name`` conflicts), exactly as a merge
    treats them. Padding members are ignored. ``truncated`` is set when a limit
    stopped the comparison early; ``unexamined`` then counts the members (of both
    structures) that the overlap scan did not reach: they are in neither
    ``a_only`` nor ``b_only``, since another member may touch them. ``conflicts``
    then lists at least the differences found. ``same_bases`` is False when the
    base structures differ.
    """

    matching: list = field(default_factory=list)
    conflicts: list = field(default_factory=list)
    a_only: list = field(default_factory=list)
    b_only: list = field(default_factory=list)
    truncated: bool = False
    same_bases: bool = True
    equivalent: list = field(default_factory=list)
    unexamined: int = 0

    @property
    def identical(self) -> bool:
        """True when both hold the same members (written inline on one side and out on the other included)."""
        return not (self.conflicts or self.a_only or self.b_only or self.truncated) and self.same_bases

    @property
    def counted(self) -> int:
        """Members of both structures that the similarity counts."""
        involved_a = {id(c.member_a) for c in self.conflicts}
        involved_b = {id(c.member_b) for c in self.conflicts}
        return 2 * len(self.matching) + len(self.a_only) + len(self.b_only) + len(involved_a) + len(involved_b)

    @property
    def similarity(self) -> float:
        """Share of members (of both structures together) that match exactly, from 0.0 to 1.0."""
        total = self.counted
        if total == 0:
            return 1.0
        return 2 * len(self.matching) / total


class _Item:
    """A member of one side, with its canonical form."""

    __slots__ = ("member", "canon", "index")

    def __init__(self, member: Member, canon: Member, index: int) -> None:
        self.member = member
        self.canon = canon
        self.index = index

    @property
    def start(self) -> int:
        return self.member.bit_start

    @property
    def stop(self) -> int:
        # Zero-size members occupy their offset's byte for overlap purposes.
        if self.member.size == 0:
            return self.member.bit_start + 8
        return self.member.bit_end


def _items(struct: StructDef, aliases: dict) -> list:
    members = struct.data_members
    return [_Item(member, alias_member(member, aliases, clip=True), index) for index, member in enumerate(members)]


def compare_structs(a: StructDef, b: StructDef, canon: Optional[TypeCanon] = None) -> CompareResult:
    """Compare ``a`` with ``b``; members are paired by offset, size and bit field layout.

    References to ``b``'s name inside either structure are treated as references
    to ``a`` (the two are being compared as duplicates of each other). Types are
    compared canonically (``canon``; typedefs are resolved when it has a graph).
    Members that describe the same bytes once inline structures are expanded
    (:func:`.canon.flat_key`, the test a merge uses) are compared member by member
    after the expansion instead of being reported as differences of their own.
    """
    if not isinstance(a, StructDef) or not isinstance(b, StructDef):
        raise MergeError("compare_structs needs two StructDef objects")
    if canon is None:
        canon = TypeCanon()
    aliases = {b.name: a.name} if a.name and b.name and a.name != b.name else {}
    left = _items(a, aliases)
    right = _items(b, aliases)

    queues: dict[tuple, deque] = {}
    for item in right:
        queues.setdefault(layout_key(item.member), deque()).append(item)
    pairs: list[tuple[_Item, _Item]] = []
    for item in left:
        queue = queues.get(layout_key(item.member))
        if queue:
            pairs.append((item, queue.popleft()))

    matching: list[tuple[Member, Member]] = []
    conflicts: list[MergeConflict] = []
    equivalent: list[tuple] = []
    paired_left = {x.index for x, _ in pairs}
    paired_right = {y.index for _, y in pairs}
    pair_set = {(x.index, y.index) for x, y in pairs}
    for x, y in pairs:
        if identity_key(x.canon, canon) == identity_key(y.canon, canon):
            matching.append((x.member, y.member))
        elif shape_key(x.canon, canon) == shape_key(y.canon, canon):
            conflicts.append(MergeConflict(x.member.offset, x.member, y.member, UNRESOLVED, CONFLICT_NAME, 0, 1))
        elif _same_flat([x], [y], canon):
            _compare_flat([x], [y], aliases, canon, matching, conflicts)
            equivalent.append(((x.member,), (y.member,)))
        else:
            conflicts.append(MergeConflict(x.member.offset, x.member, y.member, UNRESOLVED, CONFLICT_TYPE, 0, 1))

    truncated = False
    stopped_at: Optional[int] = None
    touched_left: set[int] = set()
    touched_right: set[int] = set()
    if not (a.is_union or b.is_union):
        overlaps: list[MergeConflict] = []
        links: list[tuple[int, int]] = []
        stopped_at = _overlap_conflicts(
            left, right, pair_set, paired_left, paired_right, overlaps, touched_left, touched_right, links
        )
        truncated = stopped_at is not None
        if not truncated:
            overlaps = _settle_flat_overlaps(
                left, right, links, overlaps, (paired_left, paired_right), aliases, canon,
                (matching, conflicts, equivalent),
            )
        conflicts.extend(overlaps)

    a_only = [x.member for x in left if x.index not in paired_left and x.index not in touched_left]
    b_only = [y.member for y in right if y.index not in paired_right and y.index not in touched_right]
    unexamined = 0
    if stopped_at is not None:
        # Every member that ends at or before the bit where the scan stopped was compared with
        # every member it overlaps; one that ends later may be touched by a member never reached.
        examined_a = [member for member in a_only if _bit_stop(member) <= stopped_at]
        examined_b = [member for member in b_only if _bit_stop(member) <= stopped_at]
        unexamined = len(a_only) - len(examined_a) + len(b_only) - len(examined_b)
        a_only, b_only = examined_a, examined_b
    conflicts.sort(
        key=lambda c: (c.offset, c.member_a.offset, c.member_b.offset, c.member_a.name, c.member_b.name, c.kind)
    )
    if len(conflicts) > MAX_COMPARE_CONFLICTS:
        conflicts = conflicts[:MAX_COMPARE_CONFLICTS]
        truncated = True
    matching.sort(key=lambda pair: (pair[0].bit_start, pair[0].size, pair[0].name))
    equivalent.sort(key=lambda pair: (pair[0][0].bit_start, pair[1][0].bit_start))
    bases_a = [(aliases.get(x.name, x.name), x.offset, x.width) for x in a.bases]
    bases_b = [(aliases.get(x.name, x.name), x.offset, x.width) for x in b.bases]
    return CompareResult(matching, conflicts, a_only, b_only, truncated, bases_a == bases_b, equivalent, unexamined)


def _bit_stop(member: Member) -> int:
    """The end bit :class:`_Item` uses for ``member`` (zero-size members occupy their offset's byte)."""
    return member.bit_start + 8 if member.size == 0 else member.bit_end


def _same_flat(left: list, right: list, canon: TypeCanon) -> bool:
    """True when the items ``left`` and ``right`` hold the same members once inline structures are expanded."""
    if not any(item.member.nested is not None for item in left + right):
        return False
    return flat_key([x.canon for x in left], canon) == flat_key([y.canon for y in right], canon)


def _compare_flat(left: list, right: list, aliases: dict, canon: TypeCanon, matching: list, conflicts: list) -> None:
    """Pair the expanded members of ``left`` and ``right`` (equal flat keys) and compare their names."""
    queues: dict[tuple, deque] = {}
    for leaf in flat_members([y.member for y in right]):
        queues.setdefault(shape_key(alias_member(leaf, aliases, clip=True), canon), deque()).append(leaf)
    for leaf in flat_members([x.member for x in left]):
        # The flat keys are equal, so every expanded member has a partner of the same shape.
        other = queues[shape_key(alias_member(leaf, aliases, clip=True), canon)].popleft()
        if leaf.name == other.name:
            matching.append((leaf, other))
        else:
            conflicts.append(MergeConflict(leaf.offset, leaf, other, UNRESOLVED, CONFLICT_NAME, 0, 1))


def _settle_flat_overlaps(
    left: list,
    right: list,
    links: list,
    overlaps: list,
    paired: tuple,
    aliases: dict,
    canon: TypeCanon,
    out: tuple,
) -> list:
    """The layout conflicts of ``overlaps`` that remain once flat-equivalent places are compared member by member.

    ``links[i]`` holds the item indices ``(left, right)`` of ``overlaps[i]``.
    Members linked by overlaps form places; a place whose two sides have the same
    flat key describes the same bytes (an inline structure against its members
    written out). ``paired`` holds the indices paired one to one on each side;
    ``out`` is ``(matching, conflicts, equivalent)``.
    """
    if not links or not any(item.member.nested is not None for item in left + right):
        return overlaps
    paired_left, paired_right = paired
    matching, conflicts, equivalent = out
    parent: dict[tuple, tuple] = {}

    def find(node: tuple) -> tuple:
        while parent.setdefault(node, node) != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for li, ri in links:
        a, b = find((0, li)), find((1, ri))
        if a != b:
            parent[a] = b
    places: dict[tuple, tuple] = {}
    for node in list(parent):
        places.setdefault(find(node), (set(), set()))[node[0]].add(node[1])
    settled: set[tuple] = set()
    for root, (lefts, rights) in places.items():
        if lefts & paired_left or rights & paired_right:
            continue  # part of the place is paired one to one already
        place_left = [left[i] for i in sorted(lefts)]
        place_right = [right[i] for i in sorted(rights)]
        if not _same_flat(place_left, place_right, canon):
            continue
        _compare_flat(place_left, place_right, aliases, canon, matching, conflicts)
        equivalent.append((tuple(x.member for x in place_left), tuple(y.member for y in place_right)))
        settled.add(root)
    if not settled:
        return overlaps
    return [conflict for conflict, (li, _) in zip(overlaps, links) if find((0, li)) not in settled]


def _overlap_conflicts(
    left: list,
    right: list,
    pair_set: set,
    paired_left: set,
    paired_right: set,
    conflicts: list,
    touched_left: set,
    touched_right: set,
    links: list,
) -> Optional[int]:
    """Record ``layout`` conflicts for overlapping members; the bit where a limit stopped the scan, else None.

    Overlap is decided bit by bit, so bit fields in disjoint bits of one byte do
    not conflict. ``links`` receives the item indices ``(left, right)`` of every
    recorded conflict, in the same order. When a limit is hit, every member that
    ends at or before the returned bit has been checked against all members it
    overlaps (they all start before it, so they were reached).
    """
    events = sorted(
        [(item.start, 0, item.index) for item in left] + [(item.start, 1, item.index) for item in right]
    )
    active: tuple[list, list] = ([], [])  # heaps of (stop, index) per side
    checks = 0
    found = 0
    for start, side, index in events:
        for heap in active:
            while heap and heap[0][0] <= start:
                heapq.heappop(heap)
        item = (left if side == 0 else right)[index]
        for _, other_index in active[1 - side]:
            checks += 1
            if checks > MAX_COMPARE_PAIR_CHECKS:
                return start
            li, ri = (index, other_index) if side == 0 else (other_index, index)
            if (li, ri) in pair_set or (li in paired_left and ri in paired_right):
                continue
            x, y = left[li], right[ri]
            conflicts.append(
                MergeConflict(max(x.member.offset, y.member.offset), x.member, y.member, UNRESOLVED, CONFLICT_LAYOUT, 0, 1)
            )
            links.append((li, ri))
            touched_left.add(li)
            touched_right.add(ri)
            found += 1
            if found > MAX_COMPARE_CONFLICTS:
                return start
        heapq.heappush(active[side], (item.stop, index))
    return None


# ----------------------------------------------------------- duplicate groups


@dataclass(frozen=True)
class DuplicateGroup:
    """Structures that are merge candidates for each other.

    ``kind`` is one of :data:`GROUP_KINDS`; ``exact`` is True for identical
    groups. ``size`` is the largest size and ``min_size`` the smallest;
    ``member_count`` is the largest number of data members. ``identical`` lists
    the subsets of two or more structures that are identical to each other (only
    for groups that are not identical as a whole). For similar groups, ``score``
    is the lowest similarity (0.0 to 1.0, :func:`similarity_score`) of any two of
    its structures (its weakest link) and ``shared`` lists ``(member, count)`` for every
    member place found in more than one of its structures: a representative member
    (with a real name when one has it) and the number of structures that have a
    member there.
    """

    names: list
    size: int
    member_count: int
    exact: bool
    kind: str = ""
    min_size: int = -1
    identical: tuple = ()
    score: Optional[float] = None
    shared: tuple = ()

    def __post_init__(self) -> None:
        kind = self.kind or (GROUP_IDENTICAL if self.exact else GROUP_LAYOUT)
        if kind not in GROUP_KINDS:
            raise MergeError(f"unknown duplicate group kind {kind!r}")
        object.__setattr__(self, "kind", kind)
        if self.min_size < 0:
            object.__setattr__(self, "min_size", self.size)
        if self.score is not None and (
            isinstance(self.score, bool) or not isinstance(self.score, (int, float)) or not 0.0 <= self.score <= 1.0
        ):
            raise MergeError("a group's similarity score must be a number from 0 to 1")


@dataclass(frozen=True)
class DuplicateScan:
    """Result of :func:`scan_duplicates`: disjoint groups, numbered by position (1, 2, ...)."""

    groups: list
    scanned: int
    truncated: bool = False
    """True when the similarity search stopped early (some similar structures may be missing)."""
    similar: bool = True
    """Whether similar (not only identical or same-layout) structures were searched for."""

    def counts(self) -> dict:
        result = {kind: 0 for kind in GROUP_KINDS}
        for group in self.groups:
            result[group.kind] += 1
        return result


# Stands for "the structure itself" and "some other structure". U+FDD0/U+FDD1 are
# Unicode noncharacters, so no real type name contains them.
_SELF = "﷐self﷐"
_MIN_SIMILAR_MEMBERS = 2
"""Structures with fewer members are grouped only with structures of the same layout."""
MIN_AGREEING_MEMBERS = 2
"""Member places two structures must agree on (compatible types, no contradicting names) to be similar."""
_REF = "﷑ref﷑"


def layout_signature(struct: StructDef) -> tuple:
    """Size, kind, base structure placement and member layout (offsets, sizes, bit fields)."""
    return (
        struct.size,
        struct.is_union,
        tuple(sorted(layout_key(m) for m in struct.data_members)),
        tuple(sorted((b.offset, b.width) for b in struct.bases)),
    )


def _check_structs(structs: Iterable[StructDef], what: str) -> list:
    result = []
    for struct in structs:
        if not isinstance(struct, StructDef):
            raise MergeError(f"{what} needs StructDef objects, not {type(struct).__name__}")
        result.append(struct)
        if len(result) > MAX_SCAN_STRUCTS:
            raise MergeError(f"more than {MAX_SCAN_STRUCTS} structures to scan")
    return result


def _member_refs(member: Member, names: set) -> tuple:
    """Names of structures in ``names`` that ``member`` refers to, in order (type expression only)."""
    if member.type_expr is None:
        return ()
    return tuple(name for name in referenced_names(member.type_expr) if name in names)


def duplicate_classes(
    structs: Iterable[StructDef],
    *,
    exact: bool = True,
    canon: Optional[TypeCanon] = None,
    cancelled: Optional[Callable[[], bool]] = None,
) -> dict:
    """``{name: class number}``: structures in one class are duplicates of each other.

    With ``exact`` the members must have the same names and types; otherwise only
    the layout counts. In both modes references to other structures of the list
    must lead to structures of the same class: the classes are refined until
    that holds (the coarsest stable partition), so linked families of duplicates
    (``struct_2 -> struct_3`` and ``struct_7 -> struct_8``) are recognized together.
    Structures without a name are left out. Classes are numbered in the order in
    which their first structure appears. ``cancelled`` is polled during the
    refinement; :class:`.errors.Cancelled` is raised when it returns True.
    """
    items = [s for s in _check_structs(structs, "duplicate_classes") if s.name]
    if canon is None:
        canon = TypeCanon()
    names = {s.name for s in items}
    initial: dict[str, tuple] = {}
    references: dict[str, tuple] = {}
    for number, struct in enumerate(items):
        poll_cancelled(cancelled, number)
        if struct.name in initial:
            continue
        members = sorted(struct.data_members, key=lambda m: (layout_key(m), m.name))
        if exact:
            keys = []
            for member in members:
                # References to listed structures are compared by class below, not by name.
                mapping = {name: _REF for name in _member_refs(member, names)}
                mapping[struct.name] = _SELF
                keys.append(identity_key(alias_member(member, mapping, clip=True), canon))
            bases = tuple(sorted((b.offset, b.width) for b in struct.bases))
            initial[struct.name] = (struct.size, struct.is_union, tuple(keys), bases)
        else:
            initial[struct.name] = layout_signature(struct)
        references[struct.name] = tuple(_member_refs(m, names) for m in members) + (
            tuple(b.name for b in sorted(struct.bases, key=lambda b: b.offset) if b.name in names),
        )
    return _refine(initial, references, cancelled)


def _refine(initial: dict, references: dict, cancelled: Optional[Callable[[], bool]]) -> dict:
    """The coarsest partition of ``initial``'s keys that refines it and is stable under ``references``.

    Two names stay in one class only while, position by position, their
    references lead to names of the same class. A worklist keeps the work
    near-linear: only names that refer to a name whose class changed are looked
    at again, and when a class splits, its largest part keeps the class number
    (so a name changes class O(log n) times). Each round computes every
    signature from the classes as they were when the round started, and applies
    the splits only at its end. The result is numbered by first appearance in
    ``initial`` (:func:`_number`), exactly like the plain fixpoint iteration.
    """
    cls = _number(initial)
    members: dict[int, set] = {}
    for name, number in cls.items():
        members.setdefault(number, set()).add(name)
    preds: dict[str, set] = {}
    for name, groups in references.items():
        for refs in groups:
            for ref in refs:
                preds.setdefault(ref, set()).add(name)
    next_id = len(members)
    dirty = set(initial)
    polls = 0

    def signature(name: str) -> tuple:
        return tuple(tuple(cls[ref] for ref in refs) for refs in references[name])

    while dirty:
        poll_cancelled(cancelled, polls)
        polls += 1
        by_class: dict[int, dict[tuple, list]] = {}
        for name in dirty:
            poll_cancelled(cancelled, polls)
            polls += 1
            by_class.setdefault(cls[name], {}).setdefault(signature(name), []).append(name)
        moves: list = []
        for number, parts in by_class.items():
            group = members[number]
            dirty_count = sum(len(part) for part in parts.values())
            if dirty_count < len(group):
                # The members that are not dirty share one signature (only references to names whose
                # class changed can change it); the dirty members with that signature stay with them.
                steady = next(name for name in group if name not in dirty)
                stay = parts.pop(signature(steady), [])
                stay_size = len(group) - dirty_count + len(stay)
            else:
                first = max(parts, key=lambda key: len(parts[key]))
                stay = parts.pop(first)
                stay_size = len(stay)
            if not parts:
                continue  # the class does not split
            largest = max(parts, key=lambda key: len(parts[key]))
            if len(parts[largest]) <= stay_size:
                moves.extend((number, part) for part in parts.values())
                continue
            # A part is larger than the members that stay: it keeps the number, everything else moves
            # (the members that stay are then fewer than that part, so listing them is cheap).
            keep = set(parts.pop(largest))
            others: set = set()
            for part in parts.values():
                others.update(part)
            moves.extend((number, part) for part in parts.values())
            moves.append((number, [name for name in group if name not in keep and name not in others]))
        dirty = set()
        for number, part in moves:
            new = next_id
            next_id += 1
            members[number].difference_update(part)
            members[new] = set(part)
            for name in part:
                cls[name] = new
                dirty.update(preds.get(name, ()))
    return _number({name: cls[name] for name in initial})


def _number(keys: dict) -> dict:
    numbers: dict[tuple, int] = {}
    result = {}
    for name in keys:  # insertion order keeps the numbering deterministic
        result[name] = numbers.setdefault(keys[name], len(numbers))
    return result


def find_duplicate_groups(structs: Iterable[StructDef], *, exact: bool = False,
                          canon: Optional[TypeCanon] = None) -> list:
    """Groups of two or more structures that share a layout (or, with ``exact``, everything).

    Structures without data members are never reported (empty or opaque
    structures are not evidence of duplication). Groups and the names inside them
    keep the input order. Identity is decided by :func:`duplicate_classes`.
    """
    items = _check_structs(structs, "find_duplicate_groups")
    candidates = [s for s in items if s.name and s.data_members]
    exact_classes = duplicate_classes(candidates, exact=True, canon=canon)
    groups: dict[object, list[StructDef]] = {}
    for struct in candidates:
        key = exact_classes[struct.name] if exact else layout_signature(struct)
        groups.setdefault(key, []).append(struct)
    result = []
    for members in groups.values():
        if len(members) < 2:
            continue
        is_exact = exact or len({exact_classes[s.name] for s in members}) == 1
        result.append(_group(members, GROUP_IDENTICAL if is_exact else GROUP_LAYOUT, exact_classes))
    return result


def _group(members: list, kind: str, classes: Optional[dict] = None, score: Optional[float] = None,
           shared: tuple = ()) -> DuplicateGroup:
    sizes = [s.size for s in members]
    identical: tuple = ()
    if classes is not None and kind != GROUP_IDENTICAL:
        subsets: dict[int, list[str]] = {}
        for struct in members:
            subsets.setdefault(classes[struct.name], []).append(struct.name)
        identical = tuple(tuple(names) for names in subsets.values() if len(names) > 1)
    return DuplicateGroup(
        [s.name for s in members],
        max(sizes),
        max(len(s.data_members) for s in members),
        kind == GROUP_IDENTICAL,
        kind,
        min(sizes),
        identical,
        score,
        shared,
    )


def _split_identical(members: list, classes: dict) -> list:
    """A same-layout group made only of identical subsets, as those subsets; else the group itself."""
    subsets: dict[int, list[StructDef]] = {}
    for struct in members:
        subsets.setdefault(classes[struct.name], []).append(struct)
    if len(subsets) > 1 and all(len(subset) > 1 for subset in subsets.values()):
        return list(subsets.values())
    return [members]


# -------------------------------------------------------------- similarity

_STRONG, _WEAK, _CLASH = 2, 1, 0
_ANY_AUTO = "﷒"
"""Stands for a generated structure name (``struct_3``) or the structure itself in a type."""
_TYPE_TOKEN = re.compile(r"[A-Za-z_$@?][A-Za-z0-9_$@?]*|[0-9][A-Za-z0-9_]*|\S")
_SIGNED_INT = re.compile(r"u?int(8|16|32|64|128)_t")
_SCALARS = frozenset({
    "int8_t", "int16_t", "int32_t", "int64_t", "int128_t", "float", "double", "long", "bool", "_Bool",
    "void", "wchar_t", "wchar16", "wchar32", "char16_t", "char32_t",
})


def _loose_type(text: str) -> tuple:
    """Tokens of a canonical type text with signedness and generated structure names left out.

    ``uint32_t`` and ``int32_t`` (and plain ``char``) count as one integer type of
    their width; references to generated structures (and to the structure itself)
    become a wildcard that matches any named type (see :func:`_loose_match`).
    """
    tokens = []
    for token in _TYPE_TOKEN.findall(text.replace(_SELF, _ANY_AUTO)):
        integer = _SIGNED_INT.fullmatch(token)
        if integer:
            tokens.append(f"int{integer.group(1)}_t")
        elif token == "char":
            tokens.append("int8_t")
        elif token[0].isalpha() or token[0] in "_$@?":
            tokens.append(_ANY_AUTO if is_auto_struct_name(token) else token)
        else:
            tokens.append(token)
    return tuple(tokens)


def _named_token(token: str) -> bool:
    return token == _ANY_AUTO or ((token[0].isalpha() or token[0] in "_$@?") and token not in _SCALARS)


def _loose_match(a: tuple, b: tuple) -> bool:
    """True when two loose types are the same, a generated structure name standing for any named type."""
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if x == y:
            continue
        if (x == _ANY_AUTO and _named_token(y)) or (y == _ANY_AUTO and _named_token(x)):
            continue
        return False
    return True


class _Place:
    """What the structures of a :class:`_Profile` have at one member layout."""

    __slots__ = ("exact", "loose", "names", "member", "count")

    def __init__(self) -> None:
        self.exact: set = set()
        """Canonical types (placeholders included)."""
        self.loose: set = set()
        """Loose forms (:func:`_loose_type`) of the types that are not placeholders."""
        self.names: set = set()
        """Real (not generated) member names."""
        self.member: Optional[Member] = None
        self.count = 0

    def add(self, member: Member, canonical: Member, canon: TypeCanon) -> None:
        self.exact.add(shape_key(canonical, canon)[4:])
        if not is_placeholder(member):
            self.loose.add((_loose_type(canon.type_key(canonical)), canonical.nested is not None))
        real = not is_auto_member_name(member.name)
        if real:
            self.names.add(member.name)
        if self.member is None or (real and is_auto_member_name(self.member.name)):
            self.member = member

    def absorb(self, other: "_Place") -> None:
        self.exact |= other.exact
        self.loose |= other.loose
        self.names |= other.names
        assert self.member is not None and other.member is not None  # every place holds a member
        if is_auto_member_name(self.member.name) and not is_auto_member_name(other.member.name):
            self.member = other.member
        self.count += other.count

    def relation(self, other: "_Place") -> int:
        """:data:`_STRONG` (a type in common), :data:`_WEAK` (compatible) or :data:`_CLASH`.

        Every type of one side must be compatible with every type of the other
        (not merely one of them), so a group that already holds several types
        here does not accept more and more structures as it grows.
        """
        for a, nested_a in self.loose:
            for b, nested_b in other.loose:
                if nested_a != nested_b or not _loose_match(a, b):
                    return _CLASH
        if self.exact & other.exact:
            return _STRONG
        return _WEAK  # compatible only: a placeholder such as void* on one side, or another signedness

    def names_differ(self, other: "_Place") -> bool:
        """True when both sides have real names here and together more than one."""
        return bool(self.names and other.names and len(self.names | other.names) > 1)


class _Profile:
    """Structures that may become one similar group: their member places and names.

    Starts as one same-layout group (or a single structure) and grows as groups
    are combined.
    """

    __slots__ = ("structs", "is_union", "bases", "places", "stems", "consistent", "singles", "paired")

    def __init__(self, structs: list, canon: TypeCanon, *, fixed: bool = False) -> None:
        self.structs = list(structs)
        self.singles: list = [self] if fixed else [_Profile([s], canon, fixed=True) for s in self.structs]
        """One profile per structure that is never grown (``fixed``), so a join can check every pair
        of structures (:func:`_joinable`); a grown profile shares places with the profile it absorbed."""
        self.paired = len(self.singles) < 2
        """True once every two structures of the profile are known to score at least the threshold
        (:func:`_joinable` checks a same-layout group's own pairs before its first join)."""
        first = structs[0]
        self.is_union = first.is_union
        self.bases = frozenset((b.offset, b.width) for b in first.bases)
        self.places: dict[tuple, _Place] = {}
        self.stems: set[str] = set()
        """Stems (:func:`.naming.struct_name_stem`) of the names that are not generated."""
        for struct in structs:
            if struct.name and not is_auto_struct_name(struct.name):
                self.stems.add(struct_name_stem(struct.name))
            # A pointer to the structure itself agrees with a pointer to the other one.
            aliases = {struct.name: _SELF} if struct.name else {}
            seen: set[tuple] = set()
            for member in struct.data_members:
                if member.size == 0:
                    continue
                key = layout_key(member)
                place = self.places.get(key)
                if place is None:
                    place = self.places[key] = _Place()
                place.add(member, alias_member(member, aliases, clip=True), canon)
                if key not in seen:
                    seen.add(key)
                    place.count += 1
        # A same-layout group whose own structures disagree (int32_t and float at one place, two
        # different real structure names, or a place that holds two different real member names:
        # id against size, x/y against start/end) is listed as such; it is never grown into a
        # similar group. Generated names (field_4) are not real names, so they never outweigh a
        # contradiction elsewhere. A group that already holds as many structures as one merge
        # accepts cannot grow either, so its pairs are not checked.
        self.consistent = len(self.stems) <= 1 and _places_consistent(self.places.values())
        if self.consistent and len(self.singles) > 1:
            self.consistent = len(self.singles) < MAX_MERGE_INPUTS and all(
                _compatible(left, right)
                for i, left in enumerate(self.singles) for right in self.singles[i + 1:]
            )

    @property
    def keys(self):
        return self.places.keys()

    def absorb(self, other: "_Profile") -> None:
        self.singles.extend(other.singles)
        self.structs.extend(other.structs)
        self.stems |= other.stems
        self.paired = self.paired and other.paired
        changed = []
        for key, place in other.places.items():
            mine = self.places.get(key)
            if mine is None:
                self.places[key] = place
            else:
                mine.absorb(place)
                changed.append(mine)
        # The join was checked (:func:`_joinable`), so this holds; it is kept up to date so a
        # profile can never grow past a contradiction even if a caller skips that check.
        self.consistent = (self.consistent and other.consistent and len(self.stems) <= 1
                           and _places_consistent(changed))

    def shared(self) -> tuple:
        """``(member, count)`` for every place that more than one structure has, by offset."""
        return tuple((place.member, place.count) for _, place in sorted(self.places.items()) if place.count > 1)


def _places_consistent(places: Iterable[_Place]) -> bool:
    """True when no place has incompatible types or two different real (not generated) member names."""
    return all(len(place.names) <= 1 and place.relation(place) != _CLASH for place in places)


def _bits(key: tuple) -> tuple:
    offset, size, position, width = key
    start = 8 * offset + position
    return (start, start + width) if width else (8 * offset, 8 * (offset + size))


def _layout_conflict(left, right) -> bool:
    """True when a member layout only in ``left`` overlaps one only in ``right``."""
    only_left = sorted(_bits(k) for k in left - right)
    only_right = sorted(_bits(k) for k in right - left)
    i = j = 0
    while i < len(only_left) and j < len(only_right):
        a, b = only_left[i], only_right[j]
        if a[0] < b[1] and b[0] < a[1]:
            return True
        if a[1] <= b[1]:
            i += 1
        else:
            j += 1
    return False


def _relate(left: _Profile, right: _Profile) -> Optional[tuple]:
    """``(evidence, against, strong, agreeing)`` over the shared member places, or None when they cannot be one.

    None: different kinds or base structure placement, a side whose own
    structures disagree, differently named structures (two different stems among
    the structures that are not generated),
    members that overlap differently, or a shared place whose types are
    incompatible (``double`` against ``char*``; a placeholder such as ``void*`` is
    compatible with anything, signedness is ignored and a generated structure name
    stands for any named type). A shared place counts 1 when a type is the same,
    0.5 when it is only compatible, and against the pair when both sides have real
    member names there and none of them agrees.
    """
    if left.is_union != right.is_union or left.bases != right.bases:
        return None
    if not (left.consistent and right.consistent) or len(left.stems | right.stems) > 1:
        return None
    if _layout_conflict(left.keys, right.keys):
        return None
    small, large = (left, right) if len(left.places) <= len(right.places) else (right, left)
    evidence = against = 0.0
    strong = agreeing = 0
    for key, place in small.places.items():
        other = large.places.get(key)
        if other is None:
            continue
        relation = place.relation(other)
        if relation == _CLASH:
            return None
        if place.names_differ(other):
            against += 1
            continue
        agreeing += 1
        if relation == _STRONG:
            strong += 1
            evidence += 1.0
        else:
            evidence += 0.5
    return evidence, against, strong, agreeing


def similarity_score(a: StructDef, b: StructDef, canon: Optional[TypeCanon] = None) -> Optional[float]:
    """How well ``b`` fits ``a`` as another definition of the same object, from 0.0 to 1.0.

    None when they cannot be merged as one object: a layout conflict
    (overlapping members with different offsets, sizes or bit fields), different
    kinds (structure or union) or base structure placement, fewer than two
    members in one of them, a member place with incompatible types, two
    structures whose names are both real and differ (``Point`` and ``Range``; see
    :func:`.naming.struct_name_stem`), or fewer than :data:`MIN_AGREEING_MEMBERS`
    agreeing member places, at least one of them with the same type. Otherwise:
    the agreeing places weighted by type agreement (1 for the same type, 0.5 when
    one side is a placeholder such as ``void*`` or they differ only in
    signedness), minus one for every place where both have real member names and
    none agrees, divided by the member count of the smaller one.
    """
    if not isinstance(a, StructDef) or not isinstance(b, StructDef):
        raise MergeError("similarity_score needs two StructDef objects")
    if canon is None:
        canon = TypeCanon()
    return _score(_Profile([a], canon, fixed=True), _Profile([b], canon, fixed=True))


def _score(left: _Profile, right: _Profile) -> Optional[float]:
    smaller = min(len(left.places), len(right.places))
    if smaller < _MIN_SIMILAR_MEMBERS:
        return None  # one member is no evidence: too many structures start with an int at 0
    related = _relate(left, right)
    if related is None:
        return None
    evidence, against, strong, agreeing = related
    if agreeing < MIN_AGREEING_MEMBERS or strong == 0:
        return None
    return max(0.0, evidence - against) / smaller


def _compatible(left: _Profile, right: _Profile) -> bool:
    """True when two profiles can be one and no shared place holds two different real member names.

    Agreement elsewhere never outweighs a contradiction: generated names
    (``field_4``) are no evidence that real names agree, so ``id`` against
    ``size`` at the only place with real names keeps the two apart.
    """
    related = _relate(left, right)
    if related is None:
        return False
    _, against, _, _ = related
    return against == 0


class _OutOfWork(Exception):
    """The search for similar structures used up its work budget (raised and caught inside this module)."""


def _charge(budget: Optional[list], amount: int) -> None:
    """Add ``amount`` to ``budget[0]``; :class:`_OutOfWork` when it was used up already."""
    if budget is None:
        return
    if budget[0] > MAX_SIMILAR_WORK:
        raise _OutOfWork()
    budget[0] += amount


def _pair_score(a: _Profile, b: _Profile, cache: dict, budget: Optional[list] = None) -> Optional[float]:
    """:func:`similarity_score` of two single-structure profiles; None when they are not :func:`_compatible`.

    ``cache`` remembers pairs across calls (the profiles outlive the search).
    ``budget`` (``[work done]``) is charged for every pair that is not cached yet.
    """
    pair = (id(a), id(b)) if id(a) < id(b) else (id(b), id(a))
    if pair not in cache:
        _charge(budget, 2 * min(len(a.places), len(b.places)))
        cache[pair] = _score(a, b) if _compatible(a, b) else None
    return cache[pair]


def _joinable(left: _Profile, right: _Profile, cache: dict, threshold: float = 0.5,
              budget: Optional[list] = None) -> Optional[float]:
    """The lowest pairwise score of two groups as one, or None when they cannot be one similar group.

    The groups as a whole must be :func:`_compatible`, and every two structures
    of the joined group must be compatible and score at least ``threshold``
    (:func:`similarity_score`): a structure without real member names agrees
    with any names, so the groups as a whole alone would let it join structures
    whose names contradict each other (``x``/``y`` and ``start``/``end``, or
    ``id`` and ``size``). The pairs inside a same-layout group are checked
    before its first join; later joins only add the pairs across the two groups
    (the pairs inside each were checked when it was formed). The result is
    the lowest score of the pairs checked, so the group's score is the lowest
    score of any two of its structures. ``budget`` (``[work done]``) is charged
    for the comparisons; :class:`_OutOfWork` is raised once it is used up.
    """
    _charge(budget, min(len(left.places), len(right.places)))
    if not _compatible(left, right):
        return None
    lowest: Optional[float] = None
    pairs = [(a, b) for a in left.singles for b in right.singles]
    for side in (left, right):
        if not side.paired:
            pairs.extend((a, b) for i, a in enumerate(side.singles) for b in side.singles[i + 1:])
    for a, b in pairs:
        score = _pair_score(a, b, cache, budget)
        if score is None or score < threshold:
            return None
        lowest = score if lowest is None else min(lowest, score)
    return lowest


def scan_duplicates(
    structs: Iterable[StructDef],
    *,
    canon: Optional[TypeCanon] = None,
    similar: bool = True,
    threshold: float = 0.5,
    cancelled: Optional[Callable[[], bool]] = None,
) -> DuplicateScan:
    """Disjoint groups of merge candidates (see the module documentation).

    Groups are ordered identical, same layout, similar; inside each kind by the
    first structure's position in ``structs``. With ``similar`` (and ``threshold``
    from 0.0 to 1.0: the minimum :func:`similarity_score`) same-layout groups and
    single structures are combined while every structure stays compatible with
    every other one (no layout conflict, no incompatible types, no two different
    real structure names, no member place with two different real member names)
    and every two of them score at least ``threshold``; groups never exceed the
    number of structures one merge accepts. The similarity search stops (and the
    result is marked ``truncated``) after :data:`.limits.MAX_SIMILAR_PAIR_CHECKS`
    pairs or :data:`.limits.MAX_SIMILAR_WORK` compared member places.
    ``cancelled`` is polled during the search; :class:`.errors.Cancelled` is
    raised when it returns True.
    """
    items = _check_structs(structs, "scan_duplicates")
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not 0.0 <= threshold <= 1.0:
        raise MergeError("the similarity threshold must be a number from 0 to 1")
    if canon is None:
        canon = TypeCanon()
    candidates = [s for s in items if s.name and s.data_members]
    seen: set[str] = set()
    unique = []
    for struct in candidates:
        if struct.name not in seen:
            seen.add(struct.name)
            unique.append(struct)
    position = {s.name: index for index, s in enumerate(unique)}
    exact_classes = duplicate_classes(unique, exact=True, canon=canon, cancelled=cancelled)
    by_layout: dict[tuple, list[StructDef]] = {}
    for struct in unique:
        by_layout.setdefault(layout_signature(struct), []).append(struct)
    truncated = False
    parts = [part for members in by_layout.values() for part in _split_identical(members, exact_classes)]
    clusters: list = [(part, None, None) for part in parts]
    if similar:
        profiles = []
        for number, members in enumerate(parts):
            poll_cancelled(cancelled, number)
            profiles.append(_Profile(members, canon))
        clusters, truncated = _combine(profiles, threshold, cancelled=cancelled)
    groups = []
    for cluster, profile, score in clusters:
        members = sorted(cluster, key=lambda s: position[s.name])
        if len(members) < 2:
            continue
        if len({layout_signature(s) for s in members}) > 1:
            assert profile is not None and score is not None  # only the similarity search combines layouts
            groups.append(_group(members, GROUP_SIMILAR, exact_classes, score, profile.shared()))
            continue
        if len({exact_classes[s.name] for s in members}) == 1:
            kind = GROUP_IDENTICAL
        else:
            kind = GROUP_LAYOUT
        groups.append(_group(members, kind, exact_classes))
    order = {kind: index for index, kind in enumerate(GROUP_KINDS)}
    groups.sort(key=lambda g: (order[g.kind], position[g.names[0]]))
    return DuplicateScan(groups, len(items), truncated, similar)


def _combine(units: list, threshold: float, *, cancelled: Optional[Callable[[], bool]] = None) -> tuple:
    """Agglomerate profiles along their best-scoring pairs; returns ``([(structs, profile, score)], truncated)``.

    ``score`` is the lowest :func:`similarity_score` of any two structures of the
    cluster (None for a profile that was not joined with another one); every two
    of them score at least ``threshold`` and no place holds two different real
    member names (:func:`_joinable`). Pairs that share a rarely
    used member layout are scored first, so a limit cuts off the least
    informative pairs. The work is bounded: at most
    :data:`.limits.MAX_SIMILAR_PAIR_CHECKS` distinct pairs are scored, and the
    pairs visited plus the member places compared (here and when groups are
    joined) stay near :data:`.limits.MAX_SIMILAR_WORK`; ``truncated`` is set when
    either limit stopped the search.
    """
    index: dict[tuple, list[int]] = {}
    for number, unit in enumerate(units):
        for key in unit.keys:
            index.setdefault(key, []).append(number)
    buckets = sorted(index.values(), key=lambda bucket: (len(bucket), bucket[0]))
    checked: set[tuple] = set()
    edges = []
    truncated = False
    work = 0
    visits = 0
    for bucket in buckets:
        if len(bucket) < 2:
            continue
        for i, left in enumerate(bucket):
            for right in bucket[i + 1:]:
                poll_cancelled(cancelled, visits)
                visits += 1
                work += 1
                if work > MAX_SIMILAR_WORK:
                    truncated = True
                    break
                pair = (left, right)
                if pair in checked:
                    continue
                if len(checked) >= MAX_SIMILAR_PAIR_CHECKS:
                    truncated = True
                    break
                checked.add(pair)
                work += min(len(units[left].places), len(units[right].places))
                score = _score(units[left], units[right])
                if score is not None and score >= threshold and score > 0:
                    edges.append((-score, left, right))
            if truncated:
                break
        if truncated:
            break
    edges.sort()
    parent = list(range(len(units)))
    weakest: list[Optional[float]] = [None] * len(units)
    pair_scores: dict = {}
    """Pairs of single structures already scored by :func:`_joinable` (the profiles outlive the loop)."""
    budget = [work]

    def find(node: int) -> int:
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for number, (_, left, right) in enumerate(edges):
        poll_cancelled(cancelled, number)
        a, b = find(left), find(right)
        if a == b or len(units[a].structs) + len(units[b].structs) > MAX_MERGE_INPUTS:
            continue
        try:
            lowest = _joinable(units[a], units[b], pair_scores, threshold, budget)
        except _OutOfWork:
            truncated = True
            break
        if lowest is None:
            continue  # the groups agree as a whole, but two of their structures do not
        if a > b:
            a, b = b, a
        parent[b] = a
        units[a].absorb(units[b])
        units[a].paired = True
        weakest[a] = min([lowest] + [s for s in (weakest[a], weakest[b]) if s is not None])
    return [(units[n].structs, units[n], weakest[n]) for n in range(len(units)) if find(n) == n], truncated


# -------------------------------------------------- referenced duplicates


def _slots(struct: StructDef, known: dict) -> list:
    """``((member layout, position), name)`` for every reference to a structure in ``known``."""
    result = []
    for member in struct.data_members:
        if member.type_expr is None:
            continue
        refs = [name for name in referenced_names(member.type_expr) if name in known]
        result.extend(((layout_key(member), position), name) for position, name in enumerate(refs))
    for base in struct.bases:
        if base.name in known:
            result.append(((("base", base.offset), 0), base.name))
    return result


def referenced_duplicates(
    structs: dict,
    names: Iterable[str],
    *,
    canon: Optional[TypeCanon] = None,
    limit: int = MAX_MERGE_INPUTS,
    cancelled: Optional[Callable[[], bool]] = None,
) -> list:
    """``[(target, [target, other, ...])]``: duplicates that the structures ``names`` refer to.

    ``structs`` maps names to every known :class:`StructDef`. Two referenced
    structures are paired when members at the same place of different structures
    being merged refer to them (``struct_2.child -> struct_3``, ``struct_7.child ->
    struct_8``) and they are duplicates by layout (:func:`duplicate_classes`).
    The pairs are followed recursively, so the result also covers what those
    structures refer to. The target of a group is the one the first structure
    refers to (else the one :func:`.merge.choose_struct_name` picks). At most ``limit`` groups are returned; none repeats a name.
    ``cancelled`` is polled; :class:`.errors.Cancelled` is raised when it returns True.
    """
    if not isinstance(structs, dict):
        raise MergeError("referenced_duplicates needs a mapping of structure names")
    group = [name for name in names if name in structs]
    classes = duplicate_classes(list(structs.values()), exact=False, canon=canon, cancelled=cancelled)
    claimed = set(group)
    result: list = []
    queue: deque = deque([group])
    rounds = 0
    while queue and len(result) < limit:
        poll_cancelled(cancelled, rounds)
        rounds += 1
        current = queue.popleft()
        parent: dict[str, str] = {}

        def find(name: str) -> str:
            while parent.setdefault(name, name) != name:
                parent[name] = parent[parent[name]]
                name = parent[name]
            return name

        order: dict[str, None] = {}
        by_slot: dict[tuple, list[str]] = {}
        for name in current:
            for slot, ref in _slots(structs[name], structs):
                if ref in claimed or ref not in classes:
                    continue
                order.setdefault(ref, None)
                by_slot.setdefault(slot, []).append(ref)
        for refs in by_slot.values():
            by_class: dict[int, list[str]] = {}
            for ref in dict.fromkeys(refs):
                by_class.setdefault(classes[ref], []).append(ref)
            for members in by_class.values():
                for other in members[1:]:
                    parent[find(other)] = find(members[0])
        components: dict[str, list[str]] = {}
        for ref in order:
            components.setdefault(find(ref), []).append(ref)
        first = [ref for _, ref in _slots(structs[current[0]], structs)] if current else []
        for members in components.values():
            if len(members) < 2 or len(result) >= limit:
                continue
            members = members[:MAX_MERGE_INPUTS]
            target = next((ref for ref in first if ref in members), None) or choose_struct_name(members)
            unit = [target] + [name for name in members if name != target]
            claimed.update(unit)
            result.append((target, unit))
            queue.append(unit)
    return result
