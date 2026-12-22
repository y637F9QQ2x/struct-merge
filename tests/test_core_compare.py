from __future__ import annotations

import os
import random
import time

import pytest

from _builders import m, random_struct, s
from struct_merge.core import compare as compare_module
from struct_merge.core.canon import TypeCanon, alias_member, identity_key, layout_key
from struct_merge.core.compare import (
    GROUP_LAYOUT,
    CompareResult,
    compare_structs,
    duplicate_classes,
    find_duplicate_groups,
    layout_signature,
    referenced_duplicates,
    scan_duplicates,
)
from struct_merge.core.errors import Cancelled, MergeError
from struct_merge.core.models import CONFLICT_LAYOUT, CONFLICT_NAME, CONFLICT_TYPE, BaseRef, Member, StructDef
from struct_merge.core.typeexpr import TypeExpr


def test_identical_structures():
    a = s("A", 16, m(0, "x", "int32_t", 4), m(8, "p", "void*", 8))
    b = s("B", 16, m(0, "x", "int32_t", 4), m(8, "p", "void*", 8))
    result = compare_structs(a, b)
    assert result.identical and result.similarity == 1.0
    assert [(x.name, y.name) for x, y in result.matching] == [("x", "x"), ("p", "p")]
    assert result.conflicts == [] and result.a_only == [] and result.b_only == []


def test_name_type_and_layout_conflicts():
    a = s(
        "A", 24,
        m(0, "count", "int32_t", 4),
        m(4, "flags", "uint32_t", 4),
        m(8, "value", "int64_t", 8),
        m(16, "only_a", "int32_t", 4),
    )
    b = s(
        "B", 24,
        m(0, "field_0", "int32_t", 4),
        m(4, "flags", "int32_t", 4),
        m(8, "lo", "int32_t", 4),
        m(12, "hi", "int32_t", 4),
        m(20, "only_b", "int32_t", 4),
    )
    result = compare_structs(a, b)
    kinds = [(c.offset, c.kind, c.member_a.name, c.member_b.name) for c in result.conflicts]
    assert kinds == [
        (0, CONFLICT_NAME, "count", "field_0"),
        (4, CONFLICT_TYPE, "flags", "flags"),
        (8, CONFLICT_LAYOUT, "value", "lo"),
        (12, CONFLICT_LAYOUT, "value", "hi"),
    ]
    assert all(c.resolution == "unresolved" for c in result.conflicts)
    assert [x.name for x in result.a_only] == ["only_a"] and [y.name for y in result.b_only] == ["only_b"]
    assert result.matching == [] and not result.identical
    assert 0.0 <= result.similarity < 1.0


def test_padding_is_ignored_and_zero_size_members_compare_at_their_offset():
    a = s("A", 12, m(0, "x", "int32_t", 4), m(4, "_pad", "uint8_t[0x4]", 4, True), m(8, "tail", "char[0x0]", 0))
    b = s("B", 12, m(0, "x", "int32_t", 4), m(8, "y", "int32_t", 4))
    result = compare_structs(a, b)
    assert [(x.name, y.name) for x, y in result.matching] == [("x", "x")]
    assert [(c.kind, c.member_a.name, c.member_b.name) for c in result.conflicts] == [(CONFLICT_LAYOUT, "tail", "y")]
    assert result.a_only == [] and result.b_only == []


def test_self_references_are_equivalent():
    pointer_a = TypeExpr.pointer(TypeExpr.named("struct_1", "struct"))
    pointer_b = TypeExpr.pointer(TypeExpr.named("struct_2", "struct"))
    a = s("struct_1", 8, Member(0, "next", "struct struct_1*", 8, type_expr=pointer_a))
    b = s("struct_2", 8, Member(0, "next", "struct struct_2*", 8, type_expr=pointer_b))
    assert compare_structs(a, b).identical
    c = s("struct_3", 8, Member(0, "next", "struct struct_9*", 8))
    assert compare_structs(a, c).conflicts[0].kind == CONFLICT_TYPE


def test_overlap_inside_one_side_is_not_a_conflict_when_both_sides_agree():
    a = s("A", 8, m(0, "lo", "int32_t", 4), m(0, "whole", "int64_t", 8))
    b = s("B", 8, m(0, "lo", "int32_t", 4), m(0, "whole", "int64_t", 8))
    result = compare_structs(a, b)
    assert result.identical and len(result.matching) == 2


def test_unions_are_compared_as_member_sets():
    a = s("U1", 8, m(0, "i", "int32_t", 4), m(0, "q", "int64_t", 8), union=True)
    b = s("U2", 8, m(0, "i", "int32_t", 4), m(0, "d", "double", 8), union=True)
    result = compare_structs(a, b)
    assert [(x.name, y.name) for x, y in result.matching] == [("i", "i")]
    assert [(c.kind, c.member_a.name, c.member_b.name) for c in result.conflicts] == [(CONFLICT_TYPE, "q", "d")]
    c = s("U3", 8, m(0, "f", "float", 4), union=True)
    other = compare_structs(a, c)
    assert other.conflicts[0].kind == CONFLICT_TYPE  # int32_t i vs float f at the same place
    assert [x.name for x in other.a_only] == ["q"]


def test_bit_fields_are_paired_by_bit_layout():
    a = s("A", 4, m(0, "lo", "uint32_t", 4, bit_width=4), m(0, "hi", "uint32_t", 4, bit_position=4, bit_width=4))
    b = s("B", 4, m(0, "lo", "uint32_t", 4, bit_width=4), m(0, "hi", "uint32_t", 4, bit_position=4, bit_width=4))
    assert compare_structs(a, b).identical
    c = s("C", 4, m(0, "lo", "uint32_t", 4, bit_width=8))
    result = compare_structs(a, c)
    assert {conflict.kind for conflict in result.conflicts} == {CONFLICT_LAYOUT}


def test_limits_mark_the_result_truncated(monkeypatch):
    a = s("A", 64, *[m(0, f"a{i}", "uint8_t[0x40]", 64) for i in range(30)])
    b = s("B", 64, *[m(i, f"b{i}", "char", 1) for i in range(64)])
    monkeypatch.setattr(compare_module, "MAX_COMPARE_CONFLICTS", 10)
    result = compare_structs(a, b)
    assert result.truncated and len(result.conflicts) == 10 and not result.identical
    monkeypatch.setattr(compare_module, "MAX_COMPARE_CONFLICTS", 100000)
    monkeypatch.setattr(compare_module, "MAX_COMPARE_PAIR_CHECKS", 5)
    assert compare_structs(a, b).truncated



def test_a_truncated_comparison_lists_no_unexamined_member_as_only_in_one(monkeypatch):
    a = s("A", 64, m(0, "x", "uint8_t[0x40]", 64))
    b = s("B", 64, *[m(i, f"b{i}", "char", 1) for i in range(64)])
    full = compare_structs(a, b)
    assert not full.truncated and full.b_only == [] and full.unexamined == 0  # x overlaps every b member
    monkeypatch.setattr(compare_module, "MAX_COMPARE_PAIR_CHECKS", 5)
    result = compare_structs(a, b)
    # The scan stopped at b5; b5 to b63 were never compared with x, so they are not "only in B".
    assert result.truncated and len(result.conflicts) == 5
    assert result.b_only == [] and result.a_only == [] and result.unexamined == 59
    # Members that end before the stop are still listed: nothing that could overlap them was skipped.
    c = s("C", 72, m(0, "x", "uint8_t[0x40]", 64), m(64, "c", "int64_t", 8))
    d = s("D", 80, m(72, "only_d", "int64_t", 8), *[m(i, f"d{i}", "char", 1) for i in range(64)])
    result = compare_structs(c, d)
    assert result.truncated and result.unexamined == 59 + 2  # c and only_d end after the stop as well


def test_truncated_comparisons_never_misreport_members(monkeypatch):
    rng = random.Random(23)
    for _ in range(300):
        a = random_struct(rng, "A", count=rng.randrange(1, 12))
        b = random_struct(rng, "B", count=rng.randrange(1, 12))
        full = compare_structs(a, b)
        for limit in (0, 1, 3, 8):
            monkeypatch.setattr(compare_module, "MAX_COMPARE_PAIR_CHECKS", limit)
            result = compare_structs(a, b)
            monkeypatch.undo()
            if not result.truncated:
                assert result.unexamined == 0 and result.a_only == full.a_only and result.b_only == full.b_only
                continue
            # Every member listed as only in one structure really is; the rest are counted as unexamined.
            assert {id(x) for x in result.a_only} <= {id(x) for x in full.a_only}
            assert {id(y) for y in result.b_only} <= {id(y) for y in full.b_only}
            assert len(result.a_only) + len(result.b_only) + result.unexamined >= len(full.a_only) + len(full.b_only)
            assert not result.identical

def test_compare_needs_structures():
    with pytest.raises(MergeError):
        compare_structs("A", s("B", 0))  # type: ignore[arg-type]
    empty = compare_structs(s("A", 0), s("B", 0))
    assert empty.identical and empty.similarity == 1.0
    assert isinstance(empty, CompareResult)


def test_find_duplicate_groups():
    node1 = s("struct_1", 8, Member(0, "next", "struct_1*", 8))
    node2 = s("struct_2", 8, Member(0, "next", "struct_2*", 8))
    renamed = s("Node", 8, Member(0, "link", "Node*", 8))
    other = s("Other", 8, m(0, "a", "int32_t", 4), m(4, "b", "int32_t", 4))
    other2 = s("Other2", 8, m(0, "c", "float", 4), m(4, "d", "float", 4))
    empty1 = s("Opaque1", 8)
    empty2 = s("Opaque2", 8, m(0, "_pad", "uint8_t[0x8]", 8, True))
    anonymous = s("", 8, Member(0, "next", "x*", 8))
    union = s("U", 8, Member(0, "next", "x*", 8), union=True)
    structs = [node1, other, node2, renamed, other2, empty1, empty2, anonymous, union]

    exact = find_duplicate_groups(structs, exact=True)
    assert [(g.names, g.exact) for g in exact] == [(["struct_1", "struct_2"], True)]
    layout = find_duplicate_groups(structs)
    assert [(g.names, g.size, g.member_count, g.exact) for g in layout] == [
        (["struct_1", "struct_2", "Node"], 8, 1, False),
        (["Other", "Other2"], 8, 2, False),
    ]
    assert find_duplicate_groups([node1, node2])[0].exact
    assert layout_signature(node1) == layout_signature(renamed) != layout_signature(union)
    with pytest.raises(MergeError):
        find_duplicate_groups([node1, "x"])  # type: ignore[list-item]


def test_find_duplicate_groups_scan_limit(monkeypatch):
    monkeypatch.setattr(compare_module, "MAX_SCAN_STRUCTS", 2)
    with pytest.raises(MergeError, match="more than"):
        find_duplicate_groups([StructDef(f"S{i}", 0, []) for i in range(3)])


# ------------------------------------------------- duplicate class refinement


def _old_duplicate_classes(structs, *, exact=True, canon=None) -> dict:
    """The former implementation (refine every class until nothing changes), kept as an oracle."""
    items = [x for x in structs if x.name]
    canon = canon or TypeCanon()
    names = {x.name for x in items}
    initial: dict = {}
    references: dict = {}
    for struct in items:
        if struct.name in initial:
            continue
        members = sorted(struct.data_members, key=lambda y: (layout_key(y), y.name))
        if exact:
            keys = []
            for member in members:
                mapping = {name: compare_module._REF for name in compare_module._member_refs(member, names)}
                mapping[struct.name] = compare_module._SELF
                keys.append(identity_key(alias_member(member, mapping), canon))
            bases = tuple(sorted((b.offset, b.width) for b in struct.bases))
            initial[struct.name] = (struct.size, struct.is_union, tuple(keys), bases)
        else:
            initial[struct.name] = layout_signature(struct)
        references[struct.name] = tuple(compare_module._member_refs(y, names) for y in members) + (
            tuple(b.name for b in sorted(struct.bases, key=lambda b: b.offset) if b.name in names),
        )
    classes = compare_module._number(initial)
    while True:
        refined = {
            name: (classes[name], tuple(tuple(classes[r] for r in refs) for refs in references[name]))
            for name in classes
        }
        renumbered = compare_module._number(refined)
        if len(set(renumbered.values())) == len(set(classes.values())):
            return renumbered
        classes = renumbered


def _pointer(offset: int, name: str, target: str) -> Member:
    return Member(offset, name, f"struct {target}*", 8, type_expr=TypeExpr.pointer(TypeExpr.named(target, "struct")))


def _random_family(rng: random.Random) -> list:
    """Structures made from a few templates whose pointers lead to random names of the set.

    Many share a layout and differ only in where their references lead (cycles, self
    references, references to missing names), names repeat, and some have base structures.
    """
    pool = [f"struct_{i}" for i in range(rng.randrange(1, 16))]
    templates = []
    for _ in range(rng.randrange(1, 4)):
        count = rng.randrange(1, 4)
        members = [Member(8 * i, rng.choice(["next", "data", f"field_{8 * i:x}"]), "", 8) for i in range(count)]
        kinds = [rng.choice(["ptr", "ptr", "int64_t", "double"]) for _ in members]
        templates.append((members, kinds, 8 * count + rng.choice([0, 8])))
    structs = []
    for _ in range(rng.randrange(0, 20)):
        members, kinds, size = rng.choice(templates)
        name = rng.choice(pool + [""])
        built = []
        for member, kind in zip(members, kinds):
            if kind == "ptr":
                built.append(_pointer(member.offset, member.name, rng.choice(pool + ["Missing"])))
            else:
                built.append(Member(member.offset, member.name, kind, 8))
        bases = ()
        if rng.random() < 0.2:
            bases = (BaseRef(rng.choice(pool), 0, rng.choice([0, 8])),)
        structs.append(StructDef(name, size, built, False, bases))
    if rng.random() < 0.3:
        structs.append(random_struct(rng, rng.choice(pool), self_names=pool))
    return structs


def test_refinement_equals_the_fixpoint_iteration():
    rng = random.Random(42)
    canon = TypeCanon()
    for _ in range(600):
        structs = _random_family(rng)
        for exact in (True, False):
            assert duplicate_classes(structs, exact=exact, canon=canon) == _old_duplicate_classes(
                structs, exact=exact, canon=canon
            )


def _chain(count: int, *, ring: bool = False) -> list:
    """``S_0 -> S_1 -> ...``; the last one differs (a chain) or points back to ``S_0`` (a ring, where
    ``S_0`` has a differing member)."""
    structs = []
    for index in range(count):
        target = f"S_{(index + 1) % count}"
        members = [_pointer(0, "next", target), m(8, "v", "int32_t", 4)]
        if not ring and index == count - 1:
            members = [m(0, "next", "int64_t", 8), m(8, "v", "int32_t", 4)]
        if ring and index == 0:
            members = [_pointer(0, "next", target), m(8, "w", "int32_t", 4)]
        structs.append(StructDef(f"S_{index}", 16, members))
    return structs


def test_long_reference_chains_are_refined_quickly():
    small = _chain(200)
    assert duplicate_classes(small) == _old_duplicate_classes(small)
    chain = _chain(5000)
    start = time.perf_counter()
    classes = duplicate_classes(chain)
    elapsed = time.perf_counter() - start
    if os.environ.get("STRUCT_MERGE_PERF") == "1":  # wall-clock benchmark: opt-in
        assert elapsed < 30  # the old refinement needed one pass of every structure per link
    assert sorted(classes.values()) == list(range(5000))  # every link differs: S_i is i links from the end
    assert duplicate_classes(chain, exact=False) == classes
    scan = scan_duplicates(chain)
    assert [(group.kind, len(group.names), group.identical) for group in scan.groups] == [(GROUP_LAYOUT, 5000, ())]
    assert scan.scanned == 5000 and not scan.truncated


def test_rings_are_refined_quickly():
    ring = _chain(2000, ring=True)
    start = time.perf_counter()
    classes = duplicate_classes(ring)
    elapsed = time.perf_counter() - start
    if os.environ.get("STRUCT_MERGE_PERF") == "1":  # wall-clock benchmark: opt-in
        assert elapsed < 30
    assert len(set(classes.values())) == 2000
    assert duplicate_classes(_chain(300, ring=True)) == _old_duplicate_classes(_chain(300, ring=True))
    uniform = [StructDef(f"S_{i}", 16, [_pointer(0, "next", f"S_{(i + 1) % 500}"), m(8, "v", "int32_t", 4)])
               for i in range(500)]
    assert set(duplicate_classes(uniform).values()) == {0}  # every structure of a uniform ring is alike


def _cancel_after(calls: int):
    count = [0]

    def cancelled() -> bool:
        count[0] += 1
        return count[0] > calls

    return cancelled


def test_long_refinements_can_be_cancelled():
    chain = _chain(5000)
    # 20 polls while the structures are read, 20 in the first round, then one every 128 rounds:
    # the 61st poll comes about halfway through the 5000 rounds.
    with pytest.raises(Cancelled):
        duplicate_classes(chain, cancelled=_cancel_after(60))
    with pytest.raises(Cancelled):
        scan_duplicates(chain, cancelled=_cancel_after(60))
    structs = {x.name: x for x in _chain(50)}
    with pytest.raises(Cancelled):
        referenced_duplicates(structs, ["S_0", "S_1"], cancelled=lambda: True)
    assert duplicate_classes(chain[:10], cancelled=lambda: False) == duplicate_classes(chain[:10])
