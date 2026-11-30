from __future__ import annotations

import pytest

from _builders import m, s
from struct_merge.core import compare as compare_module
from struct_merge.core.compare import CompareResult, compare_structs, find_duplicate_groups, layout_signature
from struct_merge.core.errors import MergeError
from struct_merge.core.models import CONFLICT_LAYOUT, CONFLICT_NAME, CONFLICT_TYPE, Member, StructDef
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
