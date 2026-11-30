"""Merge results tell real conflicts (something lost) from reconciled differences (nothing lost)."""

from __future__ import annotations

import pytest

from _builders import m, s
from struct_merge.core.canon import TypeCanon
from struct_merge.core.errors import ModelError
from struct_merge.core.merge import MergePolicy, merge_structs
from struct_merge.core.models import (
    CONFLICT_INLINE,
    CONFLICT_KINDS,
    CONFLICT_LAYOUT,
    CONFLICT_NAME,
    CONFLICT_TYPE,
    BaseRef,
    Member,
    MergeConflict,
    StructDef,
    split_conflicts,
)
from struct_merge.core.typeexpr import TypeExpr
from struct_merge.core.typegraph import NamedType, TypeGraph


def inline(offset: int, name: str, *members: Member, union: bool = False) -> Member:
    inner = StructDef("", max(x.end for x in members), list(members), union)
    return Member(offset, name, "union { ... }" if union else "struct { ... }", inner.size, nested=inner)


def summary(conflicts: list) -> list:
    return [(c.kind, c.member_b.name, c.reconciled) for c in conflicts]


def test_real_names_over_generated_ones_are_reconciled():
    node = s("Node", 16, m(0, "count", "int32_t", 4), m(8, "next", "int64_t", 8))
    auto = s("struct_2", 16, m(0, "field_0", "int32_t", 4), m(8, "", "int64_t", 8))
    _, conflicts = merge_structs([node, auto], name="Node")
    assert summary(conflicts) == [(CONFLICT_NAME, "field_0", True), (CONFLICT_NAME, "", True)]
    real, reconciled = split_conflicts(conflicts)
    assert real == [] and reconciled == conflicts


def test_a_dropped_real_name_is_a_real_conflict():
    a = s("A", 8, m(0, "count", "int32_t", 4))
    b = s("B", 8, m(0, "total", "int32_t", 4))
    _, conflicts = merge_structs([a, b])
    assert summary(conflicts) == [(CONFLICT_NAME, "total", False)]


def test_another_spelling_of_the_same_type_is_reconciled():
    canon = TypeCanon(TypeGraph([NamedType("DWORD", "typedef", TypeExpr.leaf("uint32_t", 4), 4)]))
    a = s("A", 4, Member(0, "flags", "uint32_t", 4, type_expr=TypeExpr.leaf("uint32_t", 4)))
    b = s("B", 4, Member(0, "flags", "DWORD", 4, type_expr=TypeExpr.named("DWORD")))
    merged, conflicts = merge_structs([a, b], canon=canon)
    assert merged.data_members[0].type_str == "DWORD"
    (conflict,) = conflicts
    assert conflict.reconciled and "(the same type)" in conflict.resolution


def test_inline_and_flat_forms_are_reconciled_unless_real_names_are_lost():
    nested = s("A", 16, inline(8, "pos", m(0, "x", "int32_t", 4), m(4, "y", "int32_t", 4)))
    same_names = s("B", 16, m(8, "x", "int32_t", 4), m(12, "y", "int32_t", 4))
    _, conflicts = merge_structs([nested, same_names])
    assert summary(conflicts) == [(CONFLICT_INLINE, "x", True), (CONFLICT_INLINE, "y", True)]
    other_names = s("C", 16, m(8, "left", "int32_t", 4), m(12, "y", "int32_t", 4))
    _, conflicts = merge_structs([nested, other_names])
    assert summary(conflicts) == [(CONFLICT_INLINE, "left", False), (CONFLICT_INLINE, "y", True)]
    # The written-out form wins when it has more real names; the inline one's generated names are lost only.
    auto_nested = s("struct_5", 16, inline(8, "field_8", m(0, "field_0", "int32_t", 4), m(4, "y", "int32_t", 4)))
    flat = s("Flat", 16, m(8, "x", "int32_t", 4), m(12, "y", "int32_t", 4), m(0, "n", "int64_t", 8))
    merged, conflicts = merge_structs([auto_nested, flat], name="struct_5")
    assert [x.name for x in merged.data_members] == ["n", "x", "y"]
    assert all(c.reconciled for c in conflicts)


@pytest.mark.parametrize("policy", list(MergePolicy))
def test_inline_definitions_merged_member_by_member(policy):
    a = s("A", 8, inline(0, "u", m(0, "a", "int32_t", 4), union=True))
    b = s("B", 8, inline(0, "field_0", m(0, "a", "int32_t", 4), m(0, "b", "float", 4), union=True))
    merged, conflicts = merge_structs([a, b], policy)
    assert merged.data_members[0].name == "u"
    (conflict,) = conflicts
    assert (conflict.kind, conflict.reconciled) == (CONFLICT_NAME, True)
    assert "kept the name 'u', dropped 'field_0'; the inline union definitions were merged" in conflict.resolution
    c = s("C", 8, inline(0, "v", m(0, "a", "int32_t", 4), m(0, "b", "float", 4), union=True))
    (conflict,) = merge_structs([a, c], policy)[1]
    assert (conflict.kind, conflict.reconciled) == (CONFLICT_NAME, False)  # the real name 'v' is dropped


def test_inherited_and_zero_size_names():
    derived = StructDef("Derived", 16, [m(8, "x", "int32_t", 4)], bases=(BaseRef("Base", 0, 8),))
    vtable = Member(0, "vtable", "void**", 8)
    _, conflicts = merge_structs([derived, s("struct_5", 16, m(0, "field_0", "void**", 8))], inherited=[vtable])
    assert summary(conflicts) == [(CONFLICT_NAME, "field_0", True)]
    _, conflicts = merge_structs([derived, s("struct_6", 16, m(0, "table", "void**", 8))], inherited=[vtable])
    assert summary(conflicts) == [(CONFLICT_NAME, "table", False)]
    _, conflicts = merge_structs([derived, s("struct_7", 16, m(0, "field_0", "int64_t", 8))], inherited=[vtable])
    assert summary(conflicts) == [(CONFLICT_TYPE, "field_0", False)]  # the member's type is dropped
    a = s("A", 4, m(4, "tail", "char[0x0]", 0))
    _, conflicts = merge_structs([a, s("B", 4, m(4, "field_4", "char[0x0]", 0))])
    assert summary(conflicts) == [(CONFLICT_NAME, "field_4", True)]
    _, conflicts = merge_structs([a, s("C", 4, m(4, "rest", "char[0x0]", 0))])
    assert summary(conflicts) == [(CONFLICT_NAME, "rest", False)]


def test_losing_variants_keep_reconciled_names_apart_from_real_losses():
    # One cluster (quad overlaps both halves) with three variants; the two named halves win.
    a = s("A", 8, m(0, "lo", "int32_t", 4), m(4, "hi", "int32_t", 4))
    b = s("B", 8, m(0, "quad", "int64_t", 8))
    c = s("C", 8, m(0, "field_0", "int32_t", 4), m(4, "h", "float", 4))
    _, conflicts = merge_structs([a, b, c], MergePolicy.PREFER_NAMED)
    assert sorted(summary(conflicts)) == [
        (CONFLICT_LAYOUT, "quad", False), (CONFLICT_NAME, "field_0", True), (CONFLICT_TYPE, "h", False),
    ]
    _, conflicts = merge_structs([a, b, c], MergePolicy.UNION_ON_CONFLICT)
    assert conflicts and not any(c.reconciled for c in conflicts)  # the layout changed: a union of the variants


def test_conflict_model():
    a, b = m(0, "a", "int32_t", 4), m(0, "b", "int32_t", 4)
    assert CONFLICT_INLINE in CONFLICT_KINDS
    assert MergeConflict(0, a, b, "x").reconciled is False
    assert MergeConflict(0, a, b, "x", reconciled=True).reconciled is True
    with pytest.raises(ModelError):
        MergeConflict(0, a, b, "x", reconciled=1)  # type: ignore[arg-type]
    with pytest.raises(ModelError):
        split_conflicts(["x"])  # type: ignore[list-item]
    real, reconciled = split_conflicts([MergeConflict(0, a, b, "1"), MergeConflict(0, a, b, "2", reconciled=True)])
    assert [c.resolution for c in real] == ["1"] and [c.resolution for c in reconciled] == ["2"]
