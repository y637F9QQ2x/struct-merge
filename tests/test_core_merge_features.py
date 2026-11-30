"""Merge behaviour added for real-world inputs: bit fields, typedefs, inline aggregates,
inheritance, individual decisions and referenced duplicates."""

from __future__ import annotations

import pytest

from _builders import m, s
from struct_merge.core.canon import TypeCanon
from struct_merge.core.errors import MergeError
from struct_merge.core.limits import MAX_NESTING_DEPTH
from struct_merge.core.merge import CHOICE_NAME, CHOICE_VARIANT, ClusterChoice, MergePolicy, merge_structs
from struct_merge.core.models import (
    CONFLICT_BASE,
    CONFLICT_INLINE,
    CONFLICT_LAYOUT,
    CONFLICT_NAME,
    CONFLICT_TYPE,
    BaseRef,
    Member,
    StructDef,
)
from struct_merge.core.typeexpr import TypeExpr
from struct_merge.core.typegraph import NamedType, TypeGraph

POLICIES = list(MergePolicy)


def data(struct: StructDef) -> list:
    return [(x.offset, x.name, x.type_str, x.size) for x in struct.data_members]


def ptr_to(name: str, tag: str = "struct") -> TypeExpr:
    return TypeExpr.pointer(TypeExpr.named(name, tag))


# ------------------------------------------------------------------ bit fields


@pytest.mark.parametrize("policy", POLICIES)
def test_bit_fields_in_disjoint_bits_are_both_kept(policy):
    a = s("A", 1, m(0, "lo", "uint8_t", 1, bit_position=0, bit_width=4))
    b = s("B", 1, m(0, "hi", "uint8_t", 1, bit_position=4, bit_width=4))
    merged, conflicts = merge_structs([a, b], policy)
    assert [(x.name, x.bit_position, x.bit_width) for x in merged.data_members] == [("lo", 0, 4), ("hi", 4, 4)]
    assert conflicts == []


def test_overlapping_bits_still_conflict():
    a = s("A", 1, m(0, "lo", "uint8_t", 1, bit_position=0, bit_width=4))
    b = s("B", 1, m(0, "mid", "uint8_t", 1, bit_position=2, bit_width=4))
    merged, conflicts = merge_structs([a, b])
    assert [x.name for x in merged.data_members] == ["lo"]
    assert [(c.kind, c.member_a.name, c.member_b.name) for c in conflicts] == [(CONFLICT_LAYOUT, "lo", "mid")]
    whole = s("C", 1, m(0, "byte", "uint8_t", 1))
    merged, conflicts = merge_structs([whole, b])
    assert [x.name for x in merged.data_members] == ["byte"] and conflicts[0].kind == CONFLICT_LAYOUT


# ----------------------------------------------------------- typedefs and tags


def dword_canon() -> TypeCanon:
    return TypeCanon(TypeGraph([NamedType("DWORD", "typedef", TypeExpr.leaf("unsigned int", 4), 4)]))


@pytest.mark.parametrize("policy", POLICIES)
def test_typedef_spellings_of_one_type_do_not_conflict(policy):
    typed = s("A", 4, Member(0, "flags", "DWORD", 4, type_expr=TypeExpr.named("DWORD")))
    plain = s("B", 4, Member(0, "flags", "uint32_t", 4, type_expr=TypeExpr.leaf("uint32_t", 4)))
    for inputs, source in (([typed, plain], 0), ([plain, typed], 1)):
        merged, conflicts = merge_structs(inputs, policy, canon=dword_canon())
        (member,) = merged.data_members
        assert (member.name, member.type_str, member.origin) == ("flags", "DWORD", (source, 0))  # the named spelling
        (conflict,) = conflicts
        assert conflict.kind == CONFLICT_NAME and conflict.resolution == (
            "kept the type 'DWORD', dropped 'uint32_t' (the same type)"
        )
        assert conflict.source_a == source


def test_struct_tags_and_qualifiers_do_not_conflict():
    a = s("A", 8, Member(0, "p", "struct Foo*", 8, type_expr=ptr_to("Foo")))
    b = s("B", 8, Member(0, "p", "Foo*", 8, type_expr=TypeExpr.pointer(TypeExpr.named("Foo"))))
    c = s("C", 8, m(0, "p", "const char*", 8))
    d = s("D", 8, m(0, "p", "char const *", 8))
    assert merge_structs([a, b], MergePolicy.UNION_ON_CONFLICT)[0].data_members[0].nested is None
    merged, conflicts = merge_structs([c, d], MergePolicy.UNION_ON_CONFLICT)
    assert data(merged) == [(0, "p", "const char*", 8)] and conflicts[0].kind == CONFLICT_NAME


@pytest.mark.parametrize("policy", [MergePolicy.PREFER_NAMED, MergePolicy.PREFER_WIDER])
def test_the_more_specific_type_breaks_ties(policy):
    generic = s("A", 8, Member(0, "next", "void*", 8, type_expr=TypeExpr.pointer(TypeExpr.leaf("void", 0))))
    typed = s("B", 8, Member(0, "next", "struct Foo*", 8, type_expr=ptr_to("Foo")))
    for inputs in ([generic, typed], [typed, generic]):
        merged, conflicts = merge_structs(inputs, policy)
        assert data(merged) == [(0, "next", "struct Foo*", 8)]
        assert "(more specific type)" in conflicts[0].resolution
    raw = s("C", 8, m(0, "value", "int64_t", 8))
    named = s("D", 8, Member(0, "value", "struct Bar", 8, type_expr=TypeExpr.named("Bar", "struct")))
    assert data(merge_structs([raw, named], policy)[0]) == [(0, "value", "struct Bar", 8)]


def test_names_still_win_over_types_when_they_differ():
    generic = s("A", 8, Member(0, "next", "void*", 8, type_expr=TypeExpr.pointer(TypeExpr.leaf("void", 0))))
    typed = s("B", 8, Member(0, "field_0", "struct Foo*", 8, type_expr=ptr_to("Foo")))
    merged, conflicts = merge_structs([generic, typed], MergePolicy.PREFER_NAMED)
    assert data(merged) == [(0, "next", "void*", 8)] and "(more named members)" in conflicts[0].resolution


# ------------------------------------------------------------ inline aggregates


def union_member(offset: int, name: str, *members: Member) -> Member:
    union = StructDef("", max(x.end for x in members), list(members), True)
    return Member(offset, name, "union { ... }", union.size, nested=union)


def struct_member(offset: int, name: str, *members: Member) -> Member:
    inner = StructDef("", max(x.end for x in members), list(members))
    return Member(offset, name, "struct { ... }", inner.size, nested=inner)


@pytest.mark.parametrize("policy", POLICIES)
def test_inline_unions_are_merged_arm_by_arm(policy):
    a = s("A", 8, union_member(0, "u", m(0, "a", "int32_t", 4)), m(4, "n", "int32_t", 4))
    b = s("B", 8, union_member(0, "u", m(0, "a", "int32_t", 4), m(0, "b", "float", 4)), m(4, "n", "int32_t", 4))
    merged, conflicts = merge_structs([a, b], policy)
    u = merged.member_named("u")
    assert u.nested.is_union and [(x.name, x.type_str) for x in u.nested.members] == [("a", "int32_t"), ("b", "float")]
    assert u.type_str == "union { int32_t a; float b; }" and u.origin is None
    assert [x.origin for x in u.nested.members] == [(0, 0, 0), (1, 0, 1)]
    (conflict,) = conflicts
    # Nothing is lost: listed as reconciled, not as a type conflict.
    assert conflict.kind == CONFLICT_INLINE and conflict.reconciled
    assert "merged the inline union definitions of 'u' member by member" in conflict.resolution


def test_inline_structures_are_merged_member_by_member():
    a = s("A", 8, struct_member(0, "s", m(0, "x", "int32_t", 4), m(4, "y", "int32_t", 4)))
    b = s("B", 8, struct_member(0, "s", m(0, "x", "int32_t", 4), m(4, "y", "float", 4)))
    merged, conflicts = merge_structs([a, b], name="A")
    inner = merged.member_named("s").nested
    assert data(inner) == [(0, "x", "int32_t", 4), (4, "y", "float", 4)]
    assert inner.data_members[1].origin == (1, 0, 1)
    inside = [c for c in conflicts if c.resolution.startswith("inside 's':")]
    assert [(c.offset, c.kind, c.source_a, c.source_b) for c in inside] == [(4, CONFLICT_TYPE, 1, 0)]
    assert "kept 'y' (more specific type)" in inside[0].resolution


def test_nested_decisions_and_choices_have_their_own_keys():
    a = s("A", 8, m(0, "head", "int32_t", 4), struct_member(4, "s", m(0, "x", "int32_t", 4)))
    b = s("B", 8, m(0, "head", "int32_t", 4), struct_member(4, "s", m(0, "x", "uint32_t", 4)))
    choices: list = []
    merged, _ = merge_structs([a, b], choices=choices)
    (choice,) = choices
    assert choice.kind == CHOICE_VARIANT and choice.offset == 4 and choice.key[0] == (32,)
    assert choice.default == 0 and choice.chosen == 0 and choice.member == "x"
    picked, conflicts = merge_structs([a, b], decisions={choice.key: 1})
    assert picked.member_named("s").nested.data_members[0].type_str == "uint32_t"
    assert any("chosen individually" in c.resolution for c in conflicts)


def test_an_inline_structure_equals_the_same_members_written_out():
    nested = s("Point3", 16, struct_member(8, "pos", m(0, "x", "int32_t", 4), m(4, "y", "int32_t", 4)))
    flat = s("struct_4", 16, m(8, "field_8", "int32_t", 4), m(12, "field_c", "int32_t", 4))
    for policy in POLICIES:
        merged, conflicts = merge_structs([nested, flat], policy)
        assert [x.name for x in merged.data_members] == ["pos"]
        assert {c.kind for c in conflicts} == {CONFLICT_INLINE}
        assert [c.member_b.name for c in conflicts] == ["field_8", "field_c"]
        assert all(c.reconciled for c in conflicts)  # only generated names were dropped
        assert "describes the same bytes as 'field_8'" in conflicts[0].resolution
    named_flat = s("Flat", 16, m(8, "x", "int32_t", 4), m(12, "y", "int32_t", 4))
    auto_nested = s("struct_5", 16, struct_member(8, "field_8", m(0, "field_0", "int32_t", 4), m(4, "field_4", "int32_t", 4)))
    merged, _ = merge_structs([auto_nested, named_flat], name="struct_5")
    assert [x.name for x in merged.data_members] == ["x", "y"]  # more real names


def test_union_inside_a_deep_inline_structure_respects_the_nesting_limit():
    def chain(leaf: Member, depth: int) -> Member:
        member = leaf
        for level in range(depth):
            member = struct_member(0, f"level{level}", member)
        return member

    a = s("A", 4, chain(m(0, "v", "int32_t", 4), MAX_NESTING_DEPTH - 1))
    b = s("B", 4, chain(m(0, "v", "float", 4), MAX_NESTING_DEPTH - 1))
    assert a.depth == MAX_NESTING_DEPTH
    merged, conflicts = merge_structs([a, b], MergePolicy.UNION_ON_CONFLICT)
    assert merged.depth <= MAX_NESTING_DEPTH
    assert any("union nesting limit reached" in c.resolution for c in conflicts)


# ------------------------------------------------------------------ inheritance


def derived() -> StructDef:
    return StructDef("Derived", 16, [m(8, "x", "int32_t", 4)], bases=(BaseRef("Base", 0, 8),))


VTABLE = Member(0, "vtable", "void**", 8)


def test_members_inside_the_kept_base_are_matched_with_inherited_ones():
    flat = s("struct_5", 16, m(0, "field_0", "void**", 8), m(12, "y", "int32_t", 4))
    merged, conflicts = merge_structs([derived(), flat], inherited=[VTABLE])
    assert merged.bases == (BaseRef("Base", 0, 8),)
    assert data(merged) == [(8, "x", "int32_t", 4), (12, "y", "int32_t", 4)]
    (conflict,) = conflicts
    assert (conflict.kind, conflict.source_a, conflict.source_b) == (CONFLICT_NAME, -1, 1)
    assert conflict.resolution == "kept the inherited name 'vtable', dropped 'field_0'"
    same = s("struct_6", 16, Member(0, "vtable", "void**", 8))
    assert merge_structs([derived(), same], inherited=[VTABLE])[1] == []
    typed = s("struct_7", 16, m(0, "vtable", "int64_t", 8))
    assert "kept the inherited member 'vtable'" in merge_structs([derived(), typed], inherited=[VTABLE])[1][0].resolution


def test_members_overlapping_the_kept_base_are_dropped():
    partial = s("struct_8", 16, m(2, "w", "int16_t", 2))
    _, conflicts = merge_structs([derived(), partial], inherited=[VTABLE])
    assert conflicts[0].kind == CONFLICT_LAYOUT
    assert conflicts[0].resolution == "kept the inherited member 'vtable' of 'Base', dropped 'w'"
    merged, conflicts = merge_structs([derived(), partial])  # without the inherited members
    assert data(merged) == [(8, "x", "int32_t", 4)]
    assert conflicts[0].resolution == "dropped 'w': it lies inside the base structure 'Base'"
    assert conflicts[0].member_a.name == "(base) Base"


def test_bases_of_the_other_inputs_are_reported():
    other = StructDef("struct_9", 16, [m(8, "x", "int32_t", 4)], bases=(BaseRef("Other", 0, 8),))
    _, conflicts = merge_structs([derived(), other])
    (conflict,) = conflicts
    assert conflict.kind == CONFLICT_BASE and (conflict.source_a, conflict.source_b) == (0, 1)
    assert "dropped the base structure 'Other' of 'struct_9'" in conflict.resolution
    plain = StructDef("Plain", 16, [m(8, "x", "int32_t", 4)])
    _, conflicts = merge_structs([plain, other])
    assert conflicts[0].member_a.name == "(no base structure)" and conflicts[0].source_a == -1
    same = StructDef("struct_10", 16, [m(8, "x", "int32_t", 4)], bases=(BaseRef("Base", 0, 8),))
    assert merge_structs([derived(), same])[1] == []
    aliased = StructDef("struct_11", 16, [m(8, "x", "int32_t", 4)], bases=(BaseRef("struct_12", 0, 8),))
    assert merge_structs([derived(), aliased], aliases={"struct_12": "Base"})[1] == []


# --------------------------------------------------------------- filler members


def test_filler_members_of_the_kept_structure_are_restored():
    kept = s("A", 16, m(0, "x", "int32_t", 4), m(4, "Reserved", "uint8_t[0x4]", 4, True), m(8, "y", "int64_t", 8))
    other = s("struct_1", 16, m(0, "x", "int32_t", 4))
    merged, _ = merge_structs([kept, other])
    (pad,) = [x for x in merged.members if x.is_padding]
    assert (pad.offset, pad.name, pad.origin) == (4, "Reserved", (0, 1))
    taken = s("struct_2", 16, m(4, "flags", "uint32_t", 4))
    merged, _ = merge_structs([kept, taken])
    assert [x.name for x in merged.members] == ["x", "flags", "y"]
    clash = s("B", 12, m(0, "_pad", "uint8_t[0x2]", 2, True), m(2, "_pad2", "uint8_t[0x2]", 2, True),
              m(8, "z", "int32_t", 4))
    merged, _ = merge_structs([clash])
    assert [(x.offset, x.name, x.is_padding) for x in merged.members] == [
        (0, "_pad", True), (2, "_pad2", True), (4, "__padding_4", True), (8, "z", False)
    ]


# ------------------------------------------------------ decisions and choices


def conflict_inputs() -> list:
    return [s("Pair", 8, m(0, "lo", "uint32_t", 4), m(4, "hi", "int32_t", 4)), s("struct_3", 8, m(0, "quad", "int64_t", 8))]


def test_choices_describe_every_disagreement():
    for policy, default in ((MergePolicy.PREFER_NAMED, 0), (MergePolicy.PREFER_WIDER, 1), (MergePolicy.UNION_ON_CONFLICT, 2)):
        choices: list = []
        merge_structs(conflict_inputs(), policy, choices=choices)
        (choice,) = choices
        assert isinstance(choice, ClusterChoice) and choice.kind == CHOICE_VARIANT
        assert choice.options == (
            "Pair: lo: uint32_t @ 0x0, hi: int32_t @ 0x4", "struct_3: quad: int64_t @ 0x0", "Keep all 2 in an inline union"
        )
        assert (choice.default, choice.chosen, choice.offset, choice.member) == (default, default, 0, "")
        assert choice.key == (
            (), CHOICE_VARIANT, 0, 64, choice.key[4]
        )  # the key does not depend on the policy
    keys = set()
    for policy in POLICIES:
        found: list = []
        merge_structs(conflict_inputs(), policy, choices=found)
        keys.add(found[0].key)
    assert len(keys) == 1


def test_decisions_override_the_policy():
    choices: list = []
    merge_structs(conflict_inputs(), choices=choices)
    key = choices[0].key
    wide, conflicts = merge_structs(conflict_inputs(), decisions={key: 1})
    assert [x.name for x in wide.data_members] == ["quad"]
    assert "(chosen individually)" in conflicts[0].resolution
    union, conflicts = merge_structs(conflict_inputs(), decisions={key: 2})
    assert union.data_members[0].nested.is_union
    assert "with 2 alternatives (chosen individually)" in conflicts[0].resolution
    named, _ = merge_structs(conflict_inputs(), MergePolicy.PREFER_WIDER, decisions={key: 0})
    assert [x.name for x in named.data_members] == ["lo", "hi"]
    for ignored in (5, -1, True, "1", None):
        default, _ = merge_structs(conflict_inputs(), decisions={key: ignored})
        assert [x.name for x in default.data_members] == ["lo", "hi"]


def test_name_choices():
    inputs = [s("A", 4, m(0, "count", "int32_t", 4)), s("B", 4, m(0, "length", "int32_t", 4)),
              s("C", 4, m(0, "field_0", "int32_t", 4))]
    choices: list = []
    merged, _ = merge_structs(inputs, choices=choices)
    (choice,) = choices
    assert choice.kind == CHOICE_NAME and choice.options == ("count (from A)", "length (from B)")
    assert merged.data_members[0].name == "count" and choice.member == "count"
    renamed, conflicts = merge_structs(inputs, decisions={choice.key: 1})
    assert renamed.data_members[0].name == "length"
    assert sorted(c.member_b.name for c in conflicts) == ["count", "field_0"]
    assert merge_structs(inputs[:1] + inputs[2:], choices=(none := []))[0] and none == []


def test_aliases_make_references_to_merged_duplicates_agree():
    a = s("struct_2", 8, Member(0, "child", "struct struct_3*", 8, type_expr=ptr_to("struct_3")))
    b = s("struct_7", 8, Member(0, "child", "struct struct_8*", 8, type_expr=ptr_to("struct_8")))
    merged, conflicts = merge_structs([a, b], aliases={"struct_8": "struct_3"})
    assert conflicts == [] and merged.data_members[0].type_str == "struct struct_3*"
    assert merge_structs([a, b])[1][0].kind == CONFLICT_TYPE


def test_bit_fields_in_union_arms_get_a_storage_type_that_fits():
    packed = s(
        "Packed", 4,
        Member(0, "lo", "uint32_t", 2, False, 0, 10, type_expr=TypeExpr.leaf("uint32_t", 4)),
        Member(1, "hi", "uint32_t", 2, False, 2, 10, type_expr=TypeExpr.leaf("uint32_t", 4)),
    )
    whole = s("struct_4", 4, m(0, "raw", "uint32_t", 4))
    merged, _ = merge_structs([packed, whole], MergePolicy.UNION_ON_CONFLICT)
    arm = merged.data_members[0].nested.members[0].nested
    assert arm.size == 3
    assert [(x.name, x.type_str, x.type_expr.width, x.bit_position, x.bit_width) for x in arm.data_members] == [
        ("lo", "uint16_t", 2, 0, 10), ("hi", "uint16_t", 2, 2, 10)
    ]
    signed = s("Signed", 2, Member(1, "v", "int32_t", 1, False, 0, 4, type_expr=TypeExpr.leaf("int32_t", 4)))
    other = s("struct_5", 2, m(0, "w", "int16_t", 2))
    arm = merge_structs([signed, other], MergePolicy.UNION_ON_CONFLICT)[0].data_members[0].nested.members[0].nested
    assert arm.data_members[0].type_str == "int8_t"


@pytest.mark.parametrize(
    "kwargs, message",
    [
        (dict(aliases=["x"]), "aliases must be a mapping"),
        (dict(aliases={"a": 5}), "aliases must map"),
        (dict(aliases={"a" * 5000: "b"}), "aliases must map"),
        (dict(decisions=[1]), "decisions must be a mapping"),
        (dict(choices=()), "choices must be a list"),
        (dict(canon="graph"), "canon must be a TypeCanon"),
        (dict(inherited="vtable"), "inherited must be a list"),
        (dict(inherited=5), "inherited must be a list"),
        (dict(inherited=["vtable"]), "inherited members must be Member"),
    ],
)
def test_argument_validation(kwargs, message):
    with pytest.raises(MergeError, match=message):
        merge_structs(conflict_inputs(), **kwargs)


def test_inherited_member_limit(monkeypatch):
    from struct_merge.core import merge as merge_module

    monkeypatch.setattr(merge_module, "MAX_TOTAL_MEMBERS", 1)
    with pytest.raises(MergeError, match="inherited members"):
        merge_structs([s("A", 0)], inherited=[VTABLE, VTABLE])


def test_empty_aliases_are_ignored():
    merged, _ = merge_structs(conflict_inputs(), aliases={"": "x", "same": "same"})
    assert merged.name == "Pair"


def test_conflicts_name_their_sources():
    inputs = [s("A", 8, m(0, "x", "int32_t", 4)), s("B", 8, m(0, "x", "int64_t", 8)),
              s("C", 8, m(4, "x", "int32_t", 4))]
    _, conflicts = merge_structs(inputs, MergePolicy.PREFER_WIDER)
    assert {(c.source_a, c.source_b) for c in conflicts} == {(1, 0), (1, 2)}
    _, renames = merge_structs([s("A", 16, m(0, "count", "int32_t", 4)), s("B", 16, m(8, "count", "int64_t", 8))])
    assert (renames[0].source_a, renames[0].source_b) == (0, 1)
