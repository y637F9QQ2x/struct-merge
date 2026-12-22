from __future__ import annotations

import pytest

from _builders import m, s
from struct_merge.core.errors import MergeError
from struct_merge.core.limits import MAX_MERGE_INPUTS, MAX_NESTING_DEPTH, MAX_TOTAL_MEMBERS, MAX_TYPE_TEXT_LENGTH
from struct_merge.core.merge import MergePolicy, choose_struct_name, merge_structs, render_aggregate
from struct_merge.core.models import (
    CONFLICT_DUPLICATE_NAME,
    CONFLICT_LAYOUT,
    CONFLICT_NAME,
    CONFLICT_TYPE,
    Member,
    StructDef,
)
from struct_merge.core.typeexpr import TypeExpr, referenced_names

POLICIES = list(MergePolicy)


def data(struct: StructDef) -> list:
    return [(x.offset, x.name, x.type_str, x.size) for x in struct.data_members]


def layout(struct: StructDef) -> list:
    return [(x.offset, x.size, x.is_padding) for x in struct.sorted_members()]


# ------------------------------------------------------------------ trivial


@pytest.mark.parametrize("policy", POLICIES)
def test_merging_identical_structures_is_trivial(policy):
    a = s("Foo", 16, m(0, "count", "int32_t", 4), m(8, "next", "void*", 8))
    b = s("struct_7", 16, m(0, "count", "int32_t", 4), m(8, "next", "void*", 8))
    merged, conflicts = merge_structs([a, b], policy)
    assert conflicts == []
    assert merged.name == "Foo" and merged.size == 16 and not merged.is_union
    assert data(merged) == [(0, "count", "int32_t", 4), (8, "next", "void*", 8)]
    assert layout(merged) == [(0, 4, False), (4, 4, True), (8, 8, False)]
    assert [x.origin for x in merged.data_members] == [(0, 0), (0, 1)]


def test_merging_a_single_structure_returns_it_with_explicit_padding():
    a = s("struct_3", 12, m(4, "x", "int32_t", 4))
    merged, conflicts = merge_structs([a])
    assert conflicts == [] and merged.name == "struct_3"
    assert [(x.offset, x.name, x.is_padding) for x in merged.sorted_members()] == [
        (0, "__padding_0", True), (4, "x", False), (8, "__padding_8", True)
    ]


# -------------------------------------------------------------- name conflicts


@pytest.mark.parametrize("policy", POLICIES)
def test_real_names_beat_generated_names_in_every_policy(policy):
    auto = s("struct_1", 16, m(0, "field_0", "void*", 8), m(8, "field_8", "void*", 8))
    named = s("LIST_ENTRY", 16, m(0, "Flink", "void*", 8), m(8, "Blink", "void*", 8))
    merged, conflicts = merge_structs([auto, named], policy)
    assert merged.name == "LIST_ENTRY"
    assert data(merged) == [(0, "Flink", "void*", 8), (8, "Blink", "void*", 8)]
    assert [(c.kind, c.offset, c.member_a.name, c.member_b.name) for c in conflicts] == [
        (CONFLICT_NAME, 0, "Flink", "field_0"),
        (CONFLICT_NAME, 8, "Blink", "field_8"),
    ]
    assert "kept the name 'Flink'" in conflicts[0].resolution
    assert merged.data_members[0].origin == (1, 0)  # the name came from the second input


def test_two_real_names_keep_the_first_input():
    a = s("A", 4, m(0, "count", "int32_t", 4))
    b = s("B", 4, m(0, "length", "int32_t", 4))
    c = s("C", 4, m(0, "length", "int32_t", 4))
    merged, conflicts = merge_structs([a, b, c], name="A")
    assert data(merged) == [(0, "count", "int32_t", 4)]
    assert len(conflicts) == 1 and conflicts[0].member_b.name == "length"  # reported once per name


def test_unnamed_members_count_as_generated():
    a = s("A", 4, m(0, "", "int32_t", 4))
    b = s("B", 4, m(0, "value", "int32_t", 4))
    merged, _ = merge_structs([a, b])
    assert data(merged) == [(0, "value", "int32_t", 4)]


# -------------------------------------------------------------- size conflicts


def size_conflict_inputs():
    narrow = s("A", 8, m(0, "count", "int32_t", 4))
    wide = s("B", 8, m(0, "field_0", "int64_t", 8))
    return narrow, wide


def test_prefer_wider_keeps_the_larger_type():
    merged, conflicts = merge_structs(size_conflict_inputs(), MergePolicy.PREFER_WIDER, name="A")
    assert data(merged) == [(0, "field_0", "int64_t", 8)]
    (conflict,) = conflicts
    assert conflict.kind == CONFLICT_LAYOUT and conflict.member_a.name == "field_0"
    assert conflict.member_b.name == "count" and "(wider)" in conflict.resolution


def test_prefer_named_keeps_the_named_member_and_pads_the_rest():
    merged, conflicts = merge_structs(size_conflict_inputs(), MergePolicy.PREFER_NAMED, name="A")
    assert data(merged) == [(0, "count", "int32_t", 4)]
    assert layout(merged) == [(0, 4, False), (4, 4, True)]
    (conflict,) = conflicts
    assert conflict.member_a.name == "count" and "more named members" in conflict.resolution


def test_union_on_conflict_keeps_both_variants():
    merged, conflicts = merge_structs(size_conflict_inputs(), MergePolicy.UNION_ON_CONFLICT, name="A")
    (union_member,) = merged.data_members
    assert (union_member.offset, union_member.name, union_member.size) == (0, "union_0", 8)
    union = union_member.nested
    assert union.is_union and union.size == 8
    assert [(x.offset, x.name, x.type_str, x.size) for x in union.members] == [
        (0, "count", "int32_t", 4), (0, "field_0", "int64_t", 8)
    ]
    assert union_member.type_str == "union { int32_t count; int64_t field_0; }"
    assert len(conflicts) == 1 and "combined into 'union_0' with 2 alternatives" in conflicts[0].resolution


def test_union_alternatives_with_several_members_become_inline_structures():
    parts = s("A", 12, m(4, "lo", "uint32_t", 4), m(8, "hi", "int32_t", 4))
    whole = s("B", 12, m(4, "quad", "int64_t", 8))
    shifted = s("C", 12, m(6, "mid", "int16_t", 2))
    merged, conflicts = merge_structs([parts, whole, shifted], MergePolicy.UNION_ON_CONFLICT, name="A")
    union_member = merged.member_named("union_4")
    assert union_member.offset == 4 and union_member.size == 8
    arms = union_member.nested.members
    assert [(x.name, x.size, x.nested is not None) for x in arms] == [("alt_0", 8, True), ("quad", 8, False), ("alt_2", 4, True)]
    assert data(arms[0].nested) == [(0, "lo", "uint32_t", 4), (4, "hi", "int32_t", 4)]
    assert [(x.offset, x.name, x.is_padding) for x in arms[2].nested.sorted_members()] == [
        (0, "__padding_0", True), (2, "mid", False)
    ]
    assert len(conflicts) == 2
    assert merged.depth == 3


def test_union_policy_falls_back_when_nesting_would_be_too_deep():
    inner = StructDef("", 4, [m(0, "x", "int32_t", 4)])
    for _ in range(MAX_NESTING_DEPTH - 2):
        inner = StructDef("", 4, [Member(0, "n", "struct", 4, nested=inner)])
    deep = s("A", 4, Member(0, "deep", "struct", 4, nested=inner))
    flat = s("B", 4, m(0, "value", "float", 4))
    assert deep.depth == MAX_NESTING_DEPTH
    merged, conflicts = merge_structs([deep, flat], MergePolicy.UNION_ON_CONFLICT)
    assert [x.name for x in merged.data_members] == ["deep"]
    assert "union nesting limit reached" in conflicts[0].resolution


def test_fill_keeps_parts_of_losing_variants_that_do_not_overlap():
    a = s("A", 16, m(0, "head", "int64_t", 8), m(12, "field_c", "int32_t", 4))
    b = s("B", 16, m(0, "w0", "int32_t", 4), m(4, "w1", "int32_t", 4), m(8, "w2", "int32_t", 4), m(12, "w3", "int16_t", 2))
    merged, conflicts = merge_structs([a, b], MergePolicy.PREFER_WIDER, name="A")
    assert data(merged) == [(0, "head", "int64_t", 8), (8, "w2", "int32_t", 4), (12, "field_c", "int32_t", 4)]
    dropped = sorted((c.member_a.name, c.member_b.name) for c in conflicts)
    assert dropped == [("field_c", "w3"), ("head", "w0"), ("head", "w1")]
    merged2, conflicts2 = merge_structs([a, b], MergePolicy.PREFER_NAMED, name="A")
    assert data(merged2) == [(0, "w0", "int32_t", 4), (4, "w1", "int32_t", 4), (8, "w2", "int32_t", 4), (12, "w3", "int16_t", 2)]
    assert len(conflicts2) == 2


def test_identical_members_inside_disagreeing_variants_are_not_conflicts():
    a = s("A", 8, m(0, "x", "int32_t", 4), m(4, "y", "int32_t", 4))
    b = s("B", 8, m(0, "x", "int32_t", 4), m(2, "z", "int32_t", 4))
    merged, conflicts = merge_structs([a, b], MergePolicy.PREFER_NAMED)
    assert data(merged) == [(0, "x", "int32_t", 4), (4, "y", "int32_t", 4)]
    assert [(c.member_a.name, c.member_b.name) for c in conflicts] == [("x", "z")]


def test_type_conflicts_of_the_same_size():
    a = s("A", 4, m(0, "value", "int32_t", 4))
    b = s("B", 4, m(0, "value", "float", 4))
    c = s("C", 4, m(0, "value", "uint32_t", 4))
    for policy in (MergePolicy.PREFER_NAMED, MergePolicy.PREFER_WIDER):
        # float says more than a plain integer of the same size: the type breaks the tie.
        merged, conflicts = merge_structs([a, b], policy)
        assert data(merged) == [(0, "value", "float", 4)]
        assert conflicts[0].kind == CONFLICT_TYPE and "more specific type" in conflicts[0].resolution
        assert (conflicts[0].source_a, conflicts[0].source_b) == (1, 0)
        # Two integers are equally specific: the earlier structure wins.
        merged, conflicts = merge_structs([a, c], policy)
        assert data(merged) == [(0, "value", "int32_t", 4)]
        assert conflicts[0].kind == CONFLICT_TYPE and "earlier structure" in conflicts[0].resolution
    merged, conflicts = merge_structs([a, b], MergePolicy.UNION_ON_CONFLICT)
    arms = merged.data_members[0].nested.members
    assert [(x.name, x.type_str) for x in arms] == [("value", "int32_t"), ("value_2", "float")]
    assert conflicts[0].kind == CONFLICT_TYPE


# ----------------------------------------------------------- gaps and padding


def test_padding_never_conflicts_and_gaps_are_filled():
    a = s("A", 24, m(0, "a", "int32_t", 4), m(4, "_pad", "uint8_t[0x4]", 4, True), m(16, "c", "int64_t", 8))
    b = s("B", 24, m(4, "b", "int32_t", 4), m(8, "pad1", "uint8_t[0x8]", 8, True))
    for policy in POLICIES:
        merged, conflicts = merge_structs([a, b], policy, name="A")
        assert conflicts == []
        assert data(merged) == [(0, "a", "int32_t", 4), (4, "b", "int32_t", 4), (16, "c", "int64_t", 8)]
        assert [(x.offset, x.size, x.name, x.type_str) for x in merged.members if x.is_padding] == [
            (8, 8, "__padding_8", "uint8_t[0x8]")
        ]


def test_sizes_differ_and_the_result_is_as_large_as_the_largest_input():
    small = s("A", 8, m(0, "x", "int32_t", 4))
    large = s("B", 32, m(24, "y", "int32_t", 4))
    merged, conflicts = merge_structs([small, large], name="A")
    assert merged.size == 32 and conflicts == []
    assert layout(merged) == [(0, 4, False), (4, 20, True), (24, 4, False), (28, 4, True)]


def test_padding_names_never_collide_with_member_names():
    a = s("A", 12, m(0, "__padding_4", "int32_t", 4), m(8, "x", "int32_t", 4))
    merged, _ = merge_structs([a])
    names = [x.name for x in merged.members]
    assert len(names) == len(set(names)) and "__padding_4_2" in names


# ----------------------------------------------------------- zero-size members


def test_zero_size_members():
    a = s("A", 8, m(0, "count", "int32_t", 4), m(8, "items", "int32_t[0x0]", 0), m(2, "inside", "char[0x0]", 0))
    b = s("B", 8, m(0, "count", "int32_t", 4), m(8, "field_8", "int32_t[0x0]", 0), m(8, "bytes", "char[0x0]", 0))
    merged, conflicts = merge_structs([a, b])
    assert [(x.offset, x.name, x.size) for x in merged.data_members] == [(0, "count", 4), (8, "items", 0)]
    kinds = sorted((c.kind, c.member_b.name) for c in conflicts)
    assert kinds == [(CONFLICT_LAYOUT, "inside"), (CONFLICT_NAME, "field_8"), (CONFLICT_TYPE, "bytes")]


def test_zero_size_member_names_prefer_real_names():
    a = s("A", 4, m(4, "field_4", "char[0x0]", 0))
    b = s("B", 4, m(4, "tail", "char[0x0]", 0))
    merged, conflicts = merge_structs([a, b])
    assert [x.name for x in merged.data_members] == ["tail"]
    assert conflicts[0].member_a.name == "tail" and conflicts[0].kind == CONFLICT_NAME


# ------------------------------------------------------------------- names


def test_duplicate_names_are_renamed():
    a = s("A", 16, m(0, "count", "int32_t", 4))
    b = s("B", 16, m(8, "count", "int64_t", 8))
    merged, conflicts = merge_structs([a, b])
    assert [x.name for x in merged.data_members] == ["count", "count_8"]
    (conflict,) = conflicts
    assert conflict.kind == CONFLICT_DUPLICATE_NAME and "renamed 'count' to 'count_8'" in conflict.resolution


def test_long_names_are_shortened_in_resolutions():
    long = "n" * 300
    a = s("A", 4, m(0, long, "int32_t", 4))
    b = s("B", 4, m(0, "other", "uint32_t", 4))
    _, conflicts = merge_structs([a, b])
    assert f"kept '{'n' * 117}...'" in conflicts[0].resolution and len(conflicts[0].resolution) < 300


def test_output_name():
    a = s("struct_1", 4, m(0, "x", "int32_t", 4))
    b = s("Real", 4, m(0, "x", "int32_t", 4))
    assert merge_structs([a, b])[0].name == "Real"
    assert merge_structs([a, b], name="Chosen")[0].name == "Chosen"
    assert merge_structs([a])[0].name == "struct_1"
    assert merge_structs([s("", 4)])[0].name == ""
    with pytest.raises(MergeError):
        merge_structs([a], name="bad\x00name")
    assert choose_struct_name(["", "struct_2", "anonymous", "Good", "Later"]) == "Good"
    assert choose_struct_name(["struct_2", "struct_3"]) == "struct_2"
    assert choose_struct_name([None, " "]) == ""  # type: ignore[list-item]


def test_self_references_are_merged_and_renamed():
    a = s("struct_1", 16, Member(0, "next", "struct struct_1*", 8,
                                 type_expr=TypeExpr.pointer(TypeExpr.named("struct_1", "struct"))))
    b = s("Node", 16, Member(0, "next", "struct Node*", 8,
                             type_expr=TypeExpr.pointer(TypeExpr.named("Node", "struct"))),
          Member(8, "prev", "struct struct_1*", 8,
                 type_expr=TypeExpr.pointer(TypeExpr.named("struct_1", "struct"))))
    merged, conflicts = merge_structs([a, b])
    assert conflicts == [] and merged.name == "Node"
    assert data(merged) == [(0, "next", "struct Node*", 8), (8, "prev", "struct Node*", 8)]
    assert all(referenced_names(x.type_expr) == ["Node"] for x in merged.data_members)


def test_inline_structures_are_renamed_inside():
    inner = StructDef("", 8, [Member(0, "p", "struct_9*", 8)])
    a = s("struct_9", 8, Member(0, "u", "struct { struct_9* p; }", 8, nested=inner))
    merged, _ = merge_structs([a], name="Final")
    member = merged.data_members[0]
    assert member.type_str == "struct { Final* p; }" and member.nested.members[0].type_str == "Final*"


# ------------------------------------------------------------------ bit fields


def test_bit_fields_are_kept_together():
    flags = s("A", 4, m(0, "ready", "uint32_t", 4, bit_width=1), m(0, "mode", "uint32_t", 4, bit_position=1, bit_width=3))
    same = s("B", 4, m(0, "field_0", "uint32_t", 4, bit_width=1), m(0, "mode", "uint32_t", 4, bit_position=1, bit_width=3))
    merged, conflicts = merge_structs([flags, same])
    assert [(x.name, x.bit_position, x.bit_width) for x in merged.data_members] == [("ready", 0, 1), ("mode", 1, 3)]
    assert [c.member_b.name for c in conflicts] == ["field_0"]
    whole = s("C", 4, m(0, "raw", "uint32_t", 4))
    merged, conflicts = merge_structs([flags, whole], MergePolicy.UNION_ON_CONFLICT)
    arms = merged.data_members[0].nested.members
    assert [x.name for x in arms] == ["alt_0", "raw"]
    assert [(x.name, x.bit_width) for x in arms[0].nested.data_members] == [("ready", 1), ("mode", 3)]


# --------------------------------------------------------------------- unions


def test_unions_merge_into_their_distinct_members():
    a = s("U", 8, m(0, "i", "int32_t", 4), m(0, "q", "int64_t", 8), union=True)
    b = s("union_2", 8, m(0, "field_0", "int32_t", 4), m(0, "d", "double", 8), m(0, "q", "int64_t", 8), union=True)
    for policy in POLICIES:
        merged, conflicts = merge_structs([a, b], policy)
        assert merged.is_union and merged.name == "U"
        assert sorted(data(merged)) == [(0, "d", "double", 8), (0, "i", "int32_t", 4), (0, "q", "int64_t", 8)]
        assert [(c.kind, c.member_a.name, c.member_b.name) for c in conflicts] == [(CONFLICT_NAME, "i", "field_0")]


def test_same_shaped_members_of_one_union_stay_separate():
    a = s("U", 4, m(0, "a", "int32_t", 4), m(0, "b", "int32_t", 4), union=True)
    b = s("V", 4, m(0, "a", "int32_t", 4), union=True)
    merged, conflicts = merge_structs([a, b])
    assert sorted(x.name for x in merged.data_members) == ["a", "b"] and conflicts == []
    c = s("W", 4, m(0, "a", "int32_t", 4), m(0, "a", "float", 4), union=True)
    merged, conflicts = merge_structs([c])
    assert sorted(x.name for x in merged.data_members) == ["a", "a_2"]
    assert conflicts[0].kind == CONFLICT_DUPLICATE_NAME


def test_unions_and_structures_do_not_mix():
    with pytest.raises(MergeError, match="unions"):
        merge_structs([s("U", 4, union=True), s("S", 4)])


# ----------------------------------------------------------------- arguments


def test_policy_coercion():
    assert MergePolicy.coerce("prefer_wider") is MergePolicy.PREFER_WIDER
    assert MergePolicy.coerce(" UNION_ON_CONFLICT ") is MergePolicy.UNION_ON_CONFLICT
    assert MergePolicy.coerce(MergePolicy.PREFER_NAMED) is MergePolicy.PREFER_NAMED
    assert MergePolicy.PREFER_NAMED.label == "Prefer named members"
    for bad in ("", "named", 3, None):
        with pytest.raises(MergeError):
            MergePolicy.coerce(bad)
    assert merge_structs([s("A", 0)], "prefer_wider")[0].name == "A"


@pytest.mark.parametrize("bad", [[], "abc", s("A", 0), 5, [s("A", 0), "B"], None])
def test_invalid_inputs(bad):
    with pytest.raises(MergeError):
        merge_structs(bad)


def test_input_limits():
    with pytest.raises(MergeError, match="at most"):
        merge_structs([s(f"S{i}", 0) for i in range(MAX_MERGE_INPUTS + 1)])
    big = s("Big", 16384, *[m(i, f"f{i}", "char", 1) for i in range(16384)])
    with pytest.raises(MergeError, match="members together"):
        merge_structs([big] * (MAX_TOTAL_MEMBERS // 16384 + 1))
    with pytest.raises(MergeError):
        merge_structs([s("A", 0)], "bogus")


def test_output_is_deterministic_and_independent_of_member_order():
    a = s("A", 16, m(0, "x", "int32_t", 4), m(4, "y", "int32_t", 4), m(8, "z", "int64_t", 8))
    a_shuffled = s("A", 16, m(8, "z", "int64_t", 8), m(0, "x", "int32_t", 4), m(4, "y", "int32_t", 4))
    b = s("B", 16, m(0, "w", "int64_t", 8), m(8, "field_8", "int32_t", 4))
    for policy in POLICIES:
        first = merge_structs([a, b], policy)
        assert first == merge_structs([a, b], policy)
        assert first == merge_structs([a_shuffled, b], policy)


def test_render_aggregate():
    union = s("", 8, m(0, "a", "int32_t", 4), m(0, "b", "uint32_t", 4, bit_position=1, bit_width=3), union=True)
    assert render_aggregate(union) == "union { int32_t a; uint32_t b : 3; }"
    assert render_aggregate(s("", 0)) == "struct { }"
    long = s("", 4, *[m(0, "n" * 1000 + str(i), "int32_t", 4) for i in range(20)], union=True)
    text = render_aggregate(long)
    assert len(text) < MAX_TYPE_TEXT_LENGTH and text.startswith("union { /* 20 members, 0x4 bytes, ")


def test_a_type_text_too_long_once_renamed_fails_the_merge_instead_of_being_clipped():
    from struct_merge.core.canon import alias_member

    long_text = "S*" + "*" * (MAX_TYPE_TEXT_LENGTH - 3)  # a pointer to the source, at the limit
    member = Member(0, "next", long_text, 8)
    a = s("S", 8, member)
    b = s("Other", 8, m(0, "next", "int64_t", 8))
    with pytest.raises(MergeError, match="the type of next in S cannot be renamed"):
        merge_structs([a, b], name="LongerName")
    # Comparison keys may still be cut: they are never stored.
    key = alias_member(member, {"S": "LongerName"}, clip=True)
    assert len(key.type_str) == MAX_TYPE_TEXT_LENGTH and key.type_str.endswith("...")
    # A rename that keeps the text within the limit merges as before.
    merged, _conflicts = merge_structs([a, s("T", 8, Member(0, "next", "T*" + long_text[2:], 8))], name="S")
    assert merged.members[0].type_str == long_text

