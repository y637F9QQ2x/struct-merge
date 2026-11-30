from __future__ import annotations

import dataclasses

import pytest

from _builders import m, s
from struct_merge.core.errors import ModelError
from struct_merge.core.limits import MAX_MEMBERS, MAX_NAME_LENGTH, MAX_NESTING_DEPTH, MAX_STRUCT_SIZE
from struct_merge.core.models import (
    CONFLICT_DUPLICATE_NAME,
    CONFLICT_LAYOUT,
    CONFLICT_NAME,
    CONFLICT_TYPE,
    Member,
    MergeConflict,
    StructDef,
    classify_conflict,
    member_expr,
    structdef_to_expr,
)
from struct_merge.core.typeexpr import KIND_LEAF, KIND_STRUCT, KIND_UNION, TypeExpr


def test_member_basics():
    member = Member(8, "count", "int32_t", 4, False)
    assert (member.offset, member.name, member.type_str, member.size, member.is_padding) == (8, "count", "int32_t", 4, False)
    assert member.end == 12 and not member.is_bitfield
    assert member.overlaps(m(10, "x", "char", 1)) and not member.overlaps(m(12, "y", "char", 1))
    assert not member.overlaps(m(4, "z", "int32_t", 4))
    assert not m(8, "flex", "char[0x0]", 0).overlaps(member)  # zero-size members occupy nothing
    assert not m(10, "inside", "char[0x0]", 0).overlaps(member) and not member.overlaps(m(10, "i", "char[0x0]", 0))
    assert hash(member) == hash(Member(8, "count", "int32_t", 4))
    with pytest.raises(dataclasses.FrozenInstanceError):
        member.name = "other"  # type: ignore[misc]


def test_member_equality_ignores_origin_but_not_type_expr():
    a = Member(0, "a", "int32_t", 4, origin=(0, 1))
    b = Member(0, "a", "int32_t", 4, origin=(3, 2))
    assert a == b and hash(a) == hash(b)
    c = Member(0, "a", "int32_t", 4, type_expr=TypeExpr.leaf("int32_t", 4))
    assert a != c


@pytest.mark.parametrize(
    "kwargs, message",
    [
        (dict(offset=-1), "offset"),
        (dict(offset=True), "integer"),
        (dict(offset=1.5), "integer"),
        (dict(size=-4), "size"),
        (dict(size=MAX_STRUCT_SIZE + 1), "size"),
        (dict(offset=MAX_STRUCT_SIZE, size=4), "ends past"),
        (dict(name=5), "string"),
        (dict(name="a\x00b"), "NUL"),
        (dict(name="n" * (MAX_NAME_LENGTH + 1)), "longer"),
        (dict(type_str=None), "string"),
        (dict(is_padding=1), "bool"),
        (dict(bit_position=8, bit_width=1), "bit position"),
        (dict(bit_position=3), "no bit width"),
        (dict(bit_width=33), "does not fit"),
        (dict(bit_position=4, bit_width=29), "does not fit"),
        (dict(nested="struct"), "StructDef"),
        (dict(nested=StructDef("", 8, [])), "inline type"),
        (dict(type_expr="int"), "TypeExpr"),
        (dict(origin=[0, 1]), "origin"),
        (dict(origin=(0,)), "origin"),
        (dict(origin=(-1, 0)), "origin structure index"),
    ],
)
def test_member_validation(kwargs, message):
    fields = dict(offset=0, name="x", type_str="int32_t", size=4, is_padding=False)
    fields.update(kwargs)
    with pytest.raises(ModelError, match=message):
        Member(**fields)


def test_bitfields():
    member = Member(4, "mode", "uint32_t", 4, False, 3, 5)
    assert member.is_bitfield and member.bit_position == 3 and member.bit_width == 5
    Member(0, "all", "uint8_t", 1, False, 0, 8)  # the whole byte
    with pytest.raises(ModelError):
        Member(0, "x", "uint8_t", 0, False, 0, 1)


def test_structdef_basics():
    members = [m(8, "b", "int32_t", 4), m(0, "a", "int32_t", 4), m(4, "_pad", "uint8_t[0x4]", 4, True)]
    struct = StructDef("Foo", 12, members)
    assert struct.members == members and struct.members is not members  # copied
    assert [x.name for x in struct.data_members] == ["a", "b"]
    assert [x.name for x in struct.sorted_members()] == ["a", "_pad", "b"]
    assert struct.member_named("b") is struct.members[0] and struct.member_named("zz") is None
    assert struct.depth == 1 and not struct.is_union
    assert hash(struct) == hash(StructDef("Foo", 12, list(members)))
    assert StructDef("Foo", 12, tuple(members)) == struct
    assert StructDef("", 0, []).members == []


@pytest.mark.parametrize(
    "args, message",
    [
        (("Foo", -1, []), "size"),
        (("Foo", 4, "abc"), "list of Member"),
        (("Foo", 4, None), "list of Member"),
        (("Foo", 4, [1]), "Member"),
        (("Foo", 4, [m(2, "x", "int32_t", 4)]), "ends past"),
        ((7, 4, []), "string"),
        (("Foo", 4, [], 1), "bool"),
    ],
)
def test_structdef_validation(args, message):
    with pytest.raises(ModelError, match=message):
        StructDef(*args)


def test_structdef_member_limit():
    StructDef("big", MAX_MEMBERS, [m(i, "f", "char", 1) for i in range(MAX_MEMBERS)])
    with pytest.raises(ModelError, match="more than"):
        StructDef("big", MAX_MEMBERS + 1, [m(i, "f", "char", 1) for i in range(MAX_MEMBERS + 1)])


def test_nesting_depth():
    inner = StructDef("", 4, [m(0, "x", "int32_t", 4)])
    for _ in range(MAX_NESTING_DEPTH - 1):
        inner = StructDef("", 4, [Member(0, "n", "struct", 4, nested=inner)])
    assert inner.depth == MAX_NESTING_DEPTH
    with pytest.raises(ModelError, match="nests deeper"):
        StructDef("", 4, [Member(0, "n", "struct", 4, nested=inner)])


def test_conflicts_and_classification():
    a = m(0, "a", "int32_t", 4)
    assert classify_conflict(a, m(0, "b", "int32_t", 4)) == CONFLICT_NAME
    assert classify_conflict(a, m(0, "a", "uint32_t", 4)) == CONFLICT_TYPE
    assert classify_conflict(a, m(0, "a", "int64_t", 8)) == CONFLICT_LAYOUT
    assert classify_conflict(a, m(0, "a", "int32_t", 4, bit_width=3)) == CONFLICT_LAYOUT
    assert classify_conflict(a, m(0, "a", "x", 4), "same", "same") == CONFLICT_NAME
    nested = StructDef("", 4, [m(0, "q", "int32_t", 4)])
    assert classify_conflict(a, Member(0, "a", "int32_t", 4, nested=nested)) == CONFLICT_TYPE

    conflict = MergeConflict(0, a, m(0, "b", "int32_t", 4), "kept a")
    assert conflict.kind == CONFLICT_NAME
    explicit = MergeConflict(0, a, m(8, "a", "int32_t", 4), "renamed", CONFLICT_DUPLICATE_NAME)
    assert explicit.kind == CONFLICT_DUPLICATE_NAME
    with pytest.raises(ModelError):
        MergeConflict(0, a, "b", "x")  # type: ignore[arg-type]
    with pytest.raises(ModelError):
        MergeConflict(0, a, a, "x", "bogus")
    with pytest.raises(ModelError):
        MergeConflict(-1, a, a, "x")
    with pytest.raises(ModelError):
        MergeConflict(0, a, a, "r" * 5000)


def test_struct_expressions():
    pointer = TypeExpr.pointer(TypeExpr.named("Node", "struct"))
    inner = StructDef("", 8, [m(0, "lo", "int32_t", 4), m(4, "hi", "int32_t", 4)], is_union=False)
    union = s("U", 8, m(0, "q", "int64_t", 8), Member(0, "parts", "struct { ... }", 8, nested=inner), union=True)
    struct = s(
        "Node", 24,
        Member(0, "next", "struct Node*", 8, type_expr=pointer),
        m(8, "_pad", "uint8_t[0x8]", 8, True),
        Member(16, "u", "union U", 8, nested=union),
    )
    expr = structdef_to_expr(struct)
    assert expr.kind == KIND_STRUCT and expr.width == 24
    assert [f.name for f in expr.fields] == ["next", "u"]  # padding is left out
    assert expr.fields[0].type is pointer and expr.fields[0].display == "struct Node*"
    assert expr.fields[1].type.kind == KIND_UNION
    # data_members are ordered by offset, size and name: "parts" before "q"
    assert [(f.name, f.type.kind) for f in expr.fields[1].type.fields] == [("parts", KIND_STRUCT), ("q", KIND_LEAF)]
    assert member_expr(m(0, "x", "int32_t", 4)) == TypeExpr.leaf("int32_t", 4)
    with pytest.raises(ModelError):
        structdef_to_expr("Node")  # type: ignore[arg-type]
