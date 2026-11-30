"""Canonical type comparison: typedefs, tags, cv-qualifiers and integer spellings."""

from __future__ import annotations

import pytest

from _builders import m
from struct_merge.core.canon import (
    TypeCanon,
    alias_member,
    alias_struct,
    classify,
    flat_key,
    identity_key,
    nested_key,
    normalize_type_text,
    shape_key,
)
from struct_merge.core.errors import ModelError
from struct_merge.core.models import CONFLICT_LAYOUT, CONFLICT_NAME, CONFLICT_TYPE, BaseRef, Member, StructDef
from struct_merge.core.typeexpr import Field, TypeExpr
from struct_merge.core.typegraph import NamedType, TypeGraph

U32 = TypeExpr.leaf("uint32_t", 4)
VOID = TypeExpr.leaf("void", 0)


def windows_graph() -> TypeGraph:
    return TypeGraph([
        NamedType("DWORD", "typedef", TypeExpr.leaf("unsigned int", 4), 4),
        NamedType("ULONG", "typedef", TypeExpr.named("DWORD"), 4),
        NamedType("HANDLE", "typedef", TypeExpr.pointer(VOID), 8),
        NamedType("_FOO", "struct", TypeExpr.struct([], 8), 8),
        NamedType("FOO", "typedef", TypeExpr.named("_FOO", "struct"), 8),
        NamedType("PFOO", "typedef", TypeExpr.pointer(TypeExpr.named("FOO")), 8),
        NamedType("LoopA", "typedef", TypeExpr.named("LoopB"), 0),
        NamedType("LoopB", "typedef", TypeExpr.named("LoopA"), 0),
        NamedType("Deep", "typedef", TypeExpr.pointer(TypeExpr.named("Deep")), 8),
        NamedType("Color", "enum", TypeExpr.leaf("enum Color", 4), 4),
    ])


@pytest.mark.parametrize(
    "text, width, expected",
    [
        ("struct Foo*", 8, "Foo*"),
        ("Foo *", 8, "Foo*"),
        ("const char*", 8, "char*"),
        ("char const * volatile", 8, "char*"),
        ("unsigned int", 4, "uint32_t"),
        ("unsigned", 4, "uint32_t"),
        ("signed", 0, "int32_t"),
        ("int", 2, "int16_t"),
        ("long", 4, "int32_t"),
        ("unsigned long", 8, "uint64_t"),
        ("long", 0, "long"),  # its size depends on the platform
        ("long long", 0, "int64_t"),
        ("short", 4, "short"),  # a short of 4 bytes is not a short: keep the text
        ("unsigned char", 1, "uint8_t"),
        ("signed char", 1, "int8_t"),
        ("char", 1, "char"),
        ("signed unsigned int", 4, "signed unsigned int"),
        ("__int64", 8, "int64_t"),
        ("unsigned __int16", 2, "uint16_t"),
        ("DWORD", 4, "uint32_t"),
        ("uint32_t", 4, "uint32_t"),
        ("void (*)(int32_t, char*)", 8, "void(*)(int32_t,char*)"),
        ("enum Color", 4, "Color"),
        ("std::vector<int>", 24, "std::vector<int>"),
        ("my_const_t", 4, "my_const_t"),
    ],
)
def test_normalize_type_text(text, width, expected):
    assert normalize_type_text(text, width) == expected


def test_normalize_rejects_non_text():
    with pytest.raises(ModelError):
        normalize_type_text(None)  # type: ignore[arg-type]


def test_typedefs_resolve_through_the_graph():
    canon = TypeCanon(windows_graph())
    assert canon.graph is not None
    assert canon.expr_text(TypeExpr.named("DWORD")) == "uint32_t" == canon.expr_text(U32)
    assert canon.expr_text(TypeExpr.named("ULONG")) == "uint32_t"  # a typedef of a typedef
    assert canon.expr_text(TypeExpr.named("HANDLE")) == "void*" == canon.expr_text(TypeExpr.pointer(VOID))
    assert canon.expr_text(TypeExpr.named("FOO")) == "_FOO" == canon.expr_text(TypeExpr.named("_FOO", "struct"))
    assert canon.expr_text(TypeExpr.named("PFOO")) == "_FOO*"
    assert canon.expr_text(TypeExpr.named("LoopA")) == "LoopA"  # cyclic chain: the name is all there is
    assert canon.expr_text(TypeExpr.named("Ghost")) == "Ghost"  # unknown
    assert canon.expr_text(TypeExpr.named("Deep")).startswith("Deep*")  # a self-referencing typedef terminates
    assert canon.expr_text(TypeExpr.named("Color", "enum")) == "Color"
    assert canon.resolve_name("FOO") == "_FOO" and canon.resolve_name("Ghost") == "Ghost"
    assert TypeCanon().resolve_name("FOO") == "FOO"


def test_without_a_graph_names_compare_by_name():
    canon = TypeCanon()
    assert canon.expr_text(TypeExpr.named("FOO", "struct")) == "FOO"
    assert canon.expr_text(TypeExpr.named("DWORD")) == "uint32_t"  # the Windows spelling is known anyway
    assert canon.expr_text(TypeExpr.named("HANDLE")) == "HANDLE"


def test_composite_expressions():
    canon = TypeCanon(windows_graph())
    function = TypeExpr.function(TypeExpr.named("DWORD"), [TypeExpr.named("HANDLE"), U32])
    assert canon.expr_text(function) == "uint32_t(void*,uint32_t)"
    assert canon.expr_text(TypeExpr.pointer(function)) == "uint32_t(*)(void*,uint32_t)"
    assert canon.expr_text(TypeExpr.array(TypeExpr.named("FOO"), 3)) == "_FOO[0x3]"
    inline = TypeExpr.union([Field("a", 0, TypeExpr.named("DWORD")), Field("", 0, TypeExpr.named("FOO"), base=True)], 8)
    assert canon.expr_text(inline) == "union{0x0:uint32_t a;0x0:base _FOO;}"
    assert canon.expr_text(TypeExpr.leaf("", 0)) == "?"
    assert canon.expr_text(U32) is canon.expr_text(U32)  # cached
    with pytest.raises(ModelError):
        canon.expr_text("uint32_t")  # type: ignore[arg-type]
    with pytest.raises(ModelError):
        TypeCanon({})  # type: ignore[arg-type]


def test_member_type_keys():
    canon = TypeCanon(windows_graph())
    typed = Member(0, "f", "DWORD", 4, type_expr=TypeExpr.named("DWORD"))
    plain = m(0, "g", "uint32_t", 4)
    assert canon.type_key(typed) == canon.type_key(plain) == "uint32_t"
    assert shape_key(typed, canon) == shape_key(plain, canon)
    assert identity_key(typed, canon) != identity_key(plain, canon)  # the names differ
    bits = m(0, "b", "unsigned int", 1, bit_width=3)
    assert canon.type_key(bits) == "uint32_t"  # an int is 4 bytes unless the width says otherwise
    assert canon.type_key(m(0, "l", "long", 1, bit_width=3)) == "long"  # a long needs the width


def test_classify():
    canon = TypeCanon(windows_graph())
    a = Member(0, "a", "DWORD", 4, type_expr=TypeExpr.named("DWORD"))
    assert classify(a, m(0, "b", "uint32_t", 4), canon) == CONFLICT_NAME
    assert classify(a, m(0, "a", "float", 4), canon) == CONFLICT_TYPE
    assert classify(a, m(0, "a", "uint64_t", 8), canon) == CONFLICT_LAYOUT
    assert classify(a, m(0, "a", "uint32_t", 4, bit_width=2)) == CONFLICT_LAYOUT


def test_flat_key_expands_inline_structures():
    inline = StructDef("", 8, [m(0, "x", "int32_t", 4), m(4, "y", "int32_t", 4)])
    nested = [Member(8, "pos", "struct { ... }", 8, nested=inline)]
    flat = [m(8, "x", "int32_t", 4), m(12, "y", "int32_t", 4)]
    assert flat_key(nested) == flat_key(flat)
    union = StructDef("", 8, [m(0, "x", "int64_t", 8)], True)
    assert flat_key([Member(8, "u", "union { ... }", 8, nested=union)]) != flat_key([m(8, "x", "int64_t", 8)])
    flexible = StructDef("", 4, [m(0, "n", "int32_t", 4), m(4, "items", "char[0x0]", 0)])
    assert flat_key([Member(0, "h", "struct { ... }", 4, nested=flexible)]) != flat_key([m(0, "n", "int32_t", 4)])


def test_aliases_rename_bases_and_inline_members():
    inner = StructDef("", 8, [m(0, "p", "struct_2*", 8)])
    struct = StructDef("struct_2", 16, [Member(0, "u", "struct { struct_2* p; }", 8, nested=inner),
                                        m(8, "x", "int64_t", 8)], bases=(BaseRef("struct_9", 8, 8),))
    renamed = alias_struct(struct, {"struct_2": "Node", "struct_9": "Base"})
    assert renamed.bases == (BaseRef("Base", 8, 8),)
    assert renamed.members[0].nested.members[0].type_str == "Node*"
    assert alias_struct(struct, {"Other": "X"}) is struct
    assert alias_member(struct.members[1], {}) is struct.members[1]
    assert nested_key(None) is None
    assert nested_key(StructDef("", 8, [], bases=(BaseRef("B", 0, 8),)))[3] == (("B", 0, 8),)
