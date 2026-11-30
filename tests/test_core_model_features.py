"""Model additions: base structures, bit-exact overlap, origin paths, conflict sources,
base fields in type expressions, inheritance queries and importer naming conventions."""

from __future__ import annotations

import pytest

from _builders import m
from struct_merge.core.errors import ModelError
from struct_merge.core.limits import MAX_NESTING_DEPTH, MAX_STRUCT_SIZE
from struct_merge.core.models import CONFLICT_BASE, CONFLICT_KINDS, BaseRef, Member, MergeConflict, StructDef, structdef_to_expr
from struct_merge.core.naming import is_auto_member_name, looks_like_padding
from struct_merge.core.typeexpr import Field, TypeExpr, references, render, substitute
from struct_merge.core.typegraph import NamedType, TypeGraph


def test_base_refs():
    base = BaseRef("Base", 8, 16)
    assert base.end == 24
    for args, message in ((("", 0, 8), "empty"), (("B", -1, 8), "outside"), (("B", 0, -8), "outside"),
                          (("B", MAX_STRUCT_SIZE, 1), "ends past")):
        with pytest.raises(ModelError, match=message):
            BaseRef(*args)


def test_structures_with_bases():
    struct = StructDef("D", 24, [m(16, "x", "int32_t", 4)], bases=[BaseRef("Base", 0, 16)])
    assert struct.bases == (BaseRef("Base", 0, 16),) and hash(struct) == hash(StructDef("D", 24, struct.members, False, struct.bases))
    assert struct != StructDef("D", 24, struct.members)
    with pytest.raises(ModelError, match="ends past the size"):
        StructDef("D", 8, [], bases=(BaseRef("Base", 0, 16),))
    with pytest.raises(ModelError, match="list of BaseRef"):
        StructDef("D", 8, [], bases="Base")
    with pytest.raises(ModelError, match="must be BaseRef"):
        StructDef("D", 8, [], bases=["Base"])
    expr = structdef_to_expr(struct)
    assert expr.fields[0].base and expr.fields[0].type == TypeExpr.named("Base", "", 16)
    assert [(r.name, r.by_value) for r in references(expr)] == [("Base", True)]


def test_base_structure_count_is_bounded(monkeypatch):
    from struct_merge.core import models

    monkeypatch.setattr(models, "MAX_MEMBERS", 1)
    with pytest.raises(ModelError, match="base structures"):
        StructDef("D", 16, [], bases=(BaseRef("A", 0, 8), BaseRef("B", 8, 8)))


def test_bit_exact_overlap():
    lo = m(0, "lo", "uint8_t", 1, bit_width=4)
    hi = m(0, "hi", "uint8_t", 1, bit_position=4, bit_width=4)
    byte = m(0, "b", "uint8_t", 1)
    assert (lo.bit_start, lo.bit_end, hi.bit_start, hi.bit_end, byte.bit_end) == (0, 4, 4, 8, 8)
    assert not lo.overlaps(hi) and lo.overlaps(byte) and hi.overlaps(byte)
    assert not m(1, "next", "uint8_t", 1).overlaps(hi)


def test_origin_paths():
    assert Member(0, "x", "int", 4, origin=(1, 2, 3, 4)).origin == (1, 2, 3, 4)
    with pytest.raises(ModelError, match="origin must be"):
        Member(0, "x", "int", 4, origin=(1,))
    with pytest.raises(ModelError, match="origin must be"):
        Member(0, "x", "int", 4, origin=tuple(range(MAX_NESTING_DEPTH + 2)))
    with pytest.raises(ModelError, match="origin member index"):
        Member(0, "x", "int", 4, origin=(0, 1, -1))


def test_conflict_sources():
    a, b = m(0, "a", "int", 4), m(0, "b", "int", 4)
    conflict = MergeConflict(0, a, b, "kept a", "", 0, 2)
    assert (conflict.source_a, conflict.source_b, conflict.kind) == (0, 2, "name")
    assert CONFLICT_BASE in CONFLICT_KINDS and MergeConflict(0, a, b, "x", CONFLICT_BASE).kind == CONFLICT_BASE
    for bad in (-2, 100, "1", True):
        with pytest.raises(ModelError):
            MergeConflict(0, a, b, "x", "", bad)


def test_base_fields_in_type_expressions():
    field = Field("", 0, TypeExpr.named("Base"), "Base", base=True)
    expr = TypeExpr.struct([field, Field("x", 8, TypeExpr.leaf("int", 4))], 12)
    assert render(expr) == "struct { /* base */ Base; int x; }"
    renamed = substitute(expr, {"Base": "Root"})
    assert renamed.fields[0].base and renamed.fields[0].type.name == "Root"
    with pytest.raises(ModelError):
        Field("", 0, TypeExpr.named("Base"), base="yes")  # type: ignore[arg-type]


def test_inheritance_queries():
    def cls(name: str, *bases: str) -> NamedType:
        fields = [Field("", 0, TypeExpr.named(b), b, base=True) for b in bases] + [Field("v", 8, TypeExpr.leaf("int", 4))]
        return NamedType(name, "class", TypeExpr.struct(fields, 16), 16)

    graph = TypeGraph([
        cls("Root"), cls("Mid", "Root"), cls("Leaf", "MidAlias", "Mixin"), cls("Mixin"),
        NamedType("MidAlias", "typedef", TypeExpr.named("Mid"), 16),
        cls("LoopA", "LoopB"), cls("LoopB", "LoopA"),
        NamedType("Plain", "typedef", TypeExpr.leaf("int", 4), 4),
    ])
    assert graph.base_names("Leaf") == ["MidAlias", "Mixin"] and graph.base_names("Root") == []
    assert graph.base_names("Plain") == [] and graph.base_names("Ghost") == []
    assert graph.ancestors("Leaf") == ["MidAlias", "Mid", "Mixin", "Root"]
    assert graph.ancestors("LoopA") == ["LoopB"]  # a cycle ends the walk


@pytest.mark.parametrize(
    "name, expected",
    [
        ("gap4", True), ("gap1C", True), ("gap_10", True), ("anonymous", True), ("anonymous_0", True),
        ("_bf_4", True), ("bf_0", True), ("__offset(0x8)", True), ("unknown", True), ("unknown_10", True),
        ("gap", False), ("gapped", False), ("bf", False), ("anonymous_x", False), ("unknowns", False),
    ],
)
def test_importer_generated_member_names(name, expected):
    assert is_auto_member_name(name) is expected


@pytest.mark.parametrize(
    "name, type_text, expected",
    [
        ("gap8", "_BYTE[8]", True),
        ("gap_10", "char[0x4]", True),
        ("gap", "__int64", True),
        ("pad", "_DWORD", True),
        ("pad_2", "undefined4", True),
        ("Reserved", "uint8_t[0x10]", True),
        ("_reserved2", "BYTE [ 4 ]", True),
        ("unused_10", "char[8]", True),
        ("spare", "undefined[4]", True),
        ("Reserved", "uint32_t", False),  # documented structures use Reserved for real fields
        ("Reserved1", "void*[2]", False),
        ("unused", "int32_t[2]", False),
        ("gap4", "struct Foo", False),
    ],
)
def test_importer_filler_members(name, type_text, expected):
    assert looks_like_padding(name, type_text) is expected
