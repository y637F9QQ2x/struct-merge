"""Type specificity: which of two equally placed members says more."""

from __future__ import annotations

import pytest

from _builders import m
from struct_merge.core.models import Member, StructDef
from struct_merge.core.typeexpr import TypeExpr
from struct_merge.core.typerank import (
    RANK_AGGREGATE,
    RANK_FLOAT,
    RANK_FUNCTION,
    RANK_INTEGER,
    RANK_PLACEHOLDER,
    RANK_POINTER_TO_NAMED,
    RANK_TYPEDEF,
    RANK_UNKNOWN,
    is_placeholder,
    type_specificity,
)

VOID = TypeExpr.leaf("void", 0)


@pytest.mark.parametrize(
    "text, rank",
    [
        ("void*", RANK_PLACEHOLDER),
        ("void**", RANK_PLACEHOLDER),
        ("undefined4", RANK_PLACEHOLDER),
        ("undefined", RANK_PLACEHOLDER),
        ("_DWORD", RANK_PLACEHOLDER),
        ("uint8_t[0x10]", RANK_PLACEHOLDER),
        ("unsigned char[8]", RANK_PLACEHOLDER),
        ("int64_t", RANK_INTEGER),
        ("unsigned int", RANK_INTEGER),
        ("__int64", RANK_INTEGER),
        ("char", RANK_INTEGER),
        ("char[0x20]", RANK_INTEGER),
        ("int32_t[0x4]", RANK_INTEGER),
        ("float", RANK_FLOAT),
        ("double", RANK_FLOAT),
        ("bool", RANK_FLOAT),
        ("char*", RANK_FLOAT),
        ("int32_t*", RANK_FLOAT),
        ("void (*)(int32_t)", RANK_FUNCTION),
        ("HANDLE", RANK_TYPEDEF),
        ("HANDLE*", RANK_TYPEDEF),
        ("struct Foo*", RANK_POINTER_TO_NAMED),
        ("struct Foo[0x2]", RANK_POINTER_TO_NAMED),
        ("struct Foo", RANK_AGGREGATE),
        ("enum Color", RANK_AGGREGATE),
        ("?", RANK_UNKNOWN),
        ("", RANK_UNKNOWN),
    ],
)
def test_text_ranks(text, rank):
    assert type_specificity(m(0, "x", text, 8)) == rank


@pytest.mark.parametrize(
    "expr, rank",
    [
        (TypeExpr.pointer(VOID), RANK_PLACEHOLDER),
        (TypeExpr.pointer(TypeExpr.named("Foo", "struct")), RANK_POINTER_TO_NAMED),
        (TypeExpr.pointer(TypeExpr.pointer(TypeExpr.named("Foo", "class"))), RANK_POINTER_TO_NAMED),
        (TypeExpr.array(TypeExpr.named("Foo", "struct"), 2), RANK_AGGREGATE),
        (TypeExpr.named("Foo", "union"), RANK_AGGREGATE),
        (TypeExpr.named("Color", "enum"), RANK_AGGREGATE),
        (TypeExpr.named("HANDLE"), RANK_TYPEDEF),
        (TypeExpr.pointer(TypeExpr.function(VOID, [])), RANK_FUNCTION),
        (TypeExpr.struct([], 4), RANK_AGGREGATE),
        (TypeExpr.pointer(TypeExpr.union([], 4)), RANK_POINTER_TO_NAMED),
        (TypeExpr.leaf("int32_t", 4), RANK_INTEGER),
        (TypeExpr.pointer(TypeExpr.leaf("int32_t", 4)), RANK_FLOAT),
        (TypeExpr.pointer(TypeExpr.leaf("HANDLE", 8)), RANK_TYPEDEF),
        (TypeExpr.array(TypeExpr.leaf("uint8_t", 1), 16), RANK_PLACEHOLDER),
        (TypeExpr.array(TypeExpr.leaf("char", 1), 16), RANK_INTEGER),
        (TypeExpr.leaf("float", 4), RANK_FLOAT),
    ],
)
def test_expression_ranks(expr, rank):
    assert type_specificity(Member(0, "x", "?", 8, type_expr=expr)) == rank


def test_inline_aggregates_and_placeholders():
    inner = StructDef("", 4, [m(0, "a", "int32_t", 4)])
    assert type_specificity(Member(0, "u", "struct { ... }", 4, nested=inner)) == RANK_AGGREGATE
    assert is_placeholder(m(0, "p", "void*", 8)) and not is_placeholder(m(0, "p", "Foo*", 8))


def test_the_ladder_is_ordered():
    ranks = [RANK_UNKNOWN, RANK_PLACEHOLDER, RANK_INTEGER, RANK_FLOAT, RANK_FUNCTION, RANK_TYPEDEF,
             RANK_POINTER_TO_NAMED, RANK_AGGREGATE]
    assert ranks == sorted(ranks) and len(set(ranks)) == len(ranks)
