from __future__ import annotations

import pytest

from struct_merge.core.errors import ModelError
from struct_merge.core.limits import MAX_EXPR_DEPTH, MAX_EXPR_NODES, MAX_MULTIPLICITY, MAX_STRUCT_SIZE
from struct_merge.core.typeexpr import (
    KIND_ARRAY,
    KIND_FUNCTION,
    KIND_NAMED,
    KIND_POINTER,
    Field,
    Reference,
    TypeExpr,
    referenced_names,
    references,
    render,
    substitute,
)

INT = TypeExpr.leaf("int32_t", 4)
NODE = TypeExpr.named("Node", "struct", 16)


def test_constructors_and_children():
    pointer = TypeExpr.pointer(NODE)
    assert pointer.kind == KIND_POINTER and pointer.width == 8 and pointer.children() == (NODE,)
    array = TypeExpr.array(INT, 4)
    assert array.kind == KIND_ARRAY and array.width == 16 and array.count == 4
    assert TypeExpr.array(INT, 4, width=3).width == 3
    huge = TypeExpr.array(TypeExpr.leaf("big", MAX_STRUCT_SIZE), 2)
    assert huge.width == MAX_STRUCT_SIZE  # saturates instead of failing
    function = TypeExpr.function(INT, [NODE, pointer])
    assert function.kind == KIND_FUNCTION and function.children() == (INT, NODE, pointer)
    struct = TypeExpr.struct([Field("a", 0, INT), Field("n", 8, pointer, "struct Node*")], 16)
    assert struct.depth == 3 and struct.nodes == 4
    union = TypeExpr.union([Field("a", 0, INT)], 4)
    assert union.fields[0].name == "a"
    assert TypeExpr(KIND_NAMED, name="X", params=[]).params == ()  # lists become tuples
    assert hash(struct) == hash(TypeExpr.struct([Field("a", 0, INT), Field("n", 8, pointer, "struct Node*")], 16))


@pytest.mark.parametrize(
    "factory, message",
    [
        (lambda: TypeExpr("bogus"), "unknown type expression kind"),
        (lambda: TypeExpr.named(""), "must not be empty"),
        (lambda: TypeExpr.named("X", "typedef"), "unknown type tag"),
        (lambda: TypeExpr.leaf("x", -1), "type width"),
        (lambda: TypeExpr("pointer"), "needs a target"),
        (lambda: TypeExpr("leaf", name="x", target=INT), "has no target"),
        (lambda: TypeExpr("pointer", name="x", target=INT), "has no name"),
        (lambda: TypeExpr("leaf", name="x", tag="struct"), "only named"),
        (lambda: TypeExpr("leaf", name="x", count=2), "has no count"),
        (lambda: TypeExpr.array(INT, -1), "array count"),
        (lambda: TypeExpr.array("int", 2), "element"),
        (lambda: TypeExpr("leaf", name="x", params=(INT,)), "has no parameters"),
        (lambda: TypeExpr.function(INT, ["int"]), "parameters must be TypeExpr"),
        (lambda: TypeExpr("leaf", name="x", fields=(Field("a", 0, INT),)), "has no fields"),
        (lambda: TypeExpr.struct(["a"]), "fields must be Field"),
        (lambda: TypeExpr("struct", fields="ab"), "tuple or list"),
        (lambda: Field("a", 0, "int"), "TypeExpr"),
        (lambda: Field("a", -1, INT), "field offset"),
    ],
)
def test_validation(factory, message):
    with pytest.raises(ModelError, match=message):
        factory()


def test_depth_and_node_limits():
    expr = INT
    for _ in range(MAX_EXPR_DEPTH - 1):
        expr = TypeExpr.pointer(expr)
    assert expr.depth == MAX_EXPR_DEPTH
    with pytest.raises(ModelError, match="deeper"):
        TypeExpr.pointer(expr)
    wide = TypeExpr.function(INT, [INT] * (MAX_EXPR_NODES - 2))
    assert wide.nodes == MAX_EXPR_NODES  # the function, its return type and the parameters
    with pytest.raises(ModelError, match="nodes"):
        TypeExpr.function(INT, [INT] * MAX_EXPR_NODES)


def test_references_follow_pointers_arrays_functions_and_inline_aggregates():
    other = TypeExpr.named("Other", "struct", 4)
    expr = TypeExpr.struct(
        [
            Field("by_value", 0, NODE),
            Field("pointer", 16, TypeExpr.pointer(NODE)),
            Field("array", 24, TypeExpr.array(TypeExpr.array(other, 3), 2)),
            Field("callback", 48, TypeExpr.pointer(TypeExpr.function(other, [NODE]))),
            Field("inline", 56, TypeExpr.union([Field("x", 0, other)], 4)),
            Field("plain", 60, INT),
        ],
        64,
    )
    assert references(expr) == [
        Reference("Node", True, 1),
        Reference("Node", False, 1),
        Reference("Other", True, 6),
        Reference("Other", False, 1),
        Reference("Node", False, 1),
        Reference("Other", True, 1),
    ]
    assert referenced_names(expr) == ["Node", "Other"]
    assert references(INT) == []
    function = TypeExpr.function(NODE, [TypeExpr.array(NODE, 2)])
    assert [ref.by_value for ref in references(function)] == [False, False]
    with pytest.raises(ModelError):
        references("Node")  # type: ignore[arg-type]


def test_multiplicity_saturates():
    expr = NODE
    for _ in range(10):
        expr = TypeExpr.array(expr, 1 << 32, width=0)
    (ref,) = references(expr)
    assert ref.multiplicity == MAX_MULTIPLICITY


def test_substitute():
    expr = TypeExpr.struct(
        [Field("n", 0, TypeExpr.pointer(NODE)), Field("f", 8, TypeExpr.function(INT, [NODE]), "int32_t (*)(Node)")], 16
    )
    renamed = substitute(expr, {"Node": "Foo"})
    assert referenced_names(renamed) == ["Foo"]
    assert renamed.fields[0].type.target == TypeExpr.named("Foo", "struct", 16)
    assert renamed.fields[1].display == "int32_t (*)(Node)"  # display texts are not touched here
    assert substitute(expr, {"Other": "X"}) is expr
    assert substitute(expr, {}) is expr
    assert substitute(NODE, {"Node": "Node"}) is NODE
    assert substitute(INT, {"int32_t": "x"}) is INT  # leaves are not names
    with pytest.raises(ModelError):
        substitute("Node", {})  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "expr, text",
    [
        (NODE, "struct Node"),
        (TypeExpr.named("Handle"), "Handle"),
        (TypeExpr.pointer(TypeExpr.pointer(NODE)), "struct Node**"),
        (TypeExpr.array(INT, 16), "int32_t[0x10]"),
        (TypeExpr.function(INT, [NODE, INT]), "int32_t(struct Node, int32_t)"),
        (TypeExpr.pointer(TypeExpr.function(TypeExpr.leaf("void"), [TypeExpr.pointer(NODE)])), "void (*)(struct Node*)"),
        (TypeExpr.struct([Field("a", 0, INT), Field("b", 4, INT)], 8), "struct { int32_t a; int32_t b; }"),
        (TypeExpr.union([], 0), "union { }"),
        (TypeExpr.leaf(""), "?"),
        (TypeExpr.struct([Field("", 0, INT)], 4), "struct { int32_t; }"),
    ],
)
def test_render(expr, text):
    assert render(expr) == text


def test_render_limit():
    long = TypeExpr.struct([Field(f"f{i}", i, INT) for i in range(200)], 800)
    text = render(long, limit=50)
    assert len(text) == 50 and text.endswith("...")
    with pytest.raises(ModelError):
        render(None)  # type: ignore[arg-type]
