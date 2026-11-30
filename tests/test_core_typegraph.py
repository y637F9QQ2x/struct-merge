from __future__ import annotations

import pytest

from struct_merge.core.errors import ModelError
from struct_merge.core.typeexpr import Field, TypeExpr
from struct_merge.core.typegraph import NamedType, TypeGraph

INT = TypeExpr.leaf("int32_t", 4)


def struct(name: str, *fields: Field, width: int = 8) -> NamedType:
    return NamedType(name, "struct", TypeExpr.struct(fields, width), width)


def typedef(name: str, target: TypeExpr) -> NamedType:
    return NamedType(name, "typedef", target, target.width)


def ref(name: str) -> TypeExpr:
    return TypeExpr.named(name, "struct")


def test_named_type_validation():
    assert struct("A").is_aggregate and not typedef("T", INT).is_aggregate
    with pytest.raises(ModelError, match="kind"):
        NamedType("A", "bogus", INT)
    with pytest.raises(ModelError, match="struct or union definition"):
        NamedType("A", "struct", INT)
    with pytest.raises(ModelError, match="TypeExpr"):
        NamedType("A", "typedef", "int")  # type: ignore[arg-type]
    with pytest.raises(ModelError, match="empty"):
        NamedType("", "typedef", INT)
    with pytest.raises(ModelError, match="width"):
        NamedType("A", "typedef", INT, -1)


def test_graph_container():
    graph = TypeGraph([struct("A"), typedef("T", ref("A"))])
    assert len(graph) == 2 and "A" in graph and "B" not in graph
    assert graph.names() == ["A", "T"] and [t.name for t in graph] == ["A", "T"]
    assert graph.get("T").definition == ref("A") and graph.get("B") is None
    with pytest.raises(ModelError, match="twice"):
        graph.add(struct("A"))
    with pytest.raises(ModelError, match="NamedType"):
        graph.add("A")  # type: ignore[arg-type]


def test_graph_size_limit(monkeypatch):
    from struct_merge.core import typegraph

    monkeypatch.setattr(typegraph, "MAX_GRAPH_TYPES", 2)
    graph = TypeGraph([struct("A"), struct("B")])
    with pytest.raises(ModelError, match="more than 2 named types"):
        graph.add(struct("C"))


def test_resolve_and_width():
    graph = TypeGraph(
        [
            struct("A", width=24),
            typedef("T1", ref("A")),
            typedef("T2", TypeExpr.named("T1")),
            typedef("Loop1", TypeExpr.named("Loop2")),
            typedef("Loop2", TypeExpr.named("Loop1")),
            typedef("Self", TypeExpr.named("Self")),
            typedef("Dangling", TypeExpr.named("Missing")),
            typedef("PA", TypeExpr.pointer(ref("A"))),
            typedef("Opaque", TypeExpr.leaf("?", 0)),
            struct("Empty", width=0),
        ]
    )
    assert graph.resolve("T2") == "A" and graph.resolve("A") == "A"
    assert graph.width_of("T2") == 24 and graph.width_of("PA") == 8
    for name in ("Loop1", "Self", "Dangling", "Missing"):
        assert graph.resolve(name) is None and graph.width_of(name) is None
    assert graph.width_of("Opaque") is None
    assert graph.width_of("Empty") == 0


def test_long_alias_chain_is_resolved_without_recursion():
    types = [struct("Base", width=4)] + [typedef(f"T{i}", TypeExpr.named(f"T{i - 1}" if i else "Base")) for i in range(20000)]
    graph = TypeGraph(types)
    assert graph.resolve("T19999") == "Base" and graph.width_of("T19999") == 4


def test_by_value_names():
    graph = TypeGraph(
        [
            struct(
                "Outer",
                Field("inner", 0, ref("Inner")),
                Field("ptr", 8, TypeExpr.pointer(ref("Other"))),
                Field("arr", 16, TypeExpr.array(ref("Other"), 2)),
                Field("again", 24, ref("Inner")),
                width=32,
            )
        ]
    )
    assert graph.by_value_names("Outer") == ["Inner", "Other"]
    assert graph.by_value_names("Outer", {"Inner": "New", "Other": "New"}) == ["New"]
    assert graph.by_value_names("Missing") == []


def test_find_cycle():
    graph = TypeGraph()
    edges = {"A": ["B"], "B": ["C", "D"], "C": ["A"], "D": ["D"], "S": ["S"], "X": ["Y"], "Y": ["X"]}
    successors = lambda name: edges.get(name, [])  # noqa: E731
    assert graph.find_cycle("A", successors) == ["A", "B", "C", "A"]
    assert graph.find_cycle("S", successors) == ["S", "S"]
    assert graph.find_cycle("D", successors) == ["D", "D"]
    # B -> D -> D loops forever without passing through A again: no cycle through A's successors other than C
    assert graph.find_cycle("X", successors) == ["X", "Y", "X"]
    assert graph.find_cycle("Z", successors) is None
    edges2 = {"Start": ["L1"], "L1": ["L2"], "L2": ["L1"]}
    assert graph.find_cycle("Start", lambda n: edges2.get(n, [])) is None  # a cycle that avoids Start


def test_find_cycle_on_a_long_chain():
    graph = TypeGraph()
    chain = {f"N{i}": [f"N{i + 1}"] for i in range(50000)}
    chain["N50000"] = ["N0"]
    path = graph.find_cycle("N0", lambda n: chain.get(n, []))
    assert path is not None and len(path) == 50002 and path[0] == path[-1] == "N0"


def test_dependents():
    graph = TypeGraph(
        [
            struct("Old", width=8),
            struct("Holder", Field("o", 0, ref("Old")), width=8),
            struct("Outer", Field("h", 0, ref("Holder")), width=8),
            struct("Pointer", Field("p", 0, TypeExpr.pointer(ref("Old"))), width=8),
            struct("ViaPointer", Field("p", 0, ref("Pointer")), width=8),
            struct("Cycle1", Field("c", 0, ref("Cycle2")), Field("o", 0, ref("Old"))),
            struct("Cycle2", Field("c", 0, ref("Cycle1"))),
            typedef("T", ref("Old")),
        ]
    )
    assert graph.dependents(["Old"]) == ["Cycle1", "Cycle2", "Holder", "Outer", "Pointer", "T", "ViaPointer"]
    assert graph.dependents(["Old"], by_value_only=True) == ["Cycle1", "Cycle2", "Holder", "Outer", "T"]
    assert graph.dependents(["Nothing"]) == []
