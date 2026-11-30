"""Rewrite plans on a mock type graph."""

from __future__ import annotations

import pytest

from _builders import m, s
from struct_merge.core.errors import ModelError, RewriteError
from struct_merge.core.merge import merge_structs
from struct_merge.core.models import Member, StructDef
from struct_merge.core.rewriter import (
    SITE_BASE,
    SITE_CALL,
    SITE_DATA_VAR,
    SITE_MEMBER,
    SITE_PARAMETER,
    SITE_RETURN,
    SITE_TYPEDEF,
    SITE_VARIABLE,
    RewritePlan,
    RewriteSite,
    Usage,
    build_rewrite_plan,
    rewrite_graph,
    rewrite_usages,
)
from struct_merge.core.typeexpr import Field, TypeExpr, referenced_names, references
from struct_merge.core.typegraph import NamedType, TypeGraph

INT = TypeExpr.leaf("int32_t", 4)
VOID = TypeExpr.leaf("void", 0)


def named(name: str) -> TypeExpr:
    return TypeExpr.named(name, "struct")


def ptr(target: TypeExpr) -> TypeExpr:
    return TypeExpr.pointer(target)


def struct_type(name: str, width: int, *fields: Field) -> NamedType:
    return NamedType(name, "struct", TypeExpr.struct(fields, width), width)


def typedef(name: str, target: TypeExpr) -> NamedType:
    return NamedType(name, "typedef", target, target.width)


def mock_graph() -> TypeGraph:
    return TypeGraph(
        [
            struct_type("struct_2", 16, Field("a", 0, INT), Field("next", 8, ptr(named("struct_2")))),
            struct_type("Node", 16, Field("a", 0, INT), Field("next", 8, ptr(named("Node")))),
            struct_type(
                "Holder",
                64,
                Field("p", 0, ptr(named("struct_2")), "struct struct_2*"),
                Field("arr", 8, TypeExpr.array(named("struct_2"), 2)),
                Field("cb", 40, ptr(TypeExpr.function(VOID, [ptr(named("struct_2"))]))),
                Field("t", 48, TypeExpr.named("PS")),
                Field("plain", 56, INT),
                Field("inline", 60, TypeExpr.union([Field("x", 0, ptr(named("struct_2")))], 4)),
            ),
            typedef("PS", ptr(named("struct_2"))),
            typedef("VS", named("struct_2")),
            struct_type("Unrelated", 4, Field("x", 0, INT)),
            NamedType("Color", "enum", TypeExpr.leaf("enum Color", 4), 4),
            NamedType("Handler", "function", TypeExpr.function(INT, [ptr(named("struct_2"))])),
        ]
    )


def merged_node() -> StructDef:
    return s(
        "Node",
        24,
        m(0, "a", "int32_t", 4),
        Member(8, "next", "struct Node*", 8, type_expr=ptr(named("Node"))),
        m(16, "extra", "int64_t", 8),
    )


def mock_usages() -> list:
    return [
        Usage(SITE_DATA_VAR, "g_node", "0x1000", ("data_var", 0x1000), named("struct_2"), "struct struct_2"),
        Usage(SITE_DATA_VAR, "", "0x2000", ("data_var", 0x2000), INT, "int32_t"),
        Usage(SITE_RETURN, "make", "0x401000", ("return", 0), ptr(named("struct_2")), "struct struct_2*"),
        Usage(SITE_PARAMETER, "use", "0x402000 parameter 1", ("parameter", 1, 0), ptr(ptr(named("struct_2")))),
        Usage(SITE_VARIABLE, "use", "0x402000 locals", ("variable", 1, 77), TypeExpr.array(ptr(named("struct_2")), 3)),
        Usage(SITE_VARIABLE, "use", "0x402000 n", ("variable", 1, 78), ptr(named("Node"))),
    ]


def test_plan_on_a_mock_type_graph():
    plan = build_rewrite_plan(merged_node(), ["Node", "struct_2"], mock_graph(), mock_usages())
    assert plan.target == "Node"
    assert plan.substitutions == [("struct_2", "Node")]
    assert plan.mapping == {"struct_2": "Node"}
    assert plan.removals == ["struct_2"]
    summary = [(site.kind, site.owner, site.location, site.by_value, site.size_delta) for site in plan.sites]
    assert summary == [
        (SITE_MEMBER, "Holder", "p @ 0x0", False, 0),
        (SITE_MEMBER, "Holder", "arr @ 0x8", True, 16),
        (SITE_MEMBER, "Holder", "cb @ 0x28", False, 0),
        (SITE_MEMBER, "Holder", "inline @ 0x3c", False, 0),
        (SITE_TYPEDEF, "Handler", "Handler", False, 0),
        (SITE_TYPEDEF, "PS", "PS", False, 0),
        (SITE_TYPEDEF, "VS", "VS", True, 8),
        (SITE_DATA_VAR, "g_node", "0x1000", True, 8),
        (SITE_RETURN, "make", "0x401000", False, 0),
        (SITE_PARAMETER, "use", "0x402000 parameter 1", False, 0),
        (SITE_VARIABLE, "use", "0x402000 locals", False, 0),
    ]
    by_location = {site.location: site for site in plan.sites}
    assert by_location["p @ 0x0"].old_type == "struct struct_2*" and by_location["p @ 0x0"].new_type == "struct Node*"
    assert by_location["arr @ 0x8"].old_type == "struct struct_2[0x2]"
    assert by_location["arr @ 0x8"].new_type == "struct Node[0x2]"
    assert by_location["cb @ 0x28"].new_type == "void (*)(struct Node*)"
    assert by_location["0x1000"].new_type == "struct Node"
    assert by_location["0x402000 parameter 1"].new_type == "struct Node**"
    assert by_location["0x402000 locals"].new_type == "struct Node*[0x3]"
    assert all(site.names == ("struct_2",) for site in plan.sites)
    assert plan.counts() == {
        SITE_MEMBER: 4, SITE_BASE: 0, SITE_TYPEDEF: 3, SITE_DATA_VAR: 1, SITE_RETURN: 1, SITE_PARAMETER: 1,
        SITE_CALL: 0, SITE_VARIABLE: 1,
    }
    assert plan.units == [("Node", ["struct_2"])] and plan.problems == [] and plan.keep_reasons == []
    assert [site.location for site in plan.sites_of(SITE_TYPEDEF)] == ["Handler", "PS", "VS"]
    assert [site.location for site in plan.resized] == ["arr @ 0x8", "VS", "0x1000"]
    assert plan.warnings == ["3 place(s) embed a merged structure by value and change size (by up to 0x10 bytes); check their layouts"]


def test_rewritten_graph_has_no_old_references():
    graph = mock_graph()
    merged = merged_node()
    plan = build_rewrite_plan(merged, ["Node", "struct_2"], graph, mock_usages())
    after = rewrite_graph(graph, plan, merged)
    assert "struct_2" not in after and "Node" in after
    assert after.names() == ["Node", "Holder", "PS", "VS", "Unrelated", "Color", "Handler"]
    for item in after:
        assert "struct_2" not in referenced_names(item.definition), item.name
    assert after.get("Node").width == 24
    holder = after.get("Holder").definition
    assert holder.fields[0].display == "struct Node*"
    assert after.get("VS").definition == named("Node")
    usages = rewrite_usages(mock_usages(), plan)
    assert all("struct_2" not in referenced_names(u.type) for u in usages)
    assert usages[0].display == "struct Node"
    # The rewritten graph needs no further rewriting.
    again = build_rewrite_plan(merged, ["Node", "struct_2"], after, usages)
    assert again.sites == []


def test_rewritten_unions_keep_their_kind_and_display_texts():
    graph = TypeGraph(
        [
            struct_type("struct_2", 8, Field("x", 0, INT)),
            NamedType("U", "union", TypeExpr.union([Field("p", 0, ptr(named("struct_2")), "struct struct_2*")], 8), 8),
        ]
    )
    merged = s("Node", 8, m(0, "x", "int32_t", 4))
    plan = build_rewrite_plan(merged, ["Node", "struct_2"], graph)
    after = rewrite_graph(graph, plan, merged)
    union = after.get("U").definition
    assert union.kind == "union" and union.fields[0].display == "struct Node*"
    assert after.get("Node").kind == "struct"
    merged_union = s("NodeU", 8, m(0, "x", "int32_t", 4), union=True)
    plan_u = build_rewrite_plan(merged_union, ["NodeU", "struct_2"], graph)
    assert rewrite_graph(graph, plan_u, merged_union).get("NodeU").kind == "union"


def test_target_missing_from_the_graph_is_added():
    graph = TypeGraph([struct_type("struct_2", 4, Field("a", 0, INT))])
    merged = s("Fresh", 4, m(0, "a", "int32_t", 4))
    plan = build_rewrite_plan(merged, ["struct_2"], graph)
    after = rewrite_graph(graph, plan, merged)
    assert after.names() == ["Fresh"]


def test_warnings_for_missing_and_incomplete_types():
    plan = build_rewrite_plan(merged_node(), ["Node", "ghost"], TypeGraph(), incomplete=["Broken", "Broken"])
    assert plan.substitutions == [("ghost", "Node")]
    assert plan.warnings == [
        "not in the type list (references to them are still rewritten): ghost",
        "1 type(s) could not be examined completely and may keep old references: Broken",
    ]
    many = build_rewrite_plan(merged_node(), ["Node"] + [f"g{i}" for i in range(25)], TypeGraph(), incomplete=[f"b{i}" for i in range(25)])
    assert many.warnings[0].endswith(" ...") and many.warnings[1].endswith(" ...")


def test_unknown_old_width_gives_no_size_delta():
    usage = Usage(SITE_DATA_VAR, "", "0x10", ("data_var", 0x10), named("ghost"))
    plan = build_rewrite_plan(merged_node(), ["Node", "ghost"], TypeGraph(), [usage])
    (site,) = plan.sites
    assert site.by_value and site.size_delta == 0 and plan.resized == []


def test_nothing_to_rewrite():
    plan = build_rewrite_plan(merged_node(), ["Node"], mock_graph(), mock_usages())
    assert plan.substitutions == [] and plan.sites == [] and plan.removals == [] and plan.warnings == []


# ------------------------------------------------------------- cycle detection


def test_direct_by_value_cycle_is_refused():
    a = s("A", 8, Member(0, "b", "struct B", 8, type_expr=named("B")))
    b = s("B", 8, m(0, "x", "int64_t", 8))
    merged, _ = merge_structs([a, b], name="A")
    graph = TypeGraph([struct_type("A", 8, Field("b", 0, named("B"))), struct_type("B", 8, Field("x", 0, INT))])
    with pytest.raises(RewriteError, match=r"contain itself by value: A -> A"):
        build_rewrite_plan(merged, ["A", "B"], graph)


def test_indirect_by_value_cycle_is_refused():
    graph = TypeGraph(
        [
            struct_type("A", 8, Field("c", 0, named("C"))),
            struct_type("C", 8, Field("b", 0, named("B"))),
            struct_type("B", 8, Field("x", 0, INT)),
        ]
    )
    merged = s("A", 8, Member(0, "c", "struct C", 8, type_expr=named("C")))
    with pytest.raises(RewriteError, match=r"A -> C -> A"):
        build_rewrite_plan(merged, ["A", "B"], graph)


def test_cycle_through_a_typedef_is_refused():
    graph = TypeGraph([typedef("T", named("B")), struct_type("B", 8, Field("x", 0, INT))])
    merged = s("A", 8, Member(0, "t", "T", 8, type_expr=TypeExpr.named("T")))
    with pytest.raises(RewriteError, match=r"A -> T -> A"):
        build_rewrite_plan(merged, ["A", "B"], graph)


def test_cycle_through_an_array_and_an_inline_union_is_refused():
    graph = TypeGraph([struct_type("C", 16, Field("u", 0, TypeExpr.union([Field("b", 0, TypeExpr.array(named("B"), 2))], 16)))])
    merged = s("A", 16, Member(0, "c", "struct C", 16, type_expr=named("C")))
    with pytest.raises(RewriteError, match=r"A -> C -> A"):
        build_rewrite_plan(merged, ["A", "B"], graph)


def test_pointer_cycles_are_fine():
    graph = TypeGraph(
        [
            struct_type("A", 8, Field("b", 0, ptr(named("B")))),
            struct_type("B", 8, Field("a", 0, ptr(named("A")))),
        ]
    )
    merged = s("A", 8, Member(0, "b", "struct A*", 8, type_expr=ptr(named("A"))))
    plan = build_rewrite_plan(merged, ["A", "B"], graph)
    assert plan.sites == [] and plan.removals == ["B"]


def test_unrelated_cycles_do_not_stop_the_plan():
    graph = TypeGraph(
        [
            struct_type("X", 8, Field("y", 0, named("Y"))),
            struct_type("Y", 8, Field("x", 0, named("X"))),
            typedef("Loop", TypeExpr.named("Loop")),
            struct_type("B", 8, Field("x", 0, INT)),
            struct_type("UsesB", 8, Field("b", 0, ptr(named("B")))),
        ]
    )
    merged = s("A", 8, Member(0, "x", "struct X", 8, type_expr=named("X")))
    plan = build_rewrite_plan(merged, ["A", "B"], graph)
    assert [site.owner for site in plan.sites] == ["UsesB"]


def test_deep_chain_cycle_is_found_without_recursion():
    types = [struct_type(f"C{i}", 8, Field("n", 0, named(f"C{i + 1}"))) for i in range(5000)]
    types.append(struct_type("C5000", 8, Field("b", 0, named("B"))))
    types.append(struct_type("B", 8, Field("x", 0, INT)))
    graph = TypeGraph(types)
    merged = s("A", 8, Member(0, "c", "struct C0", 8, type_expr=named("C0")))
    with pytest.raises(RewriteError) as info:
        build_rewrite_plan(merged, ["A", "B"], graph)
    assert str(info.value).count(" -> ") == 5002


# -------------------------------------------------------------------- errors


def test_argument_validation():
    graph = mock_graph()
    merged = merged_node()
    with pytest.raises(RewriteError):
        build_rewrite_plan("Node", ["struct_2"], graph)  # type: ignore[arg-type]
    with pytest.raises(RewriteError):
        build_rewrite_plan(merged, ["struct_2"], {})  # type: ignore[arg-type]
    with pytest.raises(RewriteError, match="needs a name"):
        build_rewrite_plan(s(" ", 0), ["struct_2"], graph)
    with pytest.raises(RewriteError, match="list of names"):
        build_rewrite_plan(merged, "struct_2", graph)
    with pytest.raises(RewriteError, match="list of names"):
        build_rewrite_plan(merged, 5, graph)  # type: ignore[arg-type]
    with pytest.raises(RewriteError, match="empty"):
        build_rewrite_plan(merged, ["Node", ""], graph)
    with pytest.raises(RewriteError, match="at most"):
        build_rewrite_plan(merged, [f"n{i}" for i in range(65)], graph)
    with pytest.raises(RewriteError, match="Usage objects"):
        build_rewrite_plan(merged, ["Node", "struct_2"], graph, ["usage"])  # type: ignore[list-item]
    with pytest.raises(RewriteError):
        rewrite_graph(graph, "plan", merged)  # type: ignore[arg-type]
    plan = build_rewrite_plan(merged, ["Node", "struct_2"], graph)
    with pytest.raises(RewriteError, match="different structure"):
        rewrite_graph(graph, plan, s("Other", 0))
    with pytest.raises(RewriteError):
        rewrite_usages(["usage"], plan)  # type: ignore[list-item]


@pytest.mark.parametrize(
    "kwargs, message",
    [
        (dict(kind="bogus"), "unknown usage kind"),
        (dict(kind=SITE_MEMBER), "unknown usage kind"),
        (dict(key=["a"]), "tuple"),
        (dict(key=tuple(range(9))), "tuple"),
        (dict(key=(1.5,)), "int or str"),
        (dict(key=(True,)), "int or str"),
        (dict(key=("k" * 5000,)), "too long"),
        (dict(type="int"), "TypeExpr"),
        (dict(owner=None), "string"),
        (dict(location="x" * 5000), "longer"),
    ],
)
def test_usage_validation(kwargs, message):
    fields = dict(kind=SITE_DATA_VAR, owner="", location="0x0", key=("data_var", 0), type=INT)
    fields.update(kwargs)
    with pytest.raises(ModelError, match=message):
        Usage(**fields)


def test_limits(monkeypatch):
    from struct_merge.core import rewriter

    usages = [Usage(SITE_DATA_VAR, "", hex(i), ("data_var", i), named("struct_2")) for i in range(5)]
    monkeypatch.setattr(rewriter, "MAX_SITES", 3)
    with pytest.raises(RewriteError, match="more than 3 places"):
        build_rewrite_plan(merged_node(), ["Node", "struct_2"], TypeGraph(), usages)
    monkeypatch.setattr(rewriter, "MAX_SITES", 100)
    monkeypatch.setattr(rewriter, "MAX_USAGES", 2)
    with pytest.raises(RewriteError, match="more than 2 usages"):
        build_rewrite_plan(merged_node(), ["Node", "struct_2"], TypeGraph(), usages)


def test_plan_objects():
    site = RewriteSite(SITE_DATA_VAR, "", "0x0", ("data_var", 0), "a", "b", ("x",), True, 4)
    plan = RewritePlan("T", [("x", "T")], [site], ["x"], [])
    assert plan.mapping == {"x": "T"} and plan.resized == [site] and plan.sites_of(SITE_MEMBER) == []
    assert references(TypeExpr.named("x"))[0].by_value
