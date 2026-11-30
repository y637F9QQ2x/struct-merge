"""Rewrite plans: base structures, merges of several structures at once, layout problems."""

from __future__ import annotations

import pytest

from _builders import m, s
from struct_merge.core.errors import ModelError, RewriteError
from struct_merge.core.models import BaseRef, Member, StructDef
from struct_merge.core.rewriter import (
    SITE_BASE,
    SITE_CALL,
    SITE_DATA_VAR,
    SITE_MEMBER,
    SITE_TYPEDEF,
    SITE_VARIABLE,
    ApplyResult,
    RewriteSite,
    Usage,
    build_rewrite_plan,
    rewrite_graph,
)
from struct_merge.core.typeexpr import Field, TypeExpr, referenced_names
from struct_merge.core.typegraph import NamedType, TypeGraph

INT = TypeExpr.leaf("int32_t", 4)
I64 = TypeExpr.leaf("int64_t", 8)


def named(name: str, width: int = 0) -> TypeExpr:
    return TypeExpr.named(name, "struct", width)


def struct_type(name: str, width: int, *fields: Field) -> NamedType:
    return NamedType(name, "struct", TypeExpr.struct(fields, width), width)


def base(name: str, offset: int = 0, width: int = 8) -> Field:
    return Field("", offset, TypeExpr.named(name, "", width), name, base=True)


# ------------------------------------------------------------- inheritance


def inheritance_graph() -> TypeGraph:
    return TypeGraph([
        struct_type("Base", 8, Field("vtable", 0, I64)),
        struct_type("Derived", 16, base("Base"), Field("x", 8, INT)),
        struct_type("struct_5", 8, Field("field_0", 0, I64)),
        struct_type("Child", 16, base("struct_5"), Field("y", 8, INT)),
        NamedType("BaseAlias", "typedef", TypeExpr.named("Base"), 8),
        struct_type("Grand", 24, base("BaseAlias"), Field("z", 16, INT)),
    ])


def test_base_structures_are_retyped():
    merged = s("Base", 8, m(0, "vtable", "int64_t", 8))
    plan = build_rewrite_plan(merged, ["Base", "struct_5"], inheritance_graph())
    (site,) = plan.sites
    assert (site.kind, site.owner, site.location, site.old_type, site.new_type) == (
        SITE_BASE, "Child", "base @ 0x0", "struct_5", "Base"
    )
    assert site.by_value and site.size_delta == 0
    after = rewrite_graph(inheritance_graph(), plan, merged)
    assert after.base_names("Child") == ["Base"] and after.get("Child").definition.fields[0].display == "Base"


@pytest.mark.parametrize("names", [["Base", "Derived"], ["Derived", "Base"], ["Grand", "Base"], ["Base", "Grand"]])
def test_a_class_cannot_be_merged_with_its_base(names):
    merged = StructDef(names[0], 24, [m(16, "z", "int32_t", 4)])
    with pytest.raises(RewriteError, match="inherits from"):
        build_rewrite_plan(merged, names, inheritance_graph())


def test_the_merged_bases_are_checked_too():
    merged = StructDef("Fresh", 16, [m(8, "x", "int32_t", 4)], bases=(BaseRef("struct_5", 0, 8),))
    with pytest.raises(RewriteError, match="'Fresh' inherits from 'struct_5'"):
        build_rewrite_plan(merged, ["Fresh", "struct_5"], inheritance_graph())


def test_base_structures_count_as_embedded_in_the_cycle_check():
    # C inherits from X, and X embeds B, which becomes C: C would contain itself.
    graph = TypeGraph([struct_type("X", 8, Field("b", 0, named("B", 8))), struct_type("B", 8, Field("v", 0, I64))])
    merged = StructDef("C", 16, [m(8, "x", "int32_t", 4)], bases=(BaseRef("X", 0, 8),))
    with pytest.raises(RewriteError, match="contain itself by value: C -> X -> C"):
        build_rewrite_plan(merged, ["C", "B"], graph)


# ------------------------------------------------------- several merges at once


def family_graph() -> TypeGraph:
    return TypeGraph([
        struct_type("struct_3", 8, Field("x", 0, I64)),
        struct_type("struct_8", 8, Field("x", 0, I64)),
        struct_type("struct_2", 16, Field("child", 0, TypeExpr.pointer(named("struct_3"))), Field("n", 8, INT)),
        struct_type("struct_7", 16, Field("child", 0, TypeExpr.pointer(named("struct_8"))), Field("n", 8, INT)),
        struct_type("User", 16, Field("a", 0, TypeExpr.pointer(named("struct_7"))),
                    Field("b", 8, TypeExpr.pointer(named("struct_8")))),
    ])


def test_one_plan_covers_referenced_duplicates():
    parent = s("struct_2", 16, Member(0, "child", "struct struct_3*", 8, type_expr=TypeExpr.pointer(named("struct_3"))),
               m(8, "n", "int32_t", 4))
    child = s("struct_3", 8, m(0, "x", "int64_t", 8))
    usage = Usage(SITE_CALL, "f", "call at 0x10", ("call", 0, 0x10), TypeExpr.function(INT, [TypeExpr.pointer(named("struct_8"))]),
                  "", 0x10)
    plan = build_rewrite_plan(parent, ["struct_2", "struct_7"], family_graph(), [usage],
                              extra=[(child, ["struct_3", "struct_8"])])
    assert plan.substitutions == [("struct_7", "struct_2"), ("struct_8", "struct_3")]
    assert plan.units == [("struct_2", ["struct_7"]), ("struct_3", ["struct_8"])]
    assert plan.removals == ["struct_7", "struct_8"]
    assert [(site.kind, site.owner, site.location, site.new_type) for site in plan.sites] == [
        (SITE_MEMBER, "User", "a @ 0x0", "struct struct_2*"),
        (SITE_MEMBER, "User", "b @ 0x8", "struct struct_3*"),
        (SITE_CALL, "f", "call at 0x10", "int32_t(struct struct_3*)"),
    ]
    assert plan.sites[2].address == 0x10
    after = rewrite_graph(family_graph(), plan, parent, child)
    assert "struct_7" not in after and "struct_8" not in after
    assert referenced_names(after.get("User").definition) == ["struct_2", "struct_3"]
    with pytest.raises(RewriteError):
        rewrite_graph(family_graph(), plan, parent, "child")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "extra, message",
    [
        ([(s("struct_3", 8), ["struct_7"])], "merged twice"),  # struct_7 already goes into struct_2
        ([(s("struct_2", 8), ["struct_8"])], "merged twice"),  # the same target twice
        ([(s("struct_7", 8), ["struct_8"])], "merged twice"),  # a merged name as a target
        ([(s("struct_3", 8), ["struct_2"])], "merged twice"),  # a target merged into another one
        ([("struct_3", ["struct_8"])], "merged StructDef"),
        (5, "extra merges must be a list"),
        ([(s(" ", 8), ["x"])], "needs a name"),
    ],
)
def test_several_merges_are_validated(extra, message):
    parent = s("struct_2", 16, m(8, "n", "int32_t", 4))
    with pytest.raises(RewriteError, match=message):
        build_rewrite_plan(parent, ["struct_2", "struct_7"], family_graph(), extra=extra)


def test_the_number_of_merges_is_bounded(monkeypatch):
    from struct_merge.core import rewriter

    monkeypatch.setattr(rewriter, "MAX_MERGE_UNITS", 1)
    with pytest.raises(RewriteError, match="at most 1"):
        build_rewrite_plan(s("A", 8), ["A", "B"], TypeGraph(), extra=[(s("C", 8), ["D"])])


# ----------------------------------------------------------- layout problems


def growing_graph(kind: str = "struct") -> TypeGraph:
    fields = (Field("v", 0, named("struct_a", 8)), Field("x", 8, INT))
    holder = NamedType("Holder", kind, (TypeExpr.union if kind == "union" else TypeExpr.struct)(fields, 12), 12)
    return TypeGraph([
        struct_type("struct_a", 8, Field("q", 0, I64)),
        struct_type("struct_b", 8, Field("q", 0, I64)),
        holder,
        struct_type("Tail", 8, Field("v", 0, named("struct_b", 8))),
        struct_type("Spacious", 24, Field("v", 0, named("struct_b", 8)), Field("later", 16, INT)),
        struct_type("Outer", 16, Field("h", 0, named("Holder", 12))),
        struct_type("Unknown", 16, Field("v", 0, named("struct_b")), Field("x", 4, INT)),
    ])


def merged_ab() -> StructDef:
    return s("struct_a", 16, m(0, "q", "int64_t", 8), m(8, "r", "int64_t", 8))


def test_growing_members_that_overlap_are_problems():
    plan = build_rewrite_plan(merged_ab(), ["struct_a", "struct_b"], growing_graph())
    sites = {site.owner: site for site in plan.sites}
    assert sites["Tail"].problem == "would grow past the end of Tail (0x8 bytes)"
    assert sites["Spacious"].problem == ""  # grows into free space
    assert sites["Unknown"].problem == ""  # the old width is unknown
    (embed,) = plan.embeds
    assert (embed.owner, embed.location, embed.size_delta) == ("Holder", "v @ 0x0", 8)
    assert embed.problem == "would grow into x at 0x8 of Holder" and embed.old_type == embed.new_type
    assert [site.owner for site in plan.problems] == ["Tail", "Holder"]
    assert any("2 of them would overlap" in w for w in plan.warnings)
    assert any("contain a merged structure by value through other types" in w and "Outer" in w for w in plan.warnings)


def test_union_members_may_grow_until_the_end():
    plan = build_rewrite_plan(merged_ab(), ["struct_a", "struct_b"], growing_graph("union"))
    assert plan.embeds[0].problem == "would grow past the end of Holder (0xc bytes)"


def test_growing_variables_need_room():
    usages = [
        Usage(SITE_DATA_VAR, "g", "0x10", ("data_var", 0x10), named("struct_b", 8), "", 0x10, 8, "the data variable at 0x18"),
        Usage(SITE_DATA_VAR, "h", "0x40", ("data_var", 0x40), named("struct_b", 8), "", 0x40, 64, "the data variable at 0x80"),
        Usage(SITE_VARIABLE, "f", "0x400 v", ("variable", 0, 1), named("struct_b", 8), "", 0x400, 4, ""),
        Usage(SITE_DATA_VAR, "p", "0x90", ("data_var", 0x90), TypeExpr.pointer(named("struct_b", 8)), "", 0x90, 8, "x"),
    ]
    plan = build_rewrite_plan(merged_ab(), ["struct_a", "struct_b"], TypeGraph(growing_graph()), usages)
    problems = {site.location: site.problem for site in plan.sites if site.kind in (SITE_DATA_VAR, SITE_VARIABLE)}
    assert problems == {
        "0x10": "would grow to 0x10 bytes, but only 0x8 bytes are free before the data variable at 0x18",
        "0x40": "",
        "0x400 v": "would grow to 0x10 bytes, but only 0x4 bytes are free",
        "0x90": "",  # a pointer does not grow
    }


def test_kept_structures_that_grow_report_their_embedders():
    kept = [Usage(SITE_DATA_VAR, "g", "0x10", ("data_var", 0x10), named("struct_a", 8), "struct_a", 0x10, 8, "z"),
            Usage(SITE_DATA_VAR, "p", "0x20", ("data_var", 0x20), TypeExpr.pointer(named("struct_a", 8)), "", 0x20)]
    plan = build_rewrite_plan(merged_ab(), ["struct_a", "struct_b"], growing_graph(), kept_usages=kept)
    assert [(e.kind, e.owner) for e in plan.embeds] == [(SITE_MEMBER, "Holder"), (SITE_DATA_VAR, "g")]
    assert plan.embeds[1].problem.endswith("free before z")
    same_size = s("struct_a", 8, m(0, "q", "int64_t", 8))
    assert build_rewrite_plan(same_size, ["struct_a", "struct_b"], growing_graph(), kept_usages=kept).embeds == []
    with pytest.raises(RewriteError, match="Usage objects"):
        build_rewrite_plan(merged_ab(), ["struct_a", "struct_b"], growing_graph(), kept_usages=["x"])


def test_kept_usage_limits(monkeypatch):
    from struct_merge.core import rewriter

    kept = [Usage(SITE_DATA_VAR, "g", hex(i), ("data_var", i), named("struct_a", 8)) for i in range(4)]
    monkeypatch.setattr(rewriter, "MAX_USAGES", 2)
    with pytest.raises(RewriteError, match="more than 2 usages"):
        build_rewrite_plan(merged_ab(), ["struct_a", "struct_b"], growing_graph(), kept_usages=kept)
    monkeypatch.setattr(rewriter, "MAX_USAGES", 100)
    monkeypatch.setattr(rewriter, "MAX_SITES", 1)
    with pytest.raises(RewriteError, match="embed the kept structures"):
        build_rewrite_plan(merged_ab(), ["struct_a", "struct_b"], growing_graph(), kept_usages=kept)


def test_typedef_embeddings_of_a_growing_kept_structure():
    graph = TypeGraph([struct_type("struct_a", 8, Field("q", 0, I64)), NamedType("VA", "typedef", named("struct_a", 8), 8)])
    plan = build_rewrite_plan(merged_ab(), ["struct_a", "ghost"], graph)
    assert [(e.kind, e.owner, e.size_delta) for e in plan.embeds] == [(SITE_TYPEDEF, "VA", 8)]


# ------------------------------------------------------------------ objects


@pytest.mark.parametrize(
    "kwargs, message",
    [
        (dict(address=-2), "usage address"),
        (dict(address=1 << 64), "usage address"),
        (dict(room=-5), "usage room"),
        (dict(neighbor=None), "usage neighbor"),
        (dict(kind=SITE_BASE), "unknown usage kind"),
    ],
)
def test_new_usage_fields_are_validated(kwargs, message):
    fields = dict(kind=SITE_CALL, owner="", location="0x0", key=("call", 0), type=INT)
    fields.update(kwargs)
    with pytest.raises(ModelError, match=message):
        Usage(**fields)


def test_apply_result_and_sites():
    result = ApplyResult({"member": 2, "call": 1})
    assert result.total == 3 and result.kept == [] and result.followed == 0
    site = RewriteSite(SITE_DATA_VAR, "", "0x0", ("data_var", 0), "a", "b", ("x",), True, 4)
    assert site.address == -1 and site.problem == ""
    long = build_rewrite_plan(
        merged_ab(), ["struct_a", "struct_b"],
        TypeGraph([struct_type("struct_b", 8, Field("q", 0, I64)),
                   struct_type("N" * 4090, 8, Field("v", 0, named("struct_b", 8)))]),
    )
    assert len(long.sites[0].problem) <= 4096 and long.sites[0].problem.endswith("...")
