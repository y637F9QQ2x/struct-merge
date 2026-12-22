from __future__ import annotations

from dataclasses import replace

import pytest

from _builders import m, s
from struct_merge.core.compare import GROUP_SIMILAR, DuplicateGroup, DuplicateScan, compare_structs, scan_duplicates
from struct_merge.core.errors import ModelError
from struct_merge.core.history import MergeRecord
from struct_merge.core.merge import MergePolicy, merge_structs
from struct_merge.core.models import Member, MergeConflict
from struct_merge.core.report import (
    INVISIBLE_CHARACTERS,
    MAX_CELL,
    MAX_GROUP_NAMES,
    MAX_GROUPS,
    MAX_ROWS,
    MAX_SHARED_ROWS,
    Document,
    Link,
    compare_report,
    conflict_summary,
    describe_counts,
    duplicates_report,
    group_label,
    history_report,
    md_escape,
    merge_report,
    policy_label,
)
from struct_merge.core.rewriter import SITE_DATA_VAR, SITE_VARIABLE, ApplyResult, Usage, build_rewrite_plan
from struct_merge.core.typeexpr import Field, TypeExpr
from struct_merge.core.typegraph import NamedType, TypeGraph


@pytest.mark.parametrize(
    "text, expected",
    [
        ("plain text", "plain text"),
        ("a|b", "a\\|b"),
        ("__init__", "\\_\\_init\\_\\_"),
        ("*bold* `code` [link](x) ~s~", "\\*bold\\* \\`code\\` \\[link\\](x) \\~s\\~"),
        ("<script>&", "&lt;script&gt;&amp;"),
        ("back\\slash", "back\\\\slash"),
        ("# heading", "\\# heading"),
        ("- item", "\\- item"),
        ("+ item", "\\+ item"),
        ("= rule", "\\= rule"),
        ("> quote", "&gt; quote"),
        ("12. item", "12\\. item"),
        ("3) item", "3\\) item"),
        ("1.5 bytes", "1\\.5 bytes"),
        ("line\nbreak\ttab", "line break tab"),
        ("bell\x07", "bell"),
        ("0x10 bytes", "0x10 bytes"),
    ],
)
def test_md_escape(text, expected):
    assert md_escape(text) == expected


def test_md_escape_clips():
    text = md_escape("x" * 1000)
    assert len(text) == MAX_CELL and text.endswith("...")


_BIDI_AND_C1 = set("؜‎‏‪‫‬‭‮⁦⁧⁨⁩") | {
    chr(code) for code in range(0x80, 0xA0)
}


def test_bidirectional_and_c1_controls_are_dropped():
    assert md_escape("a‮b⁦c\x85d") == "abcd"
    assert set(INVISIBLE_CHARACTERS) == {ord(ch) for ch in _BIDI_AND_C1}
    name = "Kept‮⁧struct_2⁩‏\x9b"
    doc = Document(name).heading(name).paragraph(name).bullets([name, Link(name, 0x10)]).table([name], [[name]])
    for rendered in (doc.markdown(), doc.text()):
        assert not _BIDI_AND_C1 & set(rendered) and "Keptstruct" in rendered
    assert md_escape("café 名前") == "café 名前"  # other characters stay


def test_document_rendering():
    doc = Document("Title | with pipe")
    doc.heading("Section").paragraph("Some *text*").bullets(["one", "two_2"])
    doc.table(["A", "B"], [["1", "x|y"], ["22", "z"]])
    markdown = doc.markdown()
    assert markdown.startswith("# Title \\| with pipe\n")
    assert "## Section" in markdown and "Some \\*text\\*" in markdown
    assert "- one\n- two\\_2" in markdown
    assert "| A | B |\n|---|---|\n| 1 | x\\|y |\n| 22 | z |" in markdown
    text = doc.text()
    assert text.startswith("Title | with pipe\n=================")
    assert "A   B\n--  ---\n1   x|y\n22  z" in text
    assert "  * one" in text and markdown.endswith("\n") and text.endswith("\n")


def test_document_tables_are_capped():
    doc = Document("Big")
    doc.table(["N"], [[str(i)] for i in range(MAX_ROWS + 5)])
    assert "and 5 more rows" in doc.markdown() and "and 5 more rows" in doc.text()
    assert doc.markdown().count("\n| ") == MAX_ROWS + 1


def test_compare_report():
    a = s("A", 16, m(0, "x", "int32_t", 4), m(4, "flags", "uint32_t", 4, bit_position=1, bit_width=3), m(8, "only", "int64_t", 8))
    b = s("B", 12, m(0, "x", "int32_t", 4), m(4, "flags", "int32_t", 4), m(8, "tail", "int32_t", 4))
    doc = compare_report(a, b, compare_structs(a, b))
    text = doc.text()
    assert "Compare A and B" in text and "The sizes differ: 0x10 and 0xc bytes." in text
    assert "Matching members (1)" in text and "Differences (2)" in text
    assert "Result: 1 of the 3 members of A and 1 of the 3 members of B match exactly." in text
    assert "(bits 1+3)" in text and "Resolution" not in text and "unresolved" not in text
    assert "layout: the members overlap" in text
    same = compare_report(a, a, compare_structs(a, a)).text()
    assert "Result: identical." in same and "sizes differ" not in same and "layout: the members" not in same


def test_compare_report_mentions_truncation(monkeypatch):
    from struct_merge.core import compare as compare_module

    monkeypatch.setattr(compare_module, "MAX_COMPARE_CONFLICTS", 1)
    a = s("A", 8, *[m(0, f"a{i}", "int64_t", 8) for i in range(3)])
    b = s("B", 8, *[m(i, f"b{i}", "char", 1) for i in range(8)])
    assert "stopped early" in compare_report(a, b, compare_structs(a, b)).text()



def test_a_truncated_compare_report_prints_lower_bounds(monkeypatch):
    from struct_merge.core import compare as compare_module

    a = s("A", 64, m(0, "x", "uint8_t[0x40]", 64))
    b = s("B", 64, *[m(i, f"b{i}", "char", 1) for i in range(64)])
    complete = compare_report(a, b, compare_structs(a, b)).text()
    assert "Differences (64)" in complete and "at least" not in complete and "not examined" not in complete
    monkeypatch.setattr(compare_module, "MAX_COMPARE_PAIR_CHECKS", 5)
    text = compare_report(a, b, compare_structs(a, b)).text()
    assert "Differences (at least 5)" in text and "Matching members (at least 0)" in text
    assert "Only in A (at least 0)" in text and "Only in B (at least 0)" in text
    assert "59 members were not examined and are not listed as only in one structure" in text
    monkeypatch.setattr(compare_module, "MAX_COMPARE_PAIR_CHECKS", 63)
    single = compare_report(a, b, compare_structs(a, b)).text()
    assert "1 member was not examined and is not listed as only in one structure: another member may overlap it." in (
        single
    )

def test_duplicates_report():
    structs = [s("struct_1", 4, m(0, "x", "int32_t", 4)), s("struct_2", 4, m(0, "x", "int32_t", 4)),
               s("Other", 4, m(0, "y", "float", 4)), s("Wide", 4, m(0, "y", "float", 4)),
               s("P", 8, m(0, "p", "int64_t", 8)), s("Q", 8, m(0, "q", "double", 8)), s("R", 8, m(0, "q", "double", 8)),
               s("T", 8, m(0, "t", "void*", 8)),
               s("struct_5", 16, m(0, "a", "int32_t", 4), m(4, "d", "int32_t", 4), m(8, "b", "int64_t", 8)),
               s("struct_9", 24, m(0, "a", "int32_t", 4), m(4, "field_4", "int32_t", 4), m(16, "c", "int64_t", 8))]
    scan = scan_duplicates(structs)
    text = duplicates_report(scan, structs).text()
    # The 4-byte structures are two identical pairs; the 8-byte ones share a layout only (Q = R inside it).
    assert "Examined 10 structures and found 4 groups: 2 identical, 1 with the same layout, 1 similar." in text
    assert "#1 Identical: 2 structures, 0x4 bytes" in text
    assert "  * struct_1 (0x4 bytes, 1 member)\n  * struct_2 (0x4 bytes, 1 member)" in text
    assert "#3 Same layout: 4 structures, 0x8 bytes" in text and "Same size and member layout; names" in text
    assert "Identical to each other: Q, R." in text
    assert "#4 Similar: 2 structures, 0x10 to 0x18 bytes" in text
    # A similar group shows its score, a warning and the members its structures share (real names preferred).
    assert "Similarity score: 67% (the lowest score of any two of its structures)." in text
    assert "merge candidates, not proven duplicates" in text
    assert "Members at the same place in more than one of them (2):" in text
    assert "  * a: int32_t @ 0x0+0x4, in both structures\n  * d: int32_t @ 0x4+0x4, in both structures" in text
    assert "To merge a group, run Merge Duplicate Group and choose its number." in text
    assert [group_label(n, g) for n, g in enumerate(scan.groups, 1)] == [
        "#1 Identical: struct_1, struct_2 (2 structures, 0x4 bytes)",
        "#2 Identical: Other, Wide (2 structures, 0x4 bytes)",
        "#3 Same layout: P, Q, R, T (4 structures, 0x8 bytes)",
        "#4 Similar: struct_5, struct_9 (2 structures, 0x10 to 0x18 bytes, score 67%)",
    ]


def test_duplicates_report_lists_every_name_of_a_large_group():
    names = [f"struct_{i}" for i in range(40)]
    group = DuplicateGroup(names, 8, 2, True)
    markdown = duplicates_report(DuplicateScan([group], 40)).markdown()
    assert all(f"- struct\\_{i}\n" in markdown for i in range(40))
    assert group_label(1, group) == (
        "#1 Identical: struct_0, struct_1, struct_2, struct_3 and 36 more (40 structures, 0x8 bytes)"
    )
    huge = DuplicateGroup([f"s{i}" for i in range(MAX_GROUP_NAMES + 3)], 8, 1, False)
    text = duplicates_report(DuplicateScan([huge] * (MAX_GROUPS + 2), 9, truncated=True)).text()
    assert "... and 3 more" in text and "... and 2 more groups (not listed)." in text
    assert "stopped early" in text


def test_duplicates_report_without_groups():
    text = duplicates_report(DuplicateScan([], 7)).text()
    assert "No duplicate structures were found among 7 structures." in text
    assert "or similar ones (likely the same object)" in text
    off = duplicates_report(DuplicateScan([], 1, similar=False)).text()
    assert "among 1 structure. Only structures with the same size and member layout are reported" in off
    truncated = duplicates_report(DuplicateScan([], 2, truncated=True)).text()
    assert "stopped early" in truncated


def test_merge_report_with_a_plan():
    a = s("struct_1", 16, m(0, "field_0", "int32_t", 4), m(8, "q", "int64_t", 8))
    b = s("Node", 16, m(0, "count", "int32_t", 4), m(8, "lo", "int32_t", 4))
    merged, conflicts = merge_structs([b, a], MergePolicy.PREFER_WIDER, name="Node")  # the kept one first
    graph = TypeGraph(
        [
            NamedType("struct_1", "struct", TypeExpr.struct([], 16), 8),
            NamedType("Holder", "struct", TypeExpr.struct([Field("p", 0, TypeExpr.named("struct_1"))], 8), 8),
        ]
    )
    usage = Usage(SITE_DATA_VAR, "g", "0x10 g", ("data_var", 0x10), TypeExpr.pointer(TypeExpr.named("struct_1")))
    plan = build_rewrite_plan(merged, ["Node", "struct_1"], graph, [usage])
    text = merge_report([b, a], merged, conflicts, plan, MergePolicy.PREFER_WIDER.label).text()
    assert text.startswith("Merge preview: Node")
    assert "Merging struct_1 into Node (policy: Prefer wider members)." in text
    assert ("Places that refer to the merged structures and will be retyped: 1 member of another structure, "
            "1 data variable.") in text
    assert "struct_1 will be removed afterwards." in text
    assert "Warnings" in text and "embedded, size +0x8" in text
    assert "Members of other structures (1)" in text and "Data variables (1)" in text
    assert "padding" in text
    assert "struct_1: q: int64_t @ 0x8+0x8" in text  # every conflict side says where it came from
    kept = merge_report([b, a], merged, conflicts, plan, "x", remove_old=False).text()
    assert "struct_1 will be kept (removal is turned off in the settings)." in kept
    with_reasons = replace(plan, keep_reasons=["local variables were not examined"])
    reasons = merge_report([b, a], merged, conflicts, with_reasons, "x").text()
    assert "struct_1 will be kept, not removed, because local variables were not examined." in reasons
    markdown = merge_report([b, a], merged, conflicts, plan, "x", title="Merged").markdown()
    assert markdown.startswith("# Merged: Node")


def test_merge_report_without_a_plan_or_sites():
    a = s("A", 4, m(0, "x", "int32_t", 4))
    merged, conflicts = merge_structs([a])
    text = merge_report([a], merged, conflicts, None, "x").text()
    assert "Result: 0x4 bytes, 1 member, no conflicts." in text
    plan = build_rewrite_plan(merged, ["A"], TypeGraph())
    text = merge_report([a], merged, conflicts, plan, "x").text()
    assert "retyped: nothing else" in text and "Warnings" not in text


def test_merge_report_notes_embedded_members_without_size_change():
    a = s("struct_1", 8, m(0, "x", "int64_t", 8))
    merged, conflicts = merge_structs([s("Node", 8, m(0, "x", "int64_t", 8)), a], name="Node")
    graph = TypeGraph(
        [
            NamedType("struct_1", "struct", TypeExpr.struct([], 8), 8),
            NamedType("Holder", "struct", TypeExpr.struct([Field("v", 0, TypeExpr.named("struct_1"))], 8), 8),
        ]
    )
    plan = build_rewrite_plan(merged, ["Node", "struct_1"], graph)
    text = merge_report([a], merged, conflicts, plan, "x").text()
    assert "embedded" in text and "size +" not in text


def test_history_report():
    assert "No structures have been merged" in history_report([]).text()
    record = MergeRecord("Node", ["struct_2"], "prefer_named", 32, 4, 1, 7, [])
    text = history_report([record]).text()
    assert "1 merge, oldest first." in text and "struct_2" in text and "Prefer named members" in text
    assert "Entries stay in the history when a merge is undone" in text
    assert text.splitlines()[-1].rstrip().endswith("-")
    timed = MergeRecord("Node", ["struct_2"], "", 32, 4, 0, 7, ["struct_2"], "2026-11-29T10:15:00+00:00")
    text = history_report([timed]).text()
    assert "2026-11-29 10:15:00+00:00" in text and "not needed" in text
    names = [f"struct_{i}" for i in range(30)]
    wide = history_report([MergeRecord("Node", names, "prefer_wider", 32, 4, 0, 1, names)]).markdown()
    assert "struct\\_29" in wide  # name lists are not cut at the normal cell width


def test_reports_escape_hostile_names():
    hostile = "<img src=x onerror=alert(1)>|`*_"
    a = s(hostile, 4, Member(0, hostile, hostile, 4))
    markdown = compare_report(a, a, compare_structs(a, a)).markdown()
    assert "<img" not in markdown and "&lt;img" in markdown


def test_links_and_bullets():
    doc = Document("Links").bullets([Link("go *there*", 0x401000), "plain"]).table(["Where"], [[Link("", 0x10)]])
    markdown = doc.markdown()
    assert "- [go \\*there\\*](binaryninja://?expr=0x401000)" in markdown
    assert "|  |" in markdown
    assert "  * go *there*" in doc.text() and str(Link("x", 1)) == "x"
    with pytest.raises(ModelError):
        Link("bad", -1)


def test_merge_report_links_addresses():
    a = s("struct_1", 8, m(0, "x", "int64_t", 8))
    merged, conflicts = merge_structs([s("Node", 8, m(0, "x", "int64_t", 8)), a], name="Node")
    usage = Usage(SITE_DATA_VAR, "g", "0x10 g", ("data_var", 0x10), TypeExpr.pointer(TypeExpr.named("struct_1")),
                  "", 0x10)
    plan = build_rewrite_plan(merged, ["Node", "struct_1"], TypeGraph(), [usage])
    markdown = merge_report([a], merged, conflicts, plan, "x").markdown()
    assert "[0x10 g](binaryninja://?expr=0x10)" in markdown


def test_describe_counts_and_policy_labels():
    assert describe_counts({"data_var": 1, "variable": 2, "member": 0}) == "1 data variable, 2 local variables"
    assert describe_counts({"call": 3, "base": 1}) == "1 base structure reference, 3 call-site type adjustments"
    assert describe_counts({}) == ""
    assert policy_label("prefer_wider") == "Prefer wider members"
    assert policy_label("") == "not needed" and policy_label("future_policy") == "future_policy"


def test_merge_result_report():
    a = s("struct_1", 8, m(0, "field_0", "int32_t", 4))
    b = s("Node", 4, m(0, "count", "int32_t", 4))
    merged, conflicts = merge_structs([b, a], name="Node")
    plan = build_rewrite_plan(merged, ["Node", "struct_1"], TypeGraph())
    result = ApplyResult({"data_var": 2}, 1, ["0x10: gone"], ["struct_1"], ["check this"], [], [], 3)
    text = merge_report([b, a], merged, conflicts, plan, "not needed", result=result).text()
    assert text.startswith("Merge result: Node")
    assert "Merged struct_1 into Node (policy: not needed)." in text and "Node grew from 0x4 to 0x8 bytes." in text
    assert "Retyped 2 data variables; 1 already up to date; 1 skipped (listed below)." in text
    assert "3 other references to Node moved to its new type id" in text
    assert "Removed struct_1." in text and "Skipped (1)" in text and "check this" in text
    kept = ApplyResult({}, 0, [], [], [], ["struct_1"], ["2 places still refer to them"])
    text = merge_report([b, a], merged, conflicts, plan, "x", result=kept).text()
    assert "Retyped nothing." in text and "Kept struct_1 because 2 places still refer to them." in text
    quiet = ApplyResult({}, 0, [], [], [], ["struct_1"], [])
    assert "Kept struct_1." in merge_report([b, a], merged, conflicts, plan, "x", result=quiet).text()


def test_merge_report_lists_further_merges_and_embeds():
    kept = s("Node", 8, m(0, "x", "int64_t", 8))
    old = s("struct_1", 16, m(0, "x", "int64_t", 8), m(8, "y", "int64_t", 8))
    merged, conflicts = merge_structs([kept, old], name="Node")
    leaf = s("Leaf", 4, m(0, "v", "int32_t", 4))
    child, child_conflicts = merge_structs([leaf, s("struct_4", 4, m(0, "w", "int32_t", 4))], name="Leaf")
    graph = TypeGraph([
        NamedType("Node", "struct", TypeExpr.struct([Field("x", 0, TypeExpr.leaf("int64_t", 8))], 8), 8),
        NamedType("Box", "struct", TypeExpr.struct([Field("n", 0, TypeExpr.named("Node", "struct", 8)),
                                                    Field("z", 8, TypeExpr.leaf("int32_t", 4))], 12), 12),
    ])
    usage = Usage(SITE_VARIABLE, "f", "0x400 v", ("variable", 0, 1), TypeExpr.named("Node", "struct", 8), "Node",
                  0x400, 8, "the stack variable w")
    plan = build_rewrite_plan(merged, ["Node", "struct_1"], graph, kept_usages=[usage])
    others = [([leaf, s("struct_4", 4)], child, child_conflicts)]
    text = merge_report([kept, old], merged, conflicts, plan, "x", others=others).text()
    assert "Places that embed a kept structure and change size (2)" in text
    assert "would grow into z at 0x8 of Box" in text
    assert "would grow to 0x10 bytes, but only 0x8 bytes are free before the stack variable w" in text
    assert "Layout problems (2)" in text and "Also merged: struct_4 into Leaf" in text


def test_similar_group_details_without_a_score_or_shared_members():
    group = DuplicateGroup(["struct_1", "struct_2", "struct_3"], 0x18, 3, False, GROUP_SIMILAR, 0x10)
    text = duplicates_report(DuplicateScan([group], 3)).text()
    assert "Similarity score" not in text and "not proven duplicates" in text and "same place" not in text
    shared = tuple((m(8 * i, f"f{i}", "int64_t", 8), 2 + i % 2) for i in range(MAX_SHARED_ROWS + 2))
    group = DuplicateGroup(["struct_1", "struct_2", "struct_3"], 0x1000, 3, False, GROUP_SIMILAR, 0x10, (),
                           0.5, shared)
    text = duplicates_report(DuplicateScan([group], 3)).text()
    assert "Similarity score: 50%" in text and "f0: int64_t @ 0x0+0x8, in 2 of 3 structures" in text
    assert "f1: int64_t @ 0x8+0x8, in all 3 structures" in text and "... and 2 more" in text
    assert group_label(1, group).endswith("(3 structures, 0x10 to 0x1000 bytes, score 50%)")


def test_merge_report_lists_reconciled_entries_apart():
    node = s("Node", 16, m(0, "count", "int32_t", 4), m(8, "next", "int64_t", 8))
    auto = s("struct_2", 16, m(0, "field_0", "int32_t", 4), m(8, "next", "double", 8))
    merged, conflicts = merge_structs([node, auto], name="Node")
    assert [(c.kind, c.reconciled) for c in conflicts] == [("name", True), ("type", False)]
    text = merge_report([node, auto], merged, conflicts, None, "Prefer named members").text()
    assert "Result: 0x10 bytes, 2 members, 1 conflict, 1 difference reconciled (nothing lost)." in text
    assert "Conflicts (1)" in text and "Reconciled, nothing lost (1)" in text
    conflicts_part, reconciled_part = text.split("Reconciled, nothing lost (1)")
    assert "dropped 'next'" in conflicts_part and "dropped 'field_0'" not in conflicts_part
    assert "kept the name 'count', dropped 'field_0'" in reconciled_part
    only_reconciled = [c for c in conflicts if c.reconciled]
    text = merge_report([node, auto], merged, only_reconciled, None, "x", others=[([node, auto], merged, conflicts)]).text()
    assert "Result: 0x10 bytes, 2 members, no conflicts, 1 difference reconciled (nothing lost)." in text
    assert "Also merged: struct_2 into Node" in text and "Reconciled, nothing lost (1):" in text
    also = text.split("Also merged: struct_2 into Node", 1)[1]
    assert "1 conflict, 1 difference reconciled" in also and "dropped 'next'" in also  # its real conflict
    assert "Something was dropped" not in text  # the primary merge has no real conflict


def test_conflict_summary():
    assert conflict_summary([], []) == "no conflicts"
    assert conflict_summary([1, 2], [3]) == "2 conflicts, 1 difference reconciled (nothing lost)"
    assert conflict_summary([], [1, 2]) == "no conflicts, 2 differences reconciled (nothing lost)"


def test_reports_show_base_structures():
    from struct_merge.core.models import BaseRef, StructDef

    derived = StructDef("Derived", 16, [m(8, "x", "int32_t", 4)], bases=(BaseRef("Base", 0, 8),))
    plain = s("Plain", 16, m(8, "x", "int32_t", 4))
    text = compare_report(derived, plain, compare_structs(derived, plain)).text()
    assert "The base structures differ: Base at 0x0 in Derived, none in Plain." in text
    merged, conflicts = merge_structs([derived, plain])
    text = merge_report([derived, plain], merged, conflicts, None, "x").text()
    assert "(base structure)" in text and "Base" in text
    # A conflict member that comes from no listed input (an inherited member) is shown without a source.
    inherited = MergeConflict(0, m(0, "vtable", "void**", 8), m(0, "field_0", "void**", 8), "kept", "name", -1, 1)
    text = merge_report([derived, plain], merged, [inherited], None, "x").text()
    assert "  vtable: void** @ 0x0+0x8  Plain: field_0: void** @ 0x0+0x8" in text
