"""Compare Structures treats an inline structure and the same members written out like a merge does."""

from __future__ import annotations

from _builders import m, s
from struct_merge.core import compare as compare_module
from struct_merge.core.canon import flat_key, flat_members
from struct_merge.core.compare import compare_structs
from struct_merge.core.merge import merge_structs
from struct_merge.core.models import CONFLICT_LAYOUT, CONFLICT_NAME, CONFLICT_TYPE, Member, StructDef
from struct_merge.core.report import compare_report


def inline(offset: int, name: str, *members: Member, union: bool = False) -> Member:
    inner = StructDef("", max(x.end for x in members), list(members), union)
    return Member(offset, name, "union { ... }" if union else "struct { ... }", inner.size, nested=inner)


def pos(offset: int = 8, x: str = "x", y: str = "y") -> Member:
    return inline(offset, "pos", m(0, x, "int32_t", 4), m(4, y, "int32_t", 4))


def rows(result) -> list:
    return [(c.offset, c.kind, c.member_a.name, c.member_b.name) for c in result.conflicts]


def test_inline_structure_equals_its_members_written_out():
    nested = s("A", 16, m(0, "n", "int32_t", 4), pos())
    flat = s("B", 16, m(0, "n", "int32_t", 4), m(8, "x", "int32_t", 4), m(12, "y", "int32_t", 4))
    for left, right in ((nested, flat), (flat, nested)):
        result = compare_structs(left, right)
        assert result.identical and result.conflicts == [] and result.a_only == [] and result.b_only == []
        assert [(x.offset, x.name, y.offset, y.name) for x, y in result.matching] == [
            (0, "n", 0, "n"), (8, "x", 8, "x"), (12, "y", 12, "y"),
        ]
        (place,) = result.equivalent
        assert [x.name for x in place[0]] + [y.name for y in place[1]] in (["pos", "x", "y"], ["x", "y", "pos"])
        assert result.similarity == 1.0
    # The merge agrees: one form is kept and nothing is lost.
    merged, conflicts = merge_structs([nested, flat])
    assert conflicts and all(c.reconciled for c in conflicts)
    text = compare_report(nested, flat, compare_structs(nested, flat)).text()
    assert "Result: identical: the same members, 1 place written inline in one and member by member" in text
    assert "Written differently (1)" in text and "Differences (0)" in text


def test_inline_and_flat_forms_with_other_names_are_name_conflicts():
    nested = s("A", 16, pos())
    flat = s("B", 16, m(8, "left", "int32_t", 4), m(12, "y", "int32_t", 4))
    result = compare_structs(nested, flat)
    assert not result.identical and rows(result) == [(8, CONFLICT_NAME, "x", "left")]
    assert [(x.name, y.name) for x, y in result.matching] == [("y", "y")] and len(result.equivalent) == 1
    merged, conflicts = merge_structs([nested, flat])
    assert any(not c.reconciled for c in conflicts)  # the merge drops the real name 'left' as well


def test_partial_or_different_inline_contents_stay_layout_conflicts():
    nested = s("A", 16, pos())
    half = s("B", 16, m(8, "x", "int32_t", 4))
    result = compare_structs(nested, half)
    assert rows(result) == [(8, CONFLICT_LAYOUT, "pos", "x")] and result.equivalent == []
    other_types = s("C", 16, m(8, "x", "int32_t", 4), m(12, "y", "float", 4))
    assert {c.kind for c in compare_structs(nested, other_types).conflicts} == {CONFLICT_LAYOUT}
    union = s("D", 16, inline(8, "u", m(0, "x", "int32_t", 4), m(4, "y", "int32_t", 4), union=True))
    assert {c.kind for c in compare_structs(union, s("E", 16, m(8, "x", "int32_t", 4), m(12, "y", "int32_t", 4)))
            .conflicts} == {CONFLICT_LAYOUT}  # inline unions are never expanded


def test_two_inline_forms_at_one_place_are_compared_member_by_member():
    a = s("A", 16, pos())
    renamed = s("B", 16, pos(x="left", y="y"))
    result = compare_structs(a, renamed)
    assert rows(result) == [(8, CONFLICT_NAME, "x", "left")] and len(result.equivalent) == 1
    deeper = s("C", 16, inline(8, "pos", inline(0, "inner", m(0, "x", "int32_t", 4)), m(4, "y", "int32_t", 4)))
    result = compare_structs(a, deeper)
    assert result.identical and len(result.equivalent) == 1
    retyped = s("D", 16, inline(8, "pos", m(0, "x", "int32_t", 4), m(4, "y", "float", 4)))
    assert rows(compare_structs(a, retyped)) == [(8, CONFLICT_TYPE, "pos", "pos")]
    named = s("E", 16, inline(8, "where", m(0, "x", "int32_t", 4), m(4, "y", "int32_t", 4)))
    assert rows(compare_structs(a, named)) == [(8, CONFLICT_NAME, "pos", "where")]  # same shape, other name


def test_places_partly_paired_one_to_one_are_left_alone():
    # A's pos overlaps B's x and B's w; w is paired with A's w (same layout), so the place is not settled.
    a = s("A", 16, pos(), m(12, "w", "int32_t", 4))
    b = s("B", 16, m(8, "x", "int32_t", 4), m(12, "w", "int32_t", 4))
    result = compare_structs(a, b)
    assert result.equivalent == [] and {c.kind for c in result.conflicts} == {CONFLICT_LAYOUT}


def test_a_truncated_comparison_settles_nothing(monkeypatch):
    monkeypatch.setattr(compare_module, "MAX_COMPARE_PAIR_CHECKS", 0)
    nested = s("A", 16, pos())
    flat = s("B", 16, m(8, "x", "int32_t", 4), m(12, "y", "int32_t", 4))
    result = compare_structs(nested, flat)
    assert result.truncated and not result.identical and result.equivalent == []


def test_several_places_and_plain_members_together():
    a = s("A", 0x20, pos(0), m(8, "n", "int32_t", 4), pos(0x10))
    b = s("B", 0x20, m(0, "x", "int32_t", 4), m(4, "y", "int32_t", 4), m(8, "n", "int64_t", 8),
          m(0x10, "x", "int32_t", 4), m(0x14, "y", "int32_t", 4))
    result = compare_structs(a, b)
    assert len(result.equivalent) == 2 and [p[0][0].offset for p in result.equivalent] == [0, 0x10]
    assert rows(result) == [(8, CONFLICT_LAYOUT, "n", "n")]
    assert [x.offset for x, _ in result.matching] == [0, 4, 0x10, 0x14]


def test_flat_members():
    members = [m(0, "n", "int32_t", 4), pos(), inline(16, "u", m(0, "a", "int32_t", 4), union=True)]
    flat = flat_members(members)
    assert [(x.offset, x.name) for x in flat] == [(0, "n"), (8, "x"), (12, "y"), (16, "u")]
    assert flat[0] is members[0]
    assert flat_key(members) == flat_key(flat)
