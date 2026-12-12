"""Finding merge candidates: identical families, same-layout groups and similar structures."""

from __future__ import annotations

import pytest

from _builders import m, s
from struct_merge.core import compare as compare_module
from struct_merge.core.canon import TypeCanon
from struct_merge.core.compare import (
    GROUP_IDENTICAL,
    GROUP_LAYOUT,
    GROUP_SIMILAR,
    DuplicateGroup,
    compare_structs,
    duplicate_classes,
    find_duplicate_groups,
    referenced_duplicates,
    scan_duplicates,
    similarity_score,
)
from struct_merge.core.errors import MergeError
from struct_merge.core.limits import MAX_MERGE_INPUTS, MAX_SIMILAR_PAIR_CHECKS, MAX_SIMILAR_WORK
from struct_merge.core.models import CONFLICT_LAYOUT, BaseRef, Member, StructDef
from struct_merge.core.typeexpr import TypeExpr
from struct_merge.core.typegraph import NamedType, TypeGraph


def ptr_member(offset: int, name: str, target: str) -> Member:
    return Member(offset, name, f"struct {target}*", 8, type_expr=TypeExpr.pointer(TypeExpr.named(target, "struct")))


def kinds(scan) -> list:
    return [(group.kind, group.names) for group in scan.groups]


def test_structures_created_from_different_functions_are_similar():
    """Different sizes, different subsets of the same fields (two of them shared)."""
    a = s("struct_2", 0x10, m(0, "field_0", "int32_t", 4), m(4, "field_4", "int32_t", 4), m(8, "field_8", "int64_t", 8))
    b = s("struct_7", 0x18, m(0, "field_0", "int32_t", 4), m(4, "field_4", "int32_t", 4),
          m(0x10, "field_10", "int64_t", 8))
    assert find_duplicate_groups([a, b]) == []  # not the same layout ...
    scan = scan_duplicates([a, b])
    assert kinds(scan) == [(GROUP_SIMILAR, ["struct_2", "struct_7"])]  # ... but merge candidates
    (group,) = scan.groups
    assert (group.size, group.min_size, group.member_count, group.exact) == (0x18, 0x10, 3, False)
    assert similarity_score(a, b) == pytest.approx(2 / 3) and group.score == pytest.approx(2 / 3)
    assert [(member.offset, member.name, count) for member, count in group.shared] == [(0, "field_0", 2),
                                                                                       (4, "field_4", 2)]


def test_one_shared_member_is_no_evidence():
    """Two-member structures that only share an int32_t at 0 are not similar (at any threshold)."""
    a = s("struct_2", 0x10, m(0, "field_0", "int32_t", 4), m(8, "field_8", "int64_t", 8))
    b = s("struct_7", 0x18, m(0, "field_0", "int32_t", 4), m(0x10, "field_10", "int64_t", 8))
    assert similarity_score(a, b) is None
    assert scan_duplicates([a, b], threshold=0.0).groups == []
    # Shared placeholders do not make up for a missing typed agreement.
    c = s("struct_3", 0x10, m(0, "field_0", "void*", 8), m(8, "field_8", "void*", 8))
    d = s("struct_4", 0x18, m(0, "field_0", "Foo*", 8), m(8, "field_8", "Bar*", 8), m(0x10, "x", "int64_t", 8))
    assert similarity_score(c, d) is None


def test_layout_conflicts_rule_out_similarity():
    a = s("A", 16, m(0, "x", "int32_t", 4), m(8, "y", "int64_t", 8))
    b = s("B", 16, m(0, "x", "int32_t", 4), m(4, "z", "int64_t", 8))  # overlaps y differently
    assert similarity_score(a, b) is None and scan_duplicates([a, b]).groups == []
    union = s("U", 16, m(0, "x", "int32_t", 4), m(8, "y", "int64_t", 8), union=True)
    assert similarity_score(a, union) is None
    based = StructDef("D", 16, [m(8, "y", "int64_t", 8), m(0, "x", "int32_t", 4)], bases=(BaseRef("Base", 0, 0),))
    assert similarity_score(a, based) is None


def test_similarity_weights_type_agreement():
    a = s("struct_1", 16, m(0, "x", "int32_t", 4), m(8, "p", "void*", 8))
    typed = s("struct_2", 24, m(0, "x", "int32_t", 4), m(8, "p", "Foo*", 8), m(16, "z", "int64_t", 8))
    assert similarity_score(a, typed) == 0.75  # x agrees, p is a placeholder on one side
    other = s("struct_3", 16, m(0, "x", "float", 4), m(8, "p", "double", 8))
    assert similarity_score(a, other) is None  # int32_t against float: incompatible, whatever else agrees
    assert kinds(scan_duplicates([a, other])) == [(GROUP_LAYOUT, ["struct_1", "struct_3"])]  # still the same layout
    disagree = s("struct_4", 16, m(0, "x", "float", 4), m(8, "p", "Bar*", 8))
    assert similarity_score(other, disagree) is None and similarity_score(typed, disagree) is None
    unsigned = s("struct_5", 16, m(0, "x", "uint32_t", 4), m(8, "p", "Foo*", 8))
    assert similarity_score(typed, unsigned) == 0.75  # only the signedness differs: counts half
    assert scan_duplicates([a, typed], threshold=0.8).groups == []
    assert kinds(scan_duplicates([a, typed], threshold=0.75)) == [(GROUP_SIMILAR, ["struct_1", "struct_2"])]


def test_self_pointers_agree():
    a = s("struct_1", 16, ptr_member(0, "next", "struct_1"), m(8, "v", "int32_t", 4))
    b = s("struct_9", 24, ptr_member(0, "next", "struct_9"), m(8, "v", "int32_t", 4), m(16, "w", "int64_t", 8))
    assert similarity_score(a, b) == 1.0


def test_single_member_structures_are_only_grouped_by_layout():
    one = s("Small", 4, m(0, "x", "int32_t", 4))
    big = s("Big", 24, m(0, "x", "int32_t", 4), m(8, "y", "int64_t", 8), m(16, "z", "int64_t", 8))
    assert similarity_score(one, big) is None and scan_duplicates([one, big]).groups == []


def test_groups_stay_mergeable_as_a_whole():
    """Each pair with C agrees, but A and B overlap differently, so they never end up in one group."""
    a = s("struct_a", 16, m(0, "x", "int32_t", 4), m(4, "w", "int32_t", 4), m(8, "q", "int64_t", 8))
    b = s("struct_b", 0x18, m(0, "x", "int32_t", 4), m(4, "w", "int32_t", 4), m(8, "lo", "int32_t", 4),
          m(0x10, "z", "int64_t", 8))
    c = s("struct_c", 0x18, m(0, "x", "int32_t", 4), m(4, "w", "int32_t", 4), m(0x10, "z", "int64_t", 8))
    assert similarity_score(a, c) == pytest.approx(2 / 3) and similarity_score(b, c) == 1.0
    assert similarity_score(a, b) is None
    (group,) = scan_duplicates([a, b, c]).groups
    assert group.names == ["struct_b", "struct_c"] and group.score == 1.0
    compatible = [s(f"struct_{i}", 32, m(0, "x", "int32_t", 4), m(4, "y", "int32_t", 4),
                    m(8 + 8 * (i % 3), f"v{i}", "int64_t", 8)) for i in range(6)]
    for left in compatible:
        for right in compatible:
            assert left is right or similarity_score(left, right) is not None


def test_group_size_is_bounded():
    structs = [s(f"struct_{i}", 16 + 8 * i, m(0, "x", "int32_t", 4), m(8, "y", "int64_t", 8))
               for i in range(MAX_MERGE_INPUTS + 6)]
    scan = scan_duplicates(structs)
    assert all(len(group.names) <= MAX_MERGE_INPUTS for group in scan.groups)
    assert sum(len(group.names) for group in scan.groups) == len(structs)


def test_similarity_search_stops_at_its_limit(monkeypatch):
    structs = [s(f"S{i}", 16 + 8 * i, m(0, "x", "int32_t", 4), m(8, "y", "int64_t", 8)) for i in range(6)]
    monkeypatch.setattr(compare_module, "MAX_SIMILAR_PAIR_CHECKS", 3)
    scan = scan_duplicates(structs)
    assert scan.truncated
    assert not scan_duplicates(structs, similar=False).truncated


def test_scan_options_and_arguments():
    a = s("struct_2", 0x10, m(0, "field_0", "int32_t", 4), m(4, "field_4", "int32_t", 4), m(8, "field_8", "int64_t", 8))
    b = s("struct_7", 0x18, m(0, "field_0", "int32_t", 4), m(4, "field_4", "int32_t", 4),
          m(0x10, "field_10", "int64_t", 8))
    off = scan_duplicates([a, b], similar=False)
    assert off.groups == [] and not off.similar and off.scanned == 2
    assert off.counts() == {GROUP_IDENTICAL: 0, GROUP_LAYOUT: 0, GROUP_SIMILAR: 0}
    for bad in (-0.1, 1.5, True, "0.5"):
        with pytest.raises(MergeError, match="threshold"):
            scan_duplicates([a, b], threshold=bad)
    with pytest.raises(MergeError):
        scan_duplicates([a, "b"])  # type: ignore[list-item]
    with pytest.raises(MergeError):
        similarity_score(a, "b")  # type: ignore[arg-type]
    twice = scan_duplicates([a, a, b])
    assert twice.groups[0].names == ["struct_2", "struct_7"] and twice.scanned == 3


def test_identical_families_are_found_together():
    child_a = s("struct_3", 8, m(0, "x", "int64_t", 8))
    child_b = s("struct_8", 8, m(0, "x", "int64_t", 8))
    parent_a = s("struct_2", 16, ptr_member(0, "child", "struct_3"), m(8, "n", "int32_t", 4))
    parent_b = s("struct_7", 16, ptr_member(0, "child", "struct_8"), m(8, "n", "int32_t", 4))
    structs = [parent_a, parent_b, child_a, child_b]
    scan = scan_duplicates(structs)
    assert kinds(scan) == [(GROUP_IDENTICAL, ["struct_2", "struct_7"]), (GROUP_IDENTICAL, ["struct_3", "struct_8"])]
    assert [g.names for g in find_duplicate_groups(structs, exact=True)] == [["struct_2", "struct_7"],
                                                                              ["struct_3", "struct_8"]]
    other = s("struct_8", 8, m(0, "x", "double", 8))  # the children differ, so the parents differ too
    split = duplicate_classes([parent_a, parent_b, child_a, other])
    assert split["struct_2"] != split["struct_7"] and split["struct_3"] != split["struct_8"]
    layout = duplicate_classes([parent_a, parent_b, child_a, other], exact=False)
    assert layout["struct_2"] == layout["struct_7"] and layout["struct_3"] == layout["struct_8"]


def test_layout_classes_follow_references():
    small = s("S", 8, m(0, "x", "int64_t", 8))
    wide = s("W", 16, m(0, "x", "int64_t", 8), m(8, "y", "int64_t", 8))
    to_small = s("A", 8, ptr_member(0, "p", "S"))
    to_wide = s("B", 8, ptr_member(0, "p", "W"))
    classes = duplicate_classes([to_small, to_wide, small, wide], exact=False)
    assert classes["A"] != classes["B"]  # same layout, but they point at structures of different layouts
    based = StructDef("D", 8, [], bases=(BaseRef("S", 0, 8),))
    based2 = StructDef("E", 8, [], bases=(BaseRef("W", 0, 8),))
    classes = duplicate_classes([based, based2, small, wide], exact=False)
    assert classes["D"] != classes["E"]
    assert duplicate_classes([StructDef("", 0, [])]) == {}


def test_same_layout_groups_with_only_identical_subsets_are_split():
    p = s("P", 8, m(0, "a", "int64_t", 8))
    q = s("Q", 8, m(0, "a", "int64_t", 8))
    r = s("R", 8, m(0, "b", "double", 8))
    t = s("T", 8, m(0, "b", "double", 8))
    assert kinds(scan_duplicates([p, q, r, t])) == [(GROUP_IDENTICAL, ["P", "Q"]), (GROUP_IDENTICAL, ["R", "T"])]
    u = s("U", 8, m(0, "c", "void*", 8))
    (group,) = scan_duplicates([p, q, r, t, u]).groups
    assert group.kind == GROUP_LAYOUT and group.identical == (("P", "Q"), ("R", "T"))


def test_typedefs_count_as_their_types_when_grouping():
    canon = TypeCanon(TypeGraph([NamedType("DWORD", "typedef", TypeExpr.leaf("uint32_t", 4), 4)]))
    a = s("A", 4, Member(0, "f", "DWORD", 4, type_expr=TypeExpr.named("DWORD")))
    b = s("B", 4, Member(0, "f", "uint32_t", 4, type_expr=TypeExpr.leaf("uint32_t", 4)))
    assert kinds(scan_duplicates([a, b], canon=canon)) == [(GROUP_IDENTICAL, ["A", "B"])]
    assert compare_structs(a, b, canon).identical


def test_duplicate_group_kinds():
    assert DuplicateGroup(["a", "b"], 8, 1, True).kind == GROUP_IDENTICAL
    assert DuplicateGroup(["a", "b"], 8, 1, False).kind == GROUP_LAYOUT
    assert DuplicateGroup(["a", "b"], 8, 1, False, GROUP_SIMILAR, 4).min_size == 4
    with pytest.raises(MergeError, match="kind"):
        DuplicateGroup(["a"], 8, 1, False, "bogus")
    assert DuplicateGroup(["a", "b"], 8, 1, False, GROUP_SIMILAR, 4, score=1).score == 1
    for bad in (-0.1, 1.01, True, "0.5"):
        with pytest.raises(MergeError, match="score"):
            DuplicateGroup(["a", "b"], 8, 1, False, GROUP_SIMILAR, 4, score=bad)


def test_compare_is_bit_exact_and_checks_bases():
    a = s("A", 1, m(0, "lo", "uint8_t", 1, bit_width=4), m(0, "hi", "uint8_t", 1, bit_position=4, bit_width=4))
    b = s("B", 1, m(0, "lo", "uint8_t", 1, bit_width=4))
    result = compare_structs(a, b)
    assert [x.name for x in result.a_only] == ["hi"] and result.conflicts == []
    c = s("C", 1, m(0, "mid", "uint8_t", 1, bit_position=2, bit_width=4))
    assert {conflict.kind for conflict in compare_structs(a, c).conflicts} == {CONFLICT_LAYOUT}
    based = StructDef("D", 8, [m(0, "lo", "uint8_t", 1, bit_width=4)], bases=(BaseRef("Base", 0, 0),))
    differs = compare_structs(b, based)
    assert not differs.same_bases and not differs.identical
    assert compare_structs(based, based).identical
    assert differs.counted == 2


# --------------------------------------------------- referenced duplicates


def family() -> dict:
    structs = [
        s("struct_3", 8, m(0, "x", "int64_t", 8)),
        s("struct_8", 8, m(0, "x", "int64_t", 8)),
        s("Leaf", 8, m(0, "v", "int64_t", 8)),
        s("struct_2", 16, ptr_member(0, "child", "struct_3"), ptr_member(8, "other", "Leaf")),
        s("struct_7", 16, ptr_member(0, "child", "struct_8"), ptr_member(8, "other", "Leaf")),
    ]
    return {struct.name: struct for struct in structs}


def test_referenced_duplicates_are_paired_by_position():
    assert referenced_duplicates(family(), ["struct_2", "struct_7"]) == [("struct_3", ["struct_3", "struct_8"])]
    assert referenced_duplicates(family(), ["struct_7", "struct_2"]) == [("struct_8", ["struct_8", "struct_3"])]
    # One structure that points at two same-layout structures in different members: they are not paired.
    both = dict(family())
    both["Both"] = s("Both", 16, ptr_member(0, "a", "struct_3"), ptr_member(8, "b", "struct_8"))
    both["Both2"] = s("Both2", 16, ptr_member(0, "a", "struct_3"), ptr_member(8, "b", "struct_8"))
    assert referenced_duplicates(both, ["Both", "Both2"]) == []
    assert referenced_duplicates(family(), ["struct_2"]) == []  # nothing to pair with
    with pytest.raises(MergeError):
        referenced_duplicates([], ["x"])  # type: ignore[arg-type]


def test_referenced_duplicates_are_followed_recursively():
    structs = family()
    structs["struct_3"] = s("struct_3", 8, ptr_member(0, "down", "Deep1"))
    structs["struct_8"] = s("struct_8", 8, ptr_member(0, "down", "Deep2"))
    structs["Deep1"] = s("Deep1", 4, m(0, "n", "int32_t", 4))
    structs["Deep2"] = s("Deep2", 4, m(0, "n", "int32_t", 4))
    structs["Base1"] = s("Base1", 4, m(0, "n", "int32_t", 4))
    structs["Base2"] = s("Base2", 4, m(0, "n", "int32_t", 4))
    structs["D1"] = StructDef("D1", 8, [m(4, "k", "int32_t", 4)], bases=(BaseRef("Base1", 0, 4),))
    structs["D2"] = StructDef("D2", 8, [m(4, "k", "int32_t", 4)], bases=(BaseRef("Base2", 0, 4),))
    assert referenced_duplicates(structs, ["struct_2", "struct_7"]) == [
        ("struct_3", ["struct_3", "struct_8"]), ("Deep1", ["Deep1", "Deep2"])
    ]
    assert referenced_duplicates(structs, ["struct_2", "struct_7"], limit=1) == [("struct_3", ["struct_3", "struct_8"])]
    assert referenced_duplicates(structs, ["D1", "D2"]) == [("Base1", ["Base1", "Base2"])]


def test_referenced_duplicates_prefer_real_names():
    structs = family()
    structs["Real"] = s("Real", 8, m(0, "x", "int64_t", 8))
    structs["Holder"] = s("Holder", 8, m(0, "n", "int64_t", 8))
    structs["struct_20"] = s("struct_20", 16, m(0, "n", "int64_t", 8), ptr_member(8, "p", "struct_8"))
    structs["struct_70"] = s("struct_70", 16, m(0, "n", "int64_t", 8), ptr_member(8, "p", "Real"))
    groups = referenced_duplicates(structs, ["Holder", "struct_20", "struct_70"])
    assert groups == [("Real", ["Real", "struct_8"])]


def test_fuzz_scan_invariants():
    import random

    from _builders import random_struct

    rng = random.Random(42)
    canon = TypeCanon()
    similar_groups = 0
    for round_ in range(300):
        # Generated names (struct_N) half of the time, so that similar groups do occur; real names otherwise.
        prefix = "struct_" if round_ % 2 else "S"
        names = [f"{prefix}{i}" for i in range(6)]
        structs = [random_struct(rng, f"{prefix}{i}", self_names=names) for i in range(rng.randrange(0, 12))]
        # Partial copies (what an analysis makes of one object in different functions) give similar groups.
        for base in list(structs):
            sized = [x for x in base.data_members if x.size]
            if len(sized) >= 3 and rng.random() < 0.7:
                kept = rng.sample(sized, rng.randrange(2, len(sized) + 1))
                structs.append(StructDef(f"{prefix}{len(structs)}", base.size + rng.choice([0, 8, 16]), kept))
        threshold = rng.choice([0.3, 0.5, 1.0])
        scan = scan_duplicates(structs, threshold=threshold)
        seen: set = set()
        for group in scan.groups:
            assert 2 <= len(group.names) <= MAX_MERGE_INPUTS and not seen & set(group.names)
            seen |= set(group.names)
            members = [next(x for x in structs if x.name == name) for name in group.names]
            if group.kind == GROUP_SIMILAR:
                similar_groups += 1
                assert prefix == "struct_"  # S0, S1, ... are differently named types
                assert group.score is not None and threshold <= group.score <= 1.0
                for left in members:
                    for right in members:
                        # Every pair stays compatible: mergeable without layout conflicts or incompatible types.
                        profiles = compare_module._Profile([left], canon), compare_module._Profile([right], canon)
                        assert left is right or compare_module._relate(*profiles) is not None
            else:
                assert len({(x.size, tuple(sorted((y.offset, y.size, y.bit_position, y.bit_width)
                                                  for y in x.data_members))) for x in members}) == 1
        assert scan.scanned == len(structs)
    assert similar_groups > 0


class _Counter:
    """Counts :func:`compare._relate` calls (and the member places they compare) and the pairs scored by
    the bucket search (profiles that are not single fixed ones)."""

    def __init__(self, monkeypatch) -> None:
        self.relate = 0
        self.places = 0
        self.scored = 0
        relate = compare_module._relate
        score = compare_module._score

        def counting_relate(left, right):
            self.relate += 1
            self.places += min(len(left.places), len(right.places))
            return relate(left, right)

        def counting_score(left, right):
            if left.singles[0] is not left:  # a unit of the search, not a single structure of _joinable
                self.scored += 1
            return score(left, right)

        monkeypatch.setattr(compare_module, "_relate", counting_relate)
        monkeypatch.setattr(compare_module, "_score", counting_score)


def test_scan_is_fast_enough_for_large_views(monkeypatch):
    import os
    import random
    import time

    from _builders import random_struct

    rng = random.Random(7)
    structs = [random_struct(rng, f"struct_{i}", count=rng.randrange(2, 9)) for i in range(3000)]
    counter = _Counter(monkeypatch)
    start = time.perf_counter()
    scan = scan_duplicates(structs)
    elapsed = time.perf_counter() - start
    assert scan.scanned == 3000
    # Machine-independent guards against an algorithmic regression: the work is bounded by the limits.
    assert counter.relate <= 3 * MAX_SIMILAR_PAIR_CHECKS
    assert counter.places <= MAX_SIMILAR_WORK
    assert counter.scored == MAX_SIMILAR_PAIR_CHECKS and scan.truncated  # this view needs more pairs than that
    if os.environ.get("STRUCT_MERGE_PERF") == "1":  # wall-clock benchmark: opt-in
        assert elapsed < 30


def _wide_family(count: int, places: int) -> list:
    """``count`` structures with ``places`` int32_t members in common and one member of their own each."""
    shared = [Member(4 * i, f"field_{4 * i:x}", "int32_t", 4) for i in range(places)]
    result = []
    for index in range(count):
        offset = 4 * places + 4 * index
        result.append(StructDef(f"struct_{index}", offset + 4, shared + [Member(offset, f"field_{offset:x}", "int32_t", 4)]))
    return result


def test_structures_sharing_many_places_stop_at_the_work_limit(monkeypatch):
    counter = _Counter(monkeypatch)
    scan = scan_duplicates(_wide_family(632, 300))
    assert scan.truncated and scan.scanned == 632
    # The pair limit alone would allow 200,000 pairs of 300 places each; the work limit stops far earlier.
    assert counter.relate <= MAX_SIMILAR_WORK and counter.places <= MAX_SIMILAR_WORK
    assert counter.scored < MAX_SIMILAR_PAIR_CHECKS


def test_the_work_limit_does_not_change_small_results(monkeypatch):
    family = _wide_family(10, 50)
    scan = scan_duplicates(family)
    (group,) = scan.groups
    assert group.kind == GROUP_SIMILAR and group.names == [f"struct_{i}" for i in range(10)]
    assert group.score == pytest.approx(50 / 51) and not scan.truncated
    assert len(group.shared) == 50 and all(count == 10 for _, count in group.shared)
    monkeypatch.setattr(compare_module, "MAX_SIMILAR_WORK", 10**12)
    unlimited = scan_duplicates(family)
    assert unlimited.groups == scan.groups and unlimited.truncated == scan.truncated


def test_a_small_work_limit_stops_joining(monkeypatch):
    structs = [s(f"struct_{i}", 16 + 8 * i, m(0, "x", "int32_t", 4), m(8, "y", "int64_t", 8)) for i in range(6)]
    assert not scan_duplicates(structs).truncated
    monkeypatch.setattr(compare_module, "MAX_SIMILAR_WORK", 3)
    scan = scan_duplicates(structs)
    assert scan.truncated
    assert all(len(group.names) <= MAX_MERGE_INPUTS for group in scan.groups)


def test_the_similarity_search_can_be_cancelled(monkeypatch):
    from struct_merge.core.errors import Cancelled

    counter = _Counter(monkeypatch)
    with pytest.raises(Cancelled):
        scan_duplicates(_wide_family(100, 20), cancelled=lambda: counter.relate > 0)
    assert 0 < counter.relate <= 256  # stopped at the first poll after the first comparison
    assert scan_duplicates(_wide_family(5, 4), cancelled=lambda: False).groups
