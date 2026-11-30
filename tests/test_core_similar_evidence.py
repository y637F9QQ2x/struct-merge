"""Similar structures need real evidence: agreeing members, compatible types, consistent names."""

from __future__ import annotations

import random

import pytest

from _builders import m, s
from struct_merge.core import compare as compare_module
from struct_merge.core.canon import TypeCanon
from struct_merge.core.compare import (
    GROUP_LAYOUT,
    GROUP_SIMILAR,
    MIN_AGREEING_MEMBERS,
    scan_duplicates,
    similarity_score,
)
from struct_merge.core.limits import MAX_MERGE_INPUTS
from struct_merge.core.models import Member, StructDef
from struct_merge.core.report import duplicates_report
from struct_merge.core.typeexpr import TypeExpr


def ptr(offset: int, name: str, target: str) -> Member:
    return Member(offset, name, f"struct {target}*", 8, type_expr=TypeExpr.pointer(TypeExpr.named(target, "struct")))


def six(named: bool = True) -> list:
    """The verified false positive: six unrelated types that all start with an int32_t at 0."""
    structs = [
        s("Point", 8, m(0, "x", "int32_t", 4), m(4, "y", "int32_t", 4)),
        s("Range", 8, m(0, "start", "int32_t", 4), m(4, "end", "int32_t", 4)),
        s("Pair", 16, m(0, "key", "int32_t", 4), m(8, "value", "char*", 8)),
        s("Hdr", 16, m(0, "magic", "int32_t", 4), m(4, "len", "int32_t", 4), m(8, "name", "char*", 8)),
        s("Vec", 16, m(0, "count", "int32_t", 4), m(8, "data", "float*", 8)),
        s("Node", 16, m(0, "id", "int32_t", 4), m(8, "next", "double", 8)),
    ]
    if named:
        return structs
    return [StructDef(f"struct_{i}", x.size, x.members) for i, x in enumerate(structs)]


def test_unrelated_types_are_not_one_similar_group():
    scan = scan_duplicates(six())
    assert scan.counts()[GROUP_SIMILAR] == 0
    # Only exactly equal layouts are listed, as same-layout groups, with a warning about the names.
    assert [(g.kind, g.names) for g in scan.groups] == [(GROUP_LAYOUT, ["Point", "Range"]),
                                                         (GROUP_LAYOUT, ["Pair", "Vec", "Node"])]
    text = duplicates_report(scan, six()).text()
    assert "Differently named types share this layout (Point, Range)" in text
    assert "Differently named types share this layout (Pair, Vec, Node)" in text
    # Without real structure names, the member names and types still keep them apart.
    auto = scan_duplicates(six(named=False))
    assert auto.counts()[GROUP_SIMILAR] == 0
    assert "Differently named" not in duplicates_report(auto).text()


def test_each_reason_on_its_own():
    point, range_, pair, hdr, vec, node = six()
    assert similarity_score(hdr, point) is None  # two real structure names that differ
    auto = six(named=False)
    # Hdr against Point without structure names: x/magic and y/len contradict each other.
    assert similarity_score(auto[3], auto[0]) is None
    assert scan_duplicates([auto[3], auto[0]], threshold=0.0).groups == []
    assert similarity_score(auto[2], auto[4]) is None  # char* against float*: incompatible types
    assert similarity_score(auto[2], auto[5]) is None  # char* against double
    assert similarity_score(auto[2], auto[3]) is None  # only int32_t at 0 agrees (key/magic contradict anyway)


def test_member_names_count_against_a_pair():
    base = [m(0, "x", "int32_t", 4), m(4, "y", "int32_t", 4)]
    a = s("struct_a", 0x18, *base, m(8, "count", "int64_t", 8), m(0x10, "tail", "int64_t", 8))
    b = s("struct_b", 0x20, *base, m(8, "size", "int64_t", 8), m(0x10, "tail", "int64_t", 8), m(0x18, "z", "int64_t", 8))
    assert similarity_score(a, b) == pytest.approx((3 - 1) / 4)  # three places agree, one contradicts
    generated = s("struct_c", 0x18, *base, m(8, "field_8", "int64_t", 8), m(0x10, "field_10", "int64_t", 8))
    assert similarity_score(a, generated) == 1.0  # generated names contradict nothing
    # The score counts the contradiction against the pair, but a group never holds it: count and size
    # at one place keep the two apart whatever else agrees and whatever the threshold.
    assert scan_duplicates([a, b], threshold=0.5).groups == []
    assert scan_duplicates([a, b], threshold=0.0).groups == []
    assert scan_duplicates([a, b], threshold=0.6).groups == []
    (group,) = scan_duplicates([b, generated]).groups  # generated names agree with any real names
    assert group.kind == GROUP_SIMILAR and group.names == ["struct_b", "struct_c"] and group.score == 1.0
    # With both, generated fits each of them, but a and b never share a group.
    (group,) = scan_duplicates([a, b, generated]).groups
    assert group.kind == GROUP_LAYOUT and group.names == ["struct_a", "struct_c"]


def test_real_structure_names_must_agree():
    members = [m(0, "x", "int32_t", 4), m(4, "y", "int32_t", 4)]
    point = s("Point", 8, *members)
    for other in ("Point_1", "_POINT", "tagPOINT", "geo::Point", "Point (2)", "point.3"):
        copy = s(other, 16, *members, m(8, "z", "int64_t", 8))
        assert similarity_score(point, copy) == 1.0, other
    for other in ("Point2", "PointEx", "Range", "tagger"):
        assert similarity_score(point, s(other, 16, *members, m(8, "z", "int64_t", 8))) is None, other
    auto = s("struct_7", 16, *members, m(8, "z", "int64_t", 8))
    assert similarity_score(point, auto) == 1.0  # an analysis-made copy of a named type
    scan = scan_duplicates([point, auto, s("Range", 0x18, *members, m(0x10, "w", "int64_t", 8))])
    # struct_7 fits both, but Point and Range never end up in one group.
    (group,) = scan.groups
    assert group.kind == GROUP_SIMILAR and group.names == ["Point", "struct_7"]


def test_type_compatibility():
    def pair(type_a: str, type_b: str) -> tuple:
        a = s("struct_1", 16, m(0, "n", "int32_t", 4), m(4, "k", "int32_t", 4), m(8, "p", type_a, 8))
        b = s("struct_2", 24, m(0, "n", "int32_t", 4), m(4, "k", "int32_t", 4), m(8, "p", type_b, 8),
              m(16, "q", "int64_t", 8))
        return a, b

    assert similarity_score(*pair("int64_t", "uint64_t")) == pytest.approx(2.5 / 3)  # signedness: half
    assert similarity_score(*pair("struct_3*", "struct_8*")) == pytest.approx(2.5 / 3)  # generated names
    assert similarity_score(*pair("struct_3*", "Foo*")) == pytest.approx(2.5 / 3)
    assert similarity_score(*pair("void*", "Foo*")) == pytest.approx(2.5 / 3)  # a placeholder
    assert similarity_score(*pair("Foo*", "Foo*")) == 1.0
    for type_a, type_b in [("char*", "float*"), ("Foo*", "Bar*"), ("struct_3*", "int32_t*"), ("double", "int64_t"),
                           ("struct_3*", "struct_3**")]:
        assert similarity_score(*pair(type_a, type_b)) is None, (type_a, type_b)
    a = s("struct_1", 16, ptr(0, "next", "struct_1"), m(8, "v", "int32_t", 4), m(12, "w", "int32_t", 4))
    b = s("struct_9", 24, ptr(0, "next", "struct_4"), m(8, "v", "int32_t", 4), m(12, "w", "int32_t", 4),
          m(16, "z", "int64_t", 8))
    assert similarity_score(a, b) == pytest.approx(2.5 / 3)  # itself against another generated structure


def test_a_group_never_holds_incompatible_types():
    """A~B and B~C, but A and C disagree at a place B does not have: C stays out."""
    a = s("struct_a", 16, m(0, "x", "int32_t", 4), m(4, "y", "int32_t", 4), m(8, "p", "double", 8))
    b = s("struct_b", 8, m(0, "x", "int32_t", 4), m(4, "y", "int32_t", 4))
    c = s("struct_c", 24, m(0, "x", "int32_t", 4), m(4, "y", "int32_t", 4), m(8, "p", "char*", 8))
    assert similarity_score(a, b) == 1.0 and similarity_score(b, c) == 1.0 and similarity_score(a, c) is None
    (group,) = scan_duplicates([a, b, c]).groups
    assert group.names == ["struct_a", "struct_b"]
    # The same with A and C of one layout: they are a same-layout group, which never grows into a
    # similar group because its own structures disagree.
    c16 = s("struct_c", 16, m(0, "x", "int32_t", 4), m(4, "y", "int32_t", 4), m(8, "p", "char*", 8))
    assert [(g.kind, g.names) for g in scan_duplicates([a, b, c16]).groups] == [(GROUP_LAYOUT, ["struct_a", "struct_c"])]
    point, range_ = six()[:2]
    wide = s("struct_9", 16, m(0, "x", "int32_t", 4), m(4, "y", "int32_t", 4), m(8, "z", "int64_t", 8))
    assert [(g.kind, g.names) for g in scan_duplicates([point, range_, wide]).groups] == [
        (GROUP_LAYOUT, ["Point", "Range"])  # two real names: struct_9 does not join them
    ]
    # Names: a group with two names at a place counts every further join against it there.
    d = s("struct_d", 16, m(0, "x", "int32_t", 4), m(4, "count", "int32_t", 4), m(8, "q", "int64_t", 8))
    e = s("struct_e", 24, m(0, "x", "int32_t", 4), m(4, "size", "int32_t", 4), m(8, "q", "int64_t", 8),
          m(16, "r", "int64_t", 8))
    f = s("struct_f", 8, m(0, "x", "int32_t", 4), m(4, "len", "int32_t", 4))
    assert similarity_score(d, e) == pytest.approx(1 / 3) and similarity_score(d, f) is None


def test_group_details():
    a = s("Node", 0x10, m(0, "count", "int32_t", 4), m(4, "field_4", "int32_t", 4), m(8, "field_8", "int64_t", 8))
    b = s("struct_2", 0x18, m(0, "field_0", "int32_t", 4), m(4, "flags", "int32_t", 4), m(0x10, "z", "int64_t", 8))
    c = s("struct_3", 0x18, m(0, "field_0", "int32_t", 4), m(4, "field_4", "int32_t", 4), m(8, "q", "void*", 8),
          m(0x10, "z", "int64_t", 8))
    (group,) = scan_duplicates([a, b, c]).groups
    assert group.kind == GROUP_SIMILAR and group.names == ["Node", "struct_2", "struct_3"]
    # struct_2 and struct_3 agree fully; Node joins them through struct_3 (void* against int64_t counts half).
    # The score is the weakest of all three pairs: Node and struct_2 share only two of Node's three places.
    assert similarity_score(a, c) == pytest.approx(2.5 / 3) and similarity_score(a, b) == pytest.approx(2 / 3)
    assert group.score == pytest.approx(2 / 3)
    assert [(member.offset, member.name, count) for member, count in group.shared] == [
        (0, "count", 3), (4, "flags", 3), (8, "q", 2), (0x10, "z", 2),  # real names represent a place
    ]


def test_minimum_agreement_is_two_members():
    assert MIN_AGREEING_MEMBERS == 2
    a = s("struct_1", 16, m(0, "a", "int32_t", 4), m(8, "b", "void*", 8))
    b = s("struct_2", 16, m(0, "a", "int32_t", 4), m(4, "c", "int32_t", 4), m(8, "b", "Foo*", 8))
    assert similarity_score(a, b) == 0.75  # one same type plus one placeholder: two agreeing places


def _random_structs(rng: random.Random, count: int, mode: str) -> list:
    types = [("int32_t", 4), ("int64_t", 8), ("double", 8), ("char*", 8), ("float", 4), ("void*", 8),
             ("int16_t", 2), ("uint32_t", 4), ("float*", 8)]
    words = ["count", "flags", "next", "prev", "data", "size", "buffer", "kind", "value", "ptr", "length"]
    structs = []
    for index in range(count):
        members = [m(0, "field_0" if mode == "generated" else f"{rng.choice(words)}_{index}", "int32_t", 4)]
        offset = 4
        for position in range(rng.randrange(1, 5)):
            type_text, size = rng.choice(types)
            offset = (offset + size - 1) // size * size
            if mode == "generated":
                name = f"field_{offset:x}"
            else:
                name = f"{rng.choice(words)}_{index}_{position}"  # distinct real names in every structure
            members.append(m(offset, name, type_text, size))
            offset += size
        name = f"Type{index}" if mode == "named" else f"struct_{index}"
        structs.append(s(name, offset + (-offset % 8), *members))
    return structs


@pytest.mark.parametrize("mode", ["named", "real_members"])
def test_random_distinct_structures_are_not_similar(mode):
    """300 random distinct types that start with int32_t at 0: no similar groups at all."""
    structs = _random_structs(random.Random(1), 300, mode)
    scan = scan_duplicates(structs)
    assert scan.counts()[GROUP_SIMILAR] == 0 and scan.scanned == 300


def test_random_generated_structures_form_only_consistent_groups():
    """Without any names, groups are only formed from structures that agree with each other pairwise."""
    canon = TypeCanon()
    for seed in range(3):
        structs = _random_structs(random.Random(seed), 300, "generated")
        by_name = {x.name: x for x in structs}
        scan = scan_duplicates(structs, threshold=0.5)
        for group in scan.groups:
            assert len(group.names) <= MAX_MERGE_INPUTS
            if group.kind != GROUP_SIMILAR:
                continue
            assert group.score is not None and 0.5 <= group.score <= 1.0
            members = [by_name[name] for name in group.names]
            for i, left in enumerate(members):
                for right in members[i + 1:]:
                    related = compare_module._relate(compare_module._Profile([left], canon),
                                                     compare_module._Profile([right], canon))
                    assert related is not None, (left.name, right.name)
            _pairwise_consistent(group, by_name)


def _pairwise_consistent(group, by_name, threshold: float = 0.5) -> None:
    """Every two structures of a similar group: compatible, no contradicting names, scoring the threshold."""
    canon = TypeCanon()
    members = [by_name[name] for name in group.names]
    lowest = 1.0
    for i, left in enumerate(members):
        for right in members[i + 1:]:
            related = compare_module._relate(compare_module._Profile([left], canon),
                                             compare_module._Profile([right], canon))
            assert related is not None, (left.name, right.name)
            _, against, _, _ = related
            assert against == 0, (left.name, right.name)
            score = similarity_score(left, right)
            assert score is not None and score >= threshold, (left.name, right.name, score)
            lowest = min(lowest, score)
    assert group.score == pytest.approx(lowest)  # the group's score is its weakest pair


def test_contradicting_same_layout_group_is_never_grown():
    """x/y and start/end contradict each other: a generated structure must not join them."""
    a = s("struct_3", 8, m(0, "x", "int32_t", 4), m(4, "y", "int32_t", 4))
    b = s("struct_8", 8, m(0, "start", "int32_t", 4), m(4, "end", "int32_t", 4))
    c = s("struct_12", 16, m(0, "field_0", "int32_t", 4), m(4, "field_4", "int32_t", 4), m(8, "field_8", "char*", 8))
    assert similarity_score(a, b) is None
    assert similarity_score(a, c) == 1.0 and similarity_score(b, c) == 1.0
    assert [(g.kind, g.names) for g in scan_duplicates([a, b]).groups] == [(GROUP_LAYOUT, ["struct_3", "struct_8"])]
    scan = scan_duplicates([a, b, c])
    assert [(g.kind, g.names) for g in scan.groups] == [(GROUP_LAYOUT, ["struct_3", "struct_8"])]
    assert scan.counts()[GROUP_SIMILAR] == 0
    # One contradicting place is enough: three agreeing names do not outweigh w against q.
    d = s("struct_4", 16, m(0, "x", "int32_t", 4), m(4, "y", "int32_t", 4), m(8, "z", "int32_t", 4),
          m(12, "w", "int32_t", 4))
    e = s("struct_5", 16, m(0, "x", "int32_t", 4), m(4, "y", "int32_t", 4), m(8, "z", "int32_t", 4),
          m(12, "q", "int32_t", 4))
    f = s("struct_6", 24, *(m(o, f"field_{o:x}", "int32_t", 4) for o in range(0, 24, 4)))
    assert [(g.kind, g.names) for g in scan_duplicates([d, e, f]).groups] == [(GROUP_LAYOUT, ["struct_4", "struct_5"])]
    # Names that genuinely agree (only the signedness differs) still let a same-layout group grow.
    e_agrees = s("struct_5", 16, m(0, "x", "int32_t", 4), m(4, "y", "int32_t", 4), m(8, "z", "int32_t", 4),
                 m(12, "w", "uint32_t", 4))
    (group,) = scan_duplicates([d, e_agrees, f]).groups
    assert group.kind == GROUP_SIMILAR and group.names == ["struct_4", "struct_5", "struct_6"]


def test_many_auto_structures_with_contradicting_names_stay_apart():
    """16 six-byte structures named id/size/flags/... at 0 and one generated one: no 100% group of 17."""
    words = ["id", "size", "flags", "c", "a", "b", "data"]
    structs = [s(f"struct_{i}", 6, m(0, words[i % len(words)], "int32_t", 4), m(4, f"w{i % 3}", "int16_t", 2))
               for i in range(16)]
    structs.append(s("struct_99", 16, m(0, "field_0", "int32_t", 4), m(4, "field_4", "int16_t", 2),
                     m(8, "field_8", "char*", 8)))
    scan = scan_duplicates(structs)
    assert scan.counts()[GROUP_SIMILAR] == 0
    assert [(g.kind, len(g.names)) for g in scan.groups] == [(GROUP_LAYOUT, 16)]


def test_every_pair_of_a_grown_group_is_checked():
    """A and B contradict as much as they agree; C (generated) fits both, and the group as a whole too."""
    a = s("struct_a", 16, m(0, "x", "int32_t", 4), m(4, "y", "int32_t", 4), m(8, "field_8", "int32_t", 4),
          m(12, "field_c", "int32_t", 4))
    b = s("struct_b", 24, m(0, "start", "int32_t", 4), m(4, "end", "int32_t", 4),
          *(m(o, f"field_{o:x}", "int32_t", 4) for o in range(8, 24, 4)))
    c = s("struct_c", 32, *(m(o, f"field_{o:x}", "int32_t", 4) for o in range(0, 32, 4)))
    assert similarity_score(a, c) == 1.0 and similarity_score(b, c) == 1.0
    assert not similarity_score(a, b)  # two places agree, two contradict
    canon = TypeCanon()
    grown = compare_module._Profile([a], canon)
    grown.absorb(compare_module._Profile([c], canon))
    # x/start and y/end contradict: neither the whole nor the pairs let b join.
    assert not compare_module._compatible(grown, compare_module._Profile([b], canon))
    assert compare_module._joinable(grown, compare_module._Profile([b], canon), {}) is None
    scan = scan_duplicates([a, b, c])
    (group,) = scan.groups
    assert group.kind == GROUP_SIMILAR and group.names == ["struct_a", "struct_c"] and group.score == 1.0
    _pairwise_consistent(group, {x.name: x for x in (a, b, c)})


def test_a_full_same_layout_group_is_not_checked_pairwise():
    """A same-layout group as large as one merge can never grow, so its pairs are not compared."""
    structs = [s(f"struct_{i}", 12, m(0, "x", "int32_t", 4), m(4, f"y{i}", "int32_t", 4), m(8, "z", "int32_t", 4))
               for i in range(MAX_MERGE_INPUTS)]
    assert not compare_module._Profile(structs, TypeCanon()).consistent
    # Fewer structures are checked: y0/y1 contradict at one place, so they are never grown.
    assert not compare_module._Profile(structs[:MAX_MERGE_INPUTS - 1], TypeCanon()).consistent
    # Names that agree (only the signedness differs) leave a smaller group consistent.
    agreeing = [s(f"struct_{i}", 12, m(0, "x", "int32_t", 4), m(4, "y", "uint32_t" if i % 2 else "int32_t", 4),
                  m(8, "z", "int32_t", 4)) for i in range(MAX_MERGE_INPUTS)]
    assert not compare_module._Profile(agreeing, TypeCanon()).consistent
    assert compare_module._Profile(agreeing[:MAX_MERGE_INPUTS - 1], TypeCanon()).consistent
    pair = [structs[0], s("struct_x", 12, m(0, "a", "int32_t", 4), m(4, "y0", "int32_t", 4), m(8, "c", "int32_t", 4))]
    assert not compare_module._Profile(pair, TypeCanon()).consistent  # one agrees, two contradict
