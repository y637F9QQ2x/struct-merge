"""Real member names that contradict each other at one place never end up in one similar group.

Generated names (``field_4``) are no evidence that real names agree, and every two
structures of a similar group must reach the similarity threshold, so a structure made
only of generated members cannot pull contradicting structures into a 100% group.
"""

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
    DuplicateScan,
    scan_duplicates,
    similarity_score,
)
from struct_merge.core.naming import is_auto_member_name
from struct_merge.core.report import duplicates_report

REPRO2_NAMES = ["id", "size", "flags", "c", "a", "b", "data"]


def _int32(offset: int, name: str):
    return m(offset, name, "int32_t", 4)


def _generated(name: str, size: int, width: int = 4):
    type_text = {2: "int16_t", 4: "int32_t"}[width]
    return s(name, size, *(m(o, f"field_{o:x}", type_text, width) for o in range(0, size, width)))


def repro1() -> list:
    struct_1 = s("struct_1", 12, _int32(0, "id"), _int32(4, "field_4"), _int32(8, "field_8"))
    struct_2 = s("struct_2", 12, _int32(0, "size"), _int32(4, "field_4"), _int32(8, "field_8"))
    return [struct_1, struct_2, _generated("struct_3", 16)]


def repro2() -> list:
    structs = [
        s(f"struct_{i + 1}", 6, m(0, REPRO2_NAMES[i % len(REPRO2_NAMES)], "int16_t", 2),
          m(2, "field_2", "int16_t", 2), m(4, "field_4", "int16_t", 2))
        for i in range(16)
    ]
    return structs + [_generated("struct_99", 12, 2)]


def _real_names_at(structs: list) -> dict:
    places: dict = {}
    for struct in structs:
        for member in struct.data_members:
            if not is_auto_member_name(member.name):
                places.setdefault((member.offset, member.size), set()).add(member.name)
    return places


def _check_similar_groups(scan: DuplicateScan, structs: list, threshold: float = 0.5) -> None:
    """Every similar group: one real name per place, every pair at the threshold, score = weakest pair."""
    by_name = {x.name: x for x in structs}
    for group in scan.groups:
        if group.kind != GROUP_SIMILAR:
            continue
        members = [by_name[name] for name in group.names]
        assert all(len(names) == 1 for names in _real_names_at(members).values()), group.names
        scores = [similarity_score(a, b) for i, a in enumerate(members) for b in members[i + 1:]]
        assert all(score is not None and score >= threshold for score in scores), (group.names, scores)
        assert group.score == pytest.approx(min(scores))


def test_repro1_contradicting_only_real_place_is_not_similar():
    struct_1, struct_2, struct_3 = structs = repro1()
    assert similarity_score(struct_1, struct_2) == pytest.approx(1 / 3)  # (2 agree - 1 contradicts) / 3
    assert similarity_score(struct_1, struct_3) == 1.0 and similarity_score(struct_2, struct_3) == 1.0
    scan = scan_duplicates(structs)
    assert not any(g.kind == GROUP_SIMILAR and len(g.names) == 3 for g in scan.groups)
    assert scan.counts()[GROUP_SIMILAR] == 0
    # struct_1 and struct_2 share their layout only; id against size keeps struct_3 out.
    assert [(g.kind, g.names) for g in scan.groups] == [(GROUP_LAYOUT, ["struct_1", "struct_2"])]
    canon = TypeCanon()
    assert not compare_module._Profile([struct_1, struct_2], canon).consistent
    assert not compare_module._compatible(compare_module._Profile([struct_1], canon),
                                          compare_module._Profile([struct_2], canon))
    # Whatever the threshold, the contradiction is never outweighed.
    for threshold in (0.0, 0.3, 0.5, 1.0):
        assert scan_duplicates(structs, threshold=threshold).counts()[GROUP_SIMILAR] == 0, threshold
    text = duplicates_report(scan, structs).text()
    assert "Similar:" not in text and "real member names" not in text


def test_repro1_with_different_layouts_is_not_similar():
    """The two contradicting structures of different sizes: no similar pair, and struct_3 joins one of them."""
    struct_1 = s("struct_1", 12, _int32(0, "id"), _int32(4, "field_4"), _int32(8, "field_8"))
    struct_2 = s("struct_2", 16, _int32(0, "size"), _int32(4, "field_4"), _int32(8, "field_8"),
                 _int32(12, "field_c"))
    assert similarity_score(struct_1, struct_2) == pytest.approx(1 / 3)
    for threshold in (0.0, 0.3, 0.5):
        assert scan_duplicates([struct_1, struct_2], threshold=threshold).groups == [], threshold
    struct_3 = _generated("struct_3", 20)
    structs = [struct_1, struct_2, struct_3]
    scan = scan_duplicates(structs)
    (group,) = scan.groups
    assert group.kind == GROUP_SIMILAR and len(group.names) == 2 and "struct_3" in group.names
    assert group.score == 1.0
    _check_similar_groups(scan, structs)


def test_repro2_seven_real_names_at_one_place_never_form_one_group():
    structs = repro2()
    assert len(structs) == 17
    id_struct, size_struct = structs[0], structs[1]
    assert similarity_score(id_struct, size_struct) == pytest.approx(1 / 3)
    lowest = min(similarity_score(a, b) for i, a in enumerate(structs) for b in structs[i + 1:])
    assert lowest == pytest.approx(1 / 3)
    assert len(_real_names_at(structs)[(0, 2)]) == 7
    scan = scan_duplicates(structs)
    assert not any(len(g.names) == 17 for g in scan.groups)
    assert not any(g.kind == GROUP_SIMILAR and g.score == 1.0 and len(g.names) > 4 for g in scan.groups)
    _check_similar_groups(scan, structs)
    # The structures with one name at 0 are identical to each other; the generated one joins at most one
    # of those subsets, never two that name offset 0 differently.
    similar = [g for g in scan.groups if g.kind == GROUP_SIMILAR]
    assert len(similar) <= 1
    for group in similar:
        assert "struct_99" in group.names
        names_at_0 = {structs[int(n.split("_")[1]) - 1].members[0].name for n in group.names if n != "struct_99"}
        assert len(names_at_0) == 1
    identical = [g for g in scan.groups if g.kind == GROUP_IDENTICAL]
    assert len(identical) + len(similar) == len(REPRO2_NAMES)
    text = duplicates_report(scan, structs).text()
    assert "Real member names contradict" not in text
    assert "mostly agree" not in text


def test_threshold_applies_to_every_pair_not_only_to_the_whole():
    """Generated names only: a and b share 2 of 6 places (33%), c covers both. a and b never share a group."""
    a = s("struct_a", 24, *(m(o, f"field_{o:x}", "int32_t", 4) for o in (0, 4)),
          *(m(o, f"field_{o:x}", "int32_t", 4) for o in (8, 12, 16, 20)))
    b = s("struct_b", 40, *(m(o, f"field_{o:x}", "int32_t", 4) for o in (0, 4)),
          *(m(o, f"field_{o:x}", "int32_t", 4) for o in (24, 28, 32, 36)))
    c = _generated("struct_c", 40)
    assert similarity_score(a, b) == pytest.approx(2 / 6)
    assert similarity_score(a, c) == 1.0 and similarity_score(b, c) == 1.0
    canon = TypeCanon()
    grown = compare_module._Profile([a], canon)
    grown.absorb(compare_module._Profile([c], canon))
    other = compare_module._Profile([b], canon)
    assert compare_module._score(grown, other) == 1.0  # the whole alone would pass at 100%
    assert compare_module._joinable(grown, other, {}, 0.5) is None
    assert compare_module._joinable(grown, other, {}, 0.3) == pytest.approx(2 / 6)
    scan = scan_duplicates([a, b, c])
    (group,) = scan.groups
    assert group.kind == GROUP_SIMILAR and len(group.names) == 2 and "struct_c" in group.names
    _check_similar_groups(scan, [a, b, c])
    # A threshold at or below the weakest pair lets all three be one group, scored by that pair.
    (group,) = scan_duplicates([a, b, c], threshold=0.3).groups
    assert group.names == ["struct_a", "struct_b", "struct_c"] and group.score == pytest.approx(2 / 6)
    _check_similar_groups(scan_duplicates([a, b, c], threshold=0.3), [a, b, c], 0.3)


def test_same_layout_group_pairs_are_checked_before_it_grows():
    """A same-layout group whose own pair is below the threshold is not grown."""
    a = s("struct_a", 16, m(0, "field_0", "int32_t", 4), m(4, "field_4", "void*", 8), m(12, "field_c", "void*", 4))
    b = s("struct_b", 16, m(0, "field_0", "int32_t", 4), m(4, "field_4", "Foo*", 8), m(12, "field_c", "Bar*", 4))
    c = s("struct_c", 24, m(0, "field_0", "int32_t", 4), m(4, "field_4", "Foo*", 8), m(12, "field_c", "Bar*", 4),
          m(16, "field_10", "int64_t", 8))
    assert similarity_score(a, b) == pytest.approx(2 / 3)  # one same type, two placeholders
    assert similarity_score(b, c) == 1.0
    assert scan_duplicates([a, b, c], threshold=0.9).groups[0].kind == GROUP_LAYOUT
    (group,) = scan_duplicates([a, b, c], threshold=0.6).groups
    assert group.kind == GROUP_SIMILAR and group.names == ["struct_a", "struct_b", "struct_c"]
    assert group.score == pytest.approx(2 / 3)


def test_genuinely_agreeing_names_still_grow():
    """Sixteen copies with the same names at 0 and a generated structure: one similar group at 100%."""
    copies = [s(f"struct_{i + 1}", 6, m(0, "id", "int16_t", 2), m(2, "field_2", "int16_t", 2),
                m(4, "field_4", "int16_t", 2)) for i in range(16)]
    structs = copies + [_generated("struct_99", 12, 2)]
    (group,) = scan_duplicates(structs).groups
    assert group.kind == GROUP_SIMILAR and len(group.names) == 17 and group.score == 1.0
    _check_similar_groups(scan_duplicates(structs), structs)
    # Real names that agree at every place (and differ only in what is generated) grow as well.
    x = s("struct_a1", 12, _int32(0, "id"), _int32(4, "len"), _int32(8, "field_8"))
    y = s("struct_b2", 16, _int32(0, "id"), _int32(4, "field_4"), _int32(8, "flags"), _int32(12, "field_c"))
    z = s("struct_c3", 20, _int32(0, "field_0"), _int32(4, "len"), _int32(8, "flags"), _int32(12, "n"),
          _int32(16, "field_10"))
    scan = scan_duplicates([x, y, z])
    (group,) = scan.groups
    assert group.kind == GROUP_SIMILAR and group.names == ["struct_a1", "struct_b2", "struct_c3"]
    _check_similar_groups(scan, [x, y, z])
    text = duplicates_report(scan, [x, y, z]).text()
    assert "no member place holds two different real member names" in text
    assert "Real member names contradict" not in text


def test_two_structure_contradiction_is_never_similar():
    x = s("struct_a1", 16, _int32(0, "x"), _int32(4, "y"), _int32(8, "z"), _int32(12, "count"))
    y = s("struct_b2", 20, _int32(0, "x"), _int32(4, "y"), _int32(8, "z"), _int32(12, "size"), _int32(16, "w"))
    assert similarity_score(x, y) == pytest.approx((3 - 1) / 4)
    assert scan_duplicates([x, y], threshold=0.0).groups == []
    assert scan_duplicates([x, y]).groups == []


def test_offset_names_are_generated():
    assert is_auto_member_name("offset_8") and is_auto_member_name("offset_0x1c")
    assert not is_auto_member_name("offset") and not is_auto_member_name("offsets_8")
    a = s("struct_a", 12, _int32(0, "id"), _int32(4, "offset_4"), _int32(8, "offset_8"))
    b = s("struct_b", 16, _int32(0, "id"), _int32(4, "count"), _int32(8, "offset_8"), _int32(12, "offset_c"))
    assert similarity_score(a, b) == 1.0  # offset_4 is no name to contradict count
    (group,) = scan_duplicates([a, b]).groups
    assert group.kind == GROUP_SIMILAR


def test_report_never_claims_agreement_for_contradicting_group():
    """A similar group built elsewhere whose names contradict: the report says so instead."""
    struct_1, struct_2, struct_3 = structs = repro1()
    group = DuplicateGroup([s.name for s in structs], 16, 4, False, GROUP_SIMILAR, 12, (), 1.0, ())
    scan = DuplicateScan([group], 3)
    text = duplicates_report(scan, structs).text()
    assert "no member place holds two different real member names" not in text
    assert "Real member names contradict each other: 0x0: id, size." in text
    markdown = duplicates_report(scan, structs).markdown()
    assert "Real member names contradict each other" in markdown
    # Without the structures, the report relies on the search, which never forms such a group.
    assert "no member place holds two different real member names" in duplicates_report(scan).text()
    # Zero-size members are not places.
    tail = s("struct_d4", 12, _int32(0, "id"), _int32(4, "field_4"), m(8, "tail", "char[0x0]", 0))
    tail2 = s("struct_e5", 12, _int32(0, "id"), _int32(4, "field_4"), m(8, "items", "char[0x0]", 0))
    group = DuplicateGroup(["struct_d4", "struct_e5", "missing"], 12, 3, False, GROUP_SIMILAR, 12, (), 1.0, ())
    text = duplicates_report(DuplicateScan([group], 3), [tail, tail2]).text()
    assert "Real member names contradict" not in text


def test_absorb_keeps_consistency():
    canon = TypeCanon()
    struct_1, struct_2, _ = repro1()
    grown = compare_module._Profile([struct_1], canon)
    assert grown.consistent and grown.paired
    grown.absorb(compare_module._Profile([struct_2], canon))  # skips the checks on purpose
    assert not grown.consistent
    unpaired = compare_module._Profile([struct_1, s("struct_9", 12, _int32(0, "id"), _int32(4, "field_4"),
                                                      m(8, "field_8", "uint32_t", 4))], canon)
    assert unpaired.consistent and not unpaired.paired
