"""Known-answer vectors: documented structure layouts merged with the generic
structures an analysis tool creates for the same memory.

Layouts (offsets and sizes on x86-64):

* ``LIST_ENTRY``, ``UNICODE_STRING``, ``LARGE_INTEGER`` and ``GUID`` from the
  Windows SDK headers ``winnt.h``, ``ntdef.h`` and ``guiddef.h``, as documented on
  learn.microsoft.com (LIST_ENTRY: Flink 0x0, Blink 0x8, 16 bytes; UNICODE_STRING:
  Length 0x0, MaximumLength 0x2, Buffer 0x8, 16 bytes; LARGE_INTEGER: LowPart 0x0,
  HighPart 0x4 overlaid by QuadPart 0x0, 8 bytes; GUID: Data1 0x0, Data2 0x4,
  Data3 0x6, Data4[8] 0x8, 16 bytes).
* ``struct timespec`` from POSIX ``<time.h>`` under the LP64 System V x86-64 ABI
  (tv_sec 0x0, tv_nsec 0x8, 16 bytes).
"""

from __future__ import annotations

import pytest

from _builders import m, s
from struct_merge.core.compare import compare_structs
from struct_merge.core.merge import MergePolicy, merge_structs
from struct_merge.core.models import CONFLICT_NAME, CONFLICT_TYPE, Member
from struct_merge.core.typeexpr import TypeExpr, referenced_names


def ptr_to(name: str) -> TypeExpr:
    return TypeExpr.pointer(TypeExpr.named(name, "struct"))


def layout(struct):
    return [(x.offset, x.size, x.name, x.type_str, x.is_padding) for x in struct.sorted_members()]


@pytest.mark.parametrize("policy", list(MergePolicy))
def test_list_entry(policy):
    generated = s(
        "struct_1", 16,
        Member(0, "field_0", "struct struct_1*", 8, type_expr=ptr_to("struct_1")),
        Member(8, "field_8", "struct struct_1*", 8, type_expr=ptr_to("struct_1")),
    )
    documented = s(
        "_LIST_ENTRY", 16,
        Member(0, "Flink", "struct _LIST_ENTRY*", 8, type_expr=ptr_to("_LIST_ENTRY")),
        Member(8, "Blink", "struct _LIST_ENTRY*", 8, type_expr=ptr_to("_LIST_ENTRY")),
    )
    merged, conflicts = merge_structs([generated, documented], policy)
    assert merged.name == "_LIST_ENTRY" and merged.size == 16
    assert layout(merged) == [
        (0, 8, "Flink", "struct _LIST_ENTRY*", False),
        (8, 8, "Blink", "struct _LIST_ENTRY*", False),
    ]
    assert [x.kind for x in conflicts] == [CONFLICT_NAME, CONFLICT_NAME]
    assert all(referenced_names(x.type_expr) == ["_LIST_ENTRY"] for x in merged.data_members)
    assert compare_structs(generated, documented).conflicts[0].kind == CONFLICT_NAME


def test_unicode_string():
    generated = s(
        "struct_2", 16, m(0, "field_0", "uint16_t", 2), m(2, "field_2", "uint16_t", 2), m(8, "field_8", "wchar16*", 8)
    )
    documented = s(
        "_UNICODE_STRING", 16, m(0, "Length", "uint16_t", 2), m(2, "MaximumLength", "uint16_t", 2), m(8, "Buffer", "wchar16*", 8)
    )
    merged, conflicts = merge_structs([generated, documented])
    assert layout(merged) == [
        (0, 2, "Length", "uint16_t", False),
        (2, 2, "MaximumLength", "uint16_t", False),
        (4, 4, "__padding_4", "uint8_t[0x4]", True),
        (8, 8, "Buffer", "wchar16*", False),
    ]
    assert len(conflicts) == 3 and {c.kind for c in conflicts} == {CONFLICT_NAME}


def test_large_integer_union():
    parts = s("_LARGE_INTEGER", 8, m(0, "LowPart", "uint32_t", 4), m(4, "HighPart", "int32_t", 4))
    quad = s("struct_3", 8, m(0, "QuadPart", "int64_t", 8))
    merged, conflicts = merge_structs([parts, quad], MergePolicy.UNION_ON_CONFLICT)
    assert merged.name == "_LARGE_INTEGER" and merged.size == 8
    (union,) = merged.data_members
    assert (union.offset, union.size, union.nested.is_union) == (0, 8, True)
    arms = union.nested.members
    assert [(x.name, x.size) for x in arms] == [("alt_0", 8), ("QuadPart", 8)]
    assert layout(arms[0].nested) == [(0, 4, "LowPart", "uint32_t", False), (4, 4, "HighPart", "int32_t", False)]
    assert union.type_str == "union { int64_t QuadPart; struct { uint32_t LowPart; int32_t HighPart; } alt_0; }"
    assert len(conflicts) == 1
    narrow, _ = merge_structs([parts, quad], MergePolicy.PREFER_NAMED)
    assert [x.name for x in narrow.data_members] == ["LowPart", "HighPart"]
    wide, _ = merge_structs([parts, quad], MergePolicy.PREFER_WIDER)
    assert [x.name for x in wide.data_members] == ["QuadPart"]


def test_timespec():
    generated = s("struct_4", 16, m(0, "field_0", "int64_t", 8), m(8, "field_8", "int64_t", 8))
    documented = s("timespec", 16, m(0, "tv_sec", "int64_t", 8), m(8, "tv_nsec", "int64_t", 8))
    merged, _ = merge_structs([generated, documented])
    assert layout(merged) == [(0, 8, "tv_sec", "int64_t", False), (8, 8, "tv_nsec", "int64_t", False)]


@pytest.mark.parametrize("policy", [MergePolicy.PREFER_NAMED, MergePolicy.PREFER_WIDER])
def test_guid_wins_over_a_wrong_guess(policy):
    documented = s(
        "_GUID", 16,
        m(0, "Data1", "uint32_t", 4), m(4, "Data2", "uint16_t", 2), m(6, "Data3", "uint16_t", 2), m(8, "Data4", "uint8_t[0x8]", 8),
    )
    generated = s(
        "struct_5", 16,
        m(0, "field_0", "int32_t", 4), m(4, "field_4", "int16_t", 2), m(6, "field_6", "int16_t", 2), m(8, "field_8", "int64_t", 8),
    )
    merged, conflicts = merge_structs([generated, documented], policy)
    assert merged.name == "_GUID"
    assert layout(merged) == [
        (0, 4, "Data1", "uint32_t", False),
        (4, 2, "Data2", "uint16_t", False),
        (6, 2, "Data3", "uint16_t", False),
        (8, 8, "Data4", "uint8_t[0x8]", False),
    ]
    assert [c.kind for c in conflicts] == [CONFLICT_TYPE] * 4
    result = compare_structs(generated, documented)
    assert [c.kind for c in result.conflicts] == [CONFLICT_TYPE] * 4 and result.similarity == 0.0
    unions, _ = merge_structs([generated, documented], MergePolicy.UNION_ON_CONFLICT)
    assert [(x.offset, x.size) for x in unions.data_members] == [(0, 4), (4, 2), (6, 2), (8, 8)]
    assert all(x.nested is not None and x.nested.is_union for x in unions.data_members)
