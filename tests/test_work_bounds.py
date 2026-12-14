"""Work stays bounded (and cancellable) on inputs built to make it grow faster than linearly."""

from __future__ import annotations

import pytest

import binaryninja as bn
from _builders import INT32, build_struct, new_view, ptr, sample_view
from struct_merge import bn_adapter as adapter
from struct_merge.core import naming
from struct_merge.core.limits import MAX_MEMBERS
from struct_merge.core.merge import merge_structs
from struct_merge.core.models import Member, StructDef


class _CountingStruct(bn.StructureType):
    """An inline structure that counts how often its members are listed."""

    reads = 0

    @property
    def members(self):
        type(self).reads += 1
        return super().members


def _shared_inline_view(outer: int, inner: int) -> tuple:
    """A view with ``Big``: ``outer`` members that all use one inline structure of ``inner`` ints."""
    _CountingStruct.reads = 0
    inline = build_struct([(INT32, f"a{i}", 4 * i) for i in range(inner)], width=4 * inner)
    shared = _CountingStruct([bn.StructureMember(m.type, m.name, m.offset) for m in inline.members], 4 * inner)
    big = build_struct([(shared, f"m{j}", 4 * inner * j) for j in range(outer)], width=4 * inner * outer)
    view = new_view()
    view.define_user_type("Big", big)
    return view, big


def test_a_shared_inline_structure_is_read_within_a_budget(monkeypatch):
    view, _ = _shared_inline_view(64, 64)
    structs, warnings = adapter.read_all_structures(view)
    assert [s.name for s in structs] == ["Big"] and not warnings  # within the default budget
    assert len(structs[0].members) == 64 and len(structs[0].members[0].nested.members) == 64

    monkeypatch.setattr(adapter, "MAX_READ_MEMBERS", 1000)
    _CountingStruct.reads = 0
    structs, warnings = adapter.read_all_structures(view)
    assert structs == [] and warnings == ["Big: the structure is too large to examine"]
    assert _CountingStruct.reads <= 2 * (1000 // 64) + 2  # stopped early (was 2 * 64: members and expression)


def test_expression_nodes_of_one_structure_share_a_budget(monkeypatch):
    view, _ = _shared_inline_view(64, 64)
    monkeypatch.setattr(adapter, "MAX_READ_NODES", 500)
    snapshot = adapter.snapshot_types(view)
    assert snapshot.incomplete == ["Big"] and "Big: the type is too large to examine" in snapshot.warnings


def test_a_lone_type_expression_stops_at_the_node_limit(monkeypatch):
    _, big = _shared_inline_view(64, 64)
    assert adapter.expr_from_bn(big).nodes == 1 + 64 * 65  # unchanged below the limit
    monkeypatch.setattr(adapter, "MAX_EXPR_NODES", 500)
    _CountingStruct.reads = 0
    with pytest.raises(adapter._Unsupported, match="too large"):
        adapter.expr_from_bn(big)
    assert _CountingStruct.reads <= 500 // 64 + 2


def test_reading_one_large_structure_polls_for_cancellation():
    view, _ = _shared_inline_view(64, 64)
    calls = []

    def cancelled() -> bool:
        calls.append(1)
        return len(calls) > 1  # the per-type check passes; a later poll inside the read cancels

    with pytest.raises(adapter.Cancelled):
        adapter.read_all_structures(view, cancelled=cancelled)
    calls.clear()
    with pytest.raises(adapter.Cancelled):
        adapter.snapshot_types(view, cancelled=cancelled)


def test_duplicate_names_are_numbered_in_linear_time(monkeypatch):
    calls = []
    original = naming._with_suffix

    def counting(name: str, suffix: str) -> str:
        calls.append(1)
        return original(name, suffix)

    monkeypatch.setattr(naming, "_with_suffix", counting)
    count = 400
    union = StructDef("A", count, [Member(0, "a", f"uint8_t[{k + 1:#x}]", k + 1) for k in range(count)], True)
    merged, _ = merge_structs([union, StructDef("B", count, [], True)])
    assert sorted(m.name for m in merged.members) == sorted(["a"] + [f"a_{n}" for n in range(2, count + 1)])
    assert len(calls) <= 2 * count  # was about count * count / 2

    calls.clear()
    struct = StructDef("S", count, [Member(0, "a", f"uint8_t[{k + 1:#x}]", k + 1) for k in range(count)])
    merged, _ = merge_structs([struct, StructDef("T", count, [])])
    names = sorted(m.name for m in merged.members)
    assert names == sorted(["a", "a_0"] + [f"a_{n}" for n in range(2, count)])
    assert len(calls) <= 3 * count


def test_unique_name_counters_give_the_same_names():
    plain: set = set()
    hinted: set = set()
    counters: dict = {}
    for name in ["x", "x", "x_2", "x", "y", "x", "y"]:
        assert naming.unique_name(name, plain) == naming.unique_name(name, hinted, None, counters)
    assert plain == hinted


def test_generated_padding_does_not_block_a_merge_of_valid_structures():
    count = 9000  # data members fit the limit; with a filler for every gap they would not
    make = lambda name: StructDef(name, 8 * count, [Member(8 * i, f"f{i}", "int32_t", 4) for i in range(count)])
    merged, _ = merge_structs([make("A"), make("B")])
    assert len(merged.members) <= MAX_MEMBERS
    assert [m.name for m in merged.data_members] == [f"f{i}" for i in range(count)]
    small = lambda name: StructDef(name, 16, [Member(0, "a", "int32_t", 4), Member(8, "b", "int32_t", 4)])
    merged, _ = merge_structs([small("A"), small("B")])
    assert [m.name for m in merged.members if m.is_padding] == ["__padding_4", "__padding_c"]


def test_stack_room_is_found_without_rescanning_every_variable(monkeypatch):
    sample = sample_view()
    count = 300
    for index in range(count):
        sample.use.add_variable(f"v{index}", ptr(sample.refs["struct_2"]), storage=-0x10 * (count - index))
    calls = []
    original = adapter._int

    def counting(value):
        calls.append(1)
        return original(value)

    monkeypatch.setattr(adapter, "_int", counting)
    scan = adapter.collect_usages(sample.view, ["struct_2"])
    by_location = {u.location: u for u in scan.usages}
    assert by_location["0x402000 v0"].room == 0x10 and by_location["0x402000 v0"].neighbor == "the stack variable v1"
    assert by_location[f"0x402000 v{count - 1}"].room == -1
    assert len(calls) < 40 * count  # was about 2 * count * count
