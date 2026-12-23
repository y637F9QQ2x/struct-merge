"""bn_adapter against the fake Binary Ninja API."""

from __future__ import annotations

import pytest

import binaryninja as bn
from _builders import INT8, INT32, INT64, UINT32, VOID, add_struct, build_struct, new_view, ptr, sample_view
from struct_merge import bn_adapter as adapter
from struct_merge.core.errors import ModelError
from struct_merge.core.history import MergeRecord, dumps_history, loads_history
from struct_merge.core.limits import MAX_EXPR_DEPTH
from struct_merge.core.merge import MergePolicy, merge_structs
from struct_merge.core.models import Member, StructDef
from struct_merge.core.rewriter import (
    SITE_DATA_VAR,
    SITE_PARAMETER,
    SITE_RETURN,
    SITE_VARIABLE,
    build_rewrite_plan,
)
from struct_merge.core.typeexpr import KIND_LEAF, KIND_NAMED, KIND_STRUCT, KIND_UNION, Field, TypeExpr


def names_of(t) -> list:
    return [m.name for m in t.members]


def plan_for(sample, names, policy=MergePolicy.PREFER_NAMED, include_variables=True):
    view = sample.view
    snapshot = adapter.snapshot_types(view)
    merged, conflicts = merge_structs([snapshot.structs[n] for n in names], policy, name=names[0])
    scan = adapter.collect_usages(view, names[1:], include_variables=include_variables)
    plan = build_rewrite_plan(merged, names, snapshot.graph, scan.usages, incomplete=snapshot.incomplete)
    return snapshot, merged, conflicts, scan, plan


# ------------------------------------------------------------ conversions


def test_expr_from_bn_covers_every_type_class():
    view = new_view()
    foo = add_struct(view, "Foo", [(INT32, "x", 0)])
    assert adapter.expr_from_bn(INT32) == TypeExpr.leaf("int32_t", 4)
    assert adapter.expr_from_bn(foo) == TypeExpr.named("Foo", "struct", 4)
    assert adapter.expr_from_bn(ptr(foo)) == TypeExpr.pointer(TypeExpr.named("Foo", "struct", 4), 8)
    assert adapter.expr_from_bn(bn.Type.array(foo, 3)) == TypeExpr.array(TypeExpr.named("Foo", "struct", 4), 3, 12)
    function = adapter.expr_from_bn(bn.Type.function(foo, [INT32, ptr(foo)]))
    assert function.kind == "function" and [p.kind for p in function.params] == [KIND_LEAF, "pointer"]
    inline = adapter.expr_from_bn(build_struct([(foo, "a", 0), (INT64, "b", 8)]))
    assert inline.kind == KIND_STRUCT and [f.name for f in inline.fields] == ["a", "b"]
    assert inline.fields[0].display == "struct Foo"
    union = adapter.expr_from_bn(build_struct([(INT32, "a", 0)], variant=bn.StructureVariant.UnionStructureType))
    assert union.kind == KIND_UNION
    registered = view.get_type_by_name("Foo")
    assert adapter.expr_from_bn(registered) == TypeExpr.named("Foo", "struct", 4)
    assert adapter.expr_from_bn(registered, expand_registered=True).kind == KIND_STRUCT
    view.add_type("Color", bn.EnumerationType(["A"], 4))
    color = view.get_type_by_name("Color")
    assert adapter.expr_from_bn(color).kind == KIND_LEAF
    assert adapter.expr_from_bn(ptr(color)).target == TypeExpr.named("Color", "enum", 4)
    unnamed = bn.NamedTypeReferenceType(bn.NamedTypeReferenceClass.StructNamedTypeClass, "id", "", 4)
    assert adapter.expr_from_bn(unnamed).kind == KIND_LEAF
    klass = add_struct(view, "Klass", [(INT32, "x", 0)], variant=bn.StructureVariant.ClassStructureType)
    assert adapter.expr_from_bn(ptr(view.get_type_by_name("Klass"))).target.tag == "class"
    assert klass.named_type_class == bn.NamedTypeReferenceClass.ClassNamedTypeClass


def test_expr_from_bn_refuses_absurd_nesting():
    t = INT32
    for _ in range(MAX_EXPR_DEPTH + 1):
        t = ptr(t)
    with pytest.raises(adapter._Unsupported):
        adapter.expr_from_bn(t)


def test_type_text_and_name_text_never_fail():
    class Broken:
        def get_string(self):
            raise RuntimeError("no")

        def __str__(self):
            raise RuntimeError("no")

    assert adapter.type_text(Broken()) == "?"
    assert adapter.type_text(INT32) == "int32_t"
    assert adapter.name_text(None) == "" and adapter.name_text(Broken()) == ""
    assert adapter.name_text(bn.QualifiedName(["ns", "Foo"])) == "ns::Foo"
    assert adapter.name_text("a\x00b") == "ab"


def test_read_structures():
    sample = sample_view()
    structs = adapter.read_structures(sample.view, ["Node", "struct_2", "Holder"])
    node = structs["Node"]
    assert (node.name, node.size, [m.name for m in node.members]) == ("Node", 16, ["count", "next"])
    assert node.members[1].type_str == "struct Node*" and node.members[1].type_expr.target.name == "Node"
    holder = structs["Holder"]
    union = holder.member_named("u")
    assert union.nested is not None and union.nested.is_union and union.size == 8
    assert holder.member_named("arr").size == 48
    with pytest.raises(adapter.AdapterError, match="not a structure"):
        adapter.read_structures(sample.view, ["PS"])
    with pytest.raises(adapter.AdapterError, match="not a structure"):
        adapter.read_structures(sample.view, ["Missing"])


def test_read_structure_details():
    view = new_view()
    members = [
        bn.StructureMember(UINT32, "ready", 0, bit_position=0, bit_width=1),
        bn.StructureMember(UINT32, "mode", 0, bit_position=1, bit_width=3),
        bn.StructureMember(bn.Type.array(INT8, 4), "_pad", 4),
        bn.StructureMember(INT64, "secret", 8, bn.MemberAccess.PrivateAccess, bn.MemberScope.StaticScope),
    ]
    add_struct(view, "Flags", members, width=16)
    flags = adapter.read_structures(view, ["Flags"])["Flags"]
    assert [(m.name, m.bit_position, m.bit_width, m.is_padding) for m in flags.members] == [
        ("ready", 0, 1, False), ("mode", 1, 3, False), ("_pad", 0, 0, True), ("secret", 0, 0, False)
    ]
    add_struct(view, "BadBits", [bn.StructureMember(INT8, "b", 0, bit_position=9, bit_width=1)])
    with pytest.raises(adapter.AdapterError, match="bit field"):
        adapter.read_structures(view, ["BadBits"])
    add_struct(view, "Grows", [(INT32, "x", 12)], width=4)
    assert adapter.read_structures(view, ["Grows"])["Grows"].size == 16


def test_bit_fields_with_normalized_offsets_keep_the_structure_size():
    """Binary Ninja moves a bit field's offset forward to keep bit_position in 0..7:
    ``uint32_t lo:10; uint32_t hi:10;`` stores ``hi`` at offset 1, bit 2."""
    view = new_view()
    members = [
        bn.StructureMember(UINT32, "lo", 0, bit_position=0, bit_width=10),
        bn.StructureMember(UINT32, "hi", 1, bit_position=2, bit_width=10),
    ]
    add_struct(view, "Packed", members, width=4)
    add_struct(view, "struct_4", [(UINT32, "field_0", 0)], width=4)
    packed = adapter.read_structures(view, ["Packed"])["Packed"]
    assert packed.size == 4
    assert [(m.offset, m.size, m.bit_position, m.bit_width) for m in packed.members] == [(0, 2, 0, 10), (1, 2, 2, 10)]
    snapshot = adapter.snapshot_types(view)
    names = ["Packed", "struct_4"]
    merged, _ = merge_structs([snapshot.structs[n] for n in names], name="Packed")
    assert merged.size == 4
    plan = build_rewrite_plan(merged, names, snapshot.graph)
    adapter.apply_merge(view, snapshot, names, merged, plan, adapter.UsageScan())
    result = view.get_type_by_name("Packed")
    assert result.width == 4
    assert [(m.name, m.offset, m.bit_position, m.bit_width, m.type.width) for m in result.members] == [
        ("lo", 0, 0, 10, 4), ("hi", 1, 2, 10, 4)
    ]


def test_list_structures_and_names():
    sample = sample_view()
    add_struct(sample.view, ["ns", "Inner"], [(INT32, "x", 0)])
    add_struct(sample.view, "U", [(INT32, "a", 0)], variant=bn.StructureVariant.UnionStructureType)
    infos, qualified = adapter.list_structures(sample.view)
    assert [i.name for i in infos] == ["Holder", "Node", "ns::Inner", "struct_2", "struct_7", "U", "Unrelated"]
    assert next(i for i in infos if i.name == "U").is_union
    assert next(i for i in infos if i.name == "struct_2").members == 3
    assert qualified["ns::Inner"] == bn.QualifiedName(["ns", "Inner"])
    structs = adapter.read_structures(sample.view, ["ns::Inner"], qualified)
    assert structs["ns::Inner"].size == 4


def test_read_all_structures_skips_unreadable_ones():
    view = new_view()
    add_struct(view, "Good", [(INT32, "x", 0)])
    add_struct(view, "Bad", [bn.StructureMember(INT8, "b", 0, bit_position=3, bit_width=7)])
    calls = []
    structs, warnings = adapter.read_all_structures(view, progress=lambda done, total: calls.append((done, total)))
    assert [s.name for s in structs] == ["Good"] and len(warnings) == 1 and "Bad" in warnings[0]
    assert calls == [(0, 2)]
    with pytest.raises(adapter.Cancelled):
        adapter.read_all_structures(view, cancelled=lambda: True)


def test_type_list_errors():
    class NoTypes:
        @property
        def types(self):
            raise RuntimeError("closed")

    with pytest.raises(adapter.AdapterError, match="cannot be read"):
        adapter.list_structures(NoTypes())


# ---------------------------------------------------------------- snapshot


def test_snapshot_types():
    sample = sample_view()
    snapshot = adapter.snapshot_types(sample.view)
    graph = snapshot.graph
    assert {t.name: t.kind for t in graph} == {
        "Node": "struct", "struct_2": "struct", "struct_7": "struct", "PS": "typedef", "VS": "typedef",
        "Holder": "struct", "Color": "enum", "Unrelated": "struct",
    }
    assert graph.get("PS").definition.kind == "pointer"
    assert graph.get("VS").definition == TypeExpr.named("struct_2", "struct", 24)
    assert graph.width_of("VS") == 24
    assert set(snapshot.structs) == {"Node", "struct_2", "struct_7", "Holder", "Unrelated"}
    assert len(snapshot.bn_members["struct_2"]) == 3
    assert snapshot.qname("struct_2") == bn.QualifiedName("struct_2") and snapshot.qname("x") == "x"
    assert snapshot.warnings == [] and snapshot.incomplete == []


def test_snapshot_warnings():
    view = new_view()
    add_struct(view, ["a", "b"], [(INT32, "x", 0)])
    add_struct(view, ["a::b"], [(INT32, "y", 0)])
    add_struct(view, "Bad", [bn.StructureMember(INT8, "b", 0, bit_position=8, bit_width=1)])
    view.add_type([""], INT32)
    snapshot = adapter.snapshot_types(view)
    assert snapshot.structs["a::b"].members[0].name == "x"
    assert any("two types are named 'a::b'" in w for w in snapshot.warnings)
    assert any("empty or overlong" in w for w in snapshot.warnings)
    assert snapshot.incomplete == ["Bad"] and snapshot.graph.get("Bad").kind == "other"
    progress = []
    adapter.snapshot_types(view, progress=lambda d, t: progress.append(t))
    assert progress == [4]
    with pytest.raises(adapter.Cancelled):
        adapter.snapshot_types(view, cancelled=lambda: True)


# ------------------------------------------------------------------ usages


def test_collect_usages():
    sample = sample_view()
    scan = adapter.collect_usages(sample.view, ["struct_2", "struct_7"])
    summary = [(u.kind, u.owner, u.location, u.display) for u in scan.usages]
    assert summary == [
        (SITE_DATA_VAR, "g_node", "0x400010 g_node", "struct struct_2"),
        (SITE_DATA_VAR, "", "0x400200", "struct struct_7*"),
        (SITE_RETURN, "make", "0x401000", "struct struct_2*"),
        (SITE_PARAMETER, "use", "0x402000 parameter 1 pp", "struct struct_2**"),
        (SITE_VARIABLE, "use", "0x402000 local1", "struct struct_2*"),
        (SITE_VARIABLE, "use", "0x402000 local2", "struct struct_7"),
    ]
    assert scan.objects[("function", 0)] is sample.make and scan.objects[("function", 1)] is sample.use
    assert scan.objects[(SITE_DATA_VAR, 0x400010)] == 0x400010
    func, var = scan.objects[scan.usages[4].key]
    assert func is sample.use and var.name == "local1"
    assert scan.warnings == []
    without = adapter.collect_usages(sample.view, ["struct_2"], include_variables=False)
    assert [u.kind for u in without.usages] == [SITE_DATA_VAR, SITE_RETURN, SITE_PARAMETER]
    assert adapter.collect_usages(sample.view, []).usages == []


def test_collect_usages_progress_cancel_and_broken_objects(monkeypatch):
    sample = sample_view()
    calls = []
    adapter.collect_usages(sample.view, ["struct_2"], progress=lambda d, t: calls.append((d, t)))
    assert calls == [(0, 5)]
    with pytest.raises(adapter.Cancelled):
        adapter.collect_usages(sample.view, ["struct_2"], cancelled=lambda: True)

    def broken(self):
        raise RuntimeError("function went away")

    monkeypatch.setattr(bn.FakeFunction, "type", property(broken))
    scan = adapter.collect_usages(sample.view, ["struct_2"])
    assert [u.kind for u in scan.usages] == [SITE_DATA_VAR]
    assert len(scan.warnings) == 2 and "function went away" in scan.warnings[0]

    class NoView:
        data_vars = property(broken)

    with pytest.raises(adapter.AdapterError):
        adapter.collect_usages(NoView(), ["x"])


def test_broken_data_variable_is_reported():
    sample = sample_view()

    class Weird:
        @property
        def type(self):
            raise RuntimeError("bad type")

    original = sample.view.data_vars
    sample.view.__class__ = type("Patched", (bn.FakeBinaryView,), {"data_vars": property(lambda self: {**original, 0x10: Weird()})})
    scan = adapter.collect_usages(sample.view, ["struct_2"])
    assert any("0x10" in w and "bad type" in w for w in scan.warnings)


# ------------------------------------------------------------------- apply


def test_apply_merge_end_to_end():
    sample = sample_view()
    view = sample.view
    names = ["Node", "struct_2", "struct_7"]
    snapshot, merged, conflicts, scan, plan = plan_for(sample, names)
    result = adapter.apply_merge(view, snapshot, names, merged, plan, scan)

    node = view.get_type_by_name("Node")
    assert names_of(node) == ["count", "next", "field_10"] and node.width == 24
    next_type = node["next"].type
    assert next_type.target.name == "Node" and next_type.target.type_id == view.get_type_id("Node")
    holder = view.get_type_by_name("Holder")
    assert holder["p"].type.get_string() == "struct Node*"
    assert holder["arr"].type.get_string() == "struct Node[0x2]"
    assert holder["cb"].type.get_string() == "void (*)(struct Node* item)"
    assert holder["u"].type.members[0].type.get_string() == "struct Node*"
    assert view.get_type_by_name("PS").get_string() == "struct Node*"
    assert view.get_type_by_name("VS").get_string() == "struct Node"
    assert view.get_data_var_at(0x400010).type.get_string() == "struct Node"
    assert view.get_data_var_at(0x400200).type.get_string() == "struct Node*"
    assert sample.make.type.return_value.get_string() == "struct Node*"
    assert sample.use.type.parameters[0].type.get_string() == "struct Node**"
    assert sample.use.get_variable_by_name("local1").type.get_string() == "struct Node*"
    assert sample.use.get_variable_by_name("local2").type.get_string() == "struct Node"
    assert view.get_type_by_name("struct_2") is None and view.get_type_by_name("struct_7") is None
    assert result.removed == ["struct_2", "struct_7"] and result.skipped == []
    assert result.retyped == {"member": 4, "typedef": 2, "data_var": 2, "return": 1, "parameter": 1, "variable": 2}
    assert result.total == 12 and result.unchanged == 0
    assert view.transactions == ["begin", "commit"] and view.analysis_updates == 1
    assert ("undefine_type", "struct_7") in view.type_events and ("undefine_user_type", "struct_2") in view.type_events
    # struct_2's generated names lose against Node's; struct_7 agrees with Node completely.
    assert [(c.kind, c.member_a.name, c.member_b.name) for c in conflicts] == [
        ("name", "count", "field_0"), ("name", "next", "field_8")
    ]


def test_apply_merge_can_keep_the_old_types():
    sample = sample_view()
    names = ["Node", "struct_2"]
    snapshot, merged, _, scan, plan = plan_for(sample, names)
    result = adapter.apply_merge(sample.view, snapshot, names, merged, plan, scan, remove_old=False)
    assert result.removed == [] and sample.view.get_type_by_name("struct_2") is not None
    assert sample.view.get_type_by_name("PS").get_string() == "struct Node*"


def test_apply_merge_preserves_access_scope_and_bit_fields():
    view = new_view()
    add_struct(view, "A", [
        bn.StructureMember(UINT32, "ready", 0, bit_position=0, bit_width=1),
        bn.StructureMember(INT64, "secret", 8, bn.MemberAccess.PrivateAccess, bn.MemberScope.StaticScope),
    ], width=16)
    add_struct(view, "struct_9", [(UINT32, "field_0", 0), (INT64, "field_8", 8)], width=16)
    snapshot = adapter.snapshot_types(view)
    merged, _ = merge_structs([snapshot.structs["A"], snapshot.structs["struct_9"]], MergePolicy.PREFER_NAMED, name="A")
    plan = build_rewrite_plan(merged, ["A", "struct_9"], snapshot.graph)
    adapter.apply_merge(view, snapshot, ["A", "struct_9"], merged, plan, adapter.UsageScan())
    members = view.get_type_by_name("A").members
    assert [(m.name, m.bit_position, m.bit_width) for m in members] == [("ready", 0, 1), ("secret", 0, 0)]
    assert members[1].access == bn.MemberAccess.PrivateAccess and members[1].scope == bn.MemberScope.StaticScope


def test_the_kept_structure_keeps_its_kind_packing_alignment_and_bases():
    view = new_view()
    base = add_struct(view, "Base", [(INT64, "vtable", 0)], width=8)
    builder = bn.StructureBuilder.create(
        [bn.StructureMember(INT32, "x", 8)], type=bn.StructureVariant.ClassStructureType, packed=True, width=12
    )
    builder.alignment = 4
    builder.base_structures = [bn.BaseStructure(base, 0, 8)]
    view.add_type("Derived", builder.immutable_copy())
    add_struct(view, "struct_5", [(INT32, "field_8", 8), (INT32, "y", 12)], width=16)
    snapshot = adapter.snapshot_types(view)
    assert snapshot.graph.get("Derived").kind == "class"
    names = ["Derived", "struct_5"]
    merged, _ = merge_structs([snapshot.structs[n] for n in names], name="Derived")
    plan = build_rewrite_plan(merged, names, snapshot.graph)
    adapter.apply_merge(view, snapshot, names, merged, plan, adapter.UsageScan())
    derived = view.get_type_by_name("Derived")
    assert derived.type == bn.StructureVariant.ClassStructureType and derived.packed and derived.alignment == 4
    assert derived.base_structures == [bn.BaseStructure(base, 0, 8)]
    assert [m.name for m in derived.members] == ["x", "y"] and derived.width == 16


def test_apply_union_on_conflict_builds_an_inline_union():
    view = new_view()
    add_struct(view, "Pair", [(UINT32, "lo", 0), (INT32, "hi", 4)], width=8)
    add_struct(view, "struct_3", [(INT64, "quad", 0)], width=8)
    snapshot = adapter.snapshot_types(view)
    merged, _ = merge_structs([snapshot.structs["Pair"], snapshot.structs["struct_3"]], MergePolicy.UNION_ON_CONFLICT, name="Pair")
    plan = build_rewrite_plan(merged, ["Pair", "struct_3"], snapshot.graph)
    adapter.apply_merge(view, snapshot, ["Pair", "struct_3"], merged, plan, adapter.UsageScan())
    pair = view.get_type_by_name("Pair")
    (union,) = pair.members
    assert union.name == "union_0" and union.type.type == bn.StructureVariant.UnionStructureType
    arms = union.type.members
    assert [a.name for a in arms] == ["alt_0", "quad"]
    assert [m.name for m in arms[0].type.members] == ["lo", "hi"] and arms[0].type.width == 8
    assert union.type.width == 8 and pair.width == 8


def test_apply_merge_reverts_everything_on_failure():
    sample = sample_view()
    view = sample.view
    names = ["Node", "struct_2", "struct_7"]
    snapshot, merged, _, scan, plan = plan_for(sample, names)
    before_types = {str(k): v for k, v in view.types.items()}
    before_data = {a: v.type for a, v in view.data_vars.items()}
    before_make = sample.make.type
    before_local = sample.use.get_variable_by_name("local1").type
    view.fail_on = lambda operation, argument: operation == "undefine_type"
    with pytest.raises(RuntimeError, match="injected failure"):
        adapter.apply_merge(view, snapshot, names, merged, plan, scan)
    assert {str(k): v for k, v in view.types.items()} == before_types
    assert {a: v.type for a, v in view.data_vars.items()} == before_data
    assert sample.make.type == before_make and sample.use.get_variable_by_name("local1").type == before_local
    assert view.transactions == ["begin", "revert"] and view.analysis_updates == 0


def _apply_state(sample):
    view = sample.view
    return (
        {str(k): v for k, v in view.types.items()},
        {a: v.type for a, v in view.data_vars.items()},
        sample.make.type,
        sample.use.get_variable_by_name("local1").type,
    )


def test_apply_merge_reports_progress_and_polls_cancel_in_every_phase():
    names = ["Node", "struct_2", "struct_7"]
    plain = sample_view()
    snapshot, merged, _, scan, plan = plan_for(plain, names)
    expected = adapter.apply_merge(plain.view, snapshot, names, merged, plan, scan)
    sample = sample_view()
    snapshot, merged, _, scan, plan = plan_for(sample, names)
    reported, polls = [], []
    result = adapter.apply_merge(sample.view, snapshot, names, merged, plan, scan,
                                 progress=lambda done, total: reported.append((done, total)),
                                 cancelled=lambda: polls.append(1) and False)
    # The callbacks change nothing about the result.
    assert result.retyped == expected.retyped and result.kept == expected.kept == []
    assert result.skipped == expected.skipped and result.unchanged == expected.unchanged
    assert repr(_apply_state(sample)) == repr(_apply_state(plain))  # two views: compare the rendered types
    assert sample.view.get_type_by_name("struct_2") is None and sample.view.get_type_by_name("struct_7") is None
    assert sample.view.transactions == ["begin", "commit"]
    # Retyping and the final check (types, data variables, functions, scanned places) each report.
    assert len(reported) >= 5 and len(polls) == len(reported)
    assert all(0 <= done < total for done, total in reported)
    types_total = len(list(sample.view.types.items()))
    assert any(total >= types_total for _, total in reported)  # the final check walks every type


def test_cancelling_the_apply_in_any_phase_reverts_everything():
    names = ["Node", "struct_2", "struct_7"]
    probe = sample_view()
    snapshot, merged, _, scan, plan = plan_for(probe, names)
    polls = []
    adapter.apply_merge(probe.view, snapshot, names, merged, plan, scan, cancelled=lambda: polls.append(1) and False)
    assert len(polls) >= 5
    for stop_at in range(1, len(polls) + 1):
        sample = sample_view()
        snapshot, merged, _, scan, plan = plan_for(sample, names)
        before = _apply_state(sample)
        calls = []

        def cancelled():
            calls.append(1)
            return len(calls) >= stop_at

        reported = []
        with pytest.raises(adapter.Cancelled):
            adapter.apply_merge(sample.view, snapshot, names, merged, plan, scan,
                                progress=lambda done, total: reported.append(done), cancelled=cancelled)
        assert len(calls) == stop_at and len(reported) == stop_at - 1
        assert _apply_state(sample) == before
        assert sample.view.transactions == ["begin", "revert"] and sample.view.analysis_updates == 0


def test_apply_merge_progress_is_one_overall_count_that_never_goes_back():
    names = ["Node", "struct_2", "struct_7"]
    sample = sample_view()
    snapshot, merged, _, scan, plan = plan_for(sample, names)
    reported = []
    adapter.apply_merge(sample.view, snapshot, names, merged, plan, scan,
                        progress=lambda done, total: reported.append((done, total)))
    assert len(reported) >= 5
    assert len({total for _, total in reported}) == 1  # one total for every phase
    dones = [done for done, _ in reported]
    assert dones == sorted(dones) and len(set(dones)) == len(dones)  # every phase moves the count forward
    assert dones[0] == 0 and all(0 <= done < reported[0][1] for done in dones)


def test_apply_progress_spreads_phases_over_one_total():
    reported = []
    tick = adapter._ApplyProgress(lambda done, total: reported.append((done, total)), None)
    for size in (130, 2, 0, 65):  # a phase with nothing to walk never ticks
        for index in range(size):
            tick(index, size)
    total = adapter._APPLY_PHASES * adapter._PHASE_SCALE
    scale = adapter._PHASE_SCALE
    assert reported == [(0, total), (64 * scale // 130, total), (128 * scale // 130, total),
                        (scale, total), (2 * scale, total), (2 * scale + 64 * scale // 65, total)]
    for index in range(adapter._APPLY_PHASES * 2):  # more phases than expected stay in the last share
        tick(0, 1)
    assert reported[-1] == ((adapter._APPLY_PHASES - 1) * scale, total)
    silent = adapter._ApplyProgress(None, lambda: False)
    silent(0, 1)
    assert silent.phase == 0


def test_apply_merge_ticks_every_64_places():
    ticks = []
    for index in range(130):
        adapter._tick(index, 130, lambda done, total: ticks.append(done), None)
    assert ticks == [0, 64, 128]
    assert adapter._no_tick(0, 1) is None


def test_apply_merge_counts_unchanged_and_skipped_places():
    sample = sample_view()
    view = sample.view
    names = ["Node", "struct_2"]
    snapshot, merged, _, scan, plan = plan_for(sample, names)
    node = sample.refs["Node"]
    view.define_user_data_var(0x400010, node)  # already retyped by someone else
    view.undefine_user_type("PS")  # gone
    sample.make.set_user_type(bn.Type.function(ptr(node), [("size", INT32)]))
    del view._data_vars[0x400010]
    view.define_user_data_var(0x400010, node)
    sample.use.create_user_var(sample.use.get_variable_by_name("local1"), ptr(node), "local1")
    scan.objects.pop((SITE_VARIABLE, 1, sample.use.get_variable_by_name("local1").identifier))
    result = adapter.apply_merge(view, snapshot, names, merged, plan, scan)
    assert result.unchanged == 2  # the data variable and make's return type
    assert any("PS: the type no longer exists" in item for item in result.skipped)
    assert any("the variable is not known" in item for item in result.skipped)


def test_apply_merge_errors():
    sample = sample_view()
    view = sample.view
    names = ["Node", "struct_2"]
    snapshot, merged, _, scan, plan = plan_for(sample, names)
    other = StructDef("Other", merged.size, merged.members)
    with pytest.raises(adapter.AdapterError, match="does not belong"):
        adapter.apply_merge(view, snapshot, names, other, plan, scan)
    orphan = StructDef("Node", 8, [Member(0, "x", "int32_t", 4)])
    orphan_plan = build_rewrite_plan(orphan, names, snapshot.graph)
    with pytest.raises(adapter.AdapterError, match="has no source"):
        adapter.apply_merge(view, snapshot, names, orphan, orphan_plan, scan)
    bad_origin = StructDef("Node", 8, [Member(0, "x", "int32_t", 4, origin=(5, 0))])
    with pytest.raises(adapter.AdapterError, match="has no source"):
        adapter.apply_merge(view, snapshot, names, bad_origin, orphan_plan, scan)
    view.add_type("Node", INT32)
    with pytest.raises(adapter.AdapterError, match="no longer a structure"):
        adapter.apply_merge(view, snapshot, names, merged, plan, scan)
    assert view.transactions[-1] == "revert"


def test_kept_auto_type_that_gets_a_new_id_keeps_valid_self_references():
    view = new_view()
    view.new_id_for_user_override = True
    add_struct(view, "Node", lambda me: [(INT32, "count", 0), (ptr(me), "next", 8)], width=16, user=False)
    old = add_struct(view, "struct_2", lambda me: [(INT32, "field_0", 0), (ptr(me), "field_8", 8)], width=16)
    view.add_type("PS", ptr(old))
    auto_id = view.get_type_id("Node")
    snapshot = adapter.snapshot_types(view)
    names = ["Node", "struct_2"]
    merged, _ = merge_structs([snapshot.structs[n] for n in names], name="Node")
    scan = adapter.collect_usages(view, ["struct_2"])
    plan = build_rewrite_plan(merged, names, snapshot.graph, scan.usages)
    result = adapter.apply_merge(view, snapshot, names, merged, plan, scan)
    new_id = view.get_type_id("Node")
    assert new_id != auto_id
    assert view.get_type_by_name("Node")["next"].type.target.type_id == new_id
    assert view.get_type_by_name("PS").target.type_id == new_id
    # Every reference was moved to the new id, so there is nothing to warn about.
    assert result.warnings == [] and result.removed == ["struct_2"]


def test_update_analysis_failure_is_only_logged():
    sample = sample_view()
    names = ["Node", "struct_2"]
    snapshot, merged, _, scan, plan = plan_for(sample, names)

    def fail():
        raise RuntimeError("busy")

    sample.view.update_analysis = fail
    adapter.apply_merge(sample.view, snapshot, names, merged, plan, scan)
    assert bn.logged("warn", "could not start an analysis update")


# ----------------------------------------------------------------- history


def test_history_round_trip():
    view = new_view()
    assert adapter.load_history(view) == ([], None)
    record = MergeRecord("Node", ["struct_2"], "prefer_named", 16, 2, 0, 3, ["struct_2"])
    adapter.save_history(view, [record])
    assert isinstance(view.metadata_store[adapter.HISTORY_KEY], str)
    assert adapter.load_history(view) == ([record], None)
    view.metadata_store[adapter.HISTORY_KEY] = "{broken"
    records, problem = adapter.load_history(view)
    assert records == [] and "unreadable" in problem

    class Failing:
        def query_metadata(self, key):
            raise RuntimeError("database closed")

    assert adapter.load_history(Failing()) == ([], "the merge history cannot be read: database closed")


def test_a_history_from_a_newer_version_is_not_replaced():
    view = new_view()
    newer = '{"records":[],"version":99}'
    view.metadata_store[adapter.HISTORY_KEY] = newer
    records, problem = adapter.load_history(view)
    assert records is None and "newer version of Struct Merge" in problem and "left unchanged" in problem
    assert view.metadata_store[adapter.HISTORY_KEY] == newer
    view.metadata_store[adapter.HISTORY_KEY] = '{"records":[],"version":0}'  # unknown, not newer: replaced
    records, problem = adapter.load_history(view)
    assert records == [] and "unreadable and will be replaced" in problem


def test_history_keys_follow_the_package_rule():
    assert adapter.STATE_KEY == adapter.HISTORY_KEY == "struct_merge.state"
    assert adapter.LEGACY_HISTORY_KEY == "struct_merge.history"


def _old_record(size: int = 16, time: str = "2026-11-29T10:15:00+00:00") -> MergeRecord:
    return MergeRecord("Node", ["struct_2"], "prefer_named", size, 2, 0, 3, ["struct_2"], time)


def test_a_history_of_an_earlier_version_is_read_and_moved():
    view = new_view()
    earlier = [_old_record(16), _old_record(24)]
    stored = dumps_history(earlier)
    view.metadata_store[adapter.LEGACY_HISTORY_KEY] = stored
    assert adapter.load_history(view) == (earlier, None)
    assert view.metadata_store[adapter.LEGACY_HISTORY_KEY] == stored  # reading changes nothing
    new = _old_record(32, "2026-12-01T08:00:00+00:00")
    adapter.save_history(view, adapter.load_history(view)[0] + [new])
    assert adapter.LEGACY_HISTORY_KEY not in view.metadata_store
    assert loads_history(view.metadata_store[adapter.STATE_KEY]) == earlier + [new]
    assert adapter.load_history(view) == (earlier + [new], None)


def test_a_version_1_history_of_an_earlier_version_is_moved():
    view = new_view()
    view.metadata_store[adapter.LEGACY_HISTORY_KEY] = (
        '{"records":[{"conflicts":1,"members":2,"policy":"prefer_named","removed":["struct_2"],'
        '"sites":3,"size":16,"sources":["struct_2"],"target":"Node"}],"version":1}'
    )
    records, problem = adapter.load_history(view)
    assert problem is None and [(r.target, r.conflicts, r.time) for r in records] == [("Node", 1, "")]
    adapter.save_history(view, records)
    assert loads_history(view.metadata_store[adapter.STATE_KEY]) == records
    assert adapter.LEGACY_HISTORY_KEY not in view.metadata_store


def test_both_histories_are_combined_without_duplicates():
    view = new_view()
    first, second, third = _old_record(16), _old_record(24), _old_record(40)
    view.metadata_store[adapter.STATE_KEY] = dumps_history([first, second])
    # An earlier version kept recording under its own key (or the old copy could not be removed).
    view.metadata_store[adapter.LEGACY_HISTORY_KEY] = dumps_history([second, third])
    assert adapter.load_history(view) == ([first, second, third], None)
    adapter.save_history(view, adapter.load_history(view)[0])
    assert loads_history(view.metadata_store[adapter.STATE_KEY]) == [first, second, third]
    assert adapter.LEGACY_HISTORY_KEY not in view.metadata_store


def test_a_damaged_history_of_an_earlier_version_is_replaced():
    view = new_view()
    view.metadata_store[adapter.LEGACY_HISTORY_KEY] = "{broken"
    records, problem = adapter.load_history(view)
    assert records == [] and "unreadable and will be replaced" in problem
    current = [_old_record(16)]
    view.metadata_store[adapter.STATE_KEY] = dumps_history(current)
    records, problem = adapter.load_history(view)
    assert records == current and "unreadable and will be replaced" in problem
    adapter.save_history(view, records)
    assert adapter.LEGACY_HISTORY_KEY not in view.metadata_store
    assert adapter.load_history(view) == (current, None)


def test_a_newer_history_under_either_key_leaves_both_unchanged():
    newer = '{"records":[],"version":99}'
    old = dumps_history([_old_record()])
    for current_key, other_key in ((adapter.STATE_KEY, adapter.LEGACY_HISTORY_KEY),
                                   (adapter.LEGACY_HISTORY_KEY, adapter.STATE_KEY)):
        view = new_view()
        view.metadata_store[current_key] = newer
        view.metadata_store[other_key] = old
        records, problem = adapter.load_history(view)
        assert records is None and "newer version of Struct Merge" in problem
        assert view.metadata_store == {current_key: newer, other_key: old}


def test_a_failure_to_remove_the_old_history_is_only_logged(monkeypatch):
    view = new_view()
    view.metadata_store[adapter.LEGACY_HISTORY_KEY] = dumps_history([_old_record()])

    def refuse(key):
        raise RuntimeError("read-only database")

    monkeypatch.setattr(view, "remove_metadata", refuse)
    records = adapter.load_history(view)[0] + [_old_record(48)]
    adapter.save_history(view, records)
    assert loads_history(view.metadata_store[adapter.STATE_KEY]) == records
    assert bn.logged("warn", "could not be removed: read-only database")
    assert adapter.load_history(view) == (records, None)  # the old copy is not listed twice


def test_an_unreadable_old_history_key_is_left_alone():
    class Failing:
        def query_metadata(self, key):
            if key == adapter.LEGACY_HISTORY_KEY:
                raise RuntimeError("database closed")
            raise KeyError(key)

    records, problem = adapter.load_history(Failing())
    assert records is None  # nothing may be written: the old history could not be merged
    assert problem == ("the merge history of an earlier version cannot be read (database closed); "
                       "it is left unchanged and this merge is not recorded")



def test_records_that_do_not_fit_when_histories_are_combined_are_reported():
    from struct_merge.core.limits import MAX_HISTORY_RECORDS

    view = new_view()
    current = [_old_record(8 + i, f"2026-12-01T10:{i // 60:02d}:{i % 60:02d}+00:00")
               for i in range(MAX_HISTORY_RECORDS)]
    earlier = [_old_record(4, "2026-11-01T00:00:00+00:00"), _old_record(6, "2026-11-02T00:00:00+00:00")]
    view.metadata_store[adapter.STATE_KEY] = dumps_history(current)
    view.metadata_store[adapter.LEGACY_HISTORY_KEY] = dumps_history(earlier)
    records, problem, dropped = adapter.load_history_counted(view)
    assert dropped == 2 and records == current  # the two older records made room, not the newest ones
    assert problem == (f"at least 2 older history records were dropped when the history of an earlier version "
                       f"was added (the history keeps at most {MAX_HISTORY_RECORDS} records)")
    assert adapter.load_history(view) == (records, problem)
    view.metadata_store.pop(adapter.LEGACY_HISTORY_KEY)
    assert adapter.load_history_counted(view) == (current, None, 0)

def test_record_for():
    sample = sample_view()
    names = ["Node", "struct_2"]
    snapshot, merged, conflicts, scan, plan = plan_for(sample, names)
    result = adapter.ApplyResult({"member": 2, "typedef": 1}, 0, [], ["struct_2"])
    record = adapter.record_for(merged, plan, "prefer_named", len(conflicts), result)
    assert (record.target, record.sources, record.sites, record.removed) == ("Node", ["struct_2"], 3, ["struct_2"])
    assert record.members == len(merged.data_members) and record.size == merged.size


def test_session_lock():
    first, second = new_view(), new_view()
    assert adapter.session_lock(first) is adapter.session_lock(first)
    assert adapter.session_lock(first) is not adapter.session_lock(second)

    class Bare:
        pass

    bare = Bare()
    assert adapter.session_lock(bare) is adapter.session_lock(bare)


def test_logging_goes_through_the_named_logger():
    adapter.log_info("hello")
    adapter.log_warn("careful")
    adapter.log_error("broken")
    assert [(level, logger) for level, logger, _ in bn.log_messages] == [
        ("info", "Struct Merge"), ("warn", "Struct Merge"), ("error", "Struct Merge")
    ]


def test_find_refs_limits():
    t = INT32
    for _ in range(200):
        t = ptr(t)
    with pytest.raises(adapter._Unsupported):
        adapter._find_refs(t, {"x"})
    view = new_view()
    foo = add_struct(view, "Foo", [(INT32, "x", 0)])
    refs = adapter._find_refs(bn.Type.function(foo, [ptr(foo), bn.Type.array(foo, 2)]), {"Foo"})
    assert len(refs) == 1 and refs[0] == foo


def test_views_without_undo_support_are_changed_directly():
    sample = sample_view()
    names = ["Node", "struct_2"]
    snapshot, merged, _, scan, plan = plan_for(sample, names)
    sample.view.undoable_transaction = None
    adapter.apply_merge(sample.view, snapshot, names, merged, plan, scan)
    assert sample.view.get_type_by_name("struct_2") is None and sample.view.transactions == []


def test_helpers_tolerate_odd_objects():
    assert adapter._int("x") == 0 and adapter._width(object()) == 0 and adapter._type_class(object()) == -1
    assert adapter._variant(object()) == 1
    assert adapter._registered(object()) is None
    with pytest.raises(ModelError):
        Field("x", -1, TypeExpr.leaf("x"))
    assert TypeExpr.named("X").kind == KIND_NAMED
    assert VOID.get_string() == "void"
