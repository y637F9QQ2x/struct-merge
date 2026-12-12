"""bn_adapter: inheritance, call-site adjustments, room for growth, kept structures,
staleness, safe removal, cascaded merges and inline origins, against the fake API."""

from __future__ import annotations

import pytest

import binaryninja as bn
from _builders import INT8, INT32, INT64, UINT32, VOID, add_struct, build_struct, new_view, ptr, sample_view
from struct_merge import bn_adapter as adapter
from struct_merge.core.canon import TypeCanon
from struct_merge.core.compare import referenced_duplicates
from struct_merge.core.merge import MergePolicy, merge_structs
from struct_merge.core.models import BaseRef
from struct_merge.core.rewriter import SITE_CALL, SITE_DATA_VAR, SITE_VARIABLE, build_rewrite_plan
from struct_merge.core.typeexpr import KIND_STRUCT

FLOAT = bn.Type.float(4)


def plan_for(view, names, *, policy=MergePolicy.PREFER_NAMED, kept=(), extra=(), include_variables=True):
    snapshot = adapter.snapshot_types(view)
    canon = TypeCanon(snapshot.graph)
    aliases = {old: target for target, unit in extra for old in unit if old != target}
    merged, conflicts = merge_structs([snapshot.structs[n] for n in names], policy, name=names[0], canon=canon,
                                      aliases=aliases, inherited=adapter.inherited_members(snapshot, names[0]))
    units = []
    for target, unit in extra:
        other, _ = merge_structs([snapshot.structs[n] for n in unit], policy, name=target, canon=canon, aliases=aliases)
        units.append((unit, other))
    old = names[1:] + [n for _, unit in extra for n in unit[1:]]
    scan = adapter.collect_usages(view, old, kept=list(kept) or [names[0]], include_variables=include_variables)
    plan = build_rewrite_plan(merged, names, snapshot.graph, scan.usages, incomplete=snapshot.incomplete,
                              extra=[(m, u) for u, m in units], kept_usages=scan.kept_usages)
    return snapshot, merged, conflicts, scan, plan, units


def derived_view():
    view = new_view()
    base = add_struct(view, "Base", [(INT64, "vtable", 0)], width=8)
    builder = bn.StructureBuilder.create([bn.StructureMember(INT32, "x", 8)], width=16)
    builder.base_structures = [bn.BaseStructure(base, 0, 8)]
    view.add_type("Derived", builder.immutable_copy())
    add_struct(view, "struct_5", [(INT64, "field_0", 0), (INT32, "x", 8), (INT32, "y", 12)], width=16)
    return view, base


# ------------------------------------------------------------- inheritance


def test_bases_are_read_followed_and_inherited():
    view, base = derived_view()
    snapshot = adapter.snapshot_types(view)
    assert snapshot.structs["Derived"].bases == (BaseRef("Base", 0, 8),)
    assert snapshot.graph.base_names("Derived") == ["Base"]
    assert adapter._find_refs(view.get_type_by_name("Derived"), {"Base"}) == [base]
    (vtable,) = adapter.inherited_members(snapshot, "Derived")
    assert (vtable.offset, vtable.name, vtable.type_str) == (0, "vtable", "int64_t")
    assert adapter.inherited_members(snapshot, "Missing") == []
    inline = bn.StructureBuilder.create([bn.StructureMember(INT32, "x", 8)], width=16)
    inline.base_structures = [bn.BaseStructure(base, 0, 8)]
    expr = adapter.expr_from_bn(inline.immutable_copy())
    assert expr.kind == KIND_STRUCT and expr.fields[0].base and expr.fields[0].type.name == "Base"


def test_inherited_members_of_nested_bases():
    view, base = derived_view()
    builder = bn.StructureBuilder.create([bn.StructureMember(INT32, "z", 16)], width=20)
    builder.base_structures = [bn.BaseStructure(view.get_type_by_name("Derived"), 0, 16)]
    view.add_type("Leaf", builder.immutable_copy())
    snapshot = adapter.snapshot_types(view)
    assert [(m.offset, m.name) for m in adapter.inherited_members(snapshot, "Leaf")] == [(8, "x"), (0, "vtable")]


def test_bases_without_a_name_are_not_supported():
    view = new_view()
    builder = bn.StructureBuilder.create([bn.StructureMember(INT32, "x", 8)], width=16)
    builder.base_structures = [bn.BaseStructure(bn.NamedTypeReferenceType(bn.NamedTypeReferenceClass.StructNamedTypeClass, "", ""), 0, 8)]
    view.add_type("Odd", builder.immutable_copy())
    snapshot = adapter.snapshot_types(view)
    assert snapshot.incomplete == ["Odd"] and "base structure" in snapshot.warnings[0]


def test_a_flattened_copy_merges_into_a_derived_class():
    view, _ = derived_view()
    names = ["Derived", "struct_5"]
    snapshot, merged, conflicts, scan, plan, _ = plan_for(view, names)
    assert [c.resolution for c in conflicts] == ["kept the inherited name 'vtable', dropped 'field_0'"]
    adapter.apply_merge(view, snapshot, names, merged, plan, scan)
    derived = view.get_type_by_name("Derived")
    assert [m.name for m in derived.members] == ["x", "y"] and len(derived.base_structures) == 1
    assert view.get_type_by_name("struct_5") is None


def test_base_references_of_other_classes_are_retargeted():
    view = new_view()
    add_struct(view, "Base", [(INT64, "vtable", 0)], width=8)
    old = add_struct(view, "struct_5", [(INT64, "field_0", 0)], width=8)
    builder = bn.StructureBuilder.create([bn.StructureMember(INT32, "y", 8)], width=12)
    builder.base_structures = [bn.BaseStructure(old, 0, 8)]
    view.add_type("Child", builder.immutable_copy())
    names = ["Base", "struct_5"]
    snapshot, merged, _, scan, plan, _ = plan_for(view, names)
    assert [(s.kind, s.owner) for s in plan.sites] == [("base", "Child")]
    result = adapter.apply_merge(view, snapshot, names, merged, plan, scan)
    (child_base,) = view.get_type_by_name("Child").base_structures
    assert child_base.type.name == "Base" and child_base.type.type_id == view.get_type_id("Base")
    assert result.retyped == {"base": 1} and result.removed == ["struct_5"]


def based_view():
    """``A : Base1`` and ``B : Base2`` both point at ``Base2``; ``Base1`` and ``Base2`` are duplicates."""
    view = new_view()
    base1 = add_struct(view, "Base1", [(INT64, "vtable", 0)], width=8)
    base2 = add_struct(view, "Base2", [(INT64, "vtable", 0)], width=8)
    for name, base in (("A", base1), ("B", base2)):
        builder = bn.StructureBuilder.create([bn.StructureMember(ptr(base2), "peer", 8)], width=16)
        builder.base_structures = [bn.BaseStructure(base, 0, 8)]
        view.add_type(name, builder.immutable_copy())
    return view


def test_bases_of_the_kept_structure_follow_a_cascaded_merge():
    view = based_view()
    names = ["A", "B"]
    snapshot = adapter.snapshot_types(view)
    cascade = referenced_duplicates(snapshot.structs, names)
    assert cascade == [("Base2", ["Base2", "Base1"])]  # the member reference comes before the base
    snapshot, merged, _, scan, plan, units = plan_for(view, names, extra=cascade)
    assert merged.bases == (BaseRef("Base2", 0, 8),)  # what the preview shows
    result = adapter.apply_merge(view, snapshot, names, merged, plan, scan, extra=units)
    (base,) = view.get_type_by_name("A").base_structures
    assert base.type.name == "Base2" and base.type.type_id == view.get_type_id("Base2")
    assert view.get_type_by_name("Base1") is None and view.get_type_by_name("B") is None
    assert result.kept == [] and sorted(result.removed) == ["B", "Base1"]


def test_bases_follow_a_kept_auto_type_to_its_new_id():
    view = new_view()
    view.new_id_for_user_override = True
    node = add_struct(view, "Node", [(INT64, "vtable", 0), (INT32, "count", 8)], width=16, user=False)
    add_struct(view, "struct_2", [(INT64, "field_0", 0), (INT32, "field_8", 8)], width=16)
    builder = bn.StructureBuilder.create([bn.StructureMember(INT32, "extra", 16)], width=20)
    builder.base_structures = [bn.BaseStructure(node, 0, 16)]
    view.add_type("Derived", builder.immutable_copy())
    names = ["Node", "struct_2"]
    snapshot, merged, _, scan, plan, _ = plan_for(view, names)
    old_id = view.get_type_id("Node")
    result = adapter.apply_merge(view, snapshot, names, merged, plan, scan)
    new_id = view.get_type_id("Node")
    assert new_id != old_id
    (base,) = view.get_type_by_name("Derived").base_structures
    assert base.type.type_id == new_id and base.type.name == "Node" and (base.offset, base.width) == (0, 16)
    assert result.followed >= 1 and result.removed == ["struct_2"]


# ---------------------------------------------------------- call sites, room


def test_call_site_adjustments_are_found_and_retyped():
    sample = sample_view()
    struct_7 = sample.refs["struct_7"]
    sample.use.add_call_site(0x402010, bn.Type.function(VOID, [("p", ptr(struct_7))]))
    sample.use.add_call_site(0x402020)  # no adjustment
    sample.make.add_call_site(0x401010, bn.Type.function(INT32, []))  # unrelated adjustment
    names = ["Node", "struct_2", "struct_7"]
    snapshot, merged, _, scan, plan, _ = plan_for(sample.view, names)
    (call,) = plan.sites_of(SITE_CALL)
    assert (call.owner, call.location, call.address) == ("use", "call at 0x402010", 0x402010)
    assert call.new_type == "void(struct Node* p)"
    result = adapter.apply_merge(sample.view, snapshot, names, merged, plan, scan)
    assert result.retyped[SITE_CALL] == 1
    assert sample.use.get_call_type_adjustment(0x402010).get_string() == "void(struct Node* p)"
    assert sample.view.get_type_by_name("struct_7") is None


def test_call_site_skips_and_reverts():
    sample = sample_view()
    sample.use.add_call_site(0x402010, bn.Type.function(VOID, [("p", ptr(sample.refs["struct_7"]))]))
    names = ["Node", "struct_7"]
    snapshot, merged, _, scan, plan, _ = plan_for(sample.view, names)
    sample.use.set_call_type_adjustment(0x402010, None)  # removed after the scan
    result = adapter.apply_merge(sample.view, snapshot, names, merged, plan, scan)
    assert any("the call-site type adjustment was removed" in item for item in result.skipped)
    assert result.kept == ["struct_7"] and "could not be retyped" in result.keep_reasons[0]
    sample2 = sample_view()
    sample2.use.add_call_site(0x402010, bn.Type.function(VOID, [("p", ptr(sample2.refs["struct_7"]))]))
    snapshot, merged, _, scan, plan, _ = plan_for(sample2.view, names)
    scan.objects.pop((SITE_CALL, 1, 0x402010))
    assert any("the call site is not known" in item for item in
               adapter.apply_merge(sample2.view, snapshot, names, merged, plan, scan).skipped)
    sample3 = sample_view()
    adjust = bn.Type.function(VOID, [("p", ptr(sample3.refs["struct_7"]))])
    sample3.use.add_call_site(0x402010, adjust)
    snapshot, merged, _, scan, plan, _ = plan_for(sample3.view, names)
    sample3.view.fail_on = lambda operation, argument: operation == "undefine_type"
    with pytest.raises(RuntimeError):
        adapter.apply_merge(sample3.view, snapshot, names, merged, plan, scan)
    assert sample3.use.get_call_type_adjustment(0x402010) == adjust  # reverted


def test_room_before_the_next_data_and_stack_variable():
    sample = sample_view()
    sample.use.add_variable("big", sample.refs["struct_7"], storage=-0x20)
    sample.use.add_variable("after", INT32, storage=-0x18)
    sample.use.add_variable("lonely", sample.refs["struct_7"], storage=-0x8)
    scan = adapter.collect_usages(sample.view, ["struct_2", "struct_7"])
    by_location = {u.location: u for u in scan.usages}
    g_node = by_location["0x400010 g_node"]
    assert (g_node.address, g_node.room, g_node.neighbor) == (0x400010, 0xF0, "the data variable at 0x400100")
    assert by_location["0x400200"].room == -1  # the last data variable
    big = by_location["0x402000 big"]
    assert (big.room, big.neighbor, big.address) == (8, "the stack variable after", 0x402000)
    assert by_location["0x402000 lonely"].room == -1 and by_location["0x402000 local2"].room == -1


def test_places_that_embed_the_kept_structure_are_scanned():
    sample = sample_view()
    sample.view.define_user_data_var(0x400300, sample.refs["Node"])
    sample.use.add_variable("kept_local", sample.refs["Node"])
    scan = adapter.collect_usages(sample.view, ["struct_2"], kept=["Node"])
    assert [(u.kind, u.location) for u in scan.kept_usages] == [
        (SITE_DATA_VAR, "0x400300"), (SITE_VARIABLE, "0x402000 kept_local")
    ]
    assert ("function", sample.use) in scan.follow and (SITE_DATA_VAR, 0x400300) in scan.follow
    assert adapter.collect_usages(sample.view, [], kept=["Node"]).follow == []


def test_functions_without_call_site_support_are_scanned():
    sample = sample_view()

    class Plain:
        """A function object of an API without call sites or call-type adjustments."""

        name = "plain"
        start = 0x500000
        type = bn.Type.function(ptr(sample.refs["struct_2"]), [])
        parameter_vars = []
        vars = []

    scan = adapter.UsageScan()
    adapter._function_usages(Plain(), 0, {"struct_2"}, set(), True, scan)
    assert [(u.kind, u.location) for u in scan.usages] == [("return", "0x500000")]
    assert adapter._call_sites(Plain()) == []


# ------------------------------------------------------- safe removal


def test_sources_that_changed_since_the_snapshot_are_not_overwritten():
    sample = sample_view()
    names = ["Node", "struct_2"]
    snapshot, merged, _, scan, plan, _ = plan_for(sample.view, names)
    add_struct(sample.view, "struct_2", [(INT32, "field_0", 0)], width=8)  # analysis changed it meanwhile
    with pytest.raises(adapter.AdapterError, match="struct_2 changed after the merge was planned"):
        adapter.apply_merge(sample.view, snapshot, names, merged, plan, scan)
    assert sample.view.transactions == ["begin", "revert"]


def test_old_types_are_kept_when_something_still_refers_to_them():
    sample = sample_view()
    names = ["Node", "struct_2"]
    snapshot, merged, _, scan, plan, _ = plan_for(sample.view, names)
    sample.view.define_user_data_var(0x400080, sample.refs["struct_2"])  # appeared after the scan
    result = adapter.apply_merge(sample.view, snapshot, names, merged, plan, scan)
    assert result.removed == [] and result.kept == ["struct_2"]
    assert result.keep_reasons == ["1 place(s) still refer to them (the data variable at 0x400080)"]
    assert sample.view.get_type_by_name("struct_2") is not None


def test_keep_reasons_from_the_plan_keep_the_old_types():
    sample = sample_view()
    names = ["Node", "struct_2"]
    snapshot, merged, _, scan, plan, _ = plan_for(sample.view, names, include_variables=False)
    result = adapter.apply_merge(sample.view, snapshot, names, merged, plan, scan,
                                 keep_reasons=["local variables were not examined"])
    assert result.kept == ["struct_2"] and result.keep_reasons == ["local variables were not examined"]
    assert sample.view.get_type_by_name("struct_2") is not None


def test_the_final_check_reports_what_it_cannot_examine():
    sample = sample_view()

    class Broken:
        @property
        def type(self):
            raise RuntimeError("gone")

    original = sample.view.data_vars
    sample.view.__class__ = type("Patched", (bn.FakeBinaryView,), {"data_vars": property(lambda self: {**original, 0x10: Broken()})})
    found = adapter._leftovers(sample.view, {"struct_2"}, adapter.UsageScan())
    assert "the type PS" in found and any("could not be examined" in item for item in found)

    class NoView(bn.FakeBinaryView):
        @property
        def data_vars(self):
            raise RuntimeError("closed")

    assert adapter._leftovers(NoView(), {"x"}, adapter.UsageScan()) == ["the view could not be examined: closed"]


def test_the_final_check_looks_at_call_sites_and_variables():
    sample = sample_view()
    struct_7 = sample.refs["struct_7"]
    sample.use.add_call_site(0x402010, bn.Type.function(VOID, [("p", ptr(struct_7))]))
    scan = adapter.collect_usages(sample.view, ["struct_7"])
    found = adapter._leftovers(sample.view, {"struct_7"}, scan)
    assert "the call at 0x402010" in found and "the variable local2 of use at 0x402000" in found


# --------------------------------------------------- several merges, origins


def family_view():
    view = new_view()
    s3 = add_struct(view, "struct_3", [(INT64, "x", 0)], width=8)
    s8 = add_struct(view, "struct_8", [(INT64, "x", 0)], width=8)
    add_struct(view, "struct_2", [(ptr(s3), "child", 0), (INT32, "n", 8)], width=16)
    add_struct(view, "struct_7", [(ptr(s8), "child", 0), (INT32, "n", 8)], width=16)
    view.define_user_data_var(0x400020, ptr(s8))
    return view


def test_referenced_duplicates_are_merged_in_the_same_transaction():
    view = family_view()
    names = ["struct_2", "struct_7"]
    snapshot, merged, conflicts, scan, plan, units = plan_for(view, names, extra=[("struct_3", ["struct_3", "struct_8"])])
    assert conflicts == []
    result = adapter.apply_merge(view, snapshot, names, merged, plan, scan, extra=units)
    assert result.removed == ["struct_7", "struct_8"]
    assert view.get_type_by_name("struct_2")["child"].type.target.type_id == view.get_type_id("struct_3")
    assert view.get_data_var_at(0x400020).type.get_string() == "struct struct_3*"
    assert view.transactions == ["begin", "commit"]


def test_a_cascaded_target_that_disappeared_is_reported():
    view = family_view()
    names = ["struct_2", "struct_7"]
    snapshot, merged, _, scan, plan, units = plan_for(view, names, extra=[("struct_3", ["struct_3", "struct_8"])])
    view.add_type("struct_3", INT64)
    with pytest.raises(adapter.AdapterError, match="'struct_3' is no longer a structure"):
        adapter.apply_merge(view, snapshot, names, merged, plan, scan, extra=units)


def test_inline_unions_merged_arm_by_arm_are_written_from_their_sources():
    view = new_view()
    union = bn.StructureVariant.UnionStructureType
    add_struct(view, "A", [(build_struct([(INT32, "a", 0)], variant=union), "u", 0), (INT32, "n", 4)], width=8)
    add_struct(view, "struct_1", [(build_struct([(INT32, "a", 0), (FLOAT, "b", 0)], variant=union), "u", 0),
                                  (INT32, "n", 4)], width=8)
    names = ["A", "struct_1"]
    snapshot, merged, _, scan, plan, _ = plan_for(view, names)
    assert [m.origin for m in merged.member_named("u").nested.members] == [(0, 0, 0), (1, 0, 1)]
    adapter.apply_merge(view, snapshot, names, merged, plan, scan)
    u = view.get_type_by_name("A")["u"].type
    assert u.type == union and [(m.name, m.type.get_string()) for m in u.members] == [("a", "int32_t"), ("b", "float")]


def test_inline_origins_that_do_not_resolve_are_errors():
    view = new_view()
    add_struct(view, "A", [(INT32, "x", 0)])
    snapshot = adapter.snapshot_types(view)
    writer = adapter._Writer(view, snapshot, {}, {})
    writer.source_names = ["A"]
    with pytest.raises(adapter.AdapterError, match="has no source"):
        writer._original((0, 0, 3))
    with pytest.raises(adapter.AdapterError, match="has no source"):
        writer._original((2, 0))


def test_filler_members_of_the_kept_structure_survive():
    view = new_view()
    add_struct(view, "A", [(INT32, "x", 0), (bn.Type.array(INT8, 4), "Reserved", 4), (INT64, "y", 8)], width=16)
    add_struct(view, "struct_1", [(INT32, "x", 0)], width=16)
    names = ["A", "struct_1"]
    snapshot, merged, _, scan, plan, _ = plan_for(view, names)
    adapter.apply_merge(view, snapshot, names, merged, plan, scan)
    assert [m.name for m in view.get_type_by_name("A").members] == ["x", "Reserved", "y"]


def test_bit_fields_in_union_arms_are_rebuilt_on_a_fitting_storage_type():
    view = new_view()
    add_struct(view, "Packed", [bn.StructureMember(UINT32, "lo", 0, bit_position=0, bit_width=10),
                                bn.StructureMember(UINT32, "hi", 1, bit_position=2, bit_width=10)], width=4)
    add_struct(view, "struct_4", [(UINT32, "raw", 0)], width=4)
    names = ["Packed", "struct_4"]
    snapshot, merged, _, scan, plan, _ = plan_for(view, names, policy=MergePolicy.UNION_ON_CONFLICT)
    adapter.apply_merge(view, snapshot, names, merged, plan, scan)
    (union,) = view.get_type_by_name("Packed").members
    arm = union.type.members[0].type
    assert arm.width == 3
    assert [(m.name, m.type.width, m.type.signed, m.bit_position, m.bit_width) for m in arm.members] == [
        ("lo", 2, False, 0, 10), ("hi", 2, False, 2, 10)
    ]


# ------------------------------------------------------------ new type ids


def test_every_reference_follows_a_kept_auto_type_to_its_new_id():
    view = new_view()
    view.new_id_for_user_override = True
    node = add_struct(view, "Node", lambda me: [(INT32, "count", 0), (ptr(me), "next", 8)], width=16, user=False)
    add_struct(view, "struct_2", lambda me: [(INT32, "field_0", 0), (ptr(me), "field_8", 8)], width=16)
    view.add_type("Holder", build_struct([(ptr(node), "n", 0)]))
    view.define_user_data_var(0x400040, ptr(node))
    func = view.add_function(0x401000, "f", bn.Type.function(VOID, [("n", ptr(node))]))
    func.add_variable("local", ptr(node))
    func.add_call_site(0x401010, bn.Type.function(VOID, [("n", ptr(node))]))
    names = ["Node", "struct_2"]
    snapshot, merged, _, scan, plan, _ = plan_for(view, names)
    result = adapter.apply_merge(view, snapshot, names, merged, plan, scan)
    new_id = view.get_type_id("Node")
    assert view.get_type_by_name("Holder")["n"].type.target.type_id == new_id
    assert view.get_data_var_at(0x400040).type.target.type_id == new_id
    assert func.type.parameters[0].type.target.type_id == new_id
    assert func.get_variable_by_name("local").type.target.type_id == new_id
    assert func.get_call_type_adjustment(0x401010).parameters[0].type.target.type_id == new_id
    assert result.followed == 5 and result.warnings == []


def test_new_type_id_warning_when_variables_were_not_examined():
    view = new_view()
    view.new_id_for_user_override = True
    add_struct(view, "Node", [(INT32, "count", 0)], width=4, user=False)
    add_struct(view, "struct_2", [(INT32, "field_0", 0)], width=4)
    names = ["Node", "struct_2"]
    snapshot, merged, _, scan, plan, _ = plan_for(view, names, include_variables=False)
    result = adapter.apply_merge(view, snapshot, names, merged, plan, scan)
    assert len(result.warnings) == 1 and "Retype Local Variables is off" in result.warnings[0]


def test_follow_skips_places_that_already_changed():
    view = new_view()
    view.new_id_for_user_override = True
    node = add_struct(view, "Node", [(INT32, "count", 0)], width=4, user=False)
    add_struct(view, "struct_2", [(INT32, "field_0", 0)], width=4)
    view.define_user_data_var(0x400040, ptr(node))
    func = view.add_function(0x401000, "f", bn.Type.function(VOID, [("n", ptr(node))]))
    var = func.add_variable("local", ptr(node))
    func.add_call_site(0x401010, bn.Type.function(VOID, [("n", ptr(node))]))
    names = ["Node", "struct_2"]
    snapshot, merged, _, scan, plan, _ = plan_for(view, names)
    view.undefine_user_data_var(0x400040)
    func.set_call_type_adjustment(0x401010, None)
    func.create_user_var(var, INT32, "local")
    func.set_user_type(bn.Type.function(VOID, []))
    result = adapter.apply_merge(view, snapshot, names, merged, plan, scan)
    assert result.followed == 0
    writer = adapter._Writer(view, snapshot, {}, {})
    assert adapter._follow_object(view, SITE_VARIABLE, (func, func.add_variable("untyped", None)), writer) is False


# ----------------------------------------------------------------- helpers


def test_read_type_graph():
    sample = sample_view()
    sample.view.add_type("Weird", bn.Type.pointer_of_width(8, INT32))
    graph = adapter.read_type_graph(sample.view)
    assert graph.get("PS").definition.kind == "pointer" and graph.get("Node").kind == "struct"
    assert graph.get("Node").definition.fields == () and graph.get("Node").width == 16
    assert graph.get("Color").kind == "enum"
    deep = INT32
    for _ in range(80):
        deep = ptr(deep)
    sample.view.add_type("TooDeep", deep)
    sample.view.add_type([""], INT32)
    assert adapter.read_type_graph(sample.view).get("TooDeep").kind == "other"


def test_structure_named():
    sample = sample_view()
    view = sample.view
    struct_2 = sample.refs["struct_2"]
    assert adapter.structure_named(view, [ptr(ptr(struct_2))]) == "struct_2"
    assert adapter.structure_named(view, [bn.Type.array(struct_2, 3)]) == "struct_2"
    assert adapter.structure_named(view, [view.get_type_by_name("struct_2")]) == "struct_2"  # registered
    assert adapter.structure_named(view, [bn.Type.named_type_from_registered_type(view, "PS")]) == "struct_2"
    assert adapter.structure_named(view, [INT32, ptr(sample.refs["Node"])]) == "Node"
    assert adapter.structure_named(view, [build_struct([(INT32, "x", 0)])]) is None  # anonymous
    assert adapter.structure_named(view, [view.get_type_by_name("Color")]) is None
    loop = bn.Type.named_type_reference(bn.NamedTypeReferenceClass.TypedefNamedTypeClass, "Loop")
    view.add_type("Loop", loop)
    assert adapter.structure_named(view, [loop]) is None
    assert adapter._struct_target(ptr(ptr(INT32))) is None


def test_record_for_keeps_the_time():
    sample = sample_view()
    names = ["Node", "struct_2"]
    snapshot, merged, conflicts, scan, plan, _ = plan_for(sample.view, names)
    record = adapter.record_for(merged, plan, "", len(conflicts), adapter.ApplyResult(), "2026-11-29T10:15:00+00:00")
    assert record.time == "2026-11-29T10:15:00+00:00" and record.policy == ""
    assert adapter.session_key(sample.view) == sample.view.file.session_id
