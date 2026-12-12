"""The stand-in API itself: the basic view features behave like Binary Ninja's."""

from __future__ import annotations

import pytest

import binaryninja as bn
from _builders import INT32, add_struct, new_view, ptr


def test_bytes_segments_sections_comments_and_symbols():
    view = bn.FakeBinaryView(b"\x01\x02\x03\x04", start=0x1000)
    assert (view.start, view.end, view.length) == (0x1000, 0x1004, 4)
    assert view.read(0x1001, 2) == b"\x02\x03" and view.read(0x0, 2) == b"" and view.read(0x1003, 9) == b"\x04"
    assert view.write(0x1002, b"\xaa\xbb\xcc") == 2 and view.read(0x1000, 4) == b"\x01\x02\xaa\xbb"
    assert view.write(0x2000, b"\x00") == 0 and view.write(0x1000, "A") == 1
    with pytest.raises(TypeError):
        view.write(0x1000, 5)
    with pytest.raises(ValueError):
        view.read(-1, 1)
    view.add_user_segment(0x1000, 4, 0, 4, 0)
    assert len(view.segments) == 1 and 0x1002 in view.segments[0] and view.segments[0].end == 0x1004
    view.add_user_section(".text", 0x1000, 4)
    assert view.sections[".text"].end == 0x1004
    view.set_comment_at(0x1000, "entry")
    assert view.get_comment_at(0x1000) == "entry"
    view.set_comment_at(0x1000, "")
    assert view.get_comment_at(0x1000) == ""
    view.define_user_symbol(bn.Symbol(bn.SymbolType.DataSymbol, 0x1000, "g"))
    assert view.get_symbol_at(0x1000).name == "g" and "g" in view.symbols and view.get_symbol_at(0x2000) is None


def test_metadata_and_transactions():
    view = new_view()
    view.store_metadata("k", "v")
    assert view.query_metadata("k") == "v"
    with pytest.raises(KeyError):
        view.query_metadata("missing")
    with pytest.raises(TypeError):
        view.store_metadata("k", object())
    view.remove_metadata("k")
    assert "k" not in view.metadata_store
    add_struct(view, "A", [(INT32, "x", 0)])
    with pytest.raises(RuntimeError):
        with view.undoable_transaction():
            view.define_user_type("A", bn.Type.int(8))
            view.define_user_data_var(0x10, INT32)
            raise RuntimeError("abort")
    assert view.get_type_by_name("A").type_class == bn.TypeClass.StructureTypeClass
    assert view.get_data_var_at(0x10) is None and view.transactions == ["begin", "revert"]
    with view.undoable_transaction():
        with pytest.raises(RuntimeError, match="nested"):
            with view.undoable_transaction():
                pass


def test_types_and_references():
    view = new_view()
    node = add_struct(view, "Node", lambda me: [(INT32, "v", 0), (ptr(me), "next", 8)], width=16)
    assert node.named_type_class == bn.NamedTypeReferenceClass.StructNamedTypeClass
    assert node.target(view).width == 16 and str(view.get_type_by_name("Node")) == "struct Node"
    assert view.types["Node"] == view.get_type_by_name("Node") and "Node" in view.types and len(view.types) == 1
    with pytest.raises(KeyError):
        view.types["Missing"]  # noqa: B018
    other = bn.Type.named_type_reference(bn.NamedTypeReferenceClass.StructNamedTypeClass, "Other")
    replaced = ptr(node).with_replaced_named_type_reference(node, other)
    assert replaced.target.name == "Other" and replaced.registered_name is None
    with pytest.raises(ValueError):
        ptr(node).with_replaced_named_type_reference("x", other)
    view.rename_type("Node", "Renamed")
    assert view.get_type_by_name("Renamed") is not None and view.get_type_by_name("Node") is None
    assert view.is_type_auto_defined("nothing") and not view.is_type_auto_defined("Renamed")
    view.define_type("auto-id", "Auto", INT32)
    assert view.is_type_auto_defined("Auto") and view.get_type_id("Auto") == "auto-id"
    view.undefine_user_type("Auto")  # an auto type is not removed this way
    assert view.get_type_by_name("Auto") is not None
    view.undefine_type("auto-id")
    assert view.get_type_by_name("Auto") is None
    with pytest.raises(TypeError):
        view.define_user_type("X", "int x")
    assert bn.QualifiedName(["a", "b"]) == "a::b" and bn.QualifiedName(b"x") == ["x"]
    name = bn.QualifiedName([b"ns", "T", 3], join=".")
    assert (name.name, name.join, str(name), len(name), list(name)) == (["ns", "T", "3"], ".", "ns.T.3", 3, ["ns", "T", "3"])
    assert bn.QualifiedName(name, ".") == name and bn.QualifiedName(name).name is not name.name
    assert bn.QualifiedName(name) == "ns::T::3"  # the components are copied, the separator is not
    assert bn.QualifiedName() == [] and bn.QualifiedName(7) == [] and bn.QualifiedName("a") != bn.QualifiedName("a", ".")
    assert hash(bn.QualifiedName(["a", "b"])) == hash("a::b") and bn.QualifiedName("a").__eq__(1) is NotImplemented


def test_builders_and_functions():
    builder = bn.StructureBuilder.create()
    builder.append(INT32, "a").append(bn.Type.int(8), "b")
    assert [(m.name, m.offset) for m in builder.members] == [("a", 0), ("b", 8)] and len(builder) == 16
    builder.add_member_at_offset("c", INT32, 4)
    builder.insert(8, INT32, "d")  # overwrites b
    assert [m.name for m in builder.members] == ["a", "c", "d"]
    builder.replace(0, bn.Type.int(2), "a2")
    builder.remove(1)
    assert [m.name for m in builder.members] == ["a2", "d"] and not builder.union
    packed = bn.StructureBuilder.create([(bn.Type.int(1), "x"), (INT32, "y")], packed=True).immutable_copy()
    assert [m.offset for m in packed.members] == [0, 1] and packed.packed
    union = bn.Type.union([(INT32, "i"), (bn.Type.int(8), "q")])
    assert union.width == 8 and all(m.offset == 0 for m in union.members)
    with pytest.raises(ValueError):
        bn.StructureBuilder.create(["bogus"])
    view = new_view()
    func = view.add_function(0x401000, "f", bn.Type.function(INT32, [bn.FunctionParameter(INT32, "x"), INT32]))
    assert [v.name for v in func.parameter_vars] == ["x", "arg2"] and func.return_type == INT32
    local = func.add_variable("tmp", INT32)
    func.create_user_var(local, bn.Type.int(8), "wide")
    assert func.get_variable_by_name("wide").type.width == 8 and func.get_variable_by_name("tmp") is None
    func.type = bn.Type.function(INT32, [bn.FunctionParameter(bn.Type.int(8), "x")])
    assert func.parameter_vars[0].type.width == 8 and view.get_function_at(0x401000) is func
    with pytest.raises(TypeError):
        func.set_user_type(INT32)
    with pytest.raises(TypeError):
        func.create_user_var(local, "int", "x")
    assert bn.Type.pointer(view.arch, INT32).width == 8
    with pytest.raises(ValueError):
        bn.Type.pointer(None, INT32)
