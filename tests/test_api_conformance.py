"""Compare the fake API and Struct Merge's call sites with the real Binary Ninja API.

The real ``binaryninja`` package is never imported (it needs the licensed native
core); its Python sources are parsed with ``ast``. The module is skipped when no
installation is found. Set ``BN_API_PATH`` to the directory that contains the
``binaryninja`` package to check a specific installation.
"""

from __future__ import annotations

import ast
import inspect
import os

import binaryninja as fake
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _candidates():
    configured = os.environ.get("BN_API_PATH")
    if configured:
        yield configured
    local = os.environ.get("LOCALAPPDATA")
    if local:
        yield os.path.join(local, "Programs", "Vector35", "BinaryNinja", "python")
    yield os.path.join(os.environ.get("ProgramFiles", r"C:\Program Files"), "Vector35", "BinaryNinja", "python")
    yield "/Applications/Binary Ninja.app/Contents/Resources/python"
    yield os.path.expanduser("~/binaryninja/python")
    yield "/opt/binaryninja/python"


def _find_api():
    for base in _candidates():
        package = os.path.join(base, "binaryninja")
        if os.path.isfile(os.path.join(package, "types.py")) and os.path.isfile(os.path.join(package, "binaryview.py")):
            return package
    return None


API = _find_api()
pytestmark = pytest.mark.skipif(API is None, reason="Binary Ninja's Python API sources were not found")

_TREES: dict = {}


def _module(name: str) -> ast.Module:
    if name not in _TREES:
        assert API is not None
        with open(os.path.join(API, name + ".py"), encoding="utf-8") as handle:
            _TREES[name] = ast.parse(handle.read())
    return _TREES[name]


def _definition(module: str, qualname: str) -> ast.AST:
    scope = _module(module).body
    node = None
    for part in qualname.split("."):
        matches = [n for n in scope if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name == part]
        assert matches, f"{module}.{qualname} does not exist in the real API"
        node = matches[0]
        scope = node.body  # type: ignore[attr-defined]
    assert node is not None
    return node


def _real_parameters(module: str, qualname: str) -> list:
    func = _definition(module, qualname)
    assert isinstance(func, ast.FunctionDef), f"{module}.{qualname} is not a function"
    args = func.args
    names = [arg.arg for arg in args.posonlyargs + args.args]
    if names and names[0] in ("self", "cls"):
        names = names[1:]
    return names + [arg.arg for arg in args.kwonlyargs]


def _decorators(node: ast.AST) -> set:
    return {ast.unparse(d) for d in getattr(node, "decorator_list", [])}


# (real module, qualified name, fake object): every API function Struct Merge or its tests call.
FUNCTIONS: list = [
    ("plugin", "PluginCommand.register", fake.PluginCommand.register),
    ("plugin", "PluginCommand.register_for_address", fake.PluginCommand.register_for_address),
    ("plugin", "PluginCommand.register_for_function", fake.PluginCommand.register_for_function),
    ("plugin", "PluginCommand.register_for_high_level_il_instruction",
     fake.PluginCommand.register_for_high_level_il_instruction),
    ("plugin", "BackgroundTaskThread.__init__", fake.BackgroundTaskThread.__init__),
    ("plugin", "BackgroundTaskThread.start", fake.BackgroundTaskThread.start),
    ("plugin", "BackgroundTask.__init__", fake.BackgroundTask.__init__),
    ("plugin", "BackgroundTask.finish", fake.BackgroundTask.finish),
    ("settings", "Settings.__init__", fake.Settings.__init__),
    ("settings", "Settings.register_group", fake.Settings.register_group),
    ("settings", "Settings.register_setting", fake.Settings.register_setting),
    ("settings", "Settings.contains", fake.Settings.contains),
    ("settings", "Settings.get_bool", fake.Settings.get_bool),
    ("settings", "Settings.get_string", fake.Settings.get_string),
    ("settings", "Settings.get_integer", fake.Settings.get_integer),
    ("settings", "Settings.set_bool", fake.Settings.set_bool),
    ("settings", "Settings.set_string", fake.Settings.set_string),
    ("interaction", "get_text_line_input", fake.get_text_line_input),
    ("interaction", "get_choice_input", fake.get_choice_input),
    ("interaction", "get_large_choice_input", fake.get_large_choice_input),
    ("interaction", "show_message_box", fake.show_message_box),
    ("interaction", "show_markdown_report", fake.show_markdown_report),
    ("interaction", "show_plain_text_report", fake.show_plain_text_report),
    ("interaction", "get_form_input", fake.get_form_input),
    ("interaction", "ChoiceField.__init__", fake.ChoiceField.__init__),
    ("interaction", "LabelField.__init__", fake.LabelField.__init__),
    ("mainthread", "execute_on_main_thread", fake.execute_on_main_thread),
    ("mainthread", "execute_on_main_thread_and_wait", fake.execute_on_main_thread_and_wait),
    ("mainthread", "is_main_thread", fake.is_main_thread),
    ("log", "log_debug", fake.log_debug),
    ("log", "log_info", fake.log_info),
    ("log", "log_warn", fake.log_warn),
    ("log", "log_error", fake.log_error),
    ("log", "log_alert", fake.log_alert),
    ("binaryview", "BinaryView.get_type_by_name", fake.FakeBinaryView.get_type_by_name),
    ("binaryview", "BinaryView.get_type_by_id", fake.FakeBinaryView.get_type_by_id),
    ("binaryview", "BinaryView.get_type_id", fake.FakeBinaryView.get_type_id),
    ("binaryview", "BinaryView.is_type_auto_defined", fake.FakeBinaryView.is_type_auto_defined),
    ("binaryview", "BinaryView.define_user_type", fake.FakeBinaryView.define_user_type),
    ("binaryview", "BinaryView.define_type", fake.FakeBinaryView.define_type),
    ("binaryview", "BinaryView.undefine_user_type", fake.FakeBinaryView.undefine_user_type),
    ("binaryview", "BinaryView.undefine_type", fake.FakeBinaryView.undefine_type),
    ("binaryview", "BinaryView.rename_type", fake.FakeBinaryView.rename_type),
    ("binaryview", "BinaryView.define_user_data_var", fake.FakeBinaryView.define_user_data_var),
    ("binaryview", "BinaryView.undefine_user_data_var", fake.FakeBinaryView.undefine_user_data_var),
    ("binaryview", "BinaryView.get_data_var_at", fake.FakeBinaryView.get_data_var_at),
    ("binaryview", "BinaryView.get_function_at", fake.FakeBinaryView.get_function_at),
    ("binaryview", "BinaryView.get_functions_at", fake.FakeBinaryView.get_functions_at),
    ("binaryview", "BinaryView.get_symbol_at", fake.FakeBinaryView.get_symbol_at),
    ("binaryview", "BinaryView.define_user_symbol", fake.FakeBinaryView.define_user_symbol),
    ("binaryview", "BinaryView.store_metadata", fake.FakeBinaryView.store_metadata),
    ("binaryview", "BinaryView.query_metadata", fake.FakeBinaryView.query_metadata),
    ("binaryview", "BinaryView.remove_metadata", fake.FakeBinaryView.remove_metadata),
    ("binaryview", "BinaryView.undoable_transaction", fake.FakeBinaryView.undoable_transaction),
    ("binaryview", "BinaryView.update_analysis", fake.FakeBinaryView.update_analysis),
    ("binaryview", "BinaryView.read", fake.FakeBinaryView.read),
    ("binaryview", "BinaryView.write", fake.FakeBinaryView.write),
    ("binaryview", "BinaryView.set_comment_at", fake.FakeBinaryView.set_comment_at),
    ("binaryview", "BinaryView.get_comment_at", fake.FakeBinaryView.get_comment_at),
    ("binaryview", "BinaryView.add_user_segment", fake.FakeBinaryView.add_user_segment),
    ("binaryview", "BinaryView.show_markdown_report", fake.FakeBinaryView.show_markdown_report),
    ("function", "Function.get_call_type_adjustment", fake.FakeFunction.get_call_type_adjustment),
    ("function", "Function.set_call_type_adjustment", fake.FakeFunction.set_call_type_adjustment),
    ("function", "Function.set_user_type", fake.FakeFunction.set_user_type),
    ("function", "Function.create_user_var", fake.FakeFunction.create_user_var),
    ("function", "Function.get_variable_by_name", fake.FakeFunction.get_variable_by_name),
    ("types", "QualifiedName.__init__", fake.QualifiedName.__init__),
    ("types", "Symbol.__init__", fake.Symbol.__init__),
    ("types", "FunctionParameter.__init__", fake.FunctionParameter.__init__),
    ("types", "BaseStructure.__init__", fake.BaseStructure.__init__),
    ("types", "Type.get_string", fake.Type.get_string),
    ("types", "Type.immutable_copy", fake.Type.immutable_copy),
    ("types", "Type.mutable_copy", fake.Type.mutable_copy),
    ("types", "Type.with_replaced_named_type_reference", fake.Type.with_replaced_named_type_reference),
    ("types", "Type.void", fake.Type.void),
    ("types", "Type.bool", fake.Type.bool),
    ("types", "Type.char", fake.Type.char),
    ("types", "Type.int", fake.Type.int),
    ("types", "Type.float", fake.Type.float),
    ("types", "Type.pointer", fake.Type.pointer),
    ("types", "Type.pointer_of_width", fake.Type.pointer_of_width),
    ("types", "Type.array", fake.Type.array),
    ("types", "Type.function", fake.Type.function),
    ("types", "Type.structure", fake.Type.structure),
    ("types", "Type.union", fake.Type.union),
    ("types", "Type.named_type_reference", fake.Type.named_type_reference),
    ("types", "Type.named_type_from_type", fake.Type.named_type_from_type),
    ("types", "Type.named_type_from_registered_type", fake.Type.named_type_from_registered_type),
    ("types", "StructureType.mutable_copy", fake.StructureType.mutable_copy),
    ("types", "StructureType.with_replaced_named_type_reference", fake.StructureType.with_replaced_named_type_reference),
    ("types", "StructureBuilder.create", fake.StructureBuilder.create),
    ("types", "StructureBuilder.append", fake.StructureBuilder.append),
    ("types", "StructureBuilder.insert", fake.StructureBuilder.insert),
    ("types", "StructureBuilder.add_member_at_offset", fake.StructureBuilder.add_member_at_offset),
    ("types", "StructureBuilder.remove", fake.StructureBuilder.remove),
    ("types", "StructureBuilder.replace", fake.StructureBuilder.replace),
    ("types", "TypeBuilder.immutable_copy", fake.StructureBuilder.immutable_copy),
    ("types", "NamedTypeReferenceType.create", fake.NamedTypeReferenceType.create),
    ("types", "NamedTypeReferenceType.target", fake.NamedTypeReferenceType.target),
]

PROPERTIES = [
    ("binaryview", "BinaryView", ["types", "type_names", "data_vars", "functions", "file", "arch", "address_size",
                                  "start", "end", "length", "segments", "sections", "symbols"]),
    ("binaryview", "DataVariable", ["type"]),
    ("binaryview", "CoreDataVariable", ["address", "auto_discovered"]),
    ("binaryview", "Segment", ["start", "end", "length"]),
    ("binaryview", "Section", ["name", "start", "end"]),
    ("function", "Function", ["type", "vars", "parameter_vars", "start", "name", "view", "platform", "arch", "return_type",
                              "call_sites"]),
    ("highlevelil", "HighLevelILInstruction", ["expr_type", "vars"]),
    ("variable", "CoreVariable", ["identifier", "source_type"]),
    ("variable", "Variable", ["name", "type", "function"]),
    ("variable", "ParameterVariables", ["vars"]),
    ("types", "Type", ["width", "type_class", "registered_name", "alignment", "confidence", "platform", "children"]),
    ("types", "StructureType", ["members", "width", "type", "packed", "alignment", "base_structures", "pointer_offset", "children"]),
    ("types", "StructureBuilder", ["members", "width", "type", "packed", "alignment", "union", "base_structures"]),
    ("types", "PointerType", ["target", "children"]),
    ("types", "ArrayType", ["element_type", "count", "children"]),
    ("types", "FunctionType", ["return_value", "parameters", "children"]),
    ("types", "EnumerationType", ["members"]),
    ("types", "IntegerType", ["signed"]),
    ("types", "NamedTypeReferenceType", ["named_type_class", "type_id", "name"]),
    ("types", "QualifiedName", ["name", "join"]),
    ("types", "StructureMember", ["bit_offset"]),
    ("plugin", "BackgroundTask", ["progress", "cancelled", "can_cancel", "finished"]),
    ("filemetadata", "FileMetadata", ["session_id", "filename", "original_filename"]),
]

ENUMS = {
    "TypeClass": fake.TypeClass,
    "StructureVariant": fake.StructureVariant,
    "NamedTypeReferenceClass": fake.NamedTypeReferenceClass,
    "MemberAccess": fake.MemberAccess,
    "MemberScope": fake.MemberScope,
    "ReferenceType": fake.ReferenceType,
    "SymbolType": fake.SymbolType,
    "SymbolBinding": fake.SymbolBinding,
    "HighlightStandardColor": fake.HighlightStandardColor,
    "VariableSourceType": fake.VariableSourceType,
    "SettingsScope": fake.SettingsScope,
    "MessageBoxButtonSet": fake.MessageBoxButtonSet,
    "MessageBoxIcon": fake.MessageBoxIcon,
    "MessageBoxButtonResult": fake.MessageBoxButtonResult,
}


@pytest.mark.parametrize("module, qualname, fake_object", FUNCTIONS, ids=[f"{m}.{q}" for m, q, _ in FUNCTIONS])
def test_fake_signatures_match_the_real_api(module, qualname, fake_object):
    real = _real_parameters(module, qualname)
    parameters = list(inspect.signature(fake_object).parameters.values())
    if parameters and parameters[0].name in ("self", "cls"):
        parameters = parameters[1:]
    names = [p.name for p in parameters if p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)]
    assert names == real[: len(names)], f"fake {qualname}{names} differs from real {real}"
    assert len(names) >= len([n for n in real if n != "handle"]), f"fake {qualname} lacks parameters of {real}"


def test_static_and_class_methods_match():
    for module, qualname, fake_object in FUNCTIONS:
        real = _decorators(_definition(module, qualname))
        owner, _, name = qualname.rpartition(".")
        if not owner:
            continue
        fake_class = getattr(fake, {"BinaryView": "FakeBinaryView", "Function": "FakeFunction", "TypeBuilder": "StructureBuilder"}.get(owner, owner))
        raw = inspect.getattr_static(fake_class, name)
        if "staticmethod" in real:
            assert isinstance(raw, staticmethod), f"fake {qualname} must be a staticmethod"
        if "classmethod" in real:
            assert isinstance(raw, classmethod), f"fake {qualname} must be a classmethod"


@pytest.mark.parametrize("module, cls, names", PROPERTIES, ids=[f"{m}.{c}" for m, c, _ in PROPERTIES])
def test_used_properties_exist_in_the_real_api(module, cls, names):
    body = _definition(module, cls).body  # type: ignore[attr-defined]
    properties = {node.name for node in body if isinstance(node, ast.FunctionDef) and "property" in _decorators(node)}
    missing = sorted(set(names) - properties)
    assert not missing, f"{cls} lacks properties {missing}"


def test_structure_member_fields_match():
    node = _definition("types", "StructureMember")
    real = [item.target.id for item in node.body if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name)]
    assert real == [f.name for f in fake.StructureMember.__dataclass_fields__.values()]


@pytest.mark.parametrize("name", sorted(ENUMS))
def test_enum_values_match_the_real_api(name):
    node = _definition("enums", name)
    real = {
        target.id: statement.value.value
        for statement in node.body  # type: ignore[attr-defined]
        if isinstance(statement, ast.Assign) and isinstance(statement.value, ast.Constant)
        for target in statement.targets
        if isinstance(target, ast.Name)
    }
    assert {key: member.value for key, member in ENUMS[name].__members__.items()} == real


def _declared_all(module: ast.Module):
    """The names in a module's ``__all__`` list, or None when it has none."""
    for node in module.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets):
            if isinstance(node.value, (ast.List, ast.Tuple)):
                return {item.value for item in node.value.elts if isinstance(item, ast.Constant)}
            return set()
    return None


def _exported_names() -> set:
    """Top-level names of the real package: what its star imports and explicit imports provide."""
    tree = _module("__init__")
    names = {node.name for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))}
    for node in tree.body:
        if not isinstance(node, ast.ImportFrom) or node.level != 1 or not node.module:
            continue
        if node.names[0].name == "*":
            path = os.path.join(API, node.module + ".py")
            if not os.path.isfile(path):
                continue
            module = _module(node.module)
            declared = _declared_all(module)
            if declared is not None:
                names.update(declared)
                continue
            for item in module.body:
                if isinstance(item, (ast.FunctionDef, ast.ClassDef)) and not item.name.startswith("_"):
                    names.add(item.name)
                elif isinstance(item, ast.Assign):
                    names.update(t.id for t in item.targets if isinstance(t, ast.Name) and not t.id.startswith("_"))
                elif isinstance(item, ast.ImportFrom):
                    names.update(alias.asname or alias.name for alias in item.names if alias.name != "*")
        else:
            names.update(alias.asname or alias.name for alias in node.names)
    return names


def _plugin_attribute_uses() -> set:
    """``bn.X`` / ``binaryninja.X`` attribute names used by plugin.py and bn_adapter.py."""
    used = set()
    for name in ("plugin.py", "bn_adapter.py"):
        with open(os.path.join(ROOT, "struct_merge", name), encoding="utf-8") as handle:
            tree = ast.parse(handle.read())
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in ("bn", "binaryninja"):
                used.add(node.attr)
    return used


def test_every_used_top_level_name_exists_in_the_real_package():
    exported = _exported_names()
    used = _plugin_attribute_uses()
    missing = sorted(used - exported)
    assert not missing, f"not exported by the real binaryninja package: {missing}"
    assert {"StructureMember", "StructureBuilder", "Type", "get_large_choice_input", "log_info"} <= used


def _call_sites() -> list:
    calls = []
    for name in ("plugin.py", "bn_adapter.py"):
        with open(os.path.join(ROOT, "struct_merge", name), encoding="utf-8") as handle:
            tree = ast.parse(handle.read())
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                continue
            target = node.func
            if isinstance(target.value, ast.Name) and target.value.id in ("bn", "binaryninja"):
                calls.append((target.attr, node))
            elif (
                isinstance(target.value, ast.Attribute)
                and isinstance(target.value.value, ast.Name)
                and target.value.value.id in ("bn", "binaryninja")
            ):
                calls.append((f"{target.value.attr}.{target.attr}", node))
    return calls


_LOCATIONS = {
    "core_ui_enabled": None,
    "get_choice_input": "interaction",
    "get_large_choice_input": "interaction",
    "get_text_line_input": "interaction",
    "get_form_input": "interaction",
    "LabelField": None,
    "ChoiceField": None,
    "BaseStructure": None,
    "Type.int": "types",
    "PluginCommand.register_for_address": "plugin",
    "PluginCommand.register_for_high_level_il_instruction": "plugin",
    "show_message_box": "interaction",
    "show_markdown_report": "interaction",
    "execute_on_main_thread_and_wait": "mainthread",
    "is_main_thread": "mainthread",
    "log_info": "log",
    "log_warn": "log",
    "log_error": "log",
    "PluginCommand.register": "plugin",
    "Settings": None,
    "StructureMember": None,
    "StructureBuilder.create": "types",
    "Type.named_type_from_registered_type": "types",
}


def test_call_sites_fit_the_real_signatures():
    seen = set()
    for name, call in _call_sites():
        assert name in _LOCATIONS, f"bn.{name} is used but not checked against the real API"
        seen.add(name)
        module = _LOCATIONS[name]
        if module is None:
            continue
        real = _real_parameters(module, name)
        assert len(call.args) <= len(real), f"bn.{name} gets {len(call.args)} positional arguments"
        for keyword in call.keywords:
            if keyword.arg is not None:
                assert keyword.arg in real, f"bn.{name} has no parameter {keyword.arg!r}"
    assert {"StructureBuilder.create", "PluginCommand.register", "Type.named_type_from_registered_type"} <= seen


def test_reference_source_fields_match():
    """The adapter reads ``address`` and ``arch`` of the call sites a function lists."""
    node = _definition("binaryview", "ReferenceSource")
    real = [item.target.id for item in node.body if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name)]
    assert real == [f.name for f in fake.ReferenceSource.__dataclass_fields__.values()]


def test_base_structure_fields_match():
    node = _definition("types", "BaseStructure")
    real = [item.target.id for item in node.body if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name)]
    assert real == [f.name for f in fake.BaseStructure.__dataclass_fields__.values()]


def test_structure_member_keywords_exist():
    """The adapter passes access/scope/bit_position/bit_width to StructureMember by keyword."""
    node = _definition("types", "StructureMember")
    fields = {item.target.id for item in node.body if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name)}
    assert {"type", "name", "offset", "access", "scope", "bit_position", "bit_width"} <= fields


def test_get_choice_input_encodes_with_charmap():
    """Why the plugin limits choice labels to Latin-1: the real function encodes with 'charmap'."""
    for name in ("get_choice_input", "get_large_choice_input"):
        source = ast.unparse(_definition("interaction", name))
        assert "encode('charmap')" in source or 'encode("charmap")' in source
