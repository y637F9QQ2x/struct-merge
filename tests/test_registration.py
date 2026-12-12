"""The plugin entry point must work under whatever folder name Binary Ninja uses."""

from __future__ import annotations

import importlib.util
import os
import sys
import uuid

import binaryninja as bn
import pytest

from _builders import sample_view

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

EXPECTED = [
    "Struct Merge\\Find Duplicate Structures",
    "Struct Merge\\Compare Structures...",
    "Struct Merge\\Merge Structures...",
    "Struct Merge\\Merge Duplicate Group...",
    "Struct Merge\\Preview Merge...",
    "Struct Merge\\Apply Previewed Merge",
    "Struct Merge\\Show Merge History",
    "Struct Merge\\Merge Into Structure at Cursor...",
    "Struct Merge\\Compare Structure at Cursor With...",
    "Struct Merge\\Merge Into Structure at Cursor...",
    "Struct Merge\\Compare Structure at Cursor With...",
]
KINDS = ["global"] * 7 + ["address", "address", "hlil_instruction", "hlil_instruction"]


def _load_root(name: str):
    spec = importlib.util.spec_from_file_location(
        name, os.path.join(ROOT, "__init__.py"), submodule_search_locations=[ROOT]
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def package_name():
    name = "installed_" + uuid.uuid4().hex[:12]
    yield name
    for key in [key for key in sys.modules if key == name or key.startswith(name + ".")]:
        del sys.modules[key]


def _plugin(package_name: str):
    return sys.modules[f"{package_name}.struct_merge.plugin"]


def test_registers_under_a_random_package_name(package_name):
    _load_root(package_name)
    assert bn.PluginCommand.names() == EXPECTED
    assert [entry["kind"] for entry in bn.PluginCommand.registered] == KINDS
    plugin = _plugin(package_name)
    assert plugin._REGISTERED is True
    assert bn.Settings.groups == {"struct_merge": "Struct Merge"}
    assert set(bn.Settings.schema) == {key for key, _ in plugin.SETTINGS}
    assert not bn.logged("warn")
    # The modules really live under the random name: nothing was hardcoded.
    for module in ("struct_merge.core.merge", "struct_merge.core.rewriter", "struct_merge.bn_adapter"):
        assert f"{package_name}.{module}" in sys.modules


def test_second_register_call_is_a_no_op(package_name):
    _load_root(package_name)
    plugin = _plugin(package_name)
    registered = list(bn.PluginCommand.registered)
    schema = dict(bn.Settings.schema)
    assert plugin.register() is False
    assert plugin.register() is False
    assert bn.PluginCommand.registered == registered and bn.Settings.schema == schema
    assert not bn.logged("warn")


def test_missing_binaryninja_is_tolerated(package_name, monkeypatch):
    monkeypatch.setitem(sys.modules, "binaryninja", None)
    _load_root(package_name)  # the ImportError is swallowed by the entry point
    assert bn.PluginCommand.registered == []


def test_other_import_errors_propagate(package_name, monkeypatch):
    monkeypatch.setitem(sys.modules, "fnmatch", None)  # plugin.py imports fnmatch
    with pytest.raises(ImportError):
        _load_root(package_name)
    assert bn.PluginCommand.registered == []


def test_registering_settings_again_does_not_warn(package_name, monkeypatch):
    _load_root(package_name)
    plugin = _plugin(package_name)
    plugin._register_settings()  # e.g. the plugin is installed twice under different folder names
    assert not bn.logged("warn")
    # A key that really could not be registered is still reported.
    monkeypatch.setattr(bn.Settings, "register_setting", lambda self, key, properties: False)
    monkeypatch.setattr(bn.Settings, "contains", lambda self, key: key != plugin.SETTING_THRESHOLD)
    plugin._register_settings()
    assert bn.logged("warn") == [f"could not register setting {plugin.SETTING_THRESHOLD}"]


def test_registered_commands_are_guarded(package_name):
    _load_root(package_name)
    for entry in bn.PluginCommand.registered:
        assert hasattr(entry["action"], "__wrapped__"), entry["name"]
        # Only "Apply Previewed Merge" and the commands at the cursor depend on the context.
        if entry["kind"] == "global" and not entry["name"].endswith("Apply Previewed Merge"):
            assert entry["is_valid"] is None
        else:
            assert callable(entry["is_valid"])
            assert entry["is_valid"](object(), *([] if entry["kind"] == "global" else [0x1000])) is False
        extra = [] if entry["kind"] == "global" else [0x1000]
        entry["action"](object(), *extra)  # a broken view is reported, never raised
    assert bn.logged("error")


def test_registered_commands_work_end_to_end(package_name):
    _load_root(package_name)
    sample = sample_view()
    merge = bn.PluginCommand.find("Struct Merge\\Merge Structures...")
    bn.queue_answers("get_large_choice_input", 1, 1, 0)  # Node, struct_7 (after the pattern entry), done
    bn.queue_answers("show_message_box", bn.MessageBoxButtonResult.YesButton)
    merge["action"](sample.view)
    assert sample.view.get_type_by_name("struct_7") is None
    bn.PluginCommand.find("Struct Merge\\Show Merge History")["action"](sample.view)
    assert "struct_7" in bn.reports[-1]["plaintext"]
