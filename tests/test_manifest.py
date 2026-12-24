"""plugin.json and the repository files must satisfy the Binary Ninja extension rules."""

from __future__ import annotations

import json
import os
import re

import pytest

from struct_merge import __version__

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

REQUIRED = {
    "pluginmetadataversion": int,
    "name": str,
    "type": list,
    "api": list,
    "description": str,
    "longdescription": str,
    "license": dict,
    "platforms": list,
    "installinstructions": dict,
    "dependencies": dict,
    "version": str,
    "author": str,
    "minimumbinaryninjaversion": int,
}
VERSION_RE = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)$")
ALLOWED_TYPES = {"core", "ui", "architecture", "binaryview", "helper", "sync"}
FORBIDDEN_NAME_WORDS = ("binary ninja", "binaryninja", "binja", "plugin", "extension")
PLATFORMS = ["Darwin", "Linux", "Windows"]

LICENSE_TEXT = """MIT License

Copyright (c) 2026 Kazuma Matsumoto

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""


@pytest.fixture(scope="module")
def manifest() -> dict:
    with open(os.path.join(ROOT, "plugin.json"), encoding="utf-8") as handle:
        return json.load(handle)


def _read(name: str) -> str:
    with open(os.path.join(ROOT, name), encoding="utf-8", newline="") as handle:
        return handle.read()


def test_required_keys_and_types(manifest):
    for key, kind in REQUIRED.items():
        assert key in manifest, f"missing key {key}"
        value = manifest[key]
        assert isinstance(value, kind) and not isinstance(value, bool), f"{key} has type {type(value).__name__}"
    assert set(manifest) == set(REQUIRED), "unexpected keys in plugin.json"


def test_metadata_version_and_api(manifest):
    assert manifest["pluginmetadataversion"] == 2
    assert manifest["api"] == ["python3"]


def test_version(manifest):
    version = manifest["version"]
    assert VERSION_RE.fullmatch(version)
    assert version == "1.0.5" == __version__


def test_types(manifest):
    types = manifest["type"]
    assert types and set(types) <= ALLOWED_TYPES and len(types) == len(set(types))
    assert types == ["helper"]


INSTALL_TEXT = "Install via the Extension Manager (Plugins > Manage Extensions)."


def test_platforms_and_install_instructions(manifest):
    assert manifest["platforms"] == PLATFORMS
    instructions = manifest["installinstructions"]
    assert sorted(instructions) == PLATFORMS
    assert all(isinstance(text, str) and text.strip() for text in instructions.values())
    assert all(text == INSTALL_TEXT for text in instructions.values())


def test_name(manifest):
    name = manifest["name"]
    assert 1 <= len(name) <= 64 and name.strip() == name
    lowered = name.lower()
    for word in FORBIDDEN_NAME_WORDS:
        assert word not in lowered, f"name must not contain {word!r}"
    assert name == "Struct Merge"


def test_descriptions(manifest):
    description = manifest["description"]
    assert 0 < len(description) <= 50 and "\n" not in description
    assert description == "Merge duplicate structs with conflict resolution"
    long = manifest["longdescription"]
    assert 200 < len(long) < 4000 and "README.md" in long  # the Extension Manager shows this text
    for command in ("Find Duplicate Structures", "Compare Structures...", "Merge Structures...",
                    "Merge Duplicate Group...", "Preview Merge...", "Apply Previewed Merge", "Show Merge History"):
        assert command in long, command


def test_long_description_is_markdown_for_the_extension_manager(manifest):
    long = manifest["longdescription"]
    assert "\n## Features\n" in long and "\n## Usage\n" in long and "`Plugins > Struct Merge`" in long
    for command in ("Merge Into Structure at Cursor...", "Compare Structure at Cursor With..."):
        assert command in long, command
    # The Extension Manager shows this text instead of the README: no links that only work in the repository.
    for target in re.findall(r"\]\(([^)]*)\)", long):
        assert target.startswith("https://"), target
    lowered = long.lower()
    for phrase in ("kazuma", "c:/", "c:\\", "/users/", "/" + "home/", "co-authored", "generated with"):
        assert phrase not in lowered, phrase


def test_license(manifest):
    license_info = manifest["license"]
    assert set(license_info) == {"name", "text"} and license_info["name"] == "MIT"
    on_disk = _read("LICENSE")
    assert on_disk == LICENSE_TEXT
    assert license_info["text"] == LICENSE_TEXT


def test_author_minimum_version_and_dependencies(manifest):
    assert manifest["author"] == "Kazuma Matsumoto"
    assert manifest["minimumbinaryninjaversion"] == 10601
    assert manifest["dependencies"] == {}
    assert not os.path.exists(os.path.join(ROOT, "requirements.txt"))


def test_manifest_file_encoding():
    raw = _read("plugin.json")
    assert not raw.startswith("\ufeff") and raw.endswith("\n")
    json.loads(raw)


def test_repository_layout():
    for name in ("plugin.json", "LICENSE", "README.md", "__init__.py", ".gitignore", "pyproject.toml"):
        assert os.path.isfile(os.path.join(ROOT, name)), name
    for name in ("__init__.py", "plugin.py", "bn_adapter.py", "core/__init__.py", "core/models.py",
                 "core/compare.py", "core/merge.py", "core/rewriter.py"):
        assert os.path.isfile(os.path.join(ROOT, "struct_merge", name)), name
    assert os.path.isfile(os.path.join(ROOT, "tests", "fake_binaryninja", "binaryninja", "__init__.py"))


def test_readme_images_use_absolute_urls():
    readme = _read("README.md")
    for target in re.findall(r"!\[[^\]]*\]\(([^)]+)\)", readme):
        assert target.startswith("https://"), target


def test_gitignore_entries():
    entries = set(_read(".gitignore").split())
    assert {"__pycache__/", "*.pyc", ".pytest_cache/", "*.bndb", "dist/", "*.egg-info/", ".coverage"} <= entries


def test_pytest_configuration():
    text = _read("pyproject.toml")
    assert "[tool.pytest.ini_options]" in text
    assert 'testpaths = ["tests"]' in text
    assert 'addopts = "--import-mode=importlib -q"' in text


def test_coverage_is_enforced():
    text = _read("pyproject.toml")
    assert text.startswith("# Struct Merge is a Binary Ninja plugin, not an installable Python distribution.")
    assert "[tool.coverage.report]" in text and "fail_under = 90" in text
    assert 'include = ["struct_merge/core/*"]' in text and "branch = true" in text


def test_line_endings_are_normalized():
    assert _read(".gitattributes") == "* text=auto eol=lf\n"


def test_ci_matrix():
    workflow = _read(os.path.join(".github", "workflows", "ci.yml"))
    assert "fail-fast: false" in workflow
    assert "os: [ubuntu-latest, windows-latest]" in workflow
    assert "macos" not in workflow.lower()  # scarce macOS runners get cancelled when many repositories run CI at once
    assert 'python-version: ["3.10", "3.11", "3.12", "3.13"]' in workflow
    assert "python -m coverage run -m pytest tests/" in workflow and "python -m coverage report" in workflow


def test_release_workflow_is_the_sample_one():
    assert "Vector35/plugin_actions@v1" in _read(os.path.join(".github", "workflows", "release.yml"))
