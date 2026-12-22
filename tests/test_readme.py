"""The README documents every command with its menu path, every setting with its title, and the limits."""

from __future__ import annotations

import os

from struct_merge import plugin

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _readme() -> str:
    with open(os.path.join(ROOT, "README.md"), encoding="utf-8", newline="") as handle:
        return handle.read()


def _menu_path(name: str) -> str:
    assert name.startswith(plugin.MENU)
    return "Plugins > Struct Merge > " + name[len(plugin.MENU):]


def test_every_command_is_documented_with_its_menu_path():
    readme = _readme()
    assert "**Plugins > Struct Merge** menu" in readme
    for name, *_ in plugin.command_table():
        assert _menu_path(name) in readme, name
    for _, name, *_ in plugin.context_table():
        assert _menu_path(name) in readme, name


def test_every_setting_is_documented_with_its_title():
    readme = _readme()
    for key, properties in plugin.SETTINGS:
        assert f"`{key}`" in readme, key
        assert f"| {properties['title']} |" in readme, properties["title"]


def test_limits_are_documented():
    limitations = _readme().split("\n## Limitations\n", 1)[1].split("\n## ", 1)[0]
    assert "at most 63 further groups of referenced duplicates" in limitations
    assert "nested more than 16 levels" in limitations
    assert "200,000 pairs" in limitations and "4,000,000 member places" in limitations
    assert "`STRUCT_MERGE_PERF`" in _readme() and "`BN_API_PATH`" in _readme()


def test_no_generated_text_markers_in_the_readme():
    lowered = _readme().lower()
    for phrase in ("co-authored" + "-by", "generated " + "with", "anthro" + "pic", "clau" + "de", "chat" + "gpt"):
        assert phrase not in lowered, phrase


def _section(title: str) -> str:
    return _readme().split(f"\n## {title}\n", 1)[1].split("\n## ", 1)[0]


def test_prior_art_credits_related_work_humbly():
    prior_art = _section("Prior art")
    for credited in (
        "https://github.com/Vector35/binaryninja-api/issues/2594",
        "Vector 35",
        "https://github.com/NationalSecurityAgency/ghidra",
        "National Security Agency",
        "Apache License 2.0",
        "https://github.com/igogo-x86/HexRaysPyTools",
        "igogo-x86",
        "Hex-Rays SA",
    ):
        assert credited in prior_art, credited
    joined = " ".join(prior_art.split())
    assert "No code from these projects is used; this implementation follows the public Binary Ninja Python API" in joined
    assert "not affiliated with or endorsed by" in joined
    lowered = joined.lower()
    for claim in ("first", "only one", "the only", "best", "better", "faster", "superior", "unlike"):
        assert claim not in lowered, claim


def test_license_section_and_no_byline():
    readme = _readme()
    assert readme.endswith("\nMIT, see [LICENSE](LICENSE).\n")
    assert "bundles no third-party code or data" in _section("License")
    assert "Kazuma Matsumoto" not in readme  # the name stays in LICENSE and plugin.json only


def test_history_keys_are_documented():
    history = " ".join(_section("Merge history").split())
    assert "`struct_merge.state`" in history and "`struct_merge.history`" in history


def test_installation_is_documented():
    readme = _readme()
    headings = [line for line in readme.splitlines() if line.startswith("## ")]
    assert headings.index("## Installation") == headings.index("## Features") + 1
    assert headings.index("## Usage") == headings.index("## Installation") + 1
    installation = " ".join(_section("Installation").split())
    assert "Extension Manager (`Plugins > Manage Extensions`)" in installation
    assert "user plugin folder" in installation and "10601" in installation
