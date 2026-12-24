"""Static checks of the repository's engineering rules (no plugin code is executed)."""

from __future__ import annotations

import ast
import os
import re
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PACKAGE = os.path.join(ROOT, "struct_merge")


def _python_files(base: str) -> list:
    found = []
    for directory, subdirectories, files in os.walk(base):
        subdirectories[:] = [name for name in subdirectories if name != "__pycache__"]
        found.extend(os.path.join(directory, name) for name in files if name.endswith(".py"))
    return sorted(found)


PACKAGE_FILES = [os.path.join(ROOT, "__init__.py")] + _python_files(PACKAGE)
CORE_FILES = _python_files(os.path.join(PACKAGE, "core"))
TEST_FILES = _python_files(os.path.join(ROOT, "tests"))
ADAPTER_FILES = {os.path.join(PACKAGE, "bn_adapter.py"), os.path.join(PACKAGE, "plugin.py")}


def _rel(path: str) -> str:
    return os.path.relpath(path, ROOT).replace(os.sep, "/")


def _tree(path: str) -> ast.Module:
    with open(path, encoding="utf-8") as handle:
        return ast.parse(handle.read(), filename=path)


def _imports(tree: ast.AST) -> list:
    """(level, module, imported names) for every import statement."""
    result = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                result.append((0, alias.name, []))
        elif isinstance(node, ast.ImportFrom):
            result.append((node.level, node.module or "", [alias.name for alias in node.names]))
    return result


def test_file_lists_are_complete():
    names = {_rel(path) for path in PACKAGE_FILES}
    assert {
        "__init__.py",
        "struct_merge/__init__.py",
        "struct_merge/bn_adapter.py",
        "struct_merge/plugin.py",
        "struct_merge/core/models.py",
        "struct_merge/core/compare.py",
        "struct_merge/core/merge.py",
        "struct_merge/core/rewriter.py",
    } <= names
    assert CORE_FILES and TEST_FILES


@pytest.mark.parametrize("path", CORE_FILES, ids=_rel)
def test_core_imports_only_the_standard_library(path):
    for level, module, _ in _imports(_tree(path)):
        if level:
            continue
        top = module.split(".")[0]
        assert top != "binaryninja", f"{_rel(path)} imports binaryninja"
        assert top in sys.stdlib_module_names, f"{_rel(path)} imports non-stdlib {module}"


_MUTABLE_FACTORIES = {"list", "dict", "set", "bytearray", "defaultdict", "deque", "OrderedDict", "Counter"}


@pytest.mark.parametrize("path", CORE_FILES, ids=_rel)
def test_core_has_no_global_mutable_state(path):
    """Module-level values in core are immutable (tuples, frozensets, MappingProxyType,
    strings, numbers, compiled patterns); ``__all__`` is the only exception."""
    tree = _tree(path)
    for node in tree.body:
        if not isinstance(node, (ast.Assign, ast.AnnAssign)) or node.value is None:
            continue
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        if all(isinstance(t, ast.Name) and t.id == "__all__" for t in targets):
            continue
        value = node.value
        assert not isinstance(value, (ast.List, ast.Set, ast.Dict, ast.ListComp, ast.SetComp, ast.DictComp)), (
            f"{_rel(path)}:{node.lineno} defines a mutable module-level container"
        )
        if isinstance(value, ast.Call) and isinstance(value.func, ast.Name):
            assert value.func.id not in _MUTABLE_FACTORIES, f"{_rel(path)}:{node.lineno} creates a mutable {value.func.id}"
    for node in ast.walk(tree):
        assert not isinstance(node, (ast.Global, ast.Nonlocal)), f"{_rel(path)}:{node.lineno} uses global state"


@pytest.mark.parametrize("path", PACKAGE_FILES, ids=_rel)
def test_package_imports_are_relative(path):
    for level, module, _ in _imports(_tree(path)):
        if level:
            continue
        top = module.split(".")[0]
        assert top != "struct_merge", f"{_rel(path)} uses an absolute import of the package"
        if top == "binaryninja":
            assert path in ADAPTER_FILES, f"{_rel(path)} must not import binaryninja"
        else:
            assert top in sys.stdlib_module_names, f"{_rel(path)} imports {module}"


def test_entry_point_matches_the_required_shape():
    tree = _tree(os.path.join(ROOT, "__init__.py"))
    (handler,) = [node for node in tree.body if isinstance(node, ast.Try)]
    first = handler.body[0]
    assert isinstance(first, ast.ImportFrom) and first.level == 1
    assert first.module == "struct_merge.plugin" and [(a.name, a.asname) for a in first.names] == [("register", "_r")]
    (except_clause,) = handler.handlers
    assert [type(except_clause.type).__name__, except_clause.type.id] == ["Name", "ImportError"]
    # Only a missing Binary Ninja is tolerated; every other import error is re-raised.
    assert except_clause.name == "_exc"
    (guard,) = except_clause.body
    assert isinstance(guard, ast.If) and not guard.orelse
    assert len(guard.body) == 1 and isinstance(guard.body[0], ast.Raise) and guard.body[0].exc is None
    condition = ast.unparse(guard.test)
    assert "binaryninja" in condition and "__package__" in condition and "_exc.name" in condition


DANGEROUS_CALLS = {"eval", "exec", "compile", "__import__", "breakpoint", "input"}
DANGEROUS_MODULES = {
    "subprocess", "socket", "ssl", "urllib", "http", "ftplib", "smtplib", "telnetlib", "requests",
    "pickle", "marshal", "shelve", "ctypes", "multiprocessing", "webbrowser", "asyncio",
}
DANGEROUS_OS = {
    "system", "popen", "startfile", "fork", "forkpty", "remove", "unlink",
    "spawnl", "spawnle", "spawnlp", "spawnlpe", "spawnv", "spawnve", "spawnvp", "spawnvpe",
    "posix_spawn", "posix_spawnp",
    "execl", "execle", "execlp", "execlpe", "execv", "execve", "execvp", "execvpe",
}


def _os_aliases(tree: ast.AST) -> set:
    """Names bound to the ``os`` module (``import os``, ``import os as x``)."""
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "os":
                    names.add(alias.asname or "os")
    return names | {"os"}


@pytest.mark.parametrize("path", PACKAGE_FILES, ids=_rel)
def test_no_dynamic_code_processes_or_network(path):
    tree = _tree(path)
    for level, module, names in _imports(tree):
        assert level or module.split(".")[0] not in DANGEROUS_MODULES, f"{_rel(path)} imports {module}"
        if not level and module == "os":
            dangerous = sorted(set(names) & DANGEROUS_OS)
            assert not dangerous, f"{_rel(path)} imports {dangerous} from os"
    aliases = _os_aliases(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name):
                assert func.id not in DANGEROUS_CALLS, f"{_rel(path)}:{node.lineno} calls {func.id}"
            if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name) and func.value.id in aliases:
                assert func.attr not in DANGEROUS_OS, f"{_rel(path)}:{node.lineno} calls os.{func.attr}"


def test_the_rule_checks_catch_what_they_are_meant_to():
    sample = ast.parse(
        "import os as o\nfrom os import system\nimport asyncio\no.remove('x')\nos.posix_spawn('x', [], {})\n"
    )
    assert _os_aliases(sample) == {"o", "os"}
    imported = [(module, names) for level, module, names in _imports(sample)]
    assert ("os", ["system"]) in imported and ("asyncio", []) in imported
    calls = [node.func.attr for node in ast.walk(sample) if isinstance(node, ast.Call)
             and isinstance(node.func, ast.Attribute)]
    assert set(calls) <= DANGEROUS_OS and "asyncio" in DANGEROUS_MODULES


_FILE_IO_MODULES = {"os", "io", "pathlib", "shutil", "tempfile", "glob", "fileinput", "sqlite3", "zipfile", "tarfile"}


@pytest.mark.parametrize("path", CORE_FILES, ids=_rel)
def test_core_does_no_file_io(path):
    tree = _tree(path)
    for level, module, _ in _imports(tree):
        assert level or module.split(".")[0] not in _FILE_IO_MODULES, f"{_rel(path)} imports {module}"
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            assert node.func.id != "open", f"{_rel(path)}:{node.lineno} opens a file"


def _shipped_files() -> list:
    """Every file of the repository that is published (no caches or local build output)."""
    skipped = {".git", "__pycache__", ".pytest_cache", "htmlcov", "dist"}
    found = []
    for directory, subdirectories, files in os.walk(ROOT):
        subdirectories[:] = [name for name in subdirectories if name not in skipped and not name.endswith(".egg-info")]
        found.extend(os.path.join(directory, name) for name in files
                     if name != ".coverage" and not name.endswith((".pyc", ".bndb")))
    return sorted(found)


def test_no_personal_paths_or_attribution_in_shipped_files():
    # The patterns are assembled so that this file does not match itself.
    home = "/" + "Users" + "/"
    forbidden = (
        "c:" + home.lower(), "c:\\" + "users\\", "/" + "home/",
        "appdata" + "/local/temp", "co-authored" + "-by", "generated " + "with cl" + "aude", "anthro" + "pic",
    )
    # Any absolute drive path except the default Binary Ninja install location under Program Files.
    drive_path = re.compile(r"(?<![a-z0-9])[a-z]:[\\/]+(?!program files)[a-z0-9_.$~-]")
    for path in _shipped_files():
        with open(path, "rb") as handle:
            text = handle.read().decode("utf-8", errors="replace").lower().replace("\\\\", "\\")
        for phrase in forbidden:
            assert phrase not in text, f"{_rel(path)} contains {phrase!r}"
        match = drive_path.search(text)
        assert match is None, f"{_rel(path)} contains the drive path {text[match.start():match.start() + 40]!r}"


@pytest.mark.parametrize("path", PACKAGE_FILES + TEST_FILES, ids=_rel)
def test_sources_parse_with_python_310_grammar(path):
    with open(path, encoding="utf-8") as handle:
        ast.parse(handle.read(), filename=path, feature_version=(3, 10))


def _quote_of(token_text: str) -> str:
    body = token_text.lstrip("rRbBfFuU")
    return body[:3] if body[:3] in ('"""', "'''") else body[:1]


@pytest.mark.parametrize("path", PACKAGE_FILES + TEST_FILES, ids=_rel)
def test_f_strings_are_python_310_compatible(path):
    """Before Python 3.12 a replacement field may not reuse the f-string's quote or contain a backslash.

    ``ast.parse(feature_version=(3, 10))`` does not check this on newer interpreters, so the
    tokens are inspected directly (Python 3.12+ tokenizes f-strings piece by piece).
    """
    import io
    import tokenize

    if not hasattr(tokenize, "FSTRING_START"):
        pytest.skip("this interpreter enforces the old f-string grammar itself")
    with open(path, encoding="utf-8") as handle:
        tokens = list(tokenize.generate_tokens(io.StringIO(handle.read()).readline))
    open_quotes: list = []
    for token in tokens:
        if token.type == tokenize.FSTRING_START:
            quote = _quote_of(token.string)
            assert all(quote[0] != outer[0] for outer in open_quotes), f"{_rel(path)}:{token.start[0]} nests quotes"
            open_quotes.append(quote)
        elif token.type == tokenize.FSTRING_END:
            open_quotes.pop()
        elif open_quotes and token.type == tokenize.STRING:
            quote = _quote_of(token.string)
            assert all(quote[0] != outer[0] for outer in open_quotes), f"{_rel(path)}:{token.start[0]} reuses a quote"
            assert "\\" not in token.string, f"{_rel(path)}:{token.start[0]} has a backslash in a replacement field"


NEWER_NAMES = {
    ("typing", "Self"), ("typing", "override"), ("typing", "Never"), ("typing", "LiteralString"),
    ("typing", "assert_never"), ("typing", "reveal_type"), ("typing", "TypeVarTuple"), ("typing", "Unpack"),
    ("datetime", "UTC"), ("itertools", "batched"), ("enum", "StrEnum"), ("contextlib", "chdir"),
    ("hashlib", "file_digest"), ("asyncio", "TaskGroup"),
}


@pytest.mark.parametrize("path", PACKAGE_FILES + TEST_FILES, ids=_rel)
def test_no_apis_newer_than_python_310(path):
    tree = _tree(path)
    for _, module, names in _imports(tree):
        assert module.split(".")[0] != "tomllib", f"{_rel(path)} imports tomllib"
        for name in names:
            assert (module, name) not in NEWER_NAMES, f"{_rel(path)} imports {module}.{name}"
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            assert (node.value.id, node.attr) not in NEWER_NAMES, f"{_rel(path)}:{node.lineno} uses {node.value.id}.{node.attr}"
        if isinstance(node, ast.Name):
            assert node.id not in {"ExceptionGroup", "BaseExceptionGroup"}, f"{_rel(path)}:{node.lineno}"
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            assert not getattr(node, "type_params", None), f"{_rel(path)}:{node.lineno} uses PEP 695 generics"
        assert type(node).__name__ not in {"TypeAlias", "TryStar"}, f"{_rel(path)}:{node.lineno}"


@pytest.mark.parametrize("path", PACKAGE_FILES + TEST_FILES, ids=_rel)
def test_modules_with_code_use_postponed_annotations(path):
    tree = _tree(path)
    has_code = any(isinstance(node, (ast.FunctionDef, ast.ClassDef)) for node in tree.body)
    if not has_code:
        return
    future = [
        node
        for node in tree.body
        if isinstance(node, ast.ImportFrom) and node.module == "__future__"
        and any(alias.name == "annotations" for alias in node.names)
    ]
    assert future, f"{_rel(path)} lacks 'from __future__ import annotations'"


@pytest.mark.parametrize("path", CORE_FILES, ids=_rel)
def test_core_raises_no_bare_builtin_errors(path):
    """Core code raises its own error classes; builtin exceptions are not raised directly."""
    tree = _tree(path)
    banned = {"IndexError", "KeyError", "TypeError", "ValueError", "RecursionError", "MemoryError", "Exception"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Raise) and node.exc is not None:
            target = node.exc.func if isinstance(node.exc, ast.Call) else node.exc
            if isinstance(target, ast.Name):
                assert target.id not in banned, f"{_rel(path)}:{node.lineno} raises {target.id}"


def test_the_fake_api_is_the_one_under_test():
    import binaryninja

    assert getattr(binaryninja, "FAKE", False)
    assert os.path.abspath(binaryninja.__file__).startswith(os.path.join(ROOT, "tests", "fake_binaryninja"))


_CLOCKS = {"perf_counter", "process_time", "monotonic", "time", "perf_counter_ns", "process_time_ns", "monotonic_ns"}


def _reads_a_clock(node: ast.AST) -> bool:
    return any(isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute) and sub.func.attr in _CLOCKS
               and isinstance(sub.func.value, ast.Name) and sub.func.value.id == "time" for sub in ast.walk(node))


def _ungated_clock_asserts(tree: ast.AST) -> list:
    """Line numbers of asserts that compare a clock reading without a STRUCT_MERGE_PERF gate around them."""
    clocked = {target.id for node in ast.walk(tree) if isinstance(node, ast.Assign) and _reads_a_clock(node.value)
               for target in node.targets if isinstance(target, ast.Name)}
    found = []

    def visit(node: ast.AST, gated: bool) -> None:
        if isinstance(node, ast.If) and "STRUCT_MERGE_PERF" in ast.dump(node.test):
            for child in node.body:
                visit(child, True)
            for child in node.orelse:
                visit(child, gated)
            return
        if isinstance(node, ast.Assert) and not gated:
            names = {sub.id for sub in ast.walk(node.test) if isinstance(sub, ast.Name)}
            if _reads_a_clock(node.test) or names & clocked:
                found.append(node.lineno)
        for child in ast.iter_child_nodes(node):
            visit(child, gated)

    visit(tree, False)
    return found


@pytest.mark.parametrize("path", TEST_FILES, ids=_rel)
def test_no_elapsed_time_assertion_runs_by_default(path):
    """Shared CI runners are several times slower than a dev box: clock comparisons are opt-in."""
    assert _ungated_clock_asserts(_tree(path)) == [], _rel(path)


def test_the_clock_check_catches_ungated_asserts():
    sample = ast.parse(
        "import os, time\nstart = time.perf_counter()\nassert time.perf_counter() - start < 30\n"
        "elapsed = time.process_time() - start\nassert elapsed < 30\n"
        "if os.environ.get('STRUCT_MERGE_PERF') == '1':\n    assert elapsed < 30\n"
    )
    assert _ungated_clock_asserts(sample) == [3, 5]
