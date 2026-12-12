"""Seeded fuzzing of every core entry point (``random.Random(42)``, 2000+ iterations each).

Only the core's own exceptions may escape, and the results must satisfy the
documented invariants.
"""

from __future__ import annotations

import json
import random

import pytest

from _builders import random_struct
from struct_merge.core.canon import alias_member, shape_key
from struct_merge.core.compare import compare_structs, find_duplicate_groups, scan_duplicates
from struct_merge.core.errors import ModelError, ParseError, RewriteError, StructMergeError
from struct_merge.core.history import MergeRecord, dumps_history, loads_history
from struct_merge.core.limits import MAX_TYPE_TEXT_LENGTH
from struct_merge.core.merge import MergePolicy, merge_structs
from struct_merge.core.models import CONFLICT_KINDS, Member, StructDef
from struct_merge.core.naming import replace_type_names
from struct_merge.core.report import Document, md_escape
from struct_merge.core.rewriter import build_rewrite_plan, rewrite_graph
from struct_merge.core.typeexpr import Field, TypeExpr, referenced_names, references, render, substitute
from struct_merge.core.typegraph import NamedType, TypeGraph
from struct_merge.core.typerank import RANK_AGGREGATE, RANK_UNKNOWN, type_specificity

SEED = 42
POLICIES = list(MergePolicy)


# ---------------------------------------------------------------- helpers


def flatten(struct: StructDef, base: int = 0):
    """``(absolute offset, member)`` for every data member, inside merge-made unions too."""
    for member in struct.data_members:
        yield base + member.offset, member
        if member.nested is not None and (member.name.startswith("union_") or member.name.startswith("alt_")
                                          or member.nested.is_union):
            yield from flatten(member.nested, base + member.offset)


def shapes_in(struct: StructDef) -> set:
    return {(offset,) + shape_key(member)[1:] for offset, member in flatten(struct)}


def check_merge(inputs: list, policy: MergePolicy, merged: StructDef, conflicts: list) -> None:
    assert isinstance(merged, StructDef) and not merged.is_union
    assert merged.size == max(x.size for x in inputs)
    members = merged.members
    assert [x.offset for x in members] == sorted(x.offset for x in members)
    names = [x.name for x in members if x.name]
    assert len(names) == len(set(names)), names
    # Padding fills every gap and never overlaps data.
    data = [x for x in members if not x.is_padding]
    padding = [x for x in members if x.is_padding]
    for pad in padding:
        assert pad.size > 0 and not any(pad.overlaps(x) for x in data)
    cursor = 0
    for member in sorted((x for x in members if x.size), key=lambda x: x.offset):
        assert member.offset <= cursor, f"gap before {member}"
        cursor = max(cursor, member.end)
    assert cursor == merged.size or (merged.size == 0 and cursor == 0)
    for conflict in conflicts:
        assert conflict.kind in CONFLICT_KINDS and conflict.resolution
    # Nothing is lost silently: every input member is in the result or in a conflict.
    aliases = {x.name: merged.name for x in inputs if x.name and x.name != merged.name}
    present = shapes_in(merged)
    involved = []
    for conflict in conflicts:
        involved.extend((conflict.member_a, conflict.member_b))
    for struct in inputs:
        for member in struct.data_members:
            canon = alias_member(member, aliases)
            key = (canon.offset,) + shape_key(canon)[1:]
            if key in present:
                continue
            assert any(member == other for other in involved), f"{member} vanished ({policy})"
            if policy is MergePolicy.UNION_ON_CONFLICT:
                assert member.size == 0, f"the union policy dropped {member}"


def random_expr(rng: random.Random, names: list, depth: int = 0) -> TypeExpr:
    roll = rng.random()
    if depth > 4 or roll < 0.3:
        if rng.random() < 0.6:
            return TypeExpr.named(rng.choice(names), rng.choice(["", "struct"]), rng.choice([0, 4, 8]))
        return TypeExpr.leaf(rng.choice(["int32_t", "char", "void", ""]), rng.choice([0, 1, 4]))
    if roll < 0.5:
        return TypeExpr.pointer(random_expr(rng, names, depth + 1))
    if roll < 0.65:
        return TypeExpr.array(random_expr(rng, names, depth + 1), rng.randrange(0, 5))
    if roll < 0.8:
        return TypeExpr.function(random_expr(rng, names, depth + 1),
                                 [random_expr(rng, names, depth + 1) for _ in range(rng.randrange(0, 3))])
    fields = [Field(f"f{i}", i * 4, random_expr(rng, names, depth + 1)) for i in range(rng.randrange(0, 3))]
    return TypeExpr.union(fields, 8) if rng.random() < 0.3 else TypeExpr.struct(fields, 8)


# ----------------------------------------------------------------- merge


def test_fuzz_merge_random_struct_pairs():
    rng = random.Random(SEED)
    for iteration in range(3000):
        count = 2 if rng.random() < 0.8 else 3
        names = [rng.choice(["struct_1", "struct_2", "Foo", "Bar", ""]) for _ in range(count)]
        inputs = [random_struct(rng, name, self_names=[n for n in names if n] or ["X"]) for name in names]
        policy = POLICIES[iteration % len(POLICIES)]
        merged, conflicts = merge_structs(inputs, policy)
        check_merge(inputs, policy, merged, conflicts)
        assert (merged, conflicts) == merge_structs(inputs, policy), "not deterministic"


def test_fuzz_merging_a_structure_with_itself_changes_nothing():
    rng = random.Random(SEED)
    for iteration in range(2000):
        struct = random_struct(rng, rng.choice(["Foo", "struct_9"]))
        policy = POLICIES[iteration % len(POLICIES)]
        alone, _ = merge_structs([struct], policy)
        twice, _ = merge_structs([struct, struct], policy)
        assert alone == twice
        assert shapes_in(alone) >= {(x.offset,) + shape_key(x)[1:] for x in struct.data_members if x.size}


def test_fuzz_merge_unions():
    rng = random.Random(SEED)
    for _ in range(2000):
        unions = []
        for name in ("U", "union_1"):
            members = []
            for _ in range(rng.randrange(0, 6)):
                type_str, size = rng.choice([("int32_t", 4), ("float", 4), ("int64_t", 8), ("char", 1)])
                members.append(Member(0, rng.choice(["a", "b", "field_0", ""]), type_str, size))
            unions.append(StructDef(name, max([0] + [x.size for x in members]) + rng.randrange(0, 3), members, True))
        merged, conflicts = merge_structs(unions, rng.choice(POLICIES))
        assert merged.is_union and merged.size == max(x.size for x in unions)
        names = [x.name for x in merged.members if x.name]
        assert len(names) == len(set(names))
        shapes = {shape_key(x) for x in merged.members}
        for union in unions:
            for member in union.members:
                assert shape_key(member) in shapes
        assert all(c.kind in CONFLICT_KINDS for c in conflicts)


def _hostile_type_text(rng: random.Random, longest: bool = False) -> str:
    """A type text that is odd or huge; with ``longest`` one of the longest texts a member may have."""
    roll = rng.random()
    if longest or roll < 0.05:  # a long chain of pointer/array suffixes
        base = rng.choice(["T", "void", "uint8_t", "struct Foo", "?", "", "int32_t(int32_t)"])
        length = MAX_TYPE_TEXT_LENGTH if longest else rng.randrange(60, 300)
        text = base + rng.choice(["*", "[1]", "*[2]", " const*"]) * length
    elif roll < 0.1:  # a long name
        text = rng.choice(["N", "struct_", "u"]) * rng.randrange(1, 4000)
    else:  # brackets, tags and qualifiers in any order
        pieces = ["*", "[1]", "[", "]", "(", ")", " ", "struct ", "const ", "T", "uint8_t", "?", "::", "<", ">",
                  "\t", "[0x10]", "unsigned ", "char", "void"]
        text = "".join(rng.choice(pieces) for _ in range(rng.randrange(0, 200)))
    return text[:MAX_TYPE_TEXT_LENGTH]


def test_fuzz_hostile_type_texts():
    """Type texts (from debug information or another tool) never make the core raise anything but its own errors."""
    rng = random.Random(SEED)
    for iteration in range(2000):
        text = _hostile_type_text(rng, longest=iteration % 1000 == 0)
        member = Member(0, "x", text, 8)
        assert RANK_UNKNOWN <= type_specificity(member) <= RANK_AGGREGATE
        a = StructDef("A", 16, [member, Member(8, "y", "int32_t", 4)])
        b = StructDef("struct_1", 16, [Member(0, rng.choice(["x", "field_0"]), _hostile_type_text(rng), 8),
                                       Member(8, "y", "int32_t", 4)])
        try:
            compare_structs(a, b)
            scan_duplicates([a, b, StructDef("struct_2", 24, [member, Member(16, "z", text, 8)])])
            merge_structs([a, b], POLICIES[iteration % len(POLICIES)])
        except StructMergeError:
            pass


def test_fuzz_merge_rejects_garbage_with_merge_errors_only():
    rng = random.Random(SEED)
    garbage = [None, 0, "x", b"y", [None], [1, 2], {}, [StructDef("A", 0, [])] * 70, ["A"], [object()]]
    for _ in range(2000):
        value = rng.choice(garbage)
        policy = rng.choice(POLICIES + ["bogus", None, 7])
        try:
            merge_structs(value, policy)
        except StructMergeError:
            pass


# --------------------------------------------------------------- compare


def test_fuzz_compare_random_struct_pairs():
    rng = random.Random(SEED)
    for _ in range(2000):
        a = random_struct(rng, rng.choice(["A", "struct_1"]), self_names=["A", "struct_1"])
        b = random_struct(rng, rng.choice(["B", "struct_2"]), self_names=["B", "struct_2"])
        result = compare_structs(a, b)
        reverse = compare_structs(b, a)
        assert not result.truncated
        assert len(result.matching) == len(reverse.matching)
        assert len(result.conflicts) == len(reverse.conflicts)
        assert sorted(map(repr, result.a_only)) == sorted(map(repr, reverse.b_only))
        assert sorted(map(repr, result.b_only)) == sorted(map(repr, reverse.a_only))
        for side, members, only, index in ((a, a.data_members, result.a_only, 0), (b, b.data_members, result.b_only, 1)):
            matched = [pair[index] for pair in result.matching]
            conflicted = [c.member_a if index == 0 else c.member_b for c in result.conflicts]
            for member in members:
                assert any(member is x for x in matched + only + conflicted), (side.name, member)
            for member in only:
                assert not any(member is x for x in matched)
        assert 0.0 <= result.similarity <= 1.0
        assert compare_structs(a, a).identical


def test_fuzz_duplicate_groups():
    rng = random.Random(SEED)
    for _ in range(2000):
        structs = [random_struct(rng, f"S{i}") for i in range(rng.randrange(0, 6))]
        groups = find_duplicate_groups(structs)
        exact = find_duplicate_groups(structs, exact=True)
        named = {x.name for x in structs}
        for group in groups + exact:
            assert len(group.names) >= 2 and set(group.names) <= named
        layout_names = {name for group in groups for name in group.names}
        assert {name for group in exact for name in group.names} <= layout_names


# ---------------------------------------------------------------- models


def test_fuzz_model_constructors():
    rng = random.Random(SEED)
    values = [0, 1, -1, 7, 8, 2**32, 2**33, -(2**40), True, None, "", "x", "a\x00b", "n" * 5000, 1.5, [], (), (0, 1), {}]
    nested = StructDef("", 4, [Member(0, "x", "int", 4)])
    for _ in range(3000):
        arguments = [rng.choice(values + [nested, TypeExpr.leaf("int", 4)]) for _ in range(rng.randrange(4, 11))]
        try:
            Member(*arguments)
        except ModelError:
            pass
        try:
            StructDef(rng.choice(values), rng.choice(values), rng.choice(values + [[Member(0, "x", "int", 4)]]))
        except ModelError:
            pass
        try:
            TypeExpr(rng.choice(["named", "leaf", "pointer", "array", "struct", "x"]), name=rng.choice(values),
                     width=rng.choice(values), count=rng.choice(values))
        except ModelError:
            pass


# --------------------------------------------------------------- history


def test_fuzz_history_mutations():
    rng = random.Random(SEED)
    record = MergeRecord("Node", ["struct_2"], "prefer_named", 16, 2, 1, 3, ["struct_2"])
    valid = dumps_history([record, record])
    alphabet = '{}[]",:0123456789-+.eEtrufalsn \\x"abcdeU'
    for _ in range(2500):
        text = list(valid)
        for _ in range(rng.randrange(1, 6)):
            action = rng.random()
            position = rng.randrange(0, len(text) + 1)
            if action < 0.4 and text:
                del text[min(position, len(text) - 1)]
            elif action < 0.8:
                text.insert(position, rng.choice(alphabet))
            elif text:
                text[min(position, len(text) - 1)] = rng.choice(alphabet)
        try:
            result = loads_history("".join(text))
        except ParseError:
            continue
        assert all(isinstance(item, MergeRecord) for item in result)


def test_fuzz_history_random_input():
    rng = random.Random(SEED)
    for _ in range(2500):
        kind = rng.random()
        if kind < 0.4:
            data = bytes(rng.getrandbits(8) for _ in range(rng.randrange(0, 64)))
        elif kind < 0.7:
            data = "".join(rng.choice('[]{}"\\:,') for _ in range(rng.randrange(0, 200)))
        else:
            data = json.dumps(
                {"version": rng.choice([1, 2, "1", None]),
                 "records": [{"target": rng.choice(["a", "", 5]), "sources": rng.choice([[], ["b"], "b", [1]])}]}
            )
        try:
            loads_history(data)
        except ParseError:
            pass


# ---------------------------------------------------------------- naming


def test_fuzz_replace_type_names():
    rng = random.Random(SEED)
    alphabet = "abAB_1:<>*& ()[],名"
    for _ in range(3000):
        text = "".join(rng.choice(alphabet) for _ in range(rng.randrange(0, 40)))
        mapping = {}
        for _ in range(rng.randrange(0, 4)):
            key = "".join(rng.choice("abAB_1:<>名") for _ in range(rng.randrange(0, 4)))
            mapping[key] = rng.choice(["X", "Y_2", "", "ab", "<z>"])
        result = replace_type_names(text, mapping)
        assert isinstance(result, str) and len(result) <= MAX_TYPE_TEXT_LENGTH
        if not any(key and key in text and key != value for key, value in mapping.items()):
            assert result == text
        assert replace_type_names(text, {key: key for key in mapping}) == text


# ------------------------------------------------------------ type trees


def test_fuzz_type_expressions():
    rng = random.Random(SEED)
    names = ["A", "B", "C", "struct_1"]
    for _ in range(2500):
        expr = random_expr(rng, names)
        refs = references(expr)
        assert [r.name for r in refs if r.name not in names] == []
        assert set(referenced_names(expr)) == {r.name for r in refs}
        assert substitute(expr, {}) is expr
        renamed = substitute(expr, {name: "Z" for name in names})
        assert set(referenced_names(renamed)) <= {"Z"}
        assert [r.by_value for r in references(renamed)] == [r.by_value for r in refs]
        text = render(expr)
        assert isinstance(text, str) and len(text) <= MAX_TYPE_TEXT_LENGTH


# --------------------------------------------------------------- rewriter


def _by_value_cycle_through(graph: TypeGraph, target: str, merged_expr: TypeExpr, mapping: dict) -> bool:
    """Brute-force reference check: depth-first search with an explicit stack."""
    def successors(name):
        if name == target:
            expr = merged_expr
        elif name in mapping:
            return []
        else:
            named = graph.get(name)
            if named is None:
                return []
            expr = named.definition
        return [mapping.get(r.name, r.name) for r in references(expr) if r.by_value]

    seen = set()
    stack = list(successors(target))
    while stack:
        node = stack.pop()
        if node == target:
            return True
        if node in seen:
            continue
        seen.add(node)
        stack.extend(successors(node))
    return False


def test_fuzz_rewrite_plans_on_random_graphs():
    from struct_merge.core.models import structdef_to_expr

    rng = random.Random(SEED)
    refused = planned = 0
    for _ in range(2000):
        names = [f"T{i}" for i in range(rng.randrange(2, 10))]
        graph = TypeGraph()
        for name in names:
            if rng.random() < 0.25:
                graph.add(NamedType(name, "typedef", random_expr(rng, names, 3)))
            else:
                fields = [Field(f"f{i}", i * 8, random_expr(rng, names, 2)) for i in range(rng.randrange(0, 4))]
                graph.add(NamedType(name, "struct", TypeExpr.struct(fields, 32), 32))
        target, *old = rng.sample(names, rng.randrange(1, min(4, len(names)) + 1))
        mapping = {name: target for name in old}
        members = [
            Member(i * 8, f"m{i}", "?", 8, type_expr=substitute(random_expr(rng, names, 3), mapping))
            for i in range(rng.randrange(0, 4))
        ]
        merged = StructDef(target, 32, members)
        expected_cycle = _by_value_cycle_through(graph, target, structdef_to_expr(merged), mapping)
        try:
            plan = build_rewrite_plan(merged, [target] + old, graph)
        except RewriteError:
            refused += 1
            assert expected_cycle
            continue
        planned += 1
        assert not expected_cycle
        assert plan.substitutions == [(name, target) for name in old]
        after = rewrite_graph(graph, plan, merged)
        for named in after:
            assert not set(referenced_names(named.definition)) & set(old), named.name
        assert build_rewrite_plan(merged, [target] + old, after).sites == []
    assert refused > 50 and planned > 500  # both paths were exercised


# ---------------------------------------------------------------- reports


_INVISIBLE = set("؜‎‏‪‫‬‭‮⁦⁧⁨⁩") | {
    chr(code) for code in range(0x80, 0xA0)
}


def test_fuzz_markdown_escaping():
    rng = random.Random(SEED)
    alphabet = "ab<>|&*_`[]#-+.1\\\n\t\x00\x07 名‮⁧‏" + "".join(chr(code) for code in range(0x80, 0xA0))
    for _ in range(3000):
        text = "".join(rng.choice(alphabet) for _ in range(rng.randrange(0, 60)))
        escaped = md_escape(text)
        assert "<" not in escaped and ">" not in escaped and "\n" not in escaped and "\x00" not in escaped
        assert not _INVISIBLE & set(escaped)  # no bidirectional or C1 control character survives
        stripped = escaped.replace("\\\\", "")
        assert all(stripped[i - 1] == "\\" for i, ch in enumerate(stripped) if ch == "|")
        doc = Document(text).heading(text).paragraph(text).bullets([text]).table([text], [[text]])
        markdown, plain = doc.markdown(), doc.text()
        assert markdown.endswith("\n") and plain.endswith("\n")
        assert not _INVISIBLE & set(markdown) and not _INVISIBLE & set(plain)


@pytest.mark.parametrize("seed", [SEED])
def test_seed_is_reproducible(seed):
    first = [random_struct(random.Random(seed), "A") for _ in range(3)]
    second = [random_struct(random.Random(seed), "A") for _ in range(3)]
    assert first == second
