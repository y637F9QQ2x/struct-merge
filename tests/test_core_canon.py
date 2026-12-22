"""Canonical type comparison: typedefs, tags, cv-qualifiers and integer spellings."""

from __future__ import annotations

import os
import random
import time
import tracemalloc

import pytest

from _builders import m
from struct_merge.core.canon import (
    TypeCanon,
    alias_member,
    alias_struct,
    classify,
    flat_key,
    identity_key,
    nested_key,
    normalize_type_text,
    shape_key,
)
from struct_merge.core.compare import GROUP_IDENTICAL, scan_duplicates
from struct_merge.core.errors import Cancelled, ModelError, StructMergeError
from struct_merge.core.limits import MAX_CANON_TEXT, MAX_TYPE_TEXT_LENGTH
from struct_merge.core.models import CONFLICT_LAYOUT, CONFLICT_NAME, CONFLICT_TYPE, BaseRef, Member, StructDef
from struct_merge.core.typeexpr import Field, TypeExpr
from struct_merge.core.typegraph import NamedType, TypeGraph

U32 = TypeExpr.leaf("uint32_t", 4)
VOID = TypeExpr.leaf("void", 0)


def windows_graph() -> TypeGraph:
    return TypeGraph([
        NamedType("DWORD", "typedef", TypeExpr.leaf("unsigned int", 4), 4),
        NamedType("ULONG", "typedef", TypeExpr.named("DWORD"), 4),
        NamedType("HANDLE", "typedef", TypeExpr.pointer(VOID), 8),
        NamedType("_FOO", "struct", TypeExpr.struct([], 8), 8),
        NamedType("FOO", "typedef", TypeExpr.named("_FOO", "struct"), 8),
        NamedType("PFOO", "typedef", TypeExpr.pointer(TypeExpr.named("FOO")), 8),
        NamedType("LoopA", "typedef", TypeExpr.named("LoopB"), 0),
        NamedType("LoopB", "typedef", TypeExpr.named("LoopA"), 0),
        NamedType("Deep", "typedef", TypeExpr.pointer(TypeExpr.named("Deep")), 8),
        NamedType("Color", "enum", TypeExpr.leaf("enum Color", 4), 4),
    ])


@pytest.mark.parametrize(
    "text, width, expected",
    [
        ("struct Foo*", 8, "Foo*"),
        ("Foo *", 8, "Foo*"),
        ("const char*", 8, "char*"),
        ("char const * volatile", 8, "char*"),
        ("unsigned int", 4, "uint32_t"),
        ("unsigned", 4, "uint32_t"),
        ("signed", 0, "int32_t"),
        ("int", 2, "int16_t"),
        ("long", 4, "int32_t"),
        ("unsigned long", 8, "uint64_t"),
        ("long", 0, "long"),  # its size depends on the platform
        ("long long", 0, "int64_t"),
        ("short", 4, "short"),  # a short of 4 bytes is not a short: keep the text
        ("unsigned char", 1, "uint8_t"),
        ("signed char", 1, "int8_t"),
        ("char", 1, "char"),
        ("signed unsigned int", 4, "signed unsigned int"),
        ("__int64", 8, "int64_t"),
        ("unsigned __int16", 2, "uint16_t"),
        ("DWORD", 4, "uint32_t"),
        ("uint32_t", 4, "uint32_t"),
        ("void (*)(int32_t, char*)", 8, "void(*)(int32_t,char*)"),
        ("enum Color", 4, "Color"),
        ("std::vector<int>", 24, "std::vector<int>"),
        ("my_const_t", 4, "my_const_t"),
    ],
)
def test_normalize_type_text(text, width, expected):
    assert normalize_type_text(text, width) == expected


def test_normalize_rejects_non_text():
    with pytest.raises(ModelError):
        normalize_type_text(None)  # type: ignore[arg-type]


def test_typedefs_resolve_through_the_graph():
    canon = TypeCanon(windows_graph())
    assert canon.graph is not None
    assert canon.expr_text(TypeExpr.named("DWORD")) == "uint32_t" == canon.expr_text(U32)
    assert canon.expr_text(TypeExpr.named("ULONG")) == "uint32_t"  # a typedef of a typedef
    assert canon.expr_text(TypeExpr.named("HANDLE")) == "void*" == canon.expr_text(TypeExpr.pointer(VOID))
    assert canon.expr_text(TypeExpr.named("FOO")) == "_FOO" == canon.expr_text(TypeExpr.named("_FOO", "struct"))
    assert canon.expr_text(TypeExpr.named("PFOO")) == "_FOO*"
    assert canon.expr_text(TypeExpr.named("LoopA")) == "LoopA"  # cyclic chain: the name is all there is
    assert canon.expr_text(TypeExpr.named("Ghost")) == "Ghost"  # unknown
    assert canon.expr_text(TypeExpr.named("Deep")).startswith("Deep*")  # a self-referencing typedef terminates
    assert canon.expr_text(TypeExpr.named("Color", "enum")) == "Color"
    assert canon.resolve_name("FOO") == "_FOO" and canon.resolve_name("Ghost") == "Ghost"
    assert TypeCanon().resolve_name("FOO") == "FOO"


def test_without_a_graph_names_compare_by_name():
    canon = TypeCanon()
    assert canon.expr_text(TypeExpr.named("FOO", "struct")) == "FOO"
    assert canon.expr_text(TypeExpr.named("DWORD")) == "uint32_t"  # the Windows spelling is known anyway
    assert canon.expr_text(TypeExpr.named("HANDLE")) == "HANDLE"


def test_composite_expressions():
    canon = TypeCanon(windows_graph())
    function = TypeExpr.function(TypeExpr.named("DWORD"), [TypeExpr.named("HANDLE"), U32])
    assert canon.expr_text(function) == "uint32_t(void*,uint32_t)"
    assert canon.expr_text(TypeExpr.pointer(function)) == "uint32_t(*)(void*,uint32_t)"
    assert canon.expr_text(TypeExpr.array(TypeExpr.named("FOO"), 3)) == "_FOO[0x3]"
    inline = TypeExpr.union([Field("a", 0, TypeExpr.named("DWORD")), Field("", 0, TypeExpr.named("FOO"), base=True)], 8)
    assert canon.expr_text(inline) == "union{0x0:uint32_t a;0x0:base _FOO;}"
    assert canon.expr_text(TypeExpr.leaf("", 0)) == "?"
    assert canon.expr_text(U32) is canon.expr_text(U32)  # cached
    with pytest.raises(ModelError):
        canon.expr_text("uint32_t")  # type: ignore[arg-type]
    with pytest.raises(ModelError):
        TypeCanon({})  # type: ignore[arg-type]


def test_member_type_keys():
    canon = TypeCanon(windows_graph())
    typed = Member(0, "f", "DWORD", 4, type_expr=TypeExpr.named("DWORD"))
    plain = m(0, "g", "uint32_t", 4)
    assert canon.type_key(typed) == canon.type_key(plain) == "uint32_t"
    assert shape_key(typed, canon) == shape_key(plain, canon)
    assert identity_key(typed, canon) != identity_key(plain, canon)  # the names differ
    bits = m(0, "b", "unsigned int", 1, bit_width=3)
    assert canon.type_key(bits) == "uint32_t"  # an int is 4 bytes unless the width says otherwise
    assert canon.type_key(m(0, "l", "long", 1, bit_width=3)) == "long"  # a long needs the width


def test_classify():
    canon = TypeCanon(windows_graph())
    a = Member(0, "a", "DWORD", 4, type_expr=TypeExpr.named("DWORD"))
    assert classify(a, m(0, "b", "uint32_t", 4), canon) == CONFLICT_NAME
    assert classify(a, m(0, "a", "float", 4), canon) == CONFLICT_TYPE
    assert classify(a, m(0, "a", "uint64_t", 8), canon) == CONFLICT_LAYOUT
    assert classify(a, m(0, "a", "uint32_t", 4, bit_width=2)) == CONFLICT_LAYOUT


def test_flat_key_expands_inline_structures():
    inline = StructDef("", 8, [m(0, "x", "int32_t", 4), m(4, "y", "int32_t", 4)])
    nested = [Member(8, "pos", "struct { ... }", 8, nested=inline)]
    flat = [m(8, "x", "int32_t", 4), m(12, "y", "int32_t", 4)]
    assert flat_key(nested) == flat_key(flat)
    union = StructDef("", 8, [m(0, "x", "int64_t", 8)], True)
    assert flat_key([Member(8, "u", "union { ... }", 8, nested=union)]) != flat_key([m(8, "x", "int64_t", 8)])
    flexible = StructDef("", 4, [m(0, "n", "int32_t", 4), m(4, "items", "char[0x0]", 0)])
    assert flat_key([Member(0, "h", "struct { ... }", 4, nested=flexible)]) != flat_key([m(0, "n", "int32_t", 4)])


def test_aliases_rename_bases_and_inline_members():
    inner = StructDef("", 8, [m(0, "p", "struct_2*", 8)])
    struct = StructDef("struct_2", 16, [Member(0, "u", "struct { struct_2* p; }", 8, nested=inner),
                                        m(8, "x", "int64_t", 8)], bases=(BaseRef("struct_9", 8, 8),))
    renamed = alias_struct(struct, {"struct_2": "Node", "struct_9": "Base"})
    assert renamed.bases == (BaseRef("Base", 8, 8),)
    assert renamed.members[0].nested.members[0].type_str == "Node*"
    assert alias_struct(struct, {"Other": "X"}) is struct
    assert alias_member(struct.members[1], {}) is struct.members[1]
    assert nested_key(None) is None
    assert nested_key(StructDef("", 8, [], bases=(BaseRef("B", 0, 8),)))[3] == (("B", 0, 8),)


# ------------------------------------------------- hostile typedef graphs


def _function_pointer(params: list, ret: TypeExpr = VOID) -> TypeExpr:
    return TypeExpr.pointer(TypeExpr.function(ret, params))


def fan_graph(width: int, depth: int) -> TypeGraph:
    """``T0`` .. ``T<depth>``: ``T<i>`` is a function pointer taking ``width`` ``T<i+1>``; the last is ``int32_t*``."""
    types = [
        NamedType(f"T{i}", "typedef", _function_pointer([TypeExpr.named(f"T{i + 1}")] * width), 8)
        for i in range(depth)
    ]
    types.append(NamedType(f"T{depth}", "typedef", TypeExpr.pointer(TypeExpr.leaf("int32_t", 4)), 8))
    return TypeGraph(types)


def cyclic_graph(count: int) -> TypeGraph:
    """``S0`` .. ``S<count-1>``: function pointers that each take all of them."""
    params = [TypeExpr.named(f"S{j}") for j in range(count)]
    return TypeGraph([NamedType(f"S{i}", "typedef", _function_pointer(params), 8) for i in range(count)])


def nested_chain(count: int, levels: int) -> TypeGraph:
    """``N0`` .. ``N<count>``: ``N<i>`` is ``N<i+1>`` behind ``levels`` pointers; the last is ``int``."""
    types = []
    for i in range(count):
        expr = TypeExpr.named(f"N{i + 1}")
        for _ in range(levels):
            expr = TypeExpr.pointer(expr)
        types.append(NamedType(f"N{i}", "typedef", expr, 8))
    types.append(NamedType(f"N{count}", "typedef", TypeExpr.leaf("int", 4), 4))
    return TypeGraph(types)


class _Work:
    """Counts the rendering steps of :class:`TypeCanon` and their deepest nesting.

    A step past ``budget`` fails the test at once, so an expansion that is no longer
    bounded fails quickly instead of running for hours.
    """

    def __init__(self, monkeypatch: pytest.MonkeyPatch, budget: int) -> None:
        self.calls = 0
        self.nesting = 0
        self.deepest = 0
        self.budget = budget
        original = TypeCanon._render

        def counted(canon: TypeCanon, *args: object) -> str:
            self.calls += 1
            assert self.calls <= self.budget, "the canonical text is computed with unbounded work"
            self.nesting += 1
            self.deepest = max(self.deepest, self.nesting)
            try:
                return original(canon, *args)
            finally:
                self.nesting -= 1

        monkeypatch.setattr(TypeCanon, "_render", counted)

    def reset(self, budget: int) -> None:
        self.calls = 0
        self.budget = budget


def _expansion_budget(graph: TypeGraph, queries: list) -> int:
    """Rendering steps when every query and every typedef body is rendered at most once."""
    return sum(named.definition.nodes for named in graph) + sum(query.nodes for query in queries)


@pytest.mark.parametrize("width, depth", [(16, 7), (16, 4), (2, 32), (2, 18)])
def test_a_typedef_fan_out_is_expanded_once_per_typedef(monkeypatch, width, depth):
    graph = fan_graph(width, depth)
    # One step for the query, then per typedef one for its pointer, its return type and each parameter.
    single = 1 + depth * (width + 2) + 2
    work = _Work(monkeypatch, budget=2 * single)
    tracemalloc.start()
    try:
        started = time.process_time()
        canon = TypeCanon(graph)
        text = canon.expr_text(TypeExpr.named("T0"))
        elapsed = time.process_time() - started
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert work.calls <= single  # the unbounded expansion of 16 x 7 took 16 ** 7 steps
    assert isinstance(text, str) and 0 < len(text) <= MAX_CANON_TEXT
    assert peak < 8 << 20  # the unbounded expansion of 16 x 7 needed tens of GiB
    if os.environ.get("STRUCT_MERGE_PERF") == "1":  # CPU-time benchmark: opt-in
        assert elapsed < 30  # only an algorithmic regression comes near it
    a = StructDef("A", 8, [Member(0, "callback", "T0", 8, type_expr=TypeExpr.named("T0"))])
    b = StructDef("B", 16, [Member(0, "callback", "T0", 8, type_expr=TypeExpr.named("T0")), m(8, "x", "int64_t", 8)])
    assert identity_key(a.members[0], canon) == identity_key(b.members[0], canon)
    assert canon.expr_text(TypeExpr.named("T0")) is text  # cached
    assert TypeCanon(graph).expr_text(TypeExpr.named("T0")) == text  # deterministic


def test_an_expansion_over_the_limit_is_compared_by_the_typedef_name(monkeypatch):
    graph = fan_graph(16, 7)
    _Work(monkeypatch, budget=2 * _expansion_budget(graph, [TypeExpr.named(f"T{i}") for i in range(8)]))
    canon = TypeCanon(graph)
    # T6 and T5 fit; T4 would be 16 times T5 (about 40,000 characters), so it stays T4.
    t6 = "void(*)(" + ",".join(["int32_t*"] * 16) + ")"
    t5 = "void(*)(" + ",".join([t6] * 16) + ")"
    assert canon.expr_text(TypeExpr.named("T6")) == t6
    assert canon.expr_text(TypeExpr.named("T5")) == t5
    assert canon.expr_text(TypeExpr.named("T4")) == "T4"
    assert canon.expr_text(TypeExpr.named("T3")) == "void(*)(" + ",".join(["T4"] * 16) + ")"
    assert canon.expr_text(TypeExpr.named("T0")) == "T0"
    # Another typedef with the same oversized definition does not compare equal to it.
    twin = TypeGraph(list(graph) + [NamedType("U4", "typedef", graph.get("T4").definition, 8)])
    other = TypeCanon(twin)
    assert other.expr_text(TypeExpr.named("U4")) == "U4" != other.expr_text(TypeExpr.named("T4"))


def test_a_typedef_at_the_limit_keeps_its_expansion():
    longest = "x" * MAX_TYPE_TEXT_LENGTH
    graph = TypeGraph([
        NamedType("WIDE", "typedef", TypeExpr.leaf(longest), 0),
        NamedType("PAIR", "typedef", TypeExpr.function(VOID, [TypeExpr.named("WIDE")] * 2), 0),
    ])
    canon = TypeCanon(graph)
    assert MAX_CANON_TEXT >= MAX_TYPE_TEXT_LENGTH  # a member's own type text always fits
    assert canon.expr_text(TypeExpr.named("WIDE")) == longest
    assert canon.expr_text(TypeExpr.named("PAIR")) == "PAIR"


def test_a_cyclic_typedef_family_is_bounded(monkeypatch):
    count = 12
    # Per query one step; per typedef (each expanded once) one for its pointer, its return type and each parameter.
    single = count + count * (count + 2)
    work = _Work(monkeypatch, budget=2 * single)
    started = time.process_time()
    canon = TypeCanon(cyclic_graph(count))
    texts = [canon.expr_text(TypeExpr.named(f"S{i}")) for i in range(count)]
    elapsed = time.process_time() - started
    if os.environ.get("STRUCT_MERGE_PERF") == "1":  # CPU-time benchmark: opt-in
        assert elapsed < 30  # the unbounded expansion grew factorially
    assert work.calls <= single
    assert all(isinstance(text, str) and 0 < len(text) <= MAX_CANON_TEXT for text in texts)
    again = TypeCanon(cyclic_graph(count))
    assert [again.expr_text(TypeExpr.named(f"S{i}")) for i in range(count)] == texts


@pytest.mark.parametrize("count, levels", [(32, 63), (32, 30), (40, 63), (3, 63)])
def test_deeply_nested_typedef_chains_do_not_exhaust_the_stack(monkeypatch, count, levels):
    work = _Work(monkeypatch, budget=4 * (count + 1) * (levels + 2))
    canon = TypeCanon(nested_chain(count, levels))
    text = canon.expr_text(TypeExpr.named("N0"))  # the unbounded expansion raised RecursionError here
    assert isinstance(text, str) and 0 < len(text) <= MAX_CANON_TEXT
    assert work.deepest <= 192  # rendering levels, typedef expansions included
    for i in range(count + 1):
        assert isinstance(canon.expr_text(TypeExpr.named(f"N{i}")), str)
    assert work.deepest <= 192


def test_short_chains_keep_their_full_expansion():
    graph = nested_chain(2, 63)
    stars = "*" * 63
    assert TypeCanon(graph).expr_text(TypeExpr.named("N0")) == "int32_t" + stars + stars
    assert TypeCanon(graph).expr_text(TypeExpr.named("N1")) == "int32_t" + stars


def test_a_small_typedef_dag_keeps_its_exact_text():
    graph = fan_graph(2, 3)
    t2 = "void(*)(int32_t*,int32_t*)"
    t1 = f"void(*)({t2},{t2})"
    t0 = f"void(*)({t1},{t1})"
    canon = TypeCanon(graph)
    assert canon.expr_text(TypeExpr.named("T0")) == t0
    assert canon.expr_text(TypeExpr.named("T1")) == t1  # remembered while T0 was expanded
    fresh = TypeCanon(graph)
    assert fresh.expr_text(TypeExpr.named("T1")) == t1 and fresh.expr_text(TypeExpr.named("T0")) == t0
    member = Member(0, "f", "T1*", 8, type_expr=TypeExpr.pointer(TypeExpr.named("T1")))
    assert canon.type_key(member) == t1 + "*"


def _big_function(count: int) -> TypeExpr:
    return TypeExpr.function(VOID, [TypeExpr.named("BIG")] * count)


def test_an_expression_over_the_limit_gets_an_opaque_key():
    graph = TypeGraph([NamedType("BIG", "typedef", TypeExpr.leaf("b" * 1000), 0)])
    canon = TypeCanon(graph)
    key = canon.expr_text(_big_function(2000))
    assert key.startswith("\x00") and len(key) < 100
    assert canon.expr_text(_big_function(2000)) is key  # an equal expression: the cached key
    assert TypeCanon(graph).expr_text(_big_function(2000)) == key  # the same key whatever the order
    assert canon.expr_text(_big_function(1999)) != key  # a different expression: a different key
    assert canon.expr_text(TypeExpr.pointer(_big_function(2000))) not in (key, canon.expr_text(_big_function(1999)))
    assert canon.expr_text(_big_function(3)) == "void(" + ",".join(["b" * 1000] * 3) + ")"
    # No canonical text can equal a key: names and type texts never contain a NUL character.
    for build in (TypeExpr.leaf, TypeExpr.named, lambda text: Member(0, "f", text, 8)):
        with pytest.raises(ModelError):
            build(key)
    a = Member(0, "f", "void (*)(...)", 8, type_expr=TypeExpr.pointer(_big_function(2000)))
    b = Member(0, "g", "void (*)(...)", 8, type_expr=TypeExpr.pointer(_big_function(2000)))
    c = Member(0, "f", "void (*)(...)", 8, type_expr=TypeExpr.pointer(_big_function(1999)))
    assert shape_key(a, canon) == shape_key(b, canon) != shape_key(c, canon)
    assert classify(a, c, canon) == CONFLICT_TYPE


def test_inline_structures_over_the_limit_get_an_opaque_key():
    fields = [Field(f"f{i}", 4 * i, TypeExpr.leaf("int32_t", 4)) for i in range(2000)]
    canon = TypeCanon()
    key = canon.expr_text(TypeExpr.struct(fields, 8000))
    assert key.startswith("\x00struct:")
    renamed = TypeExpr.struct(fields[:-1] + [Field("last", 4 * 1999, TypeExpr.leaf("int32_t", 4))], 8000)
    assert canon.expr_text(renamed) != key
    assert canon.expr_text(TypeExpr.struct(fields[:3], 12)) == "struct{0x0:int32_t f0;0x4:int32_t f1;0x8:int32_t f2;}"


def test_duplicate_scan_over_a_hostile_typedef_graph_finishes_and_can_be_cancelled(monkeypatch):
    graph = fan_graph(16, 7)
    callback = Member(0, "callback", "T0", 8, type_expr=TypeExpr.named("T0"))
    structs = [StructDef("A", 16, [callback, m(8, "x", "int64_t", 8)]),
               StructDef("B", 16, [callback, m(8, "x", "int64_t", 8)])]
    work = _Work(monkeypatch, budget=10_000)
    scan = scan_duplicates(structs, canon=TypeCanon(graph))
    assert [(group.names, group.kind) for group in scan.groups] == [(["A", "B"], GROUP_IDENTICAL)]
    assert work.calls < 1000
    polls = []

    def cancelled() -> bool:
        polls.append(True)
        return True

    with pytest.raises(Cancelled):
        scan_duplicates(structs, canon=TypeCanon(graph), cancelled=cancelled)
    assert polls


# ------------------------------------------------------- seeded fuzzing

LEAVES = ("int32_t", "unsigned int", "char", "void", "DWORD", "const char", "long", "struct tag", "")


def _random_target(rng: random.Random, names: list, index: int, mode: str) -> TypeExpr:
    """A random typedef body; ``mode``: ``dag`` (only later names), ``chain`` (always the next one) or ``cyclic``."""
    if mode == "cyclic":
        pool = names
    elif mode == "chain" and index + 1 < len(names):
        pool = [names[index + 1]]
    else:
        pool = names[index + 1:]
    roll = rng.random()
    if (roll < 0.25 and mode != "chain") or not pool:
        return TypeExpr.leaf(rng.choice(LEAVES), rng.choice((0, 1, 2, 4, 8)))
    if roll < 0.35 and mode != "chain":
        return TypeExpr.named(rng.choice(("Ghost", "Rec", "Alias")))
    if roll < 0.65:
        return TypeExpr.named(rng.choice(pool))
    params = [TypeExpr.named(rng.choice(pool)) for _ in range(rng.randrange(0, 17))]
    ret = TypeExpr.named(rng.choice(pool)) if rng.random() < 0.3 or not params else VOID
    function = TypeExpr.function(ret, params)
    if rng.random() < 0.2:
        fields = [Field(f"m{k}", 8 * k, TypeExpr.pointer(function)) for k in range(rng.randrange(1, 4))]
        return TypeExpr.struct(fields, 8 * len(fields))
    return TypeExpr.pointer(function)


def _random_definition(rng: random.Random, names: list, index: int, mode: str) -> TypeExpr:
    expr = _random_target(rng, names, index, mode)
    roll = rng.random()
    if roll < 0.5:
        levels = 0
    elif roll < 0.9:
        levels = rng.randrange(1, 4)
    else:
        levels = rng.randrange(4, 64 - expr.depth)  # pointer nests up to the 64-level limit of an expression
    for _ in range(levels):
        expr = TypeExpr.pointer(expr) if rng.random() < 0.8 else TypeExpr.array(expr, rng.randrange(0, 5))
    return expr


def random_typedef_graph(rng: random.Random, count: int, mode: str) -> TypeGraph:
    names = [f"t{i}" for i in range(count)]
    node = TypeExpr.struct([Field("next", 0, TypeExpr.pointer(TypeExpr.named("Rec")))], 8)
    types = [NamedType("Rec", "struct", node, 8), NamedType("Alias", "typedef", TypeExpr.named(names[0]), 0)]
    types += [NamedType(name, "typedef", _random_definition(rng, names, i, mode), 0) for i, name in enumerate(names)]
    return TypeGraph(types)


def _queries(rng: random.Random, graph: TypeGraph) -> list:
    names = graph.names()
    queries = [TypeExpr.named(rng.choice(names)) for _ in range(4)]
    queries.append(TypeExpr.function(VOID, [TypeExpr.named(rng.choice(names)) for _ in range(rng.randrange(0, 12))]))
    queries.append(TypeExpr.array(TypeExpr.named(rng.choice(names)), 2))
    return queries


def test_fuzz_canonical_texts_of_random_typedef_graphs(monkeypatch):
    rng = random.Random(42)
    work = _Work(monkeypatch, budget=0)
    for _ in range(2000):
        mode = rng.choice(("dag", "chain", "cyclic"))
        count = rng.randrange(1, 9) if rng.random() < 0.8 else rng.randrange(9, 41)
        graph = random_typedef_graph(rng, count, mode)
        queries = _queries(rng, graph)
        work.reset(_expansion_budget(graph, queries))  # every typedef is expanded at most once
        canon = TypeCanon(graph)
        texts = []
        for query in queries:
            try:
                text = canon.expr_text(query)
            except StructMergeError:  # pragma: no cover - the core's own errors are allowed, nothing else
                text = None
            assert text is None or (isinstance(text, str) and 0 < len(text) <= MAX_CANON_TEXT)
            texts.append(text)
        assert work.deepest <= 192
        work.reset(_expansion_budget(graph, queries))
        fresh = TypeCanon(graph)
        assert [fresh.expr_text(query) for query in queries] == texts  # same graph and order: same answers


def _reference_text(graph: TypeGraph, expr: TypeExpr) -> str:
    """The text the unbounded expansion produced (exponential: small graphs only), not normalized."""

    def render(node: TypeExpr, typedefs: tuple) -> str:
        if node.kind == "named":
            resolved = graph.resolve(node.name)
            if resolved is None:
                return node.name
            named = graph.get(resolved)
            if named.kind == "typedef" and named.definition.kind != "named":
                if resolved in typedefs or len(typedefs) >= 32:
                    return resolved
                return render(named.definition, typedefs + (resolved,))
            return resolved
        if node.kind == "leaf":
            return normalize_type_text(node.name, node.width) or "?"
        if node.kind == "pointer":
            if node.target.kind == "function":
                params = ",".join(render(param, typedefs) for param in node.target.params)
                return f"{render(node.target.target, typedefs)}(*)({params})"
            return f"{render(node.target, typedefs)}*"
        if node.kind == "array":
            return f"{render(node.target, typedefs)}[{node.count:#x}]"
        if node.kind == "function":
            params = ",".join(render(param, typedefs) for param in node.params)
            return f"{render(node.target, typedefs)}({params})"
        parts = []
        for item in node.fields:
            prefix = "base " if item.base else ""
            name = f" {item.name}" if item.name else ""
            parts.append(f"{item.offset:#x}:{prefix}{render(item.type, typedefs)}{name};")
        return f"{node.kind}{{{''.join(parts)}}}"

    return render(expr, ())


def test_fuzz_small_acyclic_graphs_match_the_unbounded_expansion():
    """Below the limits, remembering typedef texts changes nothing, whatever the query order."""
    rng = random.Random(42)
    compared = 0
    for _ in range(2000):
        names = [f"t{i}" for i in range(rng.randrange(1, 7))]
        types = []
        for i, name in enumerate(names):
            later = names[i + 1:]
            roll = rng.random()
            if later and roll < 0.5:
                params = [TypeExpr.named(rng.choice(later)) for _ in range(rng.randrange(0, 4))]
                definition = _function_pointer(params, TypeExpr.named(rng.choice(later)) if roll < 0.1 else VOID)
            elif later and roll < 0.7:
                definition = TypeExpr.array(TypeExpr.pointer(TypeExpr.named(rng.choice(later))), rng.randrange(1, 4))
            elif later and roll < 0.8:
                definition = TypeExpr.struct([Field("a", 0, TypeExpr.named(rng.choice(later))),
                                              Field("", 8, TypeExpr.named(rng.choice(later)), base=True)], 16)
            else:
                definition = TypeExpr.leaf(rng.choice(LEAVES), rng.choice((0, 4)))
            types.append(NamedType(name, "typedef", definition, 0))
        graph = TypeGraph(types)
        canon = TypeCanon(graph)
        for name in rng.sample(names, len(names)):
            raw = _reference_text(graph, TypeExpr.named(name))
            assert len(raw) <= MAX_CANON_TEXT  # these graphs stay below the limit
            assert canon.expr_text(TypeExpr.named(name)) == normalize_type_text(raw)
            compared += 1
    assert compared > 4000
