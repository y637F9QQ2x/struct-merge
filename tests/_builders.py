"""Shared builders for the tests: core models, random structures and fake views."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, Optional

import binaryninja as bn

from struct_merge.core.models import Member, StructDef
from struct_merge.core.typeexpr import TypeExpr

INT8 = bn.Type.int(1, False, "uint8_t")
INT16 = bn.Type.int(2)
INT32 = bn.Type.int(4)
UINT32 = bn.Type.int(4, False)
INT64 = bn.Type.int(8)
FLOAT = bn.Type.float(4)
VOID = bn.Type.void()


def m(offset: int, name: str, type_str: str, size: int, padding: bool = False, **kwargs: Any) -> Member:
    return Member(offset, name, type_str, size, padding, **kwargs)


def s(name: str, size: int, *members: Member, union: bool = False) -> StructDef:
    return StructDef(name, size, list(members), union)


# ------------------------------------------------------------------ random

REAL_NAMES = ["count", "flags", "next", "prev", "data", "size", "buffer", "id", "kind", "value", "ptr", "length"]
TYPES = [
    ("int32_t", 4),
    ("uint32_t", 4),
    ("int16_t", 2),
    ("uint8_t", 1),
    ("int64_t", 8),
    ("void*", 8),
    ("char*", 8),
    ("float", 4),
    ("double", 8),
    ("uint8_t[0x3]", 3),
    ("int32_t[0x4]", 16),
]


def random_name(rng: random.Random, offset: int) -> str:
    roll = rng.random()
    if roll < 0.4:
        return f"field_{offset:x}"
    if roll < 0.45:
        return ""
    return rng.choice(REAL_NAMES)


def random_member(rng: random.Random, offset: int, self_names: list, depth: int = 0) -> Member:
    roll = rng.random()
    if roll < 0.08:
        return Member(offset, rng.choice(["_pad", "padding", "__pad_3"]), "uint8_t[0x4]", 4, True)
    if roll < 0.12:
        return Member(offset, rng.choice(["tail", "items", "field_" + format(offset, "x")]), "char[0x0]", 0)
    if roll < 0.18:
        width = rng.choice([1, 2, 4])
        position = rng.randrange(0, 8)
        bits = rng.randrange(1, 8 * width - position + 1)
        return Member(offset, rng.choice(["mode", "bit", "field_" + format(offset, "x")]), "uint8_t" if width == 1 else f"uint{width * 8}_t", width, False, position, bits)
    if roll < 0.24 and self_names:
        target = rng.choice(self_names)
        return Member(
            offset,
            rng.choice(["next", "link", f"field_{offset:x}"]),
            f"struct {target}*",
            8,
            type_expr=TypeExpr.pointer(TypeExpr.named(target, "struct")),
        )
    if roll < 0.28 and depth < 2:
        inner = random_struct(rng, "", rng.randrange(1, 4), self_names, depth + 1, max_size=16)
        return Member(offset, rng.choice(["u", "inner", ""]), "struct { ... }", inner.size, nested=inner)
    type_str, size = rng.choice(TYPES)
    return Member(offset, random_name(rng, offset), type_str, size)


def random_struct(
    rng: random.Random,
    name: str,
    count: Optional[int] = None,
    self_names: Optional[list] = None,
    depth: int = 0,
    max_size: int = 64,
) -> StructDef:
    count = rng.randrange(0, 8) if count is None else count
    names = self_names if self_names is not None else [name]
    members = []
    for _ in range(count):
        offset = rng.randrange(0, max_size)
        if rng.random() < 0.5:
            offset -= offset % 4
        members.append(random_member(rng, offset, names, depth))
    size = max([0] + [mm.end for mm in members])
    if rng.random() < 0.5:
        size += rng.randrange(0, 16)
    return StructDef(name, size, members, False)


# ------------------------------------------------------------------- views


def new_view() -> bn.FakeBinaryView:
    return bn.FakeBinaryView(b"\x00" * 0x100, start=0x400000)


def build_struct(members: list, *, width: Optional[int] = None, variant: Any = None) -> bn.StructureType:
    """``members``: ``(type, name, offset)`` tuples or ``StructureMember`` objects."""
    built = []
    for item in members:
        if isinstance(item, bn.StructureMember):
            built.append(item)
        else:
            member_type, member_name, offset = item
            built.append(bn.StructureMember(member_type, member_name, offset))
    builder = bn.StructureBuilder.create(
        built, type=variant if variant is not None else bn.StructureVariant.StructStructureType, width=width
    )
    if width is not None:
        builder.width = width
    return builder.immutable_copy()


def add_struct(view: bn.FakeBinaryView, name: Any, members: Any, *, width: Optional[int] = None,
               variant: Any = None, user: bool = True) -> bn.NamedTypeReferenceType:
    """Define a structure; ``members`` may be a callable that receives a reference to the
    structure itself (for self-referencing members)."""
    if callable(members):
        view.add_type(name, bn.StructureType([], 0), user=user)  # reserve the name and its id
        members = members(bn.Type.named_type_from_registered_type(view, name))
    type_id = view.get_type_id(name) or None
    return view.add_type(name, build_struct(members, width=width, variant=variant), user=user, type_id=type_id)


def ptr(target: Any) -> bn.PointerType:
    return bn.Type.pointer_of_width(8, target)


@dataclass
class Sample:
    """A view with duplicate structures and every kind of place that refers to them."""

    view: bn.FakeBinaryView
    refs: dict
    make: bn.FakeFunction
    use: bn.FakeFunction


def sample_view() -> Sample:
    """``Node`` (kept), ``struct_2`` (user type) and ``struct_7`` (auto type) are duplicates.

    Places that refer to ``struct_2``/``struct_7``: members of ``Holder`` (pointer,
    array by value, function pointer, inline union), the typedefs ``PS`` and ``VS``,
    data variables, ``make``'s return type, ``use``'s parameter and local variables.
    """
    view = new_view()
    node = add_struct(view, "Node", lambda me: [(INT32, "count", 0), (ptr(me), "next", 8)], width=16)
    struct_2 = add_struct(
        view, "struct_2", lambda me: [(INT32, "field_0", 0), (ptr(me), "field_8", 8), (INT64, "field_10", 16)], width=24
    )
    struct_7 = add_struct(
        view, "struct_7", lambda me: [(INT32, "count", 0), (ptr(me), "next", 8)], width=16, user=False
    )
    ps = view.add_type("PS", ptr(struct_2))
    view.add_type("VS", struct_2)
    inline_union = build_struct([(ptr(struct_7), "p7", 0), (INT64, "raw", 0)], variant=bn.StructureVariant.UnionStructureType)
    add_struct(
        view,
        "Holder",
        [
            (ptr(struct_2), "p", 0),
            (bn.Type.array(struct_2, 2), "arr", 8),
            (ptr(bn.Type.function(VOID, [("item", ptr(struct_2))])), "cb", 56),
            (ps, "t", 64),
            (INT32, "plain", 72),
            (inline_union, "u", 80),
        ],
        width=88,
    )
    view.add_type("Color", bn.EnumerationType(["RED", "GREEN"], 4))
    view.add_type("Unrelated", build_struct([(INT32, "x", 0)]))
    view.define_user_data_var(0x400010, struct_2, "g_node")
    view.define_user_data_var(0x400100, INT32)
    view.define_user_data_var(0x400200, ptr(struct_7))
    make = view.add_function(0x401000, "make", bn.Type.function(ptr(struct_2), [("size", INT32)]))
    use = view.add_function(
        0x402000, "use", bn.Type.function(VOID, [("pp", ptr(ptr(struct_2))), ("n", ptr(node))])
    )
    use.add_variable("local1", ptr(struct_2))
    use.add_variable("i", INT32)
    use.add_variable("local2", struct_7)
    use.add_variable("untyped", None)
    return Sample(view, {"Node": node, "struct_2": struct_2, "struct_7": struct_7}, make, use)
