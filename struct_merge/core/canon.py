"""Canonical forms used to decide whether two members describe the same thing.

When structures are compared or merged, references to the structures themselves
are equivalent: ``struct_1 { struct_1* next; }`` and ``struct_2 { struct_2* next; }``
describe the same list node. :func:`alias_member` rewrites such references to one
name before members are compared.

Types are compared by a canonical text (:class:`TypeCanon`), not by how the
analysis tool happens to print them: typedef chains are followed (``DWORD`` and
``uint32_t``, ``HANDLE`` and ``void*``), the ``struct``/``union``/``class``/``enum``
keywords and cv-qualifiers are ignored, and the C spellings of the integer types
(``unsigned int``, ``__int32``, ``DWORD``) are written as ``uint32_t``-style names.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import replace
from types import MappingProxyType
from typing import Iterable, Iterator, Mapping, Optional

from .errors import ModelError
from .limits import MAX_CANON_TEXT
from .models import CONFLICT_LAYOUT, CONFLICT_NAME, CONFLICT_TYPE, BaseRef, Member, StructDef
from .naming import replace_type_names
from .typeexpr import (
    KIND_ARRAY,
    KIND_FUNCTION,
    KIND_LEAF,
    KIND_NAMED,
    KIND_POINTER,
    TypeExpr,
    substitute,
)
from .typegraph import TypeGraph

__all__ = [
    "TypeCanon",
    "alias_member",
    "alias_struct",
    "classify",
    "flat_key",
    "flat_members",
    "identity_key",
    "layout_key",
    "nested_key",
    "normalize_type_text",
    "shape_key",
]

_TAG_WORDS = re.compile(r"\b(?:struct|union|class|enum)\s+")
_CV_WORDS = re.compile(r"\b(?:const|volatile|__unaligned|__restrict|restrict|__ptr32|__ptr64)\b")
_PUNCTUATION_SPACE = re.compile(r"\s*([*&\[\](),:<>])\s*")
_FIXED_INT = re.compile(r"(u?)int(8|16|32|64)_t")
_MS_INT = re.compile(r"(unsigned\s+|signed\s+)?__int(8|16|32|64)")
_WINDOWS_INTS = MappingProxyType({"BYTE": "uint8_t", "WORD": "uint16_t", "DWORD": "uint32_t", "QWORD": "uint64_t"})
_C_INT_WORDS = frozenset({"signed", "unsigned", "char", "short", "int", "long"})
_C_INT_SHAPES = MappingProxyType({
    (): 4,  # "signed" / "unsigned" alone
    ("int",): 4,
    ("short",): 2,
    ("short", "int"): 2,
    ("long",): 0,  # 4 or 8 bytes depending on the platform: needs the width
    ("long", "int"): 0,
    ("long", "long"): 8,
    ("long", "long", "int"): 8,
})
_MAX_TYPEDEF_CHAIN = 32
_MAX_RENDER_DEPTH = 192
"""Type expression levels, typedef expansions included, that one canonical text descends.

A level costs at most two Python frames, so rendering stays far below the
interpreter's recursion limit however deeply hostile typedefs nest."""


class _Overflow(ModelError):
    """A canonical text grew past its limit; :class:`TypeCanon` handles it and never lets it escape."""


def _opaque_key(expr: TypeExpr) -> str:
    """The key that stands for ``expr`` when its canonical text would exceed :data:`.limits.MAX_CANON_TEXT`.

    The key is a digest of the whole tree (every field that takes part in
    ``TypeExpr`` equality), so equal expressions get equal keys and different
    ones different keys, whatever order they are met in. It starts with a NUL
    character, which no name or type text may contain, so no canonical text
    can equal it.
    """
    digest = hashlib.sha256()
    stack = [expr]
    while stack:
        node = stack.pop()
        fields = tuple((item.name, item.offset, item.display, item.base) for item in node.fields)
        head = (node.kind, node.name, node.width, node.count, node.tag, node.target is not None,
                len(node.params), fields)
        digest.update(repr(head).encode("utf-8", "backslashreplace") + b"\n")
        stack.extend(reversed(node.children()))
    return f"\x00{expr.kind}:{digest.hexdigest()}"


def _int_name(text: str, width: int) -> Optional[str]:
    """``intN_t``/``uintN_t`` for a C integer spelling, or None when ``text`` is something else."""
    fixed = _FIXED_INT.fullmatch(text)
    if fixed:
        return text
    if text in _WINDOWS_INTS:
        return _WINDOWS_INTS[text]
    microsoft = _MS_INT.fullmatch(text)
    if microsoft:
        sign = "u" if (microsoft.group(1) or "").strip() == "unsigned" else ""
        return f"{sign}int{microsoft.group(2)}_t"
    words = text.split()
    if not words or not set(words) <= _C_INT_WORDS:
        return None
    sign = "u" if "unsigned" in words else ""
    rest = tuple(word for word in words if word not in ("signed", "unsigned"))
    if rest == ("char",):
        if len(words) == 1:
            return None  # plain char: its own type (text), signedness depends on the platform
        return f"{sign}int8_t"
    if rest not in _C_INT_SHAPES or len(words) - len(rest) > 1:
        return None
    expected = _C_INT_SHAPES[rest]
    size = width if width in (1, 2, 4, 8) else expected
    if not size or (expected and width and width != expected and rest != ("int",) and rest != ()):
        return None
    return f"{sign}int{8 * size}_t"


def normalize_type_text(text: str, width: int = 0) -> str:
    """``text`` without tag keywords, cv-qualifiers and optional spaces; integer spellings unified.

    ``width`` (bytes, 0 when unknown) decides the size of ``long`` and ``int``.
    """
    if not isinstance(text, str):
        raise ModelError(f"type text must be a string, not {type(text).__name__}")
    result = _TAG_WORDS.sub("", text)
    result = _CV_WORDS.sub(" ", result)
    result = " ".join(result.split())
    result = _PUNCTUATION_SPACE.sub(r"\1", result)
    return _int_name(result, width) or result


class TypeCanon:
    """Canonical type texts, optionally resolving typedefs through a :class:`TypeGraph`.

    Without a graph, named types compare by name (tags ignored). With a graph, a
    typedef is replaced by what it finally names, so ``DWORD`` (``typedef uint32_t
    DWORD``) equals ``uint32_t`` and ``FOO`` (``typedef struct _FOO FOO``) equals
    ``_FOO``. Results are cached per instance.

    The work is linear in the size of the graph, also for hostile graphs: every
    typedef is expanded at most once per instance (its text is remembered), no
    canonical text exceeds :data:`.limits.MAX_CANON_TEXT` characters (a longer
    typedef expansion is represented by the typedef's name, a longer expression
    by an opaque key that only an equal expression shares) and expansion stops 192
    type expression levels down. Only a typedef graph with cycles, a chain of
    more than 32 typedefs or nesting deeper than 192 levels can make the text
    of a typedef depend on where its expansion was first reached.
    """

    def __init__(self, graph: Optional[TypeGraph] = None) -> None:
        if graph is not None and not isinstance(graph, TypeGraph):
            raise ModelError(f"TypeCanon needs a TypeGraph, not {type(graph).__name__}")
        self._graph = graph
        self._cache: dict = {}
        self._typedefs: dict[str, str] = {}

    @property
    def graph(self) -> Optional[TypeGraph]:
        return self._graph

    def expr_text(self, expr: TypeExpr) -> str:
        """The canonical text of ``expr``."""
        if not isinstance(expr, TypeExpr):
            raise ModelError(f"expected a TypeExpr, not {type(expr).__name__}")
        cached = self._cache.get(expr)
        if cached is None:
            try:
                cached = normalize_type_text(self._render(expr, (), 0, MAX_CANON_TEXT))
            except _Overflow:
                cached = _opaque_key(expr)
            self._cache[expr] = cached
        return cached

    def type_key(self, member: Member) -> str:
        """The canonical text of ``member``'s type."""
        if member.type_expr is not None:
            return self.expr_text(member.type_expr)
        return normalize_type_text(member.type_str, 0 if member.is_bitfield else member.size)

    def resolve_name(self, name: str) -> str:
        """The aggregate (or other named type) that ``name`` finally names; ``name`` itself when unknown."""
        if self._graph is None:
            return name
        return self._graph.resolve(name) or name

    # Recursion is bounded by ``depth``: rendering descends at most _MAX_RENDER_DEPTH
    # type expression levels, typedef expansions included (a typedef whose expansion
    # would go deeper keeps its name), with one or two Python frames per level.
    # ``typedefs`` holds the typedefs being expanded (cycle check), ``depth`` the
    # levels above ``expr`` and ``limit`` the longest text the rendering may produce;
    # a longer one raises _Overflow as soon as it is detected.
    def _render(self, expr: TypeExpr, typedefs: tuple, depth: int, limit: int) -> str:
        kind = expr.kind
        level = depth + 1
        if kind == KIND_NAMED:
            return self._named(expr.name, typedefs, level)
        if kind == KIND_LEAF:
            return normalize_type_text(expr.name, expr.width) or "?"
        if kind == KIND_POINTER:
            assert expr.target is not None
            if expr.target.kind == KIND_FUNCTION:
                function = expr.target
                assert function.target is not None
                params = self._join(function.params, typedefs, level + 1, limit)
                text = f"{self._render(function.target, typedefs, level + 1, limit)}(*)({params})"
            else:
                text = f"{self._render(expr.target, typedefs, level, limit)}*"
        elif kind == KIND_ARRAY:
            assert expr.target is not None
            text = f"{self._render(expr.target, typedefs, level, limit)}[{expr.count:#x}]"
        elif kind == KIND_FUNCTION:
            assert expr.target is not None
            params = self._join(expr.params, typedefs, level, limit)
            text = f"{self._render(expr.target, typedefs, level, limit)}({params})"
        else:
            parts = []
            size = 0
            for item in expr.fields:
                prefix = "base " if item.base else ""
                name = f" {item.name}" if item.name else ""
                part = f"{item.offset:#x}:{prefix}{self._render(item.type, typedefs, level, limit)}{name};"
                size += len(part)
                if size > limit:
                    raise _Overflow("canonical type text too long")
                parts.append(part)
            text = f"{kind}{{{''.join(parts)}}}"
        if len(text) > limit:
            raise _Overflow("canonical type text too long")
        return text

    def _join(self, params: tuple, typedefs: tuple, depth: int, limit: int) -> str:
        """The rendered ``params`` separated by commas (raises _Overflow past ``limit``)."""
        pieces = []
        size = 0
        for param in params:
            piece = self._render(param, typedefs, depth, limit)
            size += len(piece) + 1
            if size > limit:
                raise _Overflow("canonical type text too long")
            pieces.append(piece)
        return ",".join(pieces)

    def _named(self, name: str, typedefs: tuple, level: int) -> str:
        graph = self._graph
        if graph is None:
            return name
        resolved = graph.resolve(name)
        if resolved is None:
            return name  # unknown, dangling or cyclic: the name is all there is
        named = graph.get(resolved)
        assert named is not None
        if named.kind != "typedef" or named.definition.kind == KIND_NAMED:
            return resolved
        known = self._typedefs.get(resolved)
        if known is not None:
            return known
        if (
            resolved in typedefs
            or len(typedefs) >= _MAX_TYPEDEF_CHAIN
            or level + named.definition.depth > _MAX_RENDER_DEPTH
        ):
            return resolved  # being expanded (a cycle), or too far down: keep the name
        try:
            text = self._render(named.definition, typedefs + (resolved,), level, MAX_CANON_TEXT)
        except _Overflow:
            text = resolved  # too long to compare by content: compare by name, like a structure
        self._typedefs[resolved] = text
        return text


def _canon(canon: Optional[TypeCanon]) -> TypeCanon:
    return canon if canon is not None else TypeCanon()


def alias_member(member: Member, aliases: Mapping[str, str], *, clip: bool = False) -> Member:
    """``member`` with type references renamed by ``aliases`` (inline types included).

    A type text that renaming makes too long raises :class:`.errors.ModelError`;
    ``clip`` cuts it instead (see :func:`.naming.replace_type_names`), for members
    that only serve as comparison keys.
    """
    if not aliases:
        return member
    type_str = replace_type_names(member.type_str, aliases, clip=clip)
    type_expr = substitute(member.type_expr, aliases) if member.type_expr is not None else None
    nested = alias_struct(member.nested, aliases, clip=clip) if member.nested is not None else None
    if type_str == member.type_str and type_expr is member.type_expr and nested is member.nested:
        return member
    return replace(member, type_str=type_str, type_expr=type_expr, nested=nested)


def alias_struct(struct: StructDef, aliases: Mapping[str, str], *, clip: bool = False) -> StructDef:
    """``struct`` with the type references of all members and bases renamed by ``aliases`` (``clip``: as
    :func:`alias_member`)."""
    members = [alias_member(member, aliases, clip=clip) for member in struct.members]
    bases = tuple(
        BaseRef(aliases.get(base.name, base.name), base.offset, base.width) if aliases.get(base.name) else base
        for base in struct.bases
    )
    if all(new is old for new, old in zip(members, struct.members)) and all(
        new is old for new, old in zip(bases, struct.bases)
    ):
        return struct
    return StructDef(struct.name, struct.size, members, struct.is_union, bases)


def nested_key(struct: Optional[StructDef], canon: Optional[TypeCanon] = None) -> Optional[tuple]:
    """A hashable canonical form of an inline structure (member names included)."""
    if struct is None:
        return None
    canon = _canon(canon)
    return (
        struct.size,
        struct.is_union,
        tuple(identity_key(member, canon) for member in struct.data_members),
        tuple((canon.resolve_name(base.name), base.offset, base.width) for base in struct.bases),
    )


def layout_key(member: Member) -> tuple:
    """Offset, size and bit field layout of a member."""
    return (member.offset, member.size, member.bit_position, member.bit_width)


def shape_key(member: Member, canon: Optional[TypeCanon] = None) -> tuple:
    """Layout and canonical type of a member, without its name."""
    canon = _canon(canon)
    return layout_key(member) + (canon.type_key(member), nested_key(member.nested, canon))


def identity_key(member: Member, canon: Optional[TypeCanon] = None) -> tuple:
    """Layout, canonical type and name of a member."""
    return shape_key(member, canon) + (member.name,)


def classify(a: Member, b: Member, canon: Optional[TypeCanon] = None) -> str:
    """``layout``, ``type`` or ``name``: how two members disagree (types compared canonically)."""
    if layout_key(a) != layout_key(b):
        return CONFLICT_LAYOUT
    if shape_key(a, canon) != shape_key(b, canon):
        return CONFLICT_TYPE
    return CONFLICT_NAME


def _flat(member: Member, base: int) -> Iterator[tuple]:
    nested = member.nested
    if nested is not None and not nested.is_union and not member.is_bitfield and not nested.bases:
        inner = nested.data_members
        if inner and not any(item.size == 0 for item in inner):
            for item in inner:
                yield from _flat(item, base + member.offset)
            return
    yield base + member.offset, member


def flat_members(members: Iterable[Member]) -> list:
    """``members`` with inline structures expanded into their members (offsets made absolute).

    The expansion is the one :func:`flat_key` compares; inline unions, bit field
    storage, structures with base structures or zero-size members stay as they are.
    """
    result = []
    for member in members:
        for offset, item in _flat(member, 0):
            result.append(item if item.offset == offset else replace(item, offset=offset))
    return result


def flat_key(members: Iterable[Member], canon: Optional[TypeCanon] = None) -> tuple:
    """Layout and canonical types of ``members`` with inline structures expanded into their members.

    ``struct { int32_t x; int32_t y; } pos`` at 8 and ``int32_t x`` at 8 plus
    ``int32_t y`` at 0xc have the same flat key. Inline unions are not expanded.
    Names are left out.
    """
    canon = _canon(canon)
    items = []
    for member in members:
        for offset, item in _flat(member, 0):
            items.append((offset,) + shape_key(item, canon)[1:])
    return tuple(sorted(items, key=repr))
