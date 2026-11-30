"""Structural description of types, as far as renaming and rewriting care.

A :class:`TypeExpr` is a tree. Named types (structures, unions, enumerations,
typedefs) appear in it only as ``named`` leaves that refer to the type by name, so
trees never contain cycles; cycles exist only between named types and are handled
by :mod:`.typegraph`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Optional

from .checks import check_bool, check_int, check_text
from .errors import ModelError
from .limits import (
    MAX_ARRAY_COUNT,
    MAX_EXPR_DEPTH,
    MAX_EXPR_NODES,
    MAX_MULTIPLICITY,
    MAX_NAME_LENGTH,
    MAX_STRUCT_SIZE,
    MAX_TYPE_TEXT_LENGTH,
)

__all__ = [
    "KIND_ARRAY",
    "KIND_FUNCTION",
    "KIND_LEAF",
    "KIND_NAMED",
    "KIND_POINTER",
    "KIND_STRUCT",
    "KIND_UNION",
    "Field",
    "Reference",
    "TypeExpr",
    "referenced_names",
    "references",
    "render",
    "substitute",
]

KIND_NAMED = "named"
KIND_POINTER = "pointer"
KIND_ARRAY = "array"
KIND_FUNCTION = "function"
KIND_STRUCT = "struct"
KIND_UNION = "union"
KIND_LEAF = "leaf"

KINDS = (KIND_NAMED, KIND_POINTER, KIND_ARRAY, KIND_FUNCTION, KIND_STRUCT, KIND_UNION, KIND_LEAF)
TAGS = ("", "struct", "union", "class", "enum")
_AGGREGATES = (KIND_STRUCT, KIND_UNION)
_WITH_TARGET = (KIND_POINTER, KIND_ARRAY, KIND_FUNCTION)


@dataclass(frozen=True)
class Field:
    """A member of an inline structure or union, or of a named structure's definition."""

    name: str
    offset: int
    type: "TypeExpr"
    display: str = ""
    """How the analysis tool prints the member's type (optional)."""
    base: bool = False
    """True for a base structure (C++ inheritance) rather than a member."""

    def __post_init__(self) -> None:
        check_text(self.name, "field name", MAX_NAME_LENGTH)
        check_int(self.offset, "field offset", 0, MAX_STRUCT_SIZE)
        if not isinstance(self.type, TypeExpr):
            raise ModelError(f"field {self.name!r} needs a TypeExpr, not {type(self.type).__name__}")
        check_text(self.display, "field type text", MAX_TYPE_TEXT_LENGTH)
        check_bool(self.base, "base")


@dataclass(frozen=True)
class TypeExpr:
    """One node of a type tree; build nodes with the class methods."""

    kind: str
    name: str = ""
    """``named``: the referenced type's name. ``leaf``: the type's text, e.g. ``int32_t``."""
    width: int = 0
    target: Optional["TypeExpr"] = None
    """Pointer target, array element or function return type."""
    count: int = 0
    params: tuple = ()
    fields: tuple = ()
    tag: str = ""
    """``named`` only: ``struct``, ``union``, ``class``, ``enum`` or empty (typedef/unknown)."""
    depth: int = field(init=False, repr=False, compare=False)
    nodes: int = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ModelError(f"unknown type expression kind {self.kind!r}")
        check_int(self.width, "type width", 0, MAX_STRUCT_SIZE)
        if self.kind == KIND_NAMED:
            check_text(self.name, "type name", MAX_NAME_LENGTH, allow_empty=False)
        elif self.kind == KIND_LEAF:
            check_text(self.name, "type text", MAX_TYPE_TEXT_LENGTH)
        elif self.name != "":
            raise ModelError(f"a {self.kind} type expression has no name")
        if not isinstance(self.tag, str) or self.tag not in TAGS:
            raise ModelError(f"unknown type tag {self.tag!r}")
        if self.tag and self.kind != KIND_NAMED:
            raise ModelError("only named type expressions have a tag")
        if self.kind in _WITH_TARGET:
            if not isinstance(self.target, TypeExpr):
                raise ModelError(f"a {self.kind} type expression needs a target TypeExpr")
        elif self.target is not None:
            raise ModelError(f"a {self.kind} type expression has no target")
        if self.kind == KIND_ARRAY:
            check_int(self.count, "array count", 0, MAX_ARRAY_COUNT)
        elif self.count != 0:
            raise ModelError(f"a {self.kind} type expression has no count")
        params = _as_tuple(self.params, "parameters")
        if params and self.kind != KIND_FUNCTION:
            raise ModelError(f"a {self.kind} type expression has no parameters")
        for param in params:
            if not isinstance(param, TypeExpr):
                raise ModelError(f"function parameters must be TypeExpr, not {type(param).__name__}")
        fields = _as_tuple(self.fields, "fields")
        if fields and self.kind not in _AGGREGATES:
            raise ModelError(f"a {self.kind} type expression has no fields")
        for item in fields:
            if not isinstance(item, Field):
                raise ModelError(f"fields must be Field, not {type(item).__name__}")
        object.__setattr__(self, "params", params)
        object.__setattr__(self, "fields", fields)
        children = self.children()
        depth = 1 + max((child.depth for child in children), default=0)
        nodes = 1 + sum(child.nodes for child in children)
        if depth > MAX_EXPR_DEPTH:
            raise ModelError(f"type expression is nested deeper than {MAX_EXPR_DEPTH} levels")
        if nodes > MAX_EXPR_NODES:
            raise ModelError(f"type expression has more than {MAX_EXPR_NODES} nodes")
        object.__setattr__(self, "depth", depth)
        object.__setattr__(self, "nodes", nodes)

    def children(self) -> tuple:
        result: list[TypeExpr] = []
        if self.target is not None:
            result.append(self.target)
        result.extend(self.params)
        result.extend(item.type for item in self.fields)
        return tuple(result)

    # -- constructors ---------------------------------------------------------

    @classmethod
    def named(cls, name: str, tag: str = "", width: int = 0) -> "TypeExpr":
        return cls(KIND_NAMED, name=name, width=width, tag=tag)

    @classmethod
    def leaf(cls, text: str, width: int = 0) -> "TypeExpr":
        return cls(KIND_LEAF, name=text, width=width)

    @classmethod
    def pointer(cls, target: "TypeExpr", width: int = 8) -> "TypeExpr":
        return cls(KIND_POINTER, width=width, target=target)

    @classmethod
    def array(cls, element: "TypeExpr", count: int, width: Optional[int] = None) -> "TypeExpr":
        if width is None:
            if not isinstance(element, TypeExpr):
                raise ModelError("an array needs an element TypeExpr")
            check_int(count, "array count", 0, MAX_ARRAY_COUNT)
            width = min(element.width * count, MAX_STRUCT_SIZE)
        return cls(KIND_ARRAY, width=width, target=element, count=count)

    @classmethod
    def function(cls, ret: "TypeExpr", params: Iterable["TypeExpr"] = ()) -> "TypeExpr":
        return cls(KIND_FUNCTION, target=ret, params=tuple(params))

    @classmethod
    def struct(cls, fields: Iterable[Field], width: int = 0) -> "TypeExpr":
        return cls(KIND_STRUCT, width=width, fields=tuple(fields))

    @classmethod
    def union(cls, fields: Iterable[Field], width: int = 0) -> "TypeExpr":
        return cls(KIND_UNION, width=width, fields=tuple(fields))


def _as_tuple(value: Any, what: str) -> tuple:
    if isinstance(value, tuple):
        return value
    if isinstance(value, list):
        return tuple(value)
    raise ModelError(f"{what} must be a tuple or list, not {type(value).__name__}")


@dataclass(frozen=True)
class Reference:
    """A reference to a named type found inside a type expression."""

    name: str
    by_value: bool
    """True when the named type is embedded (not reached through a pointer or function)."""
    multiplicity: int
    """Number of embedded copies (product of the enclosing array counts)."""


def references(expr: TypeExpr) -> list[Reference]:
    """Every named reference in ``expr``, in depth-first, left-to-right order."""
    if not isinstance(expr, TypeExpr):
        raise ModelError(f"expected a TypeExpr, not {type(expr).__name__}")
    found: list[Reference] = []
    stack: list[tuple[TypeExpr, bool, int]] = [(expr, True, 1)]
    while stack:
        node, by_value, multiplicity = stack.pop()
        kind = node.kind
        if kind == KIND_NAMED:
            found.append(Reference(node.name, by_value, multiplicity))
            continue
        children: list[tuple[TypeExpr, bool, int]] = []
        if kind == KIND_POINTER:
            assert node.target is not None
            children.append((node.target, False, 1))
        elif kind == KIND_ARRAY:
            assert node.target is not None
            children.append((node.target, by_value, min(multiplicity * node.count, MAX_MULTIPLICITY)))
        elif kind == KIND_FUNCTION:
            assert node.target is not None
            children.append((node.target, False, 1))
            children.extend((param, False, 1) for param in node.params)
        elif kind in _AGGREGATES:
            children.extend((item.type, by_value, multiplicity) for item in node.fields)
        stack.extend(reversed(children))
    return found


def referenced_names(expr: TypeExpr) -> list[str]:
    """Distinct referenced names in first-occurrence order."""
    seen: dict[str, None] = {}
    for ref in references(expr):
        seen.setdefault(ref.name, None)
    return list(seen)


def substitute(expr: TypeExpr, mapping: Mapping[str, str]) -> TypeExpr:
    """``expr`` with every named reference ``old`` replaced by ``mapping[old]``."""
    if not isinstance(expr, TypeExpr):
        raise ModelError(f"expected a TypeExpr, not {type(expr).__name__}")
    if not mapping:
        return expr
    return _substitute(expr, mapping)


def _substitute(expr: TypeExpr, mapping: Mapping[str, str]) -> TypeExpr:
    # Recursion is bounded by MAX_EXPR_DEPTH, which the constructor enforces.
    kind = expr.kind
    if kind == KIND_NAMED:
        new = mapping.get(expr.name)
        if new is None or new == expr.name:
            return expr
        return TypeExpr(KIND_NAMED, name=new, width=expr.width, tag=expr.tag)
    if kind == KIND_LEAF:
        return expr
    target = _substitute(expr.target, mapping) if expr.target is not None else None
    params = tuple(_substitute(param, mapping) for param in expr.params)
    fields = tuple(
        Field(item.name, item.offset, _substitute(item.type, mapping), item.display, item.base) for item in expr.fields
    )
    if target is expr.target and all(a is b for a, b in zip(params, expr.params)) and all(
        a.type is b.type for a, b in zip(fields, expr.fields)
    ):
        return expr
    return TypeExpr(kind, width=expr.width, target=target, count=expr.count, params=params, fields=fields)


def render(expr: TypeExpr, limit: int = MAX_TYPE_TEXT_LENGTH) -> str:
    """A C-like text form of ``expr`` (for reports), at most ``limit`` characters."""
    if not isinstance(expr, TypeExpr):
        raise ModelError(f"expected a TypeExpr, not {type(expr).__name__}")
    text = _render(expr)
    if len(text) > limit:
        return text[: max(limit - 3, 0)] + "..."
    return text


def _render(expr: TypeExpr) -> str:
    kind = expr.kind
    if kind == KIND_NAMED:
        return f"{expr.tag} {expr.name}" if expr.tag else expr.name
    if kind == KIND_LEAF:
        return expr.name or "?"
    if kind == KIND_POINTER:
        assert expr.target is not None
        if expr.target.kind == KIND_FUNCTION:
            function = expr.target
            assert function.target is not None
            params = ", ".join(_render(param) for param in function.params)
            return f"{_render(function.target)} (*)({params})"
        return f"{_render(expr.target)}*"
    if kind == KIND_ARRAY:
        assert expr.target is not None
        return f"{_render(expr.target)}[{expr.count:#x}]"
    if kind == KIND_FUNCTION:
        assert expr.target is not None
        params = ", ".join(_render(param) for param in expr.params)
        return f"{_render(expr.target)}({params})"
    body = " ".join(
        f"/* base */ {_render(item.type)};" if item.base else f"{_render(item.type)} {item.name};".replace(" ;", ";")
        for item in expr.fields
    )
    return f"{kind} {{ {body} }}" if body else f"{kind} {{ }}"
