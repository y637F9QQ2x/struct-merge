"""Named types and the references between them.

Named types can refer to each other in cycles (``struct node { struct node* next; }``,
or two typedefs naming each other in a corrupt database). Every traversal here keeps
a visited set and uses an explicit work list, so cycles and very long chains are
handled without recursion.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Callable, Iterable, Iterator, Mapping, Optional

from .checks import check_int, check_text
from .errors import ModelError
from .limits import MAX_GRAPH_TYPES, MAX_NAME_LENGTH, MAX_STRUCT_SIZE
from .typeexpr import KIND_NAMED, KIND_STRUCT, KIND_UNION, TypeExpr, references

__all__ = ["NAMED_KINDS", "NamedType", "TypeGraph"]

NAMED_KINDS = ("struct", "union", "class", "enum", "typedef", "function", "other")
AGGREGATE_KINDS = ("struct", "union", "class")


@dataclass(frozen=True)
class NamedType:
    """A type registered under a name.

    ``definition`` is the type's body: a ``struct``/``union`` expression for
    aggregates, the aliased type for typedefs.
    """

    name: str
    kind: str
    definition: TypeExpr
    width: int = 0

    def __post_init__(self) -> None:
        check_text(self.name, "type name", MAX_NAME_LENGTH, allow_empty=False)
        if self.kind not in NAMED_KINDS:
            raise ModelError(f"unknown named type kind {self.kind!r}")
        if not isinstance(self.definition, TypeExpr):
            raise ModelError(f"definition of {self.name!r} must be a TypeExpr")
        if self.kind in AGGREGATE_KINDS and self.definition.kind not in (KIND_STRUCT, KIND_UNION):
            raise ModelError(f"the {self.kind} {self.name!r} needs a struct or union definition")
        check_int(self.width, "type width", 0, MAX_STRUCT_SIZE)

    @property
    def is_aggregate(self) -> bool:
        return self.kind in AGGREGATE_KINDS


class TypeGraph:
    """A set of :class:`NamedType` objects indexed by name (insertion order is kept)."""

    def __init__(self, types: Iterable[NamedType] = ()) -> None:
        self._types: dict[str, NamedType] = {}
        self._resolved: dict[str, Optional[str]] = {}  # memo of resolve(); cleared by add()
        for named in types:
            self.add(named)

    def add(self, named: NamedType) -> None:
        if not isinstance(named, NamedType):
            raise ModelError(f"a type graph holds NamedType objects, not {type(named).__name__}")
        if named.name in self._types:
            raise ModelError(f"the type {named.name!r} is defined twice")
        if len(self._types) >= MAX_GRAPH_TYPES:
            raise ModelError(f"more than {MAX_GRAPH_TYPES} named types")
        self._types[named.name] = named
        self._resolved.clear()

    def get(self, name: str) -> Optional[NamedType]:
        return self._types.get(name)

    def names(self) -> list:
        return list(self._types)

    def __contains__(self, name: object) -> bool:
        return name in self._types

    def __len__(self) -> int:
        return len(self._types)

    def __iter__(self) -> Iterator[NamedType]:
        return iter(list(self._types.values()))

    # -- queries ---------------------------------------------------------------

    def resolve(self, name: str) -> Optional[str]:
        """Follow typedef aliases (``typedef A B``) to the type they finally name.

        Returns ``None`` for cyclic or dangling alias chains. Every name on the
        chain gets the same answer and it is remembered for all of them, so each
        alias is followed once per graph however long the chains are and however
        often they are asked for (the work stays linear for hostile graphs too).
        """
        memo = self._resolved
        if name in memo:
            return memo[name]
        seen: dict[str, None] = {}
        current = name
        result: Optional[str]
        while True:
            if current in memo:
                result = memo[current]
                break
            if current in seen:
                result = None
                break
            seen[current] = None
            named = self._types.get(current)
            if named is None:
                result = None
                break
            definition = named.definition
            if named.kind == "typedef" and definition.kind == KIND_NAMED:
                current = definition.name
                continue
            result = current
            break
        for visited in seen:
            memo[visited] = result
        return result

    def width_of(self, name: str) -> Optional[int]:
        """Width in bytes of the type ``name`` (following aliases); None when unknown."""
        resolved = self.resolve(name)
        if resolved is None:
            return None
        named = self._types[resolved]
        if named.width or named.is_aggregate:
            return named.width
        return named.definition.width or None

    def by_value_names(self, name: str, mapping: Optional[Mapping[str, str]] = None) -> list:
        """Names that ``name``'s definition embeds by value, renamed by ``mapping``."""
        named = self._types.get(name)
        if named is None:
            return []
        return _by_value(named.definition, mapping)

    def base_names(self, name: str) -> list:
        """Names of the base structures ``name`` inherits from directly (C++ inheritance)."""
        named = self._types.get(name)
        if named is None or named.definition.kind not in (KIND_STRUCT, KIND_UNION):
            return []
        result: dict[str, None] = {}
        for item in named.definition.fields:
            if item.base and item.type.kind == KIND_NAMED:
                result.setdefault(item.type.name, None)
        return list(result)

    def ancestors(self, name: str) -> list:
        """Every type ``name`` inherits from, directly or indirectly (breadth-first, cycle-safe).

        Typedefs between a class and its base are followed.
        """
        found: dict[str, None] = {}
        queue: deque[str] = deque([name])
        while queue:
            node = queue.popleft()
            for base in self.base_names(node):
                resolved = self.resolve(base) or base
                for item in dict.fromkeys((base, resolved)):
                    if item not in found and item != name:
                        found[item] = None
                        queue.append(item)
        return list(found)

    def find_cycle(
        self,
        start: str,
        successors: Callable[[str], Iterable[str]],
    ) -> Optional[list]:
        """A shortest path ``[start, ..., start]`` along ``successors``, or None.

        Breadth-first with a visited set, so it terminates on any graph.
        """
        parents: dict[str, str] = {}
        queue: deque[str] = deque()
        for nxt in _unique(successors(start)):
            if nxt == start:
                return [start, start]
            if nxt not in parents:
                parents[nxt] = start
                queue.append(nxt)
        while queue:
            node = queue.popleft()
            for nxt in _unique(successors(node)):
                if nxt == start:
                    path = [node]
                    while path[-1] != start:
                        path.append(parents[path[-1]])
                    path.reverse()
                    return path + [start]
                if nxt not in parents:
                    parents[nxt] = node
                    queue.append(nxt)
        return None

    def dependents(self, names: Iterable[str], *, by_value_only: bool = False) -> list:
        """Types that refer to any of ``names``, directly or through other types.

        With ``by_value_only`` only embedding counts (pointers break the chain).
        The result is sorted and never contains the given names themselves.
        """
        targets = set(names)
        reverse: dict[str, set[str]] = {}
        for named in self._types.values():
            refs = references(named.definition)
            for ref in refs:
                if by_value_only and not ref.by_value:
                    continue
                reverse.setdefault(ref.name, set()).add(named.name)
        found: set[str] = set()
        queue = deque(sorted(targets))
        while queue:
            node = queue.popleft()
            for user in sorted(reverse.get(node, ())):
                if user in found or user in targets:
                    continue
                found.add(user)
                queue.append(user)
        return sorted(found)


def _by_value(expr: TypeExpr, mapping: Optional[Mapping[str, str]]) -> list:
    result: dict[str, None] = {}
    for ref in references(expr):
        if not ref.by_value:
            continue
        name = mapping.get(ref.name, ref.name) if mapping else ref.name
        result.setdefault(name, None)
    return list(result)


def _unique(items: Iterable[str]) -> list:
    return list(dict.fromkeys(items))
