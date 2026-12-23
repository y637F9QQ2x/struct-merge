"""Glue between Binary Ninja and the pure core.

This module (and ``plugin.py``) are the only places that touch Binary Ninja
objects. Types are read through a small duck-typed surface (``type_class``,
``width``, ``members``, ``base_structures``, ``target``, ``element_type``,
``count``, ``return_value``, ``parameters``, ``name``, ``named_type_class``,
``type_id``, ``registered_name``, ``get_string``) and converted to core models;
results are written back with ``define_user_type``, ``define_user_data_var``,
``Function.set_user_type``, ``Function.set_call_type_adjustment`` and
``Function.create_user_var`` inside one ``undoable_transaction``.
"""

from __future__ import annotations

import bisect
import contextlib
import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Iterator, Optional

import binaryninja

from .core.errors import ModelError, NewerHistoryError, ParseError, StructMergeError
from .core.history import MergeRecord, combine_records_counted, dumps_history, loads_history
from .core.limits import (
    MAX_ARRAY_COUNT,
    MAX_EXPR_DEPTH,
    MAX_GRAPH_TYPES,
    MAX_HISTORY_RECORDS,
    MAX_MEMBERS,
    MAX_NAME_LENGTH,
    MAX_EXPR_NODES,
    MAX_NESTING_DEPTH,
    MAX_READ_MEMBERS,
    MAX_READ_NODES,
    MAX_STRUCT_SIZE,
    MAX_TYPE_TEXT_LENGTH,
)
from .core.models import BaseRef, Member, StructDef, structdef_to_expr
from .core.naming import looks_like_padding
from .core.rewriter import (
    SITE_BASE,
    SITE_CALL,
    SITE_DATA_VAR,
    SITE_MEMBER,
    SITE_PARAMETER,
    SITE_RETURN,
    SITE_TYPEDEF,
    SITE_VARIABLE,
    ApplyResult,
    RewritePlan,
    Usage,
)
from .core.typeexpr import Field, TypeExpr, references
from .core.typegraph import NamedType, TypeGraph

__all__ = [
    "AdapterError",
    "ApplyResult",
    "Cancelled",
    "HISTORY_KEY",
    "LEGACY_HISTORY_KEY",
    "STATE_KEY",
    "Snapshot",
    "StructInfo",
    "UsageScan",
    "apply_merge",
    "collect_usages",
    "expr_from_bn",
    "inherited_members",
    "list_structures",
    "load_history",
    "load_history_counted",
    "read_structures",
    "read_type_graph",
    "save_history",
    "session_lock",
    "snapshot_types",
    "structure_named",
]

LOGGER = "Struct Merge"
STATE_KEY = "struct_merge.state"
"""Metadata key of the per-view state: the merge history (versioned JSON, see :mod:`.core.history`)."""
HISTORY_KEY = STATE_KEY
LEGACY_HISTORY_KEY = "struct_merge.history"
"""Where earlier versions stored the merge history. It is still read, and the next
recorded merge moves its records to :data:`STATE_KEY` and removes it."""

# TypeClass values (identical in every API version; compared as plain ints so that
# objects from any binding version work).
_VOID, _BOOL, _INT, _FLOAT, _STRUCTURE, _ENUM, _POINTER, _ARRAY, _FUNCTION = 0, 1, 2, 3, 4, 5, 6, 7, 8
_NAMED_REF = 11
_UNION_VARIANT = 2
_CLASS_VARIANT = 0
_STACK_VARIABLE = 0
_NTR_TAGS = {2: "class", 3: "struct", 4: "union", 5: "enum"}
_WALK_DEPTH = 128
_WALK_NODES = 200000
_MAX_LEFTOVERS = 20


class AdapterError(StructMergeError):
    """A Binary Ninja object could not be read or written."""


class Cancelled(StructMergeError):
    """The background task was cancelled."""


class _Unsupported(Exception):
    """A type that the core cannot represent; the type is skipped with a warning."""


_POLL_EVERY = 1024


class _Budget:
    """Work left for one read: members and expression nodes, shared by every nesting level.

    Inline structure types are expanded once per use, so a structure whose members share
    one large inline type costs members x nested members; the budget bounds that total.
    """

    __slots__ = ("members", "nodes", "cancelled", "_spent")

    def __init__(self, members: int, nodes: int, cancelled: Optional[Callable[[], bool]] = None) -> None:
        self.members = members
        self.nodes = nodes
        self.cancelled = cancelled
        self._spent = 0

    def _poll(self, amount: int) -> None:
        before = self._spent
        self._spent += amount
        if self.cancelled is not None and before // _POLL_EVERY != self._spent // _POLL_EVERY and self.cancelled():
            raise Cancelled("cancelled")

    def spend_members(self, count: int) -> None:
        self.members -= count
        if self.members < 0:
            raise _Unsupported("the structure is too large to examine")
        self._poll(count)

    def spend_node(self) -> None:
        self.nodes -= 1
        if self.nodes < 0:
            raise _Unsupported("the type is too large to examine")
        self._poll(1)


# ------------------------------------------------------------------ logging


def log_info(text: str) -> None:
    binaryninja.log_info(text, LOGGER)


def log_warn(text: str) -> None:
    binaryninja.log_warn(text, LOGGER)


def log_error(text: str) -> None:
    binaryninja.log_error(text, LOGGER)


# -------------------------------------------------------------------- locks

_LOCKS: dict[Any, threading.Lock] = {}
_LOCKS_GUARD = threading.Lock()


def session_key(bv: Any) -> Any:
    """A key that identifies the open file of ``bv``."""
    file = getattr(bv, "file", None)
    session = getattr(file, "session_id", None)
    return session if session is not None else id(bv)



def session_lock(bv: Any) -> threading.Lock:
    """One lock per open file: only one Struct Merge task changes a view at a time."""
    key = session_key(bv)
    with _LOCKS_GUARD:
        lock = _LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _LOCKS[key] = lock
        return lock


# ---------------------------------------------------------------- type helpers


def _type_class(t: Any) -> int:
    try:
        return int(t.type_class)
    except Exception:
        return -1


def _width(t: Any) -> int:
    try:
        width = int(t.width)
    except Exception:
        return 0
    return min(max(width, 0), MAX_STRUCT_SIZE)


def _clean(text: str, limit: int) -> str:
    text = text.replace("\x00", "")
    if len(text) > limit:
        return text[: limit - 3] + "..."
    return text


def type_text(t: Any) -> str:
    """How Binary Ninja prints ``t``, cut to the core's limit."""
    try:
        text = t.get_string()
    except Exception:
        try:
            text = str(t)
        except Exception:
            text = "?"
    return _clean(str(text), MAX_TYPE_TEXT_LENGTH)


def name_text(name: Any) -> str:
    """``str(QualifiedName)`` without NUL characters (empty when it cannot be read)."""
    try:
        text = str(name) if name is not None else ""
    except Exception:
        return ""
    return text.replace("\x00", "")


def _registered(t: Any) -> Optional[Any]:
    try:
        return t.registered_name
    except Exception:
        return None


def _variant(t: Any) -> int:
    try:
        return int(t.type)
    except Exception:
        return 1


def _bases_of(t: Any) -> list:
    """``base_structures`` of a structure (empty when it has none or they cannot be read)."""
    try:
        return list(getattr(t, "base_structures", None) or [])
    except Exception:
        return []


def _base_name(base: Any) -> str:
    target = getattr(base, "type", None)
    if _type_class(target) == _NAMED_REF:
        return name_text(target.name)
    registered = _registered(target)
    return name_text(registered.name) if registered is not None else ""


def _same_reference(t: Any, ref: Any) -> bool:
    """True when ``t`` is a named type reference with the type id and name of ``ref``."""
    if t is None or _type_class(t) != _NAMED_REF:
        return False
    try:
        return str(t.type_id) == str(ref.type_id) and name_text(t.name) == name_text(ref.name)
    except Exception:
        return False


def _read_bases(t: Any) -> tuple:
    result = []
    for base in _bases_of(t):
        name = _base_name(base)
        if not name or len(name) > MAX_NAME_LENGTH:
            raise _Unsupported("a base structure has no usable name")
        offset = min(max(_int(getattr(base, "offset", 0)), 0), MAX_STRUCT_SIZE)
        width = _int(getattr(base, "width", 0)) or _width(getattr(base, "type", None))
        result.append(BaseRef(name, offset, min(max(width, 0), MAX_STRUCT_SIZE - offset)))
    return tuple(result)


def expr_from_bn(t: Any, *, expand_registered: bool = False, _depth: int = 0,
                 _budget: Optional[_Budget] = None) -> TypeExpr:
    """A :class:`TypeExpr` for a Binary Ninja type.

    Named types become ``named`` references. A registered structure is expanded
    into its members only at the top level and only with ``expand_registered``.
    """
    if _depth >= MAX_EXPR_DEPTH:
        raise _Unsupported("the type is nested too deeply")
    if _budget is None:
        # Every node read here becomes a node of the result, which may have at most
        # MAX_EXPR_NODES: stop before building more instead of checking afterwards.
        _budget = _Budget(0, MAX_EXPR_NODES)
    _budget.spend_node()
    tc = _type_class(t)
    width = _width(t)
    depth = _depth + 1
    if tc == _NAMED_REF:
        name = name_text(t.name)
        if not name or len(name) > MAX_NAME_LENGTH:
            return TypeExpr.leaf(type_text(t), width)
        return TypeExpr.named(name, _NTR_TAGS.get(_int(getattr(t, "named_type_class", 0)), ""), width)
    if tc == _POINTER:
        return TypeExpr.pointer(expr_from_bn(t.target, _depth=depth, _budget=_budget), width)
    if tc == _ARRAY:
        count = min(max(_int(t.count), 0), MAX_ARRAY_COUNT)
        return TypeExpr.array(expr_from_bn(t.element_type, _depth=depth, _budget=_budget), count, width)
    if tc == _FUNCTION:
        ret = expr_from_bn(t.return_value, _depth=depth, _budget=_budget)
        params = [expr_from_bn(p.type, _depth=depth, _budget=_budget) for p in t.parameters]
        return TypeExpr.function(ret, params)
    if tc == _STRUCTURE:
        registered = _registered(t)
        if registered is not None and not (expand_registered and _depth == 0):
            name = name_text(registered.name)
            if name and len(name) <= MAX_NAME_LENGTH:
                tag = {_UNION_VARIANT: "union", _CLASS_VARIANT: "class"}.get(_variant(t), "struct")
                return TypeExpr.named(name, tag, width)
        fields = [
            Field("", base.offset, TypeExpr.named(base.name, "", base.width), base.name, base=True)
            for base in _read_bases(t)
        ]
        for member in t.members:
            fields.append(
                Field(_member_name(member), _int(member.offset), expr_from_bn(member.type, _depth=depth, _budget=_budget), type_text(member.type))
            )
        if _variant(t) == _UNION_VARIANT:
            return TypeExpr.union(fields, width)
        return TypeExpr.struct(fields, width)
    if tc == _ENUM:
        registered = _registered(t)
        if registered is not None and _depth > 0:
            name = name_text(registered.name)
            if name and len(name) <= MAX_NAME_LENGTH:
                return TypeExpr.named(name, "enum", width)
    return TypeExpr.leaf(type_text(t), width)


def _int(value: Any) -> int:
    try:
        return int(value)
    except Exception:
        return 0


def _member_name(member: Any) -> str:
    name = name_text(getattr(member, "name", ""))
    if len(name) > MAX_NAME_LENGTH:
        raise _Unsupported("a member name is too long")
    return name


def _bits(member: Any, size: int) -> tuple:
    """``(bit position, bit width, size in bytes)`` of a member.

    Binary Ninja keeps ``bit_position`` in 0..7 by moving ``offset`` forward, so a bit
    field's storage type can reach past the structure; its size here is the number
    of bytes its bits actually touch.
    """
    position = _int(getattr(member, "bit_position", 0) or 0)
    width = _int(getattr(member, "bit_width", 0) or 0)
    if width == 0 and position == 0:
        return 0, 0, size
    if width <= 0 or not 0 <= position <= 7 or position + width > 8 * max(size, 1):
        raise _Unsupported(f"the bit field {getattr(member, 'name', '')!r} has an unsupported layout")
    return position, width, (position + width + 7) // 8


def _read_struct(name: str, t: Any, depth: int = 0, budget: Optional[_Budget] = None,
                 cancelled: Optional[Callable[[], bool]] = None) -> tuple:
    """``(StructDef, Binary Ninja members)`` for a structure type."""
    if depth >= MAX_NESTING_DEPTH:
        raise _Unsupported("inline structures are nested too deeply")
    if budget is None:
        budget = _Budget(MAX_READ_MEMBERS, MAX_READ_NODES, cancelled)
    raw = list(t.members)
    if len(raw) > MAX_MEMBERS:
        raise _Unsupported(f"more than {MAX_MEMBERS} members")
    budget.spend_members(len(raw))
    members = []
    for member in raw:
        mtype = member.type
        size = _width(mtype)
        text = type_text(mtype)
        nested = None
        if _type_class(mtype) == _STRUCTURE and _registered(mtype) is None:
            nested, _ = _read_struct("", mtype, depth + 1, budget)
            size = nested.size
        position, bit_width, size = _bits(member, size)
        mname = _member_name(member)
        offset = min(max(_int(member.offset), 0), MAX_STRUCT_SIZE)
        members.append(
            Member(
                offset,
                mname,
                text,
                size,
                looks_like_padding(mname, text),
                position,
                bit_width,
                nested,
                expr_from_bn(mtype, _depth=1, _budget=budget),
            )
        )
    bases = _read_bases(t)
    size = max([_width(t)] + [m.end for m in members] + [b.end for b in bases])
    return StructDef(name, size, members, _variant(t) == _UNION_VARIANT, bases), raw


def _struct_target(t: Any) -> Any:
    """The structure a type refers to: itself, through pointers and arrays (or None)."""
    node = t
    for _ in range(_WALK_DEPTH):
        tc = _type_class(node)
        if tc == _POINTER:
            node = node.target
        elif tc == _ARRAY:
            node = node.element_type
        elif tc in (_NAMED_REF, _STRUCTURE):
            return node
        else:
            return None
    return None


def structure_named(bv: Any, types: Iterable[Any]) -> Optional[str]:
    """The name of the first named structure that one of ``types`` refers to (directly, through
    pointers, arrays or typedefs), or None."""
    for t in types:
        node = _struct_target(t)
        for _ in range(32):  # typedef chains
            if node is None:
                break
            if _type_class(node) == _NAMED_REF:
                qname = node.name
            else:
                registered = _registered(node)
                if registered is None:
                    break
                qname = registered.name
            defined = bv.get_type_by_name(qname)
            if defined is None:
                break
            if _type_class(defined) == _STRUCTURE:
                return name_text(qname)
            node = _struct_target(defined)
    return None


# ---------------------------------------------------------------- listings


@dataclass(frozen=True)
class StructInfo:
    """A structure as listed in the choice dialogs."""

    name: str
    size: int
    members: int
    is_union: bool


def _type_items(bv: Any) -> list:
    try:
        items = list(bv.types.items())
    except Exception as exc:
        raise AdapterError(f"the type list cannot be read: {exc}") from None
    if len(items) > MAX_GRAPH_TYPES:
        raise AdapterError(f"the view has more than {MAX_GRAPH_TYPES} types")
    return items


def list_structures(
    bv: Any, *, progress: Optional[Callable[[int, int], None]] = None, cancelled: Optional[Callable[[], bool]] = None
) -> tuple:
    """``(infos sorted by name, {name: QualifiedName})`` for every structure and union."""
    infos = []
    qualified: dict[str, Any] = {}
    items = _type_items(bv)
    for index, (qname, t) in enumerate(items):
        _tick(index, len(items), progress, cancelled)
        if _type_class(t) != _STRUCTURE:
            continue
        name = name_text(qname)
        if not name or name in qualified:
            continue
        qualified[name] = qname
        try:
            count = len(t.members)
        except Exception:
            count = 0
        infos.append(StructInfo(name, _width(t), count, _variant(t) == _UNION_VARIANT))
    infos.sort(key=lambda info: (info.name.casefold(), info.name))
    return infos, qualified


def read_structures(bv: Any, names: Iterable[str], qualified: Optional[dict] = None) -> dict:
    """``{name: StructDef}``; raises :class:`AdapterError` when one cannot be read."""
    result = {}
    for name in names:
        key = qualified.get(name, name) if qualified else name
        t = bv.get_type_by_name(key)
        if t is None or _type_class(t) != _STRUCTURE:
            raise AdapterError(f"{name!r} is not a structure")
        try:
            result[name], _ = _read_struct(name, t)
        except (_Unsupported, ModelError) as exc:
            raise AdapterError(f"{name!r} cannot be read: {exc}") from None
    return result


def read_all_structures(
    bv: Any, *, progress: Optional[Callable[[int, int], None]] = None, cancelled: Optional[Callable[[], bool]] = None
) -> tuple:
    """``([StructDef] sorted by name, warnings)`` for every readable structure."""
    items = [(qname, t) for qname, t in _type_items(bv) if _type_class(t) == _STRUCTURE]
    structs = []
    warnings = []
    seen: set[str] = set()
    for index, (qname, t) in enumerate(items):
        _tick(index, len(items), progress, cancelled)
        name = name_text(qname)
        if not name or name in seen:
            continue
        seen.add(name)
        try:
            struct, _ = _read_struct(name, t, cancelled=cancelled)
        except Cancelled:
            raise
        except Exception as exc:  # one unreadable structure must not stop the scan
            warnings.append(f"{name}: {exc}")
            continue
        structs.append(struct)
    structs.sort(key=lambda s: (s.name.casefold(), s.name))
    return structs, warnings


def read_type_graph(
    bv: Any, *, progress: Optional[Callable[[int, int], None]] = None, cancelled: Optional[Callable[[], bool]] = None
) -> TypeGraph:
    """The view's named types with typedef definitions (structures only by name and width).

    Enough to compare types canonically (typedefs resolved) without reading every
    structure's members.
    """
    graph = TypeGraph()
    items = _type_items(bv)
    for index, (qname, t) in enumerate(items):
        _tick(index, len(items), progress, cancelled)
        name = name_text(qname)
        if not name or len(name) > MAX_NAME_LENGTH or name in graph:
            continue
        kind = _kind_of(t)
        width = _width(t)
        try:
            if kind in ("struct", "union", "class"):
                graph.add(NamedType(name, kind, TypeExpr.struct([], width), width))
            elif kind == "enum":
                graph.add(NamedType(name, kind, TypeExpr.leaf(type_text(t), width), width))
            else:
                graph.add(NamedType(name, kind, expr_from_bn(t), width))
        except (_Unsupported, ModelError):
            graph.add(NamedType(name, "other", TypeExpr.leaf("?", 0), 0))
    return graph


def _tick(index: int, total: int, progress: Optional[Callable], cancelled: Optional[Callable]) -> None:
    if index % 64:
        return
    if cancelled is not None and cancelled():
        raise Cancelled("cancelled")
    if progress is not None:
        progress(index, total)


def _no_tick(index: int, total: int) -> None:
    """The ``tick`` of an apply phase that reports no progress and cannot be cancelled."""


# The loops that walk places while a merge is applied: the type graph and the
# scanned places when type ids moved, named sites, data variables, prototypes,
# call sites, variables, and the final check's types, data variables, functions
# and scanned places.
_APPLY_PHASES = 11
_PHASE_SCALE = 1000


class _ApplyProgress:
    """The ``tick`` of :func:`apply_merge`: one overall count across all apply phases.

    Every phase loop ticks ``(index, len(items))`` with ``index`` counting from 0,
    so a tick at index 0 starts the next phase. Each phase takes an equal share of
    ``_APPLY_PHASES * _PHASE_SCALE``, so the reported count only grows; a phase
    that has nothing to walk (or is skipped) leaves its share unused.
    """

    __slots__ = ("progress", "cancelled", "phase")

    def __init__(self, progress: Optional[Callable[[int, int], None]],
                 cancelled: Optional[Callable[[], bool]]) -> None:
        self.progress = progress
        self.cancelled = cancelled
        self.phase = -1

    def __call__(self, index: int, total: int) -> None:
        if index == 0:
            self.phase = min(self.phase + 1, _APPLY_PHASES - 1)
        _tick(index, total, self._report if self.progress is not None else None, self.cancelled)

    def _report(self, index: int, total: int) -> None:
        done = self.phase * _PHASE_SCALE + index * _PHASE_SCALE // max(total, 1)
        self.progress(done, _APPLY_PHASES * _PHASE_SCALE)


# ----------------------------------------------------------------- snapshot


@dataclass
class Snapshot:
    """Everything a merge needs to know about the view's types."""

    graph: TypeGraph
    structs: dict = field(default_factory=dict)
    """``{name: StructDef}`` for every readable structure and union."""
    bn_members: dict = field(default_factory=dict)
    """``{name: [StructureMember]}`` in the order of ``structs[name].members``."""
    qualified: dict = field(default_factory=dict)
    """``{name: QualifiedName}`` as Binary Ninja knows the names."""
    incomplete: list = field(default_factory=list)
    warnings: list = field(default_factory=list)

    def qname(self, name: str) -> Any:
        return self.qualified.get(name, name)


def _kind_of(t: Any) -> str:
    tc = _type_class(t)
    if tc == _STRUCTURE:
        return {_UNION_VARIANT: "union", _CLASS_VARIANT: "class"}.get(_variant(t), "struct")
    if tc == _ENUM:
        return "enum"
    if tc == _FUNCTION:
        return "function"
    return "typedef"


def snapshot_types(
    bv: Any, *, progress: Optional[Callable[[int, int], None]] = None, cancelled: Optional[Callable[[], bool]] = None
) -> Snapshot:
    """Read every named type of ``bv`` into a :class:`Snapshot`."""
    snapshot = Snapshot(TypeGraph())
    items = _type_items(bv)
    for index, (qname, t) in enumerate(items):
        _tick(index, len(items), progress, cancelled)
        name = name_text(qname)
        if not name or len(name) > MAX_NAME_LENGTH:
            snapshot.warnings.append("a type with an empty or overlong name was ignored")
            continue
        if name in snapshot.qualified:
            snapshot.warnings.append(f"two types are named {name!r}; only the first one is used")
            continue
        snapshot.qualified[name] = qname
        kind = _kind_of(t)
        try:
            if kind in ("struct", "union", "class"):
                struct, raw = _read_struct(name, t, cancelled=cancelled)
                snapshot.structs[name] = struct
                snapshot.bn_members[name] = raw
                snapshot.graph.add(NamedType(name, kind, structdef_to_expr(struct), struct.size))
            elif kind == "enum":
                snapshot.graph.add(NamedType(name, kind, TypeExpr.leaf(type_text(t), _width(t)), _width(t)))
            else:
                snapshot.graph.add(NamedType(name, kind, expr_from_bn(t), _width(t)))
        except (_Unsupported, ModelError) as exc:
            snapshot.incomplete.append(name)
            snapshot.warnings.append(f"{name}: {exc}")
            if name not in snapshot.graph:
                snapshot.graph.add(NamedType(name, "other", TypeExpr.leaf("?", 0), 0))
    return snapshot


def inherited_members(snapshot: Snapshot, name: str) -> list:
    """Members ``name`` inherits from its base structures, at their offsets inside ``name``."""
    result: list[Member] = []
    struct = snapshot.structs.get(name)
    if struct is None:
        return result
    stack = [(base, 0, 1) for base in reversed(struct.bases)]
    seen: set[str] = {name}
    while stack:
        base, outer, depth = stack.pop()
        resolved = snapshot.graph.resolve(base.name) or base.name
        definition = snapshot.structs.get(resolved)
        if definition is None or resolved in seen or depth > MAX_NESTING_DEPTH:
            continue
        seen.add(resolved)
        offset = outer + base.offset
        for member in definition.data_members:
            if offset + member.end <= MAX_STRUCT_SIZE:
                result.append(Member(
                    offset + member.offset, member.name, member.type_str, member.size, False,
                    member.bit_position, member.bit_width, member.nested, member.type_expr,
                ))
        stack.extend((inner, offset, depth + 1) for inner in reversed(definition.bases))
    return result


# ------------------------------------------------------------------- usages


def _find_refs(t: Any, names: set) -> list:
    """Distinct named type references to any of ``names`` inside ``t`` (iterative walk).

    Base structures of structure types are followed as well.
    """
    found: dict[tuple, Any] = {}
    stack = [(t, 0)]
    visited = 0
    while stack:
        node, depth = stack.pop()
        visited += 1
        if visited > _WALK_NODES or depth > _WALK_DEPTH:
            raise _Unsupported("the type is too large to examine")
        tc = _type_class(node)
        if tc == _NAMED_REF:
            name = name_text(node.name)
            if name in names:
                key = (_int(getattr(node, "named_type_class", 0)), str(getattr(node, "type_id", "")), name)
                found.setdefault(key, node)
        elif tc == _POINTER:
            stack.append((node.target, depth + 1))
        elif tc == _ARRAY:
            stack.append((node.element_type, depth + 1))
        elif tc == _FUNCTION:
            stack.append((node.return_value, depth + 1))
            stack.extend((p.type, depth + 1) for p in node.parameters)
        elif tc == _STRUCTURE:
            stack.extend((m.type, depth + 1) for m in node.members)
            stack.extend((getattr(b, "type", None), depth + 1) for b in _bases_of(node))
    return list(found.values())


@dataclass
class UsageScan:
    """Typed locations that refer to the merged structures."""

    usages: list = field(default_factory=list)
    objects: dict = field(default_factory=dict)
    """``{usage key: Binary Ninja object}`` used to apply the plan."""
    warnings: list = field(default_factory=list)
    follow: list = field(default_factory=list)
    """``(kind, object)`` for places that refer to a kept structure (its type id may change)."""
    kept_usages: list = field(default_factory=list)
    """Usages that refer to a kept structure (they matter when its size changes)."""
    variables: bool = True
    """Whether local variables were examined."""


def _usage(kind: str, owner: str, location: str, key: tuple, t: Any, address: int = -1,
           room: int = -1, neighbor: str = "") -> Usage:
    return Usage(
        kind,
        _clean(owner, MAX_NAME_LENGTH),
        _clean(location, 4096),
        key,
        expr_from_bn(t),
        type_text(t),
        address if 0 <= address < (1 << 64) else -1,
        min(room, MAX_STRUCT_SIZE),
        _clean(neighbor, 4096),
    )


def _symbol_name(bv: Any, addr: int) -> str:
    try:
        symbol = bv.get_symbol_at(addr)
    except Exception:
        return ""
    if symbol is None:
        return ""
    return name_text(getattr(symbol, "name", ""))


def collect_usages(
    bv: Any,
    names: Iterable[str],
    *,
    include_variables: bool = True,
    kept: Iterable[str] = (),
    progress: Optional[Callable[[int, int], None]] = None,
    cancelled: Optional[Callable[[], bool]] = None,
) -> UsageScan:
    """Data variables, return types, parameters, call-site type adjustments and (optionally)
    local variables that refer to ``names``.

    Places that refer to ``kept`` (the structures that are kept) are recorded in
    :attr:`UsageScan.follow` and :attr:`UsageScan.kept_usages`: they keep their
    type, but must follow a new type id and may change size.
    """
    wanted = set(names)
    followed = set(kept)
    scan = UsageScan(variables=include_variables)
    if not wanted:
        return scan
    everything = wanted | followed
    try:
        data_vars = bv.data_vars
        functions = list(bv.functions)
    except Exception as exc:
        raise AdapterError(f"the view cannot be read: {exc}") from None
    total = len(data_vars) + len(functions)
    done = 0
    addresses = sorted(data_vars)
    for position, addr in enumerate(addresses):
        _tick(done, total, progress, cancelled)
        done += 1
        try:
            t = data_vars[addr].type
            if t is None:
                continue
            refs = _find_refs(t, everything)
            if not refs:
                continue
            symbol = _symbol_name(bv, addr)
            location = f"{addr:#x}" + (f" {symbol}" if symbol else "")
            key = (SITE_DATA_VAR, addr)
            room, neighbor = -1, ""
            if position + 1 < len(addresses):
                room = addresses[position + 1] - addr
                neighbor = f"the data variable at {addresses[position + 1]:#x}"
            if followed and any(name_text(ref.name) in followed for ref in refs):
                scan.follow.append((SITE_DATA_VAR, addr))
                scan.kept_usages.append(_usage(SITE_DATA_VAR, symbol, location, key, t, addr, room, neighbor))
            if not any(name_text(ref.name) in wanted for ref in refs):
                continue
            scan.usages.append(_usage(SITE_DATA_VAR, symbol, location, key, t, addr, room, neighbor))
            scan.objects[key] = addr
        except Exception as exc:  # one unreadable object must not stop the scan
            scan.warnings.append(f"the data variable at {addr:#x} could not be examined: {exc}")
    for index, func in enumerate(functions):
        _tick(done, total, progress, cancelled)
        done += 1
        try:
            _function_usages(func, index, wanted, followed, include_variables, scan)
        except Exception as exc:  # one unreadable object must not stop the scan
            scan.warnings.append(f"the function {_function_label(func)} could not be examined: {exc}")
    return scan


def _function_label(func: Any) -> str:
    try:
        return f"{name_text(func.name)} at {func.start:#x}"
    except Exception:
        return "?"


def _refers(t: Any, names: set) -> bool:
    return t is not None and bool(names) and bool(_find_refs(t, names))


def _function_usages(func: Any, index: int, wanted: set, followed: set, include_variables: bool,
                     scan: UsageScan) -> None:
    name = name_text(func.name)
    start = int(func.start)
    ftype = func.type
    if ftype is not None:
        if _refers(ftype, followed):
            scan.follow.append(("function", func))
        ret = ftype.return_value
        if ret is not None and _find_refs(ret, wanted):
            scan.usages.append(_usage(SITE_RETURN, name, f"{start:#x}", (SITE_RETURN, index), ret, start))
            scan.objects[("function", index)] = func
        for number, param in enumerate(ftype.parameters):
            if param.type is None or not _find_refs(param.type, wanted):
                continue
            label = f"{start:#x} parameter {number + 1}" + (f" {name_text(param.name)}" if param.name else "")
            scan.usages.append(_usage(SITE_PARAMETER, name, label, (SITE_PARAMETER, index, number), param.type, start))
            scan.objects[("function", index)] = func
    _call_site_usages(func, index, name, wanted, followed, scan)
    if not include_variables:
        return
    parameter_ids = {var.identifier for var in func.parameter_vars}
    variables = [var for var in func.vars if var.identifier not in parameter_ids]
    stack: Optional[list] = None
    for var in variables:
        t = var.type
        if t is None:
            continue
        refs = _find_refs(t, wanted | followed)
        if not refs:
            continue
        identifier = var.identifier
        key = (SITE_VARIABLE, index, identifier)
        if stack is None:
            stack = _stack_slots(variables)
        room, neighbor = _stack_room(var, variables, stack)
        location = f"{start:#x} {name_text(var.name)}"
        if followed and any(name_text(ref.name) in followed for ref in refs):
            scan.follow.append((SITE_VARIABLE, (func, var)))
            scan.kept_usages.append(_usage(SITE_VARIABLE, name, location, key, t, start, room, neighbor))
        if not any(name_text(ref.name) in wanted for ref in refs):
            continue
        scan.usages.append(_usage(SITE_VARIABLE, name, location, key, t, start, room, neighbor))
        scan.objects[key] = (func, var)


def _stack_slots(variables: list) -> list:
    """``[(storage, position)]`` of the stack variables in ``variables``, sorted (built once per function)."""
    return sorted(
        (_int(getattr(other, "storage", 0)), position) for position, other in enumerate(variables)
        if _int(getattr(other, "source_type", -1)) == _STACK_VARIABLE
    )


def _stack_room(var: Any, variables: list, stack: Optional[list] = None) -> tuple:
    """Bytes from a stack variable to the next stack variable above it, and that variable's name.

    ``stack`` is :func:`_stack_slots` of ``variables``; passing it avoids a scan of every
    variable per call.
    """
    if _int(getattr(var, "source_type", -1)) != _STACK_VARIABLE:
        return -1, ""
    storage = _int(getattr(var, "storage", 0))
    if stack is None:
        stack = _stack_slots(variables)
    # The first slot above ``storage``; among equal offsets the earliest variable wins.
    index = bisect.bisect_left(stack, (storage + 1, -1))
    if index >= len(stack):
        return -1, ""
    offset, position = stack[index]
    return offset - storage, f"the stack variable {name_text(variables[position].name)}"


def _call_sites(func: Any) -> list:
    try:
        return list(func.call_sites)
    except AttributeError:
        return []


def _call_site_usages(func: Any, index: int, name: str, wanted: set, followed: set, scan: UsageScan) -> None:
    getter = getattr(func, "get_call_type_adjustment", None)
    if not callable(getter):
        return
    for site in _call_sites(func):
        addr = _int(getattr(site, "address", 0))
        arch = getattr(site, "arch", None)
        adjusted = getter(addr, arch)
        if adjusted is None:
            continue
        refs = _find_refs(adjusted, wanted | followed)
        if not refs:
            continue
        if followed and any(name_text(ref.name) in followed for ref in refs):
            scan.follow.append((SITE_CALL, (func, addr, arch)))
        if not any(name_text(ref.name) in wanted for ref in refs):
            continue
        key = (SITE_CALL, index, addr)
        scan.usages.append(_usage(SITE_CALL, name, f"call at {addr:#x}", key, adjusted, addr))
        scan.objects[key] = (func, addr, arch)


# ------------------------------------------------------------------- apply


@contextlib.contextmanager
def _transaction(bv: Any) -> Iterator[None]:
    factory = getattr(bv, "undoable_transaction", None)
    if callable(factory):
        with factory():
            yield
    else:  # a view object without undo support (not a real BinaryView)
        yield


class _Writer:
    """Builds Binary Ninja types for merged structures and rewrites references."""

    def __init__(self, bv: Any, snapshot: Snapshot, mapping: dict, refs: dict) -> None:
        self.bv = bv
        self.snapshot = snapshot
        self.mapping = mapping
        """``{old name: target name}``."""
        self.refs = refs
        """``{target name: NamedTypeReference}``."""
        self.old = set(mapping)
        self.moves: list[tuple] = []
        """``(previous reference, current reference)`` for kept structures that got a new type id."""
        self.source_names: list = []

    def replace_refs(self, t: Any) -> Any:
        for ref in _find_refs(t, self.old):
            t = t.with_replaced_named_type_reference(ref, self.refs[self.mapping[name_text(ref.name)]])
        return self.follow(t)

    def follow(self, t: Any) -> Any:
        for previous, current in self.moves:
            t = t.with_replaced_named_type_reference(previous, current)
        if self.moves and _type_class(t) == _STRUCTURE:
            t = self._follow_bases(t)
        return t

    def _follow_bases(self, t: Any) -> Any:
        """``t`` with base structures that name a moved type pointing at its new id.

        Not every API version replaces named type references inside base
        structures, so they are rebuilt here; this changes nothing when they were
        replaced already.
        """
        bases = _bases_of(t)
        replaced = []
        changed = False
        for base in bases:
            target = getattr(base, "type", None)
            for previous, current in self.moves:
                if _same_reference(target, previous):
                    base = binaryninja.BaseStructure(current, base.offset, base.width)
                    changed = True
                    break
            replaced.append(base)
        if not changed:
            return t
        builder = t.mutable_copy()
        builder.base_structures = replaced
        return builder.immutable_copy()

    def replace_bases(self, t: Any) -> Any:
        """``t`` with base structures that name an old type pointing at the kept one."""
        bases = _bases_of(t)
        if not any(_base_name(base) in self.old for base in bases):
            return t
        builder = t.mutable_copy()
        replaced = []
        for base in bases:
            name = _base_name(base)
            if name in self.old:
                base = binaryninja.BaseStructure(self.refs[self.mapping[name]], base.offset, base.width)
            replaced.append(base)
        builder.base_structures = replaced
        return builder.immutable_copy()

    def _original(self, origin: tuple) -> Any:
        source_index, member_index, *path = origin
        try:
            source = self.source_names[source_index]
            original = self.snapshot.bn_members[source][member_index]
            for index in path:
                original = list(original.type.members)[index]
        except (IndexError, KeyError, AttributeError, TypeError):
            raise AdapterError("a member of the merged structure has no source") from None
        return original

    def member(self, member: Member, depth: int = 0) -> Any:
        if depth > MAX_NESTING_DEPTH:
            raise AdapterError("the merged structure nests too deeply")
        if member.origin is not None:
            original = self._original(member.origin)
            member_type = self.replace_refs(original.type)
            member_type = self._fit_storage(member, member_type)
            access = getattr(original, "access", None)
            scope = getattr(original, "scope", None)
        elif member.nested is not None:
            member_type = self.aggregate(member.nested, depth + 1)
            access = scope = None
        else:
            raise AdapterError(f"the member {member.name!r} has no source")
        kwargs: dict[str, Any] = {}
        if access is not None:
            kwargs["access"] = access
        if scope is not None:
            kwargs["scope"] = scope
        if member.bit_width:
            kwargs["bit_position"] = member.bit_position
            kwargs["bit_width"] = member.bit_width
        return binaryninja.StructureMember(member_type, member.name, member.offset, **kwargs)

    @staticmethod
    def _fit_storage(member: Member, member_type: Any) -> Any:
        """A smaller integer storage type when the core moved a bit field onto one (see merge)."""
        expr = member.type_expr
        if not member.bit_width or expr is None or expr.kind != "leaf" or not expr.width:
            return member_type
        if _width(member_type) == expr.width or expr.width not in (1, 2, 4, 8):
            return member_type
        return binaryninja.Type.int(expr.width, bool(getattr(member_type, "signed", False)))

    def members(self, struct: StructDef, depth: int) -> list:
        """Binary Ninja members for ``struct``: data members and the filler members taken from an input."""
        return [self.member(m, depth) for m in struct.members if not m.is_padding or m.origin is not None]

    def aggregate(self, struct: StructDef, depth: int) -> Any:
        variant = (
            binaryninja.StructureVariant.UnionStructureType
            if struct.is_union
            else binaryninja.StructureVariant.StructStructureType
        )
        builder = binaryninja.StructureBuilder.create(self.members(struct, depth), type=variant, width=struct.size)
        builder.width = struct.size
        return builder.immutable_copy()


def apply_merge(
    bv: Any,
    snapshot: Snapshot,
    source_names: list,
    merged: StructDef,
    plan: RewritePlan,
    scan: UsageScan,
    *,
    remove_old: bool = True,
    extra: Iterable = (),
    keep_reasons: Iterable[str] = (),
    progress: Optional[Callable[[int, int], None]] = None,
    cancelled: Optional[Callable[[], bool]] = None,
) -> ApplyResult:
    """Write the merged structures, retype every planned site and remove the old types.

    ``extra`` lists further merges of the same plan as ``(source names, merged
    StructDef)`` pairs. The old types are removed only when ``remove_old`` is set,
    ``keep_reasons`` is empty, every planned place was retyped and a final check
    finds no remaining reference to them; otherwise they are kept and the result
    says why. All changes happen in one undoable transaction; when anything fails
    (including a source structure that changed since the snapshot) the transaction
    is reverted and the error is raised.

    ``progress(done, total)`` is called as each phase (retyping and the final
    check) walks its places, with one overall count that never goes back; when
    ``cancelled()`` returns true, ``Cancelled`` is raised inside the transaction,
    which reverts every change made so far.
    """
    if merged.name != plan.target:
        raise AdapterError("the plan does not belong to the merged structure")
    units = [(list(source_names), merged)] + [(list(names), struct) for names, struct in extra]
    result = ApplyResult()
    mapping = plan.mapping

    tick = _ApplyProgress(progress, cancelled)

    with _transaction(bv):
        _check_unchanged(bv, snapshot, units)
        refs = {}
        for names, struct in units:
            qname = snapshot.qname(struct.name)
            current = bv.get_type_by_name(qname)
            if current is None or _type_class(current) != _STRUCTURE:
                raise AdapterError(f"{struct.name!r} is no longer a structure")
            refs[struct.name] = binaryninja.Type.named_type_from_registered_type(bv, qname)
        writer = _Writer(bv, snapshot, mapping, refs)
        defined = {}
        for names, struct in units:
            writer.source_names = names
            qname = snapshot.qname(struct.name)
            builder = bv.get_type_by_name(qname).mutable_copy()
            builder.members = writer.members(struct, 0)
            builder.width = struct.size
            # A base structure that is merged away (a referenced duplicate) names its target instead.
            defined[struct.name] = writer.replace_bases(builder.immutable_copy())
            bv.define_user_type(qname, defined[struct.name])
        _follow_new_type_ids(bv, snapshot, plan, scan, writer, defined, result, tick)
        _apply_named_sites(bv, snapshot, plan, writer, result, tick)
        _apply_data_vars(bv, plan, scan, writer, result, tick)
        _apply_functions(plan, scan, writer, result, tick)
        if remove_old and plan.removals:
            reasons = list(keep_reasons)
            if not reasons and result.skipped:
                reasons.append(f"{len(result.skipped)} place(s) that refer to them could not be retyped")
            if not reasons:
                leftovers = _leftovers(bv, set(plan.removals), scan, tick)
                if leftovers:
                    shown = ", ".join(leftovers[:5]) + (" ..." if len(leftovers) > 5 else "")
                    reasons.append(f"{len(leftovers)} place(s) still refer to them ({shown})")
            if reasons:
                result.kept = list(plan.removals)
                result.keep_reasons = reasons
            else:
                _remove_old(bv, snapshot, plan, result)
    try:
        bv.update_analysis()
    except Exception as exc:  # analysis catches up later; the change itself is done
        log_warn(f"could not start an analysis update: {exc}")
    return result


def _check_unchanged(bv: Any, snapshot: Snapshot, units: list) -> None:
    """Refuse to apply a plan whose source structures changed after they were read."""
    for names, struct in units:
        for name in dict.fromkeys([struct.name] + names):
            before = snapshot.structs.get(name)
            t = bv.get_type_by_name(snapshot.qname(name))
            if before is None or t is None:
                continue  # a missing type is reported where it is used
            if _type_class(t) != _STRUCTURE:
                raise AdapterError(f"{name!r} is no longer a structure")
            try:
                now, _ = _read_struct(name, t)
            except (_Unsupported, ModelError):
                now = None
            if now != before:
                raise AdapterError(
                    f"{name} changed after the merge was planned (by analysis or another plugin). "
                    "Run the merge again to plan it with the current definition"
                )


def _follow_new_type_ids(bv: Any, snapshot: Snapshot, plan: RewritePlan, scan: UsageScan, writer: _Writer,
                         defined: dict, result: ApplyResult, tick: Callable[[int, int], None] = _no_tick) -> None:
    """Keep references valid when defining a user type gave a kept structure a new type id.

    This happens when a kept structure was an auto-defined type. Every reference
    to its previous id (in the merged structures, in other types and in the places
    the usage scan recorded) is moved to the new id inside the same transaction.
    """
    for target, previous in list(writer.refs.items()):
        current = binaryninja.Type.named_type_from_registered_type(bv, snapshot.qname(target))
        if str(getattr(current, "type_id", "")) == str(getattr(previous, "type_id", "")):
            continue
        writer.moves.append((previous, current))
        writer.refs[target] = current
    if not writer.moves:
        return
    for target, t in defined.items():
        fixed = writer.follow(t)
        if fixed != t:
            bv.define_user_type(snapshot.qname(target), fixed)
    moved = {name_text(current.name) for _, current in writer.moves}
    graph = list(snapshot.graph)
    for index, named in enumerate(graph):
        tick(index, len(graph))
        if named.name in defined or named.name in writer.old:
            continue
        if not any(ref.name in moved for ref in references(named.definition)):
            continue
        qname = snapshot.qname(named.name)
        current_type = bv.get_type_by_name(qname)
        if current_type is None:
            continue
        fixed = writer.follow(current_type)
        if fixed != current_type:
            bv.define_user_type(qname, fixed)
            result.followed += 1
    for index, (kind, obj) in enumerate(scan.follow):
        tick(index, len(scan.follow))
        if _follow_object(bv, kind, obj, writer):
            result.followed += 1
    if not scan.variables:
        result.warnings.append(
            f"{', '.join(sorted(moved))} received a new type id when it became a user type; local variables were "
            "not examined (Retype Local Variables is off), so variables that use it may show its previous "
            "definition until they are retyped"
        )


def _follow_object(bv: Any, kind: str, obj: Any, writer: _Writer) -> bool:
    if kind == SITE_DATA_VAR:
        variable = bv.get_data_var_at(obj)
        if variable is None:
            return False
        fixed = writer.follow(variable.type)
        if fixed == variable.type:
            return False
        bv.define_user_data_var(obj, fixed)
        return True
    if kind == "function":
        fixed = writer.follow(obj.type)
        if fixed == obj.type:
            return False
        obj.set_user_type(fixed)
        return True
    if kind == SITE_CALL:
        func, addr, arch = obj
        current = func.get_call_type_adjustment(addr, arch)
        if current is None:
            return False
        fixed = writer.follow(current)
        if fixed == current:
            return False
        func.set_call_type_adjustment(addr, fixed, arch)
        return True
    func, var = obj
    current = var.type
    if current is None:
        return False
    fixed = writer.follow(current)
    if fixed == current:
        return False
    func.create_user_var(var, fixed, var.name)
    return True


def _count(result: ApplyResult, kind: str, amount: int = 1) -> None:
    result.retyped[kind] = result.retyped.get(kind, 0) + amount


def _apply_named_sites(bv: Any, snapshot: Snapshot, plan: RewritePlan, writer: _Writer, result: ApplyResult,
                       tick: Callable[[int, int], None] = _no_tick) -> None:
    targets = {target for target, _ in plan.units} or {plan.target}
    owners: dict[str, list] = {}
    for site in plan.sites:
        if site.kind in (SITE_MEMBER, SITE_BASE, SITE_TYPEDEF) and site.owner not in targets:
            owners.setdefault(site.owner, []).append(site)
    for index, (owner, sites) in enumerate(owners.items()):
        tick(index, len(owners))
        qname = snapshot.qname(owner)
        current = bv.get_type_by_name(qname)
        if current is None:
            result.skipped.append(f"{owner}: the type no longer exists")
            continue
        new = writer.replace_refs(current)
        if _type_class(new) == _STRUCTURE:
            new = writer.replace_bases(new)
        if new is current or new == current:
            result.unchanged += len(sites)
            continue
        bv.define_user_type(qname, new)
        for site in sites:
            _count(result, site.kind)


def _apply_data_vars(bv: Any, plan: RewritePlan, scan: UsageScan, writer: _Writer, result: ApplyResult,
                     tick: Callable[[int, int], None] = _no_tick) -> None:
    sites = list(plan.sites_of(SITE_DATA_VAR))
    for index, site in enumerate(sites):
        tick(index, len(sites))
        addr = scan.objects.get(site.key)
        variable = bv.get_data_var_at(addr) if addr is not None else None
        if variable is None:
            result.skipped.append(f"{site.location}: the data variable no longer exists")
            continue
        current = variable.type
        new = writer.replace_refs(current)
        if new is current or new == current:
            result.unchanged += 1
            continue
        bv.define_user_data_var(addr, new)
        _count(result, SITE_DATA_VAR)


def _apply_functions(plan: RewritePlan, scan: UsageScan, writer: _Writer, result: ApplyResult,
                     tick: Callable[[int, int], None] = _no_tick) -> None:
    by_function: dict[int, list] = {}
    for site in plan.sites:
        if site.kind in (SITE_RETURN, SITE_PARAMETER):
            by_function.setdefault(site.key[1], []).append(site)
    for step, (index, sites) in enumerate(by_function.items()):
        tick(step, len(by_function))
        func = scan.objects.get(("function", index))
        if func is None:
            result.skipped.append(f"{sites[0].owner}: the function is not known")
            continue
        current = func.type
        new = writer.replace_refs(current)
        if new is current or new == current:
            result.unchanged += len(sites)
            continue
        func.set_user_type(new)
        for site in sites:
            _count(result, site.kind)
    calls = list(plan.sites_of(SITE_CALL))
    for step, site in enumerate(calls):
        tick(step, len(calls))
        found = scan.objects.get(site.key)
        if found is None:
            result.skipped.append(f"{site.owner} {site.location}: the call site is not known")
            continue
        func, addr, arch = found
        current = func.get_call_type_adjustment(addr, arch)
        if current is None:
            result.skipped.append(f"{site.owner} {site.location}: the call-site type adjustment was removed")
            continue
        new = writer.replace_refs(current)
        if new is current or new == current:
            result.unchanged += 1
            continue
        func.set_call_type_adjustment(addr, new, arch)
        _count(result, SITE_CALL)
    variables = list(plan.sites_of(SITE_VARIABLE))
    for step, site in enumerate(variables):
        tick(step, len(variables))
        found = scan.objects.get(site.key)
        if found is None:
            result.skipped.append(f"{site.owner} {site.location}: the variable is not known")
            continue
        func, var = found
        current = var.type
        if current is None:
            result.skipped.append(f"{site.owner} {site.location}: the variable has no type")
            continue
        new = writer.replace_refs(current)
        if new is current or new == current:
            result.unchanged += 1
            continue
        func.create_user_var(var, new, var.name)
        _count(result, SITE_VARIABLE)


def _leftovers(bv: Any, old: set, scan: UsageScan, tick: Callable[[int, int], None] = _no_tick) -> list:
    """Places that still refer to ``old`` after the rewrite (types, data variables, prototypes,
    and the call sites and variables of the functions the scan found)."""
    found: list[str] = []

    def check(label: str, read: Callable[[], Any]) -> None:
        if len(found) >= _MAX_LEFTOVERS:
            return
        try:
            t = read()
            if t is not None and _find_refs(t, old):
                found.append(label)
        except Exception:  # what cannot be examined may still refer to them
            found.append(f"{label} (could not be examined)")

    types = _type_items(bv)
    for index, (qname, t) in enumerate(types):
        tick(index, len(types))
        name = name_text(qname)
        if name not in old:
            check(f"the type {name}", lambda t=t: t)
    try:
        data_vars = bv.data_vars
        functions = list(bv.functions)
    except Exception as exc:
        return found + [f"the view could not be examined: {exc}"]
    addresses = sorted(data_vars)
    for index, addr in enumerate(addresses):
        tick(index, len(addresses))
        check(f"the data variable at {addr:#x}", lambda addr=addr: data_vars[addr].type)
    for index, func in enumerate(functions):
        tick(index, len(functions))
        check(f"the function {_function_label(func)}", lambda func=func: func.type)
    objects = list(scan.objects.values())
    for index, obj in enumerate(objects):
        tick(index, len(objects))
        if isinstance(obj, tuple) and len(obj) == 3:
            func, addr, arch = obj
            check(f"the call at {addr:#x}", lambda func=func, addr=addr, arch=arch: func.get_call_type_adjustment(addr, arch))
        elif isinstance(obj, tuple) and len(obj) == 2:
            func, var = obj
            check(f"the variable {name_text(var.name)} of {_function_label(func)}", lambda var=var: var.type)
    return found


def _remove_old(bv: Any, snapshot: Snapshot, plan: RewritePlan, result: ApplyResult) -> None:
    for name in plan.removals:
        qname = snapshot.qname(name)
        if bv.get_type_by_name(qname) is None:
            continue
        if bv.is_type_auto_defined(qname):
            type_id = bv.get_type_id(qname)
            if type_id:
                bv.undefine_type(type_id)
        else:
            bv.undefine_user_type(qname)
        if bv.get_type_by_name(qname) is None:
            result.removed.append(name)
        else:
            result.skipped.append(f"{name}: the type could not be removed")


# ------------------------------------------------------------------ history


_ABSENT = object()


def _stored(bv: Any, key: str) -> Any:
    """The metadata stored under ``key``, or ``_ABSENT``."""
    try:
        return bv.query_metadata(key)
    except KeyError:
        return _ABSENT


def _parse_history(raw: Any) -> tuple:
    try:
        return loads_history(raw), None
    except NewerHistoryError as exc:
        return None, f"{exc}; it is left unchanged and this merge is not recorded"
    except ParseError as exc:
        return [], f"the stored merge history is unreadable and will be replaced ({exc})"


def load_history_counted(bv: Any) -> tuple:
    """``(records, problem, dropped)``; ``problem`` explains why a stored history was ignored.

    ``dropped`` counts the records that did not fit when the two histories were combined
    (``problem`` then says so as well).

    ``records`` is None when the history was written by a newer version of the
    plugin: it must be left as it is (nothing may be appended to it).

    The history is read from :data:`STATE_KEY`. A history that earlier versions
    stored under :data:`LEGACY_HISTORY_KEY` is read as well and its records are
    added after the current ones, so no merge recorded before an upgrade (or by
    an earlier version afterwards) is lost; :func:`save_history` then removes it.
    """
    try:
        current = _stored(bv, STATE_KEY)
    except Exception as exc:
        return [], f"the merge history cannot be read: {exc}", 0
    try:
        earlier = _stored(bv, LEGACY_HISTORY_KEY)
    except Exception as exc:  # never replace or remove what could not be read
        return None, (f"the merge history of an earlier version cannot be read ({exc}); "
                      "it is left unchanged and this merge is not recorded"), 0
    if earlier is _ABSENT:
        return ([], None, 0) if current is _ABSENT else _parse_history(current) + (0,)
    old_records, old_problem = _parse_history(earlier)
    if current is _ABSENT:
        return old_records, old_problem, 0
    records, problem = _parse_history(current)
    if records is None or old_records is None:  # a newer version wrote one of them: change neither
        return None, problem if records is None else old_problem, 0
    combined, dropped = combine_records_counted(records, old_records)
    if dropped:
        old_problem = "; ".join(p for p in (old_problem, f"at least {dropped} older history records were dropped "
                                            f"when the history of an earlier version was added "
                                            f"(the history keeps at most {MAX_HISTORY_RECORDS} records)") if p)
    return combined, "; ".join(p for p in (problem, old_problem) if p) or None, dropped


def load_history(bv: Any) -> tuple:
    """``(records, problem)`` of :func:`load_history_counted`."""
    records, problem, _dropped = load_history_counted(bv)
    return records, problem


def save_history(bv: Any, records: list) -> None:
    """Store ``records`` (read with :func:`load_history`, plus new ones) under :data:`STATE_KEY`.

    The copy of earlier versions under :data:`LEGACY_HISTORY_KEY` is removed
    afterwards: :func:`load_history` already merged its records into ``records``.
    """
    bv.store_metadata(STATE_KEY, dumps_history(records))
    try:
        if _stored(bv, LEGACY_HISTORY_KEY) is not _ABSENT:
            bv.remove_metadata(LEGACY_HISTORY_KEY)
    except Exception as exc:  # the history is stored; the next load merges the old copy again, without duplicates
        log_warn(f"the merge history of an earlier version could not be removed: {exc}")


def record_for(merged: StructDef, plan: RewritePlan, policy: str, conflicts: int, result: ApplyResult,
               time: str = "", *, reconciled: int = 0) -> MergeRecord:
    """The history entry of a merge; ``conflicts`` counts real conflicts, ``reconciled`` the lossless ones."""
    return MergeRecord(
        plan.target,
        [name for name, _ in plan.substitutions][:256],
        policy,
        merged.size,
        len(merged.data_members),
        conflicts,
        min(result.total, 500000),
        list(result.removed)[:256],
        time,
        reconciled,
    )
