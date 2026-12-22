"""Plan the type substitutions that follow a merge.

After ``struct_2`` and ``struct_7`` are merged into ``Foo``, every place that refers
to the old names must refer to ``Foo`` instead: members and base structures of
other structures, typedefs, global (data) variables, function parameters, return
types, call-site type adjustments and local variables, including references
through pointers, arrays, function pointers and inline structures.
:func:`build_rewrite_plan` lists those places as :class:`RewriteSite` objects
together with the ``(old, new)`` substitutions. One plan can cover several merges
at once (a structure and the duplicate structures it refers to).

The plan is refused (:class:`RewriteError`) when a merged structure would contain
itself by value, directly or through other types (it could not have a finite
size), or when one of the merged structures inherits from another (a class cannot
be merged with its own base).

Places that embed a merged structure by value and would grow into the next
member, data variable or stack variable are marked with a ``problem``.
"""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Callable, Iterable, Optional

from .checks import check_int, check_text, poll_cancelled
from .errors import ModelError, RewriteError
from .limits import (
    MAX_KEY_ITEMS,
    MAX_MERGE_INPUTS,
    MAX_MERGE_UNITS,
    MAX_NAME_LENGTH,
    MAX_SITES,
    MAX_STRUCT_SIZE,
    MAX_TEXT_LENGTH,
    MAX_TYPE_TEXT_LENGTH,
    MAX_USAGES,
)
from .models import StructDef, structdef_to_expr
from .naming import replace_type_names
from .typeexpr import KIND_STRUCT, KIND_UNION, Field, TypeExpr, references, render, substitute
from .typegraph import NamedType, TypeGraph

__all__ = [
    "SITE_BASE",
    "SITE_CALL",
    "SITE_DATA_VAR",
    "SITE_KINDS",
    "SITE_MEMBER",
    "SITE_PARAMETER",
    "SITE_RETURN",
    "SITE_TYPEDEF",
    "SITE_VARIABLE",
    "USAGE_KINDS",
    "ApplyResult",
    "RewritePlan",
    "RewriteSite",
    "Usage",
    "build_rewrite_plan",
    "rewrite_graph",
    "rewrite_usages",
]

SITE_MEMBER = "member"
SITE_BASE = "base"
SITE_TYPEDEF = "typedef"
SITE_DATA_VAR = "data_var"
SITE_RETURN = "return"
SITE_PARAMETER = "parameter"
SITE_CALL = "call"
SITE_VARIABLE = "variable"
SITE_KINDS = (
    SITE_MEMBER, SITE_BASE, SITE_TYPEDEF, SITE_DATA_VAR, SITE_RETURN, SITE_PARAMETER, SITE_CALL, SITE_VARIABLE,
)
USAGE_KINDS = (SITE_DATA_VAR, SITE_RETURN, SITE_PARAMETER, SITE_CALL, SITE_VARIABLE)
_KIND_ORDER = MappingProxyType({kind: index for index, kind in enumerate(SITE_KINDS)})


def _check_key(key: Any) -> tuple:
    if not isinstance(key, tuple) or len(key) > MAX_KEY_ITEMS:
        raise ModelError(f"a usage key is a tuple of at most {MAX_KEY_ITEMS} items")
    for item in key:
        if isinstance(item, bool) or not isinstance(item, (int, str)):
            raise ModelError("usage key items must be int or str")
        if isinstance(item, str) and len(item) > MAX_NAME_LENGTH:
            raise ModelError("usage key text is too long")
    return key


@dataclass(frozen=True)
class Usage:
    """A typed location outside the type list: a data variable, parameter, return value,
    call-site type adjustment or local variable.

    ``key`` is an opaque tuple of ints/strings that the caller uses to find the
    location again; ``display`` is the tool's own text for the type. ``address``
    is where the location is (-1 when it has none). ``room`` is the number of
    bytes the location can grow to before it reaches ``neighbor`` (-1: unknown).
    """

    kind: str
    owner: str
    location: str
    key: tuple
    type: TypeExpr
    display: str = ""
    address: int = -1
    room: int = -1
    neighbor: str = ""

    def __post_init__(self) -> None:
        if self.kind not in USAGE_KINDS:
            raise ModelError(f"unknown usage kind {self.kind!r}")
        check_text(self.owner, "usage owner", MAX_NAME_LENGTH)
        check_text(self.location, "usage location", MAX_TEXT_LENGTH)
        _check_key(self.key)
        if not isinstance(self.type, TypeExpr):
            raise ModelError("a usage needs a TypeExpr")
        check_text(self.display, "usage type text", MAX_TYPE_TEXT_LENGTH)
        check_int(self.address, "usage address", -1, (1 << 64) - 1)
        check_int(self.room, "usage room", -1, MAX_STRUCT_SIZE)
        check_text(self.neighbor, "usage neighbor", MAX_TEXT_LENGTH)


@dataclass(frozen=True)
class RewriteSite:
    """One place whose type must change."""

    kind: str
    owner: str
    location: str
    key: tuple
    old_type: str
    new_type: str
    names: tuple
    """Old type names referenced at this place."""
    by_value: bool
    """True when an old structure is embedded (not only pointed to)."""
    size_delta: int
    """Change in bytes of the embedded size (0 when unchanged or unknown)."""
    address: int = -1
    """Address of the place (-1 when it has none, e.g. a member of a structure)."""
    problem: str = ""
    """Why the new size does not fit (it would overlap a neighbour); empty when it fits."""


@dataclass(frozen=True)
class RewritePlan:
    """Substitutions ``(old_type_name, new_type_name)`` and every place they apply to."""

    target: str
    substitutions: list = field(default_factory=list)
    sites: list = field(default_factory=list)
    removals: list = field(default_factory=list)
    """Old type names that are no longer needed after the rewrite."""
    warnings: list = field(default_factory=list)
    units: list = field(default_factory=list)
    """``(target, [old names])`` for every merge the plan covers, the chosen merge first."""
    keep_reasons: list = field(default_factory=list)
    """Why the old types will not be removed (empty when they will be)."""
    embeds: list = field(default_factory=list)
    """Places that embed a kept structure by value whose size changes (they keep their type)."""

    def sites_of(self, kind: str) -> list:
        return [site for site in self.sites if site.kind == kind]

    def counts(self) -> dict:
        result = {kind: 0 for kind in SITE_KINDS}
        for site in self.sites:
            result[site.kind] += 1
        return result

    @property
    def mapping(self) -> dict:
        return dict(self.substitutions)

    @property
    def resized(self) -> list:
        """Places that embed a merged or kept structure whose size changes."""
        return [site for site in self.sites + self.embeds if site.by_value and site.size_delta]

    @property
    def problems(self) -> list:
        """Places whose new size would overlap a neighbouring member or variable."""
        return [site for site in self.sites + self.embeds if site.problem]


@dataclass
class ApplyResult:
    """What applying a plan changed (filled by the Binary Ninja adapter)."""

    retyped: dict = field(default_factory=dict)
    """Number of retyped places per site kind."""
    unchanged: int = 0
    """Places that already had the new type."""
    skipped: list = field(default_factory=list)
    """Places that could not be retyped, with the reason."""
    removed: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    kept: list = field(default_factory=list)
    """Old types that were not removed."""
    keep_reasons: list = field(default_factory=list)
    """Why they were kept."""
    followed: int = 0
    """References to the kept structure moved to its new type id."""

    @property
    def total(self) -> int:
        return sum(self.retyped.values())


def _sources(names: Iterable[str], target: str) -> list:
    if isinstance(names, str):
        raise RewriteError("source names must be a list of names")
    result: dict[str, None] = {}
    try:
        items = list(names)
    except TypeError:
        raise RewriteError("source names must be a list of names") from None
    if len(items) > MAX_MERGE_INPUTS:
        raise RewriteError(f"at most {MAX_MERGE_INPUTS} structures can be merged at once")
    for name in items:
        try:
            check_text(name, "type name", MAX_NAME_LENGTH, allow_empty=False)
        except ModelError as exc:
            raise RewriteError(str(exc)) from None
        if name != target:
            result.setdefault(name, None)
    return list(result)


def _units(merged: StructDef, source_names: Iterable[str], extra: Iterable) -> list:
    units = [(merged, source_names)]
    try:
        units.extend(extra)
    except TypeError:
        raise RewriteError("extra merges must be a list of (StructDef, names) pairs") from None
    if len(units) > MAX_MERGE_UNITS:
        raise RewriteError(f"at most {MAX_MERGE_UNITS} structures can be merged in one operation")
    result = []
    for unit in units:
        if not (isinstance(unit, tuple) and len(unit) == 2 and isinstance(unit[0], StructDef)):
            raise RewriteError("build_rewrite_plan needs the merged StructDef and its source names")
        target = unit[0].name
        if not target.strip():
            raise RewriteError("the merged structure needs a name")
        result.append((unit[0], _sources(unit[1], target)))
    return result


def build_rewrite_plan(
    merged: StructDef,
    source_names: Iterable[str],
    graph: TypeGraph,
    usages: Iterable[Usage] = (),
    *,
    incomplete: Iterable[str] = (),
    extra: Iterable = (),
    kept_usages: Iterable[Usage] = (),
    cancelled: Optional[Callable[[], bool]] = None,
) -> RewritePlan:
    """Plan the rewrite that replaces ``source_names`` with ``merged.name``.

    ``graph`` holds the named types *before* the merge; ``usages`` are the typed
    locations outside it that refer to the merged (old) structures and
    ``kept_usages`` those that refer to the kept ones (they matter when a kept
    structure changes size). ``incomplete`` names types that could not be fully
    examined (they are mentioned in the warnings). ``extra`` lists further merges
    done in the same operation as ``(merged StructDef, source names)`` pairs.
    ``cancelled`` is polled while the types and usages are examined;
    :class:`.errors.Cancelled` is raised when it returns True.
    """
    if not isinstance(merged, StructDef):
        raise RewriteError("build_rewrite_plan needs the merged StructDef")
    if not isinstance(graph, TypeGraph):
        raise RewriteError("build_rewrite_plan needs a TypeGraph")
    units = _units(merged, source_names, extra)
    mapping: dict[str, str] = {}
    new_widths: dict[str, int] = {}
    targets: dict[str, StructDef] = {}
    for unit_merged, old in units:
        target = unit_merged.name
        if target in targets or target in mapping:
            raise RewriteError(f"{target!r} is merged twice in one operation")
        targets[target] = unit_merged
        for name in old:
            if name in mapping or name in targets:
                raise RewriteError(f"{name!r} is merged twice in one operation")
            mapping[name] = target
            new_widths[name] = unit_merged.size
    for target in targets:
        if target in mapping:
            raise RewriteError(f"{target!r} is merged twice in one operation")
    substitutions = [(name, mapping[name]) for name in mapping]
    _check_inheritance(graph, units)
    merged_exprs = {target: structdef_to_expr(struct) for target, struct in targets.items()}
    for target in targets:
        cycle = _find_by_value_cycle(graph, target, merged_exprs, mapping)
        if cycle is not None:
            raise RewriteError(
                f"the merged structure {target!r} would contain itself by value: " + " -> ".join(cycle)
            )

    old_widths = {name: graph.width_of(name) for name in mapping}
    sites: list[RewriteSite] = []
    if mapping:
        for number, named in enumerate(graph):
            poll_cancelled(cancelled, number)
            if named.name in mapping or named.name in targets:
                continue
            _named_sites(named, mapping, old_widths, new_widths, sites)
        count = 0
        for usage in usages:
            poll_cancelled(cancelled, count)
            count += 1
            if count > MAX_USAGES:
                raise RewriteError(f"more than {MAX_USAGES} usages")
            if not isinstance(usage, Usage):
                raise RewriteError(f"usages must be Usage objects, not {type(usage).__name__}")
            site = _site(
                usage.kind, usage.owner, usage.location, usage.key, usage.type, usage.display,
                mapping, old_widths, new_widths, usage.address,
            )
            if site is not None:
                site = _usage_problem(site, usage)
                sites.append(site)
                if len(sites) > MAX_SITES:
                    raise RewriteError(f"more than {MAX_SITES} places refer to the merged structures")
    sites.sort(key=_site_order)
    embeds = _embeds(graph, targets, mapping, kept_usages, cancelled)

    old = list(mapping)
    warnings = []
    missing = [name for name in old if name not in graph]
    if missing:
        warnings.append(
            "not in the type list (references to them are still rewritten): " + ", ".join(missing[:20])
            + (" ..." if len(missing) > 20 else "")
        )
    resized = [site for site in sites + embeds if site.by_value and site.size_delta]
    if resized:
        largest = max(abs(site.size_delta) for site in resized)
        problems = sum(1 for site in resized if site.problem)
        text = (f"{len(resized)} place(s) embed a merged structure by value and change size "
                f"(by up to {largest:#x} bytes)")
        if problems:
            text += f"; {problems} of them would overlap a neighbouring member or variable"
        else:
            text += "; check their layouts"
        warnings.append(text)
    direct = {site.owner for site in sites + embeds if site.kind in (SITE_MEMBER, SITE_BASE, SITE_TYPEDEF)}
    changed = old + [site_name for site_name in targets if _size_change(graph, targets[site_name])]
    indirect = [
        name for name in graph.dependents(changed, by_value_only=True)
        if name not in direct and name not in targets and name not in mapping
    ]
    if indirect and resized:
        warnings.append(
            f"{len(indirect)} other type(s) contain a merged structure by value through other types and "
            "change size too: " + ", ".join(indirect[:20]) + (" ..." if len(indirect) > 20 else "")
        )
    incomplete = sorted(set(incomplete))
    if incomplete:
        warnings.append(
            f"{len(incomplete)} type(s) could not be examined completely and may keep old references: "
            + ", ".join(incomplete[:20]) + (" ..." if len(incomplete) > 20 else "")
        )
    unit_list = [(struct.name, list(names)) for struct, names in units]
    return RewritePlan(merged.name, substitutions, sites, old, warnings, unit_list, [], embeds)


def _size_change(graph: TypeGraph, merged: StructDef) -> int:
    width = graph.width_of(merged.name)
    return 0 if width is None else merged.size - width


def _embeds(graph: TypeGraph, targets: dict, mapping: dict, kept_usages: Iterable[Usage],
            cancelled: Optional[Callable[[], bool]] = None) -> list:
    """Places that embed a kept structure by value whose merged size differs from its old one."""
    deltas = {name: _size_change(graph, struct) for name, struct in targets.items()}
    deltas = {name: delta for name, delta in deltas.items() if delta}
    if not deltas:
        return []
    old_widths = {name: graph.width_of(name) for name in deltas}
    new_widths = {name: targets[name].size for name in deltas}
    identity = {name: name for name in deltas}
    embeds: list[RewriteSite] = []
    for number, named in enumerate(graph):
        poll_cancelled(cancelled, number)
        if named.name in targets or named.name in mapping:
            continue
        found: list[RewriteSite] = []
        _named_sites(named, identity, old_widths, new_widths, found)
        embeds.extend(_as_embed(site) for site in found if site.by_value and site.size_delta)
    count = 0
    for usage in kept_usages:
        poll_cancelled(cancelled, count)
        count += 1
        if count > MAX_USAGES:
            raise RewriteError(f"more than {MAX_USAGES} usages")
        if not isinstance(usage, Usage):
            raise RewriteError(f"usages must be Usage objects, not {type(usage).__name__}")
        site = _site(
            usage.kind, usage.owner, usage.location, usage.key, usage.type, usage.display,
            identity, old_widths, new_widths, usage.address,
        )
        if site is not None and site.by_value and site.size_delta:
            embeds.append(_usage_problem(_as_embed(site), usage))
        if len(embeds) > MAX_SITES:
            raise RewriteError(f"more than {MAX_SITES} places embed the kept structures")
    embeds.sort(key=_site_order)
    return embeds


def _as_embed(site: RewriteSite) -> RewriteSite:
    """``site`` as a place that keeps its type (``new_type`` equals ``old_type``)."""
    return RewriteSite(
        site.kind, site.owner, site.location, site.key, site.old_type, site.old_type, site.names,
        site.by_value, site.size_delta, site.address, site.problem,
    )


def _check_inheritance(graph: TypeGraph, units: list) -> None:
    """Refuse merges in which one structure inherits from another one of the same merge."""
    for unit_merged, old in units:
        names = [unit_merged.name] + list(old)
        members = set(names)
        for name in names:
            ancestors = set(graph.ancestors(name))
            ancestors.update(base.name for base in (unit_merged.bases if name == unit_merged.name else ()))
            related = sorted((ancestors & members) - {name})
            if related:
                raise RewriteError(
                    f"{name!r} inherits from {related[0]!r}; a structure cannot be merged with its own base structure"
                )


def _find_by_value_cycle(graph: TypeGraph, target: str, merged_exprs: dict, mapping: dict) -> Optional[list]:
    """A by-value path from the merged structure back to itself, in the graph after the merge.

    The successors of every type are renamed by ``mapping``, so the removed (old)
    types are never visited; the successors of merged structures come from their
    merged definitions (base structures count as embedded).
    """

    def successors(name: str) -> list:
        expr = merged_exprs.get(name)
        if expr is not None:
            return [mapping.get(ref.name, ref.name) for ref in references(expr) if ref.by_value]
        return graph.by_value_names(name, mapping)

    return graph.find_cycle(target, successors)


def _named_sites(
    named: NamedType, mapping: dict, old_widths: dict, new_widths: dict, sites: list
) -> None:
    definition = named.definition
    if named.is_aggregate and definition.kind in (KIND_STRUCT, KIND_UNION):
        fields = definition.fields
        lookup: list = []
        """The :class:`_FieldIndex` of ``fields``, built when a grown member first needs it."""
        for index, item in enumerate(fields):
            kind = SITE_BASE if item.base else SITE_MEMBER
            label = f"base @ {item.offset:#x}" if item.base else f"{item.name or '(unnamed)'} @ {item.offset:#x}"
            site = _site(
                kind, named.name, label, (named.name, index, item.offset, item.name), item.type, item.display,
                mapping, old_widths, new_widths,
            )
            if site is not None:
                sites.append(_member_problem(site, named, index, lookup))
        return
    site = _site(
        SITE_TYPEDEF, named.name, named.name, (named.name,), definition, "",
        mapping, old_widths, new_widths,
    )
    if site is not None:
        sites.append(site)


class _FieldIndex:
    """The sized fields of one structure ordered by offset, to find the fields a grown member reaches.

    ``ends[k]`` is the largest end of the first ``k`` fields in that order, and
    ``table`` answers "smallest field index among positions ``lo..hi-1``" in
    constant time (a sparse table over the order).
    """

    __slots__ = ("offsets", "ends", "table")

    def __init__(self, fields: tuple) -> None:
        sized = sorted((item.offset, index) for index, item in enumerate(fields) if item.type.width)
        self.offsets = [offset for offset, _ in sized]
        self.ends = [0]
        for offset, index in sized:
            self.ends.append(max(self.ends[-1], offset + fields[index].type.width))
        order = [index for _, index in sized]
        table = [order]
        span = 1
        while 2 * span <= len(order):
            previous = table[-1]
            table.append([min(previous[k], previous[k + span]) for k in range(len(order) - 2 * span + 1)])
            span *= 2
        self.table = table

    def smallest(self, lo: int, hi: int) -> int:
        """The smallest field index among the positions ``lo`` to ``hi - 1`` (``lo < hi``)."""
        level = (hi - lo).bit_length() - 1
        row = self.table[level]
        return min(row[lo], row[hi - (1 << level)])


def _first_overlap(fields: tuple, index: int, start: int, end: int, lookup: list) -> Optional[int]:
    """The smallest index of a sized field other than ``index`` that overlaps ``[start, end)``, or None."""
    if not lookup:
        lookup.append(_FieldIndex(fields))
    found: _FieldIndex = lookup[0]
    position = bisect_left(found.offsets, start)
    if found.ends[position] > start:
        # A field that starts before the grown part reaches into it (the members overlap already):
        # look at every field.
        for other_index, other in enumerate(fields):
            if other_index == index or not other.type.width:
                continue
            if other.offset < end and start < other.offset + other.type.width:
                return other_index
        return None
    # Otherwise exactly the sized fields that start inside [start, end) overlap it (``index`` ends at start).
    stop = bisect_left(found.offsets, end, position)
    if stop == position:
        return None
    return found.smallest(position, stop)


def _member_problem(site: RewriteSite, named: NamedType, index: int, lookup: Optional[list] = None) -> RewriteSite:
    """``site`` with a problem when the grown member would overlap another one or the end.

    ``lookup`` caches the owner's :class:`_FieldIndex` between the members of one structure.
    """
    if not site.by_value or site.size_delta <= 0:
        return site
    fields = named.definition.fields
    item = fields[index]
    width = item.type.width
    if not width:
        return site  # the old size is unknown, so where it ends is unknown too
    start = item.offset + width
    end = start + site.size_delta
    if named.definition.kind == KIND_STRUCT:
        other_index = _first_overlap(fields, index, start, end, [] if lookup is None else lookup)
        if other_index is not None:
            other = fields[other_index]
            what = "the base structure" if other.base else f"{other.name or '(unnamed)'}"
            problem = f"would grow into {what} at {other.offset:#x} of {named.name}"
            return _with_problem(site, problem)
    container = named.width or named.definition.width
    if container and end > container:
        return _with_problem(site, f"would grow past the end of {named.name} ({container:#x} bytes)")
    return site


def _usage_problem(site: RewriteSite, usage: Usage) -> RewriteSite:
    if not site.by_value or site.size_delta <= 0 or usage.room < 0 or not usage.type.width:
        return site
    grown = usage.type.width + site.size_delta
    if grown <= usage.room:
        return site
    neighbor = f" before {usage.neighbor}" if usage.neighbor else ""
    return _with_problem(site, f"would grow to {grown:#x} bytes, but only {usage.room:#x} bytes are free{neighbor}")


def _with_problem(site: RewriteSite, problem: str) -> RewriteSite:
    text = problem if len(problem) <= MAX_TEXT_LENGTH else problem[: MAX_TEXT_LENGTH - 3] + "..."
    return RewriteSite(
        site.kind, site.owner, site.location, site.key, site.old_type, site.new_type, site.names,
        site.by_value, site.size_delta, site.address, text,
    )


def _site(
    kind: str,
    owner: str,
    location: str,
    key: tuple,
    expr: TypeExpr,
    display: str,
    mapping: dict,
    old_widths: dict,
    new_widths: dict,
    address: int = -1,
) -> Optional[RewriteSite]:
    names: dict[str, None] = {}
    by_value = False
    delta = 0
    for ref in references(expr):
        if ref.name not in mapping:
            continue
        names.setdefault(ref.name, None)
        if ref.by_value:
            by_value = True
            width = old_widths.get(ref.name)
            if width is not None:
                delta += ref.multiplicity * (new_widths[ref.name] - width)
    if not names:
        return None
    if display:
        old_text = display
        new_text = replace_type_names(display, mapping, clip=True)  # report text only
    else:
        old_text = render(expr)
        new_text = render(substitute(expr, mapping))
    return RewriteSite(kind, owner, location, key, old_text, new_text, tuple(names), by_value, delta, address)


def _site_order(site: RewriteSite) -> tuple:
    key = tuple((0, item, "") if isinstance(item, int) else (1, 0, item) for item in site.key)
    return (_KIND_ORDER[site.kind], site.owner, key, site.location)


def rewrite_graph(graph: TypeGraph, plan: RewritePlan, merged: StructDef, *others: StructDef) -> TypeGraph:
    """The graph after the plan: old types removed, the targets replaced, references renamed.

    ``others`` are the further merged structures of a plan that covers several merges.
    """
    if not isinstance(graph, TypeGraph) or not isinstance(plan, RewritePlan) or not isinstance(merged, StructDef):
        raise RewriteError("rewrite_graph needs a TypeGraph, a RewritePlan and the merged StructDef")
    if merged.name != plan.target:
        raise RewriteError("the plan was made for a different structure")
    targets = {merged.name: merged}
    for other in others:
        if not isinstance(other, StructDef):
            raise RewriteError("rewrite_graph needs StructDef objects")
        targets[other.name] = other
    mapping = plan.mapping
    removed = set(plan.removals)
    result = TypeGraph()
    placed: set[str] = set()
    for named in graph:
        if named.name in removed:
            continue
        if named.name in targets:
            result.add(_target_type(targets[named.name], mapping))
            placed.add(named.name)
            continue
        definition = substitute(named.definition, mapping)
        if definition.kind in (KIND_STRUCT, KIND_UNION):
            definition = _redisplay(definition, mapping)
        result.add(NamedType(named.name, named.kind, definition, named.width))
    for name, struct in targets.items():
        if name not in placed:
            result.add(_target_type(struct, mapping))
    return result


def _target_type(merged: StructDef, mapping: dict) -> NamedType:
    expr = substitute(structdef_to_expr(merged), mapping)
    kind = "union" if merged.is_union else "struct"
    return NamedType(merged.name, kind, expr, merged.size)


def _redisplay(definition: TypeExpr, mapping: dict) -> TypeExpr:
    fields = [
        Field(f.name, f.offset, f.type, replace_type_names(f.display, mapping, clip=True), f.base)
        for f in definition.fields
    ]
    if definition.kind == KIND_UNION:
        return TypeExpr.union(fields, definition.width)
    return TypeExpr.struct(fields, definition.width)


def rewrite_usages(usages: Iterable[Usage], plan: RewritePlan) -> list:
    """``usages`` with the plan's substitutions applied to their types."""
    mapping = plan.mapping
    result = []
    for usage in usages:
        if not isinstance(usage, Usage):
            raise RewriteError(f"usages must be Usage objects, not {type(usage).__name__}")
        result.append(
            Usage(
                usage.kind,
                usage.owner,
                usage.location,
                usage.key,
                substitute(usage.type, mapping),
                replace_type_names(usage.display, mapping, clip=True),
                usage.address,
                usage.room,
                usage.neighbor,
            )
        )
    return result
