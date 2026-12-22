"""Merge several definitions of one structure into a single definition.

Algorithm
---------
1. Padding members are dropped; they are gaps, not data. Filler members of the
   kept (first) structure are restored where no other member claims their bytes.
2. References to any of the merged structures are renamed to the result's name,
   so ``struct_1* next`` and ``struct_2* next`` are the same member. ``aliases``
   adds further renames (structures that are merged in the same operation).
3. Members of the other inputs that fall into a base structure (C++ inheritance)
   of the kept structure are compared with the inherited members and never added
   as members of their own. Base structures of the other inputs are reported.
4. Members of all inputs are grouped into *clusters*: maximal runs of members
   whose bits overlap (bit fields occupy only their bits). Members in different
   clusters never disagree.
5. Inside a cluster every input contributes its members as one *alternative*.
   Alternatives with the same layout and the same canonical types (typedefs
   resolved, see :mod:`.canon`) are one *variant*; their names are reconciled (a
   real name beats a generated ``field_N`` name, then the earlier input wins) and
   the most informative spelling of the type is kept (``DWORD`` over
   ``uint32_t``).
6. Variants that describe the same bytes once inline structures are expanded
   (``struct { int x; int y; } pos`` and ``int x; int y;``) are one variant. When
   every variant is one inline structure or union of the same kind and span, the
   inline definitions are merged member by member (recursively).
7. With one variant the cluster is settled. Otherwise an individual decision
   (``decisions``) or the policy decides: ``PREFER_NAMED`` and ``PREFER_WIDER``
   rank the variants (ties go to the more specific types, see :mod:`.typerank`,
   then to the earlier input), keep the winner and then add every member of the
   other variants that does not overlap a kept member; ``UNION_ON_CONFLICT``
   replaces the cluster with an inline union that has one alternative per variant.
8. Zero-size members (flexible arrays) are kept unless they fall inside another
   member; duplicate names are made unique; gaps become padding members.

Every disagreement is reported as a :class:`MergeConflict` (with the inputs the
two members came from); those that lose nothing (a real name replacing a
generated one, another spelling of the same type, the same bytes written inline
or out, inline definitions merged member by member) are marked ``reconciled``. Every place where a different outcome can be chosen is
reported as a :class:`ClusterChoice` when a ``choices`` list is passed. The result
is a deterministic function of the inputs, the policy and the decisions.
"""

from __future__ import annotations

import enum
import hashlib
import re
from bisect import bisect_left, bisect_right
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Any, Iterable, Mapping, Optional

from .canon import TypeCanon, alias_member, classify, flat_key, layout_key, shape_key
from .checks import check_text
from .errors import MergeError, ModelError
from .limits import (
    MAX_CHOICE_LABEL,
    MAX_MEMBERS,
    MAX_MERGE_INPUTS,
    MAX_NAME_LENGTH,
    MAX_NESTING_DEPTH,
    MAX_TOTAL_MEMBERS,
    MAX_TYPE_TEXT_LENGTH,
)
from .models import (
    CONFLICT_BASE,
    CONFLICT_DUPLICATE_NAME,
    CONFLICT_INLINE,
    CONFLICT_LAYOUT,
    CONFLICT_NAME,
    CONFLICT_TYPE,
    BaseRef,
    Member,
    MergeConflict,
    StructDef,
)
from .naming import is_auto_member_name, is_auto_struct_name, padding_name, unique_name
from .typeexpr import KIND_LEAF, TypeExpr
from .typerank import type_specificity

__all__ = [
    "CHOICE_NAME",
    "CHOICE_VARIANT",
    "ClusterChoice",
    "MergePolicy",
    "choose_struct_name",
    "merge_structs",
    "render_aggregate",
]

CHOICE_VARIANT = "variant"
"""Which of several disagreeing variants is kept (or all of them, in a union)."""
CHOICE_NAME = "name"
"""Which of several real names is kept for one member."""


class MergePolicy(enum.Enum):
    """How a conflict between overlapping members is resolved."""

    PREFER_NAMED = "prefer_named"
    """Keep the variant with the most real (not ``field_N``) names."""
    PREFER_WIDER = "prefer_wider"
    """Keep the variant with the widest member."""
    UNION_ON_CONFLICT = "union_on_conflict"
    """Keep every variant inside an inline union."""

    @property
    def label(self) -> str:
        return _LABELS[self]

    @classmethod
    def coerce(cls, value: Any) -> "MergePolicy":
        """Accept a policy, its value (``"prefer_named"``) or its name (``"PREFER_NAMED"``)."""
        if isinstance(value, cls):
            return value
        if isinstance(value, str):
            text = value.strip()
            for policy in cls:
                if text == policy.value or text.upper() == policy.name:
                    return policy
        raise MergeError(f"unknown merge policy {value!r}")


_LABELS = MappingProxyType({
    MergePolicy.PREFER_NAMED: "Prefer named members",
    MergePolicy.PREFER_WIDER: "Prefer wider members",
    MergePolicy.UNION_ON_CONFLICT: "Union on conflict",
})


@dataclass(frozen=True)
class ClusterChoice:
    """A place where the merge can keep something else than the policy chose.

    ``key`` identifies the place (pass ``{key: index}`` as ``decisions`` to pick
    ``options[index]``); it depends only on the inputs, not on the policy.
    ``offset`` is the byte offset in the merged structure. For a ``variant``
    choice the last option is "keep all of them in a union".
    """

    key: tuple
    offset: int
    kind: str
    options: tuple
    default: int
    """The option the policy picks."""
    chosen: int
    """The option the merge used (``default`` unless a decision picked another)."""
    member: str = ""
    """The member the choice is about (empty for unnamed or several members)."""


class _Entry:
    """A member of one input: the original and the form used for the result."""

    __slots__ = ("source", "member", "original")

    def __init__(self, source: int, member: Member, original: Member) -> None:
        self.source = source
        self.member = member
        self.original = original


class _Variant:
    """Alternatives (one per input) that agree on layout and canonical types.

    After :func:`_reconcile_names`, ``members`` holds the variant's members (with
    the chosen names and type spellings), ``originals`` the input members they were
    taken from and ``sources`` the inputs those came from.
    """

    __slots__ = ("alternatives", "members", "originals", "sources", "first_source", "key")

    def __init__(self, alternative: list, key: tuple) -> None:
        self.alternatives: list[list[_Entry]] = [alternative]
        self.members: list[Member] = []
        self.originals: list[Member] = []
        self.sources: list[int] = []
        self.first_source = alternative[0].source
        self.key = key


class _Ctx:
    """Settings and outputs shared by one merge (and the merges of inline structures inside it)."""

    __slots__ = ("policy", "canon", "conflicts", "decisions", "choices", "labels", "path", "base")

    def __init__(
        self,
        policy: MergePolicy,
        canon: TypeCanon,
        decisions: Mapping,
        choices: Optional[list],
        labels: list,
        path: tuple = (),
        base: int = 0,
    ) -> None:
        self.policy = policy
        self.canon = canon
        self.conflicts: list[MergeConflict] = []
        self.decisions = decisions
        self.choices = choices
        self.labels = labels
        self.path = path
        self.base = base

    def child(self, labels: list, bit_start: int, offset: int) -> "_Ctx":
        return _Ctx(
            self.policy, self.canon, self.decisions, self.choices, labels,
            self.path + (bit_start,), self.base + offset,
        )

    def decision(self, key: tuple, count: int) -> Optional[int]:
        value = self.decisions.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < count:
            return None
        return value

    def record(self, choice: ClusterChoice) -> None:
        if self.choices is not None:
            self.choices.append(choice)

    def conflict(self, offset: int, a: Member, b: Member, resolution: str, kind: str, source_a: int,
                 source_b: int, reconciled: bool = False) -> None:
        self.conflicts.append(MergeConflict(offset, a, b, _clip(resolution), kind, source_a, source_b, reconciled))


def _clip(text: str) -> str:
    return text if len(text) <= 4000 else text[:3997] + "..."


def choose_struct_name(names: Iterable[str]) -> str:
    """The first name that is not generated (``struct_3``); else the first non-empty name."""
    fallback = ""
    for name in names:
        if not isinstance(name, str) or not name.strip():
            continue
        if not is_auto_struct_name(name):
            return name
        if not fallback:
            fallback = name
    return fallback


def merge_structs(
    structs: Iterable[StructDef],
    policy: Any = MergePolicy.PREFER_NAMED,
    *,
    name: Optional[str] = None,
    aliases: Optional[Mapping[str, str]] = None,
    canon: Optional[TypeCanon] = None,
    inherited: Iterable[Member] = (),
    decisions: Optional[Mapping] = None,
    choices: Optional[list] = None,
) -> tuple:
    """Merge ``structs`` into one :class:`StructDef`; returns ``(merged, conflicts)``.

    The first structure is the one that is kept: it decides the result's kind and
    base structures. ``name`` is the result's name (default:
    :func:`choose_struct_name` of the inputs). The result is as large as the
    largest input. Unions can only be merged with unions; their distinct members
    are collected and ``policy`` is not used.

    ``aliases`` renames further referenced types (``{"struct_8": "struct_3"}``
    when those are merged in the same operation); ``canon`` compares types (a
    :class:`TypeCanon` with the view's type graph resolves typedefs);
    ``inherited`` lists the members the first structure inherits from its base
    structures (offsets inside the first structure); ``decisions`` maps
    :attr:`ClusterChoice.key` values to option indices; ``choices``, when given,
    receives every :class:`ClusterChoice`.
    """
    sources = _validate(structs)
    policy = MergePolicy.coerce(policy)
    if canon is None:
        canon = TypeCanon()
    elif not isinstance(canon, TypeCanon):
        raise MergeError(f"canon must be a TypeCanon, not {type(canon).__name__}")
    if name is None:
        out_name = choose_struct_name(s.name for s in sources)
    else:
        try:
            out_name = check_text(name, "merged structure name", MAX_NAME_LENGTH)
        except ModelError as exc:
            raise MergeError(str(exc)) from None
    alias_map = _alias_map(aliases)
    alias_map.update({s.name: out_name for s in sources if s.name and s.name != out_name})
    if decisions is None:
        decisions = {}
    elif not isinstance(decisions, Mapping):
        raise MergeError("decisions must be a mapping of choice keys to option indices")
    if choices is not None and not isinstance(choices, list):
        raise MergeError("choices must be a list")
    inherited_members = _inherited(inherited)
    labels = [s.name or f"input {index + 1}" for index, s in enumerate(sources)]
    ctx = _Ctx(policy, canon, decisions, choices, labels)
    merged = _merge(sources, out_name, alias_map, ctx, inherited_members)
    return merged, ctx.conflicts


# --------------------------------------------------------------------- input


def _validate(structs: Iterable[StructDef]) -> list:
    if isinstance(structs, (str, bytes, StructDef)):
        raise MergeError("merge_structs needs a list of StructDef objects")
    try:
        sources = list(structs)
    except TypeError:
        raise MergeError("merge_structs needs a list of StructDef objects") from None
    if not sources:
        raise MergeError("nothing to merge")
    if len(sources) > MAX_MERGE_INPUTS:
        raise MergeError(f"at most {MAX_MERGE_INPUTS} structures can be merged at once")
    total = 0
    for struct in sources:
        if not isinstance(struct, StructDef):
            raise MergeError(f"merge_structs needs StructDef objects, not {type(struct).__name__}")
        total += len(struct.members)
    if total > MAX_TOTAL_MEMBERS:
        raise MergeError(f"the structures have more than {MAX_TOTAL_MEMBERS} members together")
    return sources


def _alias_map(aliases: Optional[Mapping[str, str]]) -> dict:
    if aliases is None:
        return {}
    if not isinstance(aliases, Mapping):
        raise MergeError("aliases must be a mapping of type names")
    result = {}
    for old, new in aliases.items():
        if not isinstance(old, str) or not isinstance(new, str) or len(old) > MAX_NAME_LENGTH or len(new) > MAX_NAME_LENGTH:
            raise MergeError("aliases must map type names to type names")
        if old and new and old != new:
            result[old] = new
    return result


def _inherited(inherited: Iterable[Member]) -> list:
    if isinstance(inherited, (str, bytes, Member)):
        raise MergeError("inherited must be a list of Member objects")
    try:
        members = list(inherited)
    except TypeError:
        raise MergeError("inherited must be a list of Member objects") from None
    if len(members) > MAX_TOTAL_MEMBERS:
        raise MergeError(f"more than {MAX_TOTAL_MEMBERS} inherited members")
    for member in members:
        if not isinstance(member, Member):
            raise MergeError(f"inherited members must be Member objects, not {type(member).__name__}")
    return members


def _order(member: Member) -> tuple:
    return (member.offset, member.bit_position, member.size, member.is_padding, member.name, member.type_str)


def _collect(sources: list, aliases: dict) -> list:
    entries = []
    for source, struct in enumerate(sources):
        indexed = [(index, m) for index, m in enumerate(struct.members) if not m.is_padding]
        indexed.sort(key=lambda pair: (_order(pair[1]), pair[0]))
        for index, original in indexed:
            try:
                renamed = alias_member(original, aliases)
            except ModelError as exc:  # never store a clipped type text
                raise MergeError(f"the type of {original.name} in {struct.name} cannot be renamed: {exc}") from None
            member = replace(renamed, origin=(source, index))
            entries.append(_Entry(source, member, original))
    return entries


def _merge(sources: list, out_name: str, aliases: dict, ctx: _Ctx, inherited: list) -> StructDef:
    unions = [s.is_union for s in sources]
    if any(unions) and not all(unions):
        raise MergeError("unions can only be merged with unions")
    entries = _collect(sources, aliases)
    size = max(s.size for s in sources)
    if all(unions):
        members = _merge_union_members(sources, entries, ctx)
        members = _dedupe_names(sorted(members, key=_order), ctx, by_offset=False)
        return StructDef(out_name, size, members, True)

    kept_bases = tuple(
        BaseRef(aliases.get(base.name, base.name), base.offset, base.width) for base in sources[0].bases
    )
    _report_other_bases(sources, aliases, kept_bases, ctx)
    entries = _without_inherited(entries, sources, kept_bases, inherited, ctx)
    sized = [e for e in entries if e.member.size > 0]
    markers = [e for e in entries if e.member.size == 0]
    chosen: list[Member] = []
    for cluster in _clusters(sized):
        chosen.extend(_resolve_cluster(cluster, ctx))
    chosen.extend(_resolve_markers(markers, chosen, ctx))
    members = _dedupe_names(sorted(chosen, key=_order), ctx, by_offset=True)
    kept_pads = [
        replace(m, origin=(0, index)) for index, m in enumerate(sources[0].members) if m.is_padding and m.size > 0
    ]
    padded = _with_padding(members, size, kept_pads)
    if len(padded) > MAX_MEMBERS:
        # Generated filler is not written back (only data members and the kept
        # structure's own filler are); it must not make a valid merge fail.
        padded = _with_padding(members, size, kept_pads, generate=False)
    return StructDef(out_name, size, padded, False, kept_bases)


def _clusters(entries: list) -> list:
    """Maximal groups of entries whose bit ranges overlap (members have size > 0)."""
    ordered = sorted(entries, key=lambda e: (e.member.bit_start, e.source))
    clusters: list[list[_Entry]] = []
    current: list[_Entry] = []
    end = -1
    for entry in ordered:
        if current and entry.member.bit_start < end:
            current.append(entry)
            end = max(end, entry.member.bit_end)
        else:
            if current:
                clusters.append(current)
            current = [entry]
            end = entry.member.bit_end
    if current:
        clusters.append(current)
    return clusters


# ------------------------------------------------------------- inheritance


def _base_member(base: BaseRef) -> Member:
    label = f"(base) {base.name}"
    return Member(base.offset, label[:MAX_NAME_LENGTH], base.name, base.width)


def _report_other_bases(sources: list, aliases: dict, kept_bases: tuple, ctx: _Ctx) -> None:
    kept = {(base.name, base.offset) for base in kept_bases}
    by_offset = {base.offset: base for base in kept_bases}
    for source in range(1, len(sources)):
        for base in sources[source].bases:
            name = aliases.get(base.name, base.name)
            if (name, base.offset) in kept:
                continue
            other = by_offset.get(base.offset)
            kept_member = _base_member(other) if other is not None else Member(base.offset, "(no base structure)", "", 0)
            ctx.conflict(
                base.offset,
                kept_member,
                _base_member(base),
                f"dropped the base structure {_quote(base.name)} of {_quote(ctx.labels[source])}; "
                "the kept structure keeps its own base structures",
                CONFLICT_BASE,
                0 if other is not None else -1,
                source,
            )


def _without_inherited(entries: list, sources: list, kept_bases: tuple, inherited: list, ctx: _Ctx) -> list:
    """Drop members of the other inputs that lie inside a base structure of the kept structure."""
    regions = [(8 * base.offset, 8 * base.end, base) for base in kept_bases if base.width > 0]
    if not regions:
        return entries
    result = []
    for entry in entries:
        member = entry.member
        if entry.source == 0:
            result.append(entry)
            continue
        start, stop = member.bit_start, max(member.bit_end, member.bit_start + 1)
        region = next((r for r in regions if start < r[1] and r[0] < stop), None)
        if region is None:
            result.append(entry)
            continue
        match = next((h for h in inherited if layout_key(h) == layout_key(member)), None)
        if match is not None:
            kind = classify(match, member, ctx.canon)
            if kind == CONFLICT_NAME and match.name == member.name:
                continue  # the inherited member itself; nothing is lost
            if kind == CONFLICT_NAME:
                text = f"kept the inherited name {_quote(match.name)}, dropped {_quote(member.name)}"
            else:
                text = f"kept the inherited member {_quote(match.name)}, dropped {_quote(member.name)}"
            ctx.conflict(member.offset, match, entry.original, text, kind, -1, entry.source,
                         kind == CONFLICT_NAME and is_auto_member_name(member.name))
            continue
        overlapping = next((h for h in inherited if h.overlaps(member)), None)
        base = region[2]
        if overlapping is not None:
            text = (f"kept the inherited member {_quote(overlapping.name)} of {_quote(base.name)}, "
                    f"dropped {_quote(member.name)}")
            ctx.conflict(member.offset, overlapping, entry.original, text, CONFLICT_LAYOUT, -1, entry.source)
        else:
            text = f"dropped {_quote(member.name)}: it lies inside the base structure {_quote(base.name)}"
            ctx.conflict(member.offset, _base_member(base), entry.original, text, CONFLICT_LAYOUT, 0, entry.source)
    return result


# ------------------------------------------------------------------- clusters


def _alternatives(cluster: list) -> list:
    by_source: dict[int, list[_Entry]] = {}
    for entry in cluster:
        by_source.setdefault(entry.source, []).append(entry)
    result = []
    for source in sorted(by_source):
        result.append(sorted(by_source[source], key=lambda e: _order(e.member)))
    return result


def _variants(alternatives: list, ctx: _Ctx) -> list:
    variants: list[_Variant] = []
    by_shape: dict[tuple, _Variant] = {}
    for alternative in alternatives:
        key = tuple(shape_key(entry.member, ctx.canon) for entry in alternative)
        variant = by_shape.get(key)
        if variant is None:
            variant = _Variant(alternative, key)
            by_shape[key] = variant
            variants.append(variant)
        else:
            variant.alternatives.append(alternative)
    for variant in variants:
        _reconcile_names(variant, ctx)
    return variants


def _resolve_cluster(cluster: list, ctx: _Ctx) -> list:
    alternatives = _alternatives(cluster)
    if len(alternatives) == 1:
        return [entry.member for entry in alternatives[0]]
    variants = _variants(alternatives, ctx)
    if len(variants) > 1:
        variants = _unify_flat(variants, ctx)
    if len(variants) == 1:
        return variants[0].members
    nested = _merge_nested(variants, ctx)
    if nested is not None:
        return [nested]
    start_bit = min(m.bit_start for v in variants for m in v.members)
    end_bit = max(m.bit_end for v in variants for m in v.members)
    key = (ctx.path, CHOICE_VARIANT, start_bit, end_bit, tuple(sorted(repr(v.key) for v in variants)))
    union_index = len(variants)
    if ctx.policy is MergePolicy.UNION_ON_CONFLICT:
        default = union_index
    else:
        default = variants.index(sorted(variants, key=lambda v: _rank_key(v, ctx.policy))[0])
    decided = ctx.decision(key, union_index + 1)
    chosen = default if decided is None else decided
    names = {m.name for v in variants for m in v.members}
    ctx.record(ClusterChoice(
        key, ctx.base + start_bit // 8, CHOICE_VARIANT,
        tuple(_variant_label(v, ctx) for v in variants) + (f"Keep all {len(variants)} in an inline union",),
        default, chosen, next(iter(names)) if len(names) == 1 else "",
    ))
    if chosen == union_index:
        union = _make_union(variants, ctx, decided is not None)
        if union is not None:
            return [union]
        return _pick(variants, MergePolicy.PREFER_WIDER, ctx, note=" (union nesting limit reached)")
    if decided is not None:
        return _pick(variants, ctx.policy, ctx, forced=decided)
    return _pick(variants, ctx.policy, ctx)


def _member_label(member: Member) -> str:
    bits = f" : {member.bit_width}" if member.bit_width else ""
    return f"{member.name or '(unnamed)'}: {member.type_str}{bits} @ {member.offset:#x}"


def _variant_label(variant: _Variant, ctx: _Ctx) -> str:
    members = variant.members
    shown = ", ".join(_member_label(m) for m in members[:3])
    more = f" (+{len(members) - 3} more)" if len(members) > 3 else ""
    text = f"{ctx.labels[variant.first_source]}: {shown}{more}"
    return text if len(text) <= MAX_CHOICE_LABEL else text[: MAX_CHOICE_LABEL - 3] + "..."


def _reconcile_names(variant: _Variant, ctx: _Ctx) -> None:
    """Fill ``variant.members``: per position, a real name wins over a generated one.

    Among the type spellings of one position (``DWORD``, ``uint32_t``; the same
    type once typedefs are resolved), the most specific one is kept.
    """
    first = variant.alternatives[0]
    variant.members = []
    variant.originals = []
    variant.sources = []
    if len(variant.alternatives) == 1:
        variant.members = [entry.member for entry in first]
        variant.originals = [entry.original for entry in first]
        variant.sources = [entry.source for entry in first]
        return
    for position in range(len(first)):
        candidates = [alternative[position] for alternative in variant.alternatives]
        name_entry = _choose_name(candidates, ctx)
        # The type (and access, scope) come from the entry that gives the name unless
        # another spelling of the same type says more (DWORD rather than uint32_t).
        best = max(type_specificity(e.member) for e in candidates)
        if type_specificity(name_entry.member) == best:
            type_entry = name_entry
        else:
            type_entry = next(e for e in candidates if type_specificity(e.member) == best)
        member = type_entry.member
        if member.name != name_entry.member.name:
            member = replace(member, name=name_entry.member.name)
        variant.members.append(member)
        variant.originals.append(name_entry.original)
        variant.sources.append(name_entry.source)
        reported: set[str] = set()
        for entry in candidates:
            if entry.member.name == name_entry.member.name or entry.member.name in reported:
                continue
            reported.add(entry.member.name)
            ctx.conflict(
                member.offset, name_entry.original, entry.original,
                f"kept the name {_quote(name_entry.member.name)}, dropped {_quote(entry.member.name)}",
                CONFLICT_NAME, name_entry.source, entry.source, is_auto_member_name(entry.member.name),
            )
        spellings: set[str] = set()
        for entry in candidates:
            text = entry.member.type_str
            if text == type_entry.member.type_str or text in spellings:
                continue
            spellings.add(text)
            ctx.conflict(
                member.offset, type_entry.original, entry.original,
                f"kept the type {_quote(type_entry.member.type_str)}, dropped {_quote(text)} (the same type)",
                CONFLICT_NAME, type_entry.source, entry.source, True,
            )


def _choose_name(candidates: list, ctx: _Ctx) -> _Entry:
    real: list[_Entry] = []
    seen: set[str] = set()
    for entry in candidates:
        name = entry.member.name
        if not is_auto_member_name(name) and name not in seen:
            seen.add(name)
            real.append(entry)
    if not real:
        return candidates[0]
    if len(real) == 1:
        return real[0]
    member = candidates[0].member
    key = (ctx.path, CHOICE_NAME, member.bit_start, member.bit_end, repr(shape_key(member, ctx.canon)))
    decided = ctx.decision(key, len(real))
    chosen = 0 if decided is None else decided
    ctx.record(ClusterChoice(
        key, ctx.base + member.offset, CHOICE_NAME,
        tuple(f"{e.member.name} (from {ctx.labels[e.source]})"[:MAX_CHOICE_LABEL] for e in real),
        0, chosen, real[chosen].member.name,
    ))
    return real[chosen]


def _quote(name: str) -> str:
    if not name:
        return "(unnamed)"
    if len(name) > 120:
        name = name[:117] + "..."
    return f"'{name}'"


def _real_names(members: list) -> int:
    count = 0
    for member in members:
        if member.nested is not None and not member.nested.is_union:
            count += _real_names(member.nested.data_members)
        if not is_auto_member_name(member.name):
            count += 1
    return count


def _named_places(members: Iterable[Member], base: int = 0) -> set:
    """``(offset, name)`` for every real member name, inline structures included (offsets absolute)."""
    places: set[tuple] = set()
    for member in members:
        if not is_auto_member_name(member.name):
            places.add((base + member.offset, member.name))
        if member.nested is not None and not member.nested.is_union:
            places |= _named_places(member.nested.data_members, base + member.offset)
    return places


def _unify_flat(variants: list, ctx: _Ctx) -> list:
    """Treat variants that describe the same bytes once inline structures are expanded as one."""
    if not any(m.nested is not None for v in variants for m in v.members):
        return variants
    groups: dict[tuple, list[_Variant]] = {}
    order: list[tuple] = []
    for variant in variants:
        key = flat_key(variant.members, ctx.canon)
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(variant)
    if len(order) == len(variants):
        return variants
    result = []
    for key in order:
        group = groups[key]
        keeper = min(group, key=lambda v: (-_real_names(v.members), v.first_source))
        result.append(keeper)
        described = ", ".join(_quote(m.name) for m in keeper.members[:4])
        kept_names = _named_places(keeper.members)
        for other in group:
            if other is keeper:
                continue
            for member, original, source in zip(other.members, other.originals, other.sources):
                # Nothing is lost when every real name of the dropped form is kept at its place.
                ctx.conflict(
                    member.offset, keeper.originals[0], original,
                    f"kept {described}, which describes the same bytes as {_quote(member.name)}",
                    CONFLICT_INLINE, keeper.sources[0], source, _named_places([member]) <= kept_names,
                )
    return result


def _merge_nested(variants: list, ctx: _Ctx) -> Optional[Member]:
    """One inline structure/union merged from inline definitions of the same kind and span, or None."""
    if any(len(v.members) != 1 for v in variants):
        return None
    firsts = [v.members[0] for v in variants]
    head = firsts[0]
    for member in firsts:
        nested = member.nested
        if nested is None or member.is_bitfield or nested.bases:
            return None
        if (member.offset, member.size, nested.is_union) != (head.offset, head.size, head.nested.is_union):  # type: ignore[union-attr]
            return None
    sub =ctx.child([ctx.labels[v.first_source] for v in variants], head.bit_start, head.offset)
    inputs = [m.nested for m in firsts]
    merged = _merge(inputs, "", {}, sub, [])
    merged = _remap(merged, [m.origin for m in firsts])
    for conflict in sub.conflicts:
        ctx.conflicts.append(
            replace(
                conflict,
                offset=conflict.offset + head.offset,
                resolution=_clip(f"inside {_quote(head.name)}: {conflict.resolution}"),
                source_a=variants[conflict.source_a].first_source if conflict.source_a >= 0 else -1,
                source_b=variants[conflict.source_b].first_source if conflict.source_b >= 0 else -1,
            )
        )
    name_index = next((i for i, m in enumerate(firsts) if not is_auto_member_name(m.name)), 0)
    name = firsts[name_index].name
    kind = "union" if merged.is_union else "structure"
    for index, (variant, member) in enumerate(zip(variants, firsts)):
        if index == name_index:
            continue
        # The definitions themselves lose nothing (what their members lose is reported above);
        # only a second real name for the inline member is dropped.
        if member.name == name:
            text = f"merged the inline {kind} definitions of {_quote(name)} member by member"
            ctx.conflict(head.offset, variants[name_index].originals[0], variant.originals[0], text,
                         CONFLICT_INLINE, variants[name_index].sources[0], variant.sources[0], True)
            continue
        text = (f"kept the name {_quote(name)}, dropped {_quote(member.name)}; the inline {kind} definitions "
                "were merged member by member")
        ctx.conflict(head.offset, variants[name_index].originals[0], variant.originals[0], text,
                     CONFLICT_NAME, variants[name_index].sources[0], variant.sources[0],
                     is_auto_member_name(member.name))
    return Member(head.offset, name, render_aggregate(merged), merged.size, nested=merged)


def _remap(struct: StructDef, origins: list) -> StructDef:
    """``struct`` with member origins ``(i, k, ...)`` rewritten to ``origins[i] + (k, ...)``."""
    members = []
    for member in struct.members:
        if member.origin is not None:
            base = origins[member.origin[0]]
            assert base is not None  # every member taken from an input has an origin
            # The path is at most one index longer per nesting level, so it stays valid.
            member = replace(member, origin=tuple(base) + tuple(member.origin[1:]))
        elif member.nested is not None:
            member = replace(member, nested=_remap(member.nested, origins))
        members.append(member)
    return StructDef(struct.name, struct.size, members, struct.is_union, struct.bases)


def _stats(variant: _Variant) -> tuple:
    members = variant.members
    named = sum(1 for m in members if not is_auto_member_name(m.name))
    widest = max(m.size for m in members)
    covered = 0
    cursor = -1
    for m in sorted(members, key=lambda m: m.bit_start):
        start = max(m.bit_start, cursor)
        if m.bit_end > start:
            covered += m.bit_end - start
        cursor = max(cursor, m.bit_end)
    specific = sum(type_specificity(m) for m in members)
    return named, widest, covered, specific


def _rank_key(variant: _Variant, policy: MergePolicy) -> tuple:
    named, widest, covered, specific = _stats(variant)
    if policy is MergePolicy.PREFER_WIDER:
        return (-widest, -covered, -named, -specific, variant.first_source)
    return (-named, -covered, -widest, -specific, variant.first_source)


def _reason(winner: _Variant, loser: _Variant, policy: MergePolicy) -> str:
    w_named, w_widest, w_covered, w_specific = _stats(winner)
    l_named, l_widest, l_covered, l_specific = _stats(loser)
    if policy is MergePolicy.PREFER_WIDER:
        order = [("wider", w_widest, l_widest), ("covers more bytes", w_covered, l_covered),
                 ("more named members", w_named, l_named)]
    else:
        order = [("more named members", w_named, l_named), ("covers more bytes", w_covered, l_covered),
                 ("wider", w_widest, l_widest)]
    order.append(("more specific type", w_specific, l_specific))
    for text, mine, theirs in order:
        if mine > theirs:
            return text
    return "earlier structure"


class _Occupancy:
    """Disjoint bit intervals covered by kept members, each with its members."""

    def __init__(self) -> None:
        self._starts: list[int] = []
        self._ends: list[int] = []
        self._members: list[list[Member]] = []

    def find(self, member: Member) -> Optional[Member]:
        start, end = member.bit_start, member.bit_end
        i = bisect_right(self._starts, start) - 1
        for k in (i, i + 1):
            if 0 <= k < len(self._starts) and self._starts[k] < end and self._ends[k] > start:
                for kept in self._members[k]:
                    if kept.bit_start < end and kept.bit_end > start:
                        return kept
        return None

    def add(self, member: Member) -> None:
        start, end = member.bit_start, member.bit_end
        lo = bisect_left(self._ends, start + 1)  # first interval that ends after start
        hi = lo
        while hi < len(self._starts) and self._starts[hi] < end:
            hi += 1
        if lo == hi:
            self._starts.insert(lo, start)
            self._ends.insert(lo, end)
            self._members.insert(lo, [member])
            return
        merged = [m for group in self._members[lo:hi] for m in group] + [member]
        new_start = min(start, self._starts[lo])
        new_end = max(end, self._ends[hi - 1])
        self._starts[lo:hi] = [new_start]
        self._ends[lo:hi] = [new_end]
        self._members[lo:hi] = [merged]


def _pick(variants: list, policy: MergePolicy, ctx: _Ctx, note: str = "", forced: Optional[int] = None) -> list:
    ranked = sorted(variants, key=lambda v: _rank_key(v, policy))
    if forced is not None:
        winner = variants[forced]
        ranked = [winner] + [v for v in ranked if v is not winner]
    winner = ranked[0]
    kept = list(winner.members)
    origin_of = {id(m): (o, s) for m, o, s in zip(winner.members, winner.originals, winner.sources)}
    occupancy = _Occupancy()
    for member in kept:
        occupancy.add(member)
    for loser in ranked[1:]:
        reason = "chosen individually" if forced is not None else _reason(winner, loser, policy)
        for member, original, source in zip(loser.members, loser.originals, loser.sources):
            hit = occupancy.find(member)
            if hit is None:
                kept.append(member)
                occupancy.add(member)
                origin_of[id(member)] = (original, source)
                continue
            kind = classify(hit, member, ctx.canon)
            if kind == CONFLICT_NAME and hit.name == member.name:
                continue  # the same member; nothing was lost
            hit_original, hit_source = origin_of.get(id(hit), (hit, -1))
            ctx.conflict(
                max(hit.offset, member.offset), hit_original, original,
                f"kept {_quote(hit.name)} ({reason}{note}), dropped {_quote(member.name)}",
                kind, hit_source, source, kind == CONFLICT_NAME and is_auto_member_name(member.name),
            )
    return kept


# ---------------------------------------------------------------------- unions


def render_aggregate(struct: StructDef) -> str:
    """C-like text of an inline structure or union, e.g. ``union { int32_t a; float b; }``."""
    keyword = "union" if struct.is_union else "struct"
    parts = []
    for member in struct.data_members:
        bits = f" : {member.bit_width}" if member.bit_width else ""
        parts.append(f"{member.type_str} {member.name}{bits};".replace(" ;", ";"))
    text = f"{keyword} {{ {' '.join(parts)} }}" if parts else f"{keyword} {{ }}"
    if len(text) <= MAX_TYPE_TEXT_LENGTH:
        return text
    digest = hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()[:16]
    return f"{keyword} {{ /* {len(parts)} members, {struct.size:#x} bytes, {digest} */ }}"


def _depth_of(member: Member) -> int:
    return member.nested.depth if member.nested is not None else 0


_UNSIGNED_TEXT = re.compile(r"\s*(?:unsigned\b|u(?:int|char|short|long)|BYTE|WORD|DWORD|QWORD|bool)")


def _fit_bitfield(member: Member, room: int) -> Member:
    """``member`` on a storage type that ends inside ``room`` bytes, when its own one does not.

    Binary Ninja keeps bit positions in 0..7 by moving the offset forward, so the
    storage type of a bit field can reach past the end of a small inline structure.
    """
    expr = member.type_expr
    storage = expr.width if expr is not None and expr.kind == KIND_LEAF and expr.width else member.size
    if not member.is_bitfield or member.offset + storage <= room:
        return member
    needed = member.bit_position + member.bit_width
    for width in (1, 2, 4, 8):
        if 8 * width >= needed and member.offset + width <= room and width >= member.size:
            sign = "u" if _UNSIGNED_TEXT.match(member.type_str) else ""
            text = f"{sign}int{8 * width}_t"
            return replace(member, type_str=text, type_expr=TypeExpr.leaf(text, width))
    return member


def _make_union(variants: list, ctx: _Ctx, individually: bool = False) -> Optional[Member]:
    """An inline union with one alternative per variant, or None when it would nest too deeply."""
    start = min(m.offset for v in variants for m in v.members)
    stop = max(m.end for v in variants for m in v.members)
    span = stop - start
    # Depth of the merged structure: itself (1) + the union (1) + the deepest alternative.
    deepest = 0
    for variant in variants:
        members = variant.members
        if len(members) == 1 and members[0].offset == start and not members[0].is_bitfield:
            deepest = max(deepest, _depth_of(members[0]))
        else:
            deepest = max(deepest, 1 + max(_depth_of(m) for m in members))
    # Inside an inline structure that is merged member by member, the levels above count too.
    if len(ctx.path) + 2 + deepest > MAX_NESTING_DEPTH:
        return None
    arms: list[Member] = []
    for index, variant in enumerate(variants):
        members = variant.members
        single = members[0]
        if len(members) == 1 and single.offset == start and not single.is_bitfield:
            arms.append(replace(single, offset=0))
            continue
        inner_size = max(m.end for m in members) - start
        inner_members = [_fit_bitfield(replace(m, offset=m.offset - start), inner_size) for m in members]
        inner_members = _dedupe_names(sorted(inner_members, key=_order), None, by_offset=True)
        inner = StructDef("", inner_size, _with_padding(inner_members, inner_size))
        arms.append(Member(0, f"alt_{index}", render_aggregate(inner), inner_size, nested=inner))
    arms = _dedupe_names(arms, None, by_offset=False)
    union = StructDef("", span, arms, True)
    union_member = Member(start, f"union_{start:x}", render_aggregate(union), span, nested=union)
    first = variants[0].originals[0]
    how = " (chosen individually)" if individually else ""
    for variant in variants[1:]:
        other = variant.originals[0]
        ctx.conflict(
            max(first.offset, other.offset), first, other,
            f"combined into {_quote(union_member.name)} with {len(arms)} alternatives{how}",
            classify(variants[0].members[0], variant.members[0], ctx.canon),
            variants[0].sources[0], variant.sources[0],
        )
    return union_member


# -------------------------------------------------------------- zero-size members


def _resolve_markers(markers: list, chosen: list, ctx: _Ctx) -> list:
    """Keep zero-size members unless they fall strictly inside a kept member."""
    if not markers:
        return []
    ordered = sorted((m for m in chosen if m.size > 0), key=lambda m: m.offset)
    offsets = [m.offset for m in ordered]
    best: list[int] = []  # index of the member with the largest end among ordered[:i + 1]
    for i, member in enumerate(ordered):
        if not best or member.end > ordered[best[-1]].end:
            best.append(i)
        else:
            best.append(best[-1])
    kept: dict[int, list[tuple[Member, Member, int]]] = {}
    for entry in sorted(markers, key=lambda e: (e.member.offset, e.source, _order(e.member))):
        member = entry.member
        position = bisect_left(offsets, member.offset) - 1
        if position >= 0 and ordered[best[position]].end > member.offset:
            host = ordered[best[position]]
            ctx.conflict(
                member.offset, host, entry.original,
                f"kept {_quote(host.name)}, dropped the zero-size member {_quote(member.name)} inside it",
                CONFLICT_LAYOUT, host.origin[0] if host.origin is not None else -1, entry.source,
            )
            continue
        slot = kept.setdefault(member.offset, [])
        key = shape_key(member, ctx.canon)
        same_shape = next((item for item in slot if shape_key(item[0], ctx.canon) == key), None)
        if same_shape is None:
            if slot:
                previous, original, source = slot[0]
                ctx.conflict(
                    member.offset, original, entry.original,
                    f"kept {_quote(previous.name)}, dropped the zero-size member {_quote(member.name)}",
                    classify(previous, member, ctx.canon), source, entry.source,
                )
                continue
            slot.append((member, entry.original, entry.source))
            continue
        previous, original, source = same_shape
        if previous.name == member.name:
            continue
        candidate = (member, entry.original, entry.source)
        if is_auto_member_name(previous.name) and not is_auto_member_name(member.name):
            slot[slot.index(same_shape)] = candidate
            winner, loser = candidate, same_shape
        else:
            winner, loser = same_shape, candidate
        ctx.conflict(
            member.offset, winner[1], loser[1],
            f"kept the name {_quote(winner[0].name)}, dropped {_quote(loser[0].name)}",
            CONFLICT_NAME, winner[2], loser[2], is_auto_member_name(loser[0].name),
        )
    return [item[0] for offset in sorted(kept) for item in kept[offset]]


# --------------------------------------------------------------- final touches


def _dedupe_names(members: list, ctx: Optional[_Ctx], *, by_offset: bool) -> list:
    """Rename members whose (non-empty) name is already used; record the renames."""
    used: set[str] = set()
    counters: dict[str, int] = {}
    holders: dict[str, Member] = {}
    result = []
    for member in members:
        name = member.name
        if not name:
            result.append(member)
            continue
        if name not in used:
            used.add(name)
            holders[name] = member
            result.append(member)
            continue
        new_name = unique_name(name, used, member.offset if by_offset else None, counters)
        renamed = replace(member, name=new_name)
        if ctx is not None:
            holder = holders[name]
            ctx.conflict(
                member.offset, holder, member,
                f"renamed {_quote(name)} to {_quote(new_name)} (duplicate name)",
                CONFLICT_DUPLICATE_NAME,
                holder.origin[0] if holder.origin is not None else -1,
                member.origin[0] if member.origin is not None else -1,
            )
        holders[new_name] = renamed
        result.append(renamed)
    return result


def _with_padding(members: list, size: int, kept_pads: Iterable[Member] = (), *, generate: bool = True) -> list:
    """``members`` plus padding members that fill every gap up to ``size``.

    ``kept_pads`` (filler members of the kept structure) are reused where they lie
    entirely inside a gap; the rest of every gap gets a generated padding member
    (left empty when ``generate`` is false).
    """
    used = {m.name for m in members if m.name}
    pads = sorted((p for p in kept_pads if p.size > 0), key=lambda p: (p.offset, p.size))
    gaps = []
    cursor = 0
    for member in sorted((m for m in members if m.size > 0), key=lambda m: m.offset):
        if member.offset > cursor:
            gaps.append((cursor, member.offset))
        cursor = max(cursor, member.end)
    if cursor < size:
        gaps.append((cursor, size))
    padding = []
    for start, stop in gaps:
        position = start
        for pad in pads:
            if pad.offset < position or pad.end > stop:
                continue
            if pad.offset > position and generate:
                padding.append(_pad(position, pad.offset - position, used))
            name = unique_name(pad.name, used, pad.offset) if pad.name else pad.name
            padding.append(pad if name == pad.name else replace(pad, name=name))
            position = pad.end
        if position < stop and generate:
            padding.append(_pad(position, stop - position, used))
    return sorted(members + padding, key=_order)


def _pad(offset: int, length: int, used: set) -> Member:
    name = unique_name(padding_name(offset), used)
    return Member(offset, name, f"uint8_t[{length:#x}]", length, True)


def _merge_union_members(sources: list, entries: list, ctx: _Ctx) -> list:
    """Distinct members of several unions; same-shaped members of different unions are one."""
    slots: dict[tuple, list[list[_Entry]]] = {}
    order: list[list[_Entry]] = []
    by_source: dict[int, list[_Entry]] = {}
    for entry in entries:
        by_source.setdefault(entry.source, []).append(entry)
    for source in range(len(sources)):
        used: dict[tuple, int] = {}
        for entry in by_source.get(source, []):
            key = shape_key(entry.member, ctx.canon)
            position = used.get(key, 0)
            group = slots.setdefault(key, [])
            if position < len(group):
                group[position].append(entry)
            else:
                alternatives = [entry]
                group.append(alternatives)
                order.append(alternatives)
            used[key] = position + 1
    result = []
    for alternatives in order:
        variant = _Variant([alternatives[0]], ())
        for entry in alternatives[1:]:
            variant.alternatives.append([entry])
        _reconcile_names(variant, ctx)
        result.extend(variant.members)
    return result
