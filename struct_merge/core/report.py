"""Reports as Markdown (for the Binary Ninja report view) and plain text.

Names and type texts come from the analysed binary and may contain any
character, so every value is escaped before it is placed in Markdown, and long
values and tables are cut off. Addresses become links that Binary Ninja's report
view follows (``binaryninja://?expr=0x...``); link targets are built from
integers only.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Iterable, Mapping, Optional

from .canon import layout_key
from .checks import check_int
from .compare import GROUP_IDENTICAL, GROUP_LAYOUT, GROUP_SIMILAR, CompareResult, DuplicateGroup, DuplicateScan
from .history import MergeRecord
from .merge import MergePolicy
from .models import Member, MergeConflict, StructDef, split_conflicts
from .naming import is_auto_member_name, is_auto_struct_name, struct_name_stem
from .rewriter import SITE_KINDS, ApplyResult, RewritePlan

__all__ = [
    "INVISIBLE_CHARACTERS",
    "Document",
    "Link",
    "SITE_TITLES",
    "compare_report",
    "conflict_summary",
    "describe_counts",
    "duplicates_report",
    "group_label",
    "history_report",
    "md_escape",
    "merge_report",
    "policy_label",
]

MAX_CELL = 160
MAX_NAME_CELL = 1000
MAX_ROWS = 2000
MAX_GROUPS = 500
MAX_GROUP_NAMES = 200

SITE_TITLES = MappingProxyType({
    "member": "Members of other structures",
    "base": "Base structures of other structures",
    "typedef": "Typedefs and other named types",
    "data_var": "Data variables",
    "return": "Return types",
    "parameter": "Parameters",
    "call": "Call-site type adjustments",
    "variable": "Local variables",
})

# Singular and plural nouns for counts of retyped places.
_SITE_NOUNS = MappingProxyType({
    "member": ("member of another structure", "members of other structures"),
    "base": ("base structure reference", "base structure references"),
    "typedef": ("typedef or named type", "typedefs and named types"),
    "data_var": ("data variable", "data variables"),
    "return": ("return type", "return types"),
    "parameter": ("parameter", "parameters"),
    "call": ("call-site type adjustment", "call-site type adjustments"),
    "variable": ("local variable", "local variables"),
})

_GROUP_TITLES = MappingProxyType({
    GROUP_IDENTICAL: "Identical",
    GROUP_LAYOUT: "Same layout",
    GROUP_SIMILAR: "Similar",
})
_GROUP_MEANING = MappingProxyType({
    GROUP_IDENTICAL: "same layout, member names and types",
    GROUP_LAYOUT: "same size and member layout; names or types differ",
    GROUP_SIMILAR: (
        "sizes or members differ; no members overlap differently, at least two member places agree, none has "
        "incompatible types, no member place holds two different real member names (field_N names are not "
        "counted as agreement) and every two of them reach the similarity threshold"
    ),
})
_SIMILAR_NAMES_DIFFER = (
    "sizes or members differ; no members overlap differently, at least two member places agree and none has "
    "incompatible types"
)
MAX_SHARED_ROWS = 50
_SIMILAR_CAUTION = (
    "Similar structures are merge candidates, not proven duplicates: unrelated types can share members. Check the "
    "shared members (and Compare Structures) before merging."
)

# Characters with a meaning anywhere in a line; "#", "+", "-" and "1." only matter
# at the start of a line and are escaped there.
_MD_SPECIAL = frozenset("\\`*_[]|~")

INVISIBLE_CHARACTERS = MappingProxyType(dict.fromkeys(
    [*range(0x80, 0xA0), 0x061C, 0x200E, 0x200F, *range(0x202A, 0x202F), *range(0x2066, 0x206A)]
))
"""``str.translate`` table that drops C1 controls and bidirectional formatting characters.

Names come from the binary; such characters could reorder what a report row shows."""


@dataclass(frozen=True)
class Link:
    """A table cell that links to an address in the view (plain text in text reports)."""

    text: str
    address: int

    def __post_init__(self) -> None:
        check_int(self.address, "link address", 0, (1 << 64) - 1)

    def __str__(self) -> str:
        return self.text


def _clip(text: str, limit: int = MAX_CELL) -> str:
    text = " ".join(str(text).translate(INVISIBLE_CHARACTERS).split())
    if len(text) > limit:
        return text[: limit - 3] + "..."
    return text


def md_escape(text: str, limit: int = MAX_CELL) -> str:
    """``text`` on one line, cut to ``limit`` characters, safe inside Markdown text and tables."""
    clipped = _clip(text, limit)
    out = []
    for ch in clipped:
        if ch == "&":
            out.append("&amp;")
        elif ch == "<":
            out.append("&lt;")
        elif ch == ">":
            out.append("&gt;")
        elif ch in _MD_SPECIAL:
            out.append("\\" + ch)
        elif ord(ch) < 32 or ord(ch) == 127:
            continue  # control characters are dropped
        else:
            out.append(ch)
    result = "".join(out)
    if result[:1] in ("#", "+", "-", "=", ">"):
        result = "\\" + result
    else:
        digits = len(result) - len(result.lstrip("0123456789"))
        if digits and result[digits : digits + 1] in (".", ")"):
            result = result[:digits] + "\\" + result[digits:]
    return result


def _md_cell(cell: object, limit: int) -> str:
    if isinstance(cell, Link):
        text = md_escape(cell.text, limit)
        if not text:
            return text
        return f"[{text}](binaryninja://?expr={cell.address:#x})"
    return md_escape(str(cell), limit)


class Document:
    """A list of headings, paragraphs, bullet lists and tables rendered to Markdown or text."""

    def __init__(self, title: str) -> None:
        self.title = title
        self._blocks: list[tuple] = []

    def heading(self, text: str) -> "Document":
        self._blocks.append(("heading", text))
        return self

    def paragraph(self, text: str) -> "Document":
        self._blocks.append(("paragraph", text))
        return self

    def bullets(self, items: Iterable[object]) -> "Document":
        self._blocks.append(("bullets", list(items)))
        return self

    def table(self, headers: list, rows: Iterable[list], *, wide: Iterable[int] = ()) -> "Document":
        """``wide`` lists the columns (indices) that hold name lists and may be long."""
        kept = []
        extra = 0
        for row in rows:
            if len(kept) < MAX_ROWS:
                kept.append([cell if isinstance(cell, Link) else str(cell) for cell in row])
            else:
                extra += 1
        self._blocks.append(("table", [str(h) for h in headers], kept, extra, frozenset(wide)))
        return self

    def markdown(self) -> str:
        lines = [f"# {md_escape(self.title)}", ""]
        for block in self._blocks:
            kind = block[0]
            if kind == "heading":
                lines += [f"## {md_escape(block[1])}", ""]
            elif kind == "paragraph":
                lines += [md_escape(block[1], 4000), ""]
            elif kind == "bullets":
                lines += [f"- {_md_cell(item, 1000)}" for item in block[1]] + [""]
            else:
                _, headers, rows, extra, wide = block
                lines.append("| " + " | ".join(md_escape(h) for h in headers) + " |")
                lines.append("|" + "|".join("---" for _ in headers) + "|")
                for row in rows:
                    cells = [_md_cell(cell, MAX_NAME_CELL if i in wide else MAX_CELL) for i, cell in enumerate(row)]
                    lines.append("| " + " | ".join(cells) + " |")
                if extra:
                    lines.append("")
                    lines.append(md_escape(f"... and {extra} more rows"))
                lines.append("")
        return "\n".join(lines).rstrip() + "\n"

    def text(self) -> str:
        lines = [_clip(self.title, 400), "=" * min(len(_clip(self.title, 400)), 80), ""]
        for block in self._blocks:
            kind = block[0]
            if kind == "heading":
                title = _clip(block[1], 400)
                lines += [title, "-" * min(len(title), 80), ""]
            elif kind == "paragraph":
                lines += [_clip(block[1], 4000), ""]
            elif kind == "bullets":
                lines += [f"  * {_clip(str(item), 1000)}" for item in block[1]] + [""]
            else:
                _, headers, rows, extra, wide = block
                cells = [[_clip(h, 60) for h in headers]] + [
                    [_clip(str(c), MAX_NAME_CELL if i in wide else 60) for i, c in enumerate(row)] for row in rows
                ]
                widths = [max(len(row[i]) for row in cells) for i in range(len(headers))]
                for index, row in enumerate(cells):
                    lines.append("  ".join(cell.ljust(widths[i]) for i, cell in enumerate(row)).rstrip())
                    if index == 0:
                        lines.append("  ".join("-" * w for w in widths))
                if extra:
                    lines.append(f"... and {extra} more rows")
                lines.append("")
        return "\n".join(lines).rstrip() + "\n"


# ----------------------------------------------------------------- helpers


def _hex(value: int) -> str:
    return f"{value:#x}"


def _bits(member: Member) -> str:
    return f" (bits {member.bit_position}+{member.bit_width})" if member.bit_width else ""


def _member_cells(member: Member) -> list:
    return [_hex(member.offset), _hex(member.size), member.name or "(unnamed)", member.type_str + _bits(member)]


def _member_text(member: Member) -> str:
    return f"{member.name or '(unnamed)'}: {member.type_str}{_bits(member)} @ {_hex(member.offset)}+{_hex(member.size)}"


def _layout_rows(struct: StructDef) -> list:
    rows = []
    for base in struct.bases:
        rows.append([_hex(base.offset), _hex(base.width), "(base structure)", base.name, "base"])
    for member in struct.sorted_members():
        cells = _member_cells(member)
        rows.append(cells + ["padding" if member.is_padding else ""])
    return rows


def _side(member: Member, source: int, names: Optional[list]) -> str:
    text = _member_text(member)
    if names is None:
        return text
    if 0 <= source < len(names):
        return f"{names[source]}: {text}"
    return text


def _conflict_rows(conflicts: Iterable[MergeConflict], names: Optional[list] = None, *, resolution: bool = True) -> list:
    rows = []
    for conflict in conflicts:
        row = [
            _hex(conflict.offset),
            conflict.kind,
            _side(conflict.member_a, conflict.source_a, names),
            _side(conflict.member_b, conflict.source_b, names),
        ]
        if resolution:
            row.append(conflict.resolution)
        rows.append(row)
    return rows


def _plural(count: int, word: str, suffix: str = "s") -> str:
    return f"{count} {word}{'' if count == 1 else suffix}"


def _names(names: Iterable[str], limit: int = 20) -> str:
    items = list(names)
    shown = ", ".join(items[:limit])
    return shown + (f" and {len(items) - limit} more" if len(items) > limit else "")


_RECONCILED = (
    "Differences settled without dropping anything: a real name replaced a generated one (field_8), another "
    "spelling of the same type was kept (DWORD for uint32_t), an inline structure and the same members written "
    "out were taken as one, or inline definitions at the same place were merged member by member."
)


def conflict_summary(real: list, reconciled: list) -> str:
    """``"1 conflict, 2 differences reconciled (nothing lost)"`` or ``"no conflicts"``."""
    text = _plural(len(real), "conflict") if real else "no conflicts"
    if reconciled:
        text += f", {_plural(len(reconciled), 'difference')} reconciled (nothing lost)"
    return text


def policy_label(value: str) -> str:
    """The dialog label of a stored policy value ("not needed" when empty)."""
    if not value:
        return "not needed"
    try:
        return MergePolicy.coerce(value).label
    except Exception:  # an unknown value from a newer version: show it as it is
        return value


def describe_counts(counts: Mapping[str, int]) -> str:
    """``"2 data variables, 1 parameter"`` for ``{kind: count}`` (zero counts are left out)."""
    parts = []
    for kind in SITE_KINDS:
        count = counts.get(kind, 0)
        if count:
            singular, plural = _SITE_NOUNS[kind]
            parts.append(f"{count} {singular if count == 1 else plural}")
    return ", ".join(parts)


# ----------------------------------------------------------------- reports


def compare_report(a: StructDef, b: StructDef, result: CompareResult) -> Document:
    doc = Document(f"Compare {a.name} and {b.name}")
    count_a, count_b = len(a.data_members), len(b.data_members)
    matching = len(result.matching)
    if result.identical and result.equivalent:
        verdict = (f"identical: the same members, {_plural(len(result.equivalent), 'place')} written inline in one "
                   "and member by member in the other")
    elif result.identical:
        verdict = "identical"
    else:
        verdict = (
            f"{matching} of the {_plural(count_a, 'member')} of {a.name} and {matching} of the "
            f"{_plural(count_b, 'member')} of {b.name} match exactly"
        )
    doc.paragraph(
        f"{a.name}: {_hex(a.size)} bytes, {_plural(count_a, 'member')}. "
        f"{b.name}: {_hex(b.size)} bytes, {_plural(count_b, 'member')}. Result: {verdict}."
    )
    if a.size != b.size:
        doc.paragraph(f"The sizes differ: {_hex(a.size)} and {_hex(b.size)} bytes.")
    if not result.same_bases:
        doc.paragraph(
            f"The base structures differ: {_bases_text(a)} in {a.name}, {_bases_text(b)} in {b.name}."
        )
    at_least = "at least " if result.truncated else ""
    if result.truncated:
        doc.paragraph("The comparison stopped early because a limit was reached; the lists are incomplete.")
        if result.unexamined:
            one = result.unexamined == 1
            doc.paragraph(
                f"{_plural(result.unexamined, 'member')} {'was' if one else 'were'} not examined and "
                f"{'is' if one else 'are'} not listed as only in one structure: another member may overlap "
                f"{'it' if one else 'them'}."
            )
    doc.heading(f"Matching members ({at_least}{matching})")
    doc.table(["Offset", "Size", "Name", "Type"], [_member_cells(x) for x, _ in result.matching])
    doc.heading(f"Differences ({at_least}{len(result.conflicts)})")
    if result.conflicts:
        doc.paragraph(
            "name: same place and type, different names. type: same place, different types. "
            "layout: the members overlap but start or end at different places."
        )
    doc.table(["Offset", "Kind", a.name, b.name], _conflict_rows(result.conflicts, resolution=False))
    if result.equivalent:
        doc.heading(f"Written differently ({len(result.equivalent)})")
        doc.paragraph(
            "The same members once inline structures are expanded: an inline structure on one side, its members "
            "written out (or another inline form) on the other. Their members are compared above, member by member, "
            "as a merge treats them."
        )
        rows = [[_hex(min(m.offset for m in left)), "; ".join(_member_text(m) for m in left),
                 "; ".join(_member_text(m) for m in right)] for left, right in result.equivalent]
        doc.table(["Offset", a.name, b.name], rows)
    doc.heading(f"Only in {a.name} ({at_least}{len(result.a_only)})")
    doc.table(["Offset", "Size", "Name", "Type"], [_member_cells(m) for m in result.a_only])
    doc.heading(f"Only in {b.name} ({at_least}{len(result.b_only)})")
    doc.table(["Offset", "Size", "Name", "Type"], [_member_cells(m) for m in result.b_only])
    return doc


def _bases_text(struct: StructDef) -> str:
    if not struct.bases:
        return "none"
    return ", ".join(f"{base.name} at {_hex(base.offset)}" for base in struct.bases)


def _size_text(group: DuplicateGroup) -> str:
    if group.min_size != group.size:
        return f"{_hex(group.min_size)} to {_hex(group.size)} bytes"
    return f"{_hex(group.size)} bytes"


def _percent(score: float) -> str:
    return f"{int(score * 100 + 0.5)}%"


def group_label(number: int, group: DuplicateGroup, shown: int = 4) -> str:
    """``#3 Similar: struct_2, struct_7 and 1 more (3 structures, 0x10 to 0x18 bytes, score 75%)``."""
    names = _names(group.names, shown)
    score = f", score {_percent(group.score)}" if group.score is not None else ""
    return (
        f"#{number} {_GROUP_TITLES[group.kind]}: {names} "
        f"({_plural(len(group.names), 'structure')}, {_size_text(group)}{score})"
    )


def _shared_text(member: Member, count: int, total: int) -> str:
    if count >= total:
        where = "both structures" if total == 2 else f"all {total} structures"
    else:
        where = f"{count} of {total} structures"
    return f"{_member_text(member)}, in {where}"


def duplicates_report(scan: DuplicateScan, structs: Iterable[StructDef] = ()) -> Document:
    """One section per group, numbered like the Merge Duplicate Group dialog."""
    doc = Document("Duplicate structures")
    details = {s.name: s for s in structs}
    counts = scan.counts()
    if not scan.groups:
        what = (
            "structures with the same size and member layout, or similar ones (likely the same object)"
            if scan.similar else "structures with the same size and member layout"
        )
        doc.paragraph(
            f"No duplicate structures were found among {_plural(scan.scanned, 'structure')}. "
            f"Only {what} are reported; structures without members are ignored."
        )
        if scan.truncated:
            doc.paragraph(_TRUNCATED)
        return doc
    doc.paragraph(
        f"Examined {_plural(scan.scanned, 'structure')} and found {_plural(len(scan.groups), 'group')}: "
        f"{counts[GROUP_IDENTICAL]} identical, {counts[GROUP_LAYOUT]} with the same layout, "
        f"{counts[GROUP_SIMILAR]} similar. To merge a group, run Merge Duplicate Group and choose its number."
    )
    if scan.truncated:
        doc.paragraph(_TRUNCATED)
    if not scan.similar:
        doc.paragraph("The search for similar structures is turned off (setting Find Similar Structures).")
    for number, group in enumerate(scan.groups[:MAX_GROUPS], 1):
        assert isinstance(group, DuplicateGroup)
        doc.heading(
            f"#{number} {_GROUP_TITLES[group.kind]}: {_plural(len(group.names), 'structure')}, {_size_text(group)}"
        )
        contradictions = _contradicting_names(group, details) if group.kind == GROUP_SIMILAR else []
        meaning = _SIMILAR_NAMES_DIFFER if contradictions else _GROUP_MEANING[group.kind]
        doc.paragraph(meaning.capitalize() + ".")
        if contradictions:
            doc.paragraph(
                "Real member names contradict each other: "
                + "; ".join(f"{_hex(offset)}: {_names(names, 6)}" for offset, names in contradictions[:10])
                + ". These structures are probably not one type; do not merge them without checking."
            )
        items = []
        for name in group.names[:MAX_GROUP_NAMES]:
            struct = details.get(name)
            if struct is None:
                items.append(name)
            else:
                items.append(f"{name} ({_hex(struct.size)} bytes, {_plural(len(struct.data_members), 'member')})")
        if len(group.names) > MAX_GROUP_NAMES:
            items.append(f"... and {len(group.names) - MAX_GROUP_NAMES} more")
        doc.bullets(items)
        for subset in group.identical:
            doc.paragraph(f"Identical to each other: {_names(subset)}.")
        if group.kind == GROUP_SIMILAR:
            _similar_details(doc, group)
        elif group.kind == GROUP_LAYOUT:
            named = _differently_named(group.names)
            if named:
                doc.paragraph(
                    f"Differently named types share this layout ({_names(named, 6)}); the same layout alone does "
                    "not make them one type. Compare them before merging."
                )
    if len(scan.groups) > MAX_GROUPS:
        doc.paragraph(f"... and {len(scan.groups) - MAX_GROUPS} more groups (not listed).")
    return doc


def _contradicting_names(group: DuplicateGroup, details: Mapping[str, StructDef]) -> list:
    """``[(offset, [names])]`` for every member place where the group's structures have different real names.

    :func:`.compare.scan_duplicates` never forms such a similar group; this keeps the report from claiming
    that names agree for a group built elsewhere (only structures in ``details`` can be checked).
    """
    places: dict = {}
    for name in group.names:
        struct = details.get(name)
        if struct is None:
            continue
        for member in struct.data_members:
            if member.size == 0 or is_auto_member_name(member.name):
                continue
            names = places.setdefault(layout_key(member), [])
            if member.name not in names:
                names.append(member.name)
    return [(key[0], names) for key, names in sorted(places.items()) if len(names) > 1]


def _differently_named(names: Iterable[str]) -> list:
    """The real (not generated) names among ``names`` when they do not all name one type, else ``[]``."""
    real = [name for name in names if not is_auto_struct_name(name)]
    if len({struct_name_stem(name) for name in real}) > 1:
        return real
    return []


def _similar_details(doc: Document, group: DuplicateGroup) -> None:
    if group.score is not None:
        doc.paragraph(
            f"Similarity score: {_percent(group.score)} (the lowest score of any two of its structures). "
            + _SIMILAR_CAUTION
        )
    else:
        doc.paragraph(_SIMILAR_CAUTION)
    total = len(group.names)
    shared = list(group.shared)
    if not shared:
        return
    doc.paragraph(f"Members at the same place in more than one of them ({len(shared)}):")
    items = [_shared_text(member, count, total) for member, count in shared[:MAX_SHARED_ROWS]]
    if len(shared) > MAX_SHARED_ROWS:
        items.append(f"... and {len(shared) - MAX_SHARED_ROWS} more")
    doc.bullets(items)


_TRUNCATED = (
    "The search for similar structures stopped early because it reached its limit of pairs to compare; "
    "some similar structures may be missing."
)


def merge_report(
    sources: list,
    merged: StructDef,
    conflicts: list,
    plan: Optional[RewritePlan],
    policy_text: str,
    *,
    title: str = "Merge preview",
    remove_old: bool = True,
    result: Optional[ApplyResult] = None,
    chosen: int = 0,
    others: Iterable = (),
) -> Document:
    """The preview (``result`` is None) or the result of a merge.

    ``policy_text`` is the policy's label (or why none was needed); ``chosen`` is
    the number of conflicts resolved individually; ``others`` lists the further
    merges of the same step as ``(sources, merged, conflicts)``.
    """
    done = result is not None
    if done and title == "Merge preview":
        title = "Merge result"
    doc = Document(f"{title}: {merged.name}")
    names = [s.name for s in sources]
    verb = "Merged" if done else "Merging"
    real, reconciled = split_conflicts(conflicts)
    doc.paragraph(
        f"{verb} {', '.join(names[1:]) or names[0]} into {names[0] if names else merged.name} "
        f"(policy: {policy_text}). Result: {_hex(merged.size)} bytes, {_plural(len(merged.data_members), 'member')}, "
        f"{conflict_summary(real, reconciled)}."
    )
    if sources and sources[0].size != merged.size:
        grows = "grew" if done else "grows"
        doc.paragraph(f"{merged.name} {grows} from {_hex(sources[0].size)} to {_hex(merged.size)} bytes.")
    if chosen:
        doc.paragraph(f"{_plural(chosen, 'conflict')} {'was' if chosen == 1 else 'were'} resolved individually.")
    if plan is not None and len(plan.units) > 1:
        doc.paragraph(
            "Duplicate structures referred to by the merged ones are merged in the same step: "
            + "; ".join(f"{', '.join(old)} into {target}" for target, old in plan.units[1:]) + "."
        )
    if plan is not None:
        _plan_summary(doc, plan, remove_old, result)
    doc.heading("Merged layout")
    doc.table(["Offset", "Size", "Name", "Type", ""], _layout_rows(merged))
    doc.heading(f"Conflicts ({len(real)})")
    if real:
        doc.paragraph("Something was dropped, renamed or combined into a union here.")
    doc.table(["Offset", "Kind", "Kept", "Other", "Resolution"], _conflict_rows(real, names))
    if reconciled:
        doc.heading(f"Reconciled, nothing lost ({len(reconciled)})")
        doc.paragraph(_RECONCILED)
        doc.table(["Offset", "Kind", "Kept", "Other", "Resolution"], _conflict_rows(reconciled, names))
    for other_sources, other, other_conflicts in others:
        other_names = [s.name for s in other_sources]
        other_real, other_reconciled = split_conflicts(other_conflicts)
        doc.heading(f"Also merged: {', '.join(other_names[1:])} into {other.name}")
        doc.paragraph(
            f"Result: {_hex(other.size)} bytes, {_plural(len(other.data_members), 'member')}, "
            f"{conflict_summary(other_real, other_reconciled)}."
        )
        doc.table(["Offset", "Size", "Name", "Type", ""], _layout_rows(other))
        if other_real:
            doc.table(["Offset", "Kind", "Kept", "Other", "Resolution"], _conflict_rows(other_real, other_names))
        if other_reconciled:
            doc.paragraph(f"Reconciled, nothing lost ({len(other_reconciled)}):")
            doc.table(["Offset", "Kind", "Kept", "Other", "Resolution"],
                      _conflict_rows(other_reconciled, other_names))
    if result is not None and result.skipped:
        doc.heading(f"Skipped ({len(result.skipped)})")
        doc.bullets(result.skipped[:MAX_ROWS])
    if plan is not None:
        for kind in SITE_KINDS:
            sites = plan.sites_of(kind)
            if not sites:
                continue
            doc.heading(f"{SITE_TITLES[kind]} ({len(sites)})")
            rows = [[site.owner, _location(site), site.old_type, site.new_type, _note(site)] for site in sites]
            doc.table(["Owner", "Location", "Old type", "New type", "Note"], rows)
        if plan.embeds:
            doc.heading(f"Places that embed a kept structure and change size ({len(plan.embeds)})")
            doc.paragraph("These places keep their type; the structure they embed becomes larger.")
            rows = [[SITE_TITLES[site.kind], site.owner, _location(site), site.old_type, _note(site)]
                    for site in plan.embeds]
            doc.table(["Kind", "Owner", "Location", "Type", "Note"], rows)
    return doc


def _location(site: object) -> object:
    address = getattr(site, "address", -1)
    location = getattr(site, "location", "")
    return Link(location, address) if address >= 0 else location


def _note(site: object) -> str:
    note = ""
    delta = getattr(site, "size_delta", 0)
    if getattr(site, "by_value", False) and delta:
        note = f"embedded, size {'+' if delta > 0 else ''}{delta:#x}"
    elif getattr(site, "by_value", False):
        note = "embedded"
    problem = getattr(site, "problem", "")
    if problem:
        note += f"; {problem}" if note else problem
    return note


def _plan_summary(doc: Document, plan: RewritePlan, remove_old: bool, result: Optional[ApplyResult]) -> None:
    if result is None:
        summary = describe_counts(plan.counts()) or "nothing else"
        doc.paragraph(f"Places that refer to the merged structures and will be retyped: {summary}.")
        if plan.removals:
            if not remove_old:
                doc.paragraph(f"{_names(plan.removals)} will be kept (removal is turned off in the settings).")
            elif plan.keep_reasons:
                doc.paragraph(
                    f"{_names(plan.removals)} will be kept, not removed, because "
                    + "; ".join(plan.keep_reasons) + "."
                )
            else:
                doc.paragraph(f"{_names(plan.removals)} will be removed afterwards.")
    else:
        retyped = describe_counts(result.retyped) or "nothing"
        parts = [f"Retyped {retyped}"]
        if result.unchanged:
            parts.append(f"{result.unchanged} already up to date")
        if result.skipped:
            parts.append(f"{len(result.skipped)} skipped (listed below)")
        doc.paragraph("; ".join(parts) + ".")
        if result.followed:
            doc.paragraph(
                f"{_plural(result.followed, 'other reference')} to {plan.target} moved to its new type id "
                "(it became a user type)."
            )
        if result.removed:
            doc.paragraph(f"Removed {_names(result.removed)}.")
        if result.kept:
            reasons = "; ".join(result.keep_reasons)
            doc.paragraph(f"Kept {_names(result.kept)}" + (f" because {reasons}." if reasons else "."))
    if plan.problems:
        doc.heading(f"Layout problems ({len(plan.problems)})")
        doc.paragraph(
            "These places embed a merged structure by value and would overlap the next member or variable "
            "once it has its new size. Check them, or merge so that the kept structure keeps its size."
        )
        doc.bullets(f"{site.owner} {site.location}: {site.problem}" for site in plan.problems[:MAX_ROWS])
    warnings = list(plan.warnings) + (list(result.warnings) if result is not None else [])
    if warnings:
        doc.heading("Warnings")
        doc.bullets(warnings)


def history_report(records: list) -> Document:
    doc = Document("Merge history")
    if not records:
        doc.paragraph("No structures have been merged in this database.")
        return doc
    doc.paragraph(
        f"{_plural(len(records), 'merge')}, oldest first. Entries stay in the history when a merge is undone, "
        "so the list may describe merges that are no longer in effect. Conflicts: something was dropped, renamed "
        "or combined into a union; reconciled: settled without losing anything (merges recorded before this "
        "distinction count everything as conflicts)."
    )
    rows = []
    for index, record in enumerate(records, 1):
        assert isinstance(record, MergeRecord)
        rows.append(
            [
                str(index),
                record.time.replace("T", " ") if record.time else "-",
                record.target,
                ", ".join(record.sources),
                policy_label(record.policy),
                _hex(record.size),
                str(record.members),
                str(record.conflicts),
                str(record.reconciled),
                str(record.sites),
                ", ".join(record.removed) or "-",
            ]
        )
    doc.table(
        ["#", "Time (UTC)", "Kept", "Merged", "Policy", "Size", "Members", "Conflicts", "Reconciled", "Retyped",
         "Removed"],
        rows, wide=(3, 10),
    )
    return doc
