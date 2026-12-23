"""Binary Ninja registration for Struct Merge: settings, commands and background jobs."""

from __future__ import annotations

import dataclasses
import datetime
import fnmatch
import functools
import json
import threading
import traceback
from typing import Any, Callable, Optional

import binaryninja as bn

from . import bn_adapter as adapter
from .core.canon import TypeCanon
from .core.compare import compare_structs, referenced_duplicates, scan_duplicates
from .core.errors import Cancelled as CoreCancelled
from .core.errors import StructMergeError
from .core.history import append_record_counted
from .core.limits import MAX_HISTORY_RECORDS, MAX_MERGE_INPUTS, MAX_MERGE_UNITS
from .core.merge import CHOICE_VARIANT, MergePolicy, choose_struct_name, merge_structs
from .core.models import split_conflicts
from .core.report import (
    INVISIBLE_CHARACTERS,
    Document,
    compare_report,
    conflict_summary,
    describe_counts,
    duplicates_report,
    group_label,
    history_report,
    merge_report,
)
from .core.rewriter import build_rewrite_plan

__all__ = ["register"]

TITLE = "Struct Merge"
MENU = "Struct Merge\\"
SETTINGS_GROUP = "struct_merge"
SETTING_POLICY = "struct_merge.defaultPolicy"
SETTING_REMOVE = "struct_merge.removeMergedTypes"
SETTING_VARIABLES = "struct_merge.rewriteVariables"
SETTING_CONFIRM = "struct_merge.confirmChanges"
SETTING_SIMILAR = "struct_merge.findSimilar"
SETTING_THRESHOLD = "struct_merge.similarityThreshold"

_UI_ONLY_SCOPES = ["SettingsProjectScope", "SettingsResourceScope"]

SETTINGS: tuple = (
    (
        SETTING_POLICY,
        {
            "title": "Default Merge Policy",
            "type": "string",
            "default": MergePolicy.PREFER_NAMED.value,
            "enum": [policy.value for policy in MergePolicy],
            "enumDescriptions": [
                "Keep the members with real names (not field_N) when members disagree.",
                "Keep the widest members when members disagree.",
                "Keep every variant inside an inline union when members disagree.",
            ],
            "description": "The policy listed first when a merge asks how to resolve conflicts. The question is "
            "only asked when members of the merged structures disagree.",
            "ignore": _UI_ONLY_SCOPES,
        },
    ),
    (
        SETTING_REMOVE,
        {
            "title": "Remove Merged Structures",
            "type": "boolean",
            "default": True,
            "description": "After a merge, remove the structures that were merged into the kept one. They are "
            "kept anyway when not every place that uses them could be examined and retyped.",
            "ignore": _UI_ONLY_SCOPES,
        },
    ),
    (
        SETTING_VARIABLES,
        {
            "title": "Retype Local Variables",
            "type": "boolean",
            "default": True,
            "description": "Also retype local variables that use a merged structure. This visits every "
            "function and can take a while in large binaries. When it is off, the merged structures are kept "
            "(variables could still use them).",
            "ignore": _UI_ONLY_SCOPES,
        },
    ),
    (
        SETTING_CONFIRM,
        {
            "title": "Confirm Before Merging",
            "type": "boolean",
            "default": True,
            "description": "Show the merge preview and ask for confirmation before anything is changed. When "
            "off, merges are applied at once (unless the preview finds layout problems) and the result report "
            "is shown afterwards.",
            "ignore": _UI_ONLY_SCOPES,
        },
    ),
    (
        SETTING_SIMILAR,
        {
            "title": "Find Similar Structures",
            "type": "boolean",
            "default": True,
            "description": "Find Duplicate Structures and Merge Duplicate Group also list structures with "
            "different sizes or members that are likely one object: no members overlap differently, at least two "
            "members agree, none has an incompatible type, no member place holds two different real member names "
            "(generated field_N names do not count as agreement), every two of them reach the similarity "
            "threshold, and structures with real names are grouped only when their names agree. They are "
            "candidates; check them before merging.",
            "ignore": _UI_ONLY_SCOPES,
        },
    ),
    (
        SETTING_THRESHOLD,
        {
            "title": "Similarity Threshold",
            "type": "number",
            "default": 50,
            "minValue": 1,
            "maxValue": 100,
            "description": "Minimum similarity score for two structures to be listed as similar: the members "
            "at the same place with the same type (a placeholder type such as void* or a different signedness "
            "counts half), minus those with different real names, as a percentage of the smaller structure's "
            "members.",
            "ignore": _UI_ONLY_SCOPES,
        },
    ),
)

_REGISTERED = False
_FORM_PAGE = 10
_CONFIRM_CONFLICTS = 8
_CONFIRM_PROBLEMS = 5


class _Cancelled(Exception):
    """The user dismissed a prompt."""


class _Busy(Exception):
    """Another Struct Merge job holds the view's lock."""


class _UserError(StructMergeError):
    """A problem the user can fix (shown as a message, not logged as a failure)."""


# ------------------------------------------------------------------- helpers


def _ui_enabled() -> bool:
    try:
        return bool(bn.core_ui_enabled())
    except Exception:
        return False


def _sentence(text: str) -> str:
    """``text`` as a sentence: first letter upper case, ending with a full stop."""
    text = " ".join(str(text).split())
    if not text:
        return text
    text = text[0].upper() + text[1:]
    return text if text[-1] in ".!?" else text + "."


def _message(title: str, text: str, *, error: bool = False) -> None:
    """Log ``text`` (prefixed with ``title``) and, in the UI, show it in a message box."""
    if error:
        adapter.log_error(f"{title}: {text}")
    else:
        adapter.log_info(text)
    if _ui_enabled():
        icon = bn.MessageBoxIcon.ErrorIcon if error else bn.MessageBoxIcon.InformationIcon
        bn.show_message_box(f"{TITLE}: {title}", text, bn.MessageBoxButtonSet.OKButtonSet, icon)


def _render(doc: Document) -> tuple:
    """``(title, Markdown, plain text)`` of ``doc``; built in the background, shown by :func:`_show_rendered`."""
    return f"{TITLE}: {doc.title}", doc.markdown(), doc.text()


def _show_rendered(rendered: tuple, bv: Any = None) -> None:
    """Show a rendered report in the report view; with ``bv`` its address links can be followed."""
    title, markdown, text = rendered
    show = getattr(bv, "show_markdown_report", None) if bv is not None else None
    if callable(show):
        show(title, markdown, text)
    else:
        bn.show_markdown_report(title, markdown, text)


def _show(doc: Document, bv: Any = None) -> None:
    """Show ``doc`` in the report view; with ``bv`` its address links can be followed."""
    _show_rendered(_render(doc), bv)


def _plural(count: int, word: str, suffix: str = "s") -> str:
    return f"{count} {word}{'' if count == 1 else suffix}"


def _setting_bool(key: str, default: bool) -> bool:
    try:
        return bool(bn.Settings().get_bool(key))
    except Exception:
        return default


def _threshold() -> float:
    try:
        value = float(bn.Settings().get_integer(SETTING_THRESHOLD))
    except Exception:
        value = 50.0
    return min(max(value, 1.0), 100.0) / 100.0


def _default_policy() -> MergePolicy:
    try:
        return MergePolicy.coerce(bn.Settings().get_string(SETTING_POLICY))
    except Exception:
        return MergePolicy.PREFER_NAMED


def _label(text: str) -> str:
    # Choice dialogs encode their entries with the 'charmap' codec (Latin-1). C1 controls and
    # bidirectional formatting characters (from names in the binary) are dropped first.
    text = text.translate(INVISIBLE_CHARACTERS)
    text = text if len(text) <= 200 else text[:197] + "..."
    return text.encode("latin-1", errors="replace").decode("latin-1")


def _ask(function: Callable[..., Any], prompt: str, title: str, labels: list) -> int:
    index = function(_label(prompt), title, [_label(label) for label in labels])
    if index is None:
        raise _Cancelled()
    index = int(index)
    if not 0 <= index < len(labels):
        raise _Cancelled()
    return index


def _ask_choice(prompt: str, title: str, labels: list) -> int:
    return _ask(bn.get_choice_input, prompt, title, labels)


def _ask_large_choice(prompt: str, title: str, labels: list) -> int:
    return _ask(bn.get_large_choice_input, prompt, title, labels)


def _ask_policy(title: str, count: int) -> MergePolicy:
    default = _default_policy()
    policies = [default] + [policy for policy in MergePolicy if policy is not default]
    prompt = f"Members disagree in {_plural(count, 'place')}. How should they be resolved?"
    index = _ask_choice(prompt, title, [p.label for p in policies])
    return policies[index]


def _ask_text(prompt: str, title: str) -> str:
    value = bn.get_text_line_input(_label(prompt), title)
    if value is None or value is False:
        raise _Cancelled()
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")
    return str(value).strip()


def _confirm(title: str, text: str) -> bool:
    answer = bn.show_message_box(title, text, bn.MessageBoxButtonSet.YesNoButtonSet, bn.MessageBoxIcon.QuestionIcon)
    return answer == bn.MessageBoxButtonResult.YesButton


def _struct_label(info: adapter.StructInfo) -> str:
    kind = ", union" if info.is_union else ""
    return f"{info.name} ({info.size:#x} bytes, {_plural(info.members, 'member')}{kind})"


def _command(title: str) -> Callable[[Callable[..., None]], Callable[..., None]]:
    """Wrap a command: cancelled prompts are silent, errors are logged and shown."""

    def decorate(func: Callable[..., None]) -> Callable[..., None]:
        @functools.wraps(func)
        def wrapper(bv: Any, *args: Any) -> None:
            try:
                func(bv, *args)
            except _Cancelled:
                return
            except _Busy:
                _message(title, "Another Struct Merge task is still running on this file. Try again when it has "
                         "finished.", error=True)
            except StructMergeError as exc:
                _message(title, _sentence(str(exc)), error=True)
            except Exception as exc:
                adapter.log_error(f"{title} failed:\n{traceback.format_exc()}")
                _message(title, f"The command failed unexpectedly: {exc}", error=True)

        return wrapper

    return decorate


# --------------------------------------------------------------------- jobs


class _Job(bn.BackgroundTaskThread):
    """Runs ``work(job)`` in the background and reports its outcome."""

    def __init__(self, bv: Any, title: str, work: Callable[["_Job"], None], lock: threading.Lock) -> None:
        super().__init__(f"{TITLE}: {title}", True)
        self.bv = bv
        self.title = title
        self.work = work
        self.error: Optional[str] = None
        self._lock = lock
        self._released = False
        self._release_guard = threading.Lock()

    def release(self) -> None:
        with self._release_guard:
            if self._released:
                return
            self._released = True
        self._lock.release()

    def run(self) -> None:
        try:
            self.work(self)
        except (_Cancelled, adapter.Cancelled, CoreCancelled):
            # A dismissed dialog or a cancelled task: logged, never shown as an error.
            adapter.log_info(f"{self.title}: cancelled")
        except StructMergeError as exc:
            self.error = str(exc)
            self.notify(_sentence(str(exc)), error=True)
        except Exception as exc:
            self.error = str(exc)
            adapter.log_error(f"{self.title} failed:\n{traceback.format_exc()}")
            self.notify(f"The command failed unexpectedly: {exc}", error=True)
        finally:
            self.release()

    def step(self, text: str) -> None:
        self.progress = f"{TITLE}: {text}"

    def reporter(self, text: str) -> Callable[[int, int], None]:
        def report(done: int, total: int) -> None:
            self.progress = f"{TITLE}: {text} ({done * 100 // max(total, 1)}%)"

        return report

    def is_cancelled(self) -> bool:
        return bool(self.cancelled)

    def on_main(self, func: Callable[[], Any]) -> Any:
        """Run ``func`` on the UI thread, wait for it and return its result."""
        box: dict[str, Any] = {}

        def call() -> None:
            try:
                box["value"] = func()
            except BaseException as exc:  # re-raised in the background thread below
                box["error"] = exc

        if _ui_enabled() and not bn.is_main_thread():
            bn.execute_on_main_thread_and_wait(call)
        else:
            call()
        if "error" in box:
            raise box["error"]
        return box.get("value")

    def notify(self, text: str, *, error: bool = False) -> None:
        try:
            self.on_main(lambda: _message(self.title, text, error=error))
        except Exception:
            adapter.log_error(text)


def _start(bv: Any, title: str, work: Callable[[_Job], None], lock: Optional[threading.Lock] = None) -> _Job:
    """Run ``work`` in a background job that holds ``lock`` (default: the view's lock) while it runs."""
    if lock is None:
        lock = adapter.session_lock(bv)
    if not lock.acquire(blocking=False):
        raise _Busy()
    job: Optional[_Job] = None
    try:
        job = _Job(bv, title, work, lock)
        job.start()
    except BaseException:
        if job is None:
            lock.release()
        else:
            job.release()
        raise
    return job


# ------------------------------------------------------------ merge pipeline


@dataclasses.dataclass
class _Request:
    """What the user asked for; the choices made along the way are filled in."""

    target: str
    names: list
    """The kept structure first, then the ones merged into it."""
    policy: Optional[MergePolicy] = None
    """None: ask when members disagree (or no policy is needed)."""
    policy_asked: bool = False
    decisions: dict = dataclasses.field(default_factory=dict)
    """``{target name: {choice key: option index}}`` from individual resolution."""
    cascade: Optional[bool] = None
    """Also merge referenced duplicates; None: ask when there are any."""
    fingerprint: Optional[tuple] = None
    """The source definitions the preview was made from."""


@dataclasses.dataclass
class _Unit:
    names: list
    merged: Any
    conflicts: list
    choices: list


@dataclasses.dataclass
class _Outcome:
    snapshot: Any
    units: list
    plan: Any
    scan: Any
    policy: Optional[MergePolicy]
    remove_old: bool
    doc: Document

    @property
    def primary(self) -> _Unit:
        return self.units[0]

    @property
    def choices(self) -> list:
        return [(unit, choice) for unit in self.units for choice in unit.choices]

    @property
    def conflicts(self) -> tuple:
        """``(real conflicts, reconciled entries)`` of all units."""
        return split_conflicts(c for unit in self.units for c in unit.conflicts)

    @property
    def conflict_count(self) -> int:
        """Real conflicts (something was dropped, renamed or combined); reconciled entries are not counted."""
        return len(self.conflicts[0])

    @property
    def reconciled_count(self) -> int:
        return len(self.conflicts[1])


_PREVIEWS: dict = {}
"""``{session key: _Request}`` of the last preview per open file, oldest first."""
_PREVIEWS_GUARD = threading.Lock()
_MAX_PREVIEWS = 8
"""Previews kept at once; the oldest is dropped first (files closed meanwhile never collect theirs)."""


def _store_preview(bv: Any, request: _Request) -> None:
    with _PREVIEWS_GUARD:
        key = adapter.session_key(bv)
        _PREVIEWS.pop(key, None)
        _PREVIEWS[key] = request
        while len(_PREVIEWS) > _MAX_PREVIEWS:
            _PREVIEWS.pop(next(iter(_PREVIEWS)))


def _take_preview(bv: Any) -> Optional[_Request]:
    with _PREVIEWS_GUARD:
        return _PREVIEWS.get(adapter.session_key(bv))


def _drop_preview(bv: Any) -> None:
    with _PREVIEWS_GUARD:
        _PREVIEWS.pop(adapter.session_key(bv), None)


def _has_preview(bv: Any) -> bool:
    with _PREVIEWS_GUARD:
        return adapter.session_key(bv) in _PREVIEWS


def _merge_units(job: _Job, request: _Request, snapshot: Any, canon: TypeCanon, cascade: list,
                 policy: MergePolicy) -> list:
    aliases = {old: target for target, unit in cascade for old in unit if old != target}
    units = []
    for target, names in [(request.target, request.names)] + cascade:
        sources = [snapshot.structs[name] for name in names]
        choices: list = []
        merged, conflicts = merge_structs(
            sources,
            policy,
            name=target,
            aliases=aliases,
            canon=canon,
            inherited=adapter.inherited_members(snapshot, target),
            decisions=request.decisions.get(target, {}),
            choices=choices,
        )
        units.append(_Unit(names, merged, conflicts, choices))
    return units


def _keep_reasons(snapshot: Any, scan: Any) -> list:
    reasons = []
    if not scan.variables:
        reasons.append("local variables were not examined (the setting Retype Local Variables is off), so some "
                       "may still use them")
    if scan.warnings:
        reasons.append(f"{_plural(len(scan.warnings), 'place')} could not be examined")
    if snapshot.incomplete:
        reasons.append(f"{_plural(len(snapshot.incomplete), 'type')} could not be examined completely")
    return reasons


def _fingerprint(snapshot: Any, groups: list) -> tuple:
    """The definitions of every structure in ``groups`` (lists of names), as the snapshot has them."""
    return tuple((name, snapshot.structs.get(name)) for names in groups for name in names)


def _prepare(job: _Job, bv: Any, request: _Request, previous: Optional[_Outcome] = None,
             expected: Optional[tuple] = None) -> _Outcome:
    """Read, ask what has to be asked, merge, scan and plan (nothing is changed).

    With ``previous`` (an outcome for the same structures) its snapshot and usage
    scan are reused; only the merge is done again (with the new decisions). With
    ``expected`` (the fingerprint of a preview) the structures must still be what
    the preview showed; nothing is asked then.
    """
    names = [request.target] + [name for name in dict.fromkeys(request.names) if name != request.target]
    if len(names) < 2:
        raise _UserError("Choose at least two structures to merge")
    request.names = names
    if previous is not None:
        snapshot = previous.snapshot
    else:
        snapshot = adapter.snapshot_types(bv, progress=job.reporter("reading types"), cancelled=job.is_cancelled)
    missing = [name for name in names if name not in snapshot.structs]
    if missing:
        reasons = [w for w in snapshot.warnings if any(w.startswith(f"{name}:") for name in missing)]
        detail = f" ({'; '.join(reasons[:3])})" if reasons else ""
        raise _UserError(f"Cannot read {', '.join(missing)}{detail}")
    canon = TypeCanon(snapshot.graph)
    cascade = []
    if request.cascade is not False:
        job.step("finding referenced duplicates")
        cascade = referenced_duplicates(snapshot.structs, names, canon=canon, limit=MAX_MERGE_UNITS - 1,
                                        cancelled=job.is_cancelled)
    if cascade and request.cascade is None:
        listing = "\n".join(f"  {', '.join(unit[1:])} into {target}" for target, unit in cascade[:10])
        more = f"\n  ... and {len(cascade) - 10} more" if len(cascade) > 10 else ""
        question = (
            f"The structures being merged refer to other structures that are duplicates of each other:\n\n"
            f"{listing}{more}\n\nMerge those as well, in the same step? Then references to them agree "
            "instead of being reported as conflicts."
        )
        request.cascade = bool(job.on_main(lambda: _confirm(f"{TITLE}: Merge Referenced Duplicates", question)))
        if not request.cascade:
            cascade = []
    request.fingerprint = _fingerprint(snapshot, [names] + [unit for _, unit in cascade])
    if expected is not None and request.fingerprint != expected:
        raise _UserError("The structures changed after the preview was made. Run Preview Merge again")
    policy = request.policy or _default_policy()
    units = _merge_units(job, request, snapshot, canon, cascade, policy)
    disagreements = sum(1 for unit in units for choice in unit.choices if choice.kind == CHOICE_VARIANT)
    if request.policy is None and disagreements and not request.policy_asked and expected is None:
        request.policy = job.on_main(lambda: _ask_policy(f"{TITLE}: Merge", disagreements))
        request.policy_asked = True
        if request.policy is not policy:
            units = _merge_units(job, request, snapshot, canon, cascade, request.policy)
        policy = request.policy
    used = policy if disagreements else None
    if job.is_cancelled():
        raise adapter.Cancelled("cancelled")
    old = [name for unit in units for name in unit.names if name != unit.merged.name]
    if previous is not None:
        scan = previous.scan
    else:
        targets = [unit.merged.name for unit in units]
        scan = adapter.collect_usages(
            bv,
            old,
            include_variables=_setting_bool(SETTING_VARIABLES, True),
            kept=targets,
            progress=job.reporter("finding uses"),
            cancelled=job.is_cancelled,
        )
    primary = units[0]
    job.step("planning the rewrite")
    plan = build_rewrite_plan(
        primary.merged, primary.names, snapshot.graph, scan.usages, incomplete=snapshot.incomplete,
        extra=[(unit.merged, unit.names) for unit in units[1:]], kept_usages=scan.kept_usages,
        cancelled=job.is_cancelled,
    )
    warnings = list(plan.warnings)
    if scan.warnings:
        warnings += scan.warnings[:10] + ([f"... and {len(scan.warnings) - 10} more"] if len(scan.warnings) > 10 else [])
    plan = dataclasses.replace(plan, warnings=warnings, keep_reasons=_keep_reasons(snapshot, scan))
    remove_old = _setting_bool(SETTING_REMOVE, True)
    outcome = _Outcome(snapshot, units, plan, scan, used, remove_old, Document(""))
    outcome.doc = _merge_doc(outcome)
    return outcome


def _policy_text(outcome: _Outcome) -> str:
    if outcome.policy is None:
        return "not needed, no members disagree in type or layout"
    return outcome.policy.label


def _chosen_count(outcome: _Outcome) -> int:
    return sum(1 for _, choice in outcome.choices if choice.chosen != choice.default)


def _merge_doc(outcome: _Outcome, result: Any = None) -> Document:
    primary = outcome.primary
    snapshot = outcome.snapshot
    return merge_report(
        [snapshot.structs[name] for name in primary.names],
        primary.merged,
        primary.conflicts,
        outcome.plan,
        _policy_text(outcome),
        remove_old=outcome.remove_old,
        result=result,
        chosen=_chosen_count(outcome),
        others=[([snapshot.structs[name] for name in unit.names], unit.merged, unit.conflicts)
                for unit in outcome.units[1:]],
    )


def _confirmation_text(outcome: _Outcome) -> str:
    primary = outcome.primary
    plan = outcome.plan
    old = primary.names[1:]
    lines = [f"Merge {', '.join(old)} into {primary.merged.name}?", ""]
    lines.append(
        f"Result: {primary.merged.size:#x} bytes, {_plural(len(primary.merged.data_members), 'member')}. "
        f"Policy: {_policy_text(outcome)}."
    )
    for unit in outcome.units[1:]:
        lines.append(f"Also merged: {', '.join(unit.names[1:])} into {unit.merged.name}.")
    conflicts, reconciled = outcome.conflicts
    if conflicts:
        lines += ["", f"Conflicts ({len(conflicts)}):"]
        for conflict in conflicts[:_CONFIRM_CONFLICTS]:
            lines.append(f"  {conflict.offset:#x} {conflict.kind}: {conflict.resolution}")
        if len(conflicts) > _CONFIRM_CONFLICTS:
            lines.append(f"  ... and {len(conflicts) - _CONFIRM_CONFLICTS} more (see the preview)")
    else:
        lines += ["", "Conflicts: none, nothing is dropped."]
    if reconciled:
        lines.append(
            f"Reconciled without losing anything: {_plural(len(reconciled), 'difference')} (generated names "
            "replaced by real ones, other spellings of the same type, inline and written-out forms of the same "
            "members; see the preview)."
        )
    lines += ["", f"Retyped: {describe_counts(plan.counts()) or 'nothing else'}."]
    if plan.removals:
        if not outcome.remove_old:
            lines.append(f"Kept afterwards (removal is turned off): {', '.join(plan.removals)}.")
        elif plan.keep_reasons:
            lines.append(f"Kept afterwards, because {'; '.join(plan.keep_reasons)}: {', '.join(plan.removals)}.")
        else:
            lines.append(f"Removed afterwards: {', '.join(plan.removals)}.")
    problems = plan.problems
    if problems:
        lines += ["", f"Layout problems ({len(problems)}): these places would overlap their neighbours:"]
        for site in problems[:_CONFIRM_PROBLEMS]:
            lines.append(f"  {site.owner} {site.location}: {site.problem}")
        if len(problems) > _CONFIRM_PROBLEMS:
            lines.append(f"  ... and {len(problems) - _CONFIRM_PROBLEMS} more (see the preview)")
    if plan.warnings:
        lines.append(f"{_plural(len(plan.warnings), 'warning')}: see the preview.")
    lines += ["", "The change can be undone with Undo. No: keep the preview and decide later with "
              "Apply Previewed Merge."]
    text = "\n".join(lines)
    return text if len(text) <= 6000 else text[:5997] + "..."


def _resolve_individually(outcome: _Outcome, request: _Request) -> None:
    """Ask, page by page, how every conflict with alternatives is resolved; fills ``request.decisions``."""
    items = outcome.choices
    pages = [items[i:i + _FORM_PAGE] for i in range(0, len(items), _FORM_PAGE)]
    decisions: dict = {}
    for number, page in enumerate(pages, 1):
        fields: list = [bn.LabelField(_label(
            f"Choose what to keep (page {number} of {len(pages)}). The preview lists every conflict."
        ))]
        choice_fields = []
        for unit, choice in page:
            where = f" in {unit.merged.name}" if unit is not outcome.primary else ""
            subject = f" {choice.member}" if choice.member else ""
            prompt = f"{choice.offset:#x}{subject}{where} ({'name' if choice.kind != CHOICE_VARIANT else 'members'})"
            field = bn.ChoiceField(_label(prompt), [_label(option) for option in choice.options], choice.chosen)
            fields.append(field)
            choice_fields.append((unit, choice, field))
        if not bn.get_form_input(fields, f"{TITLE}: Resolve Conflicts"):
            raise _Cancelled()
        for unit, choice, field in choice_fields:
            value = field.result
            if isinstance(value, int) and 0 <= value < len(choice.options):
                decisions.setdefault(unit.merged.name, {})[choice.key] = value
    request.decisions = decisions


def _run_merge(job: _Job, bv: Any, request: _Request, mode: str = "merge") -> None:
    """``mode``: ``merge`` (preview, confirm, apply), ``preview`` (preview only) or ``apply`` (a stored preview)."""
    if mode == "apply":
        expected = request.fingerprint
        try:
            outcome = _prepare(job, bv, request, expected=expected)
        except _UserError:
            _drop_preview(bv)
            raise
        _apply(job, bv, outcome, request)
        return
    outcome = _prepare(job, bv, request)
    if mode == "preview":
        _store_preview(bv, request)
        preview = _render(outcome.doc)
        job.on_main(lambda: _show_rendered(preview, bv))
        job.notify(
            f"The preview of merging {', '.join(request.names[1:])} into {request.target} is open. Nothing was "
            "changed; run Apply Previewed Merge to apply it."
        )
        return
    confirm = _setting_bool(SETTING_CONFIRM, True)
    if not confirm:
        if outcome.plan.problems:
            _store_preview(bv, request)
            problems = _render(outcome.doc)
            job.on_main(lambda: _show_rendered(problems, bv))
            raise _UserError(
                f"The merge was not applied: {_plural(len(outcome.plan.problems), 'place')} would overlap "
                "neighbouring members or variables (see Layout problems in the preview). Check them, then run "
                "Apply Previewed Merge to apply it anyway"
            )
        _apply(job, bv, outcome, request)
        return
    preview = _render(outcome.doc)
    job.on_main(lambda: _show_rendered(preview, bv))
    if outcome.choices and not request.decisions:
        count = len(outcome.choices)
        prompt = f"{_plural(count, 'conflict')} can be resolved in more than one way."
        options = ["Use the resolutions shown in the preview", "Choose how to resolve each of them..."]
        if job.on_main(lambda: _ask_choice(prompt, f"{TITLE}: Merge", options)) == 1:
            job.on_main(lambda: _resolve_individually(outcome, request))
            outcome = _prepare(job, bv, request, outcome)
            resolved = _render(outcome.doc)
            job.on_main(lambda: _show_rendered(resolved, bv))
    question = _confirmation_text(outcome)
    if not job.on_main(lambda: _confirm(f"{TITLE}: Merge", question)):
        _store_preview(bv, request)
        adapter.log_info(f"merge into {request.target} cancelled; Apply Previewed Merge can apply it later")
        return
    _apply(job, bv, outcome, request)


def _apply(job: _Job, bv: Any, outcome: _Outcome, request: _Request) -> None:
    if job.is_cancelled():
        raise adapter.Cancelled("cancelled")
    job.step("applying")
    primary = outcome.primary
    report = job.reporter("applying")
    result = adapter.apply_merge(
        bv,
        outcome.snapshot,
        primary.names,
        primary.merged,
        outcome.plan,
        outcome.scan,
        remove_old=outcome.remove_old,
        extra=[(unit.names, unit.merged) for unit in outcome.units[1:]],
        keep_reasons=outcome.plan.keep_reasons,
        progress=report,
        cancelled=job.is_cancelled,
    )
    report(1, 1)  # skipped or empty phases leave part of the count unused
    _drop_preview(bv)
    dropped = _record(bv, outcome, result)
    doc = _merge_doc(outcome, result)
    if dropped:
        doc.paragraph(_history_dropped(dropped))
    rendered = _render(doc)
    job.on_main(lambda: _show_rendered(rendered, bv))
    job.notify(_summary(outcome, result, dropped))


def _summary(outcome: _Outcome, result: Any, dropped: int = 0) -> str:
    primary = outcome.primary
    old = primary.names[1:]
    text = (
        f"Merged {', '.join(old)} into {primary.merged.name} ({primary.merged.size:#x} bytes, "
        f"{_plural(len(primary.merged.data_members), 'member')}, {conflict_summary(*outcome.conflicts)})."
    )
    if len(outcome.units) > 1:
        text += f" Also merged {_plural(len(outcome.units) - 1, 'group')} of referenced duplicates."
    parts = [f"Retyped {describe_counts(result.retyped) or 'nothing'}"]
    if result.unchanged:
        parts.append(f"{result.unchanged} already up to date")
    if result.skipped:
        parts.append(f"{len(result.skipped)} skipped (see the log)")
        for item in result.skipped[:50]:
            adapter.log_warn(f"skipped {item}")
    text += " " + "; ".join(parts) + "."
    if result.removed:
        text += f" Removed {', '.join(result.removed)}."
    if result.kept and outcome.remove_old:
        text += f" Kept {', '.join(result.kept)} because {'; '.join(result.keep_reasons)}."
    if result.warnings:
        text += f" {_plural(len(result.warnings), 'warning')} (see the log)."
        for item in result.warnings[:50]:
            adapter.log_warn(item)
    if dropped:
        text += " " + _history_dropped(dropped)
    return text


def _history_dropped(dropped: int) -> str:
    return (f"At least {_plural(dropped, 'older history record')} {'was' if dropped == 1 else 'were'} dropped "
            f"(the merge history keeps at most {MAX_HISTORY_RECORDS} records; see the log).")


def _record(bv: Any, outcome: _Outcome, result: Any) -> int:
    """Add the merge to the history; returns how many older records were dropped to make room."""
    try:
        records, problem, dropped = adapter.load_history_counted(bv)
        if records is None:  # written by a newer version: left unchanged, this merge is not recorded
            adapter.log_warn(problem)
            return 0
        if problem:
            adapter.log_warn(problem)
        time = datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0).isoformat()
        policy = outcome.policy.value if outcome.policy is not None else ""
        primary = outcome.primary
        record = adapter.record_for(primary.merged, outcome.plan, policy, outcome.conflict_count, result, time,
                                    reconciled=outcome.reconciled_count)
        kept, trimmed = append_record_counted(records, record)
        adapter.save_history(bv, kept)
        if trimmed:
            adapter.log_warn(f"at least {trimmed} older merge history records were dropped to make room for this "
                             f"merge (the history keeps at most {MAX_HISTORY_RECORDS} records)")
        return dropped + trimmed
    except Exception as exc:  # the merge itself is done; only the log entry is missing
        adapter.log_warn(f"the merge history could not be updated: {exc}")
        return 0


# ------------------------------------------------------------------ dialogs


_PATTERN_PROMPT = "Name pattern (* matches any text, ? one character; not case sensitive)"


def _matching(names: list, pattern: str) -> list:
    """The names in ``names`` that match the shell-style ``pattern`` (not case sensitive), in order."""
    folded = pattern.casefold()
    return [name for name in names if fnmatch.fnmatchcase(name.casefold(), folded)]


def _pick_by_pattern(remaining: list, title: str, room: int) -> list:
    pattern = _ask_text(_PATTERN_PROMPT, title)
    if not pattern:
        return []
    matches = _matching([info.name for info in remaining], pattern)
    if not matches:
        _message("Merge Structures", f"No structure matches the pattern {pattern!r}.")
        return []
    if len(matches) > room:
        _message("Merge Structures", f"{len(matches)} structures match {pattern!r}; one merge takes at most "
                 f"{MAX_MERGE_INPUTS}, so only the first {room} were added.")
    return matches[:room]


def _list_structures(job: _Job, bv: Any, what: str) -> tuple:
    """``(infos, qualified names)`` of the view's structures, read in the background job."""
    infos, qualified = adapter.list_structures(bv, progress=job.reporter("listing structures"),
                                               cancelled=job.is_cancelled)
    if len(infos) < 2:
        raise _UserError(f"This view needs at least two structures or unions to {what}")
    return infos, qualified


def _choose_from(infos: list, title: str, target_name: Optional[str] = None) -> _Request:
    """Ask for the structure to keep and the structures to merge into it (dialogs: main thread)."""
    if target_name is None:
        target = infos[_ask_large_choice("Structure to keep (the others are merged into it)", title,
                                         [_struct_label(info) for info in infos])]
    else:
        target = next((info for info in infos if info.name == target_name), None)
        if target is None:
            raise _UserError(f"{target_name} is not a structure of this view")
    # Unions merge only with unions, structures only with structures.
    candidates = [info for info in infos if info.is_union == target.is_union and info.name != target.name]
    if not candidates:
        kind = "unions" if target.is_union else "structures"
        raise _UserError(f"There are no other {kind} to merge into {target.name}")
    chosen = [target.name]
    while len(chosen) < MAX_MERGE_INPUTS:
        remaining = [info for info in candidates if info.name not in chosen]
        if not remaining:
            break
        remaining.sort(key=lambda info: (info.size != target.size, info.name.casefold(), info.name))
        labels = [_struct_label(info) for info in remaining]
        extra = ["(select several by name pattern...)"]
        if len(chosen) > 1:
            extra.insert(0, f"(done: merge {_plural(len(chosen) - 1, 'structure')} into {target.name})")
        prompt = (f"Structure to merge into {target.name}" if len(chosen) == 1
                  else f"Another structure to merge into {target.name}, or done")
        try:
            index = _ask_large_choice(prompt, title, extra + labels)
        except _Cancelled:
            if len(chosen) > 1:
                break  # closing the dialog after choosing at least one means "done"
            raise
        if len(chosen) > 1 and index == 0:
            break
        if index == len(extra) - 1:
            chosen.extend(_pick_by_pattern(remaining, title, MAX_MERGE_INPUTS - len(chosen)))
            continue
        chosen.append(remaining[index - len(extra)].name)
    if len(chosen) < 2:
        raise _Cancelled()
    return _Request(target.name, chosen)


# ------------------------------------------------------------------ commands


def _scan_settings() -> tuple:
    return _setting_bool(SETTING_SIMILAR, True), _threshold()


def _scan(job: _Job, bv: Any) -> tuple:
    structs, warnings = adapter.read_all_structures(
        bv, progress=job.reporter("reading structures"), cancelled=job.is_cancelled
    )
    for warning in warnings[:50]:
        adapter.log_warn(f"skipped {warning}")
    graph = adapter.read_type_graph(bv, progress=job.reporter("reading types"), cancelled=job.is_cancelled)
    job.step("comparing structures")
    canon = TypeCanon(graph)
    similar, threshold = _scan_settings()
    scan = scan_duplicates(structs, canon=canon, similar=similar, threshold=threshold, cancelled=job.is_cancelled)
    return scan, structs, warnings


@_command("Find Duplicate Structures")
def find_duplicates(bv: Any) -> None:
    def work(job: _Job) -> None:
        scan, structs, warnings = _scan(job, bv)
        doc = duplicates_report(scan, structs)
        if warnings:
            doc.paragraph(f"{_plural(len(warnings), 'structure')} could not be read and {'was' if len(warnings) == 1 else 'were'} "
                          "skipped (see the log).")
        rendered = _render(doc)
        job.on_main(lambda: _show_rendered(rendered, bv))

    _start(bv, "Find Duplicate Structures", work)


def _choose_pair(infos: list, title: str, first_name: Optional[str] = None) -> tuple:
    """Ask for the two structures to compare (dialogs: main thread)."""
    if first_name is None:
        first = infos[_ask_large_choice("First structure", title, [_struct_label(info) for info in infos])]
    else:
        first = next((info for info in infos if info.name == first_name), None)
        if first is None:
            raise _UserError(f"{first_name} is not a structure of this view")
    rest = [info for info in infos if info.name != first.name]
    rest.sort(key=lambda info: (info.size != first.size, info.name.casefold(), info.name))
    second = rest[_ask_large_choice(f"Compare {first.name} with", title, [_struct_label(i) for i in rest])]
    return first, second


def _compare(bv: Any, title: str, first_name: Optional[str] = None) -> None:
    def work(job: _Job) -> None:
        infos, qualified = _list_structures(job, bv, "compare")
        first, second = job.on_main(lambda: _choose_pair(infos, title, first_name))
        job.step("reading structures")
        structs = adapter.read_structures(bv, [first.name, second.name], qualified)
        graph = adapter.read_type_graph(bv, progress=job.reporter("reading types"), cancelled=job.is_cancelled)
        a, b = structs[first.name], structs[second.name]
        job.step("comparing structures")
        rendered = _render(compare_report(a, b, compare_structs(a, b, TypeCanon(graph))))
        job.on_main(lambda: _show_rendered(rendered, bv))

    _start(bv, "Compare Structures", work)


def _merge(bv: Any, job_title: str, title: str, mode: str = "merge", target_name: Optional[str] = None) -> None:
    """List the structures and ask what to merge in a background job, then run the merge there."""

    def work(job: _Job) -> None:
        infos, _ = _list_structures(job, bv, "merge")
        request = job.on_main(lambda: _choose_from(infos, title, target_name))
        _run_merge(job, bv, request, mode)

    _start(bv, job_title, work)


@_command("Compare Structures")
def compare_structures(bv: Any) -> None:
    _compare(bv, f"{TITLE}: Compare")


@_command("Merge Structures")
def merge_structures(bv: Any) -> None:
    _merge(bv, "Merge Structures", f"{TITLE}: Merge")


@_command("Preview Merge")
def preview_merge(bv: Any) -> None:
    _merge(bv, "Preview Merge", f"{TITLE}: Preview Merge", "preview")


@_command("Apply Previewed Merge")
def apply_previewed_merge(bv: Any) -> None:
    request = _take_preview(bv)
    if request is None:
        raise _UserError("There is no previewed merge for this file. Run Preview Merge first")
    _start(bv, "Apply Previewed Merge", lambda job: _run_merge(job, bv, request, "apply"))


_KEEP_MATCHING = "(keep only the structures whose names match a pattern...)"
_DROP_MATCHING = "(leave out the structures whose names match a pattern...)"


def _filter_by_pattern(names: list, title: str, keep: bool) -> list:
    """``names`` after keeping (``keep``) or leaving out the names matching a pattern the user enters.

    ``names`` itself comes back when the prompt is closed, nothing matches or fewer
    than two structures would stay (the user is told why).
    """
    try:
        pattern = _ask_text(_PATTERN_PROMPT, title)
    except _Cancelled:
        return names
    if not pattern:
        return names
    matches = set(_matching(names, pattern))
    if not matches:
        _message("Merge Duplicate Group", f"No structure of the group matches the pattern {pattern!r}.")
        return names
    result = [name for name in names if (name in matches) == keep]
    if len(result) < 2:
        what = "keeping only those" if keep else "leaving those out"
        _message("Merge Duplicate Group", f"{_plural(len(matches), 'structure')} match {pattern!r}; {what} "
                 f"would leave {_plural(len(result), 'structure')}, and a merge needs at least two. Nothing was "
                 "changed.")
        return names
    return result


def _exclude_members(names: list, title: str) -> list:
    """Let the user leave structures out of a group (at least two stay).

    Structures can be left out one at a time, or several at once by keeping only
    (or leaving out) the names that match a pattern; "start over" brings back
    every structure of the group.
    """
    full = list(names)
    names = list(names)
    while len(names) > 2:
        extra = [f"(merge these {len(names)} structures)", _KEEP_MATCHING, _DROP_MATCHING]
        if len(names) < len(full):
            extra.append(f"(start over with all {len(full)} structures)")
        labels = extra + [f"Leave out {name}" for name in names]
        index = _ask_large_choice("Leave structures out of the merge, or continue", title, labels)
        if index == 0:
            break
        if index in (1, 2):
            names = _filter_by_pattern(names, title, keep=index == 1)
        elif index == 3 and len(extra) == 4:
            names = list(full)
        else:
            del names[index - len(extra)]
    return names


@_command("Merge Duplicate Group")
def merge_duplicate_group(bv: Any) -> None:
    title = f"{TITLE}: Merge Duplicate Group"

    def work(job: _Job) -> None:
        scan, _, _ = _scan(job, bv)
        groups = scan.groups
        if not groups:
            what = "duplicate or similar structures" if scan.similar else "structures with the same layout"
            job.notify(f"No {what} were found among {_plural(scan.scanned, 'structure')}.")
            return

        def choose() -> _Request:
            labels = [group_label(number, group) for number, group in enumerate(groups, 1)]
            group = groups[_ask_large_choice("Group of structures to merge (numbered as in Find Duplicate "
                                             "Structures)", title, labels)]
            names = list(group.names)
            if len(names) > MAX_MERGE_INPUTS:
                _message("Merge Duplicate Group", f"This group has {len(names)} structures; one merge takes at "
                         f"most {MAX_MERGE_INPUTS}. Leave some out (several at once by name pattern), or the first "
                         f"{MAX_MERGE_INPUTS} are merged now; run the command again for the rest.")
            names = _exclude_members(names, title)[:MAX_MERGE_INPUTS]
            suggested = choose_struct_name(names)
            names.sort(key=lambda name: name != suggested)
            target = names[_ask_choice("Structure to keep (the others are merged into it)", title, names)]
            return _Request(target, [target] + [name for name in names if name != target])

        request = job.on_main(choose)
        _run_merge(job, bv, request)

    _start(bv, "Merge Duplicate Group", work)


@_command("Show Merge History")
def show_history(bv: Any) -> None:
    def work(job: _Job) -> None:
        records, problem = adapter.load_history(bv)
        doc = history_report(records or [])
        if problem:
            doc.paragraph(_sentence(problem))
        rendered = _render(doc)
        job.on_main(lambda: _show_rendered(rendered, bv))

    # Reading the history changes nothing, so it does not wait for (or block) a running merge.
    _start(bv, "Show Merge History", work, threading.Lock())


# ---------------------------------------------------------- context commands


def _types_at_address(bv: Any, address: int) -> list:
    try:
        variable = bv.get_data_var_at(address)
    except Exception:
        return []
    return [variable.type] if variable is not None and variable.type is not None else []


def _types_of_instruction(instruction: Any) -> list:
    types = []
    expr_type = getattr(instruction, "expr_type", None)
    if expr_type is not None:
        types.append(expr_type)
    try:
        variables = list(getattr(instruction, "vars", None) or [])
    except Exception:
        variables = []
    for variable in variables:
        var_type = getattr(variable, "type", None)
        if var_type is not None:
            types.append(var_type)
    return types


def _here(bv: Any, types: list) -> Optional[str]:
    try:
        return adapter.structure_named(bv, types)
    except Exception:
        return None


def _merge_here(bv: Any, types: list) -> None:
    name = _here(bv, types)
    if name is None:
        raise _UserError("There is no structure at the cursor")
    _merge(bv, "Merge Structures", f"{TITLE}: Merge Into {name}", target_name=name)


def _compare_here(bv: Any, types: list) -> None:
    name = _here(bv, types)
    if name is None:
        raise _UserError("There is no structure at the cursor")
    _compare(bv, f"{TITLE}: Compare {name}", name)


@_command("Merge Into Structure at Cursor")
def merge_here_address(bv: Any, address: int) -> None:
    _merge_here(bv, _types_at_address(bv, address))


@_command("Merge Into Structure at Cursor")
def merge_here_instruction(bv: Any, instruction: Any) -> None:
    _merge_here(bv, _types_of_instruction(instruction))


@_command("Compare Structure at Cursor")
def compare_here_address(bv: Any, address: int) -> None:
    _compare_here(bv, _types_at_address(bv, address))


@_command("Compare Structure at Cursor")
def compare_here_instruction(bv: Any, instruction: Any) -> None:
    _compare_here(bv, _types_of_instruction(instruction))


def _valid_address(bv: Any, address: int) -> bool:
    return _here(bv, _types_at_address(bv, address)) is not None


def _valid_instruction(bv: Any, instruction: Any) -> bool:
    return _here(bv, _types_of_instruction(instruction)) is not None


# -------------------------------------------------------------- registration


def command_table() -> list:
    """``(name, description, action, is_valid)`` for every global command."""
    return [
        (MENU + "Find Duplicate Structures", "List identical, same-layout and similar structures", find_duplicates,
         None),
        (MENU + "Compare Structures...", "Compare two structures member by member", compare_structures, None),
        (MENU + "Merge Structures...", "Merge chosen structures into one and retype their uses", merge_structures,
         None),
        (
            MENU + "Merge Duplicate Group...",
            "Merge a group found by Find Duplicate Structures and retype their uses",
            merge_duplicate_group,
            None,
        ),
        (MENU + "Preview Merge...", "Show what a merge would change without changing anything", preview_merge, None),
        (MENU + "Apply Previewed Merge", "Apply the merge shown by the last preview", apply_previewed_merge,
         _has_preview),
        (MENU + "Show Merge History", "List the merges done in this database", show_history, None),
    ]


def context_table() -> list:
    """``(kind, name, description, action, is_valid)`` for the commands that start at the cursor."""
    merge = MENU + "Merge Into Structure at Cursor..."
    compare = MENU + "Compare Structure at Cursor With..."
    return [
        ("address", merge, "Merge other structures into the structure of the data variable at the cursor",
         merge_here_address, _valid_address),
        ("address", compare, "Compare the structure of the data variable at the cursor with another one",
         compare_here_address, _valid_address),
        ("hlil_instruction", merge, "Merge other structures into the structure used by the expression at the cursor",
         merge_here_instruction, _valid_instruction),
        ("hlil_instruction", compare, "Compare the structure used by the expression at the cursor with another one",
         compare_here_instruction, _valid_instruction),
    ]


def _register_settings() -> None:
    settings = bn.Settings()
    settings.register_group(SETTINGS_GROUP, TITLE)
    for key, properties in SETTINGS:
        # Binary Ninja returns False for a key that is registered already (the plugin loaded twice).
        if not settings.register_setting(key, json.dumps(properties)) and not settings.contains(key):
            adapter.log_warn(f"could not register setting {key}")


def register() -> bool:
    """Register settings and commands once; later calls do nothing and return False."""
    global _REGISTERED
    if _REGISTERED:
        return False
    _REGISTERED = True
    _register_settings()
    for name, description, action, is_valid in command_table():
        bn.PluginCommand.register(name, description, action, is_valid)
    for kind, name, description, action, is_valid in context_table():
        if kind == "address":
            bn.PluginCommand.register_for_address(name, description, action, is_valid)
        else:
            bn.PluginCommand.register_for_high_level_il_instruction(name, description, action, is_valid)
    return True
