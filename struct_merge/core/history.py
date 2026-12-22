"""The merge history: a small JSON log stored in the analysis database.

The stored text is untrusted (databases are shared), so :func:`loads_history`
checks the size, the nesting depth, every key and every value before anything is
used, and reports every problem as :class:`ParseError`.
"""

from __future__ import annotations

import datetime
import json
import re
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Iterable

from .checks import check_int, check_text
from .errors import ModelError, NewerHistoryError, ParseError
from .limits import (
    MAX_HISTORY_NAMES,
    MAX_HISTORY_RECORDS,
    MAX_HISTORY_TEXT,
    MAX_HISTORY_TIME,
    MAX_JSON_DEPTH,
    MAX_MEMBERS,
    MAX_NAME_LENGTH,
    MAX_SITES,
    MAX_STRUCT_SIZE,
)

__all__ = [
    "HISTORY_VERSION",
    "MergeRecord",
    "append_record",
    "append_record_counted",
    "combine_records",
    "combine_records_counted",
    "dumps_history",
    "loads_history",
]

HISTORY_VERSION = 3
"""Version written by :func:`dumps_history`. Version 1 (without timestamps) and version 2
(without the count of reconciled differences, which it counted as conflicts) are still read."""
POLICY_VALUES = ("prefer_named", "prefer_wider", "union_on_conflict", "")
"""Stored policy values; empty when no member disagreed and no policy was needed."""
_RECORD_KEYS_V1 = frozenset({"target", "sources", "policy", "size", "members", "conflicts", "sites", "removed"})
_RECORD_KEYS_V2 = _RECORD_KEYS_V1 | {"time"}
_RECORD_KEYS = _RECORD_KEYS_V2 | {"reconciled"}
_RECORD_KEYS_BY_VERSION = MappingProxyType({1: _RECORD_KEYS_V1, 2: _RECORD_KEYS_V2, 3: _RECORD_KEYS})
_TIME = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]{1,6})?(?:Z|[+-][0-9]{2}:[0-9]{2})?")


def _names(value: Any, what: str) -> list:
    if not isinstance(value, (list, tuple)):
        raise ModelError(f"{what} must be a list of names")
    if len(value) > MAX_HISTORY_NAMES:
        raise ModelError(f"{what} lists more than {MAX_HISTORY_NAMES} names")
    return [check_text(item, what, MAX_NAME_LENGTH, allow_empty=False) for item in value]


@dataclass(frozen=True)
class MergeRecord:
    """One completed merge."""

    target: str
    sources: list = field(default_factory=list)
    """Names merged into ``target`` (``target`` itself is not listed)."""
    policy: str = "prefer_named"
    size: int = 0
    members: int = 0
    conflicts: int = 0
    """Real conflicts: something was dropped, renamed or combined into a union (before version 3: everything)."""
    sites: int = 0
    """Places whose type was rewritten."""
    removed: list = field(default_factory=list)
    """Old type names that were removed."""
    time: str = ""
    """When the merge was done (ISO 8601, e.g. ``2026-11-29T10:15:00+00:00``); empty when unknown."""
    reconciled: int = 0
    """Differences settled without losing anything (a real name for ``field_8``, another type spelling, ...)."""

    def __post_init__(self) -> None:
        check_text(self.target, "merge target", MAX_NAME_LENGTH, allow_empty=False)
        object.__setattr__(self, "sources", _names(self.sources, "merged structures"))
        if self.policy not in POLICY_VALUES:
            raise ModelError(f"unknown merge policy {self.policy!r}")
        check_int(self.size, "merged size", 0, MAX_STRUCT_SIZE)
        check_int(self.members, "member count", 0, MAX_MEMBERS)
        check_int(self.conflicts, "conflict count", 0, 1 << 32)
        check_int(self.reconciled, "reconciled count", 0, 1 << 32)
        check_int(self.sites, "rewritten places", 0, MAX_SITES)
        object.__setattr__(self, "removed", _names(self.removed, "removed types"))
        check_text(self.time, "merge time", MAX_HISTORY_TIME)
        if self.time and _TIME.fullmatch(self.time) is None:
            raise ModelError(f"the merge time {self.time!r} is not an ISO 8601 timestamp")

    def to_dict(self) -> dict:
        return {
            "target": self.target,
            "sources": list(self.sources),
            "policy": self.policy,
            "size": self.size,
            "members": self.members,
            "conflicts": self.conflicts,
            "sites": self.sites,
            "removed": list(self.removed),
            "time": self.time,
            "reconciled": self.reconciled,
        }

    @classmethod
    def from_dict(cls, data: Any, version: int = HISTORY_VERSION) -> "MergeRecord":
        if not isinstance(data, dict):
            raise ParseError("a history record must be an object")
        expected = _RECORD_KEYS_BY_VERSION.get(version, _RECORD_KEYS)
        keys = set(data)
        if keys != expected:
            missing = sorted(expected - keys)
            extra = sorted(str(key) for key in keys - expected)
            raise ParseError(f"history record keys differ (missing {missing}, unexpected {extra[:5]})")
        try:
            return cls(**data)
        except ModelError as exc:
            raise ParseError(f"invalid history record: {exc}") from None


def dumps_history(records: Iterable[MergeRecord]) -> str:
    """Serialize ``records`` (deterministic, ASCII-only JSON)."""
    items = []
    for record in records:
        if not isinstance(record, MergeRecord):
            raise ModelError(f"history entries must be MergeRecord, not {type(record).__name__}")
        items.append(record.to_dict())
    if len(items) > MAX_HISTORY_RECORDS:
        raise ModelError(f"more than {MAX_HISTORY_RECORDS} history records")
    text = json.dumps(
        {"version": HISTORY_VERSION, "records": items}, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    )
    if len(text) > MAX_HISTORY_TEXT:
        raise ModelError("the merge history is too large to store")
    return text


def _json_depth(text: str) -> int:
    """Maximum nesting of ``[`` and ``{`` outside of strings."""
    depth = 0
    deepest = 0
    in_string = False
    escaped = False
    for ch in text:
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
        elif ch == '"':
            in_string = True
        elif ch in "[{":
            depth += 1
            if depth > deepest:
                deepest = depth
        elif ch in "]}":
            depth -= 1
    return deepest


def _reject_constant(value: str) -> Any:
    raise ParseError(f"the history contains the invalid number {value}")


def _unique_object(pairs: list) -> dict:
    result: dict = {}
    for key, value in pairs:
        if key in result:
            raise ParseError(f"the history repeats the key {key!r}")
        result[key] = value
    return result


def loads_history(text: Any) -> list:
    """Parse stored history text; raises :class:`ParseError` for anything malformed.

    A history whose version is newer than :data:`HISTORY_VERSION` raises
    :class:`.errors.NewerHistoryError` (a :class:`ParseError`): it is valid, but
    this version cannot read it and must not replace it.
    """
    if isinstance(text, (bytes, bytearray)):
        if len(text) > MAX_HISTORY_TEXT:
            raise ParseError("the stored merge history is too large")
        try:
            text = bytes(text).decode("utf-8")
        except UnicodeDecodeError:
            raise ParseError("the stored merge history is not UTF-8 text") from None
    if not isinstance(text, str):
        raise ParseError(f"the stored merge history is a {type(text).__name__}, not text")
    if len(text) > MAX_HISTORY_TEXT:
        raise ParseError("the stored merge history is too large")
    if _json_depth(text) > MAX_JSON_DEPTH:
        raise ParseError("the stored merge history is nested too deeply")
    try:
        data = json.loads(text, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    except ParseError:
        raise
    except (ValueError, RecursionError, MemoryError, OverflowError) as exc:
        raise ParseError(f"the stored merge history is not valid JSON: {type(exc).__name__}") from None
    if not isinstance(data, dict) or set(data) != {"version", "records"}:
        raise ParseError("the stored merge history has an unknown layout")
    version = data["version"]
    if isinstance(version, bool) or not isinstance(version, int):
        raise ParseError("the history version must be an integer")
    if version > HISTORY_VERSION:
        raise NewerHistoryError(
            f"unsupported history version {version}: the merge history was written by a newer version of "
            "Struct Merge"
        )
    if version not in _RECORD_KEYS_BY_VERSION:
        raise ParseError(f"unsupported history version {version}")
    records = data["records"]
    if not isinstance(records, list):
        raise ParseError("history records must be a list")
    if len(records) > MAX_HISTORY_RECORDS:
        raise ParseError(f"more than {MAX_HISTORY_RECORDS} history records")
    return [MergeRecord.from_dict(item, version) for item in records]


def _record_text(record: MergeRecord) -> str:
    """``record`` as :func:`dumps_history` writes it (``sort_keys`` sorts nested keys too)."""
    return json.dumps(record.to_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _record_size(record: MergeRecord) -> int:
    """Characters ``record`` takes in the text :func:`dumps_history` writes."""
    return len(_record_text(record))


def _time_key(record: MergeRecord) -> tuple:
    """Sort key for when ``record`` was made: records without a (valid) time sort first.

    Version 1 histories stored no time, so a record without one predates every
    record that has one. A time without an offset is read as UTC.
    """
    text = record.time
    if not text:
        return (0,)
    offset = datetime.timedelta(0)
    body = text
    if text.endswith("Z"):
        body = text[:-1]
    elif len(text) > 19 and text[-6] in "+-":
        body = text[:-6]
        sign = 1 if text[-6] == "+" else -1
        offset = sign * datetime.timedelta(hours=int(text[-5:-3]), minutes=int(text[-2:]))
    whole, _, fraction = body.partition(".")
    micros = int((fraction + "000000")[:6]) if fraction else 0
    try:
        moment = datetime.datetime.strptime(whole, "%Y-%m-%dT%H:%M:%S")
        return (1, moment - offset + datetime.timedelta(microseconds=micros))
    except (ValueError, OverflowError):  # matches the pattern but is no real time (month 13, year 0, ...)
        return (0,)


def combine_records_counted(current: Iterable[MergeRecord], earlier: Iterable[MergeRecord]) -> tuple:
    """``(records, dropped)``: :func:`combine_records` and how many records it had to drop.

    When more than :data:`.limits.MAX_HISTORY_RECORDS` records remain, the newest
    are kept by their ``time`` (records without one count as the oldest; among
    equal times the later position wins), in their combined order.
    """
    result = list(current)
    added = list(earlier)
    for record in result + added:
        if not isinstance(record, MergeRecord):
            raise ModelError(f"history entries must be MergeRecord, not {type(record).__name__}")
    known = {_record_text(record) for record in result}
    result.extend(record for record in added if _record_text(record) not in known)
    dropped = len(result) - MAX_HISTORY_RECORDS
    if dropped <= 0:
        return result, 0
    order = sorted(range(len(result)), key=lambda index: (_time_key(result[index]), index))
    kept = sorted(order[dropped:])
    return [result[index] for index in kept], dropped


def combine_records(current: Iterable[MergeRecord], earlier: Iterable[MergeRecord]) -> list:
    """``current`` followed by the records of ``earlier`` that it does not hold yet.

    Used when a history is found both under the current metadata key and under
    the key of earlier versions (an earlier version kept recording after an
    upgrade, or the earlier copy could not be removed): nothing recorded under
    either key is lost, and a record already in ``current`` is not added again.
    Only the newest :data:`.limits.MAX_HISTORY_RECORDS` records are returned
    (see :func:`combine_records_counted`, which also says how many were dropped).
    """
    return combine_records_counted(current, earlier)[0]


def append_record_counted(
    records: Iterable[MergeRecord], record: MergeRecord, limit: int = MAX_HISTORY_RECORDS
) -> tuple:
    """``(records, dropped)``: :func:`append_record` and how many older records it dropped."""
    if not isinstance(record, MergeRecord):
        raise ModelError("append_record needs a MergeRecord")
    check_int(limit, "history limit", 1, MAX_HISTORY_RECORDS)
    everything = list(records) + [record]
    result = everything[-limit:]
    sizes = [_record_size(item) for item in result]
    overhead = len(json.dumps({"version": HISTORY_VERSION, "records": []}, sort_keys=True, separators=(",", ":")))
    total = overhead + sum(sizes) + max(len(sizes) - 1, 0)  # one comma between two records
    dropped = 0
    while total > MAX_HISTORY_TEXT and len(sizes) - dropped > 1:
        total -= sizes[dropped] + 1
        dropped += 1
    return result[dropped:], len(everything) - len(result) + dropped


def append_record(records: Iterable[MergeRecord], record: MergeRecord, limit: int = MAX_HISTORY_RECORDS) -> list:
    """``records`` plus ``record``, keeping only the newest ``limit`` records.

    The oldest records are also dropped while the stored text would exceed
    :data:`.limits.MAX_HISTORY_TEXT`, so a long history never stops recording;
    the newest record is always kept (a record too large on its own is refused
    by :func:`dumps_history`). :func:`append_record_counted` also says how many
    records were dropped.
    """
    return append_record_counted(records, record, limit)[0]
