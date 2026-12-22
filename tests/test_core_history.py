from __future__ import annotations

import json

import pytest

from struct_merge.core import history as history_module
from struct_merge.core.errors import ModelError, NewerHistoryError, ParseError
from struct_merge.core.history import (
    HISTORY_VERSION,
    MergeRecord,
    append_record,
    append_record_counted,
    combine_records,
    combine_records_counted,
    dumps_history,
    loads_history,
)
from struct_merge.core.limits import MAX_HISTORY_RECORDS, MAX_HISTORY_TEXT


def record(**changes) -> MergeRecord:
    fields = dict(
        target="Node",
        sources=["struct_2", "struct_7"],
        policy="prefer_named",
        size=0x20,
        members=5,
        conflicts=2,
        sites=17,
        removed=["struct_2", "struct_7"],
    )
    fields.update(changes)
    return MergeRecord(**fields)


def test_round_trip():
    records = [record(), record(target="名前", sources=["a::b<int>"], policy="union_on_conflict", removed=[])]
    text = dumps_history(records)
    assert text.isascii() and loads_history(text) == records
    assert loads_history(text.encode("utf-8")) == records
    assert dumps_history(loads_history(text)) == text
    assert dumps_history([]) == '{"records":[],"version":3}' and loads_history(dumps_history([])) == []


def test_serialization_is_deterministic():
    assert dumps_history([record()]) == dumps_history([record()])
    parsed = json.loads(dumps_history([record()]))
    assert parsed["version"] == HISTORY_VERSION and parsed["records"][0]["target"] == "Node"


def test_append_record_keeps_the_newest():
    records = [record(size=i) for i in range(5)]
    kept = append_record(records, record(size=99), limit=3)
    assert [r.size for r in kept] == [3, 4, 99]
    assert len(append_record([], record())) == 1
    with pytest.raises(ModelError):
        append_record([], "x")  # type: ignore[arg-type]
    with pytest.raises(ModelError):
        append_record([], record(), limit=0)


@pytest.mark.parametrize(
    "changes, message",
    [
        (dict(target=""), "empty"),
        (dict(sources="abc"), "list of names"),
        (dict(sources=[""]), "empty"),
        (dict(sources=["x"] * 300), "more than"),
        (dict(policy="other"), "policy"),
        (dict(size=-1), "size"),
        (dict(members=True), "integer"),
        (dict(conflicts=1.0), "integer"),
        (dict(reconciled=-1), "reconciled"),
        (dict(reconciled=True), "integer"),
        (dict(sites=-5), "rewritten"),
        (dict(removed=[3]), "string"),
    ],
)
def test_record_validation(changes, message):
    with pytest.raises(ModelError, match=message):
        record(**changes)


def test_dumps_rejects_bad_input(monkeypatch):
    with pytest.raises(ModelError):
        dumps_history(["record"])  # type: ignore[list-item]
    with pytest.raises(ModelError, match="more than"):
        dumps_history([record()] * (MAX_HISTORY_RECORDS + 1))
    monkeypatch.setattr(history_module, "MAX_HISTORY_TEXT", 50)
    with pytest.raises(ModelError, match="too large"):
        dumps_history([record()])


VALID = dumps_history([record()])


@pytest.mark.parametrize(
    "text, message",
    [
        (None, "not text"),
        (42, "not text"),
        ("", "not valid JSON"),
        ("{", "not valid JSON"),
        (b"\xff\xfe", "not UTF-8"),
        ("[" * 40 + "]" * 40, "nested too deeply"),
        ('{"version":1,"records":[],"x":NaN}', "invalid number"),
        ('{"version":1,"version":1,"records":[]}', "repeats the key"),
        ("[]", "unknown layout"),
        ('{"version":1}', "unknown layout"),
        ('{"version":"1","records":[]}', "version must be an integer"),
        ('{"version":true,"records":[]}', "version must be an integer"),
        ('{"version":4,"records":[]}', "unsupported history version 4"),
        ('{"version":0,"records":[]}', "unsupported history version 0"),
        ('{"version":1,"records":{}}', "must be a list"),
        ('{"version":1,"records":[1]}', "must be an object"),
        ('{"version":1,"records":[{"target":"x"}]}', "keys differ"),
        (VALID.replace('"size":32', '"size":-3'), "invalid history record"),
        (VALID.replace('"size":32', '"size":' + "9" * 5000), "not valid JSON|invalid history record"),
        (VALID.replace('"policy":"prefer_named"', '"policy":[]'), "invalid history record"),
        (VALID.replace('"target":"Node"', '"target":"Node","extra":1'), "keys differ"),
    ],
)
def test_loads_rejects_malformed_history(text, message):
    with pytest.raises(ParseError, match=message):
        loads_history(text)


def test_loads_rejects_oversized_input(monkeypatch):
    monkeypatch.setattr(history_module, "MAX_HISTORY_TEXT", 10)
    with pytest.raises(ParseError, match="too large"):
        loads_history(VALID)
    with pytest.raises(ParseError, match="too large"):
        loads_history(VALID.encode())
    monkeypatch.setattr(history_module, "MAX_HISTORY_TEXT", MAX_HISTORY_TEXT)
    two = dumps_history([record(), record()])
    monkeypatch.setattr(history_module, "MAX_HISTORY_RECORDS", 1)
    with pytest.raises(ParseError, match="more than 1"):
        loads_history(two)


def test_nesting_check_ignores_brackets_inside_strings():
    text = dumps_history([record(target="[" * 100 + '"\\' + "{" * 100)])
    assert loads_history(text)[0].target.startswith("[[[")


def test_version_1_histories_are_still_read():
    v1 = (
        '{"records":[{"conflicts":2,"members":5,"policy":"prefer_named","removed":["struct_2"],'
        '"sites":17,"size":32,"sources":["struct_2"],"target":"Node"}],"version":1}'
    )
    (old,) = loads_history(v1)
    assert (old.target, old.time, old.reconciled) == ("Node", "", 0)
    assert '"version":3' in dumps_history([old]) and '"time":""' in dumps_history([old])
    with pytest.raises(ParseError, match="keys differ"):
        loads_history(v1.replace('"target":"Node"', '"target":"Node","time":""'))  # v1 records have no time
    with pytest.raises(ParseError, match="keys differ"):
        loads_history(v1.replace('"version":1', '"version":2'))  # v2 records need it


@pytest.mark.parametrize("time", ["2026-11-29T10:15:00+00:00", "2026-11-29T10:15:00Z", "2026-11-29T10:15:00.123456",
                                  ""])
def test_record_times(time):
    assert loads_history(dumps_history([record(time=time)]))[0].time == time


@pytest.mark.parametrize("time, message", [("yesterday", "ISO 8601"), ("2026-11-29", "ISO 8601"), (5, "string"),
                                           ("2" * 50, "longer")])
def test_record_time_validation(time, message):
    with pytest.raises(ModelError, match=message):
        record(time=time)


def test_policy_may_be_empty_when_none_was_needed():
    assert loads_history(dumps_history([record(policy="")]))[0].policy == ""


def test_version_2_histories_are_read_without_reconciled_counts():
    v2 = (
        '{"records":[{"conflicts":2,"members":5,"policy":"","removed":[],"sites":3,"size":16,'
        '"sources":["struct_2"],"target":"Node","time":"2026-11-29T10:15:00+00:00"}],"version":2}'
    )
    (old,) = loads_history(v2)
    assert (old.conflicts, old.reconciled, old.time) == (2, 0, "2026-11-29T10:15:00+00:00")
    with pytest.raises(ParseError, match="keys differ"):
        loads_history(v2.replace('"target":"Node"', '"target":"Node","reconciled":0'))  # v2 records have none
    with pytest.raises(ParseError, match="keys differ"):
        loads_history(v2.replace('"version":2', '"version":3'))  # v3 records need it


def test_a_history_from_a_newer_version_is_recognized():
    with pytest.raises(NewerHistoryError, match="newer version of Struct Merge") as raised:
        loads_history('{"version":4,"records":[]}')
    assert isinstance(raised.value, ParseError)  # callers that only know ParseError still catch it
    with pytest.raises(NewerHistoryError):
        loads_history('{"version":%d,"records":[{"unknown":"layout"}]}' % (HISTORY_VERSION + 7))
    for version in (0, -1):
        with pytest.raises(ParseError) as old:
            loads_history('{"version":%d,"records":[]}' % version)
        assert not isinstance(old.value, NewerHistoryError)


def _named_record(index: int, names: int, length: int = 120) -> MergeRecord:
    sources = [f"s{index}_{i}_".ljust(length, "x") for i in range(names)]
    return record(target=f"T{index}", sources=sources, removed=sources, size=index)


def _stored_length(records: list) -> int:
    items = [item.to_dict() for item in records]
    return len(json.dumps({"version": HISTORY_VERSION, "records": items}, sort_keys=True, separators=(",", ":"),
                          ensure_ascii=True))


def test_a_long_history_keeps_recording_at_the_size_limit():
    # About 420 records of 40 long names each fill the 4 MiB the history may take.
    records = [_named_record(i, 40) for i in range(400)]
    assert len(dumps_history(records)) < MAX_HISTORY_TEXT
    for index in range(400, 440):
        newest = _named_record(index, 40)
        records = append_record(records, newest)
        text = dumps_history(records)  # never "too large to store"
        assert len(text) <= MAX_HISTORY_TEXT and records[-1] == newest
    assert records[0].target != "T0" and len(records) < 440  # the oldest were dropped
    assert [r.size for r in records] == list(range(440 - len(records), 440))


def test_history_trimming_cuts_exactly_at_the_limit(monkeypatch):
    monkeypatch.setattr(history_module, "MAX_HISTORY_TEXT", 20000)
    records: list = []
    every = [_named_record(index, 5) for index in range(900)]
    position = {id(item): index for index, item in enumerate(every)}
    for newest in every:
        records = append_record(records, newest)
        text = dumps_history(records)
        assert len(text) == _stored_length(records) <= 20000 and records[-1] is newest
        first = position[id(records[0])]
        assert records == every[first:position[id(newest)] + 1]  # the newest ones, in order
        if first:  # one more of the older records would not have fit
            assert _stored_length([every[first - 1]] + records) > 20000
    assert 1 < len(records) < 900
    # The newest record is kept even when it alone is too large; storing it then fails, nothing else.
    monkeypatch.setattr(history_module, "MAX_HISTORY_TEXT", 50)
    assert append_record(every[:3], every[3]) == [every[3]]
    with pytest.raises(ModelError, match="too large"):
        dumps_history([every[3]])


def test_reconciled_counts_round_trip():
    stored = record(conflicts=0, reconciled=4)
    text = dumps_history([stored])
    assert '"reconciled":4' in text and '"version":3' in text
    assert loads_history(text) == [stored]
    with pytest.raises(ParseError, match="invalid history record"):
        loads_history(text.replace('"reconciled":4', '"reconciled":-4'))


def test_combine_records_keeps_every_record_once():
    a, b, c = record(size=1), record(size=2), record(size=3)
    assert combine_records([a, b], []) == [a, b] and combine_records([], [a, b]) == [a, b]
    # Records the current history already holds are not added again; the others follow it.
    assert combine_records([a, b], [b, c, a]) == [a, b, c]
    # Two equal records of one history are both kept (one merge may be done twice).
    assert combine_records([a, a], [c, c]) == [a, a, c, c]
    assert combine_records([record(time="2026-01-01T00:00:00+00:00")], [a]) == [
        record(time="2026-01-01T00:00:00+00:00"),
        a,
    ]
    with pytest.raises(ModelError):
        combine_records([a], ["x"])  # type: ignore[list-item]
    with pytest.raises(ModelError):
        combine_records(["x"], [])  # type: ignore[list-item]


def test_combine_records_keeps_the_newest_records():
    current = [record(size=i) for i in range(MAX_HISTORY_RECORDS)]
    earlier = [record(size=MAX_HISTORY_RECORDS + i) for i in range(5)]
    combined = combine_records(current, earlier)
    assert len(combined) == MAX_HISTORY_RECORDS and combined[-5:] == earlier and combined[0] == current[5]
    assert dumps_history(combined)  # still storable


def test_append_record_counts_what_it_drops(monkeypatch):
    records = [record(size=i) for i in range(5)]
    assert append_record_counted(records, record(size=99), limit=3) == (
        [record(size=3), record(size=4), record(size=99)], 3
    )
    assert append_record_counted(records, record(size=99)) == (records + [record(size=99)], 0)
    full = [record(size=i) for i in range(MAX_HISTORY_RECORDS)]
    kept, dropped = append_record_counted(full, record(size=99))
    assert dropped == 1 and len(kept) == MAX_HISTORY_RECORDS and kept[0] == full[1]
    # Records dropped for the text size are counted too.
    every = [_named_record(index, 5) for index in range(40)]
    monkeypatch.setattr(history_module, "MAX_HISTORY_TEXT", 2000)
    kept, dropped = append_record_counted(every[:-1], every[-1])
    assert 0 < dropped == 40 - len(kept) and kept == every[40 - len(kept):]
    assert append_record(every[:-1], every[-1]) == kept


def test_combine_records_counts_what_it_drops():
    current = [record(size=i) for i in range(MAX_HISTORY_RECORDS)]
    earlier = [record(size=MAX_HISTORY_RECORDS + i) for i in range(5)]
    assert combine_records_counted(current, earlier) == (combine_records(current, earlier), 5)
    assert combine_records_counted(current[:3], earlier) == (current[:3] + earlier, 0)


def _at(minute: int, zone: str = "+00:00") -> str:
    return f"2026-12-01T10:{minute:02d}:00{zone}"


def test_combine_records_keeps_the_newest_records_by_time():
    # The current history is full and newer than every record left under the earlier key.
    current = [record(size=i, time=_at(30 + i % 20)) for i in range(MAX_HISTORY_RECORDS)]
    earlier = [record(size=MAX_HISTORY_RECORDS + i, time=_at(i)) for i in range(5)]
    combined, dropped = combine_records_counted(current, earlier)
    assert dropped == 5 and combined == current  # the five older earlier records go, not current ones
    # An earlier record newer than everything survives, in its place after the current ones.
    newest = record(size=7777, time=_at(59))
    combined, dropped = combine_records_counted(current, earlier + [newest])
    assert dropped == 6 and combined[-1] == newest and len(combined) == MAX_HISTORY_RECORDS
    assert combined[:-1] == current[1:]  # the oldest current record (10:30, first of its minute) made room
    # Offsets are compared as instants: 11:00+02:00 is 09:00 UTC, older than every 10:xx UTC record.
    shifted = record(size=8888, time="2026-12-01T11:00:00+02:00")
    combined, dropped = combine_records_counted(current, [shifted])
    assert dropped == 1 and shifted not in combined and combined == current
    # Records without a time (version 1) count as the oldest.
    untimed = record(size=9999)
    combined, dropped = combine_records_counted(current, [untimed])
    assert dropped == 1 and combined == current


def test_time_keys_order_instants():
    key = history_module._time_key
    assert key(record()) == (0,)
    assert key(record(time="2026-12-01T10:00:00Z")) == key(record(time="2026-12-01T10:00:00+00:00"))
    assert key(record(time="2026-12-01T10:00:00")) == key(record(time="2026-12-01T12:00:00+02:00"))
    assert key(record(time="2026-12-01T10:00:00.5")) > key(record(time="2026-12-01T10:00:00.499999"))
    assert key(record(time="2026-12-01T10:00:00-01:30")) > key(record(time="2026-12-01T11:00:00+00:00"))
    assert key(record(time="2026-13-01T10:00:00")) == (0,)  # matches the pattern, but no month 13
    assert key(record(time="0001-01-01T00:00:00+01:00")) == (0,)  # before the first representable instant

