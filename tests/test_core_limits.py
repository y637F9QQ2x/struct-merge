"""The hard limits: positive integers whose documented relations hold."""

from __future__ import annotations

from struct_merge.core import limits


def _values() -> dict:
    return {name: value for name, value in vars(limits).items() if name.startswith("MAX_")}


def test_every_limit_is_a_positive_integer():
    values = _values()
    assert len(values) >= 25
    for name, value in values.items():
        assert isinstance(value, int) and not isinstance(value, bool), name
        assert value > 0, name


def test_documented_relations():
    assert limits.MAX_TYPE_TEXT_LENGTH >= limits.MAX_NAME_LENGTH
    assert limits.MAX_TOTAL_MEMBERS >= limits.MAX_MEMBERS
    assert limits.MAX_MERGE_UNITS >= 2 and limits.MAX_MERGE_INPUTS >= 2
    assert limits.MAX_EXPR_NODES > limits.MAX_EXPR_DEPTH
    assert limits.MAX_SIMILAR_WORK > limits.MAX_SIMILAR_PAIR_CHECKS
    assert limits.MAX_USAGES >= limits.MAX_SITES
    assert limits.MAX_HISTORY_NAMES <= limits.MAX_HISTORY_RECORDS
    assert limits.MAX_STRUCT_SIZE == 1 << 32 and limits.MAX_HISTORY_TEXT == 4 << 20
    # A record's two full lists of plain ASCII names fit in the stored text.
    assert limits.MAX_HISTORY_TEXT > 2 * limits.MAX_HISTORY_NAMES * limits.MAX_NAME_LENGTH
