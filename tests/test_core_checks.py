"""Validation helpers and cancellation polling."""

from __future__ import annotations

import pytest

from struct_merge.core.checks import POLL_INTERVAL, check_bool, check_int, check_text, poll_cancelled
from struct_merge.core.errors import Cancelled, ModelError


def test_check_int():
    assert check_int(5, "x", 0, 10) == 5
    assert check_int(0, "x", 0, 10) == 0 and check_int(10, "x", 0, 10) == 10
    for bad in (True, 1.0, "1", None):
        with pytest.raises(ModelError, match="must be an integer"):
            check_int(bad, "x", 0, 10)
    for outside in (-1, 11):
        with pytest.raises(ModelError, match="outside 0..10"):
            check_int(outside, "x", 0, 10)


def test_check_text():
    assert check_text("abc", "name", 3) == "abc"
    assert check_text("", "name", 3) == ""
    with pytest.raises(ModelError, match="must be a string"):
        check_text(b"abc", "name", 3)
    with pytest.raises(ModelError, match="longer than 3"):
        check_text("abcd", "name", 3)
    with pytest.raises(ModelError, match="NUL"):
        check_text("a\x00", "name", 3)
    with pytest.raises(ModelError, match="must not be empty"):
        check_text("  ", "name", 3, allow_empty=False)


def test_check_bool():
    assert check_bool(True, "flag") is True and check_bool(False, "flag") is False
    for bad in (0, 1, None, "yes"):
        with pytest.raises(ModelError, match="must be a bool"):
            check_bool(bad, "flag")


def test_poll_cancelled_asks_every_interval():
    asked = []

    def cancelled() -> bool:
        asked.append(True)
        return False

    for count in range(3 * POLL_INTERVAL + 1):
        poll_cancelled(cancelled, count)
    assert len(asked) == 4  # 0, 256, 512 and 768
    poll_cancelled(None, 0)  # no callback: nothing to ask
    with pytest.raises(Cancelled, match="cancelled"):
        poll_cancelled(lambda: True, POLL_INTERVAL)
    poll_cancelled(lambda: True, 1)  # between two polls the callback is not asked
