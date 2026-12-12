"""The core's exception hierarchy."""

from __future__ import annotations

import pytest

from struct_merge.core import errors
from struct_merge.core.errors import (
    Cancelled,
    MergeError,
    ModelError,
    NewerHistoryError,
    ParseError,
    RewriteError,
    StructMergeError,
)


def test_every_error_is_a_struct_merge_error():
    for cls in (Cancelled, MergeError, ModelError, NewerHistoryError, ParseError, RewriteError):
        assert issubclass(cls, StructMergeError)
    assert issubclass(StructMergeError, Exception) and not issubclass(StructMergeError, ValueError)


def test_value_errors_and_subclasses():
    assert issubclass(ModelError, ValueError) and issubclass(ParseError, ValueError)
    assert issubclass(NewerHistoryError, ParseError)  # handlers of malformed histories still see it
    for cls in (Cancelled, MergeError, RewriteError):
        assert not issubclass(cls, ValueError)
    assert not issubclass(Cancelled, (MergeError, ModelError, ParseError, RewriteError))


def test_exports():
    assert sorted(errors.__all__) == sorted(
        ["Cancelled", "MergeError", "ModelError", "NewerHistoryError", "ParseError", "RewriteError", "StructMergeError"]
    )
    for name in errors.__all__:
        assert issubclass(getattr(errors, name), Exception)
    with pytest.raises(StructMergeError, match="stop"):
        raise Cancelled("stop")
