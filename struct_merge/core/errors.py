"""Exceptions raised on purpose by the core package.

Every function in ``core`` that rejects its input raises one of these classes and
never a bare ``IndexError``, ``KeyError``, ``TypeError``, ``RecursionError`` or
``MemoryError``.
"""

from __future__ import annotations

__all__ = [
    "Cancelled",
    "MergeError",
    "ModelError",
    "NewerHistoryError",
    "ParseError",
    "RewriteError",
    "StructMergeError",
]


class StructMergeError(Exception):
    """Base class of every error the core raises on purpose."""


class ModelError(StructMergeError, ValueError):
    """A model value (member, structure, type expression, record) is invalid."""


class ParseError(StructMergeError, ValueError):
    """Serialized data (the stored merge history) is malformed."""


class NewerHistoryError(ParseError):
    """The stored merge history was written by a newer version (it is valid, but cannot be read here)."""


class Cancelled(StructMergeError):
    """The caller's ``cancelled`` callback asked a long operation to stop."""


class MergeError(StructMergeError):
    """The given structures cannot be merged (bad input or a limit was reached)."""


class RewriteError(StructMergeError):
    """A rewrite plan cannot be built (for example the merge would create a cycle)."""
