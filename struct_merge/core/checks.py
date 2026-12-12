"""Small validation helpers shared by the model classes, and cancellation polling."""

from __future__ import annotations

from typing import Any, Callable, Optional

from .errors import Cancelled, ModelError

__all__ = ["POLL_INTERVAL", "check_bool", "check_int", "check_text", "poll_cancelled"]

POLL_INTERVAL = 256
"""Iterations of a long loop between two calls of its ``cancelled`` callback."""


def check_int(value: Any, what: str, low: int, high: int) -> int:
    """``value`` as an ``int`` in ``[low, high]``; ``bool`` is not accepted."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ModelError(f"{what} must be an integer, not {type(value).__name__}")
    if value < low or value > high:
        raise ModelError(f"{what} {value} is outside {low}..{high}")
    return value


def check_text(value: Any, what: str, limit: int, *, allow_empty: bool = True) -> str:
    """``value`` as a ``str`` of at most ``limit`` characters without NUL characters."""
    if not isinstance(value, str):
        raise ModelError(f"{what} must be a string, not {type(value).__name__}")
    if len(value) > limit:
        raise ModelError(f"{what} is longer than {limit} characters")
    if "\x00" in value:
        raise ModelError(f"{what} contains a NUL character")
    if not allow_empty and not value.strip():
        raise ModelError(f"{what} must not be empty")
    return value


def check_bool(value: Any, what: str) -> bool:
    if not isinstance(value, bool):
        raise ModelError(f"{what} must be a bool, not {type(value).__name__}")
    return value


def poll_cancelled(cancelled: Optional[Callable[[], bool]], count: int) -> None:
    """Raise :class:`.errors.Cancelled` when ``cancelled`` returns True.

    ``count`` numbers the iterations of the caller's loop; the callback is asked
    only every :data:`POLL_INTERVAL` iterations (on 0, 256, 512, ...).
    """
    if cancelled is not None and count % POLL_INTERVAL == 0 and cancelled():
        raise Cancelled("cancelled")
