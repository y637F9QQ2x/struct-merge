"""Name heuristics, unique names and name substitution inside type text."""

from __future__ import annotations

import re
from typing import Mapping, MutableMapping, MutableSet, Optional

from .errors import ModelError
from .limits import MAX_NAME_LENGTH, MAX_TYPE_TEXT_LENGTH

__all__ = [
    "is_auto_member_name",
    "is_auto_struct_name",
    "looks_like_padding",
    "padding_name",
    "replace_type_names",
    "struct_name_stem",
    "unique_name",
]

# Names Binary Ninja, IDA and Ghidra generate for members nobody named:
# field_8, field_1c, field_0x10, field3_0x10 (Ghidra), gap4 / gap1C (IDA gap arrays),
# anonymous / anonymous_0 (IDA anonymous unions), _bf_4 (IDA bit field groups),
# __offset(0x8), offset_8 / offset_0x10 and unknown_10 (generic placeholders).
_AUTO_MEMBER = re.compile(
    r"field_(?:0x)?[0-9a-f]+|field[0-9]+_0x[0-9a-f]+|gap_?(?:0x)?[0-9a-f]+|anonymous_?[0-9]*"
    r"|_?bf_[0-9a-f]+|__offset\(0x[0-9a-f]+\)|offset_(?:0x)?[0-9a-f]+|unknown_?(?:0x)?[0-9a-f]*",
    re.IGNORECASE,
)

# Generated structure names: struct_1, struct_0x4010, class_2, anonymous, __anon_3.
_AUTO_STRUCT = re.compile(
    r"(?:struct|class|union)_(?:0x)?[0-9a-f]+|_*anon(?:ymous)?(?:_(?:0x)?[0-9a-f]+)?",
    re.IGNORECASE,
)

# Explicit filler members: pad, _pad3, __padding, padding_10, pad_0x1c (but not "padded"),
# and IDA's gap arrays (gap4, gap_1C).
_PADDING_NAME = re.compile(
    r"_*pad(?:ding)?(?:_(?:0x)?[0-9a-f]+|[0-9]+)?|gap_?(?:0x)?[0-9a-f]*", re.IGNORECASE
)

# Reserved space (reserved, _reserved2, unused_10, spare): filler only as a byte array,
# because documented structures use these names for real (if unused) fields too.
_RESERVED_NAME = re.compile(r"_*(?:reserved|unused|spare)_?(?:0x)?[0-9a-f]*", re.IGNORECASE)

_PADDING_ELEMENT = (
    r"(?:(?:unsigned |signed )?char|u?int(?:8|16|32|64)_t|byte|uchar|undefined[0-9]*"
    r"|BYTE|WORD|DWORD|QWORD|_BYTE|_WORD|_DWORD|_QWORD|__int(?:8|16|32|64))"
)
_ARRAY_SUFFIX = r"(?:\[(?:0x[0-9a-f]+|[0-9]+)\])"

# Filler members are integer or byte typed, possibly arrays of them.
_PADDING_TYPE = re.compile(_PADDING_ELEMENT + _ARRAY_SUFFIX + "*", re.IGNORECASE)
_BYTE_ARRAY_TYPE = re.compile(
    r"(?:(?:unsigned |signed )?char|u?int8_t|byte|uchar|undefined1?|BYTE|_BYTE|__int8)" + _ARRAY_SUFFIX + "+",
    re.IGNORECASE,
)

_PADDING_PREFIX = "__padding_"


def is_auto_member_name(name: str) -> bool:
    """True for empty names and generated names such as ``field_8``."""
    stripped = name.strip()
    if not stripped:
        return True
    if len(stripped) > 64:
        return False
    return _AUTO_MEMBER.fullmatch(stripped) is not None


def is_auto_struct_name(name: str) -> bool:
    """True for empty names and generated names such as ``struct_3`` or ``anonymous``."""
    stripped = name.strip()
    if not stripped:
        return True
    if len(stripped) > 64:
        return False
    return _AUTO_STRUCT.fullmatch(stripped) is not None


def _without_copy_number(text: str) -> str:
    """``text`` without a trailing copy number: ``Point_1``, ``Point.2``, ``Point$3``, ``Point (4)``."""
    if text.endswith(")"):
        inner = text[:-1]
        digits = len(inner) - len(inner.rstrip("0123456789"))
        if digits and inner[: len(inner) - digits].endswith("("):
            return inner[: len(inner) - digits - 1].rstrip()
        return text
    digits = len(text) - len(text.rstrip("0123456789"))
    if not digits:
        return text
    head = text[: len(text) - digits]
    stripped = head.rstrip("_.$")
    return stripped if len(stripped) < len(head) else text


def struct_name_stem(name: str) -> str:
    """The part of a structure name that two definitions of one type share.

    Namespaces, the ``_``/``tag`` prefixes of C headers (``_POINT``, ``tagPOINT``),
    a copy number added to tell duplicates apart (``Point_1``, ``Point.2``,
    ``Point (3)``) and letter case are left out, so ``_POINT``, ``tagPOINT`` and
    ``Point_1`` all give ``point``; ``Vec2`` and ``Vec3`` stay different.
    """
    original = name.strip()[:MAX_NAME_LENGTH]
    text = original.rsplit("::", 1)[-1]
    text = _without_copy_number(text)
    if text.startswith("tag") and text[3:4] and (text[3].isupper() or text[3] == "_"):
        text = text[3:]
    text = text.strip("_")
    return (text or original).casefold()


def _squash(type_text: str) -> str:
    text = " ".join(type_text.split())
    return text.replace(" [", "[").replace("[ ", "[").replace(" ]", "]")


def looks_like_padding(name: str, type_text: str) -> bool:
    """True for filler members: a padding name *and* an integer or byte type.

    ``reserved``/``unused``/``spare`` names count only with a byte array type.
    """
    stripped = name.strip()
    if not stripped or len(stripped) > 64 or len(type_text) > 256:
        return False
    squashed = _squash(type_text)
    if _PADDING_NAME.fullmatch(stripped) is not None:
        return _PADDING_TYPE.fullmatch(squashed) is not None
    if _RESERVED_NAME.fullmatch(stripped) is not None:
        return _BYTE_ARRAY_TYPE.fullmatch(squashed) is not None
    return False


def padding_name(offset: int) -> str:
    return f"{_PADDING_PREFIX}{offset:x}"


def _with_suffix(name: str, suffix: str) -> str:
    return name[: MAX_NAME_LENGTH - len(suffix)] + suffix


def unique_name(name: str, used: MutableSet[str], offset: Optional[int] = None,
                counters: Optional[MutableMapping[str, int]] = None) -> str:
    """``name`` or, when it is taken, ``name_<offset hex>`` / ``name_<n>``; the result is added to ``used``.

    ``counters`` (a dict owned by the caller, valid while ``used`` only grows) remembers
    where the ``_<n>`` search for each name stopped, so naming many duplicates of one
    name costs linear instead of quadratic time. The result does not depend on it.
    """
    if name not in used:
        used.add(name)
        return name
    if offset is not None:
        candidate = _with_suffix(name, f"_{offset:x}")
        if candidate not in used:
            used.add(candidate)
            return candidate
    counter = 2 if counters is None else max(2, counters.get(name, 2))
    while True:  # terminates: at most len(used) + 1 candidates are taken
        candidate = _with_suffix(name, f"_{counter}")
        if candidate not in used:
            used.add(candidate)
            if counters is not None:
                counters[name] = counter + 1
            return candidate
        counter += 1


def _is_word_char(ch: str) -> bool:
    return ch.isalnum() or ch in "_$@?" or ord(ch) > 127


def replace_type_names(text: str, mapping: Mapping[str, str], *, clip: bool = False) -> str:
    """Replace whole type names in ``text`` (the text form of a type).

    A name matches only where it is not part of a longer identifier, of a
    qualified name (``ns::Name``) or of a template name (``Name<int>``). Longer
    names are tried first, and replaced text is never scanned again.

    A result longer than :data:`.limits.MAX_TYPE_TEXT_LENGTH` raises
    :class:`.errors.ModelError`; only with ``clip`` (for comparison keys, which
    are never stored) is it cut to the limit and ended with ``...`` instead.
    """
    if not text or not mapping:
        return text
    names = sorted((key for key, value in mapping.items() if key and key != value), key=lambda key: (-len(key), key))
    if not names:
        return text
    starts = {key[0] for key in names}
    out: list[str] = []
    length = len(text)
    i = 0
    while i < length:
        ch = text[i]
        if ch in starts:
            prev = text[i - 1] if i else ""
            for key in names:
                if not text.startswith(key, i):
                    continue
                if prev == ":" or (prev and _is_word_char(key[0]) and _is_word_char(prev)):
                    continue
                end = i + len(key)
                nxt = text[end] if end < length else ""
                if nxt in ("<", ":") or (nxt and _is_word_char(key[-1]) and _is_word_char(nxt)):
                    continue
                out.append(mapping[key])
                i = end
                break
            else:
                out.append(ch)
                i += 1
        else:
            out.append(ch)
            i += 1
    result = "".join(out)
    if len(result) > MAX_TYPE_TEXT_LENGTH:
        if not clip:
            raise ModelError(
                f"the type text would be {len(result)} characters long once renamed, more than "
                f"{MAX_TYPE_TEXT_LENGTH}"
            )
        return result[: MAX_TYPE_TEXT_LENGTH - 3] + "..."
    return result
