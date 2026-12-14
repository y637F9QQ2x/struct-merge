"""Hard limits that bound the work and memory of every core operation.

The values are far above what real analysis databases contain; they exist so that
corrupt or hostile input fails with a clear error instead of exhausting memory.
"""

from __future__ import annotations

MAX_NAME_LENGTH = 4096
"""Characters in a type, member, function or variable name."""

MAX_TYPE_TEXT_LENGTH = 16384
"""Characters in the text form of a type."""

MAX_CANON_TEXT = 16384
"""Characters in one canonical type text: a longer typedef expansion is replaced by the
typedef's name, a longer type expression by an opaque key (see :class:`.canon.TypeCanon`)."""

MAX_TEXT_LENGTH = 4096
"""Characters in other short texts (conflict resolutions, locations)."""

MAX_STRUCT_SIZE = 1 << 32
"""Bytes in a structure, member or type."""

MAX_MEMBERS = 16384
"""Members in one structure."""

MAX_NESTING_DEPTH = 16
"""Levels of inline (anonymous) structures and unions inside a structure."""

MAX_MERGE_INPUTS = 64
"""Structures merged in one operation."""

MAX_TOTAL_MEMBERS = 65536
"""Members of all structures merged in one operation."""

MAX_EXPR_DEPTH = 64
"""Levels of a type expression (pointer of array of ...)."""

MAX_EXPR_NODES = 200000
"""Nodes of a type expression."""

MAX_READ_MEMBERS = 1 << 17
"""Members (inline structure members included, once per use) read for one structure."""

MAX_READ_NODES = 1 << 19
"""Type expression nodes built while reading one structure (all of its members together)."""

MAX_ARRAY_COUNT = 1 << 32
"""Elements of an array type."""

MAX_MULTIPLICITY = 1 << 64
"""Saturation value for the number of embedded copies of a type."""

MAX_GRAPH_TYPES = 500000
"""Named types in a type graph."""

MAX_SITES = 500000
"""Locations in one rewrite plan."""

MAX_USAGES = 2000000
"""Usages handed to one rewrite plan."""

MAX_COMPARE_CONFLICTS = 10000
"""Conflicts reported by one comparison before the result is marked truncated."""

MAX_COMPARE_PAIR_CHECKS = 4000000
"""Overlap checks done by one comparison before the result is marked truncated."""

MAX_SCAN_STRUCTS = 500000
"""Structures examined by one duplicate search."""

MAX_HISTORY_TEXT = 4 << 20
"""Characters of the stored merge history."""

MAX_HISTORY_RECORDS = 1000
"""Records kept in the merge history (the oldest are dropped first)."""

MAX_HISTORY_NAMES = 256
"""Names listed in one history record."""

MAX_JSON_DEPTH = 16
"""Nesting of arrays and objects accepted when parsing the merge history."""

MAX_KEY_ITEMS = 8
"""Items in the opaque key of a usage."""

MAX_CHOICE_LABEL = 200
"""Characters in one option of an individual conflict choice."""

MAX_SIMILAR_PAIR_CHECKS = 200000
"""Pairs of structures compared by one search for similar structures before it stops."""

MAX_SIMILAR_WORK = 4_000_000
"""Member places compared (plus pairs visited) by one search for similar structures before it stops."""

MAX_MERGE_UNITS = 64
"""Structures merged together in one operation (the chosen one plus referenced duplicates)."""

MAX_HISTORY_TIME = 40
"""Characters of the timestamp stored with a merge history record."""
