# Struct Merge

Merge duplicate structure definitions in Binary Ninja, resolve the members on which
they disagree, and retype everything that used the merged structures.

Analysis databases often end up with several definitions of one structure: types
created from different functions (`struct_2`, `struct_7`), a hand-made definition
next to an imported one, or the same type from two sources. Struct Merge finds such
structures, combines them into the one you keep, and points every reference to the
others at the kept structure before removing them.

## Features

- Finds merge candidates: identical structures, structures with the same layout, and
  *similar* structures (different sizes or members, but likely one object: see
  below), numbered so that a group can be merged by its number.
- Compares two structures member by member.
- Merges structures into one kept structure using one of three conflict policies;
  any single conflict can be resolved differently by hand.
- Also merges the duplicate structures the merged ones refer to (`struct_3` and
  `struct_8` behind `struct_2.child` and `struct_7.child`), in the same step.
- Retypes members and base structures of other structures, typedefs, data
  variables, function types, call-site type adjustments and local variables.
- Shows a preview before anything changes (or only the preview, applied later); the
  merge is one undo step.
- Records each merge, with its time, in the database metadata.

## Installation

Install it from the Extension Manager (`Plugins > Manage Extensions`), or clone (or
copy) this repository into the Binary Ninja user plugin folder (`Plugins > Open
Plugin Folder...`) and restart Binary Ninja. It needs Binary Ninja build 10601 or
later with Python 3 and no other packages.

## Usage

All commands are in the **Plugins > Struct Merge** menu.

- **Plugins > Struct Merge > Find Duplicate Structures** lists the merge candidates as numbered groups:
  *identical* (same layout, member names and types; references to other structures
  count as equal when those are identical too), *same layout* (same size, member
  offsets, sizes and bit fields) and *similar* (see below). Every structure appears
  in at most one group, and every group lists all its structures. Structures without
  members (other than padding) are not listed. A similar group shows its score and
  the members its structures share; a same-layout group of differently named types
  (`Point` and `Range`) says so, because the same layout alone does not make two
  types one.
- **Plugins > Struct Merge > Compare Structures...** compares two structures member by member and reports
  matching members, differences and the members found in only one of them. Types are
  compared as types: `DWORD` and `uint32_t` match when `DWORD` is a typedef of it. An
  inline structure and the same members written out (`struct { int x; int y; } pos`
  and `int x; int y;`) are compared member by member, as a merge treats them, and
  listed as written differently rather than as layout differences.
- **Plugins > Struct Merge > Merge Structures...** asks for the structure to keep, then for the structures to
  merge into it, one at a time or several at once by name pattern (`struct_*`).
  Structures of the same size are listed first, and unions are only offered together
  with unions. Closing the list after choosing at least one structure means "done".
- **Plugins > Struct Merge > Merge Duplicate Group...** asks which group to merge (numbered as in Find
  Duplicate Structures), lets you leave structures out of it, and asks which one to
  keep. Structures can be left out one at a time or several at once: keep only the
  names that match a pattern, or leave out those that match (`struct_1*`); "start
  over" brings the whole group back. A group of more than 64 structures can be
  narrowed down this way; otherwise its first 64 are merged.
- **Plugins > Struct Merge > Preview Merge...** asks like Merge Structures but only shows the preview.
  **Plugins > Struct Merge > Apply Previewed Merge** then applies the previewed merge without asking again,
  provided the structures have not changed in the meantime.
- **Plugins > Struct Merge > Merge Into Structure at Cursor...** and
  **Plugins > Struct Merge > Compare Structure at Cursor With...** (right-click the data
  variable or expression, then Plugins > Struct Merge) start from the structure of the
  data variable or expression under the cursor.
- **Plugins > Struct Merge > Show Merge History** lists the merges done in the database.

A merge runs as a cancellable background task:

1. It asks how to resolve conflicts only when members of the structures actually
   disagree (the default policy is listed first).
2. When the structures refer to other structures that are duplicates of each other,
   it offers to merge those too.
3. It shows the preview report: the merged layout, every conflict with the structure
   each member came from and how it was resolved (and, listed apart, every difference
   reconciled without losing anything), every place that will be retyped
   (addresses are links), places whose size changes and any layout problems.
4. When some conflicts can be resolved in more than one way, you can keep the
   resolutions shown or choose for each of them (keep one variant, keep them all in
   an inline union, or pick one of several real member names).
5. It asks for confirmation. The question lists the first conflicts, how many
   differences were reconciled without losing anything, what is retyped and
   removed, and any layout problems, so the decision does not depend on reading the
   report first. Answering No keeps the preview: Apply Previewed Merge applies it
   later without choosing everything again.

The confirmation can be turned off; then the merge is applied at once (unless the
preview finds layout problems) and the result report is shown afterwards.
Writing the merge also shows progress; cancelling it then reverts every change made
so far and records nothing in the merge history.

## How structures are merged

Members are compared by offset and size (bit fields by their bits). Members of
different structures that overlap are resolved together:

- Members with the same place and the same type that differ only in name are merged;
  a real name wins over a generated one (`field_8`, `field_0x10`, `field3_0x10`,
  IDA's `gap10`, `anonymous_0`, `_bf_4`, `__offset(0x8)`, or no name), otherwise the
  name from the structure listed first is kept. Two different real names can be
  chosen individually.
- Types are compared as types: typedefs are followed (`DWORD` and `uint32_t`, `HANDLE`
  and `void*`), the `struct`/`union`/`class`/`enum` keyword and `const`/`volatile`
  are ignored, and C spellings of integer types (`unsigned int`, `__int32`) equal the
  `uint32_t` style. Different spellings of one type are not a conflict; the more
  telling spelling (the typedef name) is kept and the other one is listed as reconciled.
- When members disagree in type or layout, the policy decides (or your choice for
  that conflict):

| Policy | Result |
|---|---|
| Prefer named members | Keeps the variant with the most real (not generated) names; ties go to the variant that covers more bytes, then the wider member, then the more specific type, then the structure listed first. |
| Prefer wider members | Keeps the variant with the widest member; ties go to the variant that covers more bytes, then more real names, then the more specific type, then the structure listed first. |
| Union on conflict | Replaces the overlapping members with an inline union that has one alternative per variant; an alternative made of several members becomes an inline structure (`alt_0`, ...). |

"More specific" means, from most to least telling: a named structure, union, class
or enumeration; a pointer to one; a typedef such as `HANDLE`; a function pointer;
floating point and `bool`; a sized integer; a placeholder such as `void*`,
`undefined4`, `_DWORD` or a byte array. So `Foo*` wins over `void*`.

With the two *prefer* policies, members of the losing variants that do not overlap a
kept member are added as well, so no more is dropped than necessary. Every dropped,
renamed or combined member is listed as a conflict. Differences that the merge settles
without losing anything are listed apart, as *reconciled*, and are not counted as
conflicts (in the report, the confirmation, the summary or the history): a real name
replacing a generated one, another spelling of the same type, an inline structure and
the same members written out, and inline definitions at the same place merged member
by member. A second real name that is dropped is a conflict.

Details:

- References to the merged structures inside them are treated as the same type, so
  `struct_2* next` and `struct_7* next` agree, and both become `Node* next`. The same
  holds for referenced duplicates that are merged in the same step.
- Inline (anonymous) unions and structures at the same place are merged member by
  member, so `union { int a; }` and `union { int a; float b; }` give
  `union { int a; float b; }`. An inline structure and the same members written out
  (`struct { int x; int y; } pos` and `int x; int y;`) are one and the same; the
  form with more real names is kept.
- The merged structure is as large as the largest input. The first structure (the
  one you keep) keeps its kind (struct or class), packing, alignment and base
  structures.
- Inheritance: members of other structures that fall into a base structure of the
  kept one are matched with the inherited members (a flattened `field_0` takes the
  inherited `vtable`'s place) instead of being added. Base structures of the other
  structures are reported as conflicts. A structure is never merged with its own
  (direct or indirect) base.
- Members that look like padding (a name such as `pad`, `_pad3`, `__padding_10` or
  IDA's `gap8` *and* an integer or byte type; `reserved`, `unused` and `spare` only
  with a byte-array type) are treated as gaps: they never conflict with real members
  of another structure. Those of the kept structure stay where no other member
  takes their place.
- Zero-size members (flexible array members) are kept unless they fall inside
  another member.
- Duplicate member names are made unique (`count`, `count_8`).
- Member access and scope (C++) are kept for members taken from a structure.
- Unions can only be merged with other unions; the distinct members of all of them
  are collected (no policy is needed).

## Similar structures

Similar structures are candidates, not proven duplicates: structures that an
analysis creates for one object from different functions look like this, but so can
unrelated types. Two structures are *similar* only when all of these hold:

- no member of one overlaps a member of the other with a different offset, size or
  bit field, and both are structures (or both unions) with the same base structures;
- both have at least two members, and at least two member places agree, at least one
  of them with the same type (one shared `int32_t` at offset 0 is no evidence);
- no member place has incompatible types (`double` against `char*`). A placeholder
  such as `void*` is compatible with any type, signedness is ignored (`int32_t` and
  `uint32_t`), and a generated structure name (`struct_3*`) stands for any named type;
- two structures whose names are both real (not generated like `struct_3`) are
  grouped only when their names agree: `Point`, `_POINT`, `tagPOINT` and `Point_1` do,
  `Point` and `Range` do not;
- the score reaches `similarityThreshold` (50% by default). The score counts each
  member place with the same type as 1 and each place that is only compatible as 0.5,
  subtracts 1 for every place where both have real member names and they differ
  (`count` against `size`), and divides by the member count of the smaller structure.

Similar structures are grouped as long as every structure in the group stays
compatible with every other one (no layout conflict, no incompatible types, no two
different real structure names) and every two of them reach `similarityThreshold`,
so a group can always be merged without layout conflicts. No member place of a
similar group ever holds two different real member names: `id` in one structure and
`size` in another at the same place keep them apart, however much else agrees.
Generated names (`field_4`, `offset_8`) agree with any name but never count as
agreement between real names, so a structure made only of `field_N` members cannot
join two structures whose names contradict each other. A same-layout group whose own
structures disagree in this way is listed as such but never grown into a similar
group. The report shows, for every similar group, its score (the lowest score of any
two of its structures) and the members found in more than one of its structures.
The search can be turned off.

## What is retyped

Every reference to a merged structure is changed to the kept structure, including
references through pointers, arrays, function pointers and inline structures or
unions:

- members and base structures of other structures and unions,
- typedefs and other named types,
- data variables,
- function return types and parameters (through the function type),
- call-site type adjustments,
- local variables (can be turned off; this visits every function).

Afterwards the merged structures are removed (can be turned off). They are kept,
and the result says why, when not everything could be examined or retyped: local
variables were not examined, some places or types could not be examined, some
places could not be retyped, or a final check of the types, data variables,
function types, call sites and variables still finds a reference to them.

When the kept structure was an automatic type, it gets a new type id when it becomes
a user type; references to it elsewhere are moved to the new id in the same step.

The merge is refused when a merged structure would contain itself by value,
directly or through other types, typedefs or base structures, because such a
structure cannot have a finite size. Places that embed a merged or kept structure
by value whose size changes are listed with the size difference; those that would
then overlap the next member, data variable or stack variable, or grow past the end
of their structure, are listed as *layout problems*. Their layouts are not adjusted
automatically.

Before anything is changed, the merged structures are read again; when analysis or
another plugin changed one of them after the preview was made, the merge stops and
asks to be run again.

## Settings

| Setting | Title | Default | Meaning |
|---|---|---|---|
| `struct_merge.defaultPolicy` | Default Merge Policy | `prefer_named` | The policy listed first when members disagree. |
| `struct_merge.removeMergedTypes` | Remove Merged Structures | on | Remove the merged structures after a merge (when nothing still uses them). |
| `struct_merge.rewriteVariables` | Retype Local Variables | on | Also retype local variables. When off, the merged structures are kept. |
| `struct_merge.confirmChanges` | Confirm Before Merging | on | Show the preview and ask before changing anything. When off, the result report is shown after the merge. |
| `struct_merge.findSimilar` | Find Similar Structures | on | Also look for similar structures. |
| `struct_merge.similarityThreshold` | Similarity Threshold | 50 | Minimum similarity score, in percent (1 to 100); see Similar structures. |

## Merge history

Each merge adds an entry (time, kept structure, merged structures, policy, size,
member, conflict, reconciled-difference and retyped-place counts, removed types) to
the database metadata under `struct_merge.state`. Entries written by earlier
versions have no reconciled count and counted every difference as a conflict. The
newest 1000 entries are kept (fewer when they would take more than 4 MiB); when
older entries are dropped, the log and the merge report say how many. The
history is a log: undoing a merge does not remove its entry. A damaged history is
reported and replaced by the next merge; a history written by a newer version of
Struct Merge is left unchanged, and merges are not recorded in it.

Earlier versions stored the history under `struct_merge.history`. It is still read
and shown, and the next merge moves its entries to `struct_merge.state` and removes
the old key, so no entry is lost on an upgrade. Entries an earlier version adds
under the old key later on (for example on a teammate's computer) are combined with
the history in the same way.

## Limitations

- Types that are not in the view's type list (for example types only available in an
  unloaded type library) are not examined. Types that cannot be examined completely
  are named in the preview's warnings.
- User type references added to instructions (`add_user_type_ref`) are not listed by
  the API and are not retyped.
- Report links lead to addresses; type names in reports are not links.
- Places that grow because they embed a changed structure are reported, but their
  layouts are not adjusted.
- One merge combines at most 64 structures with at most 65,536 members together, and
  at most 63 further groups of referenced duplicates; structures with more than 16,384
  members, bit fields with an unexpected layout, inline (anonymous) structures or
  unions nested more than 16 levels, or types nested more than 64 levels deep are not
  merged.
- The similarity search compares at most 200,000 pairs of structures and about
  4,000,000 member places (structures that share many members cost more); the report
  says so when it stopped early.
- Choice dialogs can only display Latin-1 text; other characters in names are shown
  as `?` (the names themselves are not changed).

## Prior art

Merging duplicate types and pointing their uses at one of them is an established
idea, and Struct Merge owes it to the work below, with sincere thanks to its authors.
It is a modest, independent helper that covers only part of that idea: structures
inside one Binary Ninja database.

- [Vector35/binaryninja-api#2594](https://github.com/Vector35/binaryninja-api/issues/2594)
  ("merge existing structs"), opened by psifertex of Vector 35, describes this
  feature for Binary Ninja itself; its discussion (replacing every use of one
  structure with another, merging member types and names, interactive conflict
  resolution) is what this extension tries to follow. Vector 35 noted there that
  Binary Ninja's collaboration feature already contains type-merging code.
- [Ghidra](https://github.com/NationalSecurityAgency/ghidra) by the National
  Security Agency (Apache License 2.0) offers **Replace...** in its Data Type
  Manager, which replaces every occurrence of one data type with another and then
  deletes the original; the retyping step here follows the same idea.
- [HexRaysPyTools](https://github.com/igogo-x86/HexRaysPyTools) by igogo-x86 (the
  repository states no license), an IDA Pro plugin that assists in creating
  structures, recognizes existing structures by their shape and, with its Resolve
  Conflicts button, prefers more meaningful field types over placeholders
  (`SOCKET` over `_DWORD`), much as the type ranking here does.
- The generated names that Struct Merge recognizes, such as `field_8`, IDA's
  `gap10`, `anonymous_0`, `_bf_4` and `_DWORD`, and Ghidra's `field3_0x10` and
  `undefined4`, are naming conventions of Binary Ninja (Vector 35), IDA Pro
  (Hex-Rays SA, proprietary license) and Ghidra; they are matched only so that types
  those tools created can be merged.

Ghidra and HexRaysPyTools are mature tools of much broader scope, and the credit
for these ideas belongs to their authors. No code from these projects is used; this
implementation follows the public Binary Ninja Python API documentation. Struct
Merge is not affiliated with or endorsed by Vector 35, the National Security Agency,
Hex-Rays SA or the author of HexRaysPyTools.

## Development

The logic lives in `struct_merge/core` (standard library only, no Binary Ninja
imports); `bn_adapter.py` and `plugin.py` connect it to Binary Ninja. The tests run
without Binary Ninja, using a stand-in for its API in `tests/fake_binaryninja`. When a
Binary Ninja installation is found (or `BN_API_PATH` points at its `python`
directory), `tests/test_api_conformance.py` also checks the stand-in and the plugin's
calls against the real API's Python sources.

```
python -m pip install pytest
python -m pytest tests/ -v
```

Coverage of the core package (requires `coverage`):

```
python -m coverage run -m pytest tests/
python -m coverage report
```

Optional environment variables for the tests:

| Variable | Effect |
|---|---|
| `BN_API_PATH` | The `python` directory of a Binary Ninja installation for `tests/test_api_conformance.py` (otherwise the usual install locations are tried, and the test is skipped when none is found). |
| `STRUCT_MERGE_PERF` | Set to `1` to also check wall-clock time limits (machine dependent; the default runs check the amount of work instead). |

## License

Struct Merge bundles no third-party code or data.

MIT, see [LICENSE](LICENSE).
