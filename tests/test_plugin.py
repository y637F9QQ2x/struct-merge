"""Plugin commands driven through the fake Binary Ninja UI."""

from __future__ import annotations

import pytest

import binaryninja as bn
from _builders import INT32, INT64, UINT32, add_struct, new_view, ptr, sample_view
from struct_merge import bn_adapter as adapter
from struct_merge import plugin
from struct_merge.core.history import MergeRecord, dumps_history, loads_history

YES = bn.MessageBoxButtonResult.YesButton
NO = bn.MessageBoxButtonResult.NoButton
OK = bn.MessageBoxButtonResult.OKButton


@pytest.fixture(autouse=True)
def _settings():
    plugin._register_settings()
    plugin._PREVIEWS.clear()
    yield
    plugin._PREVIEWS.clear()


def boxes(icon=None) -> list:
    return [box["text"] for box in bn.message_boxes if icon is None or box["icon"] == icon]


def errors() -> list:
    return boxes(bn.MessageBoxIcon.ErrorIcon)


def infos() -> list:
    return boxes(bn.MessageBoxIcon.InformationIcon)


def questions() -> list:
    return [box for box in bn.message_boxes if box["buttons"] == bn.MessageBoxButtonSet.YesNoButtonSet]


def calls(name: str) -> list:
    return [args for function, args in bn.interaction_calls if function == name]


def choose_node_struct_7_struct_2(confirm=YES) -> None:
    # Structures: Holder, Node, struct_2, struct_7, Unrelated. The second list starts with the
    # pattern entry, then puts the structures of Node's size (16 bytes) first: struct_7, Holder,
    # struct_2, Unrelated. From the third list on, "done" comes first.
    bn.queue_answers("get_large_choice_input", 1, 1, 3, 0)
    bn.queue_answers("show_message_box", confirm)


def history(view) -> list:
    return loads_history(view.query_metadata(adapter.HISTORY_KEY))


def conflict_view():
    """``Pair`` (two named halves) and ``struct_3`` (one named quad) disagree at offset 0."""
    view = new_view()
    add_struct(view, "Pair", [(UINT32, "lo", 0), (INT32, "hi", 4)], width=8)
    add_struct(view, "struct_3", [(INT64, "quad", 0)], width=8)
    return view


def choose_pair_struct_3() -> None:
    bn.queue_answers("get_large_choice_input", 0, 1)  # Pair, then struct_3 (after the pattern entry)


# ------------------------------------------------------------------ table


def test_command_table_and_settings():
    table = plugin.command_table()
    names = [name for name, _, _, _ in table]
    assert names == [
        "Struct Merge\\Find Duplicate Structures",
        "Struct Merge\\Compare Structures...",
        "Struct Merge\\Merge Structures...",
        "Struct Merge\\Merge Duplicate Group...",
        "Struct Merge\\Preview Merge...",
        "Struct Merge\\Apply Previewed Merge",
        "Struct Merge\\Show Merge History",
    ]
    assert all(description and hasattr(action, "__wrapped__") for _, description, action, _ in table)
    assert [is_valid for *_, is_valid in table].count(None) == 6
    context = plugin.context_table()
    assert [(kind, name) for kind, name, *_ in context] == [
        ("address", "Struct Merge\\Merge Into Structure at Cursor..."),
        ("address", "Struct Merge\\Compare Structure at Cursor With..."),
        ("hlil_instruction", "Struct Merge\\Merge Into Structure at Cursor..."),
        ("hlil_instruction", "Struct Merge\\Compare Structure at Cursor With..."),
    ]
    settings = bn.Settings()
    assert bn.Settings.groups == {"struct_merge": "Struct Merge"}
    assert settings.get_string(plugin.SETTING_POLICY) == "prefer_named"
    for key in (plugin.SETTING_REMOVE, plugin.SETTING_VARIABLES, plugin.SETTING_CONFIRM, plugin.SETTING_SIMILAR):
        assert settings.get_bool(key) is True
    assert settings.get_integer(plugin.SETTING_THRESHOLD) == 50
    schema = bn.Settings.schema[plugin.SETTING_THRESHOLD]
    assert (schema["type"], schema["minValue"], schema["maxValue"]) == ("number", 1, 100)
    assert bn.Settings.schema[plugin.SETTING_POLICY]["enum"] == ["prefer_named", "prefer_wider", "union_on_conflict"]


def test_settings_registration_failure_is_logged(monkeypatch):
    plugin._register_settings()  # the keys exist already: Binary Ninja refuses them, which is no failure
    assert bn.logged("warn", "could not register setting") == []
    monkeypatch.setattr(bn.Settings, "register_setting", lambda self, key, properties: False)
    monkeypatch.setattr(bn.Settings, "contains", lambda self, key: False)
    plugin._register_settings()  # nothing could be registered
    assert len(bn.logged("warn", "could not register setting")) == 6


def test_threshold_setting_is_bounded(monkeypatch):
    assert plugin._threshold() == 0.5
    bn.Settings.values[plugin.SETTING_THRESHOLD] = 250
    assert plugin._threshold() == 1.0
    bn.Settings.values[plugin.SETTING_THRESHOLD] = -3
    assert plugin._threshold() == 0.01

    class Broken:
        def get_integer(self, key):
            raise RuntimeError("no settings")

    monkeypatch.setattr(bn, "Settings", Broken)
    assert plugin._threshold() == 0.5


def test_sentences():
    assert plugin._sentence("the view needs two structures") == "The view needs two structures."
    assert plugin._sentence("Done!") == "Done!" and plugin._sentence("") == ""
    assert plugin._sentence("  spaced\n text ") == "Spaced text."


# ------------------------------------------------------------- duplicates


def test_find_duplicates_report():
    sample = sample_view()
    add_struct(sample.view, "Twin", [(INT32, "x", 0)])
    plugin.find_duplicates(sample.view)
    report = bn.reports[-1]
    assert report["title"] == "Struct Merge: Duplicate structures" and report["view"] is sample.view
    contents = report["contents"]
    assert "## \\#1 Identical: 2 structures, 0x4 bytes" in contents  # "#" is escaped: it starts the text
    assert "- Twin (0x4 bytes, 1 member)\n- Unrelated (0x4 bytes, 1 member)" in contents
    assert "## \\#2 Similar: 3 structures, 0x10 to 0x18 bytes" in contents
    assert "Identical to each other: Node, struct\\_7." in contents
    text = report["plaintext"]
    assert "found 2 groups: 1 identical, 0 with the same layout, 1 similar" in text
    assert bn.BackgroundTaskThread.started and not errors()


def test_find_duplicates_without_similar_structures():
    sample = sample_view()
    bn.Settings().set_bool(plugin.SETTING_SIMILAR, False)
    plugin.find_duplicates(sample.view)
    text = bn.reports[-1]["plaintext"]
    assert "#1 Identical: 2 structures, 0x10 bytes" in text and "Similar:" not in text.split("found", 1)[1].split("\n", 1)[1]
    assert "The search for similar structures is turned off" in text


def test_find_duplicates_says_when_nothing_was_found():
    view = new_view()
    add_struct(view, "A", [(INT32, "x", 0)])
    add_struct(view, "B", [(INT64, "y", 0)])
    plugin.find_duplicates(view)
    text = bn.reports[-1]["plaintext"]
    assert "No duplicate structures were found among 2 structures." in text
    assert "structures without members are ignored" in text and "|" not in text


def test_find_duplicates_mentions_unreadable_structures():
    view = new_view()
    add_struct(view, "Bad", [bn.StructureMember(INT32, "b", 0, bit_position=9, bit_width=1)])
    plugin.find_duplicates(view)
    assert "1 structure could not be read and was skipped" in bn.reports[-1]["plaintext"]
    assert bn.logged("warn", "skipped Bad")


# ---------------------------------------------------------------- compare


def test_compare_structures():
    sample = sample_view()
    bn.queue_answers("get_large_choice_input", 1, 0)
    plugin.compare_structures(sample.view)
    first, second = calls("get_large_choice_input")
    assert first[2][1] == "Node (0x10 bytes, 2 members)"
    assert second[2][0].startswith("struct_7 (0x10 bytes")
    report = bn.reports[-1]
    assert report["title"] == "Struct Merge: Compare Node and struct_7"
    assert "Result: identical." in report["plaintext"] and "Resolution" not in report["plaintext"]


def test_compare_resolves_typedefs():
    view = new_view()
    dword = view.add_type("DWORD", UINT32)
    add_struct(view, "A", [(dword, "flags", 0)])
    add_struct(view, "B", [(UINT32, "flags", 0)])
    bn.queue_answers("get_large_choice_input", 0, 0)
    plugin.compare_structures(view)
    assert "Result: identical." in bn.reports[-1]["plaintext"]


def test_compare_cancelled_and_too_few_structures():
    sample = sample_view()
    plugin.compare_structures(sample.view)  # nothing queued: the dialog is cancelled
    assert bn.reports == [] and bn.message_boxes == []
    bn.queue_answers("get_large_choice_input", 99)
    plugin.compare_structures(sample.view)  # out of range counts as cancelled
    assert bn.reports == []
    view = new_view()
    add_struct(view, "Only", [(INT32, "x", 0)])
    plugin.compare_structures(view)
    assert errors() == ["This view needs at least two structures or unions to compare."]
    assert bn.message_boxes[-1]["title"] == "Struct Merge: Compare Structures"
    assert bn.logged("error", "Compare Structures: This view needs")


# ------------------------------------------------------------------ merge


def test_merge_structures_flow():
    sample = sample_view()
    view = sample.view
    choose_node_struct_7_struct_2()
    plugin.merge_structures(view)
    assert errors() == []
    labels = calls("get_large_choice_input")
    assert len(labels) == 4
    assert labels[1][2][0] == "(select several by name pattern...)"
    assert labels[2][2][0] == "(done: merge 1 structure into Node)"
    assert labels[2][0] == "Another structure to merge into Node, or done"
    assert calls("get_choice_input") == []  # nothing disagrees: no policy question
    (question,) = questions()
    text = question["text"]
    assert text.startswith("Merge struct_7, struct_2 into Node?")
    assert "Policy: not needed, no members disagree in type or layout." in text
    # Real names replacing field_0/field_8 lose nothing: no conflicts, two reconciled differences.
    assert "Conflicts: none, nothing is dropped." in text and "Conflicts (" not in text
    assert "Reconciled without losing anything: 2 differences (generated names replaced by real ones" in text
    assert "Removed afterwards: struct_7, struct_2." in text and "Apply Previewed Merge" in text
    preview, result = bn.reports[0], bn.reports[-1]
    assert preview["title"] == "Struct Merge: Merge preview: Node" and preview["view"] is view
    assert result["title"] == "Struct Merge: Merge result: Node"
    assert "Retyped 4 members of other structures" in result["plaintext"]
    assert "Removed struct_7, struct_2." in result["plaintext"]
    assert "[0x400010 g\\_node](binaryninja://?expr=0x400010)" in preview["contents"]
    assert view.get_type_by_name("struct_2") is None and view.get_type_by_name("struct_7") is None
    assert view.get_type_by_name("PS").get_string() == "struct Node*"
    summary = infos()[-1]
    assert summary.startswith(
        "Merged struct_7, struct_2 into Node (0x18 bytes, 3 members, no conflicts, 2 differences reconciled "
        "(nothing lost))."
    )
    assert "Result: 0x18 bytes, 3 members, no conflicts, 2 differences reconciled (nothing lost)." in (
        preview["plaintext"]
    )
    assert "Reconciled, nothing lost (2)" in preview["plaintext"] and "Conflicts (0)" in preview["plaintext"]
    assert ("Retyped 4 members of other structures, 2 typedefs and named types, 2 data variables, 1 return type, "
            "1 parameter, 2 local variables.") in summary
    assert "Removed struct_7, struct_2." in summary
    (record,) = history(view)
    assert (record.target, record.sources, record.policy, record.removed) == (
        "Node", ["struct_7", "struct_2"], "", ["struct_7", "struct_2"]
    )
    assert (record.conflicts, record.reconciled) == (0, 2)
    assert record.time.endswith("+00:00")
    assert not adapter.session_lock(view).locked() and not plugin._has_preview(view)


def test_declined_merge_can_be_applied_later():
    sample = sample_view()
    choose_node_struct_7_struct_2(confirm=NO)
    plugin.merge_structures(sample.view)
    assert sample.view.get_type_by_name("struct_2") is not None
    assert sample.view.transactions == [] and bn.logged("info", "merge into Node cancelled")
    assert adapter.HISTORY_KEY not in sample.view.metadata_store
    assert plugin._has_preview(sample.view)
    plugin.apply_previewed_merge(sample.view)  # no dialogs: the choices were made already
    assert sample.view.get_type_by_name("struct_2") is None
    assert sample.view.transactions == ["begin", "commit"] and len(questions()) == 1
    assert bn.reports[-1]["title"] == "Struct Merge: Merge result: Node"
    assert not plugin._has_preview(sample.view)


def test_preview_merge_changes_nothing():
    sample = sample_view()
    bn.queue_answers("get_large_choice_input", 1, 1, 3, 0)
    plugin.preview_merge(sample.view)
    assert sample.view.transactions == [] and questions() == []
    assert bn.reports[-1]["title"] == "Struct Merge: Merge preview: Node"
    assert "will be retyped" in bn.reports[-1]["plaintext"]
    assert "Nothing was changed; run Apply Previewed Merge to apply it." in infos()[-1]
    assert plugin._has_preview(sample.view) and plugin.command_table()[5][3](sample.view)
    plugin.apply_previewed_merge(sample.view)
    assert sample.view.get_type_by_name("struct_7") is None


def test_apply_previewed_merge_refuses_changed_structures():
    sample = sample_view()
    bn.queue_answers("get_large_choice_input", 1, 1, 0)
    plugin.preview_merge(sample.view)
    # Analysis changed struct_7 meanwhile; now its members would even disagree with Node's.
    add_struct(sample.view, "struct_7", [(bn.Type.float(4), "count", 0)], width=16, user=False)
    plugin.apply_previewed_merge(sample.view)
    assert errors() == ["The structures changed after the preview was made. Run Preview Merge again."]
    assert calls("get_choice_input") == []  # nothing is asked about the changed structures
    assert sample.view.get_type_by_name("struct_7") is not None and sample.view.transactions == []
    assert not plugin._has_preview(sample.view)


def test_apply_previewed_merge_without_a_preview():
    plugin.apply_previewed_merge(new_view())
    assert errors() == ["There is no previewed merge for this file. Run Preview Merge first."]


def test_merge_without_confirmation_shows_the_result_afterwards():
    sample = sample_view()
    bn.Settings().set_bool(plugin.SETTING_CONFIRM, False)
    bn.queue_answers("get_large_choice_input", 1, 1, 0)
    plugin.merge_structures(sample.view)
    assert questions() == []
    assert [r["title"] for r in bn.reports] == ["Struct Merge: Merge result: Node"]
    assert "Merged struct_7 into Node" in bn.reports[-1]["plaintext"]
    assert sample.view.get_type_by_name("struct_7") is None
    assert history(sample.view)[0].policy == ""


def layout_problem_view():
    """``Holder2`` embeds ``struct_a`` by value right before ``x``; ``struct_b`` is a larger duplicate."""
    view = new_view()
    struct_a = add_struct(view, "struct_a", [(INT64, "q", 0)], width=8)
    add_struct(view, "struct_b", [(INT64, "q", 0), (INT64, "r", 8)], width=16)
    add_struct(view, "Holder2", [(struct_a, "a", 0), (INT32, "x", 8)], width=12)
    return view


def test_merge_without_confirmation_refuses_layout_problems():
    view = layout_problem_view()
    bn.Settings().set_bool(plugin.SETTING_CONFIRM, False)
    bn.queue_answers("get_large_choice_input", 1, 2, 0)  # struct_a, struct_b, done
    plugin.merge_structures(view)
    assert errors() and errors()[-1].startswith("The merge was not applied: 1 place would overlap")
    assert view.get_type_by_name("struct_b") is not None and view.transactions == []
    preview = bn.reports[-1]["plaintext"]
    assert "Layout problems (1)" in preview and "would grow into x at 0x8 of Holder2" in preview
    plugin.apply_previewed_merge(view)  # the user checked the preview and applies it anyway
    assert view.get_type_by_name("struct_b") is None


def test_layout_problems_are_in_the_confirmation():
    view = layout_problem_view()
    bn.queue_answers("get_large_choice_input", 1, 2, 0)
    bn.queue_answers("show_message_box", NO)
    plugin.merge_structures(view)
    text = questions()[0]["text"]
    assert "Layout problems (1): these places would overlap their neighbours:" in text
    assert "Holder2 a @ 0x0: would grow into x at 0x8 of Holder2" in text


def test_merge_settings_keep_old_types_and_variables():
    sample = sample_view()
    bn.Settings().set_bool(plugin.SETTING_REMOVE, False)
    bn.Settings().set_bool(plugin.SETTING_VARIABLES, False)
    choose_node_struct_7_struct_2()
    plugin.merge_structures(sample.view)
    assert sample.view.get_type_by_name("struct_2") is not None
    assert sample.use.get_variable_by_name("local1").type.get_string() == "struct struct_2*"
    assert sample.use.type.parameters[0].type.get_string() == "struct Node**"
    assert "Removed" not in infos()[-1] and "Kept" not in infos()[-1]
    assert "Kept afterwards (removal is turned off): struct_7, struct_2." in questions()[0]["text"]


def test_old_types_are_kept_when_local_variables_were_not_examined():
    sample = sample_view()
    bn.Settings().set_bool(plugin.SETTING_VARIABLES, False)
    choose_node_struct_7_struct_2()
    plugin.merge_structures(sample.view)
    assert sample.view.get_type_by_name("struct_2") is not None  # local1 still uses it
    assert "will be kept, not removed, because local variables were not examined" in bn.reports[0]["plaintext"]
    assert "Kept struct_7, struct_2 because local variables were not examined" in infos()[-1]


def test_policy_is_asked_only_when_members_disagree():
    view = conflict_view()
    choose_pair_struct_3()
    bn.queue_answers("get_choice_input", 1, 0)  # prefer wider; use the resolutions of the preview
    bn.queue_answers("show_message_box", YES)
    plugin.merge_structures(view)
    policy, resolution = calls("get_choice_input")
    assert policy[0] == "Members disagree in 1 place. How should they be resolved?"
    assert policy[2] == ["Prefer named members", "Prefer wider members", "Union on conflict"]
    assert resolution[0] == "1 conflict can be resolved in more than one way."
    assert [m.name for m in view.get_type_by_name("Pair").members] == ["quad"]
    assert history(view)[0].policy == "prefer_wider"
    assert "Policy: Prefer wider members." in questions()[0]["text"]


def test_default_policy_setting_orders_the_choices():
    view = conflict_view()
    bn.Settings().set_string(plugin.SETTING_POLICY, "union_on_conflict")
    choose_pair_struct_3()
    bn.queue_answers("get_choice_input", 0, 0)
    bn.queue_answers("show_message_box", YES)
    plugin.merge_structures(view)
    assert calls("get_choice_input")[0][2][0] == "Union on conflict"
    assert history(view)[0].policy == "union_on_conflict"
    assert [m.name for m in view.get_type_by_name("Pair").members] == ["union_0"]
    bn.Settings().set_string(plugin.SETTING_POLICY, "bogus")
    assert plugin._default_policy().value == "prefer_named"


def test_conflicts_can_be_resolved_individually():
    view = conflict_view()
    choose_pair_struct_3()
    bn.queue_answers("get_choice_input", 0, 1)  # prefer named; choose each conflict
    bn.queue_answers("get_form_input", [1])  # keep struct_3's quad instead of lo/hi
    bn.queue_answers("show_message_box", YES)
    plugin.merge_structures(view)
    (form,) = calls("get_form_input")
    fields, title = form
    assert title == "Struct Merge: Resolve Conflicts"
    assert isinstance(fields[0], bn.LabelField) and "page 1 of 1" in fields[0].text
    choice = fields[1]
    assert choice.prompt == "0x0 (members)" and choice.default == 0
    assert choice.choices == [
        "Pair: lo: uint32_t @ 0x0, hi: int32_t @ 0x4", "struct_3: quad: int64_t @ 0x0", "Keep all 2 in an inline union"
    ]
    assert [m.name for m in view.get_type_by_name("Pair").members] == ["quad"]
    assert "1 conflict was resolved individually." in bn.reports[1]["plaintext"]
    assert "chosen individually" in bn.reports[-1]["plaintext"]


def test_real_conflicts_and_reconciled_differences_are_counted_apart():
    view = new_view()
    add_struct(view, "Node", [(INT32, "count", 0), (INT64, "next", 8)], width=16)
    add_struct(view, "struct_9", [(INT32, "field_0", 0), (INT64, "total", 8)], width=16)
    bn.queue_answers("get_large_choice_input", 0, 1)  # Node, then struct_9
    bn.queue_answers("get_choice_input", 0)  # use the resolutions shown (two real names at 0x8)
    bn.queue_answers("show_message_box", YES)
    plugin.merge_structures(view)
    assert errors() == []
    (question,) = questions()
    text = question["text"]
    assert "Policy: not needed, no members disagree in type or layout." in text
    assert "Conflicts (1):\n  0x8 name: kept the name 'next', dropped 'total'" in text
    assert "field_0" not in text.split("Reconciled", 1)[0]  # the generated name is not listed as a conflict
    assert "Reconciled without losing anything: 1 difference (generated names replaced by real ones" in text
    summary = infos()[-1]
    assert summary.startswith("Merged struct_9 into Node (0x10 bytes, 2 members, 1 conflict, 1 difference "
                              "reconciled (nothing lost)).")
    (record,) = history(view)
    assert (record.conflicts, record.reconciled) == (1, 1)
    report = bn.reports[-1]["plaintext"]
    assert "Conflicts (1)" in report and "Reconciled, nothing lost (1)" in report
    plugin.show_history(view)
    history_text = bn.reports[-1]["plaintext"]
    assert "Conflicts  Reconciled" in history_text and "prefer" not in history_text  # no policy was needed


def test_cancelling_the_individual_resolution_cancels_the_merge():
    view = conflict_view()
    choose_pair_struct_3()
    bn.queue_answers("get_choice_input", 0, 1)
    plugin.merge_structures(view)  # the form is cancelled
    assert view.get_type_by_name("struct_3") is not None and view.transactions == []
    assert bn.logged("info", "Merge Structures: cancelled")


def test_real_names_can_be_chosen():
    view = new_view()
    add_struct(view, "A", [(INT32, "count", 0)])
    add_struct(view, "B", [(INT32, "length", 0)])
    bn.queue_answers("get_large_choice_input", 0, 1)
    bn.queue_answers("get_choice_input", 1)  # no policy question; choose each conflict
    bn.queue_answers("get_form_input", [1])
    bn.queue_answers("show_message_box", YES)
    plugin.merge_structures(view)
    choice = calls("get_form_input")[0][0][1]
    assert choice.prompt == "0x0 count (name)" and choice.choices == ["count (from A)", "length (from B)"]
    assert [m.name for m in view.get_type_by_name("A").members] == ["length"]


def family_view():
    """``struct_2 -> struct_3`` and ``struct_7 -> struct_8``: two linked pairs of duplicates."""
    view = new_view()
    s3 = add_struct(view, "struct_3", [(INT64, "x", 0)], width=8)
    s8 = add_struct(view, "struct_8", [(INT64, "x", 0)], width=8)
    add_struct(view, "struct_2", [(ptr(s3), "child", 0), (INT32, "n", 8)], width=16)
    add_struct(view, "struct_7", [(ptr(s8), "child", 0), (INT32, "n", 8)], width=16)
    view.define_user_data_var(0x400020, ptr(s8))
    return view


def choose_struct_2_struct_7() -> None:
    bn.queue_answers("get_large_choice_input", 0, 1, 0)  # struct_2, struct_7, done


def test_referenced_duplicates_are_merged_in_the_same_step():
    view = family_view()
    choose_struct_2_struct_7()
    bn.queue_answers("show_message_box", YES, YES)  # merge the referenced duplicates; apply
    plugin.merge_structures(view)
    cascade, confirm = questions()
    assert cascade["title"] == "Struct Merge: Merge Referenced Duplicates"
    assert "  struct_8 into struct_3" in cascade["text"]
    assert "Also merged: struct_8 into struct_3." in confirm["text"]
    assert calls("get_choice_input") == []  # child pointers agree once struct_8 is struct_3
    assert view.get_type_by_name("struct_7") is None and view.get_type_by_name("struct_8") is None
    assert view.get_type_by_name("struct_2")["child"].type.get_string() == "struct struct_3*"
    assert view.get_data_var_at(0x400020).type.get_string() == "struct struct_3*"
    assert "Also merged 1 group of referenced duplicates." in infos()[-1]
    assert "Also merged: struct_8 into struct_3" in bn.reports[-1]["plaintext"]
    assert view.transactions == ["begin", "commit"]


def test_referenced_duplicates_can_be_left_alone():
    view = family_view()
    choose_struct_2_struct_7()
    bn.queue_answers("show_message_box", NO, YES)
    bn.queue_answers("get_choice_input", 0, 0)  # the child pointers now disagree
    plugin.merge_structures(view)
    assert view.get_type_by_name("struct_8") is not None and view.get_type_by_name("struct_7") is None
    assert calls("get_choice_input")[0][0] == "Members disagree in 1 place. How should they be resolved?"


def test_pattern_selection():
    sample = sample_view()
    bn.queue_answers("get_large_choice_input", 1, 0, 1, 0)  # Node, pattern, pattern again, done
    bn.queue_answers("get_text_line_input", "STRUCT_*", "zzz")
    bn.queue_answers("show_message_box", bn.MessageBoxButtonResult.OKButton, YES)  # "no match", then confirm
    plugin.merge_structures(sample.view)
    assert infos()[0] == "No structure matches the pattern 'zzz'."
    assert sample.view.get_type_by_name("struct_2") is None and sample.view.get_type_by_name("struct_7") is None
    assert questions()[0]["text"].startswith("Merge struct_7, struct_2 into Node?")


def test_pattern_selection_respects_the_input_limit(monkeypatch):
    sample = sample_view()
    monkeypatch.setattr(plugin, "MAX_MERGE_INPUTS", 2)
    bn.queue_answers("get_large_choice_input", 1, 0)
    bn.queue_answers("get_text_line_input", "*")
    plugin.merge_structures(sample.view)  # confirmation declined by default
    assert "only the first 1 were added" in infos()[0]
    assert questions()[0]["text"].startswith("Merge struct_7 into Node?")


def test_empty_pattern_and_cancelled_pattern(monkeypatch):
    sample = sample_view()
    read = []
    monkeypatch.setattr(adapter, "snapshot_types", lambda *args, **kwargs: read.append(args))
    bn.queue_answers("get_large_choice_input", 1, 0, 0)  # Node, pattern (empty), pattern (cancelled)
    bn.queue_answers("get_text_line_input", "  ")
    plugin.merge_structures(sample.view)
    # Only the job that lists the structures and asks ran; the merge itself never started.
    assert [job.title for job in bn.BackgroundTaskThread.started] == ["Merge Structures"]
    assert read == [] and errors() == [] and bn.reports == [] and sample.view.transactions == []
    assert bn.logged("info", "Merge Structures: cancelled")
    assert not adapter.session_lock(sample.view).locked()


def test_closing_the_dialog_after_a_choice_means_done():
    sample = sample_view()
    bn.queue_answers("get_large_choice_input", 1, 1)  # Node, struct_7, then the dialog is closed
    bn.queue_answers("show_message_box", YES)
    plugin.merge_structures(sample.view)
    assert sample.view.get_type_by_name("struct_7") is None
    assert sample.view.get_type_by_name("struct_2") is not None


def test_unions_are_only_offered_with_unions():
    view = new_view()
    union = bn.StructureVariant.UnionStructureType
    add_struct(view, "U1", [(INT32, "a", 0)], variant=union)
    add_struct(view, "S", [(INT32, "a", 0)])
    add_struct(view, "U2", [(INT32, "b", 0)], variant=union)
    bn.queue_answers("get_large_choice_input", 1, 1)  # U1, then the only other union
    plugin.merge_structures(view)  # the confirmation is declined by default
    assert [label.split(" ")[0] for label in calls("get_large_choice_input")[1][2][1:]] == ["U2"]
    # Unions merge without a policy; only the name of the shared int32_t member can be chosen.
    assert [prompt for prompt, _, _ in calls("get_choice_input")] == ["1 conflict can be resolved in more than one way."]
    bn.queue_answers("get_large_choice_input", 0)  # S: there is no other structure
    plugin.merge_structures(view)
    assert errors() == ["There are no other structures to merge into S."]
    view2 = new_view()
    add_struct(view2, "OnlyUnion", [(INT32, "a", 0)], variant=union)
    add_struct(view2, "Plain", [(INT32, "a", 0)])
    bn.queue_answers("get_large_choice_input", 0)
    plugin.merge_structures(view2)
    assert errors()[-1] == "There are no other unions to merge into OnlyUnion."


def test_too_few_structures_to_merge():
    view = new_view()
    add_struct(view, "Only", [(INT32, "x", 0)])
    plugin.merge_structures(view)
    assert errors() == ["This view needs at least two structures or unions to merge."]


def test_merge_refused_for_a_by_value_cycle():
    view = new_view()
    b = add_struct(view, "B", [(INT64, "x", 0)])
    add_struct(view, "A", [(b, "b", 0)])
    bn.queue_answers("get_large_choice_input", 0, 1)  # A, then B
    bn.queue_answers("get_choice_input", 0)
    plugin.merge_structures(view)
    assert errors() and "would contain itself by value: A -> A" in errors()[-1]
    assert errors()[-1].startswith("The merged structure") and errors()[-1].endswith(".")
    assert view.get_type_by_name("B") is not None and view.transactions == []
    assert not adapter.session_lock(view).locked()


def test_merge_refused_for_a_class_and_its_base():
    view = new_view()
    base = add_struct(view, "Base", [(INT64, "vtable", 0)], width=8)
    builder = bn.StructureBuilder.create([bn.StructureMember(INT32, "x", 8)], width=12)
    builder.base_structures = [bn.BaseStructure(base, 0, 8)]
    view.add_type("Derived", builder.immutable_copy())
    bn.queue_answers("get_large_choice_input", 0, 1)  # Base, then Derived
    plugin.merge_structures(view)
    assert errors() == ["'Derived' inherits from 'Base'; a structure cannot be merged with its own base structure."]


def test_merge_reports_structures_that_cannot_be_read():
    view = new_view()
    add_struct(view, "Good", [(INT32, "x", 0)])
    add_struct(view, "Bad", [bn.StructureMember(INT32, "b", 0, bit_position=9, bit_width=1)])
    bn.queue_answers("get_large_choice_input", 1, 1)  # Good, Bad
    plugin.merge_structures(view)
    assert errors()[-1] == "Cannot read Bad (Bad: the bit field 'b' has an unsupported layout)."


def test_a_second_task_on_the_same_view_is_refused():
    sample = sample_view()
    lock = adapter.session_lock(sample.view)
    lock.acquire()
    try:
        choose_node_struct_7_struct_2()
        plugin.merge_structures(sample.view)
        assert "Another Struct Merge task is still running" in errors()[-1]
        plugin.find_duplicates(sample.view)
        assert len(errors()) == 2
    finally:
        lock.release()


def test_cancelling_the_background_task_changes_nothing():
    sample = sample_view()
    bn.BackgroundTaskThread.cancel_after_updates = 1
    choose_node_struct_7_struct_2()
    plugin.merge_structures(sample.view)
    assert sample.view.get_type_by_name("struct_2") is not None
    assert bn.logged("info", "Merge Structures: cancelled") and errors() == []
    assert not adapter.session_lock(sample.view).locked()


def test_unexpected_errors_are_logged_and_shown(monkeypatch):
    sample = sample_view()

    def explode(*args, **kwargs):
        raise RuntimeError("kaboom")

    monkeypatch.setattr(adapter, "list_structures", explode)
    plugin.compare_structures(sample.view)
    assert errors() == ["The command failed unexpectedly: kaboom"]
    assert bn.logged("error", "Compare Structures failed:\nTraceback")
    monkeypatch.undo()  # list_structures works again; now the background part fails
    monkeypatch.setattr(adapter, "snapshot_types", explode)
    choose_node_struct_7_struct_2()
    plugin.merge_structures(sample.view)
    assert errors()[-1] == "The command failed unexpectedly: kaboom"
    assert bn.logged("error", "Merge Structures failed:")
    assert not adapter.session_lock(sample.view).locked()


def test_job_start_failure_releases_the_lock(monkeypatch):
    sample = sample_view()

    def broken_start(self):
        raise RuntimeError("no threads left")

    monkeypatch.setattr(plugin._Job, "start", broken_start)
    plugin.find_duplicates(sample.view)
    assert errors() == ["The command failed unexpectedly: no threads left"]
    assert not adapter.session_lock(sample.view).locked()


def test_cancelling_while_applying_reverts_and_records_nothing(monkeypatch):
    sample = sample_view()
    original_step = plugin._Job.step
    progress = []

    def step(self, text):
        original_step(self, text)
        if text == "applying":
            self.cancel()  # the user presses Cancel while the merge is written

    def reporter(self, text):
        report = original_reporter(self, text)

        def record(done, total):
            progress.append(text)
            report(done, total)

        return record

    original_reporter = plugin._Job.reporter
    monkeypatch.setattr(plugin._Job, "step", step)
    monkeypatch.setattr(plugin._Job, "reporter", reporter)
    choose_node_struct_7_struct_2()
    plugin.merge_structures(sample.view)
    assert sample.view.get_type_by_name("struct_2") is not None
    assert sample.view.get_type_by_name("struct_7") is not None
    assert sample.view.transactions == ["begin", "revert"]
    assert adapter.HISTORY_KEY not in sample.view.metadata_store
    assert bn.logged("info", "Merge Structures: cancelled") and errors() == []
    assert "applying" not in progress  # cancelled at the first poll, before any progress
    assert not adapter.session_lock(sample.view).locked()


def test_applying_reports_progress(monkeypatch):
    sample = sample_view()
    labels = []
    original_reporter = plugin._Job.reporter

    def reporter(self, text):
        report = original_reporter(self, text)

        def record(done, total):
            labels.append(text)
            report(done, total)

        return record

    monkeypatch.setattr(plugin._Job, "reporter", reporter)
    choose_node_struct_7_struct_2()
    plugin.merge_structures(sample.view)
    assert sample.view.get_type_by_name("struct_2") is None
    assert "applying" in labels


def test_applying_progress_only_grows_and_ends_at_100_percent(monkeypatch):
    sample = sample_view()
    shown = []
    original_reporter = plugin._Job.reporter

    def reporter(self, text):
        report = original_reporter(self, text)

        def record(done, total):
            report(done, total)
            if text == "applying":
                shown.append(int(self.progress.rsplit("(", 1)[1].rstrip("%)")))

        return record

    monkeypatch.setattr(plugin._Job, "reporter", reporter)
    choose_node_struct_7_struct_2()
    plugin.merge_structures(sample.view)
    assert sample.view.get_type_by_name("struct_2") is None
    assert len(shown) >= 3 and shown == sorted(shown)  # never drops back to 0 % between phases
    assert shown[0] == 0 and shown[-1] == 100


def test_history_failures_do_not_undo_the_merge(monkeypatch):
    sample = sample_view()

    def full(*args, **kwargs):
        raise RuntimeError("disk full")

    monkeypatch.setattr(adapter, "save_history", full)
    choose_node_struct_7_struct_2()
    plugin.merge_structures(sample.view)
    assert sample.view.get_type_by_name("struct_2") is None
    assert bn.logged("warn", "the merge history could not be updated: disk full")



def test_a_full_history_reports_the_dropped_record():
    from struct_merge.core.limits import MAX_HISTORY_RECORDS

    sample = sample_view()
    full = [MergeRecord("Old", [f"s{i}"], "prefer_named", 8, 1, 0, 0, [], "2026-11-29T10:15:00+00:00")
            for i in range(MAX_HISTORY_RECORDS)]
    sample.view.store_metadata(adapter.HISTORY_KEY, dumps_history(full))
    choose_node_struct_7_struct_2()
    plugin.merge_structures(sample.view)
    stored = history(sample.view)
    assert len(stored) == MAX_HISTORY_RECORDS and stored[0] == full[1] and stored[-1].target == "Node"
    assert bn.logged("warn", "at least 1 older merge history records were dropped to make room for this merge")
    note = f"At least 1 older history record was dropped (the merge history keeps at most {MAX_HISTORY_RECORDS}"
    assert any(note in text for text in infos())
    assert note in bn.reports[-1]["plaintext"]

def test_corrupt_history_is_replaced():
    sample = sample_view()
    sample.view.store_metadata(adapter.HISTORY_KEY, "not json")
    choose_node_struct_7_struct_2()
    plugin.merge_structures(sample.view)
    assert bn.logged("warn", "unreadable")
    assert len(history(sample.view)) == 1


def test_skipped_places_are_logged(monkeypatch):
    sample = sample_view()
    original = adapter.apply_merge

    def apply_and_skip(*args, **kwargs):
        result = original(*args, **kwargs)
        result.skipped.append("somewhere: gone")
        return result

    monkeypatch.setattr(adapter, "apply_merge", apply_and_skip)
    choose_node_struct_7_struct_2()
    plugin.merge_structures(sample.view)
    assert "1 skipped (see the log)" in infos()[-1]
    assert bn.logged("warn", "skipped somewhere: gone")
    assert "Skipped (1)" in bn.reports[-1]["plaintext"]


def test_apply_warnings_are_logged(monkeypatch):
    sample = sample_view()
    original = adapter.apply_merge

    def apply_and_warn(*args, **kwargs):
        result = original(*args, **kwargs)
        result.warnings.append("something to check")
        return result

    monkeypatch.setattr(adapter, "apply_merge", apply_and_warn)
    choose_node_struct_7_struct_2()
    plugin.merge_structures(sample.view)
    assert "1 warning (see the log)." in infos()[-1]
    assert bn.logged("warn", "something to check")


def test_scan_warnings_reach_the_preview_and_keep_the_old_types(monkeypatch):
    sample = sample_view()
    original = adapter.collect_usages

    def with_warnings(*args, **kwargs):
        scan = original(*args, **kwargs)
        scan.warnings.extend(f"warning {i}" for i in range(12))
        return scan

    monkeypatch.setattr(adapter, "collect_usages", with_warnings)
    choose_node_struct_7_struct_2()
    plugin.merge_structures(sample.view)
    preview = bn.reports[0]["plaintext"]
    assert "warning 9" in preview and "warning 10" not in preview and "... and 2 more" in preview
    assert "12 places could not be examined" in preview
    assert sample.view.get_type_by_name("struct_2") is not None  # something may still use it


def test_kept_auto_type_references_follow_its_new_id():
    view = new_view()
    view.new_id_for_user_override = True
    node = add_struct(view, "Node", lambda me: [(INT32, "count", 0), (ptr(me), "next", 8)], width=16, user=False)
    add_struct(view, "struct_2", lambda me: [(INT32, "field_0", 0), (ptr(me), "field_8", 8)], width=16)
    view.define_user_data_var(0x400040, ptr(node))  # refers to Node itself, not a merged structure
    bn.queue_answers("get_large_choice_input", 0, 1)  # Node, struct_2
    bn.queue_answers("show_message_box", YES)
    plugin.merge_structures(view)
    new_id = view.get_type_id("Node")
    assert view.get_data_var_at(0x400040).type.target.type_id == new_id
    assert "other reference to Node moved to its new type id" in bn.reports[-1]["plaintext"]
    assert "warning" not in infos()[-1]


# --------------------------------------------------------- duplicate groups


def test_merge_duplicate_group_flow():
    sample = sample_view()
    bn.queue_answers("get_large_choice_input", 0, 0)  # the only group; keep all three
    bn.queue_answers("get_choice_input", 0)  # keep the suggested Node
    bn.queue_answers("show_message_box", YES)
    plugin.merge_duplicate_group(sample.view)
    group_labels, keep_labels = calls("get_large_choice_input")
    assert group_labels[2] == ["#1 Similar: Node, struct_2, struct_7 (3 structures, 0x10 to 0x18 bytes, score 100%)"]
    assert group_labels[0] == "Group of structures to merge (numbered as in Find Duplicate Structures)"
    assert keep_labels[2] == [
        "(merge these 3 structures)",
        "(keep only the structures whose names match a pattern...)",
        "(leave out the structures whose names match a pattern...)",
        "Leave out Node",
        "Leave out struct_2",
        "Leave out struct_7",
    ]
    assert calls("get_choice_input")[0][2] == ["Node", "struct_2", "struct_7"]
    assert sample.view.get_type_by_name("struct_7") is None and sample.view.get_type_by_name("struct_2") is None
    assert infos()[-1].startswith("Merged struct_2, struct_7 into Node")


def test_merge_duplicate_group_can_leave_structures_out():
    sample = sample_view()
    bn.queue_answers("get_large_choice_input", 0, 4)  # the group; leave out struct_2 (after three entries)
    bn.queue_answers("get_choice_input", 0)
    bn.queue_answers("show_message_box", YES)
    plugin.merge_duplicate_group(sample.view)
    assert calls("get_choice_input")[0][2] == ["Node", "struct_7"]
    assert sample.view.get_type_by_name("struct_7") is None and sample.view.get_type_by_name("struct_2") is not None


def test_merge_duplicate_group_of_identical_structures():
    sample = sample_view()
    bn.Settings().set_bool(plugin.SETTING_SIMILAR, False)
    bn.queue_answers("get_large_choice_input", 0)
    bn.queue_answers("get_choice_input", 0)
    bn.queue_answers("show_message_box", YES)
    plugin.merge_duplicate_group(sample.view)
    assert calls("get_large_choice_input")[0][2] == ["#1 Identical: Node, struct_7 (2 structures, 0x10 bytes)"]
    assert len(calls("get_large_choice_input")) == 1  # two structures: nothing to leave out
    assert sample.view.get_type_by_name("struct_7") is None


def test_large_groups_are_cut_with_a_message():
    view = new_view()
    for index in range(66):
        add_struct(view, f"struct_{index}", [(INT32, "x", 0), (INT64, "y", 8)], width=16)
    bn.queue_answers("get_large_choice_input", 0)  # the group; then leaving out is cancelled
    plugin.merge_duplicate_group(view)
    assert "This group has 66 structures; one merge takes at most 64" in infos()[0]
    assert "Leave some out (several at once by name pattern)" in infos()[0]
    assert len(calls("get_large_choice_input")[1][2]) == 3 + 66  # all of them can be narrowed down first


def pattern_view(count: int = 8):
    """An identical group: struct_0 .. struct_{count - 1} and Alpha (nothing to ask when they are merged)."""
    view = new_view()
    for index in range(count):
        add_struct(view, f"struct_{index}", [(INT32, "a", 0), (INT64, "b", 8)], width=16)
    add_struct(view, "Alpha", [(INT32, "a", 0), (INT64, "b", 8)], width=16)
    return view


def test_merge_duplicate_group_keeps_only_names_matching_a_pattern():
    view = pattern_view()
    bn.queue_answers("get_large_choice_input", 0, 1, 0)  # the group; keep only by pattern; merge them
    bn.queue_answers("get_text_line_input", "STRUCT_[1-3]")  # not case sensitive
    bn.queue_answers("get_choice_input", 0)
    bn.queue_answers("show_message_box", YES)
    plugin.merge_duplicate_group(view)
    exclusion = calls("get_large_choice_input")
    assert exclusion[1][0] == "Leave structures out of the merge, or continue"
    assert exclusion[2][2][:4] == [
        "(merge these 3 structures)",
        "(keep only the structures whose names match a pattern...)",
        "(leave out the structures whose names match a pattern...)",
        "(start over with all 9 structures)",
    ]
    assert calls("get_choice_input")[0][2] == ["struct_1", "struct_2", "struct_3"]
    assert view.get_type_by_name("struct_2") is None and view.get_type_by_name("struct_0") is not None
    assert len(calls("get_text_line_input")) == 1  # one prompt for the whole selection


def test_merge_duplicate_group_leaves_out_names_matching_a_pattern_and_starts_over():
    view = pattern_view()
    # The group; leave out by pattern (struct_*: only Alpha would stay, refused); leave out "struct_[0-5]";
    # start over; leave out "*[4-7]"; merge.
    bn.queue_answers("get_large_choice_input", 0, 2, 2, 3, 2, 0)
    bn.queue_answers("get_text_line_input", "struct_*", "struct_[0-5]", "*[4-7]")
    bn.queue_answers("get_choice_input", 0)
    bn.queue_answers("show_message_box", OK, YES)
    plugin.merge_duplicate_group(view)
    labels = calls("get_large_choice_input")
    assert labels[3][2][0] == "(merge these 3 structures)" and "Leave out Alpha" in labels[3][2]
    assert labels[4][2][0] == "(merge these 9 structures)"  # started over
    assert ("leaving those out would leave 1 structure, and a merge needs at least two. Nothing was changed."
            in infos()[0]) and "8 structures match 'struct_*'" in infos()[0]
    assert calls("get_choice_input")[0][2] == ["Alpha", "struct_0", "struct_1", "struct_2", "struct_3"]
    assert view.get_type_by_name("struct_4") is not None


def test_pattern_prompts_that_change_nothing():
    view = pattern_view(3)
    # Keep only "nothing*" (no match); keep only by pattern but close the prompt; empty pattern; leave out one.
    bn.queue_answers("get_large_choice_input", 0, 1, 1, 2, 3)
    bn.queue_answers("get_text_line_input", "nothing*", None, "")
    plugin.merge_duplicate_group(view)  # the keep question is not answered: cancelled
    assert infos() == ["No structure of the group matches the pattern 'nothing*'."]
    labels = calls("get_large_choice_input")
    assert [entry[2][0] for entry in labels[1:5]] == ["(merge these 4 structures)"] * 4
    assert labels[5][2][:4] == [
        "(merge these 3 structures)",
        "(keep only the structures whose names match a pattern...)",
        "(leave out the structures whose names match a pattern...)",
        "(start over with all 4 structures)",
    ]
    assert view.get_type_by_name("struct_0") is not None  # nothing merged


def test_merge_duplicate_group_without_duplicates():
    view = new_view()
    add_struct(view, "A", [(INT32, "x", 0)])
    add_struct(view, "B", [(INT64, "y", 0)])
    plugin.merge_duplicate_group(view)
    assert infos() == ["No duplicate or similar structures were found among 2 structures."]
    bn.Settings().set_bool(plugin.SETTING_SIMILAR, False)
    plugin.merge_duplicate_group(view)
    assert infos()[-1] == "No structures with the same layout were found among 2 structures."


def test_merge_duplicate_group_cancelled():
    sample = sample_view()
    plugin.merge_duplicate_group(sample.view)
    assert sample.view.get_type_by_name("struct_7") is not None
    assert bn.logged("info", "Merge Duplicate Group: cancelled")


# ---------------------------------------------------------- at the cursor


def test_commands_at_a_data_variable():
    sample = sample_view()
    view = sample.view
    assert plugin._valid_address(view, 0x400010)  # g_node: struct_2
    assert plugin._valid_address(view, 0x400200)  # struct_7*
    assert not plugin._valid_address(view, 0x400100)  # int32_t
    assert not plugin._valid_address(view, 0x123)  # nothing there
    bn.queue_answers("get_large_choice_input", 2, 0)  # Node, done
    plugin.merge_here_address(view, 0x400010)
    prompt, title, labels = calls("get_large_choice_input")[0]
    assert prompt == "Structure to merge into struct_2" and title == "Struct Merge: Merge Into struct_2"
    assert labels[:3] == ["(select several by name pattern...)", "Holder (0x58 bytes, 6 members)", "Node (0x10 bytes, 2 members)"]
    assert questions()[0]["text"].startswith("Merge Node into struct_2?")
    plugin.merge_here_address(view, 0x400100)
    assert errors() == ["There is no structure at the cursor."]


def test_commands_at_an_expression():
    sample = sample_view()
    struct_7 = sample.refs["struct_7"]
    instruction = bn.FakeHighLevelILInstruction(sample.use, 0x402004, ptr(struct_7))
    assert plugin._valid_instruction(sample.view, instruction)
    local = sample.use.get_variable_by_name("local1")
    by_variable = bn.FakeHighLevelILInstruction(sample.use, 0x402008, None, [local])
    assert plugin._valid_instruction(sample.view, by_variable)
    assert not plugin._valid_instruction(sample.view, bn.FakeHighLevelILInstruction(sample.use, 0, INT32))
    assert not plugin._valid_instruction(sample.view, object())
    bn.queue_answers("get_large_choice_input", 0)  # Node: the same size comes first
    plugin.compare_here_instruction(sample.view, instruction)
    assert bn.reports[-1]["title"] == "Struct Merge: Compare struct_7 and Node"
    bn.queue_answers("get_large_choice_input", 0)
    plugin.compare_here_address(sample.view, 0x400010)
    assert bn.reports[-1]["title"].startswith("Struct Merge: Compare struct_2 and ")
    plugin.merge_here_instruction(sample.view, by_variable)  # struct_2; the dialog is cancelled
    assert calls("get_large_choice_input")[-1][0] == "Structure to merge into struct_2"


def test_structure_through_a_typedef():
    sample = sample_view()
    ps = sample.view.get_type_by_name("PS")
    sample.view.define_user_data_var(0x400300, bn.Type.named_type_from_registered_type(sample.view, "VS"))
    assert plugin._here(sample.view, [ps]) == "struct_2"
    assert plugin._here(sample.view, sample.view.get_data_var_at(0x400300).type and [sample.view.get_data_var_at(0x400300).type]) == "struct_2"
    assert plugin._here(sample.view, [bn.Type.named_type_reference(bn.NamedTypeReferenceClass.StructNamedTypeClass, "Gone")]) is None


def test_cursor_target_must_still_exist(monkeypatch):
    sample = sample_view()
    monkeypatch.setattr(adapter, "structure_named", lambda bv, types: "Vanished")
    plugin.merge_here_address(sample.view, 0x400010)
    assert errors() == ["Vanished is not a structure of this view."]
    plugin.compare_here_address(sample.view, 0x400010)
    assert errors()[-1] == "Vanished is not a structure of this view."


# ---------------------------------------------------------------- history


def test_show_history():
    sample = sample_view()
    plugin.show_history(sample.view)
    assert "No structures have been merged" in bn.reports[-1]["plaintext"]
    choose_node_struct_7_struct_2()
    plugin.merge_structures(sample.view)
    plugin.show_history(sample.view)
    report = bn.reports[-1]
    assert report["title"] == "Struct Merge: Merge history" and report["view"] is sample.view
    assert "struct_7, struct_2" in report["plaintext"] and "not needed" in report["plaintext"]
    assert "Entries stay in the history when a merge is undone" in report["plaintext"]
    sample.view.store_metadata(adapter.HISTORY_KEY, "[")
    plugin.show_history(sample.view)
    assert "The stored merge history is unreadable" in bn.reports[-1]["plaintext"]


# ------------------------------------------------------------- environment


def test_headless_mode_only_logs():
    sample = sample_view()
    bn.set_ui_enabled(False)
    choose_node_struct_7_struct_2()
    plugin.merge_structures(sample.view)
    assert sample.view.get_type_by_name("struct_2") is None
    assert all(box["buttons"] == bn.MessageBoxButtonSet.YesNoButtonSet for box in bn.message_boxes)
    assert bn.logged("info", "Merged struct_7, struct_2 into Node")
    assert "wait" not in bn.main_thread_calls


def test_reports_without_a_view_method_use_the_global_function():
    doc = plugin.Document("Plain")
    plugin._show(doc, object())
    plugin._show(doc)
    assert [r["view"] for r in bn.reports] == [None, None]


def test_non_latin1_names_are_safe_in_dialogs():
    view = new_view()
    add_struct(view, "名前", [(INT32, "x", 0)])
    add_struct(view, "Name", [(INT32, "x", 0)])
    bn.queue_answers("get_large_choice_input", 1, 0)  # the entry shown as "??", then Name
    plugin.compare_structures(view)
    assert calls("get_large_choice_input")[0][2] == ["Name (0x4 bytes, 1 member)", "?? (0x4 bytes, 1 member)"]
    assert bn.reports[-1]["title"] == "Struct Merge: Compare 名前 and Name"


def test_long_labels_are_shortened():
    assert len(plugin._label("x" * 500)) == 200
    assert plugin._label("café") == "café"


def test_job_runs_ui_work_on_the_main_thread():
    sample = sample_view()
    plugin.find_duplicates(sample.view)
    assert "wait" in bn.main_thread_calls


def test_job_on_main_reraises_errors():
    job = plugin._Job(new_view(), "Test", lambda job: None, adapter.session_lock(new_view()))

    def fail():
        raise ValueError("inner")

    with pytest.raises(ValueError, match="inner"):
        job.on_main(fail)
    assert job.on_main(lambda: 5) == 5


def test_job_notify_falls_back_to_the_log(monkeypatch):
    job = plugin._Job(new_view(), "Test", lambda job: None, adapter.session_lock(new_view()))

    def broken(*args, **kwargs):
        raise RuntimeError("no UI")

    monkeypatch.setattr(bn, "show_message_box", broken)
    job.notify("text", error=True)
    assert bn.logged("error", "text")


def test_a_job_cancelled_while_comparing_stops_quietly(monkeypatch):
    sample = sample_view()
    original_step = plugin._Job.step

    def step(self, text):
        original_step(self, text)
        if text == "comparing structures":
            self.cancel()  # the user presses Cancel while the core searches for duplicates

    monkeypatch.setattr(plugin._Job, "step", step)
    plugin.find_duplicates(sample.view)
    assert bn.logged("info", "Find Duplicate Structures: cancelled")
    assert errors() == [] and bn.reports == [] and not adapter.session_lock(sample.view).locked()


def test_structures_are_listed_in_the_background(monkeypatch):
    running = []
    original_run = plugin._Job.run

    def run(self):
        running.append(self.title)
        try:
            original_run(self)
        finally:
            running.pop()

    listed = []
    original_list = adapter.list_structures

    def list_structures(*args, **kwargs):
        listed.append(list(running))
        return original_list(*args, **kwargs)

    monkeypatch.setattr(plugin._Job, "run", run)
    monkeypatch.setattr(adapter, "list_structures", list_structures)
    sample = sample_view()
    view = sample.view
    choose_node_struct_7_struct_2(confirm=NO)
    plugin.merge_structures(view)  # declined: kept as a preview
    bn.queue_answers("get_large_choice_input", 1, 1, 0)
    plugin.preview_merge(view)
    bn.queue_answers("get_large_choice_input", 1, 0)
    plugin.compare_structures(view)
    bn.queue_answers("get_large_choice_input", 2, 0)
    plugin.merge_here_address(view, 0x400010)  # declined by default
    bn.queue_answers("get_large_choice_input", 0)
    plugin.compare_here_address(view, 0x400010)
    boxes_before = len(bn.message_boxes)
    plugin.compare_structures(view)  # the first dialog is closed: nothing is shown
    assert len(bn.message_boxes) == boxes_before
    assert listed == [["Merge Structures"], ["Preview Merge"], ["Compare Structures"], ["Merge Structures"],
                      ["Compare Structures"], ["Compare Structures"]]
    assert errors() == [] and view.get_type_by_name("struct_7") is not None
    titles = [report["title"] for report in bn.reports]
    assert titles.count("Struct Merge: Merge preview: Node") == 2
    assert "Struct Merge: Compare Node and struct_7" in titles
    assert "Struct Merge: Merge preview: struct_2" in titles
    assert any(title.startswith("Struct Merge: Compare struct_2 and ") for title in titles)
    assert [box["text"].split("?")[0] for box in questions()] == ["Merge struct_7, struct_2 into Node",
                                                                   "Merge Node into struct_2"]


def test_reports_are_rendered_in_the_background(monkeypatch):
    def run_commands(view) -> list:
        plugin.find_duplicates(view)
        bn.queue_answers("get_large_choice_input", 1, 1, 0)
        plugin.preview_merge(view)
        choose_node_struct_7_struct_2()
        plugin.merge_structures(view)
        plugin.show_history(view)
        return [(report["title"], report["contents"], report["plaintext"]) for report in bn.reports]

    expected = run_commands(sample_view().view)
    bn.reset()
    plugin._register_settings()
    plugin._PREVIEWS.clear()
    inside: list = []
    on_main_thread: list = []
    original_on_main = plugin._Job.on_main

    def on_main(self, func):
        def marked():
            inside.append(True)
            try:
                return func()
            finally:
                inside.pop()

        return original_on_main(self, marked)

    original_markdown = plugin.Document.markdown
    original_text = plugin.Document.text

    def markdown(self):
        on_main_thread.extend(["markdown"] if inside else [])
        return original_markdown(self)

    def text(self):
        on_main_thread.extend(["text"] if inside else [])
        return original_text(self)

    monkeypatch.setattr(plugin._Job, "on_main", on_main)
    monkeypatch.setattr(plugin.Document, "markdown", markdown)
    monkeypatch.setattr(plugin.Document, "text", text)
    shown = run_commands(sample_view().view)
    assert on_main_thread == []
    assert [title for title, _, _ in shown] == [title for title, _, _ in expected]
    # The same reports; only the history's timestamp may differ between the two runs.
    assert shown[:-1] == expected[:-1] and len(shown) == len(expected) == 5


def test_a_newer_history_is_left_alone(monkeypatch):
    sample = sample_view()
    newer = '{"records":[{"anything":"from a later version"}],"version":4}'
    sample.view.store_metadata(adapter.HISTORY_KEY, newer)
    choose_node_struct_7_struct_2()
    plugin.merge_structures(sample.view)
    assert sample.view.get_type_by_name("struct_2") is None  # the merge itself is done
    assert sample.view.query_metadata(adapter.HISTORY_KEY) == newer
    assert bn.logged("warn", "written by a newer version of Struct Merge; it is left unchanged")
    plugin.show_history(sample.view)
    report = bn.reports[-1]["plaintext"]
    assert "No structures have been merged" in report and "written by a newer version of Struct Merge" in report
    # A corrupt history is still replaced.
    fresh = sample_view()
    fresh.view.store_metadata(adapter.HISTORY_KEY, "not json")
    choose_node_struct_7_struct_2()
    plugin.merge_structures(fresh.view)
    assert len(history(fresh.view)) == 1 and bn.logged("warn", "unreadable and will be replaced")


def test_a_history_of_an_earlier_version_is_kept_on_upgrade():
    sample = sample_view()
    earlier = MergeRecord("Old", ["struct_9"], "prefer_wider", 8, 1, 0, 2, ["struct_9"], "2026-11-29T10:15:00+00:00")
    sample.view.store_metadata(adapter.LEGACY_HISTORY_KEY, dumps_history([earlier]))
    plugin.show_history(sample.view)
    assert "Old" in bn.reports[-1]["plaintext"]  # shown before anything is moved
    choose_node_struct_7_struct_2()
    plugin.merge_structures(sample.view)
    assert sample.view.get_type_by_name("struct_2") is None
    stored = history(sample.view)
    assert stored[0] == earlier and [r.target for r in stored] == ["Old", "Node"]
    assert adapter.LEGACY_HISTORY_KEY not in sample.view.metadata_store
    plugin.show_history(sample.view)
    report = bn.reports[-1]["plaintext"]
    assert "Old" in report and "Node" in report


def test_previews_of_many_files_are_bounded():
    views = [new_view() for _ in range(10)]
    assert len({view.file.session_id for view in views}) == 10
    requests = [plugin._Request(f"T{i}", [f"T{i}", "x"]) for i in range(10)]
    for view, request in zip(views, requests):
        plugin._store_preview(view, request)
    assert len(plugin._PREVIEWS) == plugin._MAX_PREVIEWS == 8
    assert [plugin._has_preview(view) for view in views] == [False, False] + [True] * 8
    assert plugin._take_preview(views[-1]) is requests[-1] and plugin._take_preview(views[0]) is None
    again = plugin._Request("T2b", ["T2b", "y"])
    plugin._store_preview(views[2], again)  # storing again makes it the newest
    plugin._store_preview(views[0], requests[0])
    assert plugin._take_preview(views[2]) is again and not plugin._has_preview(views[3])


def test_labels_drop_bidirectional_and_c1_controls():
    assert plugin._label("a‮b⁦c\x85d\x9b") == "abcd"
    assert plugin._label("café") == "café"


def test_job_reports_structured_errors():
    view = new_view()
    lock = adapter.session_lock(view)
    lock.acquire()
    job = plugin._Job(view, "Test", lambda job: (_ for _ in ()).throw(plugin._UserError("fix this")), lock)
    job.start()
    assert job.error == "fix this" and errors() == ["Fix this."] and not lock.locked()
    assert bn.logged("error", "Test: Fix this.")
    job.release()  # releasing twice is harmless
