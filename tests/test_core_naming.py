from __future__ import annotations

import pytest

from struct_merge.core.limits import MAX_NAME_LENGTH, MAX_TYPE_TEXT_LENGTH
from struct_merge.core.naming import (
    is_auto_member_name,
    is_auto_struct_name,
    looks_like_padding,
    padding_name,
    replace_type_names,
    struct_name_stem,
    unique_name,
)


@pytest.mark.parametrize(
    "name, expected",
    [
        ("field_0", True),
        ("field_1c", True),
        ("FIELD_1C", True),
        ("field_0x10", True),
        ("field3_0x10", True),  # Ghidra
        ("", True),
        ("   ", True),
        (" field_8 ", True),
        ("field_", False),
        ("field_zz", False),
        ("fieldA", False),
        ("count", False),
        ("my_field_8", False),
        ("field_8_count", False),
        ("f" * 100, False),
    ],
)
def test_auto_member_names(name, expected):
    assert is_auto_member_name(name) is expected


@pytest.mark.parametrize(
    "name, expected",
    [
        ("struct_1", True),
        ("struct_0x4010", True),
        ("class_2", True),
        ("union_ff", True),
        ("anonymous", True),
        ("__anon_3", True),
        ("_anonymous_0x10", True),
        ("", True),
        ("Foo", False),
        ("struct_node", False),
        ("_LIST_ENTRY", False),
        ("anonymous_namespace_thing", False),
        ("s" * 100, False),
    ],
)
def test_auto_struct_names(name, expected):
    assert is_auto_struct_name(name) is expected


@pytest.mark.parametrize(
    "name, type_text, expected",
    [
        ("pad", "uint8_t[0x4]", True),
        ("_pad3", "char[3]", True),
        ("__padding", "uint8_t", True),
        ("padding_10", "uint32_t", True),
        ("pad_0x1c", "BYTE [ 4 ]", True),
        ("Padding", "unsigned char[0x2][0x2]", True),
        ("__padding_1c", "uint8_t[0x4]", True),
        ("pad", "struct Gamepad", False),  # real data that happens to be called pad
        ("pad", "void*", False),
        ("padded", "uint8_t", False),
        ("count", "uint8_t[4]", False),
        ("", "uint8_t", False),
        ("pad", "uint8_t" + "[1]" * 100, False),
    ],
)
def test_padding_detection(name, type_text, expected):
    assert looks_like_padding(name, type_text) is expected


def test_padding_name():
    assert padding_name(0x1c) == "__padding_1c"
    assert looks_like_padding(padding_name(0x10), "uint8_t[0x4]")


def test_unique_name():
    used = {"count"}
    assert unique_name("size", used) == "size" and "size" in used
    assert unique_name("count", used, 0x18) == "count_18"
    assert unique_name("count", used, 0x18) == "count_2"
    assert unique_name("count", used, 0x18) == "count_3"
    assert unique_name("count", used) == "count_4"
    assert used >= {"count", "count_18", "count_2", "count_3", "count_4"}


def test_unique_name_respects_the_length_limit():
    long = "n" * MAX_NAME_LENGTH
    used = {long}
    renamed = unique_name(long, used, 0x10)
    assert len(renamed) == MAX_NAME_LENGTH and renamed.endswith("_10")
    again = unique_name(long, used, 0x10)
    assert len(again) == MAX_NAME_LENGTH and again.endswith("_2")


@pytest.mark.parametrize(
    "text, expected",
    [
        ("struct_2*", "Foo*"),
        ("struct struct_2*", "struct Foo*"),
        ("struct_2[0x4]", "Foo[0x4]"),
        ("void (*)(struct_2*, int32_t)", "void (*)(Foo*, int32_t)"),
        ("struct_20*", "struct_20*"),  # longer identifier
        ("my_struct_2*", "my_struct_2*"),
        ("ns::struct_2*", "ns::struct_2*"),  # a different, qualified name
        ("struct_2::inner", "struct_2::inner"),  # a nested name
        ("struct_2<int>", "struct_2<int>"),  # a template
        ("std::vector<struct_2*>", "std::vector<Foo*>"),
        ("struct_2", "Foo"),
        ("struct_2 struct_2", "Foo Foo"),
        ("", ""),
    ],
)
def test_replace_type_names(text, expected):
    assert replace_type_names(text, {"struct_2": "Foo"}) == expected


def test_replace_type_names_prefers_longer_names_and_never_rescans():
    mapping = {"A": "B", "A::C": "X", "B": "A"}
    assert replace_type_names("A::C* A B", mapping) == "X* B A"
    assert replace_type_names("Foo<int>*", {"Foo<int>": "Bar", "Foo": "Nope"}) == "Bar*"
    assert replace_type_names("<lambda_1>*", {"<lambda_1>": "L"}) == "L*"
    assert replace_type_names("unchanged", {}) == "unchanged"
    assert replace_type_names("same", {"same": "same", "": "x"}) == "same"
    assert replace_type_names("名前*", {"名前": "Name"}) == "Name*"
    assert replace_type_names("x名前*", {"名前": "Name"}) == "x名前*"


def test_replace_type_names_caps_the_result():
    text = " ".join(["a"] * 5000)
    result = replace_type_names(text, {"a": "abcdefgh"}, clip=True)  # comparison keys only
    assert len(result) == MAX_TYPE_TEXT_LENGTH and result.endswith("...")


def test_replace_type_names_never_clips_silently():
    from struct_merge.core.errors import ModelError

    text = " ".join(["a"] * 5000)
    with pytest.raises(ModelError, match=f"more than {MAX_TYPE_TEXT_LENGTH}"):
        replace_type_names(text, {"a": "abcdefgh"})
    # Exactly at the limit is fine; one character more is refused.
    fits = "a" + "*" * (MAX_TYPE_TEXT_LENGTH - 2)
    assert replace_type_names(fits, {"a": "ab"}) == "ab" + "*" * (MAX_TYPE_TEXT_LENGTH - 2)
    with pytest.raises(ModelError):
        replace_type_names(fits + "*", {"a": "ab"})


@pytest.mark.parametrize(
    "name, stem",
    [
        ("Point", "point"),
        ("POINT", "point"),
        ("_POINT", "point"),
        ("__point__", "point"),
        ("tagPOINT", "point"),
        ("tag_POINT", "point"),
        ("tagger", "tagger"),  # not a C tag prefix
        ("Point_1", "point"),
        ("Point.2", "point"),
        ("Point$3", "point"),
        ("Point (4)", "point"),
        ("Point (x)", "point (x)"),
        ("Point()", "point()"),
        ("Vec2", "vec2"),  # digits without a separator are part of the name
        ("ns::inner::Point_7", "point"),
        ("_", "_"),
        ("123", "123"),
        ("  Point  ", "point"),
    ],
)
def test_struct_name_stem(name, stem):
    assert struct_name_stem(name) == stem


def test_struct_name_stem_is_bounded():
    long = "A" * (MAX_NAME_LENGTH * 2) + "_1"
    assert struct_name_stem(long) == "a" * MAX_NAME_LENGTH
    assert struct_name_stem("_" * 10000 + "9" * 10000) == "_" * MAX_NAME_LENGTH  # only a copy number: kept as is
