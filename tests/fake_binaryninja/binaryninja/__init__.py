"""A small, inspectable stand-in for the Binary Ninja Python API.

Only the parts Struct Merge uses (plus a few basics such as bytes, segments,
sections, symbols and comments) are modelled. Class, method and parameter names
and enumeration values follow the public Binary Ninja Python API documentation,
so that the plugin code runs unchanged against this stand-in;
``tests/test_api_conformance.py`` checks them against the real sources when an
installation is found. The implementation is written independently: no code
from Binary Ninja's Python API (Copyright Vector 35 Inc., MIT license) is
copied. Everything records what happened so tests can assert on it.
"""

from __future__ import annotations

import contextlib
import copy
import enum
import itertools
import json
import uuid
from dataclasses import dataclass
from typing import Any, Callable, Iterator, Optional

FAKE = True

# --------------------------------------------------------------------- enums


class TypeClass(enum.IntEnum):
    VoidTypeClass = 0
    BoolTypeClass = 1
    IntegerTypeClass = 2
    FloatTypeClass = 3
    StructureTypeClass = 4
    EnumerationTypeClass = 5
    PointerTypeClass = 6
    ArrayTypeClass = 7
    FunctionTypeClass = 8
    VarArgsTypeClass = 9
    ValueTypeClass = 10
    NamedTypeReferenceClass = 11
    WideCharTypeClass = 12
    FragmentTypeClass = 13


class StructureVariant(enum.IntEnum):
    ClassStructureType = 0
    StructStructureType = 1
    UnionStructureType = 2


class NamedTypeReferenceClass(enum.IntEnum):
    UnknownNamedTypeClass = 0
    TypedefNamedTypeClass = 1
    ClassNamedTypeClass = 2
    StructNamedTypeClass = 3
    UnionNamedTypeClass = 4
    EnumNamedTypeClass = 5


class MemberAccess(enum.IntEnum):
    NoAccess = 0
    PrivateAccess = 1
    ProtectedAccess = 2
    PublicAccess = 3


class MemberScope(enum.IntEnum):
    NoScope = 0
    StaticScope = 1
    VirtualScope = 2
    ThunkScope = 3
    FriendScope = 4


class ReferenceType(enum.IntEnum):
    PointerReferenceType = 0
    ReferenceReferenceType = 1
    RValueReferenceType = 2
    NoReference = 3


class SymbolType(enum.IntEnum):
    FunctionSymbol = 0
    ImportAddressSymbol = 1
    ImportedFunctionSymbol = 2
    DataSymbol = 3
    ImportedDataSymbol = 4
    ExternalSymbol = 5
    LibraryFunctionSymbol = 6
    SymbolicFunctionSymbol = 7
    LocalLabelSymbol = 8


class SymbolBinding(enum.IntEnum):
    NoBinding = 0
    LocalBinding = 1
    GlobalBinding = 2
    WeakBinding = 3


class HighlightStandardColor(enum.IntEnum):
    NoHighlightColor = 0
    BlueHighlightColor = 1
    GreenHighlightColor = 2
    CyanHighlightColor = 3
    RedHighlightColor = 4
    MagentaHighlightColor = 5
    YellowHighlightColor = 6
    OrangeHighlightColor = 7
    WhiteHighlightColor = 8
    BlackHighlightColor = 9


class VariableSourceType(enum.IntEnum):
    StackVariableSourceType = 0
    RegisterVariableSourceType = 1
    FlagVariableSourceType = 2
    CompositeReturnValueSourceType = 3
    CompositeParameterSourceType = 4


class SettingsScope(enum.IntFlag):
    SettingsInvalidScope = 0
    SettingsAutoScope = 1
    SettingsDefaultScope = 2
    SettingsUserScope = 4
    SettingsProjectScope = 8
    SettingsResourceScope = 16


class MessageBoxButtonSet(enum.IntEnum):
    OKButtonSet = 0
    YesNoButtonSet = 1
    YesNoCancelButtonSet = 2


class MessageBoxIcon(enum.IntEnum):
    InformationIcon = 0
    QuestionIcon = 1
    WarningIcon = 2
    ErrorIcon = 3


class MessageBoxButtonResult(enum.IntEnum):
    NoButton = 0
    YesButton = 1
    OKButton = 2
    CancelButton = 3


# ---------------------------------------------------------------------- log

log_messages: list[tuple[str, str, str]] = []
"""``(level, logger, text)`` for every message logged."""


def _log(level: str, text: Any, logger: str) -> None:
    log_messages.append((level, str(logger), str(text)))


def log_debug(text: Any, logger: str = "") -> None:
    _log("debug", text, logger)


def log_info(text: Any, logger: str = "") -> None:
    _log("info", text, logger)


def log_warn(text: Any, logger: str = "") -> None:
    _log("warn", text, logger)


def log_error(text: Any, logger: str = "") -> None:
    _log("error", text, logger)


def log_alert(text: Any, logger: str = "") -> None:
    _log("alert", text, logger)


def logged(level: Optional[str] = None, contains: str = "") -> list[str]:
    """Logged texts filtered by level and substring (test helper)."""
    return [text for lvl, _, text in log_messages if (level is None or lvl == level) and contains in text]


# -------------------------------------------------------------- main thread

_ui_enabled = True
main_thread_calls: list[str] = []


def core_ui_enabled() -> bool:
    return _ui_enabled


def set_ui_enabled(value: bool) -> None:
    global _ui_enabled
    _ui_enabled = bool(value)


def execute_on_main_thread(func: Callable[[], Any]) -> None:
    main_thread_calls.append("async")
    func()


def execute_on_main_thread_and_wait(func: Callable[[], Any]) -> None:
    main_thread_calls.append("wait")
    func()


def is_main_thread() -> bool:
    return False


# ------------------------------------------------------------ PluginCommand


class PluginCommand:
    """Records registrations in ``PluginCommand.registered``."""

    registered: list[dict[str, Any]] = []

    @classmethod
    def _record(cls, kind: str, name: str, description: str, action: Any, is_valid: Any) -> None:
        if not isinstance(name, str) or not name:
            raise TypeError("name must be a non-empty str")
        if not isinstance(description, str):
            raise TypeError("description must be a str")
        if not callable(action):
            raise TypeError("action must be callable")
        if is_valid is not None and not callable(is_valid):
            raise TypeError("is_valid must be callable or None")
        cls.registered.append(
            {"kind": kind, "name": name, "description": description, "action": action, "is_valid": is_valid}
        )

    @classmethod
    def register(cls, name: str, description: str, action: Any, is_valid: Any = None) -> None:
        cls._record("global", name, description, action, is_valid)

    @classmethod
    def register_for_address(cls, name: str, description: str, action: Any, is_valid: Any = None) -> None:
        cls._record("address", name, description, action, is_valid)

    @classmethod
    def register_for_function(cls, name: str, description: str, action: Any, is_valid: Any = None) -> None:
        cls._record("function", name, description, action, is_valid)

    @classmethod
    def register_for_high_level_il_instruction(
        cls, name: str, description: str, action: Any, is_valid: Any = None
    ) -> None:
        cls._record("hlil_instruction", name, description, action, is_valid)

    @classmethod
    def names(cls) -> list[str]:
        return [entry["name"] for entry in cls.registered]

    @classmethod
    def find(cls, name: str) -> dict[str, Any]:
        for entry in cls.registered:
            if entry["name"] == name:
                return entry
        raise KeyError(name)

    @classmethod
    def reset(cls) -> None:
        cls.registered.clear()


# ------------------------------------------------------------------ Settings


class Settings:
    """Dict-backed settings shared by every instance (like the default schema)."""

    groups: dict[str, str] = {}
    schema: dict[str, dict[str, Any]] = {}
    values: dict[str, Any] = {}
    _types = {"array", "boolean", "number", "string", "object"}

    def __init__(self, instance_id: Optional[str] = None, handle: Any = None) -> None:
        self.instance_id = instance_id or "default"

    def register_group(self, group: str, title: str) -> bool:
        if not isinstance(group, str) or not group or not isinstance(title, str):
            return False
        Settings.groups[group] = title
        return True

    def register_setting(self, key: str, properties: str) -> bool:
        if not isinstance(key, str) or "." not in key or key in Settings.schema:
            return False
        if key.split(".", 1)[0] not in Settings.groups:
            return False
        try:
            parsed = json.loads(properties)
        except (TypeError, ValueError):
            return False
        if not isinstance(parsed, dict):
            return False
        if not all(isinstance(parsed.get(name), str) for name in ("title", "type", "description")):
            return False
        if parsed["type"] not in self._types:
            return False
        if "enum" in parsed:
            choices = parsed["enum"]
            if not isinstance(choices, list) or parsed.get("default") not in choices:
                return False
            descriptions = parsed.get("enumDescriptions")
            if descriptions is not None and len(descriptions) != len(choices):
                return False
        Settings.schema[key] = parsed
        return True

    def contains(self, key: str) -> bool:
        return key in Settings.schema

    def _get(self, key: str, fallback: Any) -> Any:
        if key in Settings.values:
            return Settings.values[key]
        if key in Settings.schema:
            return Settings.schema[key].get("default", fallback)
        return fallback

    def get_bool(self, key: str, resource: Any = None) -> bool:
        return bool(self._get(key, False))

    def get_string(self, key: str, resource: Any = None) -> str:
        return str(self._get(key, ""))

    def get_integer(self, key: str, resource: Any = None) -> int:
        return int(self._get(key, 0))

    def set_bool(
        self, key: str, value: bool, resource: Any = None, scope: Any = SettingsScope.SettingsAutoScope
    ) -> bool:
        if key not in Settings.schema:
            return False
        Settings.values[key] = bool(value)
        return True

    def set_string(
        self, key: str, value: str, resource: Any = None, scope: Any = SettingsScope.SettingsAutoScope
    ) -> bool:
        if key not in Settings.schema:
            return False
        Settings.values[key] = str(value)
        return True

    @classmethod
    def reset(cls) -> None:
        cls.groups.clear()
        cls.schema.clear()
        cls.values.clear()


# ----------------------------------------------------------- background tasks


class BackgroundTask:
    def __init__(self, initial_progress_text: str = "", can_cancel: bool = False, handle: Any = None) -> None:
        self._progress = initial_progress_text
        self.progress_history = [initial_progress_text]
        self._can_cancel = can_cancel
        self._cancelled = False
        self._finished = False

    @property
    def progress(self) -> str:
        return self._progress

    @progress.setter
    def progress(self, value: str) -> None:
        self._progress = str(value)
        self.progress_history.append(self._progress)
        limit = BackgroundTaskThread.cancel_after_updates
        if limit is not None and len(self.progress_history) - 1 >= limit:
            self._cancelled = True

    @property
    def can_cancel(self) -> bool:
        return self._can_cancel

    @property
    def cancelled(self) -> bool:
        return self._cancelled

    @cancelled.setter
    def cancelled(self, value: bool) -> None:
        if value:
            self._cancelled = True

    @property
    def finished(self) -> bool:
        return self._finished

    def cancel(self) -> None:
        self._cancelled = True

    def finish(self) -> None:
        self._finished = True


class BackgroundTaskThread(BackgroundTask):
    """``start()`` runs ``run()`` synchronously so tests stay deterministic."""

    started: list["BackgroundTaskThread"] = []
    cancel_after_updates: Optional[int] = None
    """Test hook: mark tasks cancelled after this many progress updates."""

    def __init__(self, initial_progress_text: str = "", can_cancel: bool = False) -> None:
        BackgroundTask.__init__(self, initial_progress_text, can_cancel)

    def run(self) -> None:
        pass

    def start(self) -> None:
        BackgroundTaskThread.started.append(self)
        try:
            self.run()
        finally:
            self.finish()

    def join(self, timeout: Optional[float] = None) -> None:
        pass


# --------------------------------------------------------------- interaction

_answers: dict[str, list[Any]] = {}
interaction_calls: list[tuple[str, tuple]] = []
reports: list[dict[str, Any]] = []
message_boxes: list[dict[str, Any]] = []


def queue_answers(function_name: str, *values: Any) -> None:
    """Script the next return values of an interaction function."""
    _answers.setdefault(function_name, []).extend(values)


def _answer(function_name: str, default: Any = None) -> Any:
    queue = _answers.get(function_name)
    if queue:
        return queue.pop(0)
    return default


def get_text_line_input(prompt: str, title: str) -> Optional[bytes]:
    interaction_calls.append(("get_text_line_input", (prompt, title)))
    value = _answer("get_text_line_input")
    if isinstance(value, str):
        return value.encode("utf-8")  # the real API returns bytes
    return value


def get_choice_input(prompt: str, title: str, choices: list) -> Optional[int]:
    for choice in choices:
        str(choice).encode("charmap")  # the real API does this and raises the same way
    interaction_calls.append(("get_choice_input", (prompt, title, list(choices))))
    return _answer("get_choice_input")


def get_large_choice_input(prompt: str, title: str, choices: list) -> Optional[int]:
    for choice in choices:
        str(choice).encode("charmap")
    interaction_calls.append(("get_large_choice_input", (prompt, title, list(choices))))
    return _answer("get_large_choice_input")


def show_message_box(
    title: str,
    text: str,
    buttons: MessageBoxButtonSet = MessageBoxButtonSet.OKButtonSet,
    icon: MessageBoxIcon = MessageBoxIcon.InformationIcon,
) -> MessageBoxButtonResult:
    message_boxes.append({"title": title, "text": text, "buttons": buttons, "icon": icon})
    default = MessageBoxButtonResult.OKButton if buttons == MessageBoxButtonSet.OKButtonSet else MessageBoxButtonResult.NoButton
    return _answer("show_message_box", default)


def show_markdown_report(title: str, contents: str, plaintext: str = "") -> None:
    reports.append({"kind": "markdown", "title": title, "contents": contents, "plaintext": plaintext, "view": None})


class LabelField:
    """Mirror of ``binaryninja.interaction.LabelField``."""

    def __init__(self, text: str) -> None:
        self.text = text


class ChoiceField:
    """Mirror of ``binaryninja.interaction.ChoiceField``; ``result`` is the chosen index."""

    def __init__(self, prompt: str, choices: list, default: Optional[int] = None) -> None:
        self.prompt = prompt
        self.choices = choices
        self.default = default
        self.result: Optional[int] = None


def get_form_input(fields: list, title: str) -> bool:
    """Scripted with ``queue_answers("get_form_input", [index, ...] | False)``.

    A list answers the ChoiceFields in order (``None`` keeps the default); False
    (or no queued answer) cancels the form, like the real dialog.
    """
    for item in fields:
        if isinstance(item, ChoiceField):
            str(item.prompt).encode("charmap")
            for choice in item.choices:
                str(choice).encode("charmap")
        elif isinstance(item, LabelField):
            str(item.text).encode("charmap")
    interaction_calls.append(("get_form_input", (list(fields), title)))
    answer = _answer("get_form_input", False)
    if answer is False or answer is None:
        return False
    choices = [item for item in fields if isinstance(item, ChoiceField)]
    for item, value in zip(choices, list(answer) + [None] * len(choices)):
        item.result = item.default if value is None else value
    return True


def show_plain_text_report(title: str, contents: str) -> None:
    reports.append({"kind": "text", "title": title, "contents": contents, "plaintext": contents})


# ---------------------------------------------------------------------- names


def _name_part(part: Any) -> str:
    return str(part, "utf-8") if isinstance(part, bytes) else str(part)


def _name_parts(name: Any) -> list[str]:
    """The components of a name given as text, bytes, a sequence of components or a QualifiedName."""
    if isinstance(name, QualifiedName):
        return list(name.name)
    if isinstance(name, (list, tuple)):
        return [_name_part(part) for part in name]
    return [_name_part(name)] if isinstance(name, (str, bytes)) else []


class QualifiedName:
    """Stand-in for ``binaryninja.types.QualifiedName``: name components shown joined by ``join``."""

    def __init__(self, name: Any = None, join: str = "::") -> None:
        self._parts: list[str] = _name_parts(name)
        self._separator = join

    @property
    def name(self) -> list[str]:
        return self._parts

    @property
    def join(self) -> str:
        return self._separator

    def __str__(self) -> str:
        return self._separator.join(self._parts)

    def __repr__(self) -> str:
        return repr(str(self))

    def __len__(self) -> int:
        return len(self._parts)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, QualifiedName):
            return (self._parts, self._separator) == (other.name, other.join)
        if isinstance(other, list):
            return other == self._parts
        if isinstance(other, str):
            return other == str(self)
        return NotImplemented

    def __hash__(self) -> int:
        return hash(str(self))

    def __iter__(self) -> Iterator[str]:
        return iter(self._parts)


def _qname(name: Any) -> QualifiedName:
    return name if isinstance(name, QualifiedName) else QualifiedName(name)


def _key(name: Any) -> tuple:
    return tuple(_qname(name).name)


# ---------------------------------------------------------------------- types


class Type:
    """Immutable fake type. Equality is structural and ignores registration."""

    type_class = TypeClass.VoidTypeClass

    def __init__(self, width: int = 0, alignment: int = 1, confidence: int = 255, platform: Any = None) -> None:
        self._width = width
        self._alignment = alignment
        self._confidence = confidence
        self._platform = platform
        self._registered: Optional[tuple] = None  # (QualifiedName, type_id)

    # -- properties --------------------------------------------------------------

    @property
    def width(self) -> int:
        return self._width

    @property
    def alignment(self) -> int:
        return self._alignment

    @property
    def confidence(self) -> int:
        return self._confidence

    @property
    def platform(self) -> Any:
        return self._platform

    @property
    def registered_name(self) -> Optional["NamedTypeReferenceType"]:
        if self._registered is None:
            return None
        name, type_id = self._registered
        return NamedTypeReferenceType(_ntr_class_for(self), type_id, name, self.width, self.alignment)

    @property
    def children(self) -> list:
        return []

    def __len__(self) -> int:
        return self.width

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Type):
            return NotImplemented
        return type(self) is type(other) and self._identity() == other._identity()

    def __ne__(self, other: object) -> bool:
        result = self.__eq__(other)
        return result if result is NotImplemented else not result

    def __hash__(self) -> int:
        return hash((type(self).__name__, self._identity()))

    def __repr__(self) -> str:
        return f"<type: immutable:{self.type_class.name} '{self}'>"

    def __str__(self) -> str:
        return self.get_string()

    def get_string(self, escaping: Any = None) -> str:
        return self._text()

    # -- to be specialised -------------------------------------------------------

    def _identity(self) -> tuple:
        return (self.width,)

    def _text(self) -> str:
        return "void"

    def _replace(self, func: Callable[["NamedTypeReferenceType"], Optional["NamedTypeReferenceType"]]) -> "Type":
        return self

    # -- API ---------------------------------------------------------------------

    def _register(self, name: QualifiedName, type_id: str) -> "Type":
        clone = copy.copy(self)
        clone._registered = (name, type_id)
        return clone

    def immutable_copy(self) -> "Type":
        return self

    def mutable_copy(self) -> Any:
        return self

    def with_replaced_named_type_reference(self, from_ref: "NamedTypeReferenceType", to_ref: "NamedTypeReferenceType") -> "Type":
        if not isinstance(from_ref, NamedTypeReferenceType):
            raise ValueError("the reference to replace is not a named type reference")
        if not isinstance(to_ref, NamedTypeReferenceType):
            raise ValueError("the replacement is not a named type reference")

        def replace(ntr: NamedTypeReferenceType) -> Optional[NamedTypeReferenceType]:
            if ntr.type_id == from_ref.type_id and ntr.name == from_ref.name:
                return to_ref
            return None

        result = self._replace(replace)
        if result is self:
            # The real API always returns a new, unregistered object.
            result = copy.copy(self)
        result._registered = None
        return result

    # -- constructors (static, like the real API) -----------------------------------

    @staticmethod
    def void() -> "VoidType":
        return VoidType()

    @staticmethod
    def bool() -> "BoolType":
        return BoolType()

    @staticmethod
    def char(alternate_name: str = "") -> "IntegerType":
        return IntegerType(1, True, alternate_name or "char")

    @staticmethod
    def int(width: int, sign: Any = True, alternate_name: str = "") -> "IntegerType":
        return IntegerType(width, bool(sign), alternate_name)

    @staticmethod
    def float(width: int, alternate_name: str = "") -> "FloatType":
        return FloatType(width, alternate_name)

    @staticmethod
    def pointer(
        arch: Any,
        type: "Type",
        const: Any = False,
        volatile: Any = False,
        ref_type: Any = ReferenceType.PointerReferenceType,
        width: Optional[int] = None,
    ) -> "PointerType":
        if arch is None and width is None:
            raise ValueError("a pointer needs an architecture or an explicit width")
        return PointerType(type, width if width is not None else arch.address_size, bool(const))

    @staticmethod
    def pointer_of_width(
        width: int, type: "Type", const: Any = False, volatile: Any = False, ref_type: Any = ReferenceType.PointerReferenceType
    ) -> "PointerType":
        return PointerType(type, width, bool(const))

    @staticmethod
    def array(type: "Type", count: int) -> "ArrayType":
        return ArrayType(type, count)

    @staticmethod
    def function(
        ret: Optional["Type"] = None,
        params: Any = None,
        calling_convention: Any = None,
        variable_arguments: Any = False,
        stack_adjust: Any = None,
    ) -> "FunctionType":
        parameters = []
        for item in params or []:
            if isinstance(item, FunctionParameter):
                parameters.append(item)
            elif isinstance(item, tuple):
                name, ptype = item
                parameters.append(FunctionParameter(ptype, name))
            else:
                parameters.append(FunctionParameter(item, ""))
        return FunctionType(ret if ret is not None else VoidType(), parameters)

    @staticmethod
    def structure(
        members: Any = None, packed: bool = False, type: StructureVariant = StructureVariant.StructStructureType
    ) -> "StructureType":
        return StructureBuilder.create(members, type=type, packed=packed).immutable_copy()

    @staticmethod
    def union(members: Any = None, packed: bool = False) -> "StructureType":
        return StructureBuilder.create(members, type=StructureVariant.UnionStructureType, packed=packed).immutable_copy()

    @staticmethod
    def named_type_reference(
        type_class: NamedTypeReferenceClass,
        name: Any,
        type_id: Optional[str] = None,
        alignment: int = 1,
        width: int = 0,
        const: Any = False,
        volatile: Any = False,
    ) -> "NamedTypeReferenceType":
        return NamedTypeReferenceType(type_class, type_id or str(uuid.uuid4()), _qname(name), width, alignment)

    @staticmethod
    def named_type_from_type(name: Any, type: "Type") -> "NamedTypeReferenceType":
        return NamedTypeReferenceType(
            NamedTypeReferenceClass.TypedefNamedTypeClass, str(uuid.uuid4()), _qname(name), type.width, type.alignment
        )

    @staticmethod
    def named_type_from_registered_type(view: "FakeBinaryView", name: Any) -> "NamedTypeReferenceType":
        return view._reference_to(name)


class VoidType(Type):
    type_class = TypeClass.VoidTypeClass


class BoolType(Type):
    type_class = TypeClass.BoolTypeClass

    def __init__(self) -> None:
        super().__init__(1, 1)

    def _text(self) -> str:
        return "bool"


class IntegerType(Type):
    type_class = TypeClass.IntegerTypeClass

    def __init__(self, width: int, signed: bool = True, altname: str = "") -> None:
        super().__init__(width, min(max(width, 1), 8))
        self._signed = signed
        self._altname = altname

    @property
    def signed(self) -> bool:
        return self._signed

    def _identity(self) -> tuple:
        return (self.width, self._signed, self._altname)

    def _text(self) -> str:
        if self._altname:
            return self._altname
        return f"{'' if self._signed else 'u'}int{self.width * 8}_t"


class FloatType(Type):
    type_class = TypeClass.FloatTypeClass

    def __init__(self, width: int, altname: str = "") -> None:
        super().__init__(width, min(max(width, 1), 8))
        self._altname = altname

    def _identity(self) -> tuple:
        return (self.width, self._altname)

    def _text(self) -> str:
        return self._altname or {4: "float", 8: "double", 10: "long double"}.get(self.width, f"float{self.width * 8}")


class PointerType(Type):
    type_class = TypeClass.PointerTypeClass

    def __init__(self, target: Type, width: int = 8, const: bool = False) -> None:
        super().__init__(width, width)
        self._target = target
        self._const = const

    @property
    def target(self) -> Type:
        return self._target

    @property
    def children(self) -> list:
        return [self._target]

    def _identity(self) -> tuple:
        return (self.width, self._const, self._target)

    def _text(self) -> str:
        if isinstance(self._target, FunctionType):
            return self._target._pointer_text()
        return f"{self._target.get_string()}{' const' if self._const else ''}*"

    def _replace(self, func: Callable) -> Type:
        target = self._target._replace(func)
        if target is self._target:
            return self
        return PointerType(target, self.width, self._const)


class ArrayType(Type):
    type_class = TypeClass.ArrayTypeClass

    def __init__(self, element: Type, count: int) -> None:
        super().__init__(element.width * count, element.alignment)
        self._element = element
        self._count = count

    @property
    def element_type(self) -> Type:
        return self._element

    @property
    def count(self) -> int:
        return self._count

    @property
    def children(self) -> list:
        return [self._element]

    def _identity(self) -> tuple:
        return (self._count, self._element)

    def _text(self) -> str:
        return f"{self._element.get_string()}[{self._count:#x}]"

    def _replace(self, func: Callable) -> Type:
        element = self._element._replace(func)
        if element is self._element:
            return self
        return ArrayType(element, self._count)


class FunctionParameter:
    """Mirror of ``binaryninja.types.FunctionParameter``."""

    def __init__(self, type: Type, name: str = "", location: Any = None, source: Any = None) -> None:
        self.type = type
        self.name = name
        self.location = location
        self.source = source

    def __repr__(self) -> str:
        return f"<param {self.type} {self.name}>"


class FunctionType(Type):
    type_class = TypeClass.FunctionTypeClass

    def __init__(self, ret: Type, params: list) -> None:
        super().__init__(0, 1)
        self._ret = ret
        self._params = list(params)

    @property
    def return_value(self) -> Type:
        return self._ret

    @property
    def parameters(self) -> list:
        return [FunctionParameter(p.type, p.name, p.location, p.source) for p in self._params]

    @property
    def children(self) -> list:
        return [self._ret] + [p.type for p in self._params]

    def _identity(self) -> tuple:
        return (self._ret, tuple((p.type, p.name) for p in self._params))

    def _param_text(self) -> str:
        return ", ".join(f"{p.type.get_string()} {p.name}".strip() for p in self._params)

    def _text(self) -> str:
        return f"{self._ret.get_string()}({self._param_text()})"

    def _pointer_text(self) -> str:
        return f"{self._ret.get_string()} (*)({self._param_text()})"

    def _replace(self, func: Callable) -> Type:
        ret = self._ret._replace(func)
        params = [FunctionParameter(p.type._replace(func), p.name, p.location, p.source) for p in self._params]
        if ret is self._ret and all(new.type is old.type for new, old in zip(params, self._params)):
            return self
        return FunctionType(ret, params)


@dataclass
class StructureMember:
    """Mirror of ``binaryninja.types.StructureMember``."""

    type: Type
    name: str
    offset: int
    access: MemberAccess = MemberAccess.NoAccess
    scope: MemberScope = MemberScope.NoScope
    bit_position: int = 0
    bit_width: int = 0

    @property
    def bit_offset(self) -> int:
        return self.offset * 8 + self.bit_position

    def __len__(self) -> int:
        return len(self.type)


@dataclass
class BaseStructure:
    """Mirror of ``binaryninja.types.BaseStructure``."""

    type: Any
    offset: int
    width: int = 0


def _copy_member(member: StructureMember, type: Optional[Type] = None) -> StructureMember:
    return StructureMember(
        member.type if type is None else type,
        member.name,
        member.offset,
        member.access,
        member.scope,
        member.bit_position,
        member.bit_width,
    )


class StructureType(Type):
    type_class = TypeClass.StructureTypeClass

    def __init__(
        self,
        members: list,
        width: int,
        variant: StructureVariant = StructureVariant.StructStructureType,
        packed: bool = False,
        alignment: int = 1,
        base_structures: Optional[list] = None,
    ) -> None:
        super().__init__(width, alignment)
        self._members = [_copy_member(m) for m in members]
        self._variant = variant
        self._packed = packed
        self._bases = list(base_structures or [])

    @property
    def members(self) -> list:
        return [_copy_member(m) for m in self._members]

    @property
    def type(self) -> StructureVariant:
        return self._variant

    @property
    def packed(self) -> bool:
        return self._packed

    @property
    def base_structures(self) -> list:
        return list(self._bases)

    @property
    def pointer_offset(self) -> int:
        return 0

    @property
    def children(self) -> list:
        return [m.type for m in self._members]

    def __getitem__(self, name: str) -> StructureMember:
        for member in self._members:
            if member.name == name:
                return _copy_member(member)
        raise ValueError(f"the structure has no member named {name!r}")

    def _identity(self) -> tuple:
        return (
            self.width,
            self._variant,
            self._packed,
            self.alignment,
            tuple((b.type, b.offset, b.width) for b in self._bases),
            tuple((m.type, m.name, m.offset, m.access, m.scope, m.bit_position, m.bit_width) for m in self._members),
        )

    def _text(self) -> str:
        if self._registered is not None:
            keyword = {StructureVariant.UnionStructureType: "union", StructureVariant.ClassStructureType: "class"}.get(
                self._variant, "struct"
            )
            return f"{keyword} {self._registered[0]}"
        keyword = "union" if self._variant == StructureVariant.UnionStructureType else "struct"
        body = " ".join(f"{m.type.get_string()} {m.name};" for m in self._members)
        return f"{keyword} {{ {body} }}"

    def _replace(self, func: Callable) -> Type:
        members = [_copy_member(m, m.type._replace(func)) for m in self._members]
        if all(new.type is old.type for new, old in zip(members, self._members)):
            return self
        return StructureType(members, self.width, self._variant, self._packed, self.alignment, self._bases)

    def mutable_copy(self) -> "StructureBuilder":
        builder = StructureBuilder(self._members, self._variant, self._packed, self.width, self.alignment)
        builder.base_structures = self._bases
        return builder

    def with_replaced_named_type_reference(self, from_ref: "NamedTypeReferenceType", to_ref: "NamedTypeReferenceType") -> "StructureType":
        result = Type.with_replaced_named_type_reference(self, from_ref, to_ref)
        assert isinstance(result, StructureType)
        return result


class EnumerationType(Type):
    type_class = TypeClass.EnumerationTypeClass

    def __init__(self, members: list, width: int = 4) -> None:
        super().__init__(width, width)
        self._members = list(members)

    @property
    def members(self) -> list:
        return list(self._members)

    def _identity(self) -> tuple:
        return (self.width, tuple(self._members))

    def _text(self) -> str:
        if self._registered is not None:
            return f"enum {self._registered[0]}"
        return "enum { ... }"


class NamedTypeReferenceType(Type):
    type_class = TypeClass.NamedTypeReferenceClass

    def __init__(
        self,
        named_type_class: NamedTypeReferenceClass,
        type_id: str,
        name: Any,
        width: int = 0,
        alignment: int = 0,
    ) -> None:
        super().__init__(width, alignment)
        self._class = NamedTypeReferenceClass(named_type_class)
        self._type_id = type_id or ""
        self._name = _qname(name)

    @classmethod
    def create(
        cls,
        named_type_class: NamedTypeReferenceClass,
        guid: Optional[str],
        name: Any,
        alignment: int = 0,
        width: int = 0,
        platform: Any = None,
        confidence: int = 255,
        const: Any = False,
        volatile: Any = False,
    ) -> "NamedTypeReferenceType":
        return cls(named_type_class, guid or str(uuid.uuid4()), name, width, alignment)

    @property
    def named_type_class(self) -> NamedTypeReferenceClass:
        return self._class

    @property
    def type_id(self) -> str:
        return self._type_id

    @property
    def name(self) -> QualifiedName:
        return QualifiedName(self._name)

    def target(self, bv: "FakeBinaryView") -> Optional[Type]:
        seen: set = set()
        current: Optional[Type] = bv.get_type_by_id(self._type_id)
        while isinstance(current, NamedTypeReferenceType):
            if current.type_id in seen:
                raise TypeError("the named type reference leads back to itself")
            seen.add(current.type_id)
            current = bv.get_type_by_id(current.type_id)
        return current

    def _identity(self) -> tuple:
        return (self._class, self._type_id, tuple(self._name.name))

    def _text(self) -> str:
        keyword = {
            NamedTypeReferenceClass.StructNamedTypeClass: "struct ",
            NamedTypeReferenceClass.UnionNamedTypeClass: "union ",
            NamedTypeReferenceClass.ClassNamedTypeClass: "class ",
            NamedTypeReferenceClass.EnumNamedTypeClass: "enum ",
        }.get(self._class, "")
        return f"{keyword}{self._name}"

    def _replace(self, func: Callable) -> Type:
        replacement = func(self)
        return self if replacement is None else replacement


def _ntr_class_for(type: Type) -> NamedTypeReferenceClass:
    if isinstance(type, StructureType):
        return {
            StructureVariant.UnionStructureType: NamedTypeReferenceClass.UnionNamedTypeClass,
            StructureVariant.ClassStructureType: NamedTypeReferenceClass.ClassNamedTypeClass,
        }.get(type.type, NamedTypeReferenceClass.StructNamedTypeClass)
    if isinstance(type, EnumerationType):
        return NamedTypeReferenceClass.EnumNamedTypeClass
    return NamedTypeReferenceClass.TypedefNamedTypeClass


def _align(value: int, alignment: int) -> int:
    if alignment <= 1:
        return value
    return (value + alignment - 1) // alignment * alignment


class StructureBuilder:
    """Mutable structure, mirroring ``binaryninja.types.StructureBuilder``."""

    type_class = TypeClass.StructureTypeClass

    def __init__(
        self,
        members: Any = None,
        variant: StructureVariant = StructureVariant.StructStructureType,
        packed: bool = False,
        width: Optional[int] = None,
        alignment: int = 1,
    ) -> None:
        self._members: list[StructureMember] = []
        self._variant = variant
        self._packed = packed
        self._width = 0
        self._alignment = alignment
        self._bases: list = []
        self._add_members(members)
        if width is not None:
            self._width = width

    @property
    def base_structures(self) -> list:
        return list(self._bases)

    @base_structures.setter
    def base_structures(self, value: list) -> None:
        self._bases = list(value)

    @classmethod
    def create(
        cls,
        members: Any = None,
        type: StructureVariant = StructureVariant.StructStructureType,
        packed: bool = False,
        width: Optional[int] = None,
        platform: Any = None,
        confidence: int = 255,
    ) -> "StructureBuilder":
        return cls(members, type, packed, width)

    def _add_members(self, members: Any) -> None:
        for member in members or []:
            if isinstance(member, tuple):
                member_type, name = member
                self.append(member_type, name)
            elif isinstance(member, StructureMember):
                self._insert(member.type, member.name, member.offset, False, member.access, member.scope,
                             member.bit_position, member.bit_width)
            elif isinstance(member, (Type, StructureBuilder)):
                self.append(member, "")
            else:
                raise ValueError(f"{member!r} cannot be added as a structure member")

    def _insert(
        self, type: Any, name: str, offset: int, overwrite: bool, access: Any, scope: Any, bit_position: int, bit_width: int
    ) -> None:
        member_type = type.immutable_copy()
        if not isinstance(member_type, Type):
            raise TypeError("member type must be a Type")
        end = offset + member_type.width
        if overwrite:
            self._members = [
                m for m in self._members if not (m.offset < end and offset < m.offset + m.type.width)
            ]
        self._members.append(StructureMember(member_type, name, offset, access, scope, bit_position, bit_width))
        self._members.sort(key=lambda m: m.offset)
        if self._variant == StructureVariant.UnionStructureType:
            self._width = max(self._width, member_type.width)
        else:
            self._width = max(self._width, end)

    @property
    def members(self) -> list:
        return [_copy_member(m) for m in self._members]

    @members.setter
    def members(self, members: Any) -> None:
        self._members = []
        self._width = 0
        self._add_members(members)

    @property
    def width(self) -> int:
        return self._width

    @width.setter
    def width(self, value: int) -> None:
        self._width = value

    @property
    def type(self) -> StructureVariant:
        return self._variant

    @type.setter
    def type(self, value: StructureVariant) -> None:
        self._variant = value

    @property
    def packed(self) -> bool:
        return self._packed

    @packed.setter
    def packed(self, value: bool) -> None:
        self._packed = value

    @property
    def alignment(self) -> int:
        return self._alignment

    @alignment.setter
    def alignment(self, value: int) -> None:
        self._alignment = value

    @property
    def union(self) -> bool:
        return self._variant == StructureVariant.UnionStructureType

    def __len__(self) -> int:
        return self._width

    def append(self, type: Any, name: str = "", access: Any = MemberAccess.NoAccess, scope: Any = MemberScope.NoScope) -> "StructureBuilder":
        member_type = type.immutable_copy()
        if self._variant == StructureVariant.UnionStructureType:
            offset = 0
        elif self._packed:
            offset = self._width
        else:
            offset = _align(self._width, max(member_type.alignment, 1))
        self._insert(member_type, name, offset, False, access, scope, 0, 0)
        return self

    def insert(
        self, offset: int, type: Any, name: str = "", overwrite_existing: bool = True,
        access: Any = MemberAccess.NoAccess, scope: Any = MemberScope.NoScope, bit_position: int = 0, bit_width: int = 0,
    ) -> None:
        self._insert(type, name, offset, overwrite_existing, access, scope, bit_position, bit_width)

    def add_member_at_offset(
        self, name: str, type: Any, offset: int, overwrite_existing: bool = True,
        access: Any = MemberAccess.NoAccess, scope: Any = MemberScope.NoScope, bit_position: int = 0, bit_width: int = 0,
    ) -> "StructureBuilder":
        self._insert(type, name, offset, overwrite_existing, access, scope, bit_position, bit_width)
        return self

    def remove(self, index: int) -> None:
        del self._members[index]

    def replace(self, index: int, type: Any, name: str = "", overwrite_existing: bool = True) -> None:
        old = self._members[index]
        self._members[index] = StructureMember(type.immutable_copy(), name, old.offset, old.access, old.scope)

    def immutable_copy(self) -> StructureType:
        return StructureType(self._members, self._width, self._variant, self._packed, self._alignment, self._bases)

    def mutable_copy(self) -> "StructureBuilder":
        return self


# -------------------------------------------------------------------- symbols


class Symbol:
    """Mirror of ``binaryninja.types.Symbol``."""

    def __init__(
        self,
        sym_type: Any,
        addr: int,
        short_name: str,
        full_name: Optional[str] = None,
        raw_name: Optional[str] = None,
        binding: Any = None,
        namespace: Any = None,
        ordinal: int = 0,
    ) -> None:
        self.type = SymbolType(sym_type)
        self.address = addr
        self.short_name = short_name
        self.full_name = full_name or short_name
        self.raw_name = raw_name or short_name
        self.binding = binding if binding is not None else SymbolBinding.NoBinding
        self.namespace = namespace
        self.ordinal = ordinal

    @property
    def name(self) -> str:
        return self.full_name

    def __repr__(self) -> str:
        return f"<{self.type.name}: \"{self.full_name}\" @ {self.address:#x}>"


# ------------------------------------------------------------------ functions


@dataclass
class ReferenceSource:
    """Mirror of ``binaryninja.binaryview.ReferenceSource``."""

    function: Any
    arch: Any
    address: int


class FakeHighLevelILInstruction:
    """The parts of ``HighLevelILInstruction`` that context commands look at."""

    def __init__(self, function: "FakeFunction", address: int, expr_type: Optional["Type"] = None,
                 variables: Optional[list] = None) -> None:
        self.function = function
        self.address = address
        self.expr_type = expr_type
        self.vars = list(variables or [])


class FakeVariable:
    """Mirror of ``binaryninja.variable.Variable`` (name and type live in the function)."""

    def __init__(self, function: "FakeFunction", identifier: int, source_type: VariableSourceType = VariableSourceType.StackVariableSourceType, index: int = 0, storage: int = 0) -> None:
        self._function = function
        self._identifier = identifier
        self._source_type = source_type
        self.index = index
        self.storage = storage

    @property
    def identifier(self) -> int:
        return self._identifier

    @property
    def source_type(self) -> VariableSourceType:
        return self._source_type

    @property
    def function(self) -> "FakeFunction":
        return self._function

    @property
    def name(self) -> str:
        return self._function._var_names[self._identifier]

    @property
    def type(self) -> Optional[Type]:
        return self._function._var_types.get(self._identifier)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, FakeVariable):
            return NotImplemented
        return self._function is other._function and self._identifier == other._identifier

    def __hash__(self) -> int:
        return hash((id(self._function), self._identifier))

    def __repr__(self) -> str:
        return f"<var {self.type} {self.name}>"


class FakeParameterVariables:
    """Mirror of ``binaryninja.variable.ParameterVariables``."""

    def __init__(self, var_list: list, confidence: int = 255, func: Any = None) -> None:
        self._vars = list(var_list)
        self._func = func

    def __iter__(self) -> Iterator[FakeVariable]:
        return iter(self._vars)

    def __len__(self) -> int:
        return len(self._vars)

    def __getitem__(self, idx: int) -> FakeVariable:
        return self._vars[idx]

    @property
    def vars(self) -> list:
        return self._vars


class FakeFunction:
    """Mirror of ``binaryninja.function.Function`` for types and variables."""

    def __init__(self, view: "FakeBinaryView", start: int, name: str, type: FunctionType) -> None:
        self._view = view
        self._start = start
        self._name = name
        self._type = type
        self._var_names: dict[int, str] = {}
        self._var_types: dict[int, Optional[Type]] = {}
        self._var_order: list[int] = []
        self._params: list[int] = []
        self.user_type_calls: list[FunctionType] = []
        self.create_user_var_calls: list[tuple] = []
        self._var_storage: dict[int, tuple] = {}
        self._call_sites: list[int] = []
        self._call_adjustments: dict[int, Type] = {}
        for index, param in enumerate(type.parameters):
            self._params.append(self._new_var(param.name or f"arg{index + 1}", param.type, 0x1000 + index))

    def _new_var(self, name: str, type: Optional[Type], identifier: Optional[int] = None) -> int:
        if identifier is None:
            identifier = 0x10000 + len(self._var_order)
        self._var_names[identifier] = name
        self._var_types[identifier] = type
        self._var_order.append(identifier)
        return identifier

    def add_variable(self, name: str, type: Optional[Type], storage: Optional[int] = None) -> FakeVariable:
        """Test helper: create a local variable (a stack variable at ``storage`` when given)."""
        identifier = self._new_var(name, type)
        if storage is not None:
            self._var_storage[identifier] = (VariableSourceType.StackVariableSourceType, storage)
        return self._var(identifier)

    def add_call_site(self, address: int, adjustment: Optional[Type] = None) -> None:
        """Test helper: a call instruction, optionally with a user call-type adjustment."""
        self._call_sites.append(address)
        if adjustment is not None:
            self._call_adjustments[address] = adjustment

    @property
    def call_sites(self) -> list:
        return [ReferenceSource(self, self.arch, address) for address in self._call_sites]

    def get_call_type_adjustment(self, addr: int, arch: Any = None) -> Optional[Type]:
        return self._call_adjustments.get(addr)

    def set_call_type_adjustment(self, addr: int, adjust_type: Any = None, arch: Any = None) -> None:
        self._view._journal_function(self)
        if adjust_type is None:
            self._call_adjustments.pop(addr, None)
        else:
            if not isinstance(adjust_type, Type):
                raise TypeError("adjust_type must be a Type")
            self._call_adjustments[addr] = adjust_type.immutable_copy()

    @property
    def view(self) -> "FakeBinaryView":
        return self._view

    @property
    def start(self) -> int:
        return self._start

    @property
    def name(self) -> str:
        return self._name

    @property
    def platform(self) -> Any:
        return self._view.platform

    @property
    def arch(self) -> Any:
        return self._view.arch

    @property
    def type(self) -> FunctionType:
        return self._type

    @type.setter
    def type(self, value: FunctionType) -> None:
        self.set_user_type(value)

    def _var(self, identifier: int) -> FakeVariable:
        source, storage = self._var_storage.get(identifier, (VariableSourceType.RegisterVariableSourceType, 0))
        return FakeVariable(self, identifier, source, 0, storage)

    @property
    def vars(self) -> list:
        return [self._var(identifier) for identifier in self._var_order]

    @property
    def parameter_vars(self) -> FakeParameterVariables:
        return FakeParameterVariables([FakeVariable(self, identifier) for identifier in self._params], func=self)

    @property
    def return_type(self) -> Type:
        return self._type.return_value

    def set_user_type(self, value: Any) -> None:
        if not isinstance(value, FunctionType):
            raise TypeError("set_user_type needs a FunctionType")
        self._view._journal_function(self)
        self._type = value
        self.user_type_calls.append(value)
        for identifier, param in zip(self._params, value.parameters):
            self._var_types[identifier] = param.type

    def create_user_var(self, var: FakeVariable, var_type: Any, name: str, ignore_disjoint_uses: bool = False) -> None:
        if not isinstance(var_type, Type):
            raise TypeError("var_type must be a Type")
        if var.identifier not in self._var_names:
            raise ValueError("unknown variable")
        self._view._journal_function(self)
        self._var_types[var.identifier] = var_type
        self._var_names[var.identifier] = name
        self.create_user_var_calls.append((var.identifier, var_type, name))

    def get_variable_by_name(self, name: str) -> Optional[FakeVariable]:
        for var in self.vars:
            if var.name == name:
                return var
        return None

    def _state(self) -> tuple:
        return (self._type, dict(self._var_names), dict(self._var_types), dict(self._call_adjustments))

    def _restore(self, state: tuple) -> None:
        self._type, names, types, adjustments = state
        self._var_names = dict(names)
        self._var_types = dict(types)
        self._call_adjustments = dict(adjustments)

    def __repr__(self) -> str:
        return f"<func: {self._start:#x} {self._name}>"


# --------------------------------------------------------------- binary views


class FakeDataVariable:
    """Mirror of ``binaryninja.binaryview.DataVariable``."""

    def __init__(self, view: "FakeBinaryView", address: int, type: Type, auto_discovered: bool = False) -> None:
        self.view = view
        self._address = address
        self._type = type
        self._auto_discovered = auto_discovered

    @property
    def address(self) -> int:
        return self._address

    @property
    def type(self) -> Type:
        return self._type

    @type.setter
    def type(self, value: Type) -> None:
        self.view.define_user_data_var(self._address, value)
        self._type = value

    @property
    def auto_discovered(self) -> bool:
        return self._auto_discovered

    def __repr__(self) -> str:
        return f"<var {self._address:#x}: {self._type}>"


class FakeSegment:
    """Mirror of ``binaryninja.binaryview.Segment``."""

    def __init__(self, start: int, length: int, data_offset: int = 0, data_length: Optional[int] = None,
                 readable: bool = True, writable: bool = False, executable: bool = False) -> None:
        self.start = start
        self.length = length
        self.end = start + length
        self.data_offset = data_offset
        self.data_length = length if data_length is None else data_length
        self.readable = readable
        self.writable = writable
        self.executable = executable

    def __contains__(self, addr: int) -> bool:
        return self.start <= addr < self.end


class FakeSection:
    """Mirror of ``binaryninja.binaryview.Section``."""

    def __init__(self, name: str, start: int, length: int) -> None:
        self.name = name
        self.start = start
        self.length = length
        self.end = start + length


class FakeFileMetadata:
    _sessions = itertools.count(1)

    def __init__(self, filename: str = "sample.bin") -> None:
        self.filename = filename
        self.original_filename = filename
        self.session_id = next(FakeFileMetadata._sessions)


class _TypeEntry:
    __slots__ = ("qname", "type", "type_id", "user")

    def __init__(self, qname: QualifiedName, type: Type, type_id: str, user: bool) -> None:
        self.qname = qname
        self.type = type
        self.type_id = type_id
        self.user = user


class _TypeMapping:
    """Mirror of ``binaryninja.binaryview.TypeMapping`` (a read-only mapping)."""

    def __init__(self, view: "FakeBinaryView") -> None:
        self._view = view

    def _pairs(self) -> list:
        return [(QualifiedName(entry.qname), self._view._registered(entry)) for entry in self._view._types.values()]

    def __getitem__(self, key: Any) -> Type:
        result = self._view.get_type_by_name(key)
        if result is None:
            raise KeyError(key)
        return result

    def __iter__(self) -> Iterator:
        return iter([name for name, _ in self._pairs()])

    def __len__(self) -> int:
        return len(self._view._types)

    def __contains__(self, key: Any) -> bool:
        return self._view.get_type_by_name(key) is not None

    def keys(self) -> list:
        return [name for name, _ in self._pairs()]

    def values(self) -> list:
        return [value for _, value in self._pairs()]

    def items(self) -> list:
        return self._pairs()

    def get(self, key: Any, default: Any = None) -> Any:
        result = self._view.get_type_by_name(key)
        return default if result is None else result


class FakeArchitecture:
    def __init__(self, name: str = "x86_64", address_size: int = 8) -> None:
        self.name = name
        self.address_size = address_size


class FakeBinaryView:
    """Bytearray-backed view with types, data variables, functions, symbols and metadata."""

    def __init__(self, data: bytes = b"", *, start: int = 0, address_size: int = 8, filename: str = "sample.bin") -> None:
        self._data = bytearray(data)
        self._start = start
        self._arch = FakeArchitecture(address_size=address_size)
        self.platform = None
        self._file = FakeFileMetadata(filename)
        self._types: dict[tuple, _TypeEntry] = {}
        self._data_vars: dict[int, Type] = {}
        self._functions: list[FakeFunction] = []
        self._symbols: dict[int, Symbol] = {}
        self._comments: dict[int, str] = {}
        self.metadata_store: dict[str, Any] = {}
        self.segments_list: list[FakeSegment] = []
        self.sections_map: dict[str, FakeSection] = {}
        self.type_events: list[tuple] = []
        self.analysis_updates = 0
        self.transactions: list[str] = []
        self.fail_on: Optional[Callable[[str, Any], bool]] = None
        """Test hook: called with (operation, argument); raise from the operation when it returns True."""
        self.new_id_for_user_override = False
        """Test hook: give a user type that replaces an auto type a new type id."""
        self._journal: Optional[dict] = None

    # -- geometry and bytes --------------------------------------------------------

    @property
    def file(self) -> FakeFileMetadata:
        return self._file

    @property
    def arch(self) -> FakeArchitecture:
        return self._arch

    @property
    def address_size(self) -> int:
        return self._arch.address_size

    @property
    def start(self) -> int:
        return self._start

    @property
    def end(self) -> int:
        return self._start + len(self._data)

    @property
    def length(self) -> int:
        return len(self._data)

    @property
    def segments(self) -> list:
        return list(self.segments_list)

    @property
    def sections(self) -> dict:
        return dict(self.sections_map)

    def add_user_segment(self, start: int, length: int, data_offset: int, data_length: int, flags: Any) -> None:
        self.segments_list.append(FakeSegment(start, length, data_offset, data_length))

    def add_user_section(self, name: str, start: int, length: int, *args: Any, **kwargs: Any) -> None:
        self.sections_map[name] = FakeSection(name, start, length)

    def read(self, addr: int, length: int) -> bytes:
        if addr < 0 or length < 0:
            raise ValueError("the address and the length must not be negative")
        offset = addr - self._start
        if offset < 0:
            return b""
        return bytes(self._data[offset : offset + length])

    def write(self, addr: int, data: Any, except_on_relocation: bool = True) -> int:
        if not isinstance(data, (bytes, bytearray, str)):
            raise TypeError("write() takes bytes, a bytearray or a str")
        payload = data.encode("charmap") if isinstance(data, str) else bytes(data)
        offset = addr - self._start
        if offset < 0 or offset >= len(self._data):
            return 0
        count = min(len(payload), len(self._data) - offset)
        self._data[offset : offset + count] = payload[:count]
        return count

    # -- comments and symbols ----------------------------------------------------

    def set_comment_at(self, addr: int, comment: str) -> None:
        if comment:
            self._comments[addr] = comment
        else:
            self._comments.pop(addr, None)

    def get_comment_at(self, addr: int) -> str:
        return self._comments.get(addr, "")

    @property
    def symbols(self) -> dict:
        return {sym.name: [sym] for sym in self._symbols.values()}

    def define_user_symbol(self, sym: Symbol) -> None:
        self._symbols[sym.address] = sym

    def get_symbol_at(self, addr: int, namespace: Any = None) -> Optional[Symbol]:
        return self._symbols.get(addr)

    def show_markdown_report(self, title: str, contents: str, plaintext: str = "") -> None:
        reports.append({"kind": "markdown", "title": title, "contents": contents, "plaintext": plaintext, "view": self})

    # -- types -------------------------------------------------------------------

    def _check_fail(self, operation: str, argument: Any) -> None:
        if self.fail_on is not None and self.fail_on(operation, argument):
            raise RuntimeError(f"injected failure in {operation}({argument})")

    def _registered(self, entry: _TypeEntry) -> Type:
        return entry.type._register(QualifiedName(entry.qname), entry.type_id)

    def add_type(self, name: Any, type: Any, *, user: bool = True, type_id: Optional[str] = None) -> NamedTypeReferenceType:
        """Test helper: define a type and return a reference to it."""
        qname = _qname(name)
        entry = _TypeEntry(qname, type.immutable_copy(), type_id or str(uuid.uuid4()), user)
        self._types[_key(qname)] = entry
        return self._reference_to(qname)

    def _reference_to(self, name: Any) -> NamedTypeReferenceType:
        entry = self._types.get(_key(name))
        if entry is None:
            return NamedTypeReferenceType(NamedTypeReferenceClass.UnknownNamedTypeClass, "", _qname(name))
        return NamedTypeReferenceType(
            _ntr_class_for(entry.type), entry.type_id, QualifiedName(entry.qname), entry.type.width, entry.type.alignment
        )

    @property
    def types(self) -> _TypeMapping:
        return _TypeMapping(self)

    @property
    def type_names(self) -> list:
        return [QualifiedName(entry.qname) for entry in self._types.values()]

    def get_type_by_name(self, name: Any) -> Optional[Type]:
        entry = self._types.get(_key(name))
        return None if entry is None else self._registered(entry)

    def get_type_by_id(self, id: str) -> Optional[Type]:
        for entry in self._types.values():
            if entry.type_id == id:
                return self._registered(entry)
        return None

    def get_type_id(self, name: Any) -> str:
        entry = self._types.get(_key(name))
        return "" if entry is None else entry.type_id

    def is_type_auto_defined(self, name: Any) -> bool:
        entry = self._types.get(_key(name))
        return entry is None or not entry.user

    def define_user_type(self, name: Any, type_obj: Any) -> None:
        if isinstance(type_obj, str):
            raise TypeError("the fake does not parse type strings")
        if name is None:
            raise ValueError("the fake needs the name of the type to define")
        self._check_fail("define_user_type", str(_qname(name)))
        type_obj = type_obj.immutable_copy()
        if not isinstance(type_obj, Type):
            raise TypeError("type_obj must be a Type")
        self._journal_types()
        qname = _qname(name)
        existing = self._types.get(_key(qname))
        if existing is not None and (existing.user or not self.new_id_for_user_override):
            type_id = existing.type_id
        else:
            type_id = str(uuid.uuid4())
        clean = copy.copy(type_obj)
        clean._registered = None
        self._types[_key(qname)] = _TypeEntry(qname, clean, type_id, True)
        self.type_events.append(("define_user_type", str(qname)))

    def define_type(self, type_id: str, default_name: Any, type_obj: Any) -> QualifiedName:
        self._journal_types()
        qname = _qname(default_name)
        clean = copy.copy(type_obj.immutable_copy())
        clean._registered = None
        self._types[_key(qname)] = _TypeEntry(qname, clean, type_id, False)
        self.type_events.append(("define_type", str(qname)))
        return QualifiedName(qname)

    def undefine_user_type(self, name: Any) -> None:
        self._check_fail("undefine_user_type", str(_qname(name)))
        entry = self._types.get(_key(name))
        if entry is not None and entry.user:
            self._journal_types()
            del self._types[_key(name)]
            self.type_events.append(("undefine_user_type", str(_qname(name))))

    def undefine_type(self, type_id: str) -> None:
        self._check_fail("undefine_type", type_id)
        for key, entry in list(self._types.items()):
            if entry.type_id == type_id and not entry.user:
                self._journal_types()
                del self._types[key]
                self.type_events.append(("undefine_type", str(entry.qname)))

    def rename_type(self, old_name: Any, new_name: Any) -> None:
        entry = self._types.pop(_key(old_name), None)
        if entry is not None:
            self._journal_types()
            entry.qname = _qname(new_name)
            self._types[_key(new_name)] = entry

    # -- data variables ------------------------------------------------------------

    @property
    def data_vars(self) -> dict:
        return {addr: FakeDataVariable(self, addr, t) for addr, t in sorted(self._data_vars.items())}

    def define_user_data_var(self, addr: int, var_type: Any, name: Any = None) -> Optional[FakeDataVariable]:
        if isinstance(var_type, str):
            raise TypeError("the fake does not parse type strings")
        self._check_fail("define_user_data_var", addr)
        self._journal_data()
        self._data_vars[addr] = var_type.immutable_copy()
        if name is not None:
            symbol = name if isinstance(name, Symbol) else Symbol(SymbolType.DataSymbol, addr, str(name))
            self.define_user_symbol(symbol)
        return self.get_data_var_at(addr)

    def undefine_user_data_var(self, addr: int) -> None:
        self._journal_data()
        self._data_vars.pop(addr, None)

    def get_data_var_at(self, addr: int) -> Optional[FakeDataVariable]:
        if addr not in self._data_vars:
            return None
        return FakeDataVariable(self, addr, self._data_vars[addr])

    # -- functions -------------------------------------------------------------------

    def add_function(self, start: int, name: str, type: Optional[FunctionType] = None) -> FakeFunction:
        """Test helper: create a function."""
        # Types define __len__ (their width), so a zero-width type is falsy: compare with None.
        function = FakeFunction(self, start, name, type if type is not None else FunctionType(VoidType(), []))
        self._functions.append(function)
        return function

    @property
    def functions(self) -> list:
        return sorted(self._functions, key=lambda f: f.start)

    def get_functions_at(self, addr: int) -> list:
        return [f for f in self._functions if f.start == addr]

    def get_function_at(self, addr: int, plat: Any = None) -> Optional[FakeFunction]:
        found = self.get_functions_at(addr)
        return found[0] if found else None

    # -- metadata ------------------------------------------------------------------

    def store_metadata(self, key: str, md: Any, flags: Any = None, isAuto: Any = None) -> None:
        if not isinstance(key, str):
            raise TypeError("key must be a str")
        if not isinstance(md, (str, int, float, bool, bytes, list, dict)):
            raise TypeError(f"cannot store {type(md).__name__} as metadata")
        self._check_fail("store_metadata", key)
        self.metadata_store[key] = md

    def query_metadata(self, key: str) -> Any:
        if key not in self.metadata_store:
            raise KeyError(key)
        return self.metadata_store[key]

    def remove_metadata(self, key: str) -> None:
        self.metadata_store.pop(key, None)

    # -- analysis and undo -----------------------------------------------------------

    def update_analysis(self) -> None:
        self.analysis_updates += 1

    def _journal_types(self) -> None:
        if self._journal is not None and "types" not in self._journal:
            self._journal["types"] = {key: _TypeEntry(e.qname, e.type, e.type_id, e.user) for key, e in self._types.items()}

    def _journal_data(self) -> None:
        if self._journal is not None and "data" not in self._journal:
            self._journal["data"] = dict(self._data_vars)

    def _journal_function(self, function: FakeFunction) -> None:
        if self._journal is not None:
            saved = self._journal.setdefault("functions", {})
            if id(function) not in saved:
                saved[id(function)] = (function, function._state())

    @contextlib.contextmanager
    def undoable_transaction(self) -> Iterator[None]:
        if self._journal is not None:
            raise RuntimeError("the fake does not support nested transactions")
        self._journal = {}
        self.transactions.append("begin")
        try:
            yield
        except BaseException:
            journal = self._journal
            self._journal = None
            if "types" in journal:
                self._types = journal["types"]
            if "data" in journal:
                self._data_vars = journal["data"]
            for function, state in journal.get("functions", {}).values():
                function._restore(state)
            self.transactions.append("revert")
            raise
        self._journal = None
        self.transactions.append("commit")


BinaryView = FakeBinaryView
DataVariable = FakeDataVariable
Function = FakeFunction
Variable = FakeVariable
ParameterVariables = FakeParameterVariables
Segment = FakeSegment
Section = FakeSection
FileMetadata = FakeFileMetadata
Architecture = FakeArchitecture


def reset() -> None:
    """Forget every registration, answer, report and log message."""
    PluginCommand.reset()
    Settings.reset()
    BackgroundTaskThread.started.clear()
    BackgroundTaskThread.cancel_after_updates = None
    _answers.clear()
    interaction_calls.clear()
    reports.clear()
    message_boxes.clear()
    log_messages.clear()
    main_thread_calls.clear()
    set_ui_enabled(True)
