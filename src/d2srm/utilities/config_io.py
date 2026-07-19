from __future__ import annotations

from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from types import UnionType
from typing import Any, Literal, Union, get_args, get_origin, get_type_hints


class ConfigTypeError(TypeError):
    def __init__(self, path: str, expected: str, value: object) -> None:
        self.path = path
        super().__init__(
            f"configuration field '{path}' must be {expected}; "
            f"got {type(value).__name__}"
        )


def _path(parent: str, child: object) -> str:
    if isinstance(child, str):
        return f"{parent}.{child}" if parent else child
    suffix = f"[{child!r}]"
    return f"{parent}{suffix}" if parent else suffix


def _type_name(annotation: object) -> str:
    origin = get_origin(annotation)
    if origin in {Union, UnionType}:
        return " or ".join(_type_name(option) for option in get_args(annotation))
    if origin is Literal:
        return "one of " + ", ".join(repr(option) for option in get_args(annotation))
    if origin is list:
        item_type = get_args(annotation)[0]
        return f"list[{_type_name(item_type)}]"
    if annotation is type(None):
        return "null"
    if isinstance(annotation, type):
        return annotation.__name__
    return str(annotation)


def _convert_value(value: object, annotation: object, path: str) -> object:
    if annotation is Any:
        return value

    origin = get_origin(annotation)
    if origin in {Union, UnionType}:
        errors: list[ConfigTypeError] = []
        for option in get_args(annotation):
            try:
                return _convert_value(value, option, path)
            except ConfigTypeError as exc:
                errors.append(exc)
        deepest = max(errors, key=lambda exc: len(exc.path))
        if deepest.path != path:
            raise deepest
        raise ConfigTypeError(path, _type_name(annotation), value)

    if origin is Literal:
        allowed = get_args(annotation)
        if not any(type(value) is type(option) and value == option for option in allowed):
            raise ConfigTypeError(path, _type_name(annotation), value)
        return value

    if origin is list:
        if not isinstance(value, list):
            raise ConfigTypeError(path, _type_name(annotation), value)
        item_type = get_args(annotation)[0]
        return [
            _convert_value(item, item_type, f"{path}[{index}]")
            for index, item in enumerate(value)
        ]

    if isinstance(annotation, type) and is_dataclass(annotation):
        if isinstance(value, annotation):
            return value
        return dataclass_from_mapping(annotation, value, path=path)
    if annotation is bool:
        if type(value) is not bool:
            raise ConfigTypeError(path, "bool", value)
        return value
    if annotation is int:
        if type(value) is not int:
            raise ConfigTypeError(path, "int", value)
        return value
    if annotation is float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ConfigTypeError(path, "float", value)
        return float(value)
    if annotation is str:
        if type(value) is not str:
            raise ConfigTypeError(path, "str", value)
        return value
    if annotation is type(None):
        if value is not None:
            raise ConfigTypeError(path, "null", value)
        return None
    if isinstance(annotation, type) and isinstance(value, annotation):
        return value
    raise ConfigTypeError(path, _type_name(annotation), value)


def dataclass_from_mapping(cls: type, raw: object, *, path: str = ""):
    display_path = path or "<root>"
    if not isinstance(raw, Mapping):
        raise ConfigTypeError(display_path, "mapping", raw)

    known_fields = tuple(field.name for field in fields(cls))
    known_field_names = set(known_fields)
    unknown_paths = sorted(
        (_path(path, key) for key in raw if key not in known_field_names),
        key=str,
    )
    if unknown_paths:
        raise ValueError(
            "unknown configuration key(s): " + ", ".join(unknown_paths)
        )

    type_hints = get_type_hints(cls)
    values: dict[str, object] = {}
    for name in known_fields:
        field_path = _path(path, name)
        if name not in raw:
            raise ValueError(f"missing required configuration field: {field_path}")
        values[name] = _convert_value(raw[name], type_hints[name], field_path)
    return cls(**values)


__all__ = ["ConfigTypeError", "dataclass_from_mapping"]
