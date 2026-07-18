from __future__ import annotations

import copy
from collections.abc import Mapping
from dataclasses import fields, is_dataclass
from pathlib import Path
from types import UnionType
from typing import Any, Literal, Union, get_args, get_origin, get_type_hints

import yaml

from neural_j.config.schema import ExperimentConfig


class _ConfigTypeError(TypeError):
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
        errors: list[_ConfigTypeError] = []
        for option in get_args(annotation):
            try:
                return _convert_value(value, option, path)
            except _ConfigTypeError as exc:
                errors.append(exc)
        deepest = max(errors, key=lambda exc: len(exc.path))
        if deepest.path != path:
            raise deepest
        raise _ConfigTypeError(path, _type_name(annotation), value)

    if origin is Literal:
        allowed = get_args(annotation)
        if not any(type(value) is type(option) and value == option for option in allowed):
            raise _ConfigTypeError(path, _type_name(annotation), value)
        return value

    if origin is list:
        if not isinstance(value, list):
            raise _ConfigTypeError(path, _type_name(annotation), value)
        item_type = get_args(annotation)[0]
        return [
            _convert_value(item, item_type, f"{path}[{index}]")
            for index, item in enumerate(value)
        ]

    if isinstance(annotation, type) and is_dataclass(annotation):
        return _dataclass_from_mapping(annotation, value, path)

    if annotation is bool:
        if type(value) is not bool:
            raise _ConfigTypeError(path, "bool", value)
        return value
    if annotation is int:
        if type(value) is not int:
            raise _ConfigTypeError(path, "int", value)
        return value
    if annotation is float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise _ConfigTypeError(path, "float", value)
        return float(value)
    if annotation is str:
        if type(value) is not str:
            raise _ConfigTypeError(path, "str", value)
        return value
    if annotation is type(None):
        if value is not None:
            raise _ConfigTypeError(path, "null", value)
        return None
    if isinstance(annotation, type) and isinstance(value, annotation):
        return value
    raise _ConfigTypeError(path, _type_name(annotation), value)


def _dataclass_from_mapping(cls: type, raw: object, path: str):
    display_path = path or "<root>"
    if not isinstance(raw, Mapping):
        raise _ConfigTypeError(display_path, "mapping", raw)

    known_fields = {field.name: field for field in fields(cls)}
    unknown_paths = sorted(
        (_path(path, key) for key in raw if key not in known_fields),
        key=str,
    )
    if unknown_paths:
        joined = ", ".join(unknown_paths)
        raise ValueError(f"unknown configuration key(s): {joined}")

    type_hints = get_type_hints(cls)
    values: dict[str, object] = {}
    for name in known_fields:
        field_path = _path(path, name)
        if name in raw:
            values[name] = _convert_value(raw[name], type_hints[name], field_path)
        else:
            raise ValueError(f"missing required configuration field: {field_path}")
    return cls(**values)


def experiment_config_from_mapping(raw: Mapping[str, object]) -> ExperimentConfig:
    """Construct a complete config without running environment validation."""

    return _dataclass_from_mapping(
        ExperimentConfig,
        copy.deepcopy(dict(raw)) if isinstance(raw, Mapping) else raw,
        "",
    )


def load_experiment_config(path: str | Path) -> ExperimentConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return experiment_config_from_mapping(raw)
