from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal

RUN_SPEC_SCHEMA_VERSION = 1
RunMode = Literal["fresh", "resume"]


@dataclass(frozen=True)
class RunSpec:
    mode: RunMode = "fresh"
    model_init_seed: int = 20260711
    checkpoint_frequency: int | None = None
    parent_checkpoint: str | None = None
    output_dir: str | None = None
    schema_version: int = RUN_SPEC_SCHEMA_VERSION

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def validate_run_spec(spec: RunSpec, *, require_output: bool = False) -> None:
    if spec.schema_version != RUN_SPEC_SCHEMA_VERSION:
        raise ValueError("unsupported RunSpec schema_version")
    if spec.mode not in {"fresh", "resume"}:
        raise ValueError(f"unsupported run mode: {spec.mode!r}")
    if (
        isinstance(spec.model_init_seed, bool)
        or not isinstance(spec.model_init_seed, int)
        or spec.model_init_seed < 0
    ):
        raise ValueError("model_init_seed must be a non-negative integer")
    if spec.checkpoint_frequency is not None and (
        isinstance(spec.checkpoint_frequency, bool)
        or not isinstance(spec.checkpoint_frequency, int)
        or spec.checkpoint_frequency <= 0
    ):
        raise ValueError("checkpoint_frequency must be positive or null")
    for name in (
        "parent_checkpoint",
        "output_dir",
    ):
        value = getattr(spec, name)
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise TypeError(f"{name} must be a non-empty string or null")
    if spec.mode == "fresh" and spec.parent_checkpoint is not None:
        raise ValueError("fresh runs must not set parent_checkpoint")
    if spec.mode == "resume" and not spec.parent_checkpoint:
        raise ValueError(f"{spec.mode} runs require parent_checkpoint")
    if require_output and not spec.output_dir:
        raise ValueError("formal runs require output_dir")


def run_spec_from_mapping(raw: object) -> RunSpec:
    if not isinstance(raw, dict):
        raise TypeError("RunSpec must be a mapping")
    expected = set(RunSpec.__dataclass_fields__)
    missing = sorted(expected - set(raw))
    unknown = sorted(set(raw) - expected)
    if missing:
        raise ValueError(f"RunSpec is missing required keys: {', '.join(missing)}")
    if unknown:
        raise ValueError(f"RunSpec has unknown keys: {', '.join(unknown)}")
    spec = RunSpec(**raw)
    validate_run_spec(spec)
    return spec


__all__ = [
    "RUN_SPEC_SCHEMA_VERSION",
    "RunMode",
    "RunSpec",
    "run_spec_from_mapping",
    "validate_run_spec",
]
