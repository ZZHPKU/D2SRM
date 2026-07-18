from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ValidationConfig:
    frequency: int
    include_full_hessian_final: bool


def validate_validation_config(cfg: ValidationConfig) -> None:
    if cfg.frequency < 0:
        raise ValueError("validation.frequency must be non-negative")


__all__ = ["ValidationConfig", "validate_validation_config"]
