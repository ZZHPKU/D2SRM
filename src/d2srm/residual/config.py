from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal


@dataclass
class LossConfig:
    terminal_mode: Literal["exact_terminal", "network_terminal"]
    lambda_E: float
    lambda_G: float


def validate_loss_config(cfg: LossConfig) -> None:
    for name, value in (
        ("loss.lambda_E", cfg.lambda_E),
        ("loss.lambda_G", cfg.lambda_G),
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
        ):
            raise ValueError(f"{name} must be finite")


__all__ = ["LossConfig", "validate_loss_config"]
