from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from neural_j.derivative_backend.func_backend import FuncDerivativeBackend


@dataclass
class DerivativeConfig:
    backend: Literal["func"]
    coordinate_chunk: int | None
    time_block_size: int | None


def validate_derivative_config(cfg: DerivativeConfig) -> None:
    if cfg.backend != "func":
        raise ValueError(f"Unsupported derivative.backend: {cfg.backend}")
    if cfg.coordinate_chunk is not None and cfg.coordinate_chunk <= 0:
        raise ValueError("derivative.coordinate_chunk must be positive or None")
    if cfg.time_block_size is not None and cfg.time_block_size <= 0:
        raise ValueError("derivative.time_block_size must be positive or None")


def build_derivative_backend(cfg: DerivativeConfig, *, pde=None):
    if cfg.backend == "func":
        requirements = (
            None if pde is None else getattr(pde, "derivative_requirements", None)
        )
        return FuncDerivativeBackend(
            coordinate_chunk=cfg.coordinate_chunk,
            requirements=requirements,
        )
    raise ValueError(f"Unsupported derivative backend: {cfg.backend}")


__all__ = [
    "DerivativeConfig",
    "build_derivative_backend",
    "validate_derivative_config",
]
