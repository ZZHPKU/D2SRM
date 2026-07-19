from __future__ import annotations

import copy
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import torch
import yaml

from d2srm.derivative_backend.config import DerivativeConfig
from d2srm.evaluator.config import ValidationConfig
from d2srm.model.config import ModelConfig, UnsafeConfig
from d2srm.pde.config import PDEConfig
from d2srm.residual.config import LossConfig
from d2srm.sampler.config import GridConfig, SamplerConfig
from d2srm.utilities.config_io import ConfigTypeError, dataclass_from_mapping


@dataclass(frozen=True)
class LearningRateChange:
    start_step: int
    lr: float


@dataclass
class TrainConfig:
    optimizer: Literal["adam", "sgd"]
    lr: float
    lr_schedule: list[LearningRateChange]
    steps: int
    grad_clip: float | None


@dataclass
class RuntimeConfig:
    device: Literal["cuda", "cpu"]
    dtype: Literal["float64", "float32"]
    amp: bool
    log_peak_memory: bool


@dataclass
class SolverConfig:
    pde: PDEConfig | None
    grid: GridConfig
    sampler: SamplerConfig
    model: ModelConfig
    derivative: DerivativeConfig
    loss: LossConfig
    train: TrainConfig
    validation: ValidationConfig
    runtime: RuntimeConfig
    unsafe: UnsafeConfig

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def solver_config_from_mapping(raw: Mapping[str, object]) -> SolverConfig:
    if not isinstance(raw, Mapping):
        raise ConfigTypeError("<root>", "mapping", raw)
    mapping = copy.deepcopy(dict(raw))
    if "pde" in mapping and mapping["pde"] is not None:
        from d2srm.pde.config import pde_config_from_mapping

        mapping["pde"] = pde_config_from_mapping(mapping["pde"], path="pde")
    return dataclass_from_mapping(SolverConfig, mapping)


def global_solver_config_from_mapping(raw: Mapping[str, object]) -> SolverConfig:
    if not isinstance(raw, Mapping):
        raise ConfigTypeError("<root>", "mapping", raw)
    if "pde" in raw:
        raise ValueError("global configuration must not contain a pde section")
    return dataclass_from_mapping(
        SolverConfig,
        {"pde": None, **copy.deepcopy(dict(raw))},
    )


def _load_yaml_mapping(path: str | Path) -> dict[str, object]:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ConfigTypeError("<root>", "mapping", raw)
    return copy.deepcopy(dict(raw))


def load_solver_config(path: str | Path) -> SolverConfig:
    return solver_config_from_mapping(_load_yaml_mapping(path))


def load_global_config(path: str | Path) -> SolverConfig:
    return global_solver_config_from_mapping(_load_yaml_mapping(path))


def resolve_device(cfg: RuntimeConfig) -> torch.device:
    if cfg.device == "cuda":
        if not torch.cuda.is_available():
            raise ValueError(
                "runtime.device='cuda' requires torch.cuda.is_available() == True"
            )
        return torch.device("cuda", torch.cuda.current_device())
    if cfg.device == "cpu":
        return torch.device("cpu")
    raise ValueError(f"Unsupported runtime.device: {cfg.device}")


def resolve_dtype(cfg: RuntimeConfig) -> torch.dtype:
    if cfg.dtype == "float64":
        return torch.float64
    if cfg.dtype == "float32":
        return torch.float32
    raise ValueError(f"Unsupported runtime.dtype: {cfg.dtype}")


def validate_runtime_config(cfg: RuntimeConfig) -> None:
    if cfg.amp:
        raise ValueError("runtime.amp=true is not supported")
    resolve_device(cfg)
    resolve_dtype(cfg)


def validate_train_config(cfg: TrainConfig) -> None:
    if cfg.steps < 0:
        raise ValueError("train.steps must be non-negative")
    if cfg.optimizer not in {"adam", "sgd"}:
        raise ValueError(f"Unsupported train.optimizer: {cfg.optimizer}")
    if (
        isinstance(cfg.lr, bool)
        or not isinstance(cfg.lr, (int, float))
        or not math.isfinite(cfg.lr)
        or cfg.lr <= 0
    ):
        raise ValueError("train.lr must be finite and positive")
    previous_start = 1
    for index, change in enumerate(cfg.lr_schedule):
        if not isinstance(change, LearningRateChange):
            raise TypeError(
                f"train.lr_schedule[{index}] must be a LearningRateChange"
            )
        if (
            isinstance(change.start_step, bool)
            or not isinstance(change.start_step, int)
        ):
            raise TypeError(
                f"train.lr_schedule[{index}].start_step must be an integer"
            )
        if not 2 <= change.start_step <= cfg.steps:
            raise ValueError(
                f"train.lr_schedule[{index}].start_step must be in 2..train.steps"
            )
        if change.start_step <= previous_start:
            raise ValueError(
                "train.lr_schedule start_step values must strictly increase"
            )
        if (
            isinstance(change.lr, bool)
            or not isinstance(change.lr, (int, float))
            or not math.isfinite(change.lr)
            or change.lr <= 0
        ):
            raise ValueError(
                f"train.lr_schedule[{index}].lr must be finite and positive"
            )
        previous_start = change.start_step
    if cfg.grad_clip is not None and (
        isinstance(cfg.grad_clip, bool)
        or not isinstance(cfg.grad_clip, (int, float))
        or not math.isfinite(float(cfg.grad_clip))
        or cfg.grad_clip <= 0
    ):
        raise ValueError("train.grad_clip must be finite and positive or None")


__all__ = [
    "LearningRateChange",
    "RuntimeConfig",
    "SolverConfig",
    "TrainConfig",
    "global_solver_config_from_mapping",
    "load_global_config",
    "load_solver_config",
    "resolve_device",
    "resolve_dtype",
    "solver_config_from_mapping",
    "validate_runtime_config",
    "validate_train_config",
]
