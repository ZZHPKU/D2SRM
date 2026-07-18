from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from neural_j.model.batched_time_layers import BatchedTimeLayerModel
from neural_j.model.space_time import (
    FunctionalTerminalCondition,
    HardTerminalSpaceTimeModel,
    SpaceTimeModel,
)
from neural_j.model.mlp import canonical_activation_name
from neural_j.pde.base import problem_fingerprint


@dataclass
class ModelConfig:
    mode: Literal["time_layers", "space_time"]
    space_time_ansatz: Literal["plain", "hard_terminal"]
    time_layer_layout: Literal["batched"]
    initial_layer_mode: Literal["fixed_jet", "network"]
    hidden_layers: int
    width: int
    activation: str
    use_batch_mixing_layers: bool


@dataclass
class UnsafeConfig:
    allow_elu: bool
    allow_relu: bool


def validate_model_config(cfg: ModelConfig, unsafe: UnsafeConfig) -> None:
    if cfg.hidden_layers < 0:
        raise ValueError("model.hidden_layers must be non-negative")
    if cfg.width <= 0:
        raise ValueError("model.width must be positive")
    if cfg.time_layer_layout != "batched":
        raise ValueError("model.time_layer_layout must be 'batched'")
    if cfg.initial_layer_mode not in {"fixed_jet", "network"}:
        raise ValueError(
            f"Unsupported model.initial_layer_mode: {cfg.initial_layer_mode}"
        )
    if cfg.space_time_ansatz not in {"plain", "hard_terminal"}:
        raise ValueError(
            f"Unsupported model.space_time_ansatz: {cfg.space_time_ansatz}"
        )
    activation = canonical_activation_name(cfg.activation)
    if activation == "elu" and not unsafe.allow_elu:
        raise ValueError("ELU is disabled by default for Hessian-based residual training")
    if activation == "relu" and not unsafe.allow_relu:
        raise ValueError("ReLU is disabled by default for Hessian-based residual training")
    if cfg.use_batch_mixing_layers:
        raise ValueError(
            "batch-mixing layers are not allowed in the default implementation"
        )


def build_model(cfg: ModelConfig, *, pde, grid_steps: int):
    if cfg.mode == "time_layers":
        if cfg.space_time_ansatz != "plain":
            raise ValueError(
                "time_layers production mode requires space_time_ansatz='plain'"
            )
        if cfg.time_layer_layout != "batched":
            raise ValueError(
                "time_layers production mode requires time_layer_layout='batched'"
            )
        return BatchedTimeLayerModel(
            d=pde.d,
            N=grid_steps,
            hidden_layers=cfg.hidden_layers,
            width=cfg.width,
            activation=cfg.activation,
            initial_layer_mode=cfg.initial_layer_mode,
            x0=(pde.x0 if cfg.initial_layer_mode == "fixed_jet" else None),
        )
    if cfg.mode == "space_time":
        free_network = SpaceTimeModel(
            d=pde.d,
            hidden_layers=cfg.hidden_layers,
            width=cfg.width,
            activation=cfg.activation,
        )
        if cfg.space_time_ansatz == "plain":
            return free_network
        if cfg.space_time_ansatz == "hard_terminal":
            free_network.to(device=pde.x0.device, dtype=pde.x0.dtype)
            terminal_factory = getattr(pde, "terminal_condition", None)
            terminal_condition = (
                terminal_factory()
                if callable(terminal_factory)
                else FunctionalTerminalCondition(pde)
            )
            model = HardTerminalSpaceTimeModel(
                free_network=free_network,
                T=pde.T,
                terminal_condition=terminal_condition,
            )
            if model.problem_fingerprint != problem_fingerprint(pde):
                raise ValueError(
                    "hard-terminal model and PDE must share the problem fingerprint"
                )
            return model
        raise ValueError(
            f"Unsupported model.space_time_ansatz: {cfg.space_time_ansatz}"
        )
    raise ValueError(f"Unsupported model.mode: {cfg.mode}")


__all__ = ["ModelConfig", "UnsafeConfig", "build_model", "validate_model_config"]
