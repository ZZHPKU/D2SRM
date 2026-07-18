from __future__ import annotations

from neural_j.benchmark.g_brownian import (
    GBrownianPDE,
    GBrownianSolutionOracle,
)
from neural_j.config.schema import ExperimentConfig
from neural_j.derivative_backend.func_backend import FuncDerivativeBackend
from neural_j.driver.g_brownian import GBrownianDriver
from neural_j.model.batched_time_layers import BatchedTimeLayerModel
from neural_j.model.space_time import (
    FunctionalTerminalCondition,
    HardTerminalSpaceTimeModel,
    SpaceTimeModel,
)
from neural_j.problem.base import problem_fingerprint


def build_pde(cfg: ExperimentConfig, device, dtype):
    if cfg.pde.benchmark == "g_brownian":
        return GBrownianPDE.from_config(cfg.pde, device=device, dtype=dtype)
    raise ValueError(f"Unsupported benchmark: {cfg.pde.benchmark}")


def build_solution_oracle(pde):
    if getattr(pde, "problem_id", None) == "g_brownian":
        return GBrownianSolutionOracle(pde)
    return None


def build_benchmark(cfg: ExperimentConfig, device, dtype):
    """Compatibility alias for paper-facing callers."""

    return build_pde(cfg, device=device, dtype=dtype)


def build_model(cfg: ExperimentConfig, *, pde=None, benchmark=None):
    if pde is None:
        pde = benchmark
    if pde is None:
        raise TypeError("build_model requires a ParabolicPDE")
    if cfg.model.mode == "time_layers":
        if cfg.model.space_time_ansatz != "plain":
            raise ValueError("time_layers production mode requires space_time_ansatz='plain'")
        if cfg.model.time_layer_layout != "batched":
            raise ValueError("time_layers production mode requires time_layer_layout='batched'")
        return BatchedTimeLayerModel(
            d=cfg.pde.d,
            N=cfg.grid.N,
            hidden_layers=cfg.model.hidden_layers,
            width=cfg.model.width,
            activation=cfg.model.activation,
            initial_layer_mode=cfg.model.initial_layer_mode,
            x0=(pde.x0 if cfg.model.initial_layer_mode == "fixed_jet" else None),
        )
    if cfg.model.mode == "space_time":
        free_network = SpaceTimeModel(
            d=cfg.pde.d,
            hidden_layers=cfg.model.hidden_layers,
            width=cfg.model.width,
            activation=cfg.model.activation,
        )
        if cfg.model.space_time_ansatz == "plain":
            return free_network
        if cfg.model.space_time_ansatz == "hard_terminal":
            free_network.to(
                device=pde.x0.device,
                dtype=pde.x0.dtype,
            )
            terminal_factory = getattr(pde, "terminal_condition", None)
            terminal_condition = (
                terminal_factory()
                if callable(terminal_factory)
                else FunctionalTerminalCondition(pde)
            )
            model = HardTerminalSpaceTimeModel(
                free_network=free_network,
                T=cfg.pde.T,
                terminal_condition=terminal_condition,
            )
            if model.problem_fingerprint != problem_fingerprint(pde):
                raise ValueError(
                    "hard-terminal model and PDE must share the problem fingerprint"
                )
            return model
        raise ValueError(
            f"Unsupported model.space_time_ansatz: {cfg.model.space_time_ansatz}"
        )
    raise ValueError(f"Unsupported model.mode: {cfg.model.mode}")


def build_derivative_backend(cfg: ExperimentConfig, *, pde=None):
    if cfg.derivative.backend == "func":
        requirements = (
            None if pde is None else getattr(pde, "derivative_requirements", None)
        )
        return FuncDerivativeBackend(
            coordinate_chunk=cfg.derivative.coordinate_chunk,
            requirements=requirements,
        )
    raise ValueError(f"Unsupported derivative backend: {cfg.derivative.backend}")


def build_driver(cfg: ExperimentConfig):
    if cfg.pde.benchmark == "g_brownian":
        return GBrownianDriver()
    raise ValueError(f"Unsupported benchmark: {cfg.pde.benchmark}")
