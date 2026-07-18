from __future__ import annotations

from neural_j.benchmark.g_brownian import G_BrownianBenchmark
from neural_j.config.schema import ExperimentConfig
from neural_j.derivative_backend.func_backend import FuncDerivativeBackend
from neural_j.driver.g_brownian import GBrownianDriver
from neural_j.model.batched_time_layers import BatchedTimeLayerModel
from neural_j.model.space_time import HardTerminalSpaceTimeModel, SpaceTimeModel


def build_benchmark(cfg: ExperimentConfig, device, dtype):
    if cfg.pde.benchmark == "g_brownian":
        return G_BrownianBenchmark.from_config(cfg.pde, device=device, dtype=dtype)
    raise ValueError(f"Unsupported benchmark: {cfg.pde.benchmark}")


def build_model(cfg: ExperimentConfig, *, benchmark):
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
            x0=(benchmark.x0 if cfg.model.initial_layer_mode == "fixed_jet" else None),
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
                device=benchmark.x0.device,
                dtype=benchmark.x0.dtype,
            )
            model = HardTerminalSpaceTimeModel(
                free_network=free_network,
                T=cfg.pde.T,
                terminal_condition=benchmark.terminal_condition(),
            )
            if model.case_fingerprint != benchmark.case_fingerprint:
                raise ValueError(
                    "hard-terminal model and benchmark must share the frozen case"
                )
            return model
        raise ValueError(
            f"Unsupported model.space_time_ansatz: {cfg.model.space_time_ansatz}"
        )
    raise ValueError(f"Unsupported model.mode: {cfg.model.mode}")


def build_derivative_backend(cfg: ExperimentConfig):
    if cfg.derivative.backend == "func":
        return FuncDerivativeBackend(coordinate_chunk=cfg.derivative.coordinate_chunk)
    raise ValueError(f"Unsupported derivative backend: {cfg.derivative.backend}")


def build_driver(cfg: ExperimentConfig):
    if cfg.pde.benchmark == "g_brownian":
        return GBrownianDriver()
    raise ValueError(f"Unsupported benchmark: {cfg.pde.benchmark}")
