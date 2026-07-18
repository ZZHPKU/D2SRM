from __future__ import annotations

from pathlib import Path

import torch

from neural_j.derivative_backend.config import (
    build_derivative_backend,
    validate_derivative_config,
)
from neural_j.evaluator.config import validate_validation_config
from neural_j.model.config import build_model, validate_model_config
from neural_j.pde.base import problem_fingerprint, validate_parabolic_pde
from neural_j.pde.config import (
    build_pde,
    build_solution_oracle,
    validate_pde_config,
)
from neural_j.residual.config import validate_loss_config
from neural_j.sampler.brownian import BrownianSampler
from neural_j.sampler.config import (
    effective_train_batch_sizes,
    effective_val_batch_sizes,
    validate_grid_config,
    validate_sampler_config,
)
from neural_j.trainer.config import (
    SolverConfig,
    resolve_device,
    resolve_dtype,
    validate_runtime_config,
    validate_train_config,
)
from neural_j.evaluator.validation import validate
from neural_j.trainer.checkpoint import save_checkpoint
from neural_j.trainer.logging import ListLogger, MetricLogger
from neural_j.trainer.loop import train_step
from neural_j.trainer.optimizer import build_optimizer


_AUTO_ORACLE = object()


_FINAL_SUMMARY_SHARED_KEYS = (
    "runtime/derivative_backend_seconds",
    "runtime/diagonal_full_seconds",
    "runtime/terminal_derivatives_seconds",
    "runtime/sampler_seconds",
    "memory/cuda_peak_allocated_bytes",
    "memory/cuda_peak_reserved_bytes",
    "memory/cuda_max_memory_allocated_human",
)


def _scoped_final_summary_metrics(metrics: dict, scope: str) -> dict[str, object]:
    scoped: dict[str, object] = {}
    for key in _FINAL_SUMMARY_SHARED_KEYS:
        if key not in metrics:
            continue
        namespace, name = key.split("/", maxsplit=1)
        scoped[f"{namespace}/{scope}_{name}"] = metrics[key]
    return scoped


def _merge_final_metrics(train_metrics: dict, validation_metrics: dict) -> dict:
    train_unique = {
        key: value
        for key, value in train_metrics.items()
        if key not in _FINAL_SUMMARY_SHARED_KEYS
    }
    validation_unique = {
        key: value
        for key, value in validation_metrics.items()
        if key not in _FINAL_SUMMARY_SHARED_KEYS
    }
    return {
        **train_unique,
        **validation_unique,
        **_scoped_final_summary_metrics(train_metrics, "train"),
        **_scoped_final_summary_metrics(validation_metrics, "validation"),
    }


def validate_solver_config(cfg: SolverConfig, *, pde=None) -> None:
    validate_grid_config(cfg.grid)
    validate_sampler_config(cfg.sampler)
    validate_derivative_config(cfg.derivative)
    validate_model_config(cfg.model, cfg.unsafe)
    validate_train_config(cfg.train)
    validate_validation_config(cfg.validation)
    validate_loss_config(cfg.loss)

    if cfg.pde is None:
        if pde is None:
            raise ValueError(
                "pde configuration is required when no ParabolicPDE is supplied"
            )
    else:
        validate_pde_config(cfg.pde)

    if cfg.model.mode == "time_layers":
        if cfg.model.space_time_ansatz != "plain":
            raise ValueError("time_layers mode requires space_time_ansatz='plain'")
        if cfg.loss.terminal_mode != "exact_terminal":
            raise ValueError("time_layers mode requires exact_terminal")
        if cfg.loss.lambda_E != 0 or cfg.loss.lambda_G != 0:
            raise ValueError("time_layers exact_terminal requires lambda_E=lambda_G=0")
    elif cfg.model.mode == "space_time":
        if (
            cfg.model.space_time_ansatz == "hard_terminal"
            and cfg.loss.terminal_mode != "exact_terminal"
        ):
            raise ValueError("hard_terminal ansatz requires exact_terminal")
    else:
        raise ValueError(f"Unsupported model.mode: {cfg.model.mode}")

    if cfg.loss.terminal_mode == "exact_terminal":
        if cfg.loss.lambda_E != 0 or cfg.loss.lambda_G != 0:
            raise ValueError("exact_terminal requires lambda_E=lambda_G=0")
    elif cfg.loss.terminal_mode == "network_terminal":
        if cfg.model.mode != "space_time":
            raise ValueError("network_terminal is only allowed for space_time")
        if cfg.model.space_time_ansatz != "plain":
            raise ValueError("network_terminal requires space_time_ansatz='plain'")
        if cfg.loss.lambda_E <= 0 or cfg.loss.lambda_G <= 0:
            raise ValueError("network_terminal requires lambda_E>0 and lambda_G>0")
    else:
        raise ValueError(f"Unsupported terminal_mode: {cfg.loss.terminal_mode}")

    validate_runtime_config(cfg.runtime)
    if pde is None:
        return
    validate_parabolic_pde(pde)
    if cfg.pde is not None:
        if pde.d != cfg.pde.d or float(pde.T) != float(cfg.pde.T):
            raise ValueError("ParabolicPDE d and T must match the solver config")
        configured_x0 = (
            torch.tensor(
                cfg.pde.x0,
                dtype=pde.x0.dtype,
                device=pde.x0.device,
            )
            if isinstance(cfg.pde.x0, list)
            else torch.full_like(pde.x0, float(cfg.pde.x0))
        )
        if not torch.equal(pde.x0, configured_x0):
            raise ValueError("ParabolicPDE x0 must match the solver config")
    device = resolve_device(cfg.runtime)
    dtype = resolve_dtype(cfg.runtime)
    if pde.x0.device != device or pde.x0.dtype != dtype:
        raise ValueError(
            "ParabolicPDE x0 must use the configured runtime device and dtype"
        )


def build_training_components(
    cfg: SolverConfig,
    *,
    pde=None,
    oracle=_AUTO_ORACLE,
):
    device = resolve_device(cfg.runtime)
    dtype = resolve_dtype(cfg.runtime)
    if pde is None:
        validate_solver_config(cfg)
        if cfg.pde is None:
            raise RuntimeError("validated experiment has no PDE configuration")
        pde = build_pde(cfg.pde, device=device, dtype=dtype)
        validate_solver_config(cfg, pde=pde)
    else:
        validate_solver_config(cfg, pde=pde)
    if oracle is _AUTO_ORACLE:
        oracle = build_solution_oracle(pde)
    if oracle is not None:
        oracle_fingerprint = getattr(oracle, "problem_fingerprint", None)
        if oracle_fingerprint != problem_fingerprint(pde):
            raise ValueError("SolutionOracle and ParabolicPDE fingerprints differ")
        if getattr(oracle, "d", None) != pde.d or float(
            getattr(oracle, "T", float("nan"))
        ) != float(pde.T):
            raise ValueError("SolutionOracle and ParabolicPDE geometry differs")
    train_global, train_device = effective_train_batch_sizes(cfg.sampler)
    val_global, val_device = effective_val_batch_sizes(cfg.sampler)
    sampler = BrownianSampler(
        x0=pde.x0,
        T=pde.T,
        N=cfg.grid.N,
        train_device_batch_size=train_device,
        val_device_batch_size=val_device,
        train_seed=cfg.sampler.train_seed,
        val_seed=cfg.sampler.val_seed,
        device=device,
        dtype=dtype,
    )
    model = build_model(cfg.model, pde=pde, grid_steps=cfg.grid.N).to(
        device=device,
        dtype=dtype,
    )
    if cfg.model.mode == "time_layers" and cfg.model.initial_layer_mode == "fixed_jet":
        if not hasattr(model, "x0") or not model.x0.equal(pde.x0):
            raise RuntimeError("fixed-jet model and PDE must share the same x0")
    backend = build_derivative_backend(cfg.derivative, pde=pde)
    optimizer = build_optimizer(model, cfg.train)
    return {
        "device": device,
        "dtype": dtype,
        "train_global_batch_size": train_global,
        "train_device_batch_size": train_device,
        "val_global_batch_size": val_global,
        "val_device_batch_size": val_device,
        "pde": pde,
        "oracle": oracle,
        "sampler": sampler,
        "model": model,
        "backend": backend,
        "optimizer": optimizer,
    }


def run_training(
    cfg: SolverConfig,
    *,
    pde=None,
    oracle=_AUTO_ORACLE,
    logger: MetricLogger | None = None,
    output_dir: str | Path | None = None,
    run_spec=None,
) -> tuple[object, list[dict]]:
    from neural_j.trainer.executor import execute_training_run
    from neural_j.trainer.run_spec import RunSpec

    if run_spec is None:
        run_spec = RunSpec(
            mode="fresh",
            output_dir=str(output_dir) if output_dir is not None else None,
        )
    elif output_dir is not None:
        requested = str(Path(output_dir).expanduser().resolve())
        configured = (
            str(Path(run_spec.output_dir).expanduser().resolve())
            if run_spec.output_dir is not None
            else None
        )
        if configured != requested:
            raise ValueError("output_dir differs from run_spec.output_dir")
    execution_kwargs = {"logger": logger}
    if pde is not None:
        execution_kwargs["pde"] = pde
    if oracle is not _AUTO_ORACLE:
        execution_kwargs["oracle"] = oracle
    return execute_training_run(cfg, run_spec, **execution_kwargs)
