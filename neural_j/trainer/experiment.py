from __future__ import annotations

from pathlib import Path

from neural_j.config.batch_sizes import effective_train_batch_sizes, effective_val_batch_sizes
from neural_j.config.registry import (
    build_derivative_backend,
    build_model,
    build_pde,
    build_solution_oracle,
)
from neural_j.config.schema import ExperimentConfig
from neural_j.config.validate import (
    resolve_device,
    resolve_dtype,
    runtime_log_fields,
    validate_config,
)
from neural_j.evaluator.validation import validate
from neural_j.sampler.brownian import BrownianSampler
from neural_j.trainer.checkpoint import save_checkpoint
from neural_j.trainer.logging import ListLogger, MetricLogger
from neural_j.trainer.loop import train_step
from neural_j.trainer.optimizer import build_optimizer
from neural_j.problem.base import problem_fingerprint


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


def build_training_components(
    cfg: ExperimentConfig,
    *,
    pde=None,
    oracle=_AUTO_ORACLE,
):
    device = resolve_device(cfg.runtime)
    dtype = resolve_dtype(cfg.runtime)
    if pde is None:
        validate_config(cfg)
        pde = build_pde(cfg, device=device, dtype=dtype)
    else:
        validate_config(cfg, pde=pde)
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
    train_global, train_device = effective_train_batch_sizes(cfg)
    val_global, val_device = effective_val_batch_sizes(cfg)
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
    model = build_model(cfg, pde=pde).to(device=device, dtype=dtype)
    if cfg.model.mode == "time_layers" and cfg.model.initial_layer_mode == "fixed_jet":
        if not hasattr(model, "x0") or not model.x0.equal(pde.x0):
            raise RuntimeError("fixed-jet model and PDE must share the same x0")
    backend = build_derivative_backend(cfg, pde=pde)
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
        "benchmark": pde,
        "sampler": sampler,
        "model": model,
        "backend": backend,
        "driver": None,
        "optimizer": optimizer,
    }


def run_training(
    cfg: ExperimentConfig,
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
