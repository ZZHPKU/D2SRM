import math

import pytest
import torch

from neural_j.config.schema import ExperimentConfig
from neural_j.evaluator.validation import validate
from neural_j.trainer.experiment import build_training_components
from neural_j.trainer.loop import train_step


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA smoke test requires a visible GPU",
)


def gpu_config(
    *,
    mode: str,
    initial_mode: str,
    terminal_mode: str,
    space_time_ansatz: str = "plain",
) -> ExperimentConfig:
    cfg = ExperimentConfig()
    cfg.runtime.device = "cuda"
    cfg.runtime.dtype = "float32"
    cfg.derivative.backend = "func"
    cfg.derivative.time_block_size = None
    cfg.pde.d = 2
    cfg.pde.T = 0.2
    cfg.grid.N = 2
    cfg.sampler.global_batch_size = 3
    cfg.sampler.device_batch_size = 2
    cfg.sampler.val_global_batch_size = 3
    cfg.sampler.val_device_batch_size = 2
    cfg.model.mode = mode
    cfg.model.space_time_ansatz = space_time_ansatz
    cfg.model.initial_layer_mode = initial_mode
    cfg.model.hidden_layers = 1
    cfg.model.width = 4
    cfg.loss.terminal_mode = terminal_mode
    if terminal_mode == "network_terminal":
        cfg.loss.lambda_E = 0.5
        cfg.loss.lambda_G = 0.5
    return cfg


def assert_finite_numeric_metrics(metrics):
    for key, value in metrics.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        assert math.isfinite(float(value)), key


def assert_finite_parameter_gradients(model):
    gradients = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
    assert gradients
    assert all(torch.isfinite(gradient).all() for gradient in gradients)


@pytest.mark.parametrize(
    ("mode", "initial_mode", "terminal_mode", "space_time_ansatz"),
    [
        ("time_layers", "fixed_jet", "exact_terminal", "plain"),
        ("time_layers", "network", "exact_terminal", "plain"),
        ("space_time", "fixed_jet", "network_terminal", "plain"),
        ("space_time", "fixed_jet", "exact_terminal", "hard_terminal"),
    ],
)
def test_cuda_batched_time_train_and_validation_smoke(
    mode,
    initial_mode,
    terminal_mode,
    space_time_ansatz,
):
    cfg = gpu_config(
        mode=mode,
        initial_mode=initial_mode,
        terminal_mode=terminal_mode,
        space_time_ansatz=space_time_ansatz,
    )
    components = build_training_components(cfg)
    train_metrics = train_step(
        cfg=cfg,
        model=components["model"],
        benchmark=components["benchmark"],
        sampler=components["sampler"],
        backend=components["backend"],
        driver=components["driver"],
        optimizer=components["optimizer"],
    )
    val_metrics = validate(
        cfg=cfg,
        model=components["model"],
        benchmark=components["benchmark"],
        sampler=components["sampler"],
        backend=components["backend"],
        driver=components["driver"],
        kind="periodic",
    )

    assert next(components["model"].parameters()).is_cuda
    assert next(components["model"].parameters()).dtype == torch.float32
    assert components["benchmark"].x0.is_cuda
    assert components["benchmark"].x0.dtype == torch.float32
    assert train_metrics["runtime/train_microbatches"] == 2
    assert train_metrics["runtime/train_step_seconds"] > 0.0
    assert train_metrics["runtime/derivative_backend_seconds"] > 0.0
    assert train_metrics["runtime/diagonal_full_seconds"] > 0.0
    assert train_metrics["memory/cuda_peak_allocated_bytes"] > 0
    assert val_metrics["runtime/validation_kind"] == "periodic"
    assert val_metrics["runtime/validation_seconds"] > 0.0
    assert val_metrics["memory/cuda_peak_allocated_bytes"] > 0
    assert cfg.runtime.amp is False
    assert_finite_numeric_metrics(train_metrics)
    assert_finite_numeric_metrics(val_metrics)
    assert_finite_parameter_gradients(components["model"])
    if space_time_ansatz == "hard_terminal":
        assert train_metrics["runtime/terminal_derivatives_seconds"] >= 0.0
        assert val_metrics["runtime/terminal_derivatives_seconds"] >= 0.0


@pytest.mark.parametrize(
    ("mode", "space_time_ansatz"),
    [
        ("time_layers", "plain"),
        ("space_time", "hard_terminal"),
    ],
)
def test_cuda_final_full_hessian_smoke(mode, space_time_ansatz):
    cfg = gpu_config(
        mode=mode,
        initial_mode="fixed_jet",
        terminal_mode="exact_terminal",
        space_time_ansatz=space_time_ansatz,
    )
    cfg.validation.include_full_hessian_final = True
    components = build_training_components(cfg)
    metrics = validate(
        cfg=cfg,
        model=components["model"],
        benchmark=components["benchmark"],
        sampler=components["sampler"],
        backend=components["backend"],
        driver=components["driver"],
        kind="final",
    )

    assert metrics["runtime/validation_kind"] == "final"
    assert metrics["runtime/validation_full_hessian_seconds"] > 0.0
    assert metrics["runtime/validation_full_hessian_path_time_points"] == 6
    assert metrics["runtime/validation_full_hessian_peak_allocated_bytes"] > 0
    assert (
        metrics["runtime/validation_full_hessian_peak_allocated_bytes"]
        <= metrics["memory/cuda_peak_allocated_bytes"]
    )
    assert metrics["val/RMSE_hessian_full"] >= 0.0
    assert metrics["val/Gamma0_error"] >= 0.0
    assert cfg.runtime.amp is False
    assert_finite_numeric_metrics(metrics)
    if space_time_ansatz == "hard_terminal":
        assert metrics["runtime/terminal_derivatives_seconds"] >= 0.0


def test_cuda_peak_memory_logging_can_be_disabled_end_to_end():
    cfg = gpu_config(
        mode="space_time",
        initial_mode="fixed_jet",
        terminal_mode="exact_terminal",
    )
    cfg.runtime.log_peak_memory = False
    cfg.validation.include_full_hessian_final = True
    components = build_training_components(cfg)

    train_metrics = train_step(
        cfg=cfg,
        model=components["model"],
        benchmark=components["benchmark"],
        sampler=components["sampler"],
        backend=components["backend"],
        driver=components["driver"],
        optimizer=components["optimizer"],
    )
    final_metrics = validate(
        cfg=cfg,
        model=components["model"],
        benchmark=components["benchmark"],
        sampler=components["sampler"],
        backend=components["backend"],
        driver=components["driver"],
        kind="final",
    )

    assert not any(key.startswith("memory/") for key in train_metrics)
    assert not any(key.startswith("memory/") for key in final_metrics)
    assert "runtime/validation_full_hessian_seconds" in final_metrics
    assert "runtime/validation_full_hessian_peak_allocated_bytes" not in final_metrics
