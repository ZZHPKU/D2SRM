from __future__ import annotations

import math
import os

import torch

from neural_j.config.batch_sizes import (
    effective_train_batch_sizes,
    effective_val_batch_sizes,
)
from neural_j.config.schema import ExperimentConfig, LearningRateChange, RuntimeConfig
from neural_j.model.mlp import canonical_activation_name
from neural_j.problem.base import problem_fingerprint, validate_parabolic_pde


def resolve_device(cfg: RuntimeConfig) -> torch.device:
    if cfg.device == "cuda":
        if not torch.cuda.is_available():
            raise ValueError(
                "runtime.device='cuda' requires torch.cuda.is_available() == True"
            )
        return torch.device("cuda")
    if cfg.device == "cpu":
        return torch.device("cpu")
    raise ValueError(f"Unsupported runtime.device: {cfg.device}")


def resolve_dtype(cfg: RuntimeConfig) -> torch.dtype:
    if cfg.dtype == "float64":
        return torch.float64
    if cfg.dtype == "float32":
        return torch.float32
    raise ValueError(f"Unsupported runtime.dtype: {cfg.dtype}")


def validate_config(cfg: ExperimentConfig, *, pde=None) -> None:
    if cfg.grid.N <= 0:
        raise ValueError("grid.N must be positive")
    if cfg.pde.d <= 0:
        raise ValueError("pde.d must be positive")
    if (
        isinstance(cfg.pde.T, bool)
        or not isinstance(cfg.pde.T, (int, float))
        or not math.isfinite(float(cfg.pde.T))
        or cfg.pde.T <= 0
    ):
        raise ValueError("pde.T must be finite and positive")
    if pde is None:
        if (
            isinstance(cfg.pde.diagonal_abs_coefficient, bool)
            or not isinstance(cfg.pde.diagonal_abs_coefficient, (int, float))
            or not math.isfinite(cfg.pde.diagonal_abs_coefficient)
        ) or not (
            0.0 <= cfg.pde.diagonal_abs_coefficient < 0.5
        ):
            raise ValueError(
                "pde.diagonal_abs_coefficient must be finite and satisfy 0 <= value < 0.5"
            )
        if cfg.pde.case_file is None:
            if cfg.pde.case_seed is None:
                raise ValueError(
                    "pde.case_seed must be non-null when pde.case_file is null"
                )
            if cfg.pde.num_modes is None or cfg.pde.num_modes <= 0:
                raise ValueError(
                    "pde.num_modes must be positive when pde.case_file is null"
                )
            if cfg.pde.phase_min_abs_sin is None or not (
                0.0 <= cfg.pde.phase_min_abs_sin < 1.0
            ):
                raise ValueError(
                    "pde.phase_min_abs_sin must satisfy 0 <= value < 1 "
                    "when pde.case_file is null"
                )
        else:
            generation_fields = {
                "pde.case_seed": cfg.pde.case_seed,
                "pde.num_modes": cfg.pde.num_modes,
                "pde.phase_min_abs_sin": cfg.pde.phase_min_abs_sin,
            }
            provided = [
                name for name, value in generation_fields.items() if value is not None
            ]
            if provided:
                raise ValueError(
                    "case generation fields must be null when pde.case_file is set: "
                    + ", ".join(provided)
                )
    effective_train_batch_sizes(cfg)
    effective_val_batch_sizes(cfg)
    if cfg.sampler.train_seed == cfg.sampler.val_seed:
        raise ValueError("train_seed and val_seed must differ")
    if cfg.derivative.coordinate_chunk is not None and cfg.derivative.coordinate_chunk <= 0:
        raise ValueError("derivative.coordinate_chunk must be positive or None")
    if cfg.derivative.time_block_size is not None and cfg.derivative.time_block_size <= 0:
        raise ValueError("derivative.time_block_size must be positive or None")
    if cfg.derivative.backend != "func":
        raise ValueError(f"Unsupported derivative.backend: {cfg.derivative.backend}")
    if cfg.derivative.driver_z_channel != "none":
        raise ValueError("Only derivative.driver_z_channel='none' is supported")
    if cfg.derivative.loss_trace_channel != "diagonal_full_trace":
        raise ValueError("Only derivative.loss_trace_channel='diagonal_full_trace' is supported")
    if cfg.model.hidden_layers < 0:
        raise ValueError("model.hidden_layers must be non-negative")
    if cfg.model.width <= 0:
        raise ValueError("model.width must be positive")
    if cfg.model.time_layer_layout != "batched":
        raise ValueError("model.time_layer_layout must be 'batched'")
    if cfg.model.initial_layer_mode not in {"fixed_jet", "network"}:
        raise ValueError(f"Unsupported model.initial_layer_mode: {cfg.model.initial_layer_mode}")
    if cfg.model.space_time_ansatz not in {"plain", "hard_terminal"}:
        raise ValueError(
            f"Unsupported model.space_time_ansatz: {cfg.model.space_time_ansatz}"
        )
    if cfg.train.steps < 0:
        raise ValueError("train.steps must be non-negative")
    if cfg.train.optimizer not in {"adam", "sgd"}:
        raise ValueError(f"Unsupported train.optimizer: {cfg.train.optimizer}")
    if (
        isinstance(cfg.train.lr, bool)
        or not isinstance(cfg.train.lr, (int, float))
        or not math.isfinite(cfg.train.lr)
        or cfg.train.lr <= 0
    ):
        raise ValueError("train.lr must be finite and positive")
    previous_start = 1
    for index, change in enumerate(cfg.train.lr_schedule):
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
        if not 2 <= change.start_step <= cfg.train.steps:
            raise ValueError(
                f"train.lr_schedule[{index}].start_step must be in "
                f"2..train.steps"
            )
        if change.start_step <= previous_start:
            raise ValueError("train.lr_schedule start_step values must strictly increase")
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
    if cfg.train.grad_clip is not None and (
        isinstance(cfg.train.grad_clip, bool)
        or not isinstance(cfg.train.grad_clip, (int, float))
        or not math.isfinite(float(cfg.train.grad_clip))
        or cfg.train.grad_clip <= 0
    ):
        raise ValueError("train.grad_clip must be finite and positive or None")
    if cfg.validation.frequency < 0:
        raise ValueError("validation.frequency must be non-negative")
    if cfg.runtime.amp:
        raise ValueError("runtime.amp=true is not supported")
    activation = canonical_activation_name(cfg.model.activation)
    if activation == "elu" and not cfg.unsafe.allow_elu:
        raise ValueError("ELU is disabled by default for Hessian-based residual training")
    if activation == "relu" and not cfg.unsafe.allow_relu:
        raise ValueError("ReLU is disabled by default for Hessian-based residual training")
    if cfg.model.use_batch_mixing_layers:
        raise ValueError("batch-mixing layers are not allowed in the default implementation")

    resolve_device(cfg.runtime)
    resolve_dtype(cfg.runtime)
    if pde is not None:
        validate_parabolic_pde(pde)
        if pde.d != cfg.pde.d or float(pde.T) != float(cfg.pde.T):
            raise ValueError("ParabolicPDE d and T must match the experiment config")
        configured_x0 = (
            torch.tensor(cfg.pde.x0, dtype=pde.x0.dtype, device=pde.x0.device)
            if isinstance(cfg.pde.x0, list)
            else torch.full_like(pde.x0, float(cfg.pde.x0))
        )
        if not torch.equal(pde.x0, configured_x0):
            raise ValueError("ParabolicPDE x0 must match the experiment config")
        device = resolve_device(cfg.runtime)
        dtype = resolve_dtype(cfg.runtime)
        if pde.x0.device != device or pde.x0.dtype != dtype:
            raise ValueError(
                "ParabolicPDE x0 must use the configured runtime device and dtype"
            )
    elif cfg.pde.benchmark == "g_brownian":
        if cfg.derivative.driver_hessian_channel != "diagonal_full":
            raise ValueError(
                "G-Brownian driver depends on sum_k |Gamma_kk|; "
                "trace_hte/Hutchinson/random trace is not a valid backend."
            )
    else:
        raise ValueError(f"Unsupported benchmark: {cfg.pde.benchmark}")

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

    for name, value in (
        ("loss.lambda_E", cfg.loss.lambda_E),
        ("loss.lambda_G", cfg.loss.lambda_G),
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
        ):
            raise ValueError(f"{name} must be finite")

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

    x0_values = cfg.pde.x0 if isinstance(cfg.pde.x0, list) else [cfg.pde.x0]
    if isinstance(cfg.pde.x0, list) and len(cfg.pde.x0) != cfg.pde.d:
        raise ValueError("pde.x0 list length must equal pde.d")
    if not x0_values or any(
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        for value in x0_values
    ):
        raise ValueError("pde.x0 must contain only finite real values")


def runtime_log_fields(
    cfg: ExperimentConfig,
    device: torch.device,
    *,
    pde=None,
) -> dict[str, object]:
    train_global, train_device = effective_train_batch_sizes(cfg)
    val_global, val_device = effective_val_batch_sizes(cfg)
    fields = {
        "config/device_requested": cfg.runtime.device,
        "config/device_resolved": device.type,
        "config/cuda_available": torch.cuda.is_available(),
        "config/gpu_name": (
            torch.cuda.get_device_name(device)
            if device.type == "cuda" and torch.cuda.is_available()
            else None
        ),
        "config/cpu_threads": torch.get_num_threads(),
        "config/dtype": cfg.runtime.dtype,
        "config/torch_version": torch.__version__,
        "config/cuda_version": torch.version.cuda,
        "config/N": cfg.grid.N,
        "config/d": cfg.pde.d,
        "config/h": cfg.h,
        "config/global_batch_size": train_global,
        "config/device_batch_size": train_device,
        "config/val_global_batch_size": val_global,
        "config/val_device_batch_size": val_device,
        "config/validation_frequency": cfg.validation.frequency,
        "config/include_full_hessian_final": cfg.validation.include_full_hessian_final,
        "config/coordinate_chunk": cfg.derivative.coordinate_chunk,
        "config/time_block_size": cfg.derivative.time_block_size,
        "config/model_mode": cfg.model.mode,
        "config/space_time_ansatz": cfg.model.space_time_ansatz,
        "config/time_layer_layout": cfg.model.time_layer_layout,
        "config/initial_layer_mode": cfg.model.initial_layer_mode,
        "config/terminal_mode": cfg.loss.terminal_mode,
        "config/optimizer": cfg.train.optimizer,
        "config/lr": cfg.train.lr,
        "config/lr_schedule": [
            {"start_step": change.start_step, "lr": change.lr}
            for change in cfg.train.lr_schedule
        ],
        "config/derivative_backend": cfg.derivative.backend,
        "config/loss_trace_channel": cfg.derivative.loss_trace_channel,
        "config/amp": cfg.runtime.amp,
        "config/log_peak_memory": cfg.runtime.log_peak_memory,
        "config/activation": canonical_activation_name(cfg.model.activation),
        "config/unsafe_allow_elu": cfg.unsafe.allow_elu,
        "config/unsafe_allow_relu": cfg.unsafe.allow_relu,
        "config/seed_train": cfg.sampler.train_seed,
        "config/seed_val": cfg.sampler.val_seed,
        "config/pid": os.getpid(),
    }
    if pde is None or getattr(pde, "problem_id", None) == "g_brownian":
        fields.update(
            {
                "config/driver_hessian_channel": (
                    cfg.derivative.driver_hessian_channel
                ),
                "config/driver_z_channel": cfg.derivative.driver_z_channel,
                "config/case_file": cfg.pde.case_file,
                "config/case_seed": cfg.pde.case_seed,
                "config/case_num_modes": cfg.pde.num_modes,
                "config/case_phase_min_abs_sin": cfg.pde.phase_min_abs_sin,
                "config/diagonal_abs_coefficient": (
                    cfg.pde.diagonal_abs_coefficient
                ),
            }
        )
    if pde is not None:
        fields.update(
            {
                "config/problem_id": pde.problem_id,
                "config/problem_fingerprint": problem_fingerprint(pde),
                "config/effective_driver_gradient": (
                    pde.derivative_requirements.gradient
                ),
                "config/effective_driver_hessian_channel": (
                    pde.derivative_requirements.hessian.value
                ),
            }
        )
    return fields
