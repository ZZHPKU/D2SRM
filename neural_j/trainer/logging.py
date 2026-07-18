from __future__ import annotations

import os

import torch

from neural_j.model.mlp import canonical_activation_name
from neural_j.pde.base import problem_fingerprint
from neural_j.pde.config import pde_config_log_fields
from neural_j.sampler.config import (
    effective_train_batch_sizes,
    effective_val_batch_sizes,
)
from neural_j.trainer.config import SolverConfig


class MetricLogger:
    def log(self, step: int, metrics: dict[str, object]) -> None:
        raise NotImplementedError


class ListLogger(MetricLogger):
    def __init__(self) -> None:
        self.records: list[dict[str, object]] = []

    def log(self, step: int, metrics: dict[str, object]) -> None:
        self.records.append({"step": step, **metrics})


def runtime_log_fields(
    cfg: SolverConfig,
    device: torch.device,
    *,
    pde=None,
) -> dict[str, object]:
    train_global, train_device = effective_train_batch_sizes(cfg.sampler)
    val_global, val_device = effective_val_batch_sizes(cfg.sampler)
    geometry = pde if pde is not None else cfg.pde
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
        "config/d": None if geometry is None else geometry.d,
        "config/h": (
            None if geometry is None else float(geometry.T) / cfg.grid.N
        ),
        "config/global_batch_size": train_global,
        "config/device_batch_size": train_device,
        "config/val_global_batch_size": val_global,
        "config/val_device_batch_size": val_device,
        "config/validation_frequency": cfg.validation.frequency,
        "config/include_full_hessian_final": (
            cfg.validation.include_full_hessian_final
        ),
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
        "config/amp": cfg.runtime.amp,
        "config/log_peak_memory": cfg.runtime.log_peak_memory,
        "config/activation": canonical_activation_name(cfg.model.activation),
        "config/unsafe_allow_elu": cfg.unsafe.allow_elu,
        "config/unsafe_allow_relu": cfg.unsafe.allow_relu,
        "config/seed_train": cfg.sampler.train_seed,
        "config/seed_val": cfg.sampler.val_seed,
        "config/pid": os.getpid(),
    }
    fields.update(pde_config_log_fields(cfg.pde))
    if pde is not None:
        fields.update(
            {
                "config/problem_id": pde.problem_id,
                "config/problem_fingerprint": problem_fingerprint(pde),
                "config/effective_derivative_gradient": (
                    pde.derivative_requirements.gradient
                ),
                "config/effective_derivative_hessian_channel": (
                    pde.derivative_requirements.hessian.value
                ),
            }
        )
    return fields


__all__ = ["ListLogger", "MetricLogger", "runtime_log_fields"]
