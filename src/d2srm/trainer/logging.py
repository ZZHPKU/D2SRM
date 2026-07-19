from __future__ import annotations

import math
import os
import sys
from typing import TextIO

import torch

from d2srm.model.mlp import canonical_activation_name
from d2srm.pde.base import problem_fingerprint
from d2srm.pde.config import pde_config_log_fields
from d2srm.sampler.config import (
    effective_train_batch_sizes,
    effective_val_batch_sizes,
)
from d2srm.trainer.config import SolverConfig


class MetricLogger:
    def log(self, step: int, metrics: dict[str, object]) -> None:
        raise NotImplementedError


class ListLogger(MetricLogger):
    def __init__(self) -> None:
        self.records: list[dict[str, object]] = []

    def log(self, step: int, metrics: dict[str, object]) -> None:
        self.records.append({"step": step, **metrics})


class ConsoleLogger(MetricLogger):
    """Print a compact view of training events while history keeps full records."""

    def __init__(
        self,
        *,
        total_steps: int,
        train_frequency: int | None,
        prefix: str | None = None,
        stream: TextIO | None = None,
    ) -> None:
        if isinstance(total_steps, bool) or not isinstance(total_steps, int):
            raise TypeError("total_steps must be an integer")
        if total_steps < 0:
            raise ValueError("total_steps must be non-negative")
        if train_frequency is not None and (
            isinstance(train_frequency, bool)
            or not isinstance(train_frequency, int)
            or train_frequency <= 0
        ):
            raise ValueError("train_frequency must be positive or null")
        if prefix is not None and (not isinstance(prefix, str) or not prefix.strip()):
            raise TypeError("prefix must be a non-empty string or null")
        self.total_steps = total_steps
        self.train_frequency = train_frequency
        self.prefix = prefix.strip() if prefix is not None else None
        self.stream = sys.stderr if stream is None else stream
        self._resume_step: int | None = None

    def _tag(self, event: str) -> str:
        prefix = f"[{self.prefix}]" if self.prefix is not None else ""
        return f"{prefix}[{event}]"

    @staticmethod
    def _finite_number(metrics: dict[str, object], key: str) -> float | None:
        value = metrics.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        normalized = float(value)
        return normalized if math.isfinite(normalized) else None

    def _write(self, event: str, fields: list[str]) -> None:
        print(self._tag(event), *fields, file=self.stream, flush=True)

    def _log_run_start(self, metrics: dict[str, object]) -> None:
        fields = [f"steps={self.total_steps}"]
        for key, label in (
            ("config/device_resolved", "device"),
            ("config/dtype", "dtype"),
            ("config/global_batch_size", "train_batch"),
            ("config/device_batch_size", "train_device_batch"),
            ("config/val_global_batch_size", "validation_batch"),
            ("config/val_device_batch_size", "validation_device_batch"),
        ):
            value = metrics.get(key)
            if value is not None:
                fields.append(f"{label}={value}")
        self._write("run", fields)

    def _should_log_train(self, step: int) -> bool:
        if step in {1, self.total_steps}:
            return True
        if self._resume_step is not None and step == self._resume_step + 1:
            return True
        return self.train_frequency is not None and step % self.train_frequency == 0

    def _log_train(self, step: int, metrics: dict[str, object]) -> None:
        if not self._should_log_train(step):
            return
        fields = [f"step={step}/{self.total_steps}"]
        for key, label, format_spec in (
            ("train/total_loss", "loss", ".6e"),
            ("train/lr", "lr", ".3e"),
            ("runtime/train_step_seconds", "time", ".3f"),
            ("runtime/train_paths_per_sec", "paths_per_s", ".1f"),
        ):
            value = self._finite_number(metrics, key)
            if value is not None:
                suffix = "s" if key == "runtime/train_step_seconds" else ""
                fields.append(f"{label}={value:{format_spec}}{suffix}")
        self._write("train", fields)

    def _log_validation(self, step: int, metrics: dict[str, object]) -> None:
        kind = metrics.get("runtime/validation_kind", "validation")
        event = f"validation:{kind}" if isinstance(kind, str) else "validation"
        fields = [f"step={step}/{self.total_steps}"]
        for key, label in (
            ("val/total_loss", "loss"),
            ("val/RelRMSE_u", "rel_rmse_u"),
            ("val/RelRMSE_grad", "rel_rmse_grad"),
            ("val/RelRMSE_hessian_diag", "rel_rmse_hessian_diag"),
            ("val/RelRMSE_hessian_full", "rel_rmse_hessian_full"),
        ):
            value = self._finite_number(metrics, key)
            if value is not None:
                fields.append(f"{label}={value:.6e}")
        self._write(event, fields)

    def log(self, step: int, metrics: dict[str, object]) -> None:
        event = metrics.get("event")
        if event == "run_start":
            self._log_run_start(metrics)
        elif event == "resume":
            self._resume_step = step
            checkpoint = metrics.get("runtime/parent_checkpoint")
            fields = [f"step={step}/{self.total_steps}"]
            if isinstance(checkpoint, str):
                fields.append(f"checkpoint={os.path.basename(checkpoint)}")
            self._write("resume", fields)
        elif event == "lr_change":
            before = self._finite_number(metrics, "train/lr_before")
            after = self._finite_number(metrics, "train/lr_after")
            fields = [f"step={step}/{self.total_steps}"]
            if before is not None and after is not None:
                fields.append(f"lr={before:.3e}->{after:.3e}")
            self._write("lr", fields)
        elif event == "train":
            self._log_train(step, metrics)
        elif event == "validation":
            self._log_validation(step, metrics)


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


__all__ = ["ConsoleLogger", "ListLogger", "MetricLogger", "runtime_log_fields"]
