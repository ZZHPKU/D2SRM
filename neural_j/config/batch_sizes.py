from __future__ import annotations

from neural_j.config.schema import ExperimentConfig


def _effective_batch_sizes(
    *,
    global_size: int,
    requested_device_size: int | None,
    label: str,
) -> tuple[int, int]:
    if global_size <= 0:
        raise ValueError(f"{label} global batch size must be positive")
    if requested_device_size is not None and requested_device_size <= 0:
        raise ValueError(f"{label} device batch size must be positive or None")
    device_size = global_size if requested_device_size is None else min(requested_device_size, global_size)
    return global_size, device_size


def effective_train_batch_sizes(cfg: ExperimentConfig) -> tuple[int, int]:
    return _effective_batch_sizes(
        global_size=cfg.sampler.global_batch_size,
        requested_device_size=cfg.sampler.device_batch_size,
        label="train",
    )


def effective_val_batch_sizes(cfg: ExperimentConfig) -> tuple[int, int]:
    return _effective_batch_sizes(
        global_size=cfg.sampler.val_global_batch_size,
        requested_device_size=cfg.sampler.val_device_batch_size,
        label="validation",
    )


def microbatch_sizes(global_size: int, device_size: int) -> list[int]:
    if global_size <= 0 or device_size <= 0:
        raise ValueError("batch sizes must be positive")
    effective_device_size = min(device_size, global_size)
    count, tail = divmod(global_size, effective_device_size)
    return [effective_device_size] * count + ([tail] if tail else [])
