from __future__ import annotations

from dataclasses import dataclass


@dataclass
class SamplerConfig:
    global_batch_size: int
    device_batch_size: int | None
    val_global_batch_size: int
    val_device_batch_size: int | None
    train_seed: int
    val_seed: int


@dataclass
class GridConfig:
    N: int


def validate_grid_config(cfg: GridConfig) -> None:
    if isinstance(cfg.N, bool) or not isinstance(cfg.N, int) or cfg.N <= 0:
        raise ValueError("grid.N must be a positive integer")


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
    device_size = (
        global_size
        if requested_device_size is None
        else min(requested_device_size, global_size)
    )
    return global_size, device_size


def effective_train_batch_sizes(cfg: SamplerConfig) -> tuple[int, int]:
    return _effective_batch_sizes(
        global_size=cfg.global_batch_size,
        requested_device_size=cfg.device_batch_size,
        label="train",
    )


def effective_val_batch_sizes(cfg: SamplerConfig) -> tuple[int, int]:
    return _effective_batch_sizes(
        global_size=cfg.val_global_batch_size,
        requested_device_size=cfg.val_device_batch_size,
        label="validation",
    )


def validate_sampler_config(cfg: SamplerConfig) -> None:
    effective_train_batch_sizes(cfg)
    effective_val_batch_sizes(cfg)
    if cfg.train_seed == cfg.val_seed:
        raise ValueError("train_seed and val_seed must differ")


def microbatch_sizes(global_size: int, device_size: int) -> list[int]:
    if global_size <= 0 or device_size <= 0:
        raise ValueError("batch sizes must be positive")
    effective_device_size = min(device_size, global_size)
    count, tail = divmod(global_size, effective_device_size)
    return [effective_device_size] * count + ([tail] if tail else [])


__all__ = [
    "GridConfig",
    "SamplerConfig",
    "effective_train_batch_sizes",
    "effective_val_batch_sizes",
    "microbatch_sizes",
    "validate_grid_config",
    "validate_sampler_config",
]
