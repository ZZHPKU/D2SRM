from __future__ import annotations

import torch
from torch import Tensor


def broadcast_time_vector(
    t: Tensor | float,
    x: Tensor,
    *,
    detach: bool,
) -> Tensor:
    if x.ndim != 2:
        raise ValueError("x must have shape [B, d]")
    batch_size = x.shape[0]
    if not torch.is_tensor(t):
        return torch.full(
            (batch_size,), float(t), device=x.device, dtype=x.dtype
        )
    value = t.to(device=x.device, dtype=x.dtype)
    if detach:
        value = value.detach()
    if value.ndim == 0:
        return value.expand(batch_size)
    if value.ndim == 1:
        if value.numel() == 1:
            return value.reshape(1).expand(batch_size)
        if value.numel() == batch_size:
            return value
    if value.shape == (batch_size, 1):
        return value[:, 0]
    raise ValueError(
        f"Cannot broadcast t with shape {tuple(value.shape)} to batch {batch_size}"
    )


def normalized_time_vector(t: Tensor | float, x: Tensor) -> Tensor:
    """Return detached per-point times with shape ``[B]``."""

    return broadcast_time_vector(t, x, detach=True)
