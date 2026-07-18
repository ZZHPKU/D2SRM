from __future__ import annotations

from typing import Protocol, TYPE_CHECKING

import torch
from torch import Tensor

from neural_j.derivative_backend.outputs import TimeBlockDerivativeBundle

if TYPE_CHECKING:
    from neural_j.model.batched_time_layers import BatchedTimeLayerModel
    from neural_j.model.space_time import SpaceTimeModel


class DerivativeBackend(Protocol):
    name: str

    def evaluate_time_block(
        self,
        model: SpaceTimeModel | BatchedTimeLayerModel,
        layer_ids: Tensor,
        t_block: Tensor,
        x_block: Tensor,
        delta_block: Tensor,
        *,
        training: bool = True,
        profiler=None,
        contiguous_start: int | None = None,
    ) -> TimeBlockDerivativeBundle: ...


def validate_time_block_inputs(
    *,
    model: object,
    layer_ids: Tensor,
    t_block: Tensor,
    x_block: Tensor,
    delta_block: Tensor,
) -> tuple[int, int, int]:
    if layer_ids.ndim != 1:
        raise ValueError(f"layer_ids must have shape [L], got {tuple(layer_ids.shape)}")
    if layer_ids.dtype != torch.long:
        raise TypeError("layer_ids must have dtype torch.long")
    if t_block.ndim != 1 or t_block.shape[0] != layer_ids.shape[0]:
        raise ValueError(f"t_block must have shape [{layer_ids.shape[0]}], got {tuple(t_block.shape)}")
    if x_block.ndim != 3:
        raise ValueError(f"x_block must have shape [L, B, d], got {tuple(x_block.shape)}")
    if delta_block.shape != x_block.shape:
        raise ValueError("delta_block must have the same shape as x_block")
    L, B, d = x_block.shape
    if L != layer_ids.shape[0]:
        raise ValueError("layer_ids and x_block must have the same time dimension")
    if L <= 0 or B <= 0 or d <= 0:
        raise ValueError("time block dimensions L, B, and d must be positive")
    model_d = getattr(model, "d", None)
    if model_d is None or int(model_d) != d:
        raise ValueError(f"model dimension {model_d!r} does not match x_block dimension {d}")
    if layer_ids.device != x_block.device:
        raise ValueError("layer_ids and x_block must be on the same device")
    if t_block.device != x_block.device or delta_block.device != x_block.device:
        raise ValueError("t_block, x_block, and delta_block must be on the same device")
    return L, B, d


def validate_layer_id_bounds(layer_ids: Tensor, *, upper_bound: int | None = None) -> None:
    valid = layer_ids >= 0
    if upper_bound is not None:
        valid = valid & (layer_ids < upper_bound)
        message = f"layer_ids must be inside [0, {upper_bound - 1}]"
    else:
        message = "layer_ids must be non-negative"
    if layer_ids.device.type == "cpu":
        if not bool(torch.all(valid)):
            raise ValueError(message)
    else:
        torch._assert_async(torch.all(valid), message)
