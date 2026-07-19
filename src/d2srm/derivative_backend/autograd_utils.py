from __future__ import annotations

import torch
from torch import Tensor


def make_local_leaf(x_raw: Tensor) -> Tensor:
    return x_raw.detach().clone().requires_grad_(True)


def safe_grad(
    output: Tensor,
    x: Tensor,
    *,
    create_graph: bool,
    retain_graph: bool,
) -> Tensor:
    if not torch.is_tensor(output) or not output.requires_grad:
        return torch.zeros_like(x)
    target = output if output.ndim == 0 else output.sum()
    grad = torch.autograd.grad(
        target,
        x,
        create_graph=create_graph,
        retain_graph=retain_graph,
        allow_unused=True,
    )[0]
    if grad is None:
        return torch.zeros_like(x)
    return grad
