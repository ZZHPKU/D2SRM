from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class CenteredSoftplus(nn.Module):
    def __init__(self, beta: float = 1.0) -> None:
        super().__init__()
        self.beta = float(beta)
        self._offset = math.log(2.0) / self.beta

    def forward(self, x: Tensor) -> Tensor:
        return F.softplus(x, beta=self.beta) - self._offset


def canonical_activation_name(name: str) -> str:
    key = name.lower()
    if key in {"centered_softplus", "csp", "softplus"}:
        return "centered_softplus"
    if key in {"silu", "swish"}:
        return "silu"
    if key in {"tanh", "elu", "relu"}:
        return key
    raise ValueError(f"Unsupported activation: {name}")


def make_activation(name: str) -> nn.Module:
    key = canonical_activation_name(name)
    if key == "centered_softplus":
        return CenteredSoftplus(beta=1.0)
    if key == "tanh":
        return nn.Tanh()
    if key == "silu":
        return nn.SiLU()
    if key == "elu":
        return nn.ELU()
    if key == "relu":
        return nn.ReLU()
    raise AssertionError(f"unhandled canonical activation: {key}")


class ScalarMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_layers: int, width: int, activation: str) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        in_dim = input_dim
        for _ in range(hidden_layers):
            layers.append(nn.Linear(in_dim, width))
            layers.append(make_activation(activation))
            in_dim = width
        layers.append(nn.Linear(in_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x).squeeze(-1)
