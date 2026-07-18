from __future__ import annotations

import math
from typing import Literal

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from neural_j.derivative_backend.outputs import TimeBlockDerivativeBundle
from neural_j.model.mlp import make_activation


InitialLayerMode = Literal["fixed_jet", "network"]


def _validate_actual_layer_ids(layer_ids: Tensor, N: int) -> None:
    valid = (layer_ids >= 0) & (layer_ids < N)
    message = f"layer_ids must be inside [0, {N - 1}]"
    if layer_ids.device.type == "cpu":
        if not bool(torch.all(valid)):
            raise ValueError(message)
    else:
        torch._assert_async(torch.all(valid), message)


class BatchedTimeLayerModel(nn.Module):
    """Time-indexed scalar MLPs stored in a stacked parameter layout."""

    def __init__(
        self,
        *,
        d: int,
        N: int,
        hidden_layers: int,
        width: int,
        activation: str = "centered_softplus",
        initial_layer_mode: InitialLayerMode = "fixed_jet",
        x0: Tensor | None = None,
    ) -> None:
        super().__init__()
        if d <= 0:
            raise ValueError("d must be positive")
        if N <= 0:
            raise ValueError("N must be positive")
        if hidden_layers < 0:
            raise ValueError("hidden_layers must be non-negative")
        if width <= 0:
            raise ValueError("width must be positive")
        if initial_layer_mode not in {"fixed_jet", "network"}:
            raise ValueError(f"unsupported initial_layer_mode: {initial_layer_mode}")

        self.d = int(d)
        self.N = int(N)
        self.hidden_layers = int(hidden_layers)
        self.width = int(width)
        self.activation_name = str(activation)
        self.initial_layer_mode: InitialLayerMode = initial_layer_mode
        self.activation = make_activation(activation)

        factory_kwargs: dict[str, object] = {}
        if self.initial_layer_mode == "fixed_jet":
            if x0 is None:
                raise ValueError("x0 is required for initial_layer_mode='fixed_jet'")
            if not torch.is_tensor(x0):
                raise TypeError("x0 must be a Tensor")
            if x0.shape != (self.d,):
                raise ValueError(f"x0 must have shape ({self.d},), got {tuple(x0.shape)}")
            if not x0.is_floating_point():
                raise TypeError("x0 must use a floating-point dtype")
            self.register_buffer("x0", x0.detach().clone())
            factory_kwargs = {"device": x0.device, "dtype": x0.dtype}
            self.y0 = nn.Parameter(torch.zeros((), **factory_kwargs))
            self.z0 = nn.Parameter(torch.zeros(self.d, **factory_kwargs))
            self.raw_A0 = nn.Parameter(torch.zeros(self.d, self.d, **factory_kwargs))
            layer_count = self.N - 1
        else:
            if x0 is not None:
                raise ValueError("x0 must be None for initial_layer_mode='network'")
            layer_count = self.N

        layer_shapes: list[tuple[int, int]] = []
        in_features = self.d
        for _ in range(self.hidden_layers):
            layer_shapes.append((self.width, in_features))
            in_features = self.width
        layer_shapes.append((1, in_features))

        self.weights = nn.ParameterList()
        self.biases = nn.ParameterList()
        for out_features, in_features in layer_shapes:
            weight = nn.Parameter(
                torch.empty(layer_count, out_features, in_features, **factory_kwargs)
            )
            bias = nn.Parameter(torch.empty(layer_count, out_features, **factory_kwargs))
            self.weights.append(weight)
            self.biases.append(bias)
            self._reset_stacked_linear(weight, bias)

    @staticmethod
    def _reset_stacked_linear(weight: Tensor, bias: Tensor) -> None:
        with torch.no_grad():
            for layer_id in range(weight.shape[0]):
                nn.init.kaiming_uniform_(weight[layer_id], a=math.sqrt(5.0))
                fan_in = weight.shape[-1]
                bound = 1.0 / math.sqrt(fan_in) if fan_in > 0 else 0.0
                nn.init.uniform_(bias[layer_id], -bound, bound)

    @property
    def network_layer_count(self) -> int:
        return self.N - 1 if self.initial_layer_mode == "fixed_jet" else self.N

    def initial_params(self) -> tuple[Tensor, Tensor, Tensor]:
        if self.initial_layer_mode != "fixed_jet":
            raise RuntimeError("initial_params is only available in fixed_jet mode")
        A0 = 0.5 * (self.raw_A0 + self.raw_A0.transpose(-1, -2))
        return self.y0, self.z0, A0

    def _initial_values(self, x: Tensor) -> Tensor:
        y0, z0, A0 = self.initial_params()
        dx = x - self.x0
        return y0 + (dx * z0).sum(dim=-1) + 0.5 * ((dx @ A0) * dx).sum(dim=-1)

    def value_for_parameter_index(self, parameter_index: Tensor, x_one: Tensor) -> Tensor:
        """Evaluate one stacked MLP using a transform-compatible scalar index.

        ``parameter_index`` is the raw stacked index, not the actual time index.
        The caller must map fixed-jet time layer ``i > 0`` to ``i - 1``. This
        method intentionally contains no data-dependent Python control flow so
        it can be nested directly inside ``torch.func.vmap`` and ``grad``.
        """

        hidden = x_one
        final_depth = len(self.weights) - 1
        for depth, (weight, bias) in enumerate(zip(self.weights, self.biases)):
            selected_weight = F.embedding(
                parameter_index,
                weight.reshape(weight.shape[0], -1),
            ).reshape(weight.shape[1:])
            selected_bias = F.embedding(parameter_index, bias)
            hidden = torch.matmul(selected_weight, hidden) + selected_bias
            if depth != final_depth:
                hidden = self.activation(hidden)
        return hidden.squeeze(-1)

    def _values_for_parameter_indices(self, parameter_indices: Tensor, x: Tensor) -> Tensor:
        hidden = x
        final_depth = len(self.weights) - 1
        for depth, (weight, bias) in enumerate(zip(self.weights, self.biases)):
            selected_weight = torch.index_select(weight, 0, parameter_indices)
            selected_bias = torch.index_select(bias, 0, parameter_indices)
            hidden = torch.einsum("lbi,loi->lbo", hidden, selected_weight)
            hidden = hidden + selected_bias.unsqueeze(1)
            if depth != final_depth:
                hidden = self.activation(hidden)
        return hidden.squeeze(-1)

    def value_at(self, i: int, x: Tensor) -> Tensor:
        if not isinstance(i, int):
            raise TypeError("time layer index must be an int")
        if not 0 <= i < self.N:
            raise ValueError(f"time layer {i} is outside [0, {self.N - 1}]")
        if x.ndim != 2 or x.shape[-1] != self.d:
            raise ValueError(f"x must have shape [B, {self.d}], got {tuple(x.shape)}")
        if self.initial_layer_mode == "fixed_jet" and i == 0:
            return self._initial_values(x)
        parameter_index = i - 1 if self.initial_layer_mode == "fixed_jet" else i
        index = torch.tensor(parameter_index, device=x.device, dtype=torch.long)
        return torch.vmap(self.value_for_parameter_index, in_dims=(None, 0))(index, x)

    def values_at_layers(self, layer_ids: Tensor, x: Tensor) -> Tensor:
        if layer_ids.ndim != 1:
            raise ValueError(f"layer_ids must have shape [L], got {tuple(layer_ids.shape)}")
        if layer_ids.dtype != torch.long:
            raise TypeError("layer_ids must have dtype torch.long")
        if x.ndim != 3 or x.shape[0] != layer_ids.shape[0] or x.shape[-1] != self.d:
            raise ValueError(
                f"x must have shape [L, B, {self.d}] with L={layer_ids.shape[0]}, "
                f"got {tuple(x.shape)}"
            )
        if layer_ids.device != x.device:
            raise ValueError("layer_ids and x must be on the same device")
        if layer_ids.numel() == 0:
            return x.new_empty((0, x.shape[1]))
        _validate_actual_layer_ids(layer_ids, self.N)

        if self.initial_layer_mode == "network":
            return self._values_for_parameter_indices(layer_ids, x)

        initial_values = self._initial_values(x)
        if self.network_layer_count == 0:
            return initial_values
        network_ids = torch.clamp_min(layer_ids - 1, 0)
        network_values = self._values_for_parameter_indices(network_ids, x)
        return torch.where((layer_ids == 0).reshape(-1, 1), initial_values, network_values)

    def network_values_at_layers(self, layer_ids: Tensor, x: Tensor) -> Tensor:
        """Evaluate a block known to contain ordinary network layers only."""
        if layer_ids.ndim != 1 or layer_ids.dtype != torch.long:
            raise ValueError("layer_ids must be a one-dimensional torch.long tensor")
        if x.ndim != 3 or x.shape[:1] != layer_ids.shape or x.shape[-1] != self.d:
            raise ValueError(f"x must have shape [L, B, {self.d}]")
        if layer_ids.device != x.device:
            raise ValueError("layer_ids and x must be on the same device")
        _validate_actual_layer_ids(layer_ids, self.N)
        if self.initial_layer_mode == "fixed_jet":
            valid = layer_ids > 0
            message = "fixed_jet network layers must have actual layer ids in [1, N-1]"
            if layer_ids.device.type == "cpu":
                if not bool(torch.all(valid)):
                    raise ValueError(message)
            else:
                torch._assert_async(torch.all(valid), message)
            parameter_indices = layer_ids - 1
        else:
            parameter_indices = layer_ids
        return self._values_for_parameter_indices(parameter_indices, x)

    def initial_derivatives(self, x: Tensor, delta: Tensor) -> TimeBlockDerivativeBundle:
        if self.initial_layer_mode != "fixed_jet":
            raise RuntimeError("initial_derivatives is only available in fixed_jet mode")
        if x.ndim != 3 or x.shape[-1] != self.d:
            raise ValueError(f"x must have shape [L, B, {self.d}], got {tuple(x.shape)}")
        if delta.shape != x.shape:
            raise ValueError("delta must have the same shape as x")

        y0, z0, A0 = self.initial_params()
        dx = x - self.x0
        y = y0 + (dx * z0).sum(dim=-1) + 0.5 * ((dx @ A0) * dx).sum(dim=-1)
        grad_x = z0 + dx @ A0
        delta_frozen = delta.detach()
        d1_delta = (grad_x * delta_frozen).sum(dim=-1)
        A_delta = delta_frozen @ A0
        d2_delta = (A_delta * delta_frozen).sum(dim=-1)
        diagonal = torch.diagonal(A0).reshape(1, 1, self.d).expand_as(x)
        trace = diagonal.sum(dim=-1)
        full_hessian = A0.reshape(1, 1, self.d, self.d).expand(
            *x.shape[:2], self.d, self.d
        )
        return TimeBlockDerivativeBundle(
            y=y,
            grad_x=grad_x,
            d1_delta=d1_delta,
            d2_delta=d2_delta,
            diag_hessian=diagonal,
            trace=trace,
            full_hessian=full_hessian,
        )
