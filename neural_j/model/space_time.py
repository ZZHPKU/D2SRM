from __future__ import annotations

import torch
from torch import Tensor, nn

from neural_j.model.mlp import ScalarMLP, canonical_activation_name
from neural_j.pde.base import problem_fingerprint
from neural_j.utilities.time_input import broadcast_time_vector


class SpaceTimeModel(nn.Module):
    ansatz = "plain"

    def __init__(
        self,
        *,
        d: int,
        hidden_layers: int,
        width: int,
        activation: str = "centered_softplus",
    ) -> None:
        super().__init__()
        self.d = int(d)
        self.hidden_layers = int(hidden_layers)
        self.width = int(width)
        self.activation_name = canonical_activation_name(activation)
        self.net = ScalarMLP(self.d + 1, hidden_layers, width, activation)

    def network_value_at(self, t: Tensor | float, x: Tensor) -> Tensor:
        if x.ndim != 2 or x.shape[1] != self.d:
            raise ValueError(
                f"x must have shape [B, {self.d}], got {tuple(x.shape)}"
            )
        t_vector = broadcast_time_vector(t, x, detach=True)
        return self.net(torch.cat([t_vector[:, None], x], dim=-1))

    def value_at(self, t: Tensor | float, x: Tensor) -> Tensor:
        return self.network_value_at(t, x)


class FunctionalTerminalCondition(nn.Module):
    """Generic hard-terminal adapter with torch.func derivative fallback."""

    def __init__(self, pde) -> None:
        super().__init__()
        self.d = int(pde.d)
        self.T = float(pde.T)
        self.problem_fingerprint = problem_fingerprint(pde)
        self.case_fingerprint = self.problem_fingerprint
        object.__setattr__(self, "_pde", pde)

    def terminal_value(self, x: Tensor) -> Tensor:
        return self._pde.terminal(x)


class HardTerminalSpaceTimeModel(SpaceTimeModel):
    ansatz = "hard_terminal"

    def __init__(
        self,
        *,
        free_network: SpaceTimeModel,
        T: float,
        terminal_condition: nn.Module,
    ) -> None:
        nn.Module.__init__(self)
        if type(free_network) is not SpaceTimeModel:
            raise TypeError("free_network must be a plain SpaceTimeModel")
        self.d = free_network.d
        self.hidden_layers = free_network.hidden_layers
        self.width = free_network.width
        self.activation_name = free_network.activation_name
        self.net = free_network.net
        self.T = float(T)
        self.terminal_condition = terminal_condition
        self._validate_construction_contract()
        fingerprint = getattr(
            terminal_condition,
            "problem_fingerprint",
            getattr(terminal_condition, "case_fingerprint", None),
        )
        self.problem_fingerprint = str(fingerprint)
        self.case_fingerprint = self.problem_fingerprint

    def _validate_construction_contract(self) -> None:
        if self.T <= 0:
            raise ValueError("hard-terminal model T must be positive")
        if not isinstance(self.terminal_condition, nn.Module):
            raise TypeError("terminal_condition must be an nn.Module")
        if getattr(self.terminal_condition, "d", None) != self.d:
            raise ValueError("terminal condition d must match model d")
        if getattr(self.terminal_condition, "T", None) != self.T:
            raise ValueError("terminal condition T must match model T")
        fingerprint = getattr(
            self.terminal_condition,
            "problem_fingerprint",
            getattr(self.terminal_condition, "case_fingerprint", None),
        )
        if not isinstance(fingerprint, str) or not fingerprint:
            raise ValueError("terminal condition must provide a problem fingerprint")

        parameters = tuple(self.net.parameters())
        if not parameters:
            raise ValueError("free network must contain parameters")
        network_device = parameters[0].device
        network_dtype = parameters[0].dtype
        if any(
            parameter.device != network_device or parameter.dtype != network_dtype
            for parameter in parameters
        ):
            raise ValueError("free network parameters must share a device and dtype")
        terminal_tensors = (
            tuple(self.terminal_condition.parameters())
            + tuple(self.terminal_condition.buffers())
        )
        if any(
            value.device != network_device or value.dtype != network_dtype
            for value in terminal_tensors
        ):
            raise ValueError(
                "free network and terminal condition must share a device and dtype"
            )

    def value_at(self, t: Tensor | float, x: Tensor) -> Tensor:
        t_vector = broadcast_time_vector(t, x, detach=True)
        tau = t_vector / self.T
        terminal = self.terminal_condition.terminal_value(x)
        network = self.network_value_at(t_vector, x)
        expected_shape = (x.shape[0],)
        if terminal.shape != expected_shape:
            raise ValueError(
                f"terminal value must have shape {expected_shape}, got {tuple(terminal.shape)}"
            )
        if network.shape != expected_shape:
            raise ValueError(
                f"network value must have shape {expected_shape}, got {tuple(network.shape)}"
            )
        return tau * terminal + (1.0 - tau) * network
