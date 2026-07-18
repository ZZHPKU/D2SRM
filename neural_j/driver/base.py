from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from torch import Tensor

from neural_j.derivative_backend.outputs import DerivativeBundle
from neural_j.problem.base import ParabolicPDE


@dataclass(frozen=True)
class DriverRequirements:
    need_diag: bool = True
    need_full_grad: bool = False


class Driver(Protocol):
    def required_channels(self) -> DriverRequirements:
        ...

    def __call__(
        self,
        t: Tensor | float,
        x: Tensor,
        y: Tensor,
        derivatives: DerivativeBundle,
        benchmark: ParabolicPDE,
    ) -> Tensor:
        ...
