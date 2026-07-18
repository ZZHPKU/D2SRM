from __future__ import annotations

from torch import Tensor

from neural_j.derivative_backend.outputs import DerivativeBundle
from neural_j.driver.base import DriverRequirements
from neural_j.problem.base import ParabolicPDE


class GBrownianDriver:
    def required_channels(self) -> DriverRequirements:
        return DriverRequirements(need_diag=True, need_full_grad=False)

    def __call__(
        self,
        t: Tensor | float,
        x: Tensor,
        y: Tensor,
        derivatives: DerivativeBundle,
        benchmark: ParabolicPDE,
    ) -> Tensor:
        if derivatives.diag_hessian is None:
            raise RuntimeError("G-Brownian driver requires full Hessian diagonal")
        return (
            benchmark.diagonal_abs_coefficient
            * derivatives.diag_hessian.abs().sum(dim=-1)
            - benchmark.source(t, x.detach())
        )
