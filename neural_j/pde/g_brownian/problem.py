"""Complete solver-facing definition of the paper G-Brownian problem.

``GBrownianPDE`` implements the solver contract and
``GBrownianSolutionOracle`` implements optional exact diagnostics. Frozen data
and analytic kernels live in the sibling ``case`` and ``derivatives`` modules.
"""

from __future__ import annotations

from torch import Tensor

from neural_j.pde.g_brownian.case import GBrownianCase
from neural_j.pde.g_brownian.derivatives import (
    GBrownianTerminalCondition,
    PreparedGBrownianExactDerivatives,
    g_brownian_coefficients_from_phase,
)
from neural_j.utilities.time_input import broadcast_time_vector
from neural_j.derivative_backend.outputs import DerivativeBundle
from neural_j.pde.base import (
    DerivativeRequirements,
    HessianChannel,
)


class GBrownianPDE:
    """Paper PDE with a diagonal-Hessian G-Brownian nonlinearity.

    The frozen case determines the terminal data and manufactured source. The
    solver consumes only this class's terminal, nonlinearity, geometry, and
    derivative requirements; exact error diagnostics belong to
    :class:`GBrownianSolutionOracle` below.
    """

    problem_id = "g_brownian"
    derivative_requirements = DerivativeRequirements(
        gradient=False,
        hessian=HessianChannel.DIAGONAL,
    )

    def __init__(
        self,
        *,
        d: int,
        T: float,
        x0: Tensor,
        case: GBrownianCase,
        diagonal_abs_coefficient: float | None = None,
    ) -> None:
        self.d = d
        self.T = float(T)
        self.x0 = x0.detach()
        self.canonical_case = GBrownianCase(
            w=case.w.detach().cpu().clone(),
            b=case.b.detach().cpu().clone(),
            v=case.v.detach().cpu().clone(),
            diagonal_abs_coefficient=case.diagonal_abs_coefficient,
        )
        object.__setattr__(self.canonical_case, "fingerprint", case.fingerprint)
        self.case = case.to(device=x0.device, dtype=x0.dtype)
        if self.case.d != self.d:
            raise ValueError("case dimension must match PDE d")
        if self.T <= 0:
            raise ValueError("PDE T must be positive")
        configured_coefficient = (
            case.diagonal_abs_coefficient
            if diagonal_abs_coefficient is None
            else float(diagonal_abs_coefficient)
        )
        if configured_coefficient != case.diagonal_abs_coefficient:
            raise ValueError(
                "configured diagonal_abs_coefficient does not match the frozen case"
            )
        self.diagonal_abs_coefficient = case.diagonal_abs_coefficient
        self.case_fingerprint = case.fingerprint
        self.problem_fingerprint = case.fingerprint
        self._w_square = self.case.w.square()

    def _prepare_exact_derivatives(
        self, t: Tensor | float, x: Tensor
    ) -> PreparedGBrownianExactDerivatives:
        coefficients = g_brownian_coefficients_from_phase(
            phase=self._phase(t, x),
            v=self.case.v,
        )
        return PreparedGBrownianExactDerivatives(
            coefficients=coefficients,
            w=self.case.w,
            w_square=self._w_square,
            diagonal_abs_coefficient=self.diagonal_abs_coefficient,
        )

    def _time_column(self, t: Tensor | float, x: Tensor) -> Tensor:
        return broadcast_time_vector(t, x, detach=True)[:, None]

    def _phase(self, t: Tensor | float, x: Tensor) -> Tensor:
        return (
            self._time_column(t, x)
            + self.case.b[None, :]
            + x @ self.case.w.transpose(0, 1)
        )

    def source(self, t: Tensor | float, x: Tensor) -> Tensor:
        return self._prepare_exact_derivatives(t, x.detach()).source().detach()

    def nonlinearity(
        self,
        t: Tensor | float,
        x: Tensor,
        y: Tensor,
        derivatives: DerivativeBundle,
    ) -> Tensor:
        del y
        if derivatives.diag_hessian is None:
            raise RuntimeError("G-Brownian nonlinearity requires the Hessian diagonal")
        return (
            self.diagonal_abs_coefficient
            * derivatives.diag_hessian.abs().sum(dim=-1)
            - self.source(t, x.detach())
        )

    def fingerprint(self) -> str:
        return self.problem_fingerprint

    def terminal(self, x: Tensor) -> Tensor:
        return self._prepare_exact_derivatives(self.T, x.detach()).value().detach()

    def terminal_grad(self, x: Tensor) -> Tensor:
        return self._prepare_exact_derivatives(self.T, x.detach()).gradient().detach()

    def terminal_condition(self) -> GBrownianTerminalCondition:
        return GBrownianTerminalCondition(
            d=self.d,
            T=self.T,
            case=self.case,
        )


class GBrownianSolutionOracle:
    """Exact manufactured solution used only by diagnostic evaluation."""

    def __init__(self, pde: GBrownianPDE) -> None:
        if not isinstance(pde, GBrownianPDE):
            raise TypeError("pde must be a GBrownianPDE")
        self._pde = pde
        self.d = pde.d
        self.T = pde.T
        self.problem_fingerprint = pde.problem_fingerprint

    def prepare_exact_derivatives(
        self, t: Tensor | float, x: Tensor
    ) -> PreparedGBrownianExactDerivatives:
        return self._pde._prepare_exact_derivatives(t, x)

    def exact_u(self, t: Tensor | float, x: Tensor) -> Tensor:
        return self.prepare_exact_derivatives(t, x).value()

    def exact_grad_u(self, t: Tensor | float, x: Tensor) -> Tensor:
        return self.prepare_exact_derivatives(t, x).gradient()

    def exact_hessian_u(self, t: Tensor | float, x: Tensor) -> Tensor:
        return self.prepare_exact_derivatives(t, x).full_hessian()

    def exact_hessian_rows(
        self,
        t: Tensor | float,
        x: Tensor,
        row_ids: Tensor,
    ) -> Tensor:
        return self.prepare_exact_derivatives(t, x).hessian_rows(row_ids)

    def exact_hessian_diag(self, t: Tensor | float, x: Tensor) -> Tensor:
        return self.prepare_exact_derivatives(t, x).hessian_diagonal()

    def exact_dt_u(self, t: Tensor | float, x: Tensor) -> Tensor:
        return self.prepare_exact_derivatives(t, x).dt()

    def exact_laplacian_u(self, t: Tensor | float, x: Tensor) -> Tensor:
        return self.prepare_exact_derivatives(t, x).laplacian()


__all__ = ["GBrownianPDE", "GBrownianSolutionOracle"]
