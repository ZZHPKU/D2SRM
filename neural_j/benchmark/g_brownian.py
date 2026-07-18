from __future__ import annotations

import torch
from torch import Tensor, nn

from neural_j.benchmark.case_store import (
    GBrownianCase,
    generate_g_brownian_case,
    load_case,
)
from neural_j.config.schema import PDEConfig
from neural_j.benchmark.g_brownian_modes import (
    PreparedGBrownianExactDerivatives,
    PreparedGBrownianSpatialDerivatives,
    g_brownian_coefficients_from_phase,
    g_brownian_mode_coefficients,
)
from neural_j.time_normalization import normalized_time_vector
from neural_j.derivative_backend.outputs import DerivativeBundle
from neural_j.problem.base import (
    DerivativeRequirements,
    HessianChannel,
    initial_state_tensor,
)


def x0_tensor(x0: list[float] | float, d: int, *, device: torch.device, dtype: torch.dtype) -> Tensor:
    """Compatibility alias for the original paper-facing helper."""

    return initial_state_tensor(x0, d, device=device, dtype=dtype)


class GBrownianPDE:
    problem_id = "g_brownian"
    derivative_requirements = DerivativeRequirements(
        gradient=False,
        hessian=HessianChannel.DIAGONAL,
    )
    required_hessian_channel = "diagonal_full"
    requires_trace_only = False
    requires_full_gradient = False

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
            raise ValueError("case dimension must match benchmark d")
        if self.T <= 0:
            raise ValueError("benchmark T must be positive")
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

    @classmethod
    def from_config(
        cls,
        cfg: PDEConfig,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> "GBrownianPDE":
        if cfg.case_file is None:
            case = generate_g_brownian_case(
                d=cfg.d,
                num_modes=cfg.num_modes,
                seed=cfg.case_seed,
                phase_min_abs_sin=cfg.phase_min_abs_sin,
                diagonal_abs_coefficient=cfg.diagonal_abs_coefficient,
                dtype=torch.float64,
            )
        else:
            case = load_case(cfg.case_file, dtype=torch.float64)
        return cls(
            d=cfg.d,
            T=cfg.T,
            x0=x0_tensor(cfg.x0, cfg.d, device=device, dtype=dtype),
            case=case,
            diagonal_abs_coefficient=cfg.diagonal_abs_coefficient,
        )

    def prepare_exact_derivatives(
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
        return normalized_time_vector(t, x)[:, None]

    def _phase(self, t: Tensor | float, x: Tensor) -> Tensor:
        return (
            self._time_column(t, x)
            + self.case.b[None, :]
            + x @ self.case.w.transpose(0, 1)
        )

    def exact_u(self, t: Tensor | float, x: Tensor) -> Tensor:
        return self.prepare_exact_derivatives(t, x).value()

    def exact_grad_u(self, t: Tensor | float, x: Tensor) -> Tensor:
        return self.prepare_exact_derivatives(t, x).gradient()

    def exact_hessian_u(self, t: Tensor | float, x: Tensor) -> Tensor:
        return self.prepare_exact_derivatives(t, x).full_hessian()

    def exact_hessian_rows(self, t: Tensor | float, x: Tensor, row_ids: Tensor) -> Tensor:
        return self.prepare_exact_derivatives(t, x).hessian_rows(row_ids)

    def exact_hessian_diag(self, t: Tensor | float, x: Tensor) -> Tensor:
        return self.prepare_exact_derivatives(t, x).hessian_diagonal()

    def exact_dt_u(self, t: Tensor | float, x: Tensor) -> Tensor:
        return self.prepare_exact_derivatives(t, x).dt()

    def exact_laplacian_u(self, t: Tensor | float, x: Tensor) -> Tensor:
        return self.prepare_exact_derivatives(t, x).laplacian()

    def source(self, t: Tensor | float, x: Tensor) -> Tensor:
        return self.prepare_exact_derivatives(t, x.detach()).source().detach()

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
        return self.prepare_exact_derivatives(self.T, x.detach()).value().detach()

    def terminal_grad(self, x: Tensor) -> Tensor:
        return self.prepare_exact_derivatives(self.T, x.detach()).gradient().detach()

    def terminal_condition(self) -> "GBrownianTerminalCondition":
        return GBrownianTerminalCondition(
            d=self.d,
            T=self.T,
            case=self.case,
        )


class GBrownianTerminalCondition(nn.Module):
    _CASE_BUFFER_NAMES = ("w", "b", "v", "w_square")

    def __init__(self, *, d: int, T: float, case: GBrownianCase) -> None:
        super().__init__()
        self.d = int(d)
        self.T = float(T)
        if self.d <= 0:
            raise ValueError("terminal condition d must be positive")
        if self.T <= 0:
            raise ValueError("terminal condition T must be positive")
        if case.d != self.d:
            raise ValueError("case dimension must match terminal condition d")
        self.case_fingerprint = case.fingerprint
        self.problem_fingerprint = case.fingerprint
        self.register_buffer("w", case.w.detach().clone(), persistent=False)
        self.register_buffer("b", case.b.detach().clone(), persistent=False)
        self.register_buffer("v", case.v.detach().clone(), persistent=False)
        self.register_buffer("w_square", case.w.detach().square(), persistent=False)
        self._capture_buffer_versions()

    def _capture_buffer_versions(self) -> None:
        self._case_buffer_versions = {
            name: int(getattr(self, name)._version) for name in self._CASE_BUFFER_NAMES
        }

    def validate_integrity(self) -> None:
        for name, expected_version in self._case_buffer_versions.items():
            if int(getattr(self, name)._version) != expected_version:
                raise RuntimeError(
                    f"terminal condition case buffer {name!r} was mutated in place"
                )

    def _apply(self, fn, recurse: bool = True):
        self.validate_integrity()
        result = super()._apply(fn, recurse=recurse)
        self._capture_buffer_versions()
        return result

    def _coefficients(self, x: Tensor):
        self.validate_integrity()
        return g_brownian_mode_coefficients(
            t=self.T,
            x=x,
            w=self.w,
            b=self.b,
            v=self.v,
        )

    def terminal_value(self, x: Tensor) -> Tensor:
        coefficients = self._coefficients(x)
        return -coefficients.c.sum(dim=-1)

    def prepare_terminal_derivatives(
        self, x: Tensor
    ) -> PreparedGBrownianSpatialDerivatives:
        x_points = x.detach()
        return PreparedGBrownianSpatialDerivatives(
            coefficients=self._coefficients(x_points),
            w=self.w,
            w_square=self.w_square,
        )


class GBrownianSolutionOracle:
    """Exact manufactured solution, separated from the solver PDE contract."""

    def __init__(self, problem: GBrownianPDE) -> None:
        if not isinstance(problem, GBrownianPDE):
            raise TypeError("problem must be a GBrownianPDE")
        self._problem = problem
        self.d = problem.d
        self.T = problem.T
        self.problem_fingerprint = problem.problem_fingerprint

    def prepare_exact_derivatives(self, t: Tensor | float, x: Tensor):
        return self._problem.prepare_exact_derivatives(t, x)

    def exact_u(self, t: Tensor | float, x: Tensor) -> Tensor:
        return self._problem.exact_u(t, x)

    def exact_grad_u(self, t: Tensor | float, x: Tensor) -> Tensor:
        return self._problem.exact_grad_u(t, x)

    def exact_hessian_u(self, t: Tensor | float, x: Tensor) -> Tensor:
        return self._problem.exact_hessian_u(t, x)

    def exact_hessian_rows(
        self, t: Tensor | float, x: Tensor, row_ids: Tensor
    ) -> Tensor:
        return self._problem.exact_hessian_rows(t, x, row_ids)

    def exact_hessian_diag(self, t: Tensor | float, x: Tensor) -> Tensor:
        return self._problem.exact_hessian_diag(t, x)


G_BrownianBenchmark = GBrownianPDE
