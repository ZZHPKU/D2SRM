from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Protocol

import torch
from torch import Tensor

from neural_j.derivative_backend.outputs import DerivativeBundle


class HessianChannel(str, Enum):
    """Largest Hessian representation needed by a PDE nonlinearity."""

    TRACE = "trace"
    DIAGONAL = "diagonal"
    FULL = "full"

    @property
    def rank(self) -> int:
        return {
            HessianChannel.TRACE: 0,
            HessianChannel.DIAGONAL: 1,
            HessianChannel.FULL: 2,
        }[self]

    def includes(self, other: "HessianChannel") -> bool:
        return self.rank >= other.rank


@dataclass(frozen=True)
class DerivativeRequirements:
    """Derivative channels consumed by ``ParabolicPDE.nonlinearity``.

    The D2SRM residual independently requires a gradient contraction, a Hessian
    quadratic form, and the Hessian trace. These flags describe only the
    additional materialized channels passed to the PDE nonlinearity.
    """

    gradient: bool = False
    hessian: HessianChannel = HessianChannel.TRACE

    def __post_init__(self) -> None:
        if not isinstance(self.gradient, bool):
            raise TypeError("derivative requirement gradient must be bool")
        if not isinstance(self.hessian, HessianChannel):
            raise TypeError("derivative requirement hessian must be a HessianChannel")


class ParabolicPDE(Protocol):
    """Terminal-value PDE supported by the D2SRM Brownian residual.

    Implementations define

        d_t u + 0.5 Delta u + f(t, x, u, grad u, Hess u) = 0,
        u(T, x) = g(x),

    on ``[0, T] x R^d``. The solver fixes the reference process to
    ``X_t = x0 + W_t`` and does not abstract the sampler.
    """

    problem_id: str
    d: int
    T: float
    x0: Tensor
    derivative_requirements: DerivativeRequirements

    def terminal(self, x: Tensor) -> Tensor:
        ...

    def terminal_grad(self, x: Tensor) -> Tensor:
        ...

    def nonlinearity(
        self,
        t: Tensor | float,
        x: Tensor,
        y: Tensor,
        derivatives: DerivativeBundle,
    ) -> Tensor:
        ...

    def fingerprint(self) -> str:
        ...


class SolutionOracle(Protocol):
    """Optional exact solution used only for diagnostic error metrics."""

    problem_fingerprint: str
    d: int
    T: float

    def exact_u(self, t: Tensor | float, x: Tensor) -> Tensor:
        ...

    def exact_grad_u(self, t: Tensor | float, x: Tensor) -> Tensor:
        ...

    def exact_hessian_u(self, t: Tensor | float, x: Tensor) -> Tensor:
        ...

    def exact_hessian_rows(
        self,
        t: Tensor | float,
        x: Tensor,
        row_ids: Tensor,
    ) -> Tensor:
        ...


class PreparedTerminalDerivatives(Protocol):
    point_count: int
    d: int

    def value(self) -> Tensor:
        ...

    def gradient(self) -> Tensor:
        ...

    def quadratic_directional_hessian(self, delta: Tensor) -> Tensor:
        ...

    def trace(self) -> Tensor:
        ...

    def hessian_diagonal(self) -> Tensor:
        ...

    def hessian_rows(self, row_ids: Tensor) -> Tensor:
        ...


def initial_state_tensor(
    x0: list[float] | float,
    d: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> Tensor:
    if isinstance(x0, list):
        if len(x0) != d:
            raise ValueError("x0 list length must equal d")
        return torch.tensor(x0, device=device, dtype=dtype)
    return torch.full((d,), float(x0), device=device, dtype=dtype)


def problem_fingerprint(problem: object) -> str:
    provider = getattr(problem, "fingerprint", None)
    if callable(provider):
        value = provider()
    else:
        value = getattr(
            problem,
            "problem_fingerprint",
            getattr(problem, "case_fingerprint", None),
        )
    if not isinstance(value, str) or not value:
        raise ValueError("ParabolicPDE must provide a non-empty fingerprint")
    return value


def validate_parabolic_pde(problem: object) -> None:
    problem_id = getattr(problem, "problem_id", None)
    if not isinstance(problem_id, str) or not problem_id:
        raise ValueError("ParabolicPDE.problem_id must be a non-empty string")
    d = getattr(problem, "d", None)
    if isinstance(d, bool) or not isinstance(d, int) or d <= 0:
        raise ValueError("ParabolicPDE.d must be a positive integer")
    T = getattr(problem, "T", None)
    if (
        isinstance(T, bool)
        or not isinstance(T, (int, float))
        or not math.isfinite(float(T))
        or float(T) <= 0
    ):
        raise ValueError("ParabolicPDE.T must be finite and positive")
    x0 = getattr(problem, "x0", None)
    if not torch.is_tensor(x0) or x0.shape != (d,) or not x0.is_floating_point():
        raise ValueError(f"ParabolicPDE.x0 must be a floating tensor with shape ({d},)")
    requirements = getattr(problem, "derivative_requirements", None)
    if not isinstance(requirements, DerivativeRequirements):
        raise TypeError(
            "ParabolicPDE.derivative_requirements must be DerivativeRequirements"
        )
    for name in ("terminal", "terminal_grad", "nonlinearity"):
        if not callable(getattr(problem, name, None)):
            raise TypeError(f"ParabolicPDE.{name} must be callable")
    problem_fingerprint(problem)
