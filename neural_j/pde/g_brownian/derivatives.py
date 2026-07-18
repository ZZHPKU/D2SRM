from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from neural_j.pde.g_brownian.case import GBrownianCase
from neural_j.utilities.time_input import broadcast_time_vector


_INTEGER_DTYPES = {
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
    torch.uint8,
}


@dataclass(frozen=True)
class GBrownianModeCoefficients:
    a: Tensor
    c: Tensor


def g_brownian_mode_coefficients(
    *,
    t: Tensor | float,
    x: Tensor,
    w: Tensor,
    b: Tensor,
    v: Tensor,
) -> GBrownianModeCoefficients:
    if x.ndim != 2 or w.ndim != 2 or x.shape[1] != w.shape[1]:
        raise ValueError("x and w must have compatible shapes [P, d] and [J, d]")
    mode_count = w.shape[0]
    if b.shape != (mode_count,) or v.shape != (mode_count,):
        raise ValueError("b and v must have shape [J]")
    if any(value.device != x.device for value in (w, b, v)):
        raise ValueError("mode tensors must be on the same device as x")
    if any(value.dtype != x.dtype for value in (w, b, v)):
        raise ValueError("mode tensors must have the same dtype as x")
    t_vector = broadcast_time_vector(t, x, detach=False)
    phase = t_vector[:, None] + b[None, :] + x @ w.transpose(0, 1)
    return g_brownian_coefficients_from_phase(phase=phase, v=v)


def g_brownian_coefficients_from_phase(
    *, phase: Tensor, v: Tensor
) -> GBrownianModeCoefficients:
    if phase.ndim != 2:
        raise ValueError("phase must have shape [P, J]")
    if v.shape != (phase.shape[1],):
        raise ValueError("v must have shape [J]")
    if v.device != phase.device or v.dtype != phase.dtype:
        raise ValueError("v must preserve phase device and dtype")
    cosine = torch.cos(phase)
    sine = torch.sin(phase)
    return GBrownianModeCoefficients(
        a=cosine * v[None, :],
        c=-sine * v[None, :],
    )


class PreparedGBrownianSpatialDerivatives:
    def __init__(
        self,
        *,
        coefficients: GBrownianModeCoefficients,
        w: Tensor,
        w_square: Tensor,
    ) -> None:
        if coefficients.a.ndim != 2 or coefficients.c.shape != coefficients.a.shape:
            raise ValueError("mode coefficients must have matching shape [P, J]")
        point_count, mode_count = coefficients.a.shape
        if w.ndim != 2 or w.shape[0] != mode_count:
            raise ValueError("w must have shape [J, d]")
        if w_square.shape != w.shape:
            raise ValueError("w_square must have the same shape as w")
        tensors = (coefficients.a, coefficients.c, w, w_square)
        if any(value.device != coefficients.a.device for value in tensors):
            raise ValueError("prepared derivative tensors must share a device")
        if any(value.dtype != coefficients.a.dtype for value in tensors):
            raise ValueError("prepared derivative tensors must share a dtype")
        self.coefficients = coefficients
        self.w = w
        self.w_square = w_square
        self.point_count = int(point_count)
        self.d = int(w.shape[1])

    def value(self) -> Tensor:
        return -self.coefficients.c.sum(dim=-1)

    def gradient(self) -> Tensor:
        return self.coefficients.a @ self.w

    def _directional_modes(self, delta: Tensor) -> Tensor:
        if delta.shape != (self.point_count, self.d):
            raise ValueError(
                f"delta must have shape {(self.point_count, self.d)}"
            )
        if delta.device != self.w.device or delta.dtype != self.w.dtype:
            raise ValueError("delta must preserve prepared point device and dtype")
        return delta @ self.w.transpose(0, 1)

    def directional_gradient(self, delta: Tensor) -> Tensor:
        projection = self._directional_modes(delta)
        return (self.coefficients.a * projection).sum(dim=-1)

    def quadratic_directional_hessian(self, delta: Tensor) -> Tensor:
        projection = self._directional_modes(delta)
        return (self.coefficients.c * projection.square()).sum(dim=-1)

    def hessian_diagonal(self) -> Tensor:
        return self.coefficients.c @ self.w_square

    def trace(self) -> Tensor:
        return self.hessian_diagonal().sum(dim=-1)

    def hessian_rows(self, row_ids: Tensor) -> Tensor:
        if row_ids.ndim != 1:
            raise ValueError("row_ids must be one-dimensional")
        if row_ids.dtype not in _INTEGER_DTYPES:
            raise TypeError("row_ids must have an integer dtype")
        invalid = (row_ids < 0) | (row_ids >= self.d)
        if row_ids.device.type == "cuda":
            torch._assert_async(~invalid.any(), f"row_ids must be in [0, {self.d - 1}]")
        elif row_ids.numel() and bool(invalid.any()):
            raise ValueError(f"row_ids must be in [0, {self.d - 1}]")
        selected = self.w[
            :,
            row_ids.to(device=self.w.device, dtype=torch.long),
        ]
        return torch.einsum(
            "pm,mr,mc->prc", self.coefficients.c, selected, self.w
        )


class PreparedGBrownianExactDerivatives(PreparedGBrownianSpatialDerivatives):
    def __init__(
        self,
        *,
        coefficients: GBrownianModeCoefficients,
        w: Tensor,
        w_square: Tensor,
        diagonal_abs_coefficient: float,
    ) -> None:
        super().__init__(
            coefficients=coefficients,
            w=w,
            w_square=w_square,
        )
        self.diagonal_abs_coefficient = float(diagonal_abs_coefficient)

    def dt(self) -> Tensor:
        return self.coefficients.a.sum(dim=-1)

    def laplacian(self) -> Tensor:
        return self.trace()

    def source(self) -> Tensor:
        diagonal = self.hessian_diagonal()
        laplacian = diagonal.sum(dim=-1)
        return (
            self.dt()
            + 0.5 * laplacian
            + self.diagonal_abs_coefficient * diagonal.abs().sum(dim=-1)
        )

    def full_hessian(self) -> Tensor:
        return torch.einsum(
            "pm,mk,ml->pkl", self.coefficients.c, self.w, self.w
        )


class GBrownianTerminalCondition(nn.Module):
    """Optimized terminal value and derivative provider for G-Brownian."""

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

    def _coefficients(self, x: Tensor) -> GBrownianModeCoefficients:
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
