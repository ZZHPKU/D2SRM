from __future__ import annotations

from typing import Protocol

from torch import Tensor


class PDEBenchmark(Protocol):
    d: int
    T: float
    x0: Tensor
    diagonal_abs_coefficient: float
    required_hessian_channel: str
    requires_trace_only: bool
    requires_full_gradient: bool

    def terminal(self, x: Tensor) -> Tensor:
        ...

    def terminal_grad(self, x: Tensor) -> Tensor:
        ...

    def source(self, t: Tensor | float, x: Tensor) -> Tensor:
        ...

    def exact_u(self, t: Tensor | float, x: Tensor) -> Tensor | None:
        ...

    def exact_grad_u(self, t: Tensor | float, x: Tensor) -> Tensor | None:
        ...

    def exact_hessian_u(self, t: Tensor | float, x: Tensor) -> Tensor | None:
        ...

    def exact_hessian_rows(
        self,
        t: Tensor | float,
        x: Tensor,
        row_ids: Tensor,
    ) -> Tensor | None:
        """Return selected Hessian rows with shape ``[P, R, d]``."""
        ...
