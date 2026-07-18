from __future__ import annotations

from dataclasses import dataclass

from torch import Tensor


@dataclass
class DerivativeBundle:
    y: Tensor
    grad_x: Tensor | None
    d1_delta: Tensor | None
    d2_delta: Tensor | None
    diag_hessian: Tensor | None
    trace: Tensor | None
    full_hessian: Tensor | None = None


@dataclass
class TimeBlockDerivativeBundle:
    y: Tensor
    grad_x: Tensor
    d1_delta: Tensor
    d2_delta: Tensor
    diag_hessian: Tensor | None
    trace: Tensor
    full_hessian: Tensor | None = None
