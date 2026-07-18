from __future__ import annotations

import hashlib
import json

import torch
from torch import Tensor

from neural_j.derivative_backend.outputs import DerivativeBundle
from neural_j.problem.base import DerivativeRequirements, HessianChannel
from neural_j.time_normalization import broadcast_time_vector


class DenseHessianManufacturedPDE:
    """Small manufactured PDE demonstrating the public full-Hessian path.

    The nonlinearity contains ``coupling * M : Hess(u)`` for a dense symmetric
    matrix ``M``. It intentionally requests the full Hessian even though this
    particular linear contraction could admit a problem-specific optimization.
    """

    problem_id = "dense_hessian_manufactured"
    derivative_requirements = DerivativeRequirements(
        gradient=False,
        hessian=HessianChannel.FULL,
    )

    def __init__(
        self,
        *,
        d: int,
        T: float,
        x0: Tensor,
        coupling: float = 0.1,
    ) -> None:
        self.d = int(d)
        self.T = float(T)
        self.x0 = x0.detach().clone()
        self.coupling = float(coupling)
        if self.d <= 0 or self.x0.shape != (self.d,) or self.T <= 0:
            raise ValueError("invalid dense-Hessian manufactured PDE geometry")
        canonical_indices = torch.arange(
            1,
            self.d + 1,
            dtype=torch.float64,
        )
        canonical_direction = canonical_indices / float(self.d)
        dense = 1.0 / (
            canonical_indices[:, None] + canonical_indices[None, :]
        )
        canonical_matrix = 0.5 * (dense + dense.transpose(0, 1))
        self.direction = canonical_direction.to(device=x0.device, dtype=x0.dtype)
        self.matrix = canonical_matrix.to(device=x0.device, dtype=x0.dtype)
        identity = {
            "problem_id": self.problem_id,
            "d": self.d,
            "T": self.T,
            "x0": [float(value) for value in self.x0.detach().cpu().tolist()],
            "coupling": self.coupling,
            "direction": [
                float(value) for value in canonical_direction.tolist()
            ],
            "matrix": canonical_matrix.tolist(),
        }
        payload = json.dumps(
            identity,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
        self.problem_fingerprint = hashlib.sha256(payload).hexdigest()

    def fingerprint(self) -> str:
        return self.problem_fingerprint

    def _phase(self, t: Tensor | float, x: Tensor) -> Tensor:
        return broadcast_time_vector(t, x, detach=False) + x @ self.direction

    def terminal(self, x: Tensor) -> Tensor:
        return torch.sin(self._phase(self.T, x))

    def terminal_grad(self, x: Tensor) -> Tensor:
        phase = self._phase(self.T, x)
        return torch.cos(phase)[:, None] * self.direction[None, :]

    def source(self, t: Tensor | float, x: Tensor) -> Tensor:
        phase = self._phase(t, x.detach())
        sine = torch.sin(phase)
        dt = torch.cos(phase)
        laplacian = -sine * self.direction.square().sum()
        hessian = -sine[:, None, None] * torch.outer(
            self.direction, self.direction
        )[None, :, :]
        dense_term = torch.einsum("ij,pij->p", self.matrix, hessian)
        return (dt + 0.5 * laplacian + self.coupling * dense_term).detach()

    def nonlinearity(
        self,
        t: Tensor | float,
        x: Tensor,
        y: Tensor,
        derivatives: DerivativeBundle,
    ) -> Tensor:
        del y
        if derivatives.full_hessian is None:
            raise RuntimeError("dense-Hessian PDE requires the full Hessian")
        dense_term = torch.einsum(
            "ij,pij->p", self.matrix, derivatives.full_hessian
        )
        return self.coupling * dense_term - self.source(t, x)


class DenseHessianManufacturedOracle:
    def __init__(self, pde: DenseHessianManufacturedPDE) -> None:
        self._pde = pde
        self.d = pde.d
        self.T = pde.T
        self.problem_fingerprint = pde.problem_fingerprint

    def exact_u(self, t: Tensor | float, x: Tensor) -> Tensor:
        return torch.sin(self._pde._phase(t, x))

    def exact_grad_u(self, t: Tensor | float, x: Tensor) -> Tensor:
        phase = self._pde._phase(t, x)
        return torch.cos(phase)[:, None] * self._pde.direction[None, :]

    def exact_hessian_u(self, t: Tensor | float, x: Tensor) -> Tensor:
        phase = self._pde._phase(t, x)
        outer = torch.outer(self._pde.direction, self._pde.direction)
        return -torch.sin(phase)[:, None, None] * outer[None, :, :]

    def exact_hessian_diag(self, t: Tensor | float, x: Tensor) -> Tensor:
        return torch.diagonal(
            self.exact_hessian_u(t, x), dim1=-2, dim2=-1
        )

    def exact_hessian_rows(
        self,
        t: Tensor | float,
        x: Tensor,
        row_ids: Tensor,
    ) -> Tensor:
        return self.exact_hessian_u(t, x).index_select(
            1, row_ids.to(device=x.device, dtype=torch.long)
        )


__all__ = [
    "DenseHessianManufacturedOracle",
    "DenseHessianManufacturedPDE",
]
