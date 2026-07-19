from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor

from d2srm.derivative_backend.outputs import DerivativeBundle
from d2srm.pde.base import DerivativeRequirements, HessianChannel
from d2srm.utilities.time_input import broadcast_time_vector


CUSTOM_PDE_SPEC_SCHEMA_VERSION = 1
_SPEC_FIELDS = {
    "schema_version",
    "d",
    "T",
    "x0",
    "trace_abs_coefficient",
    "phase_offset",
}


def _finite_float(value: object, *, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a finite real number")
    normalized = float(value)
    if not math.isfinite(normalized):
        raise ValueError(f"{name} must be finite")
    return 0.0 if normalized == 0.0 else normalized


@dataclass(frozen=True)
class CustomPDESpec:
    """Serializable parameters for the reference custom PDE."""

    d: int = 2
    T: float = 1.0
    x0: tuple[float, ...] = (0.0, 0.0)
    trace_abs_coefficient: float = 0.1
    phase_offset: float = 0.25

    def __post_init__(self) -> None:
        if isinstance(self.d, bool) or not isinstance(self.d, int) or self.d <= 0:
            raise ValueError("CustomPDESpec.d must be a positive integer")
        terminal_time = _finite_float(self.T, name="CustomPDESpec.T")
        if terminal_time <= 0:
            raise ValueError("CustomPDESpec.T must be positive")
        if not isinstance(self.x0, tuple) or len(self.x0) != self.d:
            raise ValueError("CustomPDESpec.x0 must be a tuple with length d")
        initial_state = tuple(
            _finite_float(value, name=f"CustomPDESpec.x0[{index}]")
            for index, value in enumerate(self.x0)
        )
        coefficient = _finite_float(
            self.trace_abs_coefficient,
            name="CustomPDESpec.trace_abs_coefficient",
        )
        if not 0.0 <= coefficient < 0.5:
            raise ValueError(
                "CustomPDESpec.trace_abs_coefficient must satisfy 0 <= value < 0.5"
            )
        phase_offset = _finite_float(
            self.phase_offset,
            name="CustomPDESpec.phase_offset",
        )
        object.__setattr__(self, "T", terminal_time)
        object.__setattr__(self, "x0", initial_state)
        object.__setattr__(self, "trace_abs_coefficient", coefficient)
        object.__setattr__(self, "phase_offset", phase_offset)

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": CUSTOM_PDE_SPEC_SCHEMA_VERSION,
            "d": self.d,
            "T": self.T,
            "x0": list(self.x0),
            "trace_abs_coefficient": self.trace_abs_coefficient,
            "phase_offset": self.phase_offset,
        }

    @classmethod
    def from_mapping(cls, raw: object) -> "CustomPDESpec":
        if not isinstance(raw, Mapping):
            raise TypeError("custom PDE spec must be a mapping")
        unknown = sorted(set(raw) - _SPEC_FIELDS)
        missing = sorted(_SPEC_FIELDS - set(raw))
        if unknown:
            raise ValueError("custom PDE spec has unknown fields: " + ", ".join(unknown))
        if missing:
            raise ValueError("custom PDE spec is missing fields: " + ", ".join(missing))
        if raw["schema_version"] != CUSTOM_PDE_SPEC_SCHEMA_VERSION:
            raise ValueError("unsupported custom PDE spec schema_version")
        x0 = raw["x0"]
        if not isinstance(x0, list):
            raise TypeError("custom PDE spec x0 must be a list")
        return cls(
            d=raw["d"],
            T=raw["T"],
            x0=tuple(x0),
            trace_abs_coefficient=raw["trace_abs_coefficient"],
            phase_offset=raw["phase_offset"],
        )


def save_problem_spec(spec: CustomPDESpec, path: str | Path) -> Path:
    if not isinstance(spec, CustomPDESpec):
        raise TypeError("spec must be CustomPDESpec")
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(spec.to_dict(), indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return destination


def load_problem_spec(path: str | Path) -> CustomPDESpec:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return CustomPDESpec.from_mapping(raw)


def _canonical_direction(d: int) -> Tensor:
    values = torch.arange(1, d + 1, dtype=torch.float64)
    return values / torch.linalg.vector_norm(values)


class CustomPDE:
    """Simple trace-nonlinear manufactured PDE used as an extension reference."""

    problem_id = "custom_pde"
    derivative_requirements = DerivativeRequirements(
        gradient=False,
        hessian=HessianChannel.TRACE,
    )

    def __init__(self, *, spec: CustomPDESpec, x0: Tensor) -> None:
        if not isinstance(spec, CustomPDESpec):
            raise TypeError("spec must be CustomPDESpec")
        if not torch.is_tensor(x0) or x0.shape != (spec.d,) or not x0.is_floating_point():
            raise ValueError(f"x0 must be a floating tensor with shape ({spec.d},)")
        expected_x0 = torch.tensor(spec.x0, device=x0.device, dtype=x0.dtype)
        if not torch.equal(x0, expected_x0):
            raise ValueError("x0 tensor must match CustomPDESpec.x0")
        self.spec = spec
        self.d = spec.d
        self.T = spec.T
        self.x0 = x0.detach().clone()
        self.trace_abs_coefficient = spec.trace_abs_coefficient
        self.phase_offset = spec.phase_offset
        canonical_direction = _canonical_direction(self.d)
        self.direction = canonical_direction.to(device=x0.device, dtype=x0.dtype)
        identity = {
            **spec.to_dict(),
            "problem_id": self.problem_id,
            "direction": canonical_direction.tolist(),
        }
        payload = json.dumps(
            identity,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
        digest = hashlib.sha256()
        digest.update(b"d2srm-custom-pde-v1\0")
        digest.update(payload)
        self.problem_fingerprint = digest.hexdigest()

    def fingerprint(self) -> str:
        return self.problem_fingerprint

    def _phase(
        self,
        t: Tensor | float,
        x: Tensor,
        *,
        detach: bool,
    ) -> Tensor:
        points = x.detach() if detach else x
        return (
            broadcast_time_vector(t, points, detach=detach)
            + self.phase_offset
            + points @ self.direction
        )

    def source(self, t: Tensor | float, x: Tensor) -> Tensor:
        phase = self._phase(t, x, detach=True)
        sine = torch.sin(phase)
        dt = torch.cos(phase)
        laplacian = -sine * self.direction.square().sum()
        nonlinear = self.trace_abs_coefficient * laplacian.abs()
        return (dt + 0.5 * laplacian + nonlinear).detach()

    def nonlinearity(
        self,
        t: Tensor | float,
        x: Tensor,
        y: Tensor,
        derivatives: DerivativeBundle,
    ) -> Tensor:
        del y
        if derivatives.trace is None:
            raise RuntimeError("custom PDE nonlinearity requires the Hessian trace")
        return (
            self.trace_abs_coefficient * derivatives.trace.abs()
            - self.source(t, x)
        )

    def terminal(self, x: Tensor) -> Tensor:
        return torch.sin(self._phase(self.T, x, detach=False))

    def terminal_grad(self, x: Tensor) -> Tensor:
        phase = self._phase(self.T, x, detach=False)
        return torch.cos(phase)[:, None] * self.direction[None, :]


class CustomPDESolutionOracle:
    """Exact solution used only for diagnostics and slice plots."""

    def __init__(self, pde: CustomPDE) -> None:
        if not isinstance(pde, CustomPDE):
            raise TypeError("pde must be CustomPDE")
        self._pde = pde
        self.d = pde.d
        self.T = pde.T
        self.problem_fingerprint = pde.problem_fingerprint

    def exact_u(self, t: Tensor | float, x: Tensor) -> Tensor:
        return torch.sin(self._pde._phase(t, x, detach=False))

    def exact_grad_u(self, t: Tensor | float, x: Tensor) -> Tensor:
        phase = self._pde._phase(t, x, detach=False)
        return torch.cos(phase)[:, None] * self._pde.direction[None, :]

    def exact_hessian_u(self, t: Tensor | float, x: Tensor) -> Tensor:
        phase = self._pde._phase(t, x, detach=False)
        outer = torch.outer(self._pde.direction, self._pde.direction)
        return -torch.sin(phase)[:, None, None] * outer[None, :, :]

    def exact_hessian_diag(self, t: Tensor | float, x: Tensor) -> Tensor:
        return torch.diagonal(
            self.exact_hessian_u(t, x),
            dim1=-2,
            dim2=-1,
        )

    def exact_hessian_rows(
        self,
        t: Tensor | float,
        x: Tensor,
        row_ids: Tensor,
    ) -> Tensor:
        return self.exact_hessian_u(t, x).index_select(
            1,
            row_ids.to(device=x.device, dtype=torch.long),
        )


def build_custom_problem(
    spec: CustomPDESpec,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[CustomPDE, CustomPDESolutionOracle]:
    if not isinstance(device, torch.device):
        raise TypeError("device must be torch.device")
    if dtype not in {torch.float32, torch.float64}:
        raise ValueError("dtype must be torch.float32 or torch.float64")
    x0 = torch.tensor(spec.x0, device=device, dtype=dtype)
    pde = CustomPDE(spec=spec, x0=x0)
    return pde, CustomPDESolutionOracle(pde)


__all__ = [
    "CUSTOM_PDE_SPEC_SCHEMA_VERSION",
    "CustomPDE",
    "CustomPDESolutionOracle",
    "CustomPDESpec",
    "build_custom_problem",
    "load_problem_spec",
    "save_problem_spec",
]
