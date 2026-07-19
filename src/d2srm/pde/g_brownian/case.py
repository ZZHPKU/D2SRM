from __future__ import annotations

import hashlib
import json
import math
import struct
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import torch
from torch import Tensor


CASE_SCHEMA_VERSION = 2
DEFAULT_DIAGONAL_ABS_COEFFICIENT = 0.25
_CASE_KEYS = {
    "schema_version",
    "diagonal_abs_coefficient",
    "w",
    "b",
    "v",
}


def _normalized_diagonal_abs_coefficient(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("case.diagonal_abs_coefficient must be a finite real number")
    coefficient = float(value)
    if not math.isfinite(coefficient):
        raise ValueError("case.diagonal_abs_coefficient must be finite")
    if not 0.0 <= coefficient < 0.5:
        raise ValueError(
            "case.diagonal_abs_coefficient must satisfy 0 <= value < 0.5"
        )
    return 0.0 if coefficient == 0.0 else coefficient


@dataclass(frozen=True)
class GBrownianCase:
    w: Tensor
    b: Tensor
    v: Tensor
    diagonal_abs_coefficient: float = DEFAULT_DIAGONAL_ABS_COEFFICIENT
    fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if self.w.ndim != 2:
            raise ValueError("case.w must have shape [J, d]")
        mode_count = self.w.shape[0]
        if self.b.shape != (mode_count,) or self.v.shape != (mode_count,):
            raise ValueError("case.b and case.v must have shape [J]")
        if self.w.device != self.b.device or self.w.device != self.v.device:
            raise ValueError("case tensors must be on the same device")
        if self.w.dtype != self.b.dtype or self.w.dtype != self.v.dtype:
            raise ValueError("case tensors must have the same dtype")
        object.__setattr__(
            self,
            "diagonal_abs_coefficient",
            _normalized_diagonal_abs_coefficient(
                self.diagonal_abs_coefficient
            ),
        )
        object.__setattr__(
            self,
            "fingerprint",
            _case_fingerprint(
                self.w,
                self.b,
                self.v,
                diagonal_abs_coefficient=self.diagonal_abs_coefficient,
            ),
        )

    @property
    def d(self) -> int:
        return int(self.w.shape[1])

    @property
    def mode_count(self) -> int:
        return int(self.w.shape[0])

    def to(self, *, device: torch.device, dtype: torch.dtype) -> "GBrownianCase":
        converted = GBrownianCase(
            w=self.w.to(device=device, dtype=dtype),
            b=self.b.to(device=device, dtype=dtype),
            v=self.v.to(device=device, dtype=dtype),
            diagonal_abs_coefficient=self.diagonal_abs_coefficient,
        )
        # Identity belongs to the serialized frozen case, not its runtime copy.
        object.__setattr__(converted, "fingerprint", self.fingerprint)
        return converted

    def to_log_dict(self) -> dict[str, object]:
        return {
            "case/schema_version": CASE_SCHEMA_VERSION,
            "case/w": self.w.detach().cpu().tolist(),
            "case/b": self.b.detach().cpu().tolist(),
            "case/v": self.v.detach().cpu().tolist(),
            "case/diagonal_abs_coefficient": self.diagonal_abs_coefficient,
            "case/fingerprint": self.fingerprint,
        }


def _case_fingerprint(
    *tensors: Tensor,
    diagonal_abs_coefficient: float,
) -> str:
    digest = hashlib.sha256()
    # This legacy domain tag is part of the frozen paper-case identity.
    digest.update(b"neural-j-g-brownian-case-v2\0")
    digest.update(struct.pack("!d", diagonal_abs_coefficient))
    for name, tensor in zip(("w", "b", "v"), tensors):
        value = tensor.detach().cpu().contiguous()
        name_bytes = name.encode("ascii")
        dtype_bytes = str(value.dtype).encode("ascii")
        digest.update(struct.pack("!I", len(name_bytes)))
        digest.update(name_bytes)
        digest.update(struct.pack("!I", len(dtype_bytes)))
        digest.update(dtype_bytes)
        digest.update(struct.pack("!I", value.ndim))
        for size in value.shape:
            digest.update(struct.pack("!Q", int(size)))
        digest.update(value.numpy().tobytes(order="C"))
    return digest.hexdigest()


def generate_g_brownian_case(
    *,
    d: int,
    num_modes: int = 2,
    seed: int = 20260709,
    phase_min_abs_sin: float = 0.1,
    diagonal_abs_coefficient: float = DEFAULT_DIAGONAL_ABS_COEFFICIENT,
    dtype: torch.dtype = torch.float64,
) -> GBrownianCase:
    if isinstance(d, bool) or not isinstance(d, int) or d <= 0:
        raise ValueError("d must be a positive integer")
    if isinstance(num_modes, bool) or not isinstance(num_modes, int) or num_modes <= 0:
        raise ValueError("num_modes must be a positive integer")
    if not math.isfinite(float(phase_min_abs_sin)) or not (
        0.0 <= float(phase_min_abs_sin) < 1.0
    ):
        raise ValueError("phase_min_abs_sin must satisfy 0 <= value < 1")
    coefficient = _normalized_diagonal_abs_coefficient(
        diagonal_abs_coefficient
    )
    gen = torch.Generator(device="cpu").manual_seed(seed)
    w = torch.randn(num_modes, d, generator=gen, dtype=dtype) / math.sqrt(d)
    b_values = []
    for _ in range(num_modes):
        for _attempt in range(10_000):
            candidate = 2.0 * math.pi * torch.rand((), generator=gen, dtype=dtype)
            if torch.sin(candidate).abs().item() >= phase_min_abs_sin:
                b_values.append(candidate)
                break
        else:
            raise RuntimeError("failed to sample phase away from sin kink")
    b = torch.stack(b_values)
    v = torch.randn(num_modes, generator=gen, dtype=dtype)
    return GBrownianCase(
        w=w,
        b=b,
        v=v,
        diagonal_abs_coefficient=coefficient,
    )


def save_case(case: GBrownianCase, path: str | Path) -> None:
    data = {
        "schema_version": CASE_SCHEMA_VERSION,
        "diagonal_abs_coefficient": case.diagonal_abs_coefficient,
        "w": case.w.detach().cpu().tolist(),
        "b": case.b.detach().cpu().tolist(),
        "v": case.v.detach().cpu().tolist(),
    }
    Path(path).write_text(json.dumps(data, indent=2), encoding="utf-8")


def load_case(path: str | Path, *, dtype: torch.dtype = torch.float64) -> GBrownianCase:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, Mapping):
        raise TypeError("case file must contain a JSON object")
    if "schema_version" not in data:
        raise ValueError("case file is missing schema_version")
    if set(data) != _CASE_KEYS:
        missing = sorted(_CASE_KEYS - set(data))
        extra = sorted(set(data) - _CASE_KEYS)
        raise ValueError(f"case file keys differ; missing={missing}, extra={extra}")
    if type(data["schema_version"]) is not int or data["schema_version"] != CASE_SCHEMA_VERSION:
        raise ValueError(
            f"unsupported case schema_version: {data['schema_version']!r}"
        )
    return GBrownianCase(
        w=torch.tensor(data["w"], dtype=dtype),
        b=torch.tensor(data["b"], dtype=dtype),
        v=torch.tensor(data["v"], dtype=dtype),
        diagonal_abs_coefficient=data["diagonal_abs_coefficient"],
    )
