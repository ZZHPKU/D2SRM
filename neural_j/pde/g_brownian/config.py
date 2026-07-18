from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import torch

from neural_j.pde.base import initial_state_tensor
from neural_j.pde.config import PDEConfig
from neural_j.pde.g_brownian.case import generate_g_brownian_case, load_case
from neural_j.pde.g_brownian.problem import GBrownianPDE


@dataclass
class GBrownianConfig(PDEConfig):
    problem_id: Literal["g_brownian"]
    case_file: str | None
    case_seed: int | None
    num_modes: int | None
    phase_min_abs_sin: float | None
    diagonal_abs_coefficient: float


def g_brownian_config_from_mapping(
    raw: object,
    *,
    path: str = "pde",
) -> GBrownianConfig:
    from neural_j.utilities.config_io import dataclass_from_mapping

    return dataclass_from_mapping(GBrownianConfig, raw, path=path)


def validate_g_brownian_config(cfg: PDEConfig) -> None:
    if not isinstance(cfg, GBrownianConfig):
        raise TypeError("g_brownian configuration must be GBrownianConfig")
    if cfg.d <= 0:
        raise ValueError("pde.d must be positive")
    if (
        isinstance(cfg.T, bool)
        or not isinstance(cfg.T, (int, float))
        or not math.isfinite(float(cfg.T))
        or cfg.T <= 0
    ):
        raise ValueError("pde.T must be finite and positive")
    x0_values = cfg.x0 if isinstance(cfg.x0, list) else [cfg.x0]
    if isinstance(cfg.x0, list) and len(cfg.x0) != cfg.d:
        raise ValueError("pde.x0 list length must equal pde.d")
    if not x0_values or any(
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        for value in x0_values
    ):
        raise ValueError("pde.x0 must contain only finite real values")
    if (
        isinstance(cfg.diagonal_abs_coefficient, bool)
        or not isinstance(cfg.diagonal_abs_coefficient, (int, float))
        or not math.isfinite(cfg.diagonal_abs_coefficient)
        or not 0.0 <= cfg.diagonal_abs_coefficient < 0.5
    ):
        raise ValueError(
            "pde.diagonal_abs_coefficient must be finite and satisfy 0 <= value < 0.5"
        )
    if cfg.case_file is None:
        if cfg.case_seed is None:
            raise ValueError(
                "pde.case_seed must be non-null when pde.case_file is null"
            )
        if cfg.num_modes is None or cfg.num_modes <= 0:
            raise ValueError(
                "pde.num_modes must be positive when pde.case_file is null"
            )
        if cfg.phase_min_abs_sin is None or not (
            0.0 <= cfg.phase_min_abs_sin < 1.0
        ):
            raise ValueError(
                "pde.phase_min_abs_sin must satisfy 0 <= value < 1 "
                "when pde.case_file is null"
            )
    else:
        generation_fields = {
            "pde.case_seed": cfg.case_seed,
            "pde.num_modes": cfg.num_modes,
            "pde.phase_min_abs_sin": cfg.phase_min_abs_sin,
        }
        provided = [
            name for name, value in generation_fields.items() if value is not None
        ]
        if provided:
            raise ValueError(
                "case generation fields must be null when pde.case_file is set: "
                + ", ".join(provided)
            )


def build_g_brownian_pde(
    cfg: PDEConfig,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> GBrownianPDE:
    if not isinstance(cfg, GBrownianConfig):
        raise TypeError("build_g_brownian_pde requires GBrownianConfig")
    validate_g_brownian_config(cfg)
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
    return GBrownianPDE(
        d=cfg.d,
        T=cfg.T,
        x0=initial_state_tensor(
            cfg.x0,
            cfg.d,
            device=device,
            dtype=dtype,
        ),
        case=case,
        diagonal_abs_coefficient=cfg.diagonal_abs_coefficient,
    )


def g_brownian_log_fields(cfg: GBrownianConfig) -> dict[str, object]:
    return {
        "config/case_file": cfg.case_file,
        "config/case_seed": cfg.case_seed,
        "config/case_num_modes": cfg.num_modes,
        "config/case_phase_min_abs_sin": cfg.phase_min_abs_sin,
        "config/diagonal_abs_coefficient": cfg.diagonal_abs_coefficient,
    }


__all__ = [
    "GBrownianConfig",
    "build_g_brownian_pde",
    "g_brownian_config_from_mapping",
    "g_brownian_log_fields",
    "validate_g_brownian_config",
]
