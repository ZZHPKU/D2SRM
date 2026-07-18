from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import torch


@dataclass
class PDEConfig:
    problem_id: str
    d: int
    T: float
    x0: list[float] | float


def pde_config_from_mapping(raw: object, *, path: str = "pde") -> PDEConfig:
    if not isinstance(raw, Mapping):
        raise TypeError(
            f"configuration field '{path}' must be mapping; "
            f"got {type(raw).__name__}"
        )
    if "problem_id" not in raw:
        raise ValueError(
            f"missing required configuration field: {path}.problem_id"
        )
    problem_id = raw["problem_id"]
    if type(problem_id) is not str:
        raise TypeError(
            f"configuration field '{path}.problem_id' must be str; "
            f"got {type(problem_id).__name__}"
        )
    if problem_id == "g_brownian":
        from neural_j.pde.g_brownian.config import g_brownian_config_from_mapping

        return g_brownian_config_from_mapping(raw, path=path)
    raise ValueError(f"unsupported pde.problem_id: {problem_id!r}")


def validate_pde_config(cfg: PDEConfig) -> None:
    if cfg.problem_id == "g_brownian":
        from neural_j.pde.g_brownian.config import validate_g_brownian_config

        validate_g_brownian_config(cfg)
        return
    raise ValueError(f"unsupported pde.problem_id: {cfg.problem_id!r}")


def build_pde(
    cfg: PDEConfig,
    *,
    device: torch.device,
    dtype: torch.dtype,
):
    if cfg.problem_id == "g_brownian":
        from neural_j.pde.g_brownian.config import build_g_brownian_pde

        return build_g_brownian_pde(cfg, device=device, dtype=dtype)
    raise ValueError(f"unsupported pde.problem_id: {cfg.problem_id!r}")


def build_solution_oracle(pde):
    from neural_j.pde.g_brownian import GBrownianPDE, GBrownianSolutionOracle

    if isinstance(pde, GBrownianPDE):
        return GBrownianSolutionOracle(pde)
    return None


def pde_config_log_fields(cfg: PDEConfig | None) -> dict[str, object]:
    if cfg is None:
        return {}
    if cfg.problem_id == "g_brownian":
        from neural_j.pde.g_brownian.config import (
            GBrownianConfig,
            g_brownian_log_fields,
        )

        if not isinstance(cfg, GBrownianConfig):
            raise TypeError("g_brownian configuration must be GBrownianConfig")
        return g_brownian_log_fields(cfg)
    raise ValueError(f"unsupported pde.problem_id: {cfg.problem_id!r}")


def save_pde_case(pde, path: str | Path) -> bool:
    from neural_j.pde.g_brownian import GBrownianPDE
    from neural_j.pde.g_brownian.case import save_case

    if not isinstance(pde, GBrownianPDE):
        return False
    case = getattr(pde, "canonical_case", pde.case)
    save_case(case, path)
    return True


__all__ = [
    "PDEConfig",
    "build_pde",
    "build_solution_oracle",
    "pde_config_from_mapping",
    "pde_config_log_fields",
    "save_pde_case",
    "validate_pde_config",
]
