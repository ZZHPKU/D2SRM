from __future__ import annotations

from pathlib import Path

from neural_j.trainer.config import SolverConfig, load_global_config
from neural_j.pde.g_brownian.config import GBrownianConfig


ROOT = Path(__file__).parents[1]
DEFAULT_CONFIG_PATH = ROOT / "configs" / "default.yaml"


def make_config() -> SolverConfig:
    cfg = load_global_config(DEFAULT_CONFIG_PATH)
    cfg.pde = GBrownianConfig(
        problem_id="g_brownian",
        d=100,
        T=1.0,
        x0=0.0,
        case_file=None,
        case_seed=20260709,
        num_modes=2,
        phase_min_abs_sin=0.1,
        diagonal_abs_coefficient=0.25,
    )
    return cfg


__all__ = ["DEFAULT_CONFIG_PATH", "make_config"]
