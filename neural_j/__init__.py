"""Neural J_h residual training package."""

from neural_j.trainer.config import SolverConfig, resolve_device, resolve_dtype
from neural_j.trainer.experiment import run_training, validate_solver_config
from neural_j.pde import (
    DerivativeRequirements,
    HessianChannel,
    ParabolicPDE,
    SolutionOracle,
)

__all__ = [
    "SolverConfig",
    "DerivativeRequirements",
    "HessianChannel",
    "ParabolicPDE",
    "SolutionOracle",
    "resolve_device",
    "resolve_dtype",
    "run_training",
    "validate_solver_config",
]
