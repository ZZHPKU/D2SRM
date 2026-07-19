"""D2SRM residual training package."""

from d2srm.trainer.config import SolverConfig, resolve_device, resolve_dtype
from d2srm.trainer.experiment import run_training, validate_solver_config
from d2srm.pde import (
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
