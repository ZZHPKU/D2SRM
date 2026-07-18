"""Neural J_h residual training package."""

from neural_j.config.schema import ExperimentConfig
from neural_j.config.validate import resolve_device, resolve_dtype, validate_config
from neural_j.problem import (
    DerivativeRequirements,
    HessianChannel,
    ParabolicPDE,
    SolutionOracle,
)
from neural_j.trainer.experiment import run_training

__all__ = [
    "ExperimentConfig",
    "DerivativeRequirements",
    "HessianChannel",
    "ParabolicPDE",
    "SolutionOracle",
    "resolve_device",
    "resolve_dtype",
    "run_training",
    "validate_config",
]
