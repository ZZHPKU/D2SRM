"""Public PDE contracts for the D2SRM solver."""

from neural_j.problem.base import (
    DerivativeRequirements,
    HessianChannel,
    ParabolicPDE,
    PreparedTerminalDerivatives,
    SolutionOracle,
    initial_state_tensor,
    problem_fingerprint,
    validate_parabolic_pde,
)
from neural_j.problem.dense_hessian_example import (
    DenseHessianManufacturedOracle,
    DenseHessianManufacturedPDE,
)

__all__ = [
    "DerivativeRequirements",
    "DenseHessianManufacturedOracle",
    "DenseHessianManufacturedPDE",
    "HessianChannel",
    "initial_state_tensor",
    "ParabolicPDE",
    "PreparedTerminalDerivatives",
    "SolutionOracle",
    "problem_fingerprint",
    "validate_parabolic_pde",
]
