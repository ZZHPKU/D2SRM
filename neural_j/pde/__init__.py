"""PDE contracts and implementations supported by the D2SRM solver."""

from neural_j.pde.base import (
    DerivativeRequirements,
    HessianChannel,
    ParabolicPDE,
    PreparedTerminalDerivatives,
    SolutionOracle,
    initial_state_tensor,
    problem_fingerprint,
    validate_parabolic_pde,
)

__all__ = [
    "DerivativeRequirements",
    "HessianChannel",
    "initial_state_tensor",
    "ParabolicPDE",
    "PreparedTerminalDerivatives",
    "SolutionOracle",
    "problem_fingerprint",
    "validate_parabolic_pde",
]
