"""Public entry point for the paper G-Brownian problem."""

from neural_j.pde.g_brownian.problem import (
    GBrownianPDE,
    GBrownianSolutionOracle,
)

__all__ = ["GBrownianPDE", "GBrownianSolutionOracle"]
