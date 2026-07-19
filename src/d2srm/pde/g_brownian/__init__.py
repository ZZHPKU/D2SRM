"""Public entry point for the paper G-Brownian problem."""

from d2srm.pde.g_brownian.problem import (
    GBrownianPDE,
    GBrownianSolutionOracle,
)

__all__ = ["GBrownianPDE", "GBrownianSolutionOracle"]
