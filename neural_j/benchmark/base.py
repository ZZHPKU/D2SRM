from __future__ import annotations

from neural_j.problem.base import ParabolicPDE


# Backward-compatible import for the original paper implementation. New solver
# code depends on ParabolicPDE and keeps exact-solution diagnostics separate.
PDEBenchmark = ParabolicPDE


__all__ = ["PDEBenchmark"]
