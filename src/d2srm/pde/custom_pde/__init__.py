"""Reference custom PDE that can be adapted to new equations."""

from d2srm.pde.custom_pde.problem import (
    CUSTOM_PDE_SPEC_SCHEMA_VERSION,
    CustomPDE,
    CustomPDESolutionOracle,
    CustomPDESpec,
    build_custom_problem,
    load_problem_spec,
    save_problem_spec,
)

__all__ = [
    "CUSTOM_PDE_SPEC_SCHEMA_VERSION",
    "CustomPDE",
    "CustomPDESolutionOracle",
    "CustomPDESpec",
    "build_custom_problem",
    "load_problem_spec",
    "save_problem_spec",
]
