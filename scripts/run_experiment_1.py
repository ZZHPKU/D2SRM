#!/usr/bin/env python3
"""Run paper Experiment 1: parameterization and terminal treatment."""

from pathlib import Path

from run_experiment import main


if __name__ == "__main__":
    raise SystemExit(
        main(
            default_config=Path(__file__).parents[1]
            / "neural_j/pde/g_brownian/experiments/paper/experiment_1.yaml"
        )
    )
