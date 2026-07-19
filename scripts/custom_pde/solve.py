#!/usr/bin/env python3
"""Train the reference custom PDE and write a persistent run directory."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

REPO_ROOT = Path(__file__).resolve().parents[2]
SOURCE_ROOT = REPO_ROOT / "src"
for import_root in (REPO_ROOT, SOURCE_ROOT):
    if str(import_root) not in sys.path:
        sys.path.insert(0, str(import_root))

import torch

from d2srm import run_training
from d2srm.pde.custom_pde import (
    CustomPDESpec,
    build_custom_problem,
    save_problem_spec,
)
from d2srm.trainer.config import (
    SolverConfig,
    load_global_config,
    resolve_device,
    resolve_dtype,
)
from d2srm.trainer.logging import ConsoleLogger
from d2srm.trainer.run_spec import RunSpec


@dataclass(frozen=True)
class _WorkloadPreset:
    model_mode: Literal["time_layers", "space_time"]
    space_time_ansatz: Literal["plain", "hard_terminal"]
    terminal_mode: Literal["exact_terminal", "network_terminal"]
    lambda_E: float
    lambda_G: float
    initial_layer_mode: Literal["fixed_jet", "network"] | None = None


_WORKLOAD_PRESETS = {
    "tl_exact": _WorkloadPreset(
        model_mode="time_layers",
        space_time_ansatz="plain",
        terminal_mode="exact_terminal",
        lambda_E=0.0,
        lambda_G=0.0,
        initial_layer_mode="fixed_jet",
    ),
    "st_plain_exact": _WorkloadPreset(
        model_mode="space_time",
        space_time_ansatz="plain",
        terminal_mode="exact_terminal",
        lambda_E=0.0,
        lambda_G=0.0,
    ),
    "st_network": _WorkloadPreset(
        model_mode="space_time",
        space_time_ansatz="plain",
        terminal_mode="network_terminal",
        lambda_E=1.0,
        lambda_G=1.0,
    ),
    "st_hard": _WorkloadPreset(
        model_mode="space_time",
        space_time_ansatz="hard_terminal",
        terminal_mode="exact_terminal",
        lambda_E=0.0,
        lambda_G=0.0,
    ),
}


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be positive")
    return parsed


def _nonnegative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("value must be non-negative")
    return parsed


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=(
            "Omitted solver options retain configs/default.yaml values; omitted "
            "PDE options retain CustomPDESpec values; omitted run options retain "
            "RunSpec values. A workload atomically overrides its model and loss "
            "settings before explicit solver options are applied."
        ),
    )
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--workload",
        choices=tuple(_WORKLOAD_PRESETS),
        help="select a paper-style model and terminal-treatment preset",
    )
    parser.add_argument("--dimension", type=_positive_int)
    parser.add_argument("--terminal-time", type=float)
    parser.add_argument(
        "--x0",
        type=float,
        nargs="+",
        help="override initial state components (dimension-only overrides use d zeros)",
    )
    parser.add_argument("--trace-abs-coefficient", type=float)
    parser.add_argument("--phase-offset", type=float)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--dtype", choices=("float32", "float64"))
    parser.add_argument("--grid-steps", type=_positive_int)
    parser.add_argument("--train-steps", type=_nonnegative_int)
    parser.add_argument("--global-batch-size", type=_positive_int)
    parser.add_argument("--device-batch-size", type=_positive_int)
    parser.add_argument("--validation-paths", type=_positive_int)
    parser.add_argument("--validation-device-batch-size", type=_positive_int)
    parser.add_argument("--validation-frequency", type=_nonnegative_int)
    parser.add_argument("--checkpoint-frequency", type=_positive_int)
    parser.add_argument("--hidden-layers", type=_positive_int)
    parser.add_argument("--width", type=_positive_int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--model-seed", type=_nonnegative_int)
    return parser


def _problem_spec(args: argparse.Namespace) -> CustomPDESpec:
    defaults = CustomPDESpec()
    dimension = defaults.d if args.dimension is None else args.dimension
    if args.x0 is not None:
        x0 = tuple(args.x0)
    elif dimension == defaults.d:
        x0 = defaults.x0
    else:
        x0 = (0.0,) * dimension
    return CustomPDESpec(
        d=dimension,
        T=defaults.T if args.terminal_time is None else args.terminal_time,
        x0=x0,
        trace_abs_coefficient=(
            defaults.trace_abs_coefficient
            if args.trace_abs_coefficient is None
            else args.trace_abs_coefficient
        ),
        phase_offset=(
            defaults.phase_offset
            if args.phase_offset is None
            else args.phase_offset
        ),
    )


def _solver_config(args: argparse.Namespace) -> SolverConfig:
    cfg = load_global_config(REPO_ROOT / "configs" / "default.yaml")
    if args.workload is not None:
        preset = _WORKLOAD_PRESETS[args.workload]
        cfg.model.mode = preset.model_mode
        cfg.model.space_time_ansatz = preset.space_time_ansatz
        if preset.initial_layer_mode is not None:
            cfg.model.initial_layer_mode = preset.initial_layer_mode
        cfg.loss.terminal_mode = preset.terminal_mode
        cfg.loss.lambda_E = preset.lambda_E
        cfg.loss.lambda_G = preset.lambda_G
    overrides = (
        (cfg.runtime, "device", args.device),
        (cfg.runtime, "dtype", args.dtype),
        (cfg.grid, "N", args.grid_steps),
        (cfg.sampler, "global_batch_size", args.global_batch_size),
        (cfg.sampler, "device_batch_size", args.device_batch_size),
        (cfg.sampler, "val_global_batch_size", args.validation_paths),
        (
            cfg.sampler,
            "val_device_batch_size",
            args.validation_device_batch_size,
        ),
        (cfg.validation, "frequency", args.validation_frequency),
        (cfg.model, "hidden_layers", args.hidden_layers),
        (cfg.model, "width", args.width),
        (cfg.train, "steps", args.train_steps),
        (cfg.train, "lr", args.learning_rate),
    )
    for target, field, value in overrides:
        if value is not None:
            setattr(target, field, value)
    return cfg


def _run_spec(args: argparse.Namespace, output: Path) -> RunSpec:
    overrides: dict[str, object] = {"output_dir": str(output)}
    if args.checkpoint_frequency is not None:
        overrides["checkpoint_frequency"] = args.checkpoint_frequency
    if args.model_seed is not None:
        overrides["model_init_seed"] = args.model_seed
    return RunSpec(**overrides)


def solve(args: argparse.Namespace) -> tuple[Path, dict[str, object]]:
    output = args.output.expanduser().resolve()
    spec = _problem_spec(args)
    cfg = _solver_config(args)

    device = resolve_device(cfg.runtime)
    dtype = resolve_dtype(cfg.runtime)
    pde, oracle = build_custom_problem(spec, device=device, dtype=dtype)
    run_spec = _run_spec(args, output)
    train_frequency = (
        cfg.validation.frequency
        if cfg.validation.frequency > 0
        else run_spec.checkpoint_frequency
    )
    model, _ = run_training(
        cfg,
        pde=pde,
        oracle=oracle,
        logger=ConsoleLogger(
            total_steps=cfg.train.steps,
            train_frequency=train_frequency,
        ),
        run_spec=run_spec,
    )
    spec_path = save_problem_spec(spec, output / "problem_spec.json")
    return spec_path, dict(model._last_metrics)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    spec_path, metrics = solve(args)
    print(spec_path)
    print(spec_path.parent / "final_checkpoint.pt")
    print(f"final validation loss: {float(metrics['val/total_loss']):.8g}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
