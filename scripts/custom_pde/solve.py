#!/usr/bin/env python3
"""Train the reference custom PDE and write a persistent run directory."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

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
from d2srm.trainer.config import load_global_config, resolve_device, resolve_dtype
from d2srm.trainer.run_spec import RunSpec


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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--dimension", type=_positive_int, default=2)
    parser.add_argument("--terminal-time", type=float, default=1.0)
    parser.add_argument(
        "--x0",
        type=float,
        nargs="+",
        help="initial state components (default: d zeros)",
    )
    parser.add_argument("--trace-abs-coefficient", type=float, default=0.1)
    parser.add_argument("--phase-offset", type=float, default=0.25)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float64")
    parser.add_argument("--grid-steps", type=_positive_int, default=20)
    parser.add_argument("--train-steps", type=_nonnegative_int, default=200)
    parser.add_argument("--global-batch-size", type=_positive_int, default=64)
    parser.add_argument("--device-batch-size", type=_positive_int, default=16)
    parser.add_argument("--validation-paths", type=_positive_int, default=256)
    parser.add_argument("--validation-device-batch-size", type=_positive_int, default=64)
    parser.add_argument("--validation-frequency", type=_nonnegative_int, default=20)
    parser.add_argument("--checkpoint-frequency", type=_positive_int, default=20)
    parser.add_argument("--hidden-layers", type=_positive_int, default=3)
    parser.add_argument("--width", type=_positive_int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--model-seed", type=_nonnegative_int, default=20260711)
    return parser


def solve(args: argparse.Namespace) -> tuple[Path, dict[str, object]]:
    output = args.output.expanduser().resolve()
    x0 = tuple(args.x0) if args.x0 is not None else (0.0,) * args.dimension
    spec = CustomPDESpec(
        d=args.dimension,
        T=args.terminal_time,
        x0=x0,
        trace_abs_coefficient=args.trace_abs_coefficient,
        phase_offset=args.phase_offset,
    )

    cfg = load_global_config(REPO_ROOT / "configs" / "default.yaml")
    cfg.runtime.device = args.device
    cfg.runtime.dtype = args.dtype
    cfg.runtime.log_peak_memory = args.device == "cuda"
    cfg.grid.N = args.grid_steps
    cfg.sampler.global_batch_size = args.global_batch_size
    cfg.sampler.device_batch_size = args.device_batch_size
    cfg.sampler.val_global_batch_size = args.validation_paths
    cfg.sampler.val_device_batch_size = args.validation_device_batch_size
    cfg.model.mode = "space_time"
    cfg.model.space_time_ansatz = "hard_terminal"
    cfg.model.hidden_layers = args.hidden_layers
    cfg.model.width = args.width
    cfg.train.steps = args.train_steps
    cfg.train.lr = args.learning_rate
    cfg.train.lr_schedule = []
    cfg.validation.frequency = args.validation_frequency

    device = resolve_device(cfg.runtime)
    dtype = resolve_dtype(cfg.runtime)
    pde, oracle = build_custom_problem(spec, device=device, dtype=dtype)
    run_spec = RunSpec(
        output_dir=str(output),
        checkpoint_frequency=args.checkpoint_frequency,
        model_init_seed=args.model_seed,
    )
    model, _ = run_training(
        cfg,
        pde=pde,
        oracle=oracle,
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
