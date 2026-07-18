from __future__ import annotations

import argparse
import copy
import json
import math
import time
from collections.abc import Mapping, Sequence
from pathlib import Path

import torch

from neural_j.evaluator.held_out_test import (
    _atomic_write_json,
    _prepare_config,
    _selected_checkpoint,
    _test_metrics,
    _validate_path_bank_x0,
)
from neural_j.evaluator.path_bank import load_path_bank, sha256_file
from neural_j.evaluator.validation import validate
from neural_j.sampler.batch import BrownianBatch
from neural_j.trainer.checkpoint import CHECKPOINT_SCHEMA_VERSION, load_checkpoint
from neural_j.trainer.resume import portable_config_mapping
from neural_j.trainer.experiment import build_training_components
from neural_j.trainer.rng import preserve_global_torch_rng


FULL_HESSIAN_TEST_SCHEMA_VERSION = 1
FULL_HESSIAN_TEST_FIELDS = (
    "test/RMSE_hessian_full",
    "test/RelRMSE_hessian_full",
    "test/Gamma0_error",
)


def _release_cuda() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def _validate_full_hessian_metrics(metrics: Mapping[str, object]) -> None:
    missing = [field for field in FULL_HESSIAN_TEST_FIELDS if field not in metrics]
    if missing:
        raise RuntimeError(
            "full-Hessian test metrics are missing: " + ", ".join(missing)
        )
    invalid = [
        field
        for field in FULL_HESSIAN_TEST_FIELDS
        if isinstance(metrics[field], bool)
        or not isinstance(metrics[field], (int, float))
        or not math.isfinite(float(metrics[field]))
    ]
    if invalid:
        raise RuntimeError(
            "full-Hessian test metrics are non-finite: " + ", ".join(invalid)
        )


def _validate_device_batch_size(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError("device_batch_size must be a positive integer")
    return value


def _evaluate_batch(
    *,
    cfg,
    raw_config: dict[str, object],
    checkpoint: Path,
    batch: BrownianBatch,
    device_batch_size: int,
) -> tuple[dict[str, object], int]:
    evaluation_cfg = copy.deepcopy(cfg)
    evaluation_cfg.sampler.val_global_batch_size = batch.batch_size
    evaluation_cfg.sampler.val_device_batch_size = device_batch_size
    evaluation_cfg.validation.include_full_hessian_final = True
    components = None
    try:
        with preserve_global_torch_rng():
            components = build_training_components(cfg)
            payload = load_checkpoint(
                checkpoint,
                model=components["model"],
                cfg=cfg,
                map_location="cpu",
                pde=components["pde"],
            )
            if payload.get("checkpoint_schema_version") != CHECKPOINT_SCHEMA_VERSION:
                raise ValueError(
                    "full-Hessian test requires a "
                    f"schema-v{CHECKPOINT_SCHEMA_VERSION} checkpoint"
                )
            if payload.get("resume_fidelity") != "exact":
                raise ValueError("full-Hessian test requires an exact checkpoint")
            checkpoint_config = payload.get("cfg")
            if not isinstance(checkpoint_config, Mapping):
                raise TypeError("selected checkpoint cfg must be a mapping")
            if portable_config_mapping(checkpoint_config) != portable_config_mapping(raw_config):
                raise ValueError("selected checkpoint config differs from run config")
            raw_metrics = validate(
                cfg=evaluation_cfg,
                model=components["model"],
                pde=components["pde"],
                oracle=components["oracle"],
                sampler=components["sampler"],
                backend=components["backend"],
                kind="final",
                batch=batch,
            )
            metrics = _test_metrics(raw_metrics)
            parameter_count = sum(
                parameter.numel()
                for parameter in components["model"].parameters()
                if parameter.requires_grad
            )
        _validate_full_hessian_metrics(metrics)
        return metrics, parameter_count
    finally:
        del components
        _release_cuda()


def _load_inputs(
    *,
    run_dir: str | Path,
    selection_file: str | Path,
    path_bank: str | Path,
    expected_test_paths: int,
    expected_test_seed: int,
):
    run = Path(run_dir).expanduser().resolve()
    selection_path = Path(selection_file).expanduser().resolve()
    raw_config, cfg, case_path = _prepare_config(run)
    selection, checkpoint = _selected_checkpoint(selection_path, run_dir=run)
    batch, bank_metadata = load_path_bank(
        path_bank,
        expected_split="test",
        expected_paths=expected_test_paths,
        expected_N=cfg.grid.N,
        expected_d=cfg.pde.d,
        expected_T=cfg.pde.T,
        expected_dtype=cfg.runtime.dtype,
    )
    if bank_metadata["seed"] != expected_test_seed:
        raise ValueError("test path-bank seed differs from expected_test_seed")
    _validate_path_bank_x0(cfg, batch)
    return (
        run,
        selection_path,
        raw_config,
        cfg,
        case_path,
        selection,
        checkpoint,
        batch,
        bank_metadata,
    )


def measure_selected_checkpoint_full_hessian_batch(
    run_dir: str | Path,
    *,
    selection_file: str | Path,
    path_bank: str | Path,
    device_batch_size: int,
    expected_test_paths: int = 4096,
    expected_test_seed: int = 20260801,
) -> dict[str, object]:
    """Measure one full-Hessian microbatch without writing a test artifact."""

    device_batch_size = _validate_device_batch_size(device_batch_size)
    (
        _,
        _,
        raw_config,
        cfg,
        _,
        selection,
        checkpoint,
        bank,
        bank_metadata,
    ) = _load_inputs(
        run_dir=run_dir,
        selection_file=selection_file,
        path_bank=path_bank,
        expected_test_paths=expected_test_paths,
        expected_test_seed=expected_test_seed,
    )
    if device_batch_size > bank.batch_size:
        raise ValueError("device_batch_size exceeds the frozen test path bank")
    measured_batch = bank.slice(0, device_batch_size)
    metrics, parameter_count = _evaluate_batch(
        cfg=cfg,
        raw_config=raw_config,
        checkpoint=checkpoint,
        batch=measured_batch,
        device_batch_size=device_batch_size,
    )
    return {
        "selection": {
            "selected_step": int(selection["selected_checkpoint"]["step"]),
        },
        "checkpoint": {
            "sha256": sha256_file(checkpoint),
        },
        "test_data": {
            "file_sha256": bank_metadata["file_sha256"],
            "data_sha256": bank_metadata["data_sha256"],
            "measured_slice": [0, device_batch_size],
        },
        "device_batch_size": device_batch_size,
        "parameter_count": parameter_count,
        "metrics": metrics,
    }


def evaluate_selected_checkpoint_on_full_hessian_test_bank(
    run_dir: str | Path,
    *,
    selection_file: str | Path,
    path_bank: str | Path,
    output_dir: str | Path,
    device_batch_size: int,
    expected_test_paths: int = 4096,
    expected_test_seed: int = 20260801,
) -> dict[str, object]:
    """Evaluate once with the caller-supplied device microbatch size."""

    device_batch_size = _validate_device_batch_size(device_batch_size)
    output = Path(output_dir).expanduser().resolve()
    run_path = Path(run_dir).expanduser().resolve()
    if output == run_path or run_path in output.parents:
        raise ValueError(
            "full-Hessian output_dir must be outside the immutable run directory"
        )
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(
            f"full-Hessian test output must be absent or empty: {output}"
        )
    (
        run,
        selection_path,
        raw_config,
        cfg,
        case_path,
        selection,
        checkpoint,
        bank,
        bank_metadata,
    ) = _load_inputs(
        run_dir=run_dir,
        selection_file=selection_file,
        path_bank=path_bank,
        expected_test_paths=expected_test_paths,
        expected_test_seed=expected_test_seed,
    )
    started = time.perf_counter()
    metrics, parameter_count = _evaluate_batch(
        cfg=cfg,
        raw_config=raw_config,
        checkpoint=checkpoint,
        batch=bank,
        device_batch_size=device_batch_size,
    )
    wall_seconds = time.perf_counter() - started
    selected = selection["selected_checkpoint"]
    artifact = {
        "schema_version": FULL_HESSIAN_TEST_SCHEMA_VERSION,
        "evaluation_count": 1,
        "evaluator": "fixed_test_bank_full_hessian_v1",
        "run": {
            "directory": str(run),
            "config_sha256": sha256_file(run / "config.json"),
            "case_sha256": sha256_file(case_path),
            "device_batch_size": device_batch_size,
            "parameter_count": parameter_count,
        },
        "selection": {
            "file": str(selection_path),
            "sha256": sha256_file(selection_path),
            "selected_step": int(selected["step"]),
        },
        "checkpoint": {
            "path": str(checkpoint),
            "sha256": sha256_file(checkpoint),
        },
        "test_data": bank_metadata,
        "test_wall_seconds": wall_seconds,
        "metrics": metrics,
    }
    _atomic_write_json(output / "full_hessian_test_metrics.json", artifact)
    return artifact


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate one selected checkpoint on a frozen full-Hessian test bank."
    )
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--selection-file", required=True, type=Path)
    parser.add_argument("--path-bank", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--device-batch-size", required=True, type=int)
    parser.add_argument("--expected-test-paths", type=int, default=4096)
    parser.add_argument("--expected-test-seed", type=int, default=20260801)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    artifact = evaluate_selected_checkpoint_on_full_hessian_test_bank(
        args.run_dir,
        selection_file=args.selection_file,
        path_bank=args.path_bank,
        output_dir=args.output_dir,
        device_batch_size=args.device_batch_size,
        expected_test_paths=args.expected_test_paths,
        expected_test_seed=args.expected_test_seed,
    )
    result = {
        field: artifact["metrics"][field] for field in FULL_HESSIAN_TEST_FIELDS
    }
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "FULL_HESSIAN_TEST_FIELDS",
    "FULL_HESSIAN_TEST_SCHEMA_VERSION",
    "evaluate_selected_checkpoint_on_full_hessian_test_bank",
    "measure_selected_checkpoint_full_hessian_batch",
]
